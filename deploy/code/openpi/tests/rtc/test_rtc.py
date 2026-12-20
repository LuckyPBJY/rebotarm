import dataclasses
import importlib.util
import json
import pathlib
import threading

from flax import linen
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client.rtc import ActionQueue
from openpi_client.rtc import AsyncRTCClient
import optax
import pytest

from openpi import transforms
from openpi.models import gemma
from openpi.models import model
from openpi.models import pi0_config
from openpi.models import rtc
from openpi.models import siglip
from openpi.policies import policy_config
from openpi.policies.robot_adapter import RobotDelta
from openpi.policies.robot_adapter import RobotInputs
from openpi.policies.robot_adapter import RobotSpec
from openpi.shared import nnx_utils
from openpi.shared import normalize
from openpi.shared.normalize import NormStats
from openpi.training import checkpoints
from openpi.training import config
from openpi.training import rtc_metadata
from openpi.training import utils
from openpi.training import weight_loaders
from openpi.training.rtc_config import RobotDataConfig


def spec():
    return RobotSpec("test_robot", 3, 2, 20.0, {"base_0_rgb": "camera"}, (2, None))


def observation():
    return {
        "observation.state": np.array([10, 20, 30], dtype=np.float32),
        "camera": np.zeros((16, 16, 3), np.uint8),
        "prompt": "test",
    }


def test_clean_prefix_loss_mask_and_gradients():
    actions = jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3)
    noise = -jnp.ones_like(actions)
    pad = jnp.array([[False, False, False, True], [False, False, False, False]])
    x, target, times, active = jax.jit(
        lambda: rtc.training_inputs(
            actions,
            noise,
            jnp.array([0.25, 0.75]),
            jax.random.key(1),
            2,
            pad,
            delay=jnp.array([1, 2]),
        )
    )()
    np.testing.assert_array_equal(x[0, :1], actions[0, :1])
    np.testing.assert_array_equal(x[1, :2], actions[1, :2])
    np.testing.assert_array_equal(times[1], [0, 0, 0.75, 0.75])
    prediction = target + 1
    loss = rtc.masked_loss(prediction, target, active, 2).mean()
    assert float(loss) == pytest.approx(1)
    grad = jax.grad(lambda p: rtc.masked_loss(p, target, active, 2).mean())(prediction)
    np.testing.assert_array_equal(grad[..., 2], 0)
    np.testing.assert_array_equal(grad[~active], 0)
    assert np.all(np.asarray(grad)[np.asarray(active), :2] > 0)
    assert float(rtc.masked_loss(prediction, target, jnp.zeros_like(active), 2).mean()) == 0


def test_delay_sampling_is_inclusive_and_preserves_a_target():
    actions = jnp.ones((1024, 4, 2))
    _, _, time, active = rtc.training_inputs(actions, actions, jnp.ones(1024), jax.random.key(7), 2)
    lengths = np.sum(np.asarray(time) == 0, axis=1)
    assert set(lengths) == {0, 1, 2}
    pad = jnp.tile(jnp.array([False, True, True, True]), (1024, 1))
    _, _, _, active = rtc.training_inputs(actions, actions, jnp.ones(1024), jax.random.key(7), 2, pad)
    np.testing.assert_array_equal(np.sum(active, axis=1), 1)


def test_invalid_configs_and_pytorch_are_rejected_before_allocation():
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    with pytest.raises(ValueError, match="JAX"):
        PI0Pytorch(pi0_config.Pi0Config(pi05=True, rtc_max_delay=2))
    with pytest.raises(ValueError, match="pi05"):
        pi0_config.Pi0Config(rtc_max_delay=2)
    with pytest.raises(ValueError, match="action_horizon"):
        pi0_config.Pi0Config(pi05=True, rtc_max_delay=50)


def test_robot_mapping_and_new_observation_delta():
    s = spec()
    data = observation()
    data.update(action=np.array([[35, 0.8], [40, 0.2]]), action_is_pad=np.array([False, True]))
    canonical = RobotInputs(s)(data)
    assert not canonical["image_mask"]["left_wrist_0_rgb"]
    delta = RobotDelta(s)(canonical)
    np.testing.assert_allclose(delta["actions"], [[5, 0.8], [10, 0.2]])
    restored = RobotDelta(s, inverse=True)(delta)
    np.testing.assert_allclose(restored["actions"], data["action"])
    with pytest.raises(ValueError, match="suffix"):
        RobotInputs(s)({**data, "action_is_pad": [True, False]})
    with pytest.raises(ValueError, match="padding mask"):
        RobotInputs(s)({k: v for k, v in data.items() if k != "action_is_pad"})


def test_queue_alignment_lateness_and_duplicate_results():
    q = ActionQueue(6, 2, 2)
    old = np.arange(12, dtype=np.float32).reshape(6, 2)
    q.bootstrap(old)
    token = q.request(0, 2)
    np.testing.assert_array_equal(q.pop(), old[0])
    new = np.full((6, 2), 99, dtype=np.float32)
    new[:2] = token.prefix
    assert q.merge(token, new)
    assert not q.merge(token, new)
    np.testing.assert_array_equal(q.pop(), old[1])
    np.testing.assert_array_equal(q.pop(), [99, 99])
    with pytest.raises(ValueError, match="stale"):
        q.request(1, 2)
    token = q.request(q.step, 1)
    q.pop()
    q.pop()
    late = new.copy()
    late[:1] = token.prefix
    before = q.remaining
    assert not q.merge(token, late)
    assert q.remaining == before
    q.reset()
    assert not q.merge(token, late)
    with pytest.raises(RuntimeError, match="underrun"):
        q.pop()


def test_async_client_does_not_block_playback():
    ready, release = threading.Event(), threading.Event()

    class DelayedPolicy:
        def infer(self, obs):
            actions = np.ones((6, 2), np.float32)
            if "rtc" in obs:
                ready.set()
                assert release.wait(5)
                actions[: obs["rtc"]["delay"]] = obs["rtc"]["prefix"]
            return {"actions": actions}

    q = ActionQueue(6, 2, 2)
    with AsyncRTCClient(DelayedPolicy(), q) as client:
        client.bootstrap({})
        client.request({}, q.step, 2)
        assert ready.wait(5)
        q.pop()
        assert client.poll() is None
        release.set()
        # Wait on a bounded completion signal rather than timing-dependent sleeps.
        assert client.wait(timeout=5) is True


@pytest.fixture
def tiny_model(monkeypatch):
    # Exercise the actual Pi0/Gemma/AdaRMS/attention paths with small shapes.
    # The vision encoder and vocabulary are reduced ONLY in tests.
    class TinyVision(linen.Module):
        num_classes: int

        @linen.compact
        def __call__(self, image, *, train=False):
            del train
            return linen.Dense(self.num_classes)(image.mean(axis=(1, 2)))[:, None], {}

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 128)
    monkeypatch.setattr(gemma, "get_config", lambda _: gemma.Config(16, 1, 32, 2, 1, 8))
    monkeypatch.setattr(siglip, "Module", lambda num_classes, **_: TinyVision(num_classes))
    return pi0_config.Pi0Config(
        pi05=True,
        dtype="float32",
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=4,
        action_horizon=4,
        max_token_len=2,
        rtc_max_delay=2,
        rtc_action_dim=2,
    )


def test_real_model_gradient_jit_prefix_and_vanilla_parity(tiny_model):
    cfg = tiny_model
    net = cfg.create(jax.random.key(0))
    obs, actions = cfg.fake_obs(2), cfg.fake_act(2)
    obs = dataclasses.replace(obs, action_is_pad=jnp.array([[False, False, False, True]] * 2))
    assert model.preprocess_observation(None, obs).action_is_pad is not None
    optimizer = nnx.Optimizer(net, optax.adam(1e-3))
    loss, grads = nnx.value_and_grad(
        lambda m: m.compute_loss(
            jax.random.key(3),
            obs,
            actions,
            rtc_delay=1,
        ).mean()
    )(net)
    assert np.isfinite(float(loss))
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grads))
    before = net.action_out_proj.kernel.value.copy()
    optimizer.update(grads)
    assert not np.array_equal(before, net.action_out_proj.kernel.value)
    prefix = jnp.full((2, 4, 4), 0.7)
    sampled = nnx_utils.module_jit(net.sample_actions)(
        jax.random.key(4),
        obs,
        action_prefix=prefix,
        prefix_length=jnp.array(2),
        num_steps=2,
    )
    np.testing.assert_array_equal(sampled[:, :2], prefix[:, :2])
    assert np.isfinite(sampled).all()
    # Same weights, scalar vs per-action conditioning, with no committed prefix.
    vanilla_cfg = dataclasses.replace(cfg, rtc_max_delay=0, rtc_action_dim=None)
    vanilla = vanilla_cfg.load(nnx.state(net).to_pure_dict())
    rtc_zero = net.sample_actions(jax.random.key(4), obs, num_steps=2)
    standard = vanilla.sample_actions(jax.random.key(4), obs, num_steps=2)
    np.testing.assert_allclose(rtc_zero, standard, rtol=1e-5, atol=1e-5)
    # Compare loss on all dimensions, no padding, delay 0 to the vanilla objective.
    all_dim = dataclasses.replace(cfg, rtc_action_dim=4).load(nnx.state(net).to_pure_dict())
    plain_obs = dataclasses.replace(obs, action_is_pad=None)
    np.testing.assert_allclose(
        all_dim.compute_loss(jax.random.key(9), plain_obs, actions, rtc_delay=0),
        vanilla.compute_loss(jax.random.key(9), plain_obs, actions),
        rtol=1e-5,
        atol=1e-5,
    )


def test_checkpoint_resume_manifest_and_policy_prefix(tiny_model, tmp_path, monkeypatch):
    cfg = config.TrainConfig(
        name="test",
        exp_name="test",
        model=tiny_model,
        data=RobotDataConfig(repo_id="unused", spec=spec(), assets=config.AssetsConfig(asset_id="test_robot")),
        weight_loader=weight_loaders.NoOpWeightLoader(),
    )
    net = tiny_model.create(jax.random.key(0))
    graph, params = nnx.split(net)
    tx = optax.adam(0.001)
    state = utils.TrainState(step=0, params=params, model_def=graph, opt_state=tx.init(params), tx=tx, ema_decay=None)
    stats = {
        "state": NormStats(mean=np.zeros(3), std=np.ones(3), q01=np.zeros(3), q99=np.full(3, 50)),
        "actions": NormStats(mean=np.zeros(2), std=np.ones(2), q01=np.array([-10, 0]), q99=np.array([10, 1])),
    }

    class Loader:
        def data_config(self):
            return config.DataConfig(asset_id="test_robot", norm_stats=stats)

    manager, _ = checkpoints.initialize_checkpoint_dir(
        tmp_path / "run", keep_period=None, overwrite=False, resume=False
    )
    checkpoints.save_state(manager, state, Loader(), 0, config=cfg)
    manager.wait_until_finished()
    manager.close()
    directory = tmp_path / "run/0"
    rtc_metadata.validate(directory, cfg)
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        tmp_path / "run", keep_period=None, overwrite=False, resume=True
    )
    assert resuming  # step zero is a valid checkpoint
    restored = checkpoints.restore_state(manager, state, Loader())
    for a, b in zip(jax.tree.leaves(state.params), jax.tree.leaves(restored.params), strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(jax.tree.leaves(state.opt_state), jax.tree.leaves(restored.opt_state), strict=True):
        np.testing.assert_array_equal(a, b)
    manager.close()
    with pytest.raises(ValueError, match="contract"):
        rtc_metadata.validate(
            directory, dataclasses.replace(cfg, model=dataclasses.replace(tiny_model, rtc_max_delay=1))
        )
    with pytest.raises(ValueError, match="contract"):
        rtc_metadata.validate(
            directory, dataclasses.replace(cfg, model=dataclasses.replace(tiny_model, rtc_max_delay=0))
        )
    assert json.loads((directory / "assets/rtc.json").read_text())["robot"]["name"] == "test_robot"
    rtc_metadata.validate_norm_stats(directory, stats, "test_robot")
    with pytest.raises(ValueError, match="normalization"):
        rtc_metadata.validate_norm_stats(directory, {}, "test_robot")
    stats_file = directory / "assets/test_robot/norm_stats.json"
    original_stats = stats_file.read_text()
    stats_file.write_text(original_stats + " ")
    with pytest.raises(ValueError, match="changed"):
        rtc_metadata.validate(directory, cfg)
    stats_file.write_text(original_stats)

    class TinyTokens:
        def __call__(self, data):
            data.pop("prompt", None)
            return {**data, "tokenized_prompt": np.ones(2, np.int32), "tokenized_prompt_mask": np.ones(2, bool)}

    monkeypatch.setattr(
        config.ModelTransformFactory,
        "__call__",
        lambda *_: transforms.Group(
            inputs=(TinyTokens(), transforms.PadStatesAndActions(4)),
        ),
    )
    policy = policy_config.create_trained_policy(cfg, directory, sample_kwargs={"num_steps": 2})
    obs = observation()
    prefix = np.array([[32, 0.8], [35, 0.7]], np.float32)
    obs["rtc"] = {"delay": 2, "prefix": prefix}
    result = policy.infer(obs)
    np.testing.assert_array_equal(result["actions"][:2], prefix)
    assert result["actions"].shape == (4, 2)
    assert np.isfinite(result["actions"]).all()
    np.testing.assert_array_equal(obs["rtc"]["prefix"], prefix)
    with pytest.raises(ValueError, match="trained delay"):
        policy.infer({**obs, "rtc": {"delay": 3, "prefix": np.ones((3, 2))}})


def test_training_entrypoint_with_synthetic_robot_data(tiny_model, tmp_path, monkeypatch):
    """Run the actual upstream train loop, then resume its completed step-zero checkpoint."""
    from openpi.training import data_loader

    class Samples:
        def __len__(self):
            return 4

        def __getitem__(self, index):
            del index
            return {
                **observation(),
                "action": np.ones((4, 2), np.float32),
                "action_is_pad": np.array([False, False, False, True]),
            }

    class TinyTokens:
        def __call__(self, data):
            data.pop("prompt", None)
            return {**data, "tokenized_prompt": np.ones(2, np.int32), "tokenized_prompt_mask": np.ones(2, bool)}

    monkeypatch.setattr(data_loader, "create_torch_dataset", lambda *_: Samples())
    monkeypatch.setattr(
        config.ModelTransformFactory,
        "__call__",
        lambda *_: transforms.Group(
            inputs=(transforms.ResizeImages(224, 224), TinyTokens(), transforms.PadStatesAndActions(4)),
        ),
    )
    cfg = config.TrainConfig(
        name="tiny_rtc",
        exp_name="smoke",
        model=tiny_model,
        data=RobotDataConfig(repo_id="synthetic", spec=spec(), assets=config.AssetsConfig(asset_id="test_robot")),
        weight_loader=weight_loaders.NoOpWeightLoader(),
        batch_size=2,
        num_workers=0,
        num_train_steps=1,
        log_interval=1,
        ema_decay=None,
        wandb_enabled=False,
        assets_base_dir=str(tmp_path / "assets"),
        checkpoint_base_dir=str(tmp_path / "checkpoints"),
    )
    stats = {
        k: NormStats(mean=np.zeros(d), std=np.ones(d), q01=-np.ones(d) * 50, q99=np.ones(d) * 50)
        for k, d in [("state", 3), ("actions", 2)]
    }
    normalize.save(cfg.assets_dirs / "test_robot", stats)
    train_path = pathlib.Path(__file__).resolve().parents[2] / "scripts/train.py"
    module_spec = importlib.util.spec_from_file_location("rtc_train_under_test", train_path)
    train = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(train)
    train.main(cfg)
    assert (cfg.checkpoint_dir / "0/assets/rtc.json").is_file()
    train.main(dataclasses.replace(cfg, resume=True, num_train_steps=2))
    assert (cfg.checkpoint_dir / "1/assets/rtc.json").is_file()
