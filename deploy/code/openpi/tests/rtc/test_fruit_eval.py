"""Checks for held-out selection: masks, units, deterministic sampling and leakage."""

import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "eval_fruit", Path(__file__).resolve().parents[2] / "scripts/eval_fruit.py"
)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_committed_padding_and_fake_dimensions_do_not_score():
    target = np.zeros((1, 50, 32))
    prediction = target.copy()
    prediction[:, :3] = 999
    prediction[:, 8:] = 999
    prediction[:, :, 7:] = 999
    valid = np.arange(50)[None] < 8
    values = evaluation.window_metrics(prediction, target, valid, 3, np.ones(7), np.zeros(7))
    assert values[0, 0] == values[0, 1] == values[0, 2] == values[0, 3] == 0


def test_physical_joint_units_and_separate_gripper():
    target = np.zeros((1, 50, 32))
    prediction = target.copy()
    prediction[:, :, :6] = 2
    prediction[:, :, 6] = 1
    values = evaluation.window_metrics(prediction, target, np.ones((1, 50), bool), 0, np.full(7, 0.5), np.zeros(7))
    np.testing.assert_allclose(values[0, :6], [4, 1, 1, 4, 0.5, 0])
    np.testing.assert_allclose(values[0, 10:], 1)


def test_episode_tail_first_suffix_and_gripper_recall_counts():
    target = np.zeros((1, 50, 32))
    target[:, :4, 6] = 1
    prediction = target.copy()
    prediction[:, 3, :6] += 2
    prediction[:, 4, 6] = 1
    valid = np.arange(50)[None] < 5
    values = evaluation.window_metrics(prediction, target, valid, 3, np.ones(7), np.zeros(7))
    np.testing.assert_allclose(values[0, :6], [2, 2, 1, 4, 0.5, 0.5])
    np.testing.assert_array_equal(values[0, 6:10], [1, 1, 0, 1])


def test_noise_is_sample_identity_stable_and_seed_sensitive():
    a = evaluation.noise_for(42, 1, 100)
    np.testing.assert_array_equal(a, evaluation.noise_for(42, 1, 100))
    assert not np.array_equal(a, evaluation.noise_for(43, 1, 100))
    assert not np.array_equal(a, evaluation.noise_for(42, 2, 100))


def test_cached_anchors_reuse_episode_arrays(tmp_path, monkeypatch):
    """Dense anchors must not each retain a separate full-episode image array."""
    source = tmp_path / "episode.h5"
    source.write_bytes(b"fixed validation source")
    cache = tmp_path / "cache"
    cache.mkdir()
    episode_cache = cache / "episode_000.npz"
    np.savez(
        episode_cache,
        frames=np.arange(64),
        episode=np.asarray(0),
        image__base_0_rgb=np.arange(64 * 2 * 2 * 3).reshape(64, 2, 2, 3),
    )
    manifest = {
        "episodes": [
            {
                "episode": 0,
                "source": str(source),
                "source_bytes": source.stat().st_size,
                "source_mtime_ns": source.stat().st_mtime_ns,
                "cache": str(episode_cache),
            }
        ]
    }
    (cache / "sample_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(evaluation, "OUT", tmp_path)
    _, samples = evaluation.cache_samples(64)
    assert len(samples) == 64
    assert samples[0]["image__base_0_rgb"].base is samples[63]["image__base_0_rgb"].base
    np.testing.assert_array_equal(samples[63]["image__base_0_rgb"], np.arange(64 * 12).reshape(64, 2, 2, 3)[63])
