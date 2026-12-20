"""Inference-only loader; the original model, transforms and RTC contract are reused."""

from dataclasses import dataclass, replace
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms
from openpi.models import model as model_lib
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from inference_rtc import RuntimePolicy
from robot_inference.mode import resolve_method, max_delay
from robot_inference.preflight import implementation_fingerprint
from robot_inference.tasks import load_deployment, task_fingerprint, recap_enabled
from robot_inference.recap import RecapTokenize, conditioning_metadata
from openpi.policies.robot_adapter import (
    RobotSpec,
    RobotInputs,
    RobotDelta,
    RobotOutputs,
)
from openpi.shared import normalize
from openpi.training import rtc_metadata

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RuntimeData:
    spec: RobotSpec

    def rtc_contract(self):
        return self.spec.to_dict()


def load_contract(policy_name):
    manifest = load_deployment(ROOT)
    if policy_name not in manifest["profiles"]:
        raise ValueError(f"Model {policy_name} is unavailable for this task")
    profile = manifest["profiles"][policy_name]
    spec = RobotSpec.load(ROOT / manifest["robot_config"])
    model = Pi0Config(**json.loads((ROOT / profile["model_config"]).read_text()))
    checkpoint = (ROOT / profile["checkpoint"]).resolve()
    cfg = SimpleNamespace(model=model, data=RuntimeData(spec))
    rtc_metadata.validate(checkpoint, cfg)
    stats_path = checkpoint / "assets" / spec.name / "norm_stats.json"
    if (
        hashlib.sha256(stats_path.read_bytes()).hexdigest()
        != profile["normalization_sha256"]
    ):
        raise ValueError("Checkpoint normalization differs from packaged contract")
    stats = normalize.load(stats_path.parent)
    if model.rtc_max_delay:
        rtc_metadata.validate_norm_stats(checkpoint, stats, spec.name)
    # Validate the immutable training contract first (including its original
    # punctuation), then derive runtime language from the selected directory.
    spec = replace(spec, default_prompt=manifest['prompt'])
    return manifest, profile, spec, model, checkpoint, stats


def make_transforms(spec, model, stats):
    # Exact PI05 ModelTransformFactory order: tokenize 7 real state values BEFORE padding to32.
    inputs = [
        lambda data: {**data, 'prompt': np.asarray(spec.default_prompt)},
        transforms.InjectDefaultPrompt(None),
        RobotInputs(spec),
        RobotDelta(spec),
        transforms.Normalize(stats, use_quantiles=True),
        transforms.InjectDefaultPrompt(spec.default_prompt),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(
            PaligemmaTokenizer(model.max_token_len),
            discrete_state_input=model.discrete_state_input,
        ),
        transforms.PadStatesAndActions(model.action_dim),
    ]
    if recap_enabled():
        token_index = next(i for i, value in enumerate(inputs) if isinstance(value, transforms.TokenizePrompt))
        if not model.pi05 or not model.discrete_state_input:
            raise ValueError("RECAP requires a pi05 discrete-state model")
        condition = load_deployment(ROOT)['advantage_condition']
        inputs[token_index] = RecapTokenize(inputs[token_index].tokenizer, condition)
    outputs = [
        transforms.Unnormalize(stats, use_quantiles=True),
        RobotDelta(spec, inverse=True),
        RobotOutputs(spec),
    ]
    return inputs, outputs


def sample_observation():
    deployment = load_deployment(ROOT)
    with np.load(deployment['sample_observation']) as data:
        result = {k: np.asarray(data[k]) for k in data.files}
    result['prompt'] = np.asarray(deployment['prompt'])
    return result


def make_policy(name="rtc", num_steps=10, *, rtc=True, rtc_method='auto'):
    method = resolve_method(name, rtc, rtc_method)
    if jax.default_backend() != "gpu" or jax.device_count() != 1:
        raise RuntimeError(
            "Inference requires exactly one JAX CUDA device; run doctor first"
        )
    manifest, profile, spec, model_cfg, checkpoint, stats = load_contract(name)
    inputs, outputs = make_transforms(spec, model_cfg, stats)
    params = model_lib.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    net = model_cfg.load(params)
    del params
    def transform_prefix(obs, prefix):
        canonical = RobotInputs(spec)(obs)
        canonical['actions'] = prefix.copy()
        canonical = RobotDelta(spec)(canonical)
        canonical = transforms.Normalize(stats, use_quantiles=True)(canonical)
        values = np.zeros((net.action_horizon, net.action_dim), dtype=np.float32)
        values[:len(prefix), :spec.action_dim] = canonical['actions']
        return values

    policy = RuntimePolicy(
        net,
        rtc_method=method, prefix_transform=transform_prefix,
        transforms=inputs,
        output_transforms=outputs,
        sample_kwargs={"num_steps": num_steps},
        metadata={
            **conditioning_metadata(recap_enabled(), manifest.get('advantage_condition')),
            "task_name": manifest['task_name'],
            "task_fingerprint": task_fingerprint(ROOT),
            "profile": name,
            "checkpoint_step": profile["step"],
            "engine": "jax",
            "action_space": "absolute_joint_positions",
            "state_key": spec.state_key,
            "camera_keys": list(spec.cameras.values()),
            "action_dim": spec.action_dim,
            "action_horizon": model_cfg.action_horizon,
            "control_hz": spec.control_hz,
            "prompt": spec.default_prompt,
            "training_rtc_max_delay": model_cfg.rtc_max_delay,
            "normalization_sha256": profile['normalization_sha256'],
            "device_kind": jax.devices()[0].device_kind,
            "implementation_fingerprint": implementation_fingerprint(ROOT),
            "driver_version": subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                '--format=csv,noheader'], text=True).strip(),
            "execution": {"rtc_enabled": method != 'none', "rtc_method": method,
                          "num_steps": num_steps, "guidance_cap": 5. if method == 'inference' else None},
        },
    )
    if method != 'none':
        policy.configure_rtc(
            transform_prefix,
            {
                "mode": method,
                "max_delay": max_delay(method),
                "action_horizon": net.action_horizon,
                "action_dim": spec.action_dim,
                "control_hz": spec.control_hz,
            },
        )
    return policy


def check_actions(result):
    actions = np.asarray(result["actions"])
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid action chunk: shape={actions.shape}")
    return actions
