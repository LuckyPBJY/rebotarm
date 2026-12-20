"""Prepare and run the joint-space fruit demonstrations on one GPU per variant."""

import argparse
import dataclasses
import json
import pathlib

import numpy as np

from openpi.policies.robot_adapter import RobotSpec
from openpi.shared import normalize
from openpi.training.hdf5_joint_dataset import ACTION
from openpi.training.hdf5_joint_dataset import CAMERAS
from openpi.training.hdf5_joint_dataset import STATE
from openpi.training.hdf5_joint_dataset import Hdf5JointDataset
from openpi.training.rtc_config import build_config

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "session_20261111_024418"
RUN = ROOT / "runs/fruit_20261111"
HORIZON = 50
SPEC = RobotSpec(
    name="fruit_joints",
    state_dim=7,
    action_dim=7,
    control_hz=30,
    cameras=dict(zip(("base_0_rgb", "left_wrist_0_rgb"), CAMERAS, strict=True)),
    delta_state_indices=(0, 1, 2, 3, 4, 5, None),
    state_key=STATE,
    action_key=ACTION,
    default_prompt="pick fruits and put them in the basket",
)
NORM = RUN / "assets/pi05_fruit_joints/fruit_joints"


def prepare():
    ds = Hdf5JointDataset(DATA, HORIZON)
    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()
    for states, actions, valid in ds.joint_windows():
        state_stats.update(states.astype(np.float64))
        # Apply exactly the training transform before filtering episode padding.
        repeated_states = np.repeat(states, valid.sum(axis=1), axis=0)
        delta = actions[valid]
        for action_dim, state_dim in enumerate(SPEC.delta_state_indices):
            if state_dim is not None:
                delta[:, action_dim] -= repeated_states[:, state_dim]
        action_stats.update(delta.astype(np.float64))
    normalize.save(NORM, {"state": state_stats.get_statistics(), "actions": action_stats.get_statistics()})
    print(json.dumps({"episodes": len(ds.paths), "frames": len(ds), "norm_stats": str(NORM)}, indent=2))


def training_config(mode, batch_size, workers):
    config = build_config(
        SPEC,
        repo_id=DATA.name,
        base_params=ROOT / "resources/pi05_base/params",
        max_delay=10 if mode == "rtc" else 0,
        horizon=HORIZON,
        lora=True,
        exp_name=f"fruit_20261111_{mode}",
        batch_size=batch_size,
        workers=workers,
        assets_dir=str(RUN / "assets"),
        checkpoint_dir=str(RUN / "checkpoints"),
        resume=True,
    )
    return dataclasses.replace(
        config,
        name="pi05_fruit_joints",
        data=dataclasses.replace(config.data, hdf5_dir=str(DATA)),
        project_name="openpi",
        wandb_enabled=True,
        log_interval=20,
        save_interval=250,
        keep_period=2500,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check", "baseline", "rtc"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
        return
    cfg = training_config(args.command, args.batch_size, args.workers)
    if args.command == "check":
        from openpi.training import data_loader

        ds = Hdf5JointDataset(DATA, HORIZON)
        transformed = data_loader.transform_dataset(ds, cfg.data.create(cfg.assets_dirs, cfg.model))
        for index in (0, ds.ends[0] - 1, ds.ends[0], len(ds) - 1):
            sample = transformed[index]
            print(
                index,
                sample["state"].shape,
                sample["actions"].shape,
                int(sample["action_is_pad"].sum()),
                {k: v.shape for k, v in sample["image"].items()},
            )
        return
    if not (NORM / "norm_stats.json").is_file():
        parser.error("Run prepare before starting training")
    import jax
    import train

    if jax.default_backend() != "gpu" or jax.device_count() != 1:
        raise RuntimeError(f"Expected one visible GPU, got {jax.devices()}")
    train.main(cfg, run_until_stopped=True, log_camera_views=False)


if __name__ == "__main__":
    main()
