"""Robot-independent JAX pi05 RTC entry points; no robot SDK is imported."""

import argparse
import dataclasses
import json
import pathlib

from openpi.policies.robot_adapter import RobotSpec
from openpi.training.rtc_config import build_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "stats", "train", "serve"))
    parser.add_argument("--robot", required=True, type=pathlib.Path)
    parser.add_argument("--repo-id", help="Existing local LeRobot v2 dataset repo id (train split only)")
    parser.add_argument("--base-params", default="~/.cache/openpi/openpi-assets/checkpoints/pi05_base/params")
    parser.add_argument("--max-delay", type=int, default=10, help="Inclusive maximum delay in controller steps")
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--exp-name", default="rtc")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fsdp-devices", type=int, default=1)
    parser.add_argument("--assets-dir", default="./assets")
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-steps", type=int, default=10)
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.fsdp_devices, args.num_steps) < 1 or args.workers < 0:
        parser.error("batch size, steps, fsdp devices and sampling steps must be positive; workers >= 0")
    spec = RobotSpec.load(args.robot)
    cfg = build_config(
        spec,
        repo_id=args.repo_id or "DATA_NOT_CONNECTED",
        base_params=args.base_params,
        max_delay=args.max_delay,
        horizon=args.horizon,
        lora=args.lora,
        exp_name=args.exp_name,
        batch_size=args.batch_size,
        steps=args.steps,
        workers=args.workers,
        fsdp_devices=args.fsdp_devices,
        assets_dir=args.assets_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
    )
    if args.command == "check":
        print(
            json.dumps(
                {
                    "robot": spec.to_dict(),
                    "model": dataclasses.asdict(cfg.model),
                    "dataset": args.repo_id,
                    "base_params_exist": pathlib.Path(args.base_params).expanduser().is_dir(),
                    "norm_assets": str(cfg.assets_dirs / spec.name),
                    "delay_coverage_seconds": args.max_delay / spec.control_hz,
                },
                indent=2,
            )
        )
        return
    if args.command in ("train", "stats") and not args.repo_id:
        parser.error("--repo-id is required; no data is downloaded or selected automatically")
    if args.command == "stats":
        from openpi.shared import normalize
        from openpi.training import data_loader

        data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
        dataset = data_loader.create_torch_dataset(data_cfg, cfg.model.action_horizon, cfg.model)
        dataset = data_loader.TransformedDataset(dataset, data_cfg.data_transforms.inputs)
        stats = {key: normalize.RunningStats() for key in ("state", "actions")}
        for i in range(len(dataset)):
            sample = dataset[i]
            stats["state"].update(sample["state"][None])
            valid_actions = sample["actions"][~sample["action_is_pad"]]
            stats["actions"].update(valid_actions)
        output = cfg.assets_dirs / spec.name
        output.mkdir(parents=True, exist_ok=True)
        normalize.save(output, {k: s.get_statistics() for k, s in stats.items()})
        print(f"Saved train-only normalization stats to {output}")
    elif args.command == "train":
        if not pathlib.Path(args.base_params).expanduser().is_dir() and not args.resume:
            parser.error("Local base params not found; weights will not be downloaded automatically")
        if not (cfg.assets_dirs / spec.name / "norm_stats.json").is_file():
            parser.error("Compute this robot's training normalization statistics with the stats command first")
        import train

        train.main(cfg)
    else:
        if args.checkpoint is None or not args.checkpoint.is_dir():
            parser.error("serve requires --checkpoint pointing to a local trained RTC checkpoint")
        from openpi.policies import policy_config
        from openpi.serving import websocket_policy_server

        policy = policy_config.create_trained_policy(cfg, args.checkpoint, sample_kwargs={"num_steps": args.num_steps})
        websocket_policy_server.WebsocketPolicyServer(
            policy,
            host=args.host,
            port=args.port,
            metadata=policy.metadata,
        ).serve_forever()


if __name__ == "__main__":
    main()
