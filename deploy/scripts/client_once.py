import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
from timed_client import TimedPolicyClient
from robot_inference.tasks import activate_task, task_fingerprint
from robot_inference.mode import validate_metadata


def main():
    parser = argparse.ArgumentParser(
        description="Websocket dry-run using a recorded observation; sends no robot commands"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument('--task')
    parser.add_argument(
        "--observation",
        type=Path,
        default=None,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    deployment = activate_task(Path(__file__).resolve().parents[1], args.task)
    with np.load(args.observation or deployment['sample_observation']) as f:
        observation = {k: np.asarray(f[k]) for k in f.files}
    observation['prompt'] = np.asarray(deployment['prompt'])
    with TimedPolicyClient(args.host, args.port, args.timeout) as client:
        if (client.metadata.get('task_name') != deployment['task_name']
                or client.metadata.get('task_fingerprint') != task_fingerprint(Path(__file__).resolve().parents[1])):
            raise ValueError('Connected server belongs to a different task/checkpoint')
        execution = client.metadata.get('execution', {})
        enabled = bool(execution.get('rtc_enabled'))
        validate_metadata(client.metadata, enabled, client.metadata['profile'],
                          execution.get('rtc_method', 'auto') if enabled else 'auto')
        first = client.infer(copy.deepcopy(observation))
        actions = np.asarray(first["actions"])
        assert actions.shape == (50, 7) and np.isfinite(actions).all()
        prefix_check = None
        latencies = []
        if client.metadata.get("rtc", {}).get("mode") in ('trained', 'inference'):
            prefix = actions[:3].astype(np.float32)
            query = {**copy.deepcopy(observation), "rtc": {"delay": 3, "prefix": prefix}}
            if client.metadata['rtc']['mode'] == 'inference':query['rtc']['previous_actions'] = actions[:20].copy()
            reply = client.infer(query)
            np.testing.assert_array_equal(np.asarray(reply["actions"])[:3], prefix)
            prefix_check = "exact"
        for _ in range(args.repeat):
            start = time.monotonic()
            out = client.infer(copy.deepcopy(observation))
            latencies.append(1000 * (time.monotonic() - start))
            assert np.asarray(out["actions"]).shape == (50, 7)
            assert np.isfinite(out["actions"]).all()
        report = {
            "metadata": client.metadata,
            "actions_shape": list(actions.shape),
            "finite": True,
            "rtc_prefix_check": prefix_check,
            "server_timing": first.get("server_timing"),
            "rpc_repeat": args.repeat,
            "roundtrip_ms": {
                "median": float(np.median(latencies)),
                "p95": float(np.quantile(latencies, 0.95)),
                "max": max(latencies),
            }
            if latencies
            else None,
            "scope": "RPC protocol dry-run, no robot SDK or hardware commands",
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
