import argparse
import copy
import json
from pathlib import Path
import time

import jax
import numpy as np
from runtime_policy import make_policy, sample_observation, check_actions
from runtime_policy import ROOT
from robot_inference.tasks import activate_task


def main():
    p = argparse.ArgumentParser(
        description="Offline inference only; never controls hardware"
    )
    p.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--task', help='Language/checkpoint directory name')
    models = p.add_mutually_exclusive_group()
    models.add_argument('--model', choices=('baseline', 'rtc'), default='rtc')
    models.add_argument('--policy', dest='model', choices=('baseline', 'rtc'))
    p.add_argument('--rtc', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--rtc-method', choices=('auto', 'trained', 'inference'), default='auto')
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    activate_task(ROOT, args.task, recap=args.recap)
    start = time.monotonic()
    policy = make_policy(args.model, rtc=args.rtc, rtc_method=args.rtc_method)
    loaded = time.monotonic()
    obs = sample_observation()
    out = policy.infer(copy.deepcopy(obs))
    actions = check_actions(out)
    cold_done = time.monotonic()
    prefix_check = None
    if args.rtc:
        prefix = actions[:3].astype(np.float32)
        query = {**copy.deepcopy(obs), "rtc": {"delay": 3, "prefix": prefix}}
        if policy.metadata['execution']['rtc_method'] == 'inference':query['rtc']['previous_actions'] = actions[:20].copy()
        result = check_actions(policy.infer(query))
        np.testing.assert_array_equal(result[:3], prefix)
        prefix_check = "exact"
    begin = time.monotonic()
    check_actions(policy.infer(copy.deepcopy(obs)))
    elapsed = time.monotonic() - begin
    report = {
        "policy": args.model,
        "execution": policy.metadata['execution'],
        "load_seconds": loaded - start,
        "cold_infer_seconds": cold_done - loaded,
        "warm_infer_seconds": elapsed,
        "shape": list(actions.shape),
        "finite": True,
        "rtc_prefix_check": prefix_check,
        "device": str(jax.devices()[0]),
        "device_memory": jax.devices()[0].memory_stats(),
        "scope": "Offline sample; no hardware commands",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
