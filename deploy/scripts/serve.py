import argparse
import copy
import gc
import json
import time

import jax
import numpy as np
from runtime_policy import make_policy, sample_observation, check_actions
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from robot_inference.tasks import activate_task
from runtime_policy import ROOT


def main():
    p = argparse.ArgumentParser(
        description="JAX joint-space inference server; no robot SDK or motion commands"
    )
    models = p.add_mutually_exclusive_group()
    models.add_argument('--model', choices=('baseline', 'rtc'), default='rtc')
    models.add_argument('--policy', dest='model', choices=('baseline', 'rtc'), help='Legacy model-selection alias')
    p.add_argument('--rtc', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--rtc-method', choices=('auto', 'trained', 'inference'), default='auto')
    p.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--task', help='Language/checkpoint directory name')
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--num-steps", type=int, default=10)
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or args.num_steps < 1:
        p.error("Invalid port or number of denoising steps")
    activate_task(ROOT, args.task, recap=args.recap)
    policy = make_policy(args.model, args.num_steps, rtc=args.rtc, rtc_method=args.rtc_method)
    obs = sample_observation()
    start = time.monotonic()
    actions = check_actions(policy.infer(copy.deepcopy(obs)))
    warmup_ms = []
    if args.rtc:
        for _ in range(10):
            prefix = actions[:10].astype(np.float32)
            query = {**copy.deepcopy(obs), "rtc": {"delay": 10, "prefix": prefix}}
            if policy.metadata['execution']['rtc_method'] == 'inference':
                query['rtc']['previous_actions'] = actions[:20].astype(np.float32)
            begin = time.monotonic()
            actions = check_actions(policy.infer(query))
            warmup_ms.append((time.monotonic()-begin)*1000)
            np.testing.assert_array_equal(actions[:10], prefix)
    # The model/import graph lives for the service lifetime. Keep transient
    # request GC enabled without repeatedly traversing the whole loaded model.
    gc.collect()
    gc.freeze()
    print(
        json.dumps(
            {
                "event": "warmup_complete",
                "policy": args.model,
                "execution": policy.metadata['execution'],
                "seconds": time.monotonic() - start,
                "rtc_warmup_ms": warmup_ms,
                "device_memory": jax.devices()[0].memory_stats(),
                "gc": {"static_heap_frozen": True, "automatic_gc_enabled": gc.isenabled(),
                       "frozen_objects": gc.get_freeze_count()},
            }
        ),
        flush=True,
    )
    # The health endpoint becomes available only AFTER both inference signatures are warm.
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
