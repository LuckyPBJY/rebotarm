#!/usr/bin/env python3
"""Explicit supervised-validation entry; model validation is strict by default."""
import argparse
from functools import partial
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tyro
import teleop_real
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--load-model', type=Path, required=True)
    parser.add_argument('--expected-load-model-hash', required=True)
    parser.add_argument('--supervised-model-validation', action='store_true')
    parser.add_argument('--progress-candidate',action='store_true')
    parser.add_argument('--finish-action-on-release',action='store_true')
    parser.add_argument('--tracking-response',action='store_true')
    parser.add_argument('--coordinated-execution',action='store_true')
    parser.add_argument('--a-return-to-zero',action='store_true')
    parser.add_argument('--friction-model',type=Path)
    parser.add_argument('--expected-friction-model-hash')
    args, remaining = parser.parse_known_args()
    controller_class=ContinuousLoadTestController
    if args.a_return_to_zero:
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        controller_class=FormalTeleopController
    teleop_real.RebotB601DMHardwareController = partial(controller_class,
        load_model_path=args.load_model, expected_model_hash=args.expected_load_model_hash,
        supervised_model_validation=args.supervised_model_validation,progress_candidate=args.progress_candidate,
        friction_model_path=args.friction_model,expected_friction_model_hash=args.expected_friction_model_hash,
        finish_action_on_release=args.finish_action_on_release,tracking_response=args.tracking_response,
        coordinated_execution=args.coordinated_execution)
    tyro.cli(teleop_real.main, args=remaining)
