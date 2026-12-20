#!/usr/bin/env python3
"""Opt-in baseline probe with per-axis SDK call intervals; dry-run by default.

Retains the existing exclusive bus, supported enable/start/release protocol.
Historical designs never trigger automatic transitions or robot movement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.sdk_submission_trace import TraceProbeOwner
from run_joint_identification import main


class Owner(TraceProbeOwner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, trace_path=TRACE_PATH, review_path=REVIEW_PATH, **kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--trace-review', type=Path, required=True)
    parsed, remaining = parser.parse_known_args()
    review = json.loads(parsed.trace_review.read_text())
    if review.get('schema') != 'sdk_trace_source_review_v1':
        raise ValueError('Missing reviewed SDK trace source manifest')
    for path, expected in review['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('SDK trace reviewed source changed: ' + path)
    if hashlib.sha256(parsed.plan.read_bytes()).hexdigest() != review['baseline_plan_sha256']:
        raise ValueError('SDK trace baseline plan differs from reviewed preflight')
    TRACE_PATH = parsed.output / 'sdk_submissions.csv'
    REVIEW_PATH = parsed.trace_review
    sys.argv = [sys.argv[0], '--plan', str(parsed.plan), '--output', str(parsed.output), *remaining]
    main(owner_factory=Owner)
