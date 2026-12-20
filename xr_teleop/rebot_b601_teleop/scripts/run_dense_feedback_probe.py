#!/usr/bin/env python3
"""Baseline J3 probe with extra native observations; dry-run by default."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.dense_feedback_probe import DenseFeedbackProbeOwner
from run_joint_identification import main


class Owner(DenseFeedbackProbeOwner):
    probe_joint_order = (2,)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, trace_path=OUTPUT / 'sdk_submissions.csv',
            review_path=TRACE_REVIEW, observation_path=OUTPUT / 'native_observations.csv',
            observation_review_path=DENSE_REVIEW, **kwargs)

    def _geometry_result(self):
        old = self.probe
        super()._geometry_result()
        if self.probe is not None and self.probe is not old:
            self.probe.legs = tuple(leg for leg in self.probe.legs if leg.joint == 2)

    def _record(self, *args):
        super()._record(*args)
        self.snapshot['planned_legs'] = 8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--trace-review', type=Path, required=True)
    parser.add_argument('--dense-review', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parsed, remaining = parser.parse_known_args()
    trace = json.loads(parsed.trace_review.read_text())
    dense = json.loads(parsed.dense_review.read_text())
    if trace.get('schema') != 'sdk_trace_source_review_v1' or dense.get('schema') != 'dense_feedback_probe_review_v1':
        raise ValueError('Reviewed baseline trace and dense feedback sources required')
    for review in (trace, dense):
        for path, expected in review['source_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError('Reviewed source changed: ' + path)
        if hashlib.sha256(parsed.plan.read_bytes()).hexdigest() != review['baseline_plan_sha256']:
            raise ValueError('Baseline plan differs from reviewed preparation')
    if parsed.execute and dense.get('live_trial_allowed') is not True:
        raise ValueError('Dense feedback is prepared for offline review only; no motor bus opened')
    if parsed.execute:
        remaining.append('--execute')
    OUTPUT, TRACE_REVIEW, DENSE_REVIEW = parsed.output, parsed.trace_review, parsed.dense_review
    sys.argv = [sys.argv[0], '--plan', str(parsed.plan), '--output', str(parsed.output), *remaining]
    main(owner_factory=Owner)
