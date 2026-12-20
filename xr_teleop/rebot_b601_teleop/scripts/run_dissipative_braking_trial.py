#!/usr/bin/env python3
"""Opt-in J3-only braking characterization; baseline gains and guards retained."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.sdk_submission_trace import TraceProbeOwner
from rebot_b601_teleop.dissipative_braking_candidate import DissipativeBrakingCandidate
from run_joint_identification import main


def prepare(controller):
    review = json.loads(BRAKE_REVIEW.read_text())
    if not review['original_modal_reconstruction_passed']:
        raise ValueError('Original recorded modal torque was not reproduced')
    for path, expected in review['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Braking review source changed: ' + path)
    controller.velocity_feedback = DissipativeBrakingCandidate(controller.velocity_feedback)
    return dict(kind='guarded_J3_dissipative_braking_characterization', hardware_validated=False,
                live_trial_allowed=True, physical_model_used_for_approval=False,
                offline_review=str(BRAKE_REVIEW), offline_review_sha256=hashlib.sha256(BRAKE_REVIEW.read_bytes()).hexdigest(),
                unchanged=['Kp', 'Kd', 'Ki', 'friction', 'gravity', 'trajectory limits', 'physical guards'],
                source_files=[str(PACKAGE / 'rebot_b601_teleop/dissipative_braking_candidate.py'),
                              str(PACKAGE / 'rebot_b601_teleop/sdk_submission_trace.py')])


class Owner(TraceProbeOwner):
    probe_joint_order = (2,)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, trace_path=TRACE_PATH, review_path=TRACE_REVIEW, **kwargs)

    def _geometry_result(self):
        previous = self.probe
        super()._geometry_result()
        if self.probe is not None and self.probe is not previous:
            if self.probe.phase != 'baseline':
                raise RuntimeError('Subset is allowed only before probe motion')
            legs = tuple(leg for leg in self.probe.legs if leg.joint == 2)
            if len(legs) != 8:
                raise RuntimeError('Expected both directions and speeds for J3')
            self.probe.legs = legs

    def _record(self, *args):
        super()._record(*args)
        self.snapshot['planned_legs'] = 8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--brake-review', type=Path, required=True)
    parser.add_argument('--trace-review', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args, remaining = parser.parse_known_args()
    trace = json.loads(args.trace_review.read_text())
    if trace.get('schema') != 'sdk_trace_source_review_v1':
        raise ValueError('Missing trace source review')
    for path, expected in trace['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Trace source changed: ' + path)
    if hashlib.sha256(args.plan.read_bytes()).hexdigest() != trace['baseline_plan_sha256']:
        raise ValueError('Trace baseline plan differs from reviewed plan')
    BRAKE_REVIEW, TRACE_REVIEW = args.brake_review, args.trace_review
    TRACE_PATH = args.output / 'sdk_submissions.csv'
    sys.argv = [sys.argv[0], '--plan', str(args.plan), '--output', str(args.output), *remaining]
    main(owner_factory=Owner, controller_prepare=prepare)
