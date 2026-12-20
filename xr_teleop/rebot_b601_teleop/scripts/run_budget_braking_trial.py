#!/usr/bin/env python3
"""Opt-in J3 braking-budget characterization; friction and native gains stay fixed."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.sdk_submission_trace import TraceProbeOwner
from rebot_b601_teleop.budget_braking_candidate import BudgetBrakingCandidate
from run_joint_identification import main


def prepare(controller):
    review = json.loads(ASSEMBLY_REVIEW.read_text())
    if not review['reproduction_passed'] or review['reproduction_gate'] != 1e-8:
        raise ValueError('Full original command assembly has not passed its unchanged gate')
    for path, expected in review['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Assembly review source changed: ' + path)
    if controller.motion_friction.rate_policy != 'velocity_envelope':
        raise ValueError('This trial retains the original friction policy')
    controller.velocity_feedback = BudgetBrakingCandidate(controller.velocity_feedback)
    return dict(kind='guarded_J3_nominal_budget_braking_characterization', hardware_validated=False,
                live_trial_allowed=True, physical_model_used_for_approval=False,
                offline_review=str(ASSEMBLY_REVIEW),
                offline_review_sha256=hashlib.sha256(ASSEMBLY_REVIEW.read_bytes()).hexdigest(),
                unchanged=['Kp', 'Kd', 'Ki', 'friction', 'gravity', 'trajectory limits', 'physical guards',
                           'modal gain cap', 'modal nominal inertia step cap', 'modal torque cap'],
                selected_shadow_mode='budget_braking',
                combined_friction_change_applied=False,
                source_files=[str(PACKAGE / 'rebot_b601_teleop/budget_braking_candidate.py'),
                              str(PACKAGE / 'rebot_b601_teleop/dissipative_braking_candidate.py'),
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
    parser.add_argument('--assembly-review', type=Path, required=True)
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
    ASSEMBLY_REVIEW, TRACE_REVIEW = args.assembly_review, args.trace_review
    TRACE_PATH = args.output / 'sdk_submissions.csv'
    sys.argv = [sys.argv[0], '--plan', str(args.plan), '--output', str(args.output), *remaining]
    main(owner_factory=Owner, controller_prepare=prepare)
