#!/usr/bin/env python3
"""User-authorized complete J3 trial; explicit reviewed execution only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.full_capture_probe import FullCaptureOwner
from rebot_b601_teleop.parameter_preserving_trial import ParameterPreservingDevice
from rebot_b601_teleop.trial_position_observer import PositionObserver, HEADER
from run_joint_identification import main


class Owner(FullCaptureOwner):
    def __init__(self, *args, **kwargs):
        args = (ParameterPreservingDevice(args[0]), *args[1:])
        super().__init__(*args, trace_path=OUTPUT / 'sdk_submissions.csv',
            review_path=TRACE_REVIEW, observation_path=OUTPUT / 'native_observations.csv',
            observation_review_path=FULL_REVIEW, **kwargs)
        from rebot_b601_teleop.async_telemetry import AsyncTelemetry
        self.positions = PositionObserver(self.dev._arm.arm._mm[self.dev._arm.arm._jn[2]],
            AsyncTelemetry(OUTPUT / 'output_positions.csv', HEADER, capacity=1024), self.clock_ns)

    def tick(self):
        start = self.clock_ns()
        if not self.release_requested.is_set() and self.positions.poll_error():
            self.fault('output_position_recording_fault:' + str(self.positions.poll_error()))
        super().tick()
        self.positions.observe(self, start)
        self.snapshot.update(position_register_queries=self.positions.count,
            position_register_failures=self.positions.failures,
            position_register_slots_skipped=self.positions.skipped,
            position_register_max_duration_ms=self.positions.max_duration_ns / 1e6)

    def _release(self):
        super()._release()
        self.positions.writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--trace-review', type=Path, required=True)
    parser.add_argument('--full-review', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parsed, remaining = parser.parse_known_args()
    if any(arg.startswith('--') and '--execute'.startswith(arg.split('=')[0]) for arg in remaining):
        raise ValueError('Use the exact --execute flag through the reviewed execution gate')
    trace = json.loads(parsed.trace_review.read_text())
    full = json.loads(parsed.full_review.read_text())
    if trace.get('schema') != 'sdk_trace_source_review_v1' or full.get('schema') != 'full_capture_probe_review_v1':
        raise ValueError('Reviewed trace and full-capture sources required')
    for review in (trace, full):
        for path, expected in review['source_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError('Reviewed source changed: ' + path)
        if hashlib.sha256(parsed.plan.read_bytes()).hexdigest() != review['baseline_plan_sha256']:
            raise ValueError('Baseline plan differs from review')
    if parsed.execute and not (full.get('live_trial_allowed') is True
            and full.get('user_authorized_complete_data_trial') is True
            and full.get('speed_threshold_action') == 'record_during_sampling'):
        raise ValueError('Explicit user-authorized complete data trial review required; no motor bus opened')
    if parsed.execute:
        remaining.append('--execute')
    OUTPUT, TRACE_REVIEW, FULL_REVIEW = parsed.output, parsed.trace_review, parsed.full_review
    sys.argv = [sys.argv[0], '--plan', str(parsed.plan), '--output', str(parsed.output), *remaining]
    main(owner_factory=Owner)
