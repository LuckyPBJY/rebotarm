"""Bounded, disabled-only whole-group feedback admission before enabling.

No device imports or writes. Runtime feedback readers and their limits are not
changed. Rejected startup snapshots are discarded, never combined or published.
"""
import json
from pathlib import Path
import time

import numpy as np


AXES = ('J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'gripper')
TRANSIENT = frozenset(('native_status_1', 'missing_or_invalid_samples',
    'unknown_cache_provenance', 'not_all_axes_fresh', 'host_deadline_exceeded',
    'decoder_skew_exceeded', 'cache_age_upper_bound_exceeded',
    'acquisition_deadline_exceeded', 'feedback_metadata_deadline_exceeded',
    'feedback_delivery_age_exceeded'))


class StartupFeedbackError(RuntimeError):
    def __init__(self, report):
        self.report = report
        last = report['attempts'][-1] if report['attempts'] else {}
        super().__init__('Disabled startup feedback rejected: '+report['reason']+
            '; invalid='+str(last.get('invalid_axes', []))+
            '; stale='+str(last.get('stale_axes', []))+
            '; issues='+str(last.get('issues', [])))


def _axes(mask):
    return [name for name, bad in zip(AXES, mask) if bad]


def _describe(frame):
    result = dict(complete=bool(frame.complete), status=int(frame.status),
        issues=list(frame.issues), host_ms=(frame.read_end_ns-frame.read_start_ns)/1e6,
        native_ms=frame.native_elapsed_ns/1e6,
        invalid_axes=_axes(~frame.valid), stale_axes=_axes(~frame.fresh),
        unknown_axes=_axes((frame.sequence == 0) | (frame.decoded_time_lower_ns < 0)),
        request_error_axes=_axes(frame.request_error | ~frame.request_submitted),
        sequence=[int(v) for v in frame.sequence],
        motor_status=[int(v) for v in frame.motor_status])
    if frame.attempts:
        result['native_attempts'] = [_describe(a) for a in frame.attempts]
    return result


class StartupFeedbackReader:
    """Temporary startup wrapper. Each read must independently qualify."""
    def __init__(self, reader, *, is_disabled, clock_ns=time.monotonic_ns,
                 sleep=time.sleep):
        self.reader, self.is_disabled = reader, is_disabled
        self.clock_ns, self.sleep = clock_ns, sleep
        self.reports = []

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def read(self, controller, motor_ids):
        start = self.clock_ns()
        deadline = start + 200_000_000
        report = dict(start_mono_ns=start, window_ms=200, maximum_attempts=5,
                      motor_ids=list(map(int, motor_ids)), attempts=[], accepted=False)
        self.reports.append(report)

        def fail(reason):
            report.update(reason=reason, elapsed_ms=(self.clock_ns()-start)/1e6)
            raise StartupFeedbackError(report)

        if len(motor_ids) != 7:
            fail('Expected all seven axes in one group')
        for index in range(5):
            if not self.is_disabled():
                fail('Device is enabled; startup retry is forbidden')
            if self.clock_ns() >= deadline:
                fail('Startup collection window exhausted')
            try:
                frame = self.reader.read(controller, motor_ids)
            except Exception as error:
                report['reader_error'] = str(error)
                fail('Feedback reader raised; no blind retry')
            report['attempts'].append(_describe(frame))
            if not self.is_disabled():
                fail('Device enabled during startup acquisition')
            if len(frame.position) != 7 or len(frame.motor_status) != 7:
                fail('Invalid feedback axis layout')
            # Reject any observed enabled/fault state, including partial batches.
            known = frame.valid | (frame.sequence > 0)
            if np.any(known & (frame.motor_status != 0)):
                fail('Observed enabled or faulted motor; no automatic recovery')
            values = np.column_stack((frame.position, frame.velocity, frame.torque,
                                      frame.temperature_mos, frame.temperature_rotor))
            # Missing packets have no finite values and no decoder sequence.
            # Malformed packets must not be reclassified as startup cache misses.
            absent = (~frame.valid & (frame.sequence == 0)
                      & np.isnan(values).all(axis=1))
            if np.any(~frame.valid & ~absent) or np.any(frame.valid & ~np.isfinite(values).all(axis=1)):
                fail('Malformed or non-finite feedback')
            if np.any(frame.valid[:6] & (abs(frame.velocity[:6]) > .03)):
                fail('Arm is moving; disabled stationary admission required')
            if self.clock_ns() >= deadline:
                fail('Startup collection window exhausted')
            if (frame.complete and not frame.issues and frame.valid.all()
                    and frame.fresh.all() and np.all(frame.sequence > 0)):
                report.update(accepted=True, reason='Complete fresh disabled feedback',
                              elapsed_ms=(self.clock_ns()-start)/1e6)
                return frame
            if not frame.issues or not set(frame.issues) <= TRANSIENT:
                fail('Non-retryable feedback fault')
            if index == 4:
                fail('Startup attempt limit exhausted')
            remaining = deadline-self.clock_ns()
            if remaining <= 20_000_000:
                fail('Startup collection window exhausted')
            self.sleep(.02)

    def write_diagnostics(self, path, *, phase):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as stream:
            for report in self.reports:
                event = dict(phase=phase, **report)
                line = json.dumps(event, ensure_ascii=False)
                stream.write(line+'\n')
                print('[startup feedback] '+line, flush=True)
        self.reports.clear()
