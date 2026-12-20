"""Opt-in extra native observations between existing50Hz control ticks.

One motor owner and one serial reader. Healthy intermediate observations never
step a controller or submit MIT commands. Original snapshot/attempt provenance
is written separately; no synthetic time grid or state interpolation is used.
The extra bus load and physical sample bandwidth still need live qualification.
"""
from pathlib import Path
import hashlib
import json

import numpy as np

from . import config as C
from .feedback_record import FEEDBACK_SPEC, feedback_snapshot
from .joint_identification import validate_feedback
from .mit_delivery import DELIVERY_SPEC, delivery_snapshot
from .sdk_submission_trace import TraceProbeOwner


def _fields(prefix, spec):
    return [prefix + name + (str(j + 1) if shape else '')
            for name, (shape, _) in spec.items() for j in range(shape[0] if shape else 1)]


OBSERVATION_FIELDS = [
    'observation_id', 'role', 'host_log_ns', 'control_rows', 'phase', 'reason',
    'motors_enabled', 'observation_current', 'sdk_events_at_log_time',
    *[f'temperature_{kind}{j}' for kind in ('mos', 'rotor') for j in range(1, 8)],
    *_fields('feedback_', FEEDBACK_SPEC), *_fields('submission_at_log_', DELIVERY_SPEC),
]
OBSERVATION_HEADER = ','.join(OBSERVATION_FIELDS) + '\n'


def _values(snapshot, spec):
    return [format(float(value), '.17g') if np.issubdtype(dtype, np.floating) else int(value)
            for name, (_, dtype) in spec.items() for value in np.asarray(snapshot[name]).reshape(-1)]


class DenseFeedbackProbeOwner(TraceProbeOwner):
    extra_csv_columns = TraceProbeOwner.extra_csv_columns + (
        'dense_observation_rows', 'dense_midpoints_skipped',
    )

    def __init__(self, *args, observation_path, observation_review_path=None, observation_writer_factory=None,
                 midpoint_wait=None, **kwargs):
        path = Path(observation_path)
        metadata_path = path.with_suffix('.manifest.json')
        if path.exists() or metadata_path.exists():
            raise ValueError('Refuse to overwrite original dense observations')
        if observation_writer_factory is None:
            from .async_telemetry import AsyncTelemetry
            observation_writer_factory = AsyncTelemetry
        self.observation_rows = 0
        self.midpoints_skipped = 0
        self.previous_observation = None
        self.observation_writer = None
        self.midpoint_wait = midpoint_wait
        super().__init__(*args, **kwargs)
        try:
            self.observation_writer = observation_writer_factory(path, OBSERVATION_HEADER, capacity=1024)
            metadata = dict(schema='dense_native_observations_v1',
                nominal_control_hz=50, nominal_healthy_observation_hz=100,
                midpoint_offset_s=.01, native_bandwidth_physically_qualified=False,
                no_extra_mit_during_healthy_midpoints=True,
                sample_times='Original host decoder/read epochs; no motor hardware timestamp is asserted.',
                submission_time='Submission state/event count at log time; may follow this row native observation. Pair using sdk_submissions.csv call intervals.',
                skipped_midpoints='Recorded as counters; never backfilled with cached or synthetic observations.',
                faults='Existing thresholds; immediate supported hold, no automatic disable/re-enable.',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                review=None if observation_review_path is None else dict(
                    path=str(Path(observation_review_path).resolve()),
                    sha256=hashlib.sha256(Path(observation_review_path).read_bytes()).hexdigest()))
            with metadata_path.open('x') as stream:
                stream.write(json.dumps(metadata, indent=2) + '\n')
        except BaseException:
            self.sdk_trace.detach()
            self.sdk_trace.writer.close()
            if self.observation_writer is not None:
                self.observation_writer.close()
            raise

    def _read(self):
        fresh = super()._read()
        if fresh and self.previous_observation is not None:
            previous = self.previous_observation
            if (self.frame.read_end_ns <= previous.read_end_ns
                    or np.any(self.frame.sequence <= previous.sequence)):
                self.fault('dense_feedback_not_advancing')
                return False
        return fresh

    def _observe(self, role, fresh):
        frame = self.attempt
        feedback = feedback_snapshot(frame, fault=not fresh)
        delivery = delivery_snapshot(self.history if self.history.state else None,
            gripper_requested=self.enabled,
            gripper_accepted=getattr(self.transport, '_mit_gripper_accepted', False))
        row = [self.observation_rows + 1, role, self.clock_ns(), self.rows,
               self.phase, (self.reason or '').replace(',', ';').replace('\n', ' '),
               int(self.enabled), int(fresh), self.sdk_trace.observed]
        row += [format(float(value), '.17g')
                for field in ('temperature_mos', 'temperature_rotor')
                for value in (getattr(frame, field) if frame is not None else np.full(7, np.nan))]
        row += _values(feedback, FEEDBACK_SPEC) + _values(delivery, DELIVERY_SPEC)
        if fresh:
            self.previous_observation = self.frame
        if not self.observation_writer.submit(row):
            self.fault('dense_observation_recording_fault:' + str(self.observation_writer.error))
            return False
        self.observation_rows += 1
        return True

    def _enable(self):
        if self.observation_writer.error:
            raise RuntimeError('Dense observation writer unavailable before enable')
        return super()._enable()

    def _intermediate_reason(self, fresh):
        if not fresh:
            return 'dense_feedback_unavailable'
        reason = validate_feedback(self.frame, self.clock_ns())
        if reason:
            return reason
        q, v, torque = self.frame.position[:6], self.frame.velocity[:6], self.frame.torque[:6]
        if np.any(q < C.ARM_LOWER) or np.any(q > C.ARM_UPPER):
            return 'physical_joint_bound'
        if np.max(abs(v)) > self.settings.measured_speed_rad_s:
            return 'measured_speed'
        if np.any(abs(torque) > np.r_[24., 24., 24., 6., 6., 6.]):
            return 'measured_torque'
        if self.command is not None and np.max(abs(self.command.pos - q)) > self.settings.tracking_error_rad:
            return 'tracking_error'
        if self.probe is not None and self.probe.index < len(self.probe.legs):
            joint = self.probe.legs[self.probe.index].joint
            other = np.arange(6) != joint
            if np.max(abs(q[other] - self.probe.center[other])) > self.settings.other_joint_drift_rad:
                return 'other_joint_drift'
        return None

    def _fault_hold_now(self, reason, fresh):
        self.fault(reason)
        # Explicit supported RELEASE always wins over another protective send.
        if self.release_requested.is_set():
            self._release()
            return
        if self.enabled:
            now = self.clock_ns()
            dt = .02 if self.last_ns is None else (now - self.last_ns) * 1e-9
            try:
                self._send(self._supported_hold(dt, fresh), dt)
            except Exception as error:
                self.fault('dense_supported_hold_send:' + type(error).__name__ + ':' + str(error))
            self._probe_control_dt = float('nan')
            self._record(now, dt, fresh)

    def tick(self):
        start = self.clock_ns()
        if (not self.released and not self.release_failed and not self.release_requested.is_set()
                and self.observation_writer.error):
            self.fault('dense_observation_recording_fault:' + str(self.observation_writer.error))
        super().tick()
        if self.released or self.release_failed:
            return
        fresh = bool(self.snapshot.get('observation_current', False))
        if not self._observe('control_snapshot', fresh):
            self._fault_hold_now('dense_observation_recording_fault', fresh)
            return
        if not self.enabled or self.phase not in ('awaiting_start', 'checking_live_path', 'sampling'):
            return
        due = start + 10_000_000
        remaining = (due - self.clock_ns()) * 1e-9
        if remaining <= 0:
            self.midpoints_skipped += 1
            return
        # Event.wait is interruptible by RELEASE. Tests inject a fake clock wait.
        wait = self.midpoint_wait or self.release_requested.wait
        wait(remaining)
        if self.release_requested.is_set():
            self._release()
            return
        if self.clock_ns() < due or self.clock_ns() >= start + 20_000_000:
            self.midpoints_skipped += 1
            return
        fresh = self._read()
        if self.release_requested.is_set():
            self._release()
            return
        reason = self._intermediate_reason(fresh)
        if not self._observe('intermediate_native', fresh):
            reason = reason or 'dense_observation_recording_fault'
        if reason:
            self._fault_hold_now(reason, fresh)

    def _extra_record_values(self):
        return super()._extra_record_values() + (self.observation_rows, self.midpoints_skipped)

    def _release(self):
        # Parent disables before closing either writer; no automatic unload.
        super()._release()
        if self.observation_writer is not None:
            try:
                self.observation_writer.close()
            except Exception as error:
                self.snapshot['dense_writer_close_error'] = str(error)
