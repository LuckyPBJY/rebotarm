"""Inference-only I/O deadline and immutable snapshot delivery checks.

The accepted recorder/SDK reader stays unchanged. Its native attempts retain
their original timeout, freshness and decoder-skew checks. A completed I/O batch
must arrive before the aggregate I/O deadline. Metadata assembly has a separate
bounded allowance, and sample age is checked again immediately before delivery.
"""
from dataclasses import dataclass, fields

import numpy as np

from rebot_b601_teleop.feedback_acquisition import FeedbackFrame


METADATA_BUDGET_NS = 1_000_000
RETRYABLE = frozenset(('native_status_1', 'not_all_axes_fresh', 'host_deadline_exceeded',
                      'decoder_skew_exceeded', 'cache_age_upper_bound_exceeded'))


@dataclass(frozen=True)
class DeliveredFeedbackFrame(FeedbackFrame):
    acquisition_io_end_ns: int = 0
    acquisition_deadline_ns: int = 0
    metadata_budget_ns: int = METADATA_BUDGET_NS
    attempt_boundary_wall_ns: tuple = ()
    attempt_boundary_cpu_ns: tuple = ()

    def __post_init__(self):
        # NativeFeedbackReader already owns/froze these snapshots. Sharing an
        # owned readonly array avoids a second copy of every field on every
        # control tick. Mutable inputs still get an owned immutable snapshot.
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray) and (value.flags.writeable or not value.flags.owndata):
                value = value.copy()
                value.setflags(write=False)
                object.__setattr__(self, name, value)


class InferenceFeedbackReader:
    """At most two native requests; no interpolation or automatic motion resume."""
    def __init__(self, reader):
        if reader.total_timeout_us is None:
            raise ValueError('Inference feedback delivery requires an explicit aggregate I/O budget')
        self.reader = reader
        self.reads = self.retries = self.rejected = self.metadata_after_io_deadline = 0
        self.last_anomaly = None

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def describe(self):
        return dict(self.reader.describe(), delivery_policy=self.runtime_status())

    def runtime_status(self):
        return dict(policy='io_deadline_then_bounded_fresh_snapshot_delivery',
                    io_attempt_budget_us=self.reader.timeout_us,
                    io_total_budget_us=self.reader.total_timeout_us,
                    metadata_budget_us=METADATA_BUDGET_NS//1000,
                    delivery_maximum_age_us=self.reader.timeout_us,
                    decoder_skew_budget_us=self.reader.skew_us,
                    maximum_attempts=2, observations_interpolated=False,
                    reads=self.reads, retries=self.retries, rejected=self.rejected,
                    metadata_after_io_deadline=self.metadata_after_io_deadline,
                    last_anomaly=self.last_anomaly)

    def _native_metrics(self):
        boundary = getattr(self.reader, '_read', None)
        return (int(getattr(boundary, 'last_wall_ns', 0)),
                int(getattr(boundary, 'last_cpu_ns', 0)))

    def read(self, controller, motor_ids):
        reader = self.reader
        first = reader._read_once(controller, motor_ids)
        metrics = [self._native_metrics()]
        deadline = first.read_start_ns + reader.total_timeout_us*1000
        now = int(reader._clock_ns())
        final = first
        attempts = (first,)
        if not first.complete and set(first.issues) <= RETRYABLE and now < deadline:
            remaining = (deadline-now)//1000
            if remaining >= 1:
                second = reader._read_once(controller, motor_ids,
                    timeout_us=min(reader.timeout_us, remaining), deadline_ns=deadline)
                if second is not None:
                    final = second
                    attempts = (first, second)
                    metrics.append(self._native_metrics())
        values = {field.name: getattr(final, field.name) for field in fields(FeedbackFrame)}
        values.update(attempts=attempts, acquisition_start_ns=first.read_start_ns,
                      acquisition_io_end_ns=final.read_end_ns, acquisition_deadline_ns=deadline,
                      attempt_boundary_wall_ns=tuple(m[0] for m in metrics),
                      attempt_boundary_cpu_ns=tuple(m[1] for m in metrics))
        result = DeliveredFeedbackFrame(**values)
        # Include native-reader parsing and immutable-envelope assembly in the
        # metadata budget; never hide a Python/OS stall behind an old I/O stamp.
        delivered = int(reader._clock_ns())
        issues = list(final.issues)
        if final.read_end_ns >= deadline:
            issues.append('acquisition_deadline_exceeded')
        if delivered < final.read_end_ns or delivered-final.read_end_ns > METADATA_BUDGET_NS:
            issues.append('feedback_metadata_deadline_exceeded')
        if final.complete and (np.any(final.decoded_time_lower_ns < 0)
                or np.any(final.decoded_time_upper_ns > delivered)
                or np.any(delivered-final.decoded_time_lower_ns > reader.timeout_us*1000)):
            issues.append('feedback_delivery_age_exceeded')
        object.__setattr__(result, 'acquisition_end_ns', delivered)
        object.__setattr__(result, 'issues', tuple(dict.fromkeys(issues)))
        object.__setattr__(result, 'complete', bool(final.complete and not issues))
        self.reads += 1
        self.retries += int(len(attempts) > 1)
        self.rejected += int(not result.complete)
        self.metadata_after_io_deadline += int(result.complete and delivered >= deadline)
        if len(attempts) > 1 or not result.complete:
            self.last_anomaly = dict(complete=result.complete, issues=result.issues,
                io_ms=(final.read_end_ns-first.read_start_ns)/1e6,
                total_ms=(delivered-first.read_start_ns)/1e6,
                metadata_ms=(delivered-final.read_end_ns)/1e6,
                attempts=[dict(host_ms=(a.read_end_ns-a.read_start_ns)/1e6,
                               native_ms=a.native_elapsed_ns/1e6,
                               boundary_wall_ms=m[0]/1e6, boundary_cpu_ms=m[1]/1e6,
                               complete=a.complete, status=a.status, issues=a.issues)
                          for a,m in zip(attempts, metrics)])
        return result
