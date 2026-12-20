"""Explicit one-off J3 data trial: speed diagnostic records without truncating.

Original controller/gains/targets and non-speed protections are unchanged.
This is user-authorized data collection, not a qualified controller repair.
"""
import numpy as np

from . import config as C
from .dense_feedback_probe import DenseFeedbackProbeOwner
from .joint_identification import JointProbe


class FullCaptureProbe(JointProbe):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.speed_diagnostic_control_frames = 0

    def _hold(self, reason):
        if (reason == 'measured_speed' and self.started and self.stop_reason is None
                and self.phase in ('baseline', 'move', 'dwell')):
            self.speed_diagnostic_control_frames += 1
            return
        super()._hold(reason)


class FullCaptureOwner(DenseFeedbackProbeOwner):
    probe_joint_order = (2,)
    extra_csv_columns = DenseFeedbackProbeOwner.extra_csv_columns + (
        'speed_diagnostic_control_frames', 'speed_diagnostic_native_events',
        'speed_diagnostic_native_frames', 'speed_diagnostic_peak_rad_s',
    )

    def __init__(self, *args, **kwargs):
        self.speed_diagnostic_native_events = 0
        self.speed_diagnostic_native_frames = 0
        self.speed_diagnostic_peak_rad_s = 0.
        self._speed_diagnostic_previous = False
        super().__init__(*args, **kwargs)

    def _geometry_result(self):
        # Same fresh-pose/geometry gates as ProbeOwner, with an explicit probe
        # type and the previously used eight J3 legs selected before START.
        if self.geometry_pending is None:
            return
        result = self.geometry.poll()
        if result is None:
            if self.clock_ns() - self.geometry_pending[1] > 5_000_000_000:
                self.fault('geometry_timeout')
            return
        if result.get('error') or result.get('issues'):
            self.fault('geometry_rejected:' + str(result))
            return
        checked = self.geometry_pending[0]
        if np.max(abs(self.frame.position[:6] - checked)) > np.radians(.05):
            if self.geometry_attempts >= 3:
                self.fault('pose_changed_during_geometry_check')
                return
            self.geometry_pending = (self.frame.position[:6].copy(), self.clock_ns())
            self.geometry_attempts += 1
            self.geometry.request(self.frame.position[:6], float(self.frame.position[6]))
            return
        self.probe = FullCaptureProbe(self.c, self.frame.position[:6], self.frame,
            self.clock_ns(), self.settings, history=self.history)
        self.probe.legs = tuple(leg for leg in self.probe.legs if leg.joint == 2)
        self.probe.start()
        self.geometry_pending = None
        self.phase = 'sampling'
        self._born_frame_ns = self.frame.read_end_ns

    def _intermediate_reason(self, fresh):
        reason = super()._intermediate_reason(fresh)
        active = (self.phase == 'sampling' and self.probe is not None
                  and self.probe.stop_reason is None and not self.stop_latched)
        if reason != 'measured_speed' or not active:
            return reason
        # Base returns at speed BEFORE these later checks. They must still run
        # when this one diagnostic is record-only, including simultaneous faults.
        q, torque = self.frame.position[:6], self.frame.torque[:6]
        if np.any(abs(torque) > np.r_[24., 24., 24., 6., 6., 6.]):
            return 'measured_torque'
        if self.command is not None and np.max(abs(self.command.pos - q)) > self.settings.tracking_error_rad:
            return 'tracking_error'
        if self.probe.index < len(self.probe.legs):
            joint = self.probe.legs[self.probe.index].joint
            other = np.arange(6) != joint
            if np.max(abs(q[other] - self.probe.center[other])) > self.settings.other_joint_drift_rad:
                return 'other_joint_drift'
        return None

    def _observe(self, role, fresh):
        if fresh and self.frame is not None:
            peak = float(np.max(abs(self.frame.velocity[:6])))
            self.speed_diagnostic_peak_rad_s = max(self.speed_diagnostic_peak_rad_s, peak)
            exceeded = peak > self.settings.measured_speed_rad_s
            if self.phase == 'sampling' and exceeded:
                self.speed_diagnostic_native_frames += 1
                if not self._speed_diagnostic_previous:
                    self.speed_diagnostic_native_events += 1
            self._speed_diagnostic_previous = exceeded
        return super()._observe(role, fresh)

    def _extra_record_values(self):
        return super()._extra_record_values() + (
            getattr(self.probe, 'speed_diagnostic_control_frames', 0),
            self.speed_diagnostic_native_events, self.speed_diagnostic_native_frames,
            format(self.speed_diagnostic_peak_rad_s, '.17g'))

    def _record(self, *args):
        super()._record(*args)
        self.snapshot.update(planned_legs=8, speed_threshold_action='record_during_sampling',
            speed_diagnostic_native_events=self.speed_diagnostic_native_events,
            speed_diagnostic_peak_rad_s=self.speed_diagnostic_peak_rad_s)
