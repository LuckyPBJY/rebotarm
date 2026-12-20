"""Offline opt-in braking candidate. No normal profile selects this module.

Retain the existing modal matrix and torque cap. A fresh prepared sample may
bypass scalar attenuation only when the full raw torque is dissipative over
a declared velocity-code uncertainty box. This is a sampled command-law
property, not a certificate of delayed physical closed-loop stability.
"""
import numpy as np

from .modal_velocity_feedback import ModalVelocityFeedback


class DissipativeBrakingCandidate:
    def __init__(self, baseline, *, velocity_code_uncertainty=20. / 4095.):
        if not isinstance(baseline, ModalVelocityFeedback):
            raise TypeError('Candidate requires the original modal feedback')
        uncertainty = np.broadcast_to(np.asarray(velocity_code_uncertainty, float), (3,)).copy()
        if not np.isfinite(uncertainty).all() or np.any(uncertainty < 0):
            raise ValueError('Invalid velocity-code uncertainty')
        self.baseline = baseline
        self.uncertainty = uncertainty
        self.applied = np.zeros(6)
        self._fresh_prepare = False
        self.full_brake_selected = False
        self.power_upper_bound_w = None

    @property
    def fault(self):
        return self.baseline.fault

    def reset(self):
        self.baseline.reset()
        self.applied[:] = 0.
        self._fresh_prepare = False
        self.full_brake_selected = False
        self.power_upper_bound_w = None

    def prepare(self, q, v_meas, kp, kd, dt):
        self._fresh_prepare = False
        self.baseline.prepare(q, v_meas, kp, kd, dt)
        self._fresh_prepare = self.baseline.fault is None

    def torque(self, v_ref):
        original = self.baseline.torque(v_ref).copy()
        fresh, self._fresh_prepare = self._fresh_prepare, False
        self.full_brake_selected = False
        self.power_upper_bound_w = None
        if fresh and self.fault is None:
            error = np.asarray(v_ref, float)[:3] - self.baseline.raw_velocity[:3]
            raw = self.baseline.matrix @ error
            raw /= max(1., float(np.max(abs(raw))) / self.baseline.torque_limit)
            upper = float(raw @ self.baseline.raw_velocity[:3] + abs(raw) @ self.uncertainty)
            self.power_upper_bound_w = upper
            if upper < -1e-12:
                original[:3] = raw
                self.full_brake_selected = True
        self.applied = original.copy()
        return original

    def describe(self):
        return {**self.baseline.describe(), 'torque_nm': self.applied.tolist(),
                'dissipative_braking_candidate': dict(
                    enabled=True, hardware_validated=False,
                    velocity_code_uncertainty_rad_s=self.uncertainty.tolist(),
                    one_torque_evaluation_per_fresh_prepare=True,
                    full_brake_selected=self.full_brake_selected,
                    sampled_power_upper_bound_w=self.power_upper_bound_w,
                    uses_buttons=False)}
