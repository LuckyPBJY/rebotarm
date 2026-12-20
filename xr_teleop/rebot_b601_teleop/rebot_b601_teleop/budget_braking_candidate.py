"""Offline candidate using the existing nominal sampled damping budget.

The original modal controller spends only the critical-damping part of its
gain/inertia-step budget. This candidate may use the remaining PSD budget for
robustly dissipative braking. It is not a physical inertia or delay certificate.
No default controller imports this module.
"""
import numpy as np
import pinocchio as pin

from .dissipative_braking_candidate import DissipativeBrakingCandidate


class BudgetBrakingCandidate(DissipativeBrakingCandidate):
    def __init__(self, baseline, **kwargs):
        super().__init__(baseline, **kwargs)
        self.nominal_mass = np.zeros((3, 3))
        self.budget_matrix = np.zeros((3, 3))
        self.budget_fault = None
        self.budget_selected = False
        self.increment_power_upper_bound_w = None

    @property
    def fault(self):
        return self.baseline.fault or self.budget_fault

    def reset(self):
        super().reset()
        self.nominal_mass[:] = 0.
        self.budget_matrix[:] = 0.
        self.budget_fault = None
        self.budget_selected = False
        self.increment_power_upper_bound_w = None

    def prepare(self, q, v_meas, kp, kd, dt):
        super().prepare(q, v_meas, kp, kd, dt)
        if self.fault is not None:
            self._fresh_prepare = False
            return
        try:
            mass = pin.crba(self.baseline.model, self.baseline.data,
                            np.r_[np.asarray(q, float), 0., 0.])[:3, :3].copy()
            mass = .5 * (mass + mass.T)
            eigenvalues, basis = np.linalg.eigh(mass)
            if not np.isfinite(eigenvalues).all() or eigenvalues.min() <= 1e-8:
                raise ValueError('Invalid nominal braking inertia')
            gains = np.minimum(self.baseline.gain_cap,
                               self.baseline.step_fraction * eigenvalues / dt)
            budget = (basis * gains) @ basis.T
            budget = .5 * (budget + budget.T)
            if np.linalg.eigvalsh(budget - self.baseline.matrix).min() < -1e-9:
                raise ValueError('Budget does not contain original modal damping')
            self.nominal_mass = mass
            self.budget_matrix = budget
        except Exception as error:
            self.budget_fault = type(error).__name__ + ':' + str(error)
            self._fresh_prepare = False

    def torque(self, v_ref):
        fresh = self._fresh_prepare
        original = super().torque(v_ref).copy()
        self.budget_selected = False
        self.increment_power_upper_bound_w = None
        if fresh and self.fault is None:
            velocity = self.baseline.raw_velocity[:3]
            raw = self.budget_matrix @ (np.asarray(v_ref, float)[:3] - velocity)
            raw /= max(1., float(np.max(abs(raw))) / self.baseline.torque_limit)
            difference = raw - original[:3]
            upper = float(raw @ velocity + abs(raw) @ self.uncertainty)
            increment_upper = float(difference @ velocity + abs(difference) @ self.uncertainty)
            self.increment_power_upper_bound_w = increment_upper
            # Both the resulting torque and the additional torque must be
            # dissipative over the declared one-code box. A larger budget is
            # never used to provide extra acceleration assistance.
            if upper < -1e-12 and increment_upper < -1e-12:
                original[:3] = raw
                self.budget_selected = True
                self.power_upper_bound_w = upper
        self.applied = original.copy()
        return original

    def describe(self):
        return {**super().describe(), 'budget_braking_candidate': dict(
            enabled=True, hardware_validated=False, nominal_inertia_qualified=False,
            budget_matrix=self.budget_matrix.tolist(),
            selected=self.budget_selected,
            increment_power_upper_bound_w=self.increment_power_upper_bound_w,
            fault=self.budget_fault, uses_buttons=False)}
