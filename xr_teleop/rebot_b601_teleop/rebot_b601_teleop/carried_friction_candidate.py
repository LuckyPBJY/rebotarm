"""Offline candidate for dissipative release of *labelled* carried friction.

Not selected by any hardware profile or loader. Only the bounded carried
friction share can be retired; the other load residual is left untouched.
The incremental correction opposes measured movement at a stationary reference.
This algebraic property does not establish delayed physical-loop stability.
"""
import numpy as np

from .motion_friction import MotionFriction


class DissipativeCarriedFriction(MotionFriction):
    def __init__(self, *args, stationary_reference_speed=.003,
                 measured_motion_speed=.03, **kwargs):
        if (not np.isfinite([stationary_reference_speed, measured_motion_speed]).all()
                or not 0 < stationary_reference_speed < measured_motion_speed):
            raise ValueError('Invalid motion thresholds')
        self.stationary_reference_speed = float(stationary_reference_speed)
        self.measured_motion_speed = float(measured_motion_speed)
        super().__init__(*args, **kwargs)

    @classmethod
    def from_baseline(cls, baseline):
        return cls(baseline.coulomb, coverage=baseline.coverage, rate=baseline.rate,
            transfer_rate=baseline.transfer_rate, eps_v=baseline.eps_v,
            transfer_enabled=baseline.transfer_enabled,
            load_coefficient=baseline.load_coefficient,
            retire_static_share=baseline.retire_static_share, rate_policy=baseline.rate_policy)

    def reset(self):
        super().reset()
        self.measured_velocity = np.zeros(6)
        self.released_this_frame = np.zeros(6)
        self.incremental_power = np.zeros(6)

    def observe_velocity(self, measured_velocity):
        velocity = np.asarray(measured_velocity, float)
        if velocity.shape != (6,) or not np.isfinite(velocity).all():
            raise ValueError('Six finite measured velocities required')
        self.measured_velocity = velocity.copy()
        super().observe_velocity(velocity)

    def retire(self, bias, residual_origin, residual_weights, enabled, v_ref,
               amax, static_ceiling, dt, load_rate):
        if not np.isfinite(dt) or not 0 < dt <= .06:
            raise ValueError('Invalid candidate control interval')
        result = super().retire(bias, residual_origin, residual_weights, enabled,
                                v_ref, amax, static_ceiling, dt, load_rate)
        stationary = abs(v_ref) <= self.stationary_reference_speed
        assisting_unwanted_motion = self.carried * self.measured_velocity > 0
        moving = abs(self.measured_velocity) > self.measured_motion_speed
        selected = self.mask & stationary & moving & assisting_unwanted_motion
        removed = np.where(selected, np.sign(self.carried) * np.minimum(
            abs(self.carried), self.transfer_rate * dt), 0.)
        self.carried -= removed
        # Retirement is permanent until a genuine new capture; stopped velocity
        # must not resurrect a retired share on the following baseline call.
        retained_weight = abs(self.carried) / np.maximum(abs(self.origin), 1e-12)
        self.weights = np.where(selected, np.minimum(self.weights, retained_weight), self.weights)
        self.released_this_frame = removed.copy()
        self.incremental_power = -removed * self.measured_velocity
        return result - removed

    def describe(self):
        return {**super().describe(), 'offline_candidate': True,
            'hardware_validated': False, 'stationary_reference_speed': self.stationary_reference_speed,
            'measured_motion_speed': self.measured_motion_speed,
            'released_this_frame_nm': self.released_this_frame.tolist(),
            'incremental_power_w': self.incremental_power.tolist()}
