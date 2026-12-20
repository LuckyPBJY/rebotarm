"""Offline-only low-speed friction and velocity-feedback candidates.

No hardware profile or model loader selects these classes. Static/kinetic
parameters must be qualified before a physical trial; a local fit is insufficient
for global use. Targets, measured states, Kp and motion limits are unchanged.
"""
import numpy as np
from .motion_friction import MotionFriction


class LowSpeedFrictionCandidate(MotionFriction):
    def __init__(self,baseline,*,kinetic_j3,static_j3,coverage=.85,
                 velocity_width=.02,reference_width=.005):
        if (not np.isfinite([kinetic_j3,static_j3,coverage,velocity_width,reference_width]).all()
                or not 0<kinetic_j3<=static_j3<=5. or min(velocity_width,reference_width)<=0):
            raise ValueError('Invalid local friction candidate')
        self.static_excess=np.zeros(6);self.static_excess[2]=static_j3-kinetic_j3
        self.velocity_width=float(velocity_width)
        coulomb=baseline.coulomb.copy();coulomb[2]=kinetic_j3
        super().__init__(coulomb,coverage=coverage,rate=baseline.rate,transfer_rate=baseline.transfer_rate,
            eps_v=reference_width,transfer_enabled=baseline.transfer_enabled,
            load_coefficient=baseline.load_coefficient,retire_static_share=True,
            rate_policy='force_slew_zero_velocity_reset')

    def reset(self):
        super().reset();self.measured_velocity=np.zeros(6)

    def observe_velocity(self,measured_velocity):
        value=np.asarray(measured_velocity,float)
        if value.shape!=(6,) or not np.isfinite(value).all():raise ValueError('Invalid observed velocity')
        self.measured_velocity=value.copy();super().observe_velocity(value)

    def desired_dynamic(self,v_ref,amax,static_ceiling):
        effective=self.effective_coulomb+self.static_excess*np.exp(-(self.measured_velocity/self.velocity_width)**2)
        amplitude=np.maximum(self.coverage*effective-static_ceiling,0.)
        return self.guard_scale*np.where(self.mask,amplitude*np.tanh(v_ref/self.eps_v),0.)

    def describe(self):
        return {**super().describe(),'offline_candidate':True,'hardware_validated':False,
            'static_excess_nm':self.static_excess.tolist(),'velocity_width_rad_s':self.velocity_width,
            'qualification_scope':'J3 near the measured probe pose; J2 policy is not hardware qualified'}


class AdditionalJ3VelocityFeedback:
    """Optional bounded J3 velocity-error damping around the existing modal law."""
    def __init__(self,baseline,gain,torque_limit=2.):
        if not np.isfinite([gain,torque_limit]).all() or gain<0 or torque_limit<=0:raise ValueError('Invalid damping')
        self.baseline=baseline;self.gain=float(gain);self.torque_limit=float(torque_limit)
        self.reset()

    @property
    def fault(self):return self.baseline.fault

    def reset(self):
        self.baseline.reset();self.measured_velocity=np.zeros(6);self.applied=np.zeros(6)

    def prepare(self,q,v_meas,kp,kd,dt):
        value=np.asarray(v_meas,float)
        if value.shape!=(6,) or not np.isfinite(value).all():raise ValueError('Invalid observed velocity')
        self.baseline.prepare(q,v_meas,kp,kd,dt)
        self.measured_velocity=value.copy()

    def torque(self,v_ref):
        v_ref=np.asarray(v_ref,float)
        if v_ref.shape!=(6,) or not np.isfinite(v_ref).all():raise ValueError('Invalid reference velocity')
        result=self.baseline.torque(v_ref).copy()
        result[2]+=np.clip(self.gain*(v_ref[2]-self.measured_velocity[2]),-self.torque_limit,self.torque_limit)
        self.applied=result.copy();return result

    def describe(self):
        return {**self.baseline.describe(),'offline_extra_J3_damping':self.gain,
            'extra_torque_limit_nm':self.torque_limit,'hardware_validated':False}
