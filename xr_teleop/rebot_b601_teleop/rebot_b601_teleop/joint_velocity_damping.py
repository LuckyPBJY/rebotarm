"""Bounded extra J2/J3 velocity-error damping for explicit physical trials.

The motor protocol clips Kd to5. This optional software torque is recorded in
FF; no motor gain, observed state or target is replaced. Delayed-loop stability
still requires the independent movement guards and physical validation.
"""
import numpy as np


class JointVelocityDamping:
    def __init__(self,baseline,gain,*,axes=(1,2),limit=2.):
        if not np.isfinite([gain,limit]).all() or not 0<=gain<=5 or limit<=0:raise ValueError('Invalid reviewed damping gain')
        if not axes or len(set(axes))!=len(axes) or any(j not in range(6) for j in axes):raise ValueError('Invalid damping axes')
        self.baseline=baseline;self.gain=float(gain);self.axes=np.array(axes,dtype=int);self.limit=float(limit);self.reset()
    @property
    def fault(self):return self.baseline.fault
    def reset(self):
        self.baseline.reset();self.measured_velocity=np.zeros(6);self.applied=np.zeros(6)
    def prepare(self,q,v,kp,kd,dt):
        v=np.asarray(v,float)
        if v.shape!=(6,) or not np.isfinite(v).all():raise ValueError('Invalid damping feedback')
        self.baseline.prepare(q,v,kp,kd,dt);self.measured_velocity=v.copy()
    def torque(self,v_ref):
        v_ref=np.asarray(v_ref,float)
        if v_ref.shape!=(6,) or not np.isfinite(v_ref).all():raise ValueError('Invalid damping reference')
        result=self.baseline.torque(v_ref).copy()
        result[self.axes]+=np.clip(self.gain*(v_ref[self.axes]-self.measured_velocity[self.axes]),-self.limit,self.limit)
        self.applied=result.copy();return result
    def describe(self):
        return {**self.baseline.describe(),'software_damping_gain':self.gain,
            'software_damping_axes':(self.axes+1).tolist(),'software_damping_limit_nm':self.limit,'hardware_validated':False}
