"""Bounded nominal inertial feedforward, excluding gravity and static load.

Reads accepted trajectory derivatives, never XR buttons or raw action
differences. The contribution is exactly zero at a zero-velocity/acceleration
reference. URDF dynamics are a nominal model, not identified actuator dynamics.
"""
import numpy as np
import pinocchio as pin


class InertialFeedforward:
    def __init__(self, model, *, gain=.7, torque_limits=(1.5,1.5,1.5,.3,.3,.3)):
        limits=np.asarray(torque_limits,float)
        if (model.nq!=8 or model.nv!=8 or not np.isfinite(gain) or not 0<gain<=1
                or limits.shape!=(6,) or not np.isfinite(limits).all() or np.any(limits<=0)):
            raise ValueError('Invalid inertial feedforward configuration')
        self.model=model;self.data=model.createData();self.gain=float(gain)
        self.torque_limits=limits.copy();self.reset()

    def reset(self):
        self.applied=np.zeros(6);self.raw=np.zeros(6);self.scale=1.;self.fault=None

    def torque(self, q, v_ref, a_ref):
        self.applied[:]=0.
        if self.fault is not None:return self.applied.copy()
        values=[np.asarray(x,float).reshape(-1) for x in (q,v_ref,a_ref)]
        if any(x.shape!=(6,) for x in values) or not np.isfinite(np.r_[*values]).all():
            self.fault='Invalid inertial feedforward input';return self.applied.copy()
        q,v,a=values
        if not np.any(v) and not np.any(a):
            self.raw[:]=0.;self.scale=1.;return self.applied.copy()
        try:
            q8=np.r_[q,0.,0.];v8=np.r_[v,0.,0.];a8=np.r_[a,0.,0.]
            # RNEA - gravity retains full six-axis inertial/Coriolis coupling.
            force=pin.rnea(self.model,self.data,q8,v8,a8).copy()
            gravity=pin.computeGeneralizedGravity(self.model,self.data,q8).copy()
            self.raw=self.gain*(force-gravity)[:6]
            if not np.isfinite(self.raw).all():raise ValueError('Nonfinite inertial feedforward')
            self.scale=min(1.,1./max(1.,float(np.max(abs(self.raw)/self.torque_limits))))
            self.applied=self.raw*self.scale
        except Exception as error:
            self.fault=str(error);self.applied[:]=0.
        return self.applied.copy()

    def describe(self):
        return dict(type='bounded_nominal_inertial_feedforward',gain=self.gain,
            torque_limits_nm=self.torque_limits.tolist(),torque_nm=self.applied.tolist(),
            scale=self.scale,fault=self.fault,includes_gravity=False,uses_buttons=False,
            derivative_source='accepted_reference',identified_dynamics=False)
