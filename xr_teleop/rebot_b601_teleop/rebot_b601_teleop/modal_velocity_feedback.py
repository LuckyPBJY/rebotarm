"""Opt-in mass-modal velocity-error damping, independent of input source.

The first three axes share a model-dependent PSD correction to the existing
motor damping. A filtered velocity only modulates a nonnegative scalar gain;
the torque direction always uses the fresh velocity error. Thus at v_ref=0
the added torque cannot do positive work against the measured motor velocity.
No observed/recorded state is replaced or interpolated.
"""
import numpy as np
import pinocchio as pin


class ModalVelocityFeedback:
    def __init__(self,model,*,ratio=1.,gain_cap=5.,step_fraction=.25,
                 torque_limit=3.,velocity_tau=.02):
        if (model.nq!=8 or not np.isfinite([ratio,gain_cap,step_fraction,torque_limit,velocity_tau]).all()
                or min(ratio,gain_cap,step_fraction,torque_limit,velocity_tau)<=0):
            raise ValueError('Invalid modal velocity feedback configuration')
        self.model=model;self.data=model.createData()
        self.ratio=float(ratio);self.gain_cap=float(gain_cap);self.step_fraction=float(step_fraction)
        self.torque_limit=float(torque_limit);self.velocity_tau=float(velocity_tau)
        self.reset()

    def reset(self):
        self.matrix=np.zeros((3,3));self.raw_velocity=np.zeros(6);self.filtered_velocity=np.zeros(6)
        self.applied=np.zeros(6);self.fault=None;self.initialized=False

    def prepare(self,q,v_meas,kp,kd,dt):
        values=[np.asarray(x,float).reshape(-1) for x in (q,v_meas,kp,kd)]
        if (any(x.shape!=(6,) for x in values) or not np.isfinite(np.r_[*values,dt]).all() or dt<=0):
            self.fault='Invalid modal-feedback state';self.raw_velocity[:]=0.;self.filtered_velocity[:]=0.
            return
        q,v,kp,kd=values
        self.raw_velocity=v.copy()
        if not self.initialized:self.filtered_velocity=v.copy();self.initialized=True
        else:self.filtered_velocity+=-np.expm1(-float(dt)/self.velocity_tau)*(v-self.filtered_velocity)
        if self.fault is not None:return
        try:
            motor_kd=np.clip(kd[:3],0.,5.)
            if (np.any(kp[:3]<=0) or not np.allclose(kp[:3],kp[0],rtol=0,atol=1e-12)
                    or not np.allclose(motor_kd,motor_kd[0],rtol=0,atol=1e-12)):
                raise ValueError('Modal candidate requires uniform first-three-axis kp and effective kd')
            mass=pin.crba(self.model,self.data,np.r_[q,0.,0.])[:3,:3].copy()
            mass=.5*(mass+mass.T)
            eigenvalues,basis=np.linalg.eigh(mass)
            if not np.isfinite(eigenvalues).all() or np.min(eigenvalues)<=1e-8:
                raise ValueError('Invalid modal inertia')
            wanted=np.maximum(2*self.ratio*np.sqrt(kp[0]*eigenvalues)-motor_kd[0],0.)
            gains=np.minimum(wanted,np.minimum(self.gain_cap,self.step_fraction*eigenvalues/dt))
            matrix=(basis*gains)@basis.T
            if not np.isfinite(matrix).all():raise ValueError('Nonfinite modal damping')
            self.matrix=.5*(matrix+matrix.T)
        except Exception as error:
            # Retain the last PSD damping matrix; caller latches a powered hold.
            self.fault=str(error)

    def torque(self,v_ref):
        v_ref=np.asarray(v_ref,float).reshape(-1)
        if v_ref.shape!=(6,) or not np.isfinite(v_ref).all():raise ValueError('Invalid reference velocity')
        error=v_ref[:3]-self.raw_velocity[:3]
        raw=self.matrix@error
        filtered=self.matrix@(v_ref[:3]-self.filtered_velocity[:3])
        magnitude=float(raw@raw)
        alpha=0. if magnitude<=1e-20 else float(np.clip(filtered@raw/magnitude,0.,1.))
        result=alpha*raw
        result/=max(1.,float(np.max(abs(result)))/self.torque_limit)
        self.applied=np.r_[result,np.zeros(3)]
        return self.applied.copy()

    def describe(self):
        return dict(type='mass_modal_velocity_error',matrix=self.matrix.tolist(),
            torque_nm=self.applied.tolist(),fault=self.fault,ratio=self.ratio,gain_cap=self.gain_cap,
            step_fraction=self.step_fraction,torque_limit_nm=self.torque_limit,
            velocity_tau_s=self.velocity_tau,uses_buttons=False)
