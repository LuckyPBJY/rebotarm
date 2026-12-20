"""Opt-in translational velocity-error damping for J2/J3 coordination.

The Cartesian error is mapped through one measured-pose Jacobian. The resulting
joint matrix is PSD and the fresh velocity error always sets torque direction.
The combined optional host damping is bounded in the nominal mass metric.
No button inputs, goal clipping, observed-state interpolation or integral term.
"""
import numpy as np
import pinocchio as pin


class TaskVelocityFeedback:
    def __init__(self,model,frame_name='gripper_tcp',*,damping=120.,step_fraction=.25,
                 native_damping_fraction=.8,torque_limit=2.,velocity_tau=.02):
        if (model.nq!=8 or model.nv!=8 or not np.isfinite([damping,step_fraction,native_damping_fraction,torque_limit,velocity_tau]).all()
                or min(damping,step_fraction,torque_limit,velocity_tau)<=0 or step_fraction>.8
                or not 0<=native_damping_fraction<=.8):
            raise ValueError('Invalid task velocity feedback configuration')
        self.model=model;self.data=model.createData();self.frame_id=model.getFrameId(frame_name)
        if self.frame_id>=model.nframes:raise ValueError('Missing task feedback frame')
        self.damping=float(damping);self.step_fraction=float(step_fraction)
        self.native_damping_fraction=float(native_damping_fraction)
        self.torque_limit=float(torque_limit);self.velocity_tau=float(velocity_tau);self.reset()

    def reset(self):
        self.matrix=np.zeros((3,3));self.raw_velocity=np.zeros(6);self.filtered_velocity=np.zeros(6)
        self.applied=np.zeros(6);self.raw=np.zeros(6);self.budget_scale=0.;self.force_scale=1.
        self.fault=None;self.initialized=False

    def prepare(self,q,v_meas,dt,existing_matrix=None,native_kd=None):
        q=np.asarray(q,float);v=np.asarray(v_meas,float)
        previous=np.zeros((3,3)) if existing_matrix is None else np.asarray(existing_matrix,float)
        kd=np.ones(3)*5. if native_kd is None else np.asarray(native_kd,float)
        if (q.shape!=(6,) or v.shape!=(6,) or previous.shape!=(3,3)
                or kd.shape!=(3,) or np.any(kd<0) or np.any(kd>5)
                or not np.isfinite(np.r_[q,v,previous.ravel(),kd,dt]).all() or dt<=0):
            self.fault='Invalid task feedback state';self.matrix[:]=0.;return
        self.raw_velocity=v.copy()
        if not self.initialized:self.filtered_velocity=v.copy();self.initialized=True
        else:self.filtered_velocity-=np.expm1(-dt/self.velocity_tau)*(v-self.filtered_velocity)
        if self.fault is not None:return
        try:
            q8=np.r_[q,0.,0.]
            mass=pin.crba(self.model,self.data,q8)[:3,:3].copy();mass=.5*(mass+mass.T)
            jac=pin.computeFrameJacobian(self.model,self.data,q8,self.frame_id,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3,:3].copy()
            # Restrict the added coordination torque to J2/J3. J1 and the
            # wrist keep their existing control law and torque budgets.
            jac[:,0]=0.;wanted=self.damping*(jac.T@jac)
            # The motor's internal velocity damping acts throughout the
            # interval. A mass-only explicit-Euler budget discards that known
            # dissipation, especially in light task modes. Reserve a bounded
            # share of native Kd as well; validate the combined sampled loop
            # under mass and host-delay uncertainty, never just this matrix.
            remaining=self.step_fraction*mass/dt+self.native_damping_fraction*np.diag(kd)-.5*(previous+previous.T)
            eigen,basis=np.linalg.eigh(remaining)
            if np.min(eigen)<=1e-9:raise ValueError('No positive nominal host damping budget')
            inverse=(basis*(1./np.sqrt(eigen)))@basis.T
            strength=float(np.max(np.linalg.eigvalsh(inverse@wanted@inverse)))
            self.budget_scale=min(1.,1./max(1.,strength))
            self.matrix=wanted*self.budget_scale
            if not np.isfinite(self.matrix).all():raise ValueError('Nonfinite task damping matrix')
        except Exception as error:
            self.fault=str(error);self.matrix[:]=0.

    def torque(self,v_ref):
        v_ref=np.asarray(v_ref,float)
        if v_ref.shape!=(6,) or not np.isfinite(v_ref).all():raise ValueError('Invalid task reference velocity')
        raw=self.matrix@(v_ref[:3]-self.raw_velocity[:3])
        filtered=self.matrix@(v_ref[:3]-self.filtered_velocity[:3])
        magnitude=float(raw@raw)
        alpha=0. if magnitude<=1e-20 else float(np.clip(filtered@raw/magnitude,0.,1.))
        result=alpha*raw;self.force_scale=min(1.,self.torque_limit/max(self.torque_limit,float(np.max(abs(result)))))
        self.raw=np.r_[raw,np.zeros(3)];self.applied=np.r_[result*self.force_scale,np.zeros(3)]
        return self.applied.copy()

    def describe(self):
        return dict(type='j2_j3_translational_velocity_error',matrix=self.matrix.tolist(),
            damping_Ns_m=self.damping,combined_host_step_fraction=self.step_fraction,
            native_damping_budget_fraction=self.native_damping_fraction,
            torque_limit_nm=self.torque_limit,torque_nm=self.applied.tolist(),fault=self.fault,
            velocity_tau_s=self.velocity_tau,budget_scale=self.budget_scale,force_scale=self.force_scale,
            uses_buttons=False,uses_position_integral=False,hardware_validated=False)
