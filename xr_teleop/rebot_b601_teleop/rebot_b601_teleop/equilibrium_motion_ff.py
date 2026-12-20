"""Bounded unloading of opposing equilibrium preload after a settled hold.

An existing non-gravity holding torque can oppose a new motion for part of
the previous static tracking error. Capture it only at a settled reference.
Reference velocity selects assistance direction. Measured departure retires
it, with a C1 envelope whose positive position slope is at most 0.25*Kp.
This explicitly budgeted position feedback has no integrator or button input.
A stop, reversal or consumed credit cannot resurrect the old force estimate.
"""
import numpy as np


class EquilibriumMotionFeedforward:
    def __init__(self,*,preload_limit_nm=1.74,rate_nm_s=8.,eps_v=.02,quiet_s=.2,
                 decay_source='measured',stiffness_fraction=.25):
        if not np.isfinite([preload_limit_nm,rate_nm_s,eps_v,quiet_s]).all() or min(preload_limit_nm,rate_nm_s,eps_v,quiet_s)<=0:
            raise ValueError('Invalid equilibrium preload configuration')
        self.limit=float(preload_limit_nm);self.rate=float(rate_nm_s);self.eps_v=float(eps_v);self.quiet_s=float(quiet_s)
        if decay_source!='measured' or not 0<stiffness_fraction<=.5:
            raise ValueError('Invalid equilibrium retirement configuration')
        self.decay_source=decay_source;self.stiffness_fraction=float(stiffness_fraction)
        self.reset()

    def reset(self):
        self.preload=np.zeros(6);self.reference=np.zeros(6);self.distance=np.ones(6)
        self.progress=np.zeros(6);self.applied=np.zeros(6);self.valid=False;self.fault=None
        self.measured_anchor=np.zeros(6);self.active=False
        self.quiet_elapsed=0.;self.quiet_reference=None;self.quiet_pose=None

    def invalidate(self):
        """Cancel a transient without hiding a latched calculation fault."""
        self.valid=False;self.active=False;self.applied[:]=0.
        self.quiet_elapsed=0.;self.quiet_reference=None;self.quiet_pose=None

    def capture(self,reference,preload,kp,measured_pose=None):
        values=[np.asarray(v,float) for v in (reference,preload,kp)]
        if any(v.shape!=(6,) for v in values) or not np.isfinite(np.r_[*values]).all() or np.any(values[2]<=0):
            self.fault='Invalid equilibrium capture';return
        reference,preload,kp=values
        measured=reference.copy() if measured_pose is None else np.asarray(measured_pose,float)
        if measured.shape!=(6,) or not np.isfinite(measured).all() or (measured_pose is None and self.decay_source=='measured'):
            self.fault='Measured equilibrium anchor required';return
        self.preload[:]=0.;self.preload[2]=np.clip(preload[2],-self.limit,self.limit)
        self.reference=reference.copy();self.measured_anchor=measured.copy()
        factor=1.5/self.stiffness_fraction
        self.distance=np.maximum(factor*abs(self.preload)/kp,2*25./65535)
        self.progress[:]=0.;self.applied[:]=0.;self.valid=True;self.active=False

    def observe(self,reference,reference_velocity,measured_pose,measured_velocity,holding_residual,kp,dt,*,ready=True):
        values=[np.asarray(v,float) for v in (reference,reference_velocity,measured_pose,measured_velocity,holding_residual,kp)]
        if any(v.shape!=(6,) for v in values) or not np.isfinite(np.r_[*values,dt]).all() or dt<=0:
            self.fault='Invalid equilibrium observation';return
        p,vr,q,v,residual,kp=values
        quiet=bool(ready and np.max(abs(vr))<1e-4 and np.max(abs(v))<.02)
        if quiet:
            if self.quiet_reference is None:
                self.quiet_reference=p.copy();self.quiet_pose=q.copy()
            quiet=bool(np.max(abs(p-self.quiet_reference))<1e-5 and np.max(abs(q-self.quiet_pose))<2*25./65535)
        if not quiet:
            self.quiet_elapsed=0.;self.quiet_reference=None;self.quiet_pose=None;return
        self.quiet_elapsed+=dt
        if self.quiet_elapsed>=self.quiet_s:self.capture(p,residual,kp,q)

    def torque(self,reference,reference_velocity,dt,measured_pose=None):
        p=np.asarray(reference,float);v=np.asarray(reference_velocity,float)
        if p.shape!=(6,) or v.shape!=(6,) or not np.isfinite(np.r_[p,v,dt]).all() or dt<=0:
            self.fault='Invalid equilibrium trajectory';self.applied[:]=0.;return self.applied.copy()
        if not self.valid or self.fault is not None:self.applied[:]=0.;return self.applied.copy()
        measured=p if measured_pose is None else np.asarray(measured_pose,float)
        if measured.shape!=(6,) or not np.isfinite(measured).all() or (measured_pose is None and self.decay_source=='measured'):
            self.fault='Measured preload progress required';self.applied[:]=0.;return self.applied.copy()
        opposite=-np.sign(self.preload[2])*v[2]>0.
        same_departure=np.sign(self.preload[2])*(measured[2]-self.measured_anchor[2])>2*25./65535
        if (self.active and not opposite) or (not self.active and same_departure):
            self.valid=False;self.progress[:]=1.;self.applied[:]=0.;return self.applied.copy()
        if opposite:self.active=True
        # Credit is consumed by departure in either direction. A later return
        # through this anchor cannot reapply an obsolete preload estimate.
        departure=measured-self.measured_anchor
        self.progress=np.maximum(self.progress,np.clip(abs(departure)/self.distance,0.,1.))
        x=self.progress;weight=(1-x)**2*(1+2*x)
        opposing=np.maximum(-np.sign(self.preload)*v,0.)
        desired=-self.preload*np.tanh(opposing/self.eps_v)*weight
        same=np.maximum(0.,self.applied*np.sign(desired))
        self.applied=np.sign(desired)*np.minimum(abs(desired),same+self.rate*dt)
        return self.applied.copy()

    def describe(self):
        return dict(type='bounded_equilibrium_preload_unloading',preload_nm=self.preload.tolist(),
            torque_nm=self.applied.tolist(),consumed_progress=self.progress.tolist(),valid=self.valid,fault=self.fault,
            preload_limit_nm=self.limit,rate_nm_s=self.rate,quiet_s=self.quiet_s,uses_buttons=False,
            retirement_source=self.decay_source,maximum_transient_position_slope_fraction_of_kp=self.stiffness_fraction,
            transient_uses_current_feedback=self.decay_source=='measured',physical_gravity_friction_split_identified=False)
