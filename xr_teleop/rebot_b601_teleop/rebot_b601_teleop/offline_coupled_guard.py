"""Offline-only coupled acceleration guard experiment; no runtime entry selects it.

Retains the existing physical buffer and one-sided drive caps, and projects
the full torque vector onto model-based boundary acceleration constraints.
This is not a hardware invariance guarantee: model/friction/sample uncertainty
must be checked separately, including actual positions at every plant substep.
"""
import numpy as np
from scipy.optimize import minimize,LinearConstraint,Bounds
from .continuous_limit_guard import ContinuousLimitGuard


class CoupledGuardInfeasible(RuntimeError):pass


class CoupledAccelerationGuard(ContinuousLimitGuard):
    def __init__(self,lower,upper,margin,lead,torque_limits,*,inertia_scales=(.7,1.3)):
        super().__init__(lower,upper,margin,lead,inward_reserve=True)
        self.torque_limits=np.asarray(torque_limits,float).copy()
        self.inertia_scales=np.asarray(inertia_scales,float).copy()
        if (self.torque_limits.shape!=self.lower.shape or np.any(self.torque_limits<=0)
                or not np.isfinite(self.torque_limits).all() or self.inertia_scales.ndim!=1
                or not len(self.inertia_scales) or np.any(self.inertia_scales<=0)
                or not np.isfinite(self.inertia_scales).all()):raise ValueError('Invalid coupled guard limits')
        self.prepared=False;self.last={}

    def prepare(self,mass,gravity,coriolis,velocity,dt,*,activation=1.):
        n=len(self.lower);mass=np.asarray(mass,float)
        gravity,coriolis,velocity=[np.asarray(x,float) for x in (gravity,coriolis,velocity)]
        if (mass.shape!=(n,n) or any(x.shape!=(n,) for x in (gravity,coriolis,velocity))
                or not np.isfinite(np.r_[mass.ravel(),gravity,coriolis,velocity,dt,activation]).all()
                or dt<=0 or not 0<=activation<=1 or not np.allclose(mass,mass.T,atol=1e-10,rtol=0)):
            raise ValueError('Invalid coupled guard state')
        np.linalg.cholesky(mass)
        self.mass=mass.copy();self.inverse_mass=np.linalg.solve(mass,np.eye(n))
        self.gravity=gravity.copy();self.coriolis=coriolis.copy();self.velocity=velocity.copy();self.dt=float(dt)
        self.gravity_reference=gravity*activation;self.reserve_activation=float(activation);self.prepared=True

    def apply(self,p,v,q,kp,kd_effective,ff):
        _,diagnostic=super().apply(p,v,q,kp,kd_effective,ff)
        p,v,q,kp,kd,ff=[np.asarray(x,float) for x in (p,v,q,kp,kd_effective,ff)]
        near_lower=q-self.lower<=2*self.margin;near_upper=self.upper-q<=2*self.margin
        if not np.any(near_lower|near_upper):
            self.last=dict(active=False,solver_iterations=0,maximum_constraint_violation=0.)
            return ff.copy(),diagnostic
        if not self.prepared:raise RuntimeError('Prepare coupled dynamics before applying guard')
        vm=self.velocity;period=self.dt;limit=self.torque_limits
        # Effective motor gains, not an unclipped host KD request.
        nondamping=kp*(p-q)+kd*v;pd=nondamping-kd*vm
        low=np.maximum.reduce([-limit,-limit-pd,diagnostic['drive_lower']-nondamping])
        high=np.minimum.reduce([limit,limit-pd,diagnostic['drive_upper']-nondamping])
        if np.any(low>high+1e-10):raise CoupledGuardInfeasible('No payload fits drive/motor bounds')
        # Existing stiffness and measured inertia set the boundary response;
        # cap its sampled bandwidth. No target or legal travel is changed.
        omega=np.minimum(np.sqrt(kp/np.diag(self.mass)),.5/period)
        dl=q-self.lower;du=self.upper-q
        lower=-omega**2*dl-2*omega*vm;upper=omega**2*du-2*omega*vm
        lower=np.maximum(lower,2*(-dl-period*vm)/period**2)
        upper=np.minimum(upper,2*(du-period*vm)/period**2)
        # Next-step velocity must also fit the same first-order boundary cone.
        lower=np.maximum(lower,(-omega*dl-(1+omega*period)*vm)/(period+.5*omega*period**2))
        upper=np.minimum(upper,(omega*du-(1+omega*period)*vm)/(period+.5*omega*period**2))
        rows=[];rhs=[]
        for scale in self.inertia_scales:
            inv=self.inverse_mass/scale
            free=inv@(pd-self.gravity)-self.inverse_mass@self.coriolis
            rows.extend(inv[near_upper]);rhs.extend(upper[near_upper]-free[near_upper])
            rows.extend(-inv[near_lower]);rhs.extend(-lower[near_lower]+free[near_lower])
        A=np.asarray(rows);b=np.asarray(rhs);scaled=A*limit
        norms=np.linalg.norm(scaled,axis=1);An=scaled/norms[:,None];bn=b/norms
        target=ff/limit;initial=np.clip(target,low/limit,high/limit)
        if np.all(A@(initial*limit)<=b+1e-10):
            result=initial;iterations=0
        else:
            solved=minimize(lambda x:.5*float((x-target)@(x-target)),initial,
                jac=lambda x:x-target,method='SLSQP',bounds=Bounds(low/limit,high/limit),
                constraints=LinearConstraint(An,-np.inf,bn),options=dict(ftol=1e-12,maxiter=100))
            if not solved.success:raise CoupledGuardInfeasible(str(solved.message))
            result=solved.x;iterations=int(solved.nit)
        safe=result*limit
        violation=max(0.,float(np.max(A@safe-b)),float(np.max(low-safe)),float(np.max(safe-high)))
        if violation>1e-7:raise CoupledGuardInfeasible(f'Constraint residual{violation}')
        diagnostic.update(drive_after=nondamping+safe,correction=safe-ff,
                          coupled_acceleration_lower=lower,coupled_acceleration_upper=upper)
        self.last=dict(active=True,solver_iterations=iterations,maximum_constraint_violation=violation,
            model_acceleration=self.inverse_mass@(pd+safe-self.gravity-self.coriolis),
            lower=lower.copy(),upper=upper.copy(),active_lower=near_lower.copy(),active_upper=near_upper.copy())
        return safe,diagnostic
