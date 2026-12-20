"""Task-space acceleration proposal with bounded Ruckig continuation.

Each step first computes the existing valid native reference. A Cartesian
acceleration proposal can replace that sample only after its entire constant
jerk prefix and a newly calculated zero-speed terminal continuation validate.
Failure keeps the native sample. No robot feedback is interpolated or rebased.
"""
import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear, minimize, LinearConstraint, Bounds

from .synchronized_reference_shaper import SynchronizedReferenceShaper, ruckig_reference_state


class TaskSpaceReferenceShaper(SynchronizedReferenceShaper):
    def __init__(self,*args,model,frame_name,task_gain=15.,characteristic_length=.3,direction_guard=True,
                 joint_distance_guard=True,pose_progress_guard=False,
                 task_endpoint='filtered', direction_constraints=False, lookahead_s=0., **kwargs):
        super().__init__(*args,**kwargs)
        self.task_model=model;self.task_data=model.createData()
        self.task_frame=model.getFrameId(frame_name)
        if self.n!=6 or model.nq!=8 or self.task_frame>=model.nframes:
            raise ValueError('Task-space trial requires the six-axis/eight-coordinate robot model')
        self.task_gain=float(task_gain);self.characteristic_length=float(characteristic_length)
        self.direction_guard=bool(direction_guard)
        self.joint_distance_guard=bool(joint_distance_guard)
        self.pose_progress_guard=bool(pose_progress_guard)
        if task_endpoint not in ('filtered', 'requested'):
            raise ValueError('Invalid task endpoint')
        if not np.isfinite(lookahead_s) or lookahead_s < 0:
            raise ValueError('Invalid task lookahead')
        self.task_endpoint=task_endpoint
        self.direction_constraints=bool(direction_constraints)
        self.lookahead_s=float(lookahead_s)
        if not np.isfinite([task_gain,characteristic_length]).all() or min(task_gain,characteristic_length)<=0:
            raise ValueError('Task-space gains must be finite and positive')
        self.task_accepted=0;self.task_rejected=0

    def _pose(self,q):
        pin.framesForwardKinematics(self.task_model,self.task_data,np.r_[q,0.,0.])
        return self.task_data.oMf[self.task_frame].copy()

    def _prefix_valid(self,p,v,a,jerk,dt):
        for i in range(self.n):
            times=[0.,float(dt)]
            roots=np.roots([.5*jerk[i],a[i],v[i]]) if abs(jerk[i])>1e-14 else ([] if abs(a[i])<1e-14 else [-v[i]/a[i]])
            times += [float(np.real(r)) for r in roots if abs(np.imag(r))<1e-10 and 0<float(np.real(r))<dt]
            pp=[p[i]+v[i]*x+.5*a[i]*x*x+jerk[i]*x*x*x/6 for x in times]
            velocity_times=[0.,float(dt)]
            if abs(jerk[i])>1e-14 and 0<-a[i]/jerk[i]<dt:velocity_times.append(-a[i]/jerk[i])
            vv=[v[i]+a[i]*x+.5*jerk[i]*x*x for x in velocity_times]
            if min(pp)<self.lower[i]-1e-10 or max(pp)>self.upper[i]+1e-10 or max(abs(np.array(vv)))>self.vmax[i]+1e-10:
                return False
        return True

    def _keep_native(self,native,reason):
        self.last_diagnostic['task_decision']=reason
        return native

    def _requested_pose_target(self, requested):
        return requested

    def step(self,target,dt):
        requested = np.clip(self._vector(target, 'target'), self.lower, self.upper)
        self._requested_task_target = self._requested_pose_target(requested).copy()
        p0,v0,a0=[x.copy() for x in self.state]
        was_initialized=self._initialized
        native=super().step(target,dt)
        if not was_initialized:return self._keep_native(native,'initialization')
        target=self.effective_target.copy()
        try:
            current=self._pose(p0)
            desired=self._pose(self._requested_task_target if self.task_endpoint == 'requested' else target)
            native_pose=self._pose(self.p)
            world_error=desired.translation-current.translation
            active=(world_error*(native_pose.translation-current.translation)<-1e-10)&(abs(world_error)>1e-4)
            if self.lookahead_s and self._cache is not None:
                for horizon in (self.lookahead_s/4, self.lookahead_s/2, self.lookahead_s):
                    future=self._pose(self._cache.at_time(min(self._elapsed+horizon,self._cache.duration))[0])
                    active |= ((world_error*(future.translation-current.translation)<-1e-10)
                               & (abs(world_error)>1e-4))
            if self.direction_guard and not np.any(active):return self._keep_native(native,'native_direction_acceptable')
            error=pin.log6(current.actInv(desired)).vector.copy()
            jac=pin.computeFrameJacobian(self.task_model,self.task_data,np.r_[p0,0.,0.],self.task_frame,pin.ReferenceFrame.LOCAL)[:,:6].copy()
            pin.computeJointJacobiansTimeVariation(self.task_model,self.task_data,np.r_[p0,0.,0.],np.r_[v0,0.,0.])
            jdot=pin.getFrameJacobianTimeVariation(self.task_model,self.task_data,self.task_frame,pin.ReferenceFrame.LOCAL)[:,:6].copy()
            if self.direction_guard:
                jac[:3]=pin.getFrameJacobian(self.task_model,self.task_data,self.task_frame,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3,:6]
                jdot[:3]=pin.getFrameJacobianTimeVariation(self.task_model,self.task_data,self.task_frame,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3,:6]
                error[:3]=world_error
            error[:3]/=self.characteristic_length;jac[:3]/=self.characteristic_length;jdot[:3]/=self.characteristic_length
            if np.linalg.norm(error)<1e-5:return self._keep_native(native,'task_error_small')
            wanted=self.task_gain**2*error-2*self.task_gain*(jac@v0)-jdot@v0
            lo=np.maximum(-self.amax,a0-self.jmax*dt);hi=np.minimum(self.amax,a0+self.jmax*dt)
            lo=np.maximum(lo,2*(-self.vmax-v0)/dt-a0);hi=np.minimum(hi,2*(self.vmax-v0)/dt-a0)
            lo=np.maximum(lo,6*(self.lower-p0-v0*dt)/(dt*dt)-2*a0)
            hi=np.minimum(hi,6*(self.upper-p0-v0*dt)/(dt*dt)-2*a0)
            if np.any(hi-lo<1e-10):return self._keep_native(native,'acceleration_interval_empty')
            weights=np.ones(6)
            if self.direction_guard:weights[:3][active]=30.
            matrix=np.r_[jac*weights[:,None],1e-3*np.eye(6)]
            rhs=np.r_[wanted*weights,1e-3*self.a]
            solution=lsq_linear(matrix,rhs,bounds=(lo,hi),tol=1e-8,max_iter=30)
            if self.direction_constraints and np.any(active):
                # Enforce signed displacement of the constant-jerk prefix in
                # the linearized task coordinates. Validate actual FK below;
                # never call a linearized constraint a physical guarantee.
                sign=np.sign(world_error[active])
                world_jac=jac[:3]*self.characteristic_length
                constraint=sign[:,None]*world_jac[active]
                lower=-constraint@(6*v0/dt+2*a0)
                hessian=matrix.T@matrix;gradient=matrix.T@rhs
                solved=minimize(lambda x:.5*float(x@hessian@x)-float(gradient@x),
                    solution.x, jac=lambda x:hessian@x-gradient, method='SLSQP',
                    bounds=Bounds(lo,hi), constraints=LinearConstraint(constraint,lower,np.inf),
                    options=dict(maxiter=40,ftol=1e-10))
                if solved.success and np.all(constraint@solved.x>=lower-1e-7):
                    solution=solved
                else:
                    self.last_diagnostic['direction_constraint_infeasible']=True
            if not solution.success:return self._keep_native(native,'acceleration_solver_failed')
            a=solution.x;jerk=(a-a0)/dt
            v=v0+.5*(a0+a)*dt;p=p0+v0*dt+(a0/3+a/6)*dt*dt
            if not np.isfinite(np.r_[p,v,a]).all() or not self._prefix_valid(p0,v0,a0,jerk,dt):return self._keep_native(native,'prefix_not_viable')
            desired_velocity=self.task_gain*error
            old_score=float(np.linalg.norm(jac@self.v-desired_velocity))
            new_score=float(np.linalg.norm(jac@v-desired_velocity))
            if self.direction_guard:
                proposed_pose=self._pose(p)
                sign=np.sign(world_error[active])
                difference=sign*(proposed_pose.translation-native_pose.translation)[active]
                if np.any(difference<-1e-10) or np.max(difference)<1e-9:return self._keep_native(native,'cartesian_progress_not_improved')
                # Preserve progress toward the same joint endpoint, avoiding
                # excursions into a different IK branch while fixing one axis.
                if self.joint_distance_guard and np.linalg.norm(target-p)>np.linalg.norm(target-self.p)+1e-9:return self._keep_native(native,'joint_distance_increased')
            elif new_score>=old_score-1e-10:return self._keep_native(native,'task_velocity_not_improved')
            if self.pose_progress_guard:
                # Compare the actual task endpoint, not the distance to its IK
                # joint coordinates. A curved Cartesian path can temporarily
                # increase joint distance. Neither position nor orientation
                # error may worsen relative to this frame's native sample.
                proposed_pose=self._pose(p)
                def errors(pose):
                    return np.array([np.linalg.norm(desired.translation-pose.translation),
                                     np.linalg.norm(pin.log3(pose.rotation.T@desired.rotation))])
                native_errors=errors(native_pose);proposed_errors=errors(proposed_pose)
                if np.any(proposed_errors>native_errors+1e-10):
                    return self._keep_native(native,'task_pose_error_increased')
            inp=self._r.InputParameter(6)
            inp.synchronization=self._input.synchronization
            p_in,v_in,a_in=ruckig_reference_state(p,v,a,self.vmax,self.amax,self.jmax)
            inp.current_position=p_in.tolist();inp.current_velocity=v_in.tolist();inp.current_acceleration=a_in.tolist()
            inp.target_position=target.tolist();inp.target_velocity=[0.]*6;inp.target_acceleration=[0.]*6
            inp.max_velocity=self.vmax.tolist();inp.max_acceleration=self.amax.tolist();inp.max_jerk=self.jmax.tolist()
            self._otg.validate_input(inp,True,True)
            tail=self._r.Trajectory(6);result=self._otg.calculate(inp,tail)
            if int(result)<0 or not self._within_position_bounds(tail):
                self.task_rejected+=1;return self._keep_native(native,'terminal_continuation_not_viable')
        except Exception as error:
            # This optional numerical proposal must never discard the native
            # sample already validated above. Interrupts are not caught.
            self.task_rejected+=1
            self.last_diagnostic.update(task_rejected=str(error))
            return self._keep_native(native,'task_exception')
        self.p,self.v,self.a=p.copy(),v.copy(),a.copy()
        self._cache=tail;self._elapsed=0.;self._cached_target=target.copy()
        self.task_accepted+=1
        self.last_diagnostic.update(task_decision='accepted',task_sample_accepted=True,task_old_score=old_score,task_new_score=new_score)
        return self.p.copy()
