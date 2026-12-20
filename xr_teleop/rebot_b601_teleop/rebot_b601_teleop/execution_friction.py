"""Opt-in J3 execution-friction replacement and bounded breakaway assistance.

Moving friction is budgeted as a total, including the legacy static term and
carried friction. A reference at rest retains the original support path.
Only accepted reference/feedback states enter the law, never XR buttons.
"""
import numpy as np
from .motion_friction import MotionFriction


class ExecutionFriction(MotionFriction):
    def __init__(self,*args,execution_axes=(False,False,True,False,False,False),
                 execution_coverage=.9,execution_rate=8.,breakaway_extra=.4,
                 breakaway_velocity=.05,velocity_error_scale=.08,directional_guard=True,
                 guard_consistent_baseline=False,**kwargs):
        axes=np.asarray(execution_axes,bool)
        if (axes.shape!=(6,) or not np.array_equal(axes,[False,False,True,False,False,False])
                or not np.isfinite([execution_coverage,execution_rate,breakaway_extra,breakaway_velocity,velocity_error_scale]).all()
                or not 0<execution_coverage<=1 or execution_rate<=0 or not 0<=breakaway_extra<=1.
                or min(breakaway_velocity,velocity_error_scale)<=0):
            raise ValueError('Invalid J3 execution-friction configuration')
        self.execution_axes=axes.copy();self.execution_coverage=float(execution_coverage)
        self.execution_rate=float(execution_rate);self.breakaway_extra=float(breakaway_extra)
        self.breakaway_velocity=float(breakaway_velocity);self.velocity_error_scale=float(velocity_error_scale)
        self.directional_guard=bool(directional_guard)
        if not isinstance(guard_consistent_baseline,bool):
            raise ValueError('Guard consistency must be explicitly boolean')
        self.guard_consistent_baseline=guard_consistent_baseline
        super().__init__(*args,**kwargs)
        if self.rate_policy!='execution_mixed':
            raise ValueError('Execution friction requires its explicit mixed policy')

    def reset(self):
        super().reset();self.measured_velocity=np.zeros(6)
        self.breakaway=np.zeros(6);self.total_budget=np.zeros(6)

    def observe_velocity(self, measured_velocity):
        super().observe_velocity(measured_velocity)
        self.measured_velocity=np.asarray(measured_velocity,float).copy()

    def capture(self,bias,reference_velocity,measured_velocity):
        previous=self.carried.copy()
        super().capture(bias,reference_velocity,measured_velocity)
        if not self.transfer_enabled:return
        bias=np.asarray(bias,float);direction=np.where(self.last_direction!=0,self.last_direction,
            np.where(abs(reference_velocity)>.03,np.sign(reference_velocity),0.))
        known=np.where(direction*bias>0,np.sign(bias)*np.minimum(abs(bias),
            self.execution_coverage*self.effective_coulomb),0.)
        retained=np.where(previous*bias>0,np.sign(bias)*np.minimum(abs(bias),abs(previous)),0.)
        origin=np.where(direction!=0,known,retained)
        self.origin[self.execution_axes]=origin[self.execution_axes]
        self.carried[self.execution_axes]=origin[self.execution_axes]

    def desired_dynamic(self,v_ref,amax,static_ceiling):
        v_ref=np.asarray(v_ref,float)
        legacy=float(np.min(1.-np.maximum(self._guard_lower,self._guard_upper)))
        self.guard_scale[:]=legacy
        if self.directional_guard:
            # Keep the global coupling precaution unless every buffered axis
            # requests inward motion. Only J3's optional assist is relaxed;
            # final per-joint MIT drive guards remain unchanged.
            inward_lower=np.tanh(np.maximum(v_ref,0.)/self.eps_v)
            inward_upper=np.tanh(np.maximum(-v_ref,0.)/self.eps_v)
            weight=np.maximum(self._guard_lower*(1.-inward_lower),self._guard_upper*(1.-inward_upper))
            self.guard_scale[self.execution_axes]=float(np.min(1.-weight))
        amplitude=np.maximum(self.coverage*self.effective_coulomb-static_ceiling,0.)
        envelope=self.rate*abs(v_ref)/amax
        # Unselected axes retain their original reference-velocity envelope.
        wanted=self.guard_scale*np.where(self.mask,
            np.clip(amplitude*np.tanh(v_ref/self.eps_v),-envelope,envelope),0.)
        sign=np.sign(v_ref);blend=np.tanh(abs(v_ref)/self.eps_v)
        deficit=np.maximum(sign*(v_ref-self.measured_velocity),0.)
        gate=np.tanh(deficit/self.velocity_error_scale)
        boost=self.breakaway_extra*np.exp(-(self.measured_velocity/self.breakaway_velocity)**2)
        self.breakaway=np.where(self.execution_axes,gate*boost*blend,0.)
        peak=self.guard_scale*sign*blend*(self.execution_coverage*self.effective_coulomb+boost)
        # When actual velocity has caught the reference, return to the legacy
        # force law. Increasing steady motion friction regardless of tracking
        # error can make J3 lead J2 in a low-friction plant. The accepted static
        # term is included here and removed exactly once during assembly.
        baseline_guard=np.full(6,legacy)
        if self.guard_consistent_baseline:
            # The same directional physical guard must apply to BOTH the
            # ordinary moving friction and the deficit-dependent increment.
            # Otherwise briefly catching reference velocity hands back to a
            # globally suppressed baseline and drops assistance to zero.
            baseline_guard[self.execution_axes]=self.guard_scale[self.execution_axes]
        legacy_total=baseline_guard*np.where(self.mask,
            np.clip(amplitude*np.tanh(v_ref/self.eps_v),-envelope,envelope),0.)+blend*self._current_static
        total=legacy_total+gate*(peak-legacy_total)
        wanted[self.execution_axes]=total[self.execution_axes]
        return wanted

    def advance_dynamic(self,v_ref,amax,static_ceiling):
        target=self.desired_dynamic(v_ref,amax,static_ceiling)
        if self._frame_dt is None and np.any(target):raise RuntimeError('Begin execution friction frame first')
        aligned=np.maximum(0.,self.slew_budget*np.sign(target))
        if not self._frame_advanced:
            rates=np.where(self.execution_axes,self.execution_rate,self.rate)
            aligned+=rates*(self._frame_dt or 0.)
            self._frame_advanced=True
        limited=np.sign(target)*np.minimum(abs(target),aligned)
        self.slew_budget=np.where(self.execution_axes,limited,target)
        self.total_budget=self.slew_budget.copy()
        return self.slew_budget.copy()

    def correction(self,v_ref,amax,static_ceiling,previous_dynamic):
        wanted=self.advance_dynamic(v_ref,amax,static_ceiling)
        inherited=np.maximum(0.,self.carried*np.sign(wanted))
        added=np.sign(wanted)*np.maximum(0.,abs(wanted)-inherited)
        # Replace the actual legacy static friction during motion, rather
        # than subtracting its ceiling irrespective of its sign/magnitude.
        # The blend vanishes at zero reference speed, preserving normal hold.
        blend=np.tanh(abs(np.asarray(v_ref,float))/self.eps_v)
        added[self.execution_axes]-=blend[self.execution_axes]*self._current_static[self.execution_axes]
        self.dynamic=added
        return np.where(self.mask,added-previous_dynamic,0.)

    def retire(self,bias,residual_origin,residual_weights,enabled,v_ref,amax,static_ceiling,dt,load_rate):
        # Legacy axes retire against their original velocity envelope. J3
        # retires only against a force budget already applied in the preceding
        # frame; it cannot spend future assistance or double-count a static term.
        before=self.carried.copy()
        legacy=self.desired_dynamic(v_ref,amax,static_ceiling)
        dynamic=np.where(self.execution_axes,self.slew_budget,legacy)
        replacing=abs(dynamic)
        replacement=np.clip(1.-replacing/np.maximum(abs(self.origin),1e-12),0.,1.)
        weights=np.minimum(residual_weights,replacement)
        self.weights=np.where(enabled,np.minimum(self.weights,weights),self.weights)
        desired_carried=self.origin*self.weights
        self.carried+=np.where(enabled,np.clip(desired_carried-self.carried,-self.transfer_rate*dt,self.transfer_rate*dt),0.)
        load_bias=bias-before;desired_load=(residual_origin-self.origin)*residual_weights
        load_bias+=np.where(enabled,np.clip(desired_load-load_bias,-load_rate*dt,load_rate*dt),0.)
        return load_bias+self.carried

    def describe(self):
        return {**super().describe(), 'type':'identified_execution_friction',
            'execution_axes':self.execution_axes.tolist(),'execution_coverage':self.execution_coverage,
            'execution_rate_nm_s':self.execution_rate,'breakaway_extra_nm':self.breakaway_extra,
            'breakaway_velocity_rad_s':self.breakaway_velocity,'velocity_error_scale_rad_s':self.velocity_error_scale,
            'directional_guard':self.directional_guard,'breakaway_requested_nm':self.breakaway.tolist(),
            'guard_consistent_baseline':self.guard_consistent_baseline,
            'rate_semantics':{'legacy_axes':'reference_velocity_envelope','execution_axes':'total_moving_force_buildup'},
            'moving_total_budget_nm':self.total_budget.tolist(),'uses_actual_static_friction':True,
            'extra_assist_gate':'positive_reference_velocity_deficit',
            'velocity_match_restores_legacy_friction':True,
            'static_term_retained_at_zero_reference':True,'physical_breakaway_uniquely_identified':False}
