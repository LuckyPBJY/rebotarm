"""Offline-only static equilibrium handoff; no runtime profile selects it.

For a qualified load interval [L,U], its midpoint minimizes worst-case force
error. A separately qualified static-friction floor must cover half the
interval width, actuator uncertainty, other holding forces and a margin.
This certificate concerns stationary holding,
not dynamic tracking, delayed-loop stability or whole-workspace qualification.
"""
from dataclasses import dataclass

import numpy as np


ZERO_CODE_TOLERANCE=np.array([10.,10.,10.,30.,30.,30.])/4095.+2e-6


class StationaryNativeEvidence:
    """Position/time evidence with the actual4340P/4310 zero-speed codes."""
    def __init__(self,*,minimum_s=.2,maximum_gap_s=.04,
                 position_span_rad=25./65535.+3e-6,reference_span_rad=1e-6):
        if not np.isfinite([minimum_s,maximum_gap_s,position_span_rad,reference_span_rad]).all() or min(minimum_s,maximum_gap_s,position_span_rad,reference_span_rad)<=0:
            raise ValueError('Invalid stationary evidence limits')
        self.minimum_s=float(minimum_s);self.maximum_gap_s=float(maximum_gap_s)
        self.position_span=float(position_span_rad);self.reference_span=float(reference_span_rad)
        self.reset()

    def reset(self):
        self.elapsed=0.;self.samples=[]

    def observe(self,q,reference,velocity,reference_velocity,dt,*,fresh=False):
        arrays=[np.asarray(x,float) for x in (q,reference,velocity,reference_velocity)]
        if any(x.shape!=(6,) for x in arrays) or not np.isfinite(np.r_[*arrays,dt]).all():
            self.reset();return False
        q,reference,velocity,reference_velocity=arrays
        if (not fresh or not 0<dt<=self.maximum_gap_s
                or np.any(abs(velocity)>ZERO_CODE_TOLERANCE) or np.any(abs(reference_velocity)>1e-6)):
            self.reset();return False
        self.elapsed+=float(dt);self.samples.append((self.elapsed,q.copy(),reference.copy()))
        while len(self.samples)>1 and self.samples[1][0]<self.elapsed-self.minimum_s:
            self.samples.pop(0)
        positions=np.array([s[1] for s in self.samples]);references=np.array([s[2] for s in self.samples])
        if np.any(np.ptp(positions,axis=0)>self.position_span) or np.any(np.ptp(references,axis=0)>self.reference_span):
            self.samples=[self.samples[-1]];return False
        return len(self.samples)>=5 and self.samples[-1][0]-self.samples[0][0]>=self.minimum_s-1e-12

@dataclass(frozen=True)
class EquilibriumHandoffResult:
    bias: np.ndarray
    carried: np.ndarray
    applied: np.ndarray
    qualified_axes: np.ndarray


class StaticEquilibriumHandoff:
    def __init__(self, lower, upper, static_friction_floor, *, axes=(1,2),
                 uncertainty_margin_nm=.02, measured_velocity_threshold=None,
                 actuation_uncertainty_nm=None):
        threshold=np.broadcast_to(ZERO_CODE_TOLERANCE if measured_velocity_threshold is None else np.asarray(measured_velocity_threshold,float),(6,)).copy()
        self.lower,self.upper,self.floor=[np.asarray(x,float).copy() for x in (lower,upper,static_friction_floor)]
        if (any(x.shape!=(6,) for x in (self.lower,self.upper,self.floor))
                or not np.isfinite(np.r_[self.lower,self.upper,self.floor,uncertainty_margin_nm,threshold]).all()
                or np.any(self.lower>self.upper) or np.any(self.floor<0)
                or uncertainty_margin_nm<0 or np.any(threshold<=0)
                or not axes or len(set(axes))!=len(axes) or any(j not in range(6) for j in axes)):
            raise ValueError('Invalid offline equilibrium certificate')
        self.axes=np.zeros(6,dtype=bool);self.axes[list(axes)]=True
        self.actuation_bound=None if actuation_uncertainty_nm is None else np.asarray(actuation_uncertainty_nm,float).copy()
        if self.actuation_bound is not None and (self.actuation_bound.shape!=(6,)
                or not np.isfinite(self.actuation_bound).all() or np.any(self.actuation_bound<0)):
            raise ValueError('Invalid actuator uncertainty bound')
        self.margin=float(uncertainty_margin_nm);self.velocity_threshold=threshold
        self.center=.5*(self.lower+self.upper)
        self.force_radius=.5*(self.upper-self.lower)

    def step(self,bias,carried,reference_velocity,measured_velocity,*,calibration_qualified=False,additional_force_nm=None,stationary_evidence_qualified=False):
        values=[np.asarray(x,float) for x in (bias,carried,reference_velocity,measured_velocity)]
        if any(x.shape!=(6,) for x in values) or not np.isfinite(np.r_[*values]).all():
            raise ValueError('Invalid offline equilibrium handoff state')
        bias,carried,reference_velocity,measured_velocity=values
        # Require the whole arm to be stationary to avoid assuming away
        # coupled accelerations. This is reference-state based, not a button.
        stationary=bool(stationary_evidence_qualified) and np.max(abs(reference_velocity))<=1e-6 and np.all(abs(measured_velocity)<=self.velocity_threshold)
        # Missing motor/transport uncertainty is unknown, never zero. A
        # calibration checkbox cannot bypass the actual force-error budget.
        bound=np.full(6,np.inf) if self.actuation_bound is None else self.actuation_bound
        extra=np.full(6,np.inf) if additional_force_nm is None else np.asarray(additional_force_nm,float)
        if additional_force_nm is not None and (extra.shape!=(6,) or not np.isfinite(extra).all()):
            raise ValueError('Invalid additional holding-force budget')
        certificate=self.axes&(self.force_radius+self.margin+bound+abs(extra)<self.floor)
        eligible=certificate&bool(calibration_qualified)&stationary
        new_bias=np.where(eligible,self.center,bias)
        new_carried=np.where(eligible,0.,carried)
        applied=eligible&((abs(new_bias-bias)>1e-12)|(abs(new_carried-carried)>1e-12))
        return EquilibriumHandoffResult(new_bias.copy(),new_carried.copy(),applied,certificate)


def attach_equilibrium_handoff_to_offline_controller(controller,handoff,*,calibration_qualified=False,operating_healthy=None,stationary_evidence=None):
    """Real controller mathematics with explicit fixture health/calibration.

    Reuse submission provenance and stale-feedback handling from the earlier
    projection adapter. The new equilibrium is a load estimate, not a retained
    friction term; reset residual origins together so it cannot regrow on resume.
    """
    from .offline_support_projection import BoundedSupportProjection,attach_to_offline_controller
    inactive=BoundedSupportProjection(np.zeros(6),np.zeros(6))
    state=attach_to_offline_controller(controller,inactive,interval_qualified=False,operating_healthy=operating_healthy)
    base_extra=controller._extra_tracking_torque
    base_hold=controller.hold_command;base_restore=controller._restore_offline_support_projection
    evidence=StationaryNativeEvidence() if stationary_evidence is None else stationary_evidence
    healthy=(lambda:False) if operating_healthy is None else operating_healthy
    def hold(q,dt,v_meas=None,*,refresh=True):
        if not refresh:evidence.reset()
        return base_hold(q,dt,v_meas,refresh=refresh)
    def restore(carried):
        evidence.reset();return base_restore(carried)
    def extra(q,v_ref,v_meas,dt):
        prior=state['consumed'];torque=base_extra(q,v_ref,v_meas,dt)
        if prior==state['epoch']:return torque
        qualified=(calibration_qualified and state['allow'] and controller.load_support_ready
            and not controller.load_support_fault and not controller.limit_guard_emergency
            and v_meas is not None and bool(healthy()))
        lower,upper=controller._continuous_guard.weights(q)
        if np.any(np.maximum(lower,upper)>0.):qualified=False
        measured=np.zeros(6) if v_meas is None else np.asarray(v_meas,float)
        force=(controller.kp*(controller.shaper.p-q)
            +np.minimum(controller.kd,5.)*(np.asarray(v_ref)-measured)
            +controller.integ+controller._fric_static+controller._fric_dynamic+torque)
        stopped=evidence.observe(q,controller.shaper.p,measured,v_ref,dt,
            fresh=state['allow'] and controller.load_support_ready and not controller.load_support_fault and bool(healthy()))
        result=handoff.step(controller.hold_bias,controller.motion_friction.carried,v_ref,
            measured,calibration_qualified=qualified,additional_force_nm=force,stationary_evidence_qualified=stopped)
        if np.any(result.applied):
            controller.hold_bias=result.bias.copy()
            controller.motion_friction.carried=result.carried.copy()
            mask=result.applied
            controller.motion_friction.origin=np.where(mask,result.carried,controller.motion_friction.origin)
            controller.motion_friction.weights=np.where(mask,1.,controller.motion_friction.weights)
            # Rebase only certified axes. A certificate for J2 must not reset
            # another joint's residual weights or regrow its carried support.
            for name,value in (
                ('_residual_origin',result.bias),('_residual_pose',q),
                ('_residual_joint_weights',np.ones(6)),
                ('_residual_reference_pose',controller.shaper.p),
                ('_retirement_ref_pose',controller.shaper.p),
                ('_residual_gravity_anchor',controller.gravity_support.frame.raw),
                ('_residual_reference_gravity_anchor',controller._reference_gravity),
                ('_retirement_ref_gravity',controller._reference_gravity)):
                setattr(controller,name,np.where(mask,value,getattr(controller,name)))
            controller._residual_weight=float(np.min(controller._residual_joint_weights))
        return torque
    controller._extra_tracking_torque=extra
    controller.hold_command=hold
    controller._restore_offline_support_projection=restore
    return state
