"""Offline-only candidate to retire carried friction toward a load interval.

No production controller, profile or device loader selects this kernel. Its
load interval needs independent physical qualification before integration.
It uses reference/feedback velocity, never a teleop follow button. It proposes
paired bias/carried-friction changes. The fixture adapter updates controller
origins; physical calibration and SDK history still require independent
verification before hardware integration.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SupportProjectionResult:
    bias: np.ndarray
    carried: np.ndarray
    delta: np.ndarray


class BoundedSupportProjection:
    def __init__(self, lower, upper, *, axes=(1,2), rate_nm_s=.15,
                 stationary_s=1., measured_velocity_threshold=.005):
        self.lower=np.asarray(lower,float).copy();self.upper=np.asarray(upper,float).copy()
        if (self.lower.shape!=(6,) or self.upper.shape!=(6,)
                or not np.isfinite(np.r_[self.lower,self.upper,rate_nm_s,stationary_s,measured_velocity_threshold]).all()
                or np.any(self.lower>self.upper) or min(rate_nm_s,stationary_s,measured_velocity_threshold)<=0
                or not axes or len(set(axes))!=len(axes) or any(j not in range(6) for j in axes)):
            raise ValueError('Invalid offline support-projection bounds')
        self.axes=np.zeros(6,dtype=bool);self.axes[list(axes)]=True
        self.rate=float(rate_nm_s);self.stationary_s=float(stationary_s)
        self.measured_threshold=float(measured_velocity_threshold);self.elapsed=np.zeros(6)

    def reset(self):
        self.elapsed[:]=0.

    def step(self, bias, carried, reference_velocity, measured_velocity, dt, *, interval_qualified=False):
        values=[np.asarray(x,float) for x in (bias,carried,reference_velocity,measured_velocity)]
        if (any(x.shape!=(6,) for x in values) or not np.isfinite(np.r_[*values,dt]).all()
                or not 0<dt<=.06):
            raise ValueError('Invalid offline support-projection state')
        bias,carried,reference_velocity,measured_velocity=values
        stationary=(abs(reference_velocity)<=1e-9)&(abs(measured_velocity)<=self.measured_threshold)
        eligible=self.axes&stationary&bool(interval_qualified)
        self.elapsed=np.where(eligible,self.elapsed+float(dt),0.)
        desired=np.clip(bias,self.lower,self.upper)-bias
        # Retire only an explicitly carried component, never the remainder
        # classified as load. The interval prevents over-correcting past any
        # load value it contains, even when friction is not uniquely known.
        removable=(desired*carried<0)&(self.elapsed>=self.stationary_s)
        magnitude=np.minimum(np.minimum(abs(desired),abs(carried)),self.rate*float(dt))
        delta=np.where(eligible&removable,np.sign(desired)*magnitude,0.)
        return SupportProjectionResult(bias+delta,carried+delta,delta)


def attach_to_offline_controller(controller, projection, *, interval_qualified=False, operating_healthy=None):
    """Attach only to a mathematical fixture; no hardware profile calls this.

    Fresh support preparation grants one projection per assembly frame. A
    refresh=False recovery hold never retires support. Both residual origins
    are updated together so a later resume cannot regrow retired friction.
    """
    if getattr(controller,'_offline_projection_attached',False):
        raise ValueError('Offline projection already attached')
    friction=controller.motion_friction
    if friction is None:raise ValueError('Explicit carried-friction state required')
    original_prepare=controller._prepare_support
    original_extra=controller._extra_tracking_torque
    original_hold=controller.hold_command
    state=dict(epoch=0,consumed=-1,allow=True,qualified=bool(interval_qualified))
    # A calibration flag cannot authorize retirement during a latched owner
    # fault. The default without an explicit owner-health provider is closed.
    healthy=(lambda:False) if operating_healthy is None else operating_healthy

    def prepare(q,dt,v_meas):
        result=original_prepare(q,dt,v_meas)
        state['epoch']+=1
        return result

    def hold(q,dt,v_meas=None,*,refresh=True):
        previous=state['allow'];state['allow']=bool(refresh)
        if not refresh:projection.reset()
        try:return original_hold(q,dt,v_meas,refresh=refresh)
        finally:state['allow']=previous

    def extra(q,v_ref,v_meas,dt):
        torque=original_extra(q,v_ref,v_meas,dt)
        if state['consumed']==state['epoch']:return torque
        state['consumed']=state['epoch']
        qualified=(state['qualified'] and state['allow'] and controller.load_support_ready
            and not controller.load_support_fault and not controller.limit_guard_emergency
            and v_meas is not None and bool(healthy()))
        proposal=projection.step(controller.hold_bias,friction.carried,v_ref,
            np.zeros(6) if v_meas is None else v_meas,dt,interval_qualified=qualified)
        # Keep desired load=(residual_origin-friction_origin)*residual_weight
        # invariant. Clamp origin retirement so its direction never reverses
        # when carried torque is still slewing toward a smaller desired share.
        desired=friction.origin*friction.weights
        fraction=np.divide(abs(proposal.delta),abs(desired),out=np.zeros(6),where=abs(desired)>1e-12)
        origin_delta=np.where(proposal.delta*friction.origin<0,
            -friction.origin*np.minimum(fraction,1.),0.)
        friction.origin=friction.origin+origin_delta
        controller._residual_origin=controller._residual_origin+origin_delta
        friction.carried=proposal.carried.copy()
        controller.hold_bias=proposal.bias.copy()
        return torque

    def restore(carried):
        values=np.full(6,np.nan) if carried is None else np.asarray(carried,float)
        if values.shape!=(6,):raise ValueError('Invalid restored friction provenance')
        # Neither a missing snapshot nor a failed axis becomes newly known
        # friction. Do not recapture unaccepted state from the failed attempt.
        friction.carried=np.where(np.isfinite(values),values,0.).copy()
        friction.origin=friction.carried.copy();friction.weights=np.ones(6)
        controller._residual_origin=controller.hold_bias.copy()
        controller._residual_joint_weights=np.ones(6);controller._residual_weight=1.
        projection.reset();state['consumed']=state['epoch']

    controller._prepare_support=prepare
    controller._extra_tracking_torque=extra
    controller.hold_command=hold
    controller._capture_offline_support_projection=lambda:friction.carried.copy()
    controller._restore_offline_support_projection=restore
    controller._offline_projection_attached=True
    return state
