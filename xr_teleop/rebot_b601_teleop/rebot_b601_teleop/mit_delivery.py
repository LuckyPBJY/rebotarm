"""MIT submission bookkeeping and supported recovery; no device imports.

An SDK return is a transport submission result, never an acknowledgement from
an individual motor. Failed calls leave the physical command uncertain even
when an earlier SDK-accepted payload is available for recovery.
"""
from dataclasses import dataclass
import numpy as np
from .joint_controller import Command

FIELDS=('pos','vel','kp','kd','tau')

# Real-hardware diagnostics only. Zero status_known never means success.
DELIVERY_SPEC = {
    'sdk_status_known': ((), np.uint8),
    'sdk_fault': ((), np.uint8),
    'sdk_final_accepted': ((6,), np.uint8),
    'sdk_last_known': ((6,), np.uint8),
    **{f'sdk_last_{name}': ((6,), np.float64) for name in FIELDS},
    'sdk_gripper_requested': ((), np.uint8),
    'sdk_gripper_accepted': ((), np.uint8),
    'control_period_fault': ((), np.uint8),
}
DELIVERY_DEFINITION = (
    'cmd/qpos,vel_ff,tau_ff describe the final attempted payload. '
    'sdk_* describes SDK submission, never a motor acknowledgement. '
    'sdk_status_known=0 means unavailable, not successful. '
    'sdk_final_accepted is per-axis success of the final attempt; '
    'sdk_last_known and sdk_last_* retain each axis last SDK-accepted payload, '
    'which may come from different attempts. A failed call may still have sent. '
    'sdk_fault marks any failed submission in this tick, even after recovery. '
    'sdk_gripper_accepted is meaningful only when sdk_gripper_requested=1.'
)


def delivery_values(command):
    """Normalize optional diagnostics without inventing a successful result."""
    return {name: np.asarray(command.get(name, np.full(shape, np.nan)
                            if np.issubdtype(dtype, np.floating) else np.zeros(shape)),
                            dtype=dtype).copy()
            for name, (shape, dtype) in DELIVERY_SPEC.items()}


def delivery_snapshot(history, *, gripper_requested=False, gripper_accepted=False,
                      period_fault=False):
    result = delivery_values({})
    result['control_period_fault'] = int(period_fault)
    if history is None:
        return result
    result.update(sdk_status_known=1, sdk_fault=int(history.fault),
                  sdk_final_accepted=history.final_accepted.astype(np.uint8).copy(),
                  sdk_last_known=history.known.astype(np.uint8).copy(),
                  sdk_gripper_requested=int(gripper_requested),
                  sdk_gripper_accepted=int(gripper_accepted))
    if history.state is not None:
        for field in FIELDS:
            result[f'sdk_last_{field}'] = np.where(history.known,
                getattr(history.state.command, field), np.nan).copy()
    return result


def copy_command(command):
    return Command(**{key:np.asarray(getattr(command,key),float).copy() for key in FIELDS})


class MITTransportError(RuntimeError):
    def __init__(self,message,arm_accepted,*,gripper_accepted=False):
        self.arm_accepted=np.asarray(arm_accepted,bool).copy()
        self.gripper_accepted=bool(gripper_accepted)
        super().__init__(message)


@dataclass
class SubmittedState:
    command: Command
    hold_bias: np.ndarray
    static: np.ndarray
    guard: np.ndarray
    integral: np.ndarray
    # Optional opt-in projection provenance. None/NaN means unavailable,
    # never zero friction inferred from an SDK return or an enable/readback.
    projection_carried: np.ndarray | None = None

    @classmethod
    def capture(cls,controller,command):
        capture_projection=getattr(controller,'_capture_offline_support_projection',None)
        carried=None if capture_projection is None else np.asarray(capture_projection(),float).copy()
        if carried is not None and (carried.shape!=command.pos.shape or not np.isfinite(carried).all()):
            raise ValueError('Invalid carried-friction submission state')
        return cls(copy_command(command),*[np.array(x,float).copy() for x in
            (controller.hold_bias,controller._fric_static,controller.limit_guard_correction,controller.integ)],
            projection_carried=carried)

    @classmethod
    def priming(cls,command):
        n=len(command.pos)
        return cls(copy_command(command),*[np.zeros(n) for _ in range(4)])


class MITSubmissionHistory:
    def __init__(self,n):
        self.n=n;self.state=None;self.known=np.zeros(n,bool)
        self.final_accepted=np.zeros(n,bool);self.fault=False

    def seed(self,command):
        if self.state is None and command is not None:
            self.state=SubmittedState.priming(command);self.known[:]=True

    def begin_tick(self):self.fault=False

    def commit(self,attempt,accepted):
        accepted=np.asarray(accepted,bool)
        if accepted.shape!=(self.n,):raise ValueError('Invalid MIT submission mask')
        if self.state is None:
            # Values for unknown axes are only a recovery hypothesis, explicitly
            # labelled unknown. A real interface seeds its pre-enable payload.
            self.state=SubmittedState.priming(attempt.command)
        old=self.state
        command=Command(**{key:np.where(accepted,getattr(attempt.command,key),getattr(old.command,key)).copy() for key in FIELDS})
        values=[np.where(accepted,getattr(attempt,key),getattr(old,key)).copy() for key in ('hold_bias','static','guard','integral')]
        carried=None
        if attempt.projection_carried is not None or old.projection_carried is not None:
            def optional(value):
                result=np.full(self.n,np.nan) if value is None else np.asarray(value,float)
                if result.shape!=(self.n,):raise ValueError('Invalid projection history shape')
                return result
            carried=np.where(accepted,optional(attempt.projection_carried),optional(old.projection_carried)).copy()
        self.state=SubmittedState(command,*values,projection_carried=carried)
        self.known|=accepted;self.final_accepted=accepted.copy();self.fault|=not np.all(accepted)

    def powered_hold(self,controller,q,dt,v_meas,*,refresh=False):
        if self.state is None:raise RuntimeError('No MIT history for supported hold')
        state=self.state
        controller.hold_bias=state.hold_bias.copy();controller._fric_static=state.static.copy()
        controller.limit_guard_correction=state.guard.copy();controller.integ=state.integral.copy()
        controller._last_command=copy_command(state.command)
        if controller.enable_hold_transfer:
            controller._holding=False;controller.enter_hold(q)
        else:
            # Legacy mode has no bias transfer: retain its submitted position
            # spring rather than replacing it with an unsupported measured pose.
            controller.shaper.reset(state.command.pos)
            controller._holding=True;controller._fric_dynamic[:]=0.
        restore_projection=getattr(controller,'_restore_offline_support_projection',None)
        if restore_projection is not None:
            # Rebase force first, then restore the last SDK-accepted component
            # provenance. Unknown axes retain all recovered bias as load.
            restore_projection(state.projection_carried)
        if hasattr(controller,'gravity_support'):
            return controller.hold_command(q,dt,v_meas,refresh=refresh)
        return controller.hold_command(q,dt,v_meas)
