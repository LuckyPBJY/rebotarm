"""Single-joint identification protocol for an existing, supported MIT owner.

No device APIs or automatic enable/disable. This kernel prepares arm commands;
the motor owner must separately submit them and record actual delivery results.
Ordinary controller parameters, gripper commands and measured states are never
changed. An aborted/completed block latches the existing supported hold policy.
"""
from dataclasses import dataclass
import numpy as np

from . import config as C
from .feedback_record import feedback_snapshot
from .mit_delivery import copy_command,FIELDS


@dataclass(frozen=True)
class ProbeSettings:
    amplitude_rad: float = float(np.radians(6.))
    speeds_rad_s: tuple = (.02, .04)
    target_acceleration_rad_s2: float = .1
    target_jerk_rad_s3: float = 1.
    baseline_s: float = 3.
    dwell_s: float = 2.
    settle_timeout_s: float = 8.
    max_period_s: float = .06
    tracking_error_rad: float = float(np.radians(6.5))
    other_joint_drift_rad: float = float(np.radians(1.))
    other_reference_drift_rad: float = float(np.radians(.1))
    measured_speed_rad_s: float = .2

    def __post_init__(self):
        values=[v for k,v in vars(self).items() if k!='speeds_rad_s']+list(self.speeds_rad_s)
        if not self.speeds_rad_s or not np.isfinite(values).all() or min(values)<=0:
            raise ValueError('Probe settings must be finite and positive')
        if max(self.speeds_rad_s)>.04 or self.amplitude_rad>np.radians(6.)+1e-12:
            raise ValueError('This identification protocol supports at most6deg /0.04rad/s targets')
        if self.tracking_error_rad<=self.amplitude_rad:
            raise ValueError('Tracking guard must leave room to observe a stuck probe axis')


@dataclass(frozen=True)
class Leg:
    joint: int  # zero based; 1/2 are J2/J3
    speed_rad_s: float
    begin: np.ndarray
    end: np.ndarray
    label: str

    def __post_init__(self):
        for name in ('begin','end'):
            value=np.asarray(getattr(self,name),float).copy()
            if value.shape!=(6,) or not np.isfinite(value).all():raise ValueError('Invalid leg pose')
            value.setflags(write=False);object.__setattr__(self,name,value)
        if self.joint not in (1,2):raise ValueError('This protocol probes only J2/J3')
        if not np.isfinite(self.speed_rad_s) or not 0<self.speed_rad_s<=.04:raise ValueError('Invalid probe speed')
        if np.count_nonzero(abs(self.end-self.begin)>1e-12)!=1 or abs(self.end[self.joint]-self.begin[self.joint])<=1e-12:
            raise ValueError('A probe leg must change exactly its selected joint')


def make_legs(center, settings=ProbeSettings()):
    center=np.asarray(center,float)
    if center.shape!=(6,) or not np.isfinite(center).all():raise ValueError('Six finite starting angles required')
    result=[]
    for j in (1,2):
        for speed in settings.speeds_rad_s:
            start=center.copy()
            for number,offset in enumerate((1.,0.,-1.,0.)):
                end=center.copy();end[j]+=offset*settings.amplitude_rad
                if np.any(end<C.ARM_LOWER) or np.any(end>C.ARM_UPPER):
                    raise ValueError('Probe endpoint outside physical bounds; no silent clipping')
                result.append(Leg(j,speed,start,end,f'J{j+1}_{speed:g}_leg{number}'))
                start=end
    return tuple(result)


def cruise(leg, elapsed, settings=ProbeSettings()):
    """Smooth velocity ramps with a real constant-speed section; targets only.

    Quintic velocity ramp integrates analytically to position. Position/velocity/
    acceleration/jerk are continuous at ramp/cruise joins. No observations enter.
    """
    if not np.isfinite(elapsed):raise ValueError('Nonfinite target time')
    delta=leg.end[leg.joint]-leg.begin[leg.joint];distance=abs(delta);speed=leg.speed_rad_s
    ramp=max(1.,1.875*speed/settings.target_acceleration_rad_s2,
             np.sqrt((10/np.sqrt(3))*speed/settings.target_jerk_rad_s3))
    flat=distance/speed-ramp
    if flat<1.:
        raise ValueError('Probe leg has less than1s constant-speed coverage; reduce speed or change reviewed amplitude')
    duration=2*ramp+flat;t=float(np.clip(elapsed,0.,duration))
    def rise(x):
        s=np.clip(x/ramp,0.,1.)
        velocity=speed*(10*s**3-15*s**4+6*s**5)
        position=speed*ramp*(2.5*s**4-3*s**5+s**6)
        return position,velocity
    if t<ramp:position,velocity=rise(t);phase='ramp_up'
    elif t<ramp+flat:position=speed*ramp/2+speed*(t-ramp);velocity=speed;phase='cruise'
    else:
        x=t-ramp-flat;up,vup=rise(x)
        position=speed*ramp/2+speed*flat+speed*x-up;velocity=speed-vup;phase='ramp_down'
    q=leg.begin.copy();v=np.zeros(6);q[leg.joint]+=np.sign(delta)*position;v[leg.joint]=np.sign(delta)*velocity
    done=t>=duration
    if done:q=leg.end.copy();v[:]=0.
    return q,v,phase,done,duration


def validate_feedback(frame, now_ns, previous=None):
    if frame is None:return 'feedback_missing'
    arrays=(frame.position,frame.velocity,frame.torque,frame.temperature_mos,frame.temperature_rotor)
    if any(x.shape!=(7,) for x in arrays) or not np.isfinite(np.concatenate(arrays)).all():return 'feedback_invalid_values'
    if any(np.asarray(x).shape!=(7,) for x in (frame.valid,frame.fresh,frame.motor_status,frame.sequence)):
        return 'feedback_invalid_layout'
    if not frame.complete or frame.status!=0 or not np.all(frame.valid) or not np.all(frame.fresh):return 'feedback_incomplete'
    if frame.read_start_ns>frame.read_end_ns or np.any(frame.sequence==0):return 'feedback_invalid_provenance'
    if np.any(frame.motor_status!=1):return 'motor_status_not_enabled'
    if max(np.max(frame.temperature_mos),np.max(frame.temperature_rotor))>60:return 'motor_temperature'
    if not 0<=now_ns-frame.read_end_ns<=20_000_000:return 'feedback_stale'
    if previous is not None and (frame.read_end_ns<=previous.read_end_ns or np.any(frame.sequence<=previous.sequence)):
        return 'feedback_not_advancing'
    return None


class JointProbe:
    """Attach only to a controller already in supported hold; never starts it.

    The caller must bind center to fresh feedback and check the local geometry
    before attaching. Historical posture proposals are never live start states.
    A future device adapter still needs motor ownership and external clearance.
    """
    def __init__(self, controller, center, initial_frame, now_ns, settings=ProbeSettings(), *, history):
        reason=validate_feedback(initial_frame,now_ns)
        if reason:raise ValueError(reason)
        self.center=np.asarray(center,float).copy();self.settings=settings
        if self.center.shape!=(6,) or np.max(abs(initial_frame.position[:6]-self.center))>1e-10:
            raise ValueError('Bind the probe center to the fresh measured start pose')
        if np.max(abs(initial_frame.velocity[:6]))>.03:raise ValueError('Probe start is not stationary')
        if not controller._holding or controller._last_command is None or not controller.load_support_ready:
            raise ValueError('Existing controller must already provide healthy supported hold')
        if np.max(abs(controller._last_command.vel))>1e-10:raise ValueError('Existing desired velocity is not zero')
        if history.state is None or not np.all(history.known) or history.fault or not np.all(history.final_accepted):
            raise ValueError('All six prior SDK submissions must be known; never assume enable/readback confirms delivery')
        self.legs=make_legs(self.center,settings);self.controller=controller
        self.frame=initial_frame;self.last_ns=int(now_ns);self.phase='awaiting_start'
        self.phase_start_ns=int(now_ns);self.index=0;self.stop_reason=None;self.started=False
        self.target=self.center.copy();self.history=[]
        self.delivery_history=history;self.pending=None;self.command_id=0

    def start(self):
        if self.started or self.phase!='awaiting_start':raise RuntimeError('A probe block can start only once')
        self.controller.resume_tracking(self.center)
        self.started=True;self.phase='baseline';self.phase_start_ns=self.last_ns

    def _hold(self,reason):
        if self.stop_reason is None or self.stop_reason=='complete' and reason!='complete':
            self.stop_reason=str(reason)
            self.delivery_history.powered_hold(self.controller,self.frame.position[:6],.02,
                self.frame.velocity[:6],refresh=False)
            self.phase='complete_hold' if reason=='complete' else 'abort_hold'

    def stop(self,reason='operator_stop'):
        # Call only on the owner/control thread. Signal handlers enqueue a stop.
        self._hold(reason)

    def _stationary(self,now_ns,q,v):
        self.history.append((now_ns,q.copy(),v.copy()))
        self.history=[row for row in self.history if now_ns-row[0]<=1_000_000_000]
        return (len(self.history)>=40 and now_ns-self.history[0][0]>=950_000_000
                and np.max(abs(np.array([row[2] for row in self.history])))<.03
                and np.max(np.ptp(np.array([row[1] for row in self.history]),axis=0))<np.radians(.15))

    def confirm_submission(self, command_id, history):
        """SDK acceptance is explicitly checked; it is never a motor ACK.

        The owner first updates its existing MITSubmissionHistory from the real
        send results. Even a failed partial send replaces recovery provenance.
        """
        if self.pending is None or command_id!=self.command_id:
            self._hold('submission_token_mismatch');return False
        if history.state is None or not np.all(history.known):
            self._hold('sdk_history_unknown');return False
        self.delivery_history=history
        matches=(history.state is not None and np.all(history.known) and np.all(history.final_accepted)
            and not history.fault and all(np.array_equal(getattr(history.state.command,key),getattr(self.pending,key)) for key in FIELDS))
        if not matches:
            self._hold('sdk_submission_fault');return False
        self.pending=None
        return True

    def tick(self, frame, now_ns, *, delivery_healthy=True, recording_healthy=True):
        now_ns=int(now_ns);dt=(now_ns-self.last_ns)/1e9
        reason=validate_feedback(frame,now_ns,self.frame)
        current=reason is None
        if current:self.frame=frame
        if self.pending is not None:self._hold('submission_unconfirmed')
        if reason:self._hold(reason)
        if not delivery_healthy:self._hold('submission_fault')
        if not recording_healthy:self._hold('recording_fault')
        if not 0<dt<=self.settings.max_period_s:self._hold('control_period')
        self.last_ns=now_ns
        q=self.frame.position[:6];v=self.frame.velocity[:6];tau=self.frame.torque[:6]
        if np.any(q<C.ARM_LOWER) or np.any(q>C.ARM_UPPER):self._hold('physical_joint_bound')
        if np.max(abs(v))>self.settings.measured_speed_rad_s:self._hold('measured_speed')
        if np.any(abs(tau)>np.r_[24.,24.,24.,6.,6.,6.]):self._hold('measured_torque')
        elapsed=(now_ns-self.phase_start_ns)/1e9
        leg=self.legs[self.index] if self.index<len(self.legs) else None
        if self.phase=='baseline':
            stable=self._stationary(now_ns,q,v)
            if elapsed>=self.settings.baseline_s and stable:
                self.phase='move';self.phase_start_ns=now_ns;elapsed=0.
            elif elapsed>self.settings.baseline_s+self.settings.settle_timeout_s:
                self._hold('baseline_not_stationary')
        if self.phase=='move':
            self.target,_,_,done,_=cruise(leg,elapsed,self.settings)
            if done:self.phase='dwell';self.phase_start_ns=now_ns;self.history=[]
        elif self.phase=='dwell':
            self.target=leg.end.copy();stable=self._stationary(now_ns,q,v)
            if elapsed>=self.settings.dwell_s and stable:
                self.index+=1
                if self.index==len(self.legs):self._hold('complete')
                else:self.phase='move';self.phase_start_ns=now_ns
            elif elapsed>self.settings.settle_timeout_s:self._hold('dwell_not_stationary')
        leg=self.legs[self.index] if self.index<len(self.legs) else None
        if self.started and self.phase not in ('baseline','complete_hold','abort_hold') and leg is not None:
            other=np.arange(6)!=leg.joint
            if np.max(abs(q[other]-self.center[other]))>self.settings.other_joint_drift_rad:
                self._hold('unprobed_joint_moved')
        if np.max(abs(self.controller.shaper.p-q))>self.settings.tracking_error_rad:
            self._hold('tracking_error')
        if self.stop_reason is not None or not self.started:
            command=self.controller.hold_command(q,max(.005,min(dt if dt>0 else .02,.06)),v,refresh=current)
        else:
            command=self.controller.step(self.target,q,dt,v)
            if self.controller.limit_guard_emergency or self.controller.load_support_fault:
                self._hold('controller_guard_or_support_fault')
            elif leg is not None:
                other=np.arange(6)!=leg.joint
                if np.max(abs(command.pos[other]-self.center[other]))>self.settings.other_reference_drift_rad:
                    self._hold('unprobed_reference_changed')
            if self.stop_reason:
                command=self.controller.hold_command(q,dt,v,refresh=False)
        self.history=self.history if self.phase in ('baseline','dwell') else []
        self.command_id+=1;self.pending=copy_command(command)
        motion_phase='none'
        if self.phase=='move' and leg is not None:motion_phase=cruise(leg,(now_ns-self.phase_start_ns)/1e9,self.settings)[2]
        return dict(command=command,command_id=self.command_id,target=self.target.copy(),phase=self.phase,
            leg_index=self.index,joint=None if leg is None else leg.joint+1,motion_phase=motion_phase,
            stop_reason=self.stop_reason,observation_current=current,
            observation_read_end_ns=self.frame.read_end_ns,decoder_sequence=self.frame.sequence.copy(),
            raw_motor_position_rad=self.frame.position.copy(),raw_motor_velocity_rad_s=self.frame.velocity.copy(),
            raw_motor_torque_nm=self.frame.torque.copy(),
            feedback=feedback_snapshot(frame,fault=not current),control_dt=dt,
            command_status='prepared_not_submitted')
