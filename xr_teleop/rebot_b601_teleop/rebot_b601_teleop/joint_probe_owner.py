"""Live probe owner: one feedback/send thread, explicit enable/start/release.

Runtime faults and SIGINT request supported hold, never automatic unload. The
interface is injected; this module itself never opens a bus or enables motors.
"""
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from . import config as C
from .joint_identification import JointProbe,make_legs,validate_feedback
from .mit_delivery import MITSubmissionHistory,SubmittedState,delivery_snapshot
from .feedback_record import feedback_snapshot,FEEDBACK_SPEC


def csv_header(extra_columns=()):
    base=['host_mono_ns','control_dt','phase','reason','leg','joint','observation_current','observation_read_end_ns']
    base += [f'{name}{j}' for name in ('raw_position','raw_velocity','raw_torque','temperature_mos','temperature_rotor','motor_status') for j in range(1,8)]
    base += [f'{name}{j}' for name in ('target','reference','velocity_ff','torque_ff','kp','kd','reference_v','reference_a',
        'gravity','hold_bias','friction_dynamic','friction_carried','modal_tau') for j in range(1,7)]
    from .mit_delivery import DELIVERY_SPEC
    base += [name if not shape else f'{name}{j+1}' for name,(shape,_) in DELIVERY_SPEC.items() for j in range(shape[0] if shape else 1)]
    base += ['feedback_'+name if not shape else f'feedback_{name}{j+1}' for name,(shape,_) in FEEDBACK_SPEC.items() for j in range(shape[0] if shape else 1)]
    base += ['probe_control_dt']
    base += list(extra_columns)
    return ','.join(base)+'\n'


class ProbeOwner:
    def __init__(self,device,controller,writer,geometry,settings,*,dispatch=None,clock_ns=time.monotonic_ns):
        self.dev=device;self.c=controller;self.writer=writer;self.geometry=geometry;self.settings=settings;self.clock_ns=clock_ns
        if dispatch is None:
            from .hardware_controller import RebotB601DMHardwareController as HC
            dispatch=HC._dispatch_mit
        self.dispatch=dispatch;self.history=MITSubmissionHistory(6)
        self.transport=SimpleNamespace(robot=device,joint_controller=controller,_mit_history=self.history,
            _q_meas=None,_vel_meas=None,_last_control_dt=.02,_mit_delivery_healthy=True)
        self.phase='awaiting_enable';self.reason=None;self.enabled=False;self.released=False
        self.frame=None;self.attempt=None;self.last_ns=None;self.probe=None;self.target=None;self.command=None
        self.gripper=None;self.geometry_pending=None;self.geometry_attempts=0;self.stop_latched=False
        self.snapshot={};self.commands=queue.SimpleQueue();self.rows=0
        self._fault_needs_rebase=False;self._born_frame_ns=None;self._enable_deadline_ns=0
        self._probe_control_dt=float('nan')
        self.fault_count=0;self.fault_reasons=[]
        self.release_requested=threading.Event();self.release_failed=False;self.release_error=None

    def request(self,action):
        action=str(action).upper()
        if action=='RELEASE':self.release_requested.set()
        else:self.commands.put(action)

    @property
    def motor_enable_status(self):
        # Disable submission failure leaves physical state unknown. Keeping
        # enabled=True internally is last-known state, never a fresh readback.
        return None if self.release_failed else self.enabled

    def _release(self):
        self.release_requested.clear();self.stop_latched=True;self.geometry_pending=None
        self.phase='releasing'
        try:
            if self.enabled:self.dev.close()
        except Exception as error:
            self.release_failed=True;self.release_error=type(error).__name__+':'+str(error)
            self.phase='release_failed';self.reason='disable_submission_failed:'+self.release_error
        else:
            self.enabled=False;self.released=True;self.phase='released'
        self.snapshot={**self.snapshot,'phase':self.phase,'reason':self.reason,
            'motors_enabled':self.motor_enable_status,'released':self.released,
            'release_failed':self.release_failed,'release_error':self.release_error,
            'controls_motors':False,'disable_submission_complete':self.released,
            'host_mono_ns':self.clock_ns()}

    def _read(self):
        try:
            self.dev.read_state();frame=self.dev.last_feedback_frame
            if frame is None or not frame.complete:raise RuntimeError('Native seven-axis feedback unavailable')
            self.attempt=frame
            now=self.clock_ns()
            if not 0<=now-frame.read_end_ns<=20_000_000:raise RuntimeError('Fresh feedback deadline exceeded')
            self.frame=frame
            return True
        except Exception as error:
            self.attempt=getattr(error,'frame',None) or getattr(self.dev,'last_feedback_frame',None)
            self.fault('feedback:'+str(error))
            return False

    def fault(self,reason):
        self.fault_count+=1
        if str(reason) not in self.fault_reasons:
            self.fault_reasons.append(str(reason));self.fault_reasons=self.fault_reasons[-32:]
        if not self.stop_latched:self._fault_needs_rebase=True
        if self.reason is None or self.reason=='complete':self.reason=str(reason)
        self.stop_latched=True;self.geometry_pending=None
        self.phase='fault_hold' if self.enabled else 'refused_disabled'
        if self.probe is not None:self.probe.stop(self.reason)

    def _enable(self):
        if self.enabled or self.stop_latched or self.frame is None:return
        f=self.frame;q=f.position[:6]
        if np.any(f.motor_status!=0):raise ValueError('Refuse takeover: expected all seven motors disabled')
        if np.max(np.r_[f.temperature_mos,f.temperature_rotor])>60:raise ValueError('Motor temperature exceeds60C')
        if np.any(q<C.ARM_LOWER) or np.any(q>C.ARM_UPPER):raise ValueError('Current pose outside configured arm bounds')
        if not C.GRIPPER_COMMAND_MIN_RAD<=f.position[6]<=C.GRIPPER_COMMAND_MAX_RAD:
            raise ValueError('Gripper lies outside calibrated command range; no automatic correction')
        # ENABLE seeds the latest measured pose only. Probe geometry belongs
        # to START after supported hold and hands-off settling, not a stale
        # hand-held pose before mode/enable transactions.
        self.c.gravity_support.validate_pose(q)
        self.phase='enabling_supported'
        try:self.dev.enable(mit_gains=(self.c.kp.copy(),self.c.kd.copy()))
        except BaseException:
            # ENABLE is accepted only while the operator is supporting the arm.
            # Startup failures may leave partial enable; disable before exit.
            self.dev.close();self.released=True
            raise
        self.enabled=True;self.stop_latched=False;self.reason=None;self.phase='warming_support'
        self._enable_deadline_ns=self.clock_ns()+1_000_000_000
        self.dev.read_state();self.frame=self.attempt=self.dev.last_feedback_frame
        initial=self.dev.last_arm_mit_command
        self.history.seed(initial);self.c.reset(initial.pos)
        # No last controller command yet: the normal startup blend must build
        # gravity support, rather than cancel it as inherited external support.
        self.c.enter_hold(self.frame.position[:6])
        self.target=self.c.shaper.p.copy();self.gripper=np.array([self.dev.last_gripper_mit_command.pos[0]])
        self.last_ns=self.clock_ns()

    def _start(self):
        if self.phase!='awaiting_start' or self.stop_latched:raise ValueError('Support is not ready for start')
        if validate_feedback(self.frame,self.clock_ns()):raise ValueError('Start requires current enabled full feedback')
        if np.max(abs(self.frame.velocity[:6]))>.03:raise ValueError('Remove external contact and wait for stationary feedback')
        make_legs(self.frame.position[:6],self.settings)
        self.geometry_pending=(self.frame.position[:6].copy(),int(self.clock_ns()))
        self.geometry.request(self.frame.position[:6],float(self.frame.position[6]))
        self.geometry_attempts=1;self.phase='checking_live_path'

    def _geometry_result(self):
        if self.geometry_pending is None:return
        result=self.geometry.poll()
        if result is None:
            if self.clock_ns()-self.geometry_pending[1]>5_000_000_000:self.fault('geometry_timeout')
            return
        if result.get('error') or result.get('issues'):
            self.fault('geometry_rejected:'+str(result));return
        checked=self.geometry_pending[0]
        if np.max(abs(self.frame.position[:6]-checked))>np.radians(.05):
            if self.geometry_attempts>=3:self.fault('pose_changed_during_geometry_check');return
            self.geometry_pending=(self.frame.position[:6].copy(),self.clock_ns());self.geometry_attempts+=1
            self.geometry.request(self.frame.position[:6],float(self.frame.position[6]));return
        self.probe=JointProbe(self.c,self.frame.position[:6],self.frame,self.clock_ns(),self.settings,history=self.history)
        self.probe.start();self.geometry_pending=None;self.phase='sampling';self._born_frame_ns=self.frame.read_end_ns

    def _send(self,command,dt):
        self.transport._q_meas=self.frame.position[:6].copy();self.transport._vel_meas=self.frame.velocity[:6].copy()
        self.transport._last_control_dt=max(.005,min(dt,.06))
        actual,_,_=self.dispatch(self.transport,command,self.gripper,
            (C.GRIPPER_MIT_KP,C.GRIPPER_MIT_KD,0.),False)
        if getattr(self.transport,'_mit_tick_fault',False):self.fault('sdk_submission_fault')
        self.command=actual
        return actual

    def _supported_hold(self,dt,fresh):
        q=self.frame.position[:6];v=self.frame.velocity[:6];period=max(.005,min(dt if dt>0 else .02,.06))
        if self.history.state is None:raise RuntimeError('No accepted support payload available')
        if self._fault_needs_rebase or not self.c._holding:
            self.history.powered_hold(self.c,q,period,v,refresh=False)
            self._fault_needs_rebase=False
        return self.c.hold_command(q,period,v,refresh=fresh)

    def tick(self):
        # Explicit supported RELEASE must not wait for another bus read, queued
        # START or recording operation. After a failed disable no MIT retries
        # may use a partly disabled or disconnected bus.
        if self.released or self.release_failed:return
        if self.release_requested.is_set():self._release();return
        self._probe_control_dt=float('nan')
        fresh=self._read();now=self.clock_ns();dt=.02 if self.last_ns is None else (now-self.last_ns)/1e9;self.last_ns=now
        if self.release_requested.is_set():self._release();return
        while not self.commands.empty():
            action=self.commands.get()
            try:
                if action=='ENABLE':self._enable();dt=.02;now=self.clock_ns()
                elif action=='START':self._start()
                elif action=='STOP':self.fault('operator_stop')
                elif action=='RELEASE':
                    self._release();return
                else:raise ValueError('Unknown owner command')
            except Exception as error:self.fault(str(error))
        if self.enabled:
            pending_enable=(self.phase=='warming_support' and self.clock_ns()<=self._enable_deadline_ns
                            and np.all(np.isin(self.frame.motor_status,[0,1])))
            if fresh and not pending_enable and validate_feedback(self.frame,self.clock_ns()):self.fault('motor_state_or_feedback_provenance')
            if np.max(np.r_[self.frame.temperature_mos,self.frame.temperature_rotor])>60:self.fault('motor_temperature')
            if not 0<dt<=self.settings.max_period_s:self.fault('control_period')
            if self.writer.error:self.fault('recording_fault:'+self.writer.error)
            try:
                if self.phase=='checking_live_path':self._geometry_result()
                if self.probe is not None and fresh and self.frame.read_end_ns==self._born_frame_ns:
                    self._probe_control_dt=dt
                    self._send(self.c.step(self.probe.center,self.frame.position[:6],dt,self.frame.velocity[:6]),dt)
                    self._born_frame_ns=None
                elif self.probe is not None:
                    row=self.probe.tick(self.attempt,self.clock_ns(),
                        delivery_healthy=not getattr(self.transport,'_mit_tick_fault',False),recording_healthy=not self.writer.error)
                    self._probe_control_dt=row['control_dt']
                    cmd=self._send(row['command'],dt)
                    if not self.probe.confirm_submission(row['command_id'],self.history):self.fault('probe_submission_fault')
                    if self.probe.stop_reason:
                        self.reason=self.probe.stop_reason
                        self.phase='complete_hold' if self.probe.stop_reason=='complete' else 'fault_hold'
                elif self.stop_latched:
                    self._send(self._supported_hold(dt,fresh),dt)
                else:
                    cmd=self.c.step(self.target,self.frame.position[:6],max(.005,min(dt,.06)),self.frame.velocity[:6])
                    self._send(cmd,dt)
                    if self.c.load_support_fault or self.c.limit_guard_emergency:self.fault('controller_support_or_guard_fault')
                    elif self.phase=='warming_support' and self.c.load_support_ready and np.all(self.frame.motor_status==1):self.phase='awaiting_start'
            except Exception as error:
                self.fault(type(error).__name__+':'+str(error))
                try:self._send(self._supported_hold(dt,False),dt)
                except Exception as hold_error:self.reason+='; hold_send:'+str(hold_error)
        self._record(now,dt,fresh)

    def _record(self,now,dt,fresh):
        f=self.frame;cmd=self.command
        state=self.phase;reason=(self.reason or '').replace(',',';').replace('\n',' ')
        row=[now,dt,state,reason,self.probe.index if self.probe else -1,
             self.probe.legs[self.probe.index].joint+1 if self.probe and self.probe.index<len(self.probe.legs) else -1,
             int(fresh),f.read_end_ns if f else 0]
        row += [int(x) if name=='motor_status' and f is not None else float(x) for name in ('position','velocity','torque','temperature_mos','temperature_rotor','motor_status')
                for x in (getattr(f,name) if f else np.full(7,np.nan))]
        values=[self.probe.target if self.probe else self.target]
        values += [getattr(cmd,k) if cmd else None for k in ('pos','vel','tau','kp','kd')]
        values += [self.c.shaper.v,self.c.shaper.a,self.c.gravity_support.frame.applied,self.c.hold_bias,
            self.c.motion_friction.dynamic if self.c.motion_friction else None,
            self.c.motion_friction.carried if self.c.motion_friction else None,
            self.c.velocity_feedback.applied if self.c.velocity_feedback else None]
        row += [format(float(x),'.17g') for value in values for x in (value if value is not None else np.full(6,np.nan))]
        from .mit_delivery import DELIVERY_SPEC
        delivery=delivery_snapshot(self.history if self.history.state else None,
            gripper_requested=self.enabled,gripper_accepted=getattr(self.transport,'_mit_gripper_accepted',False),period_fault=dt>.06)
        row += [format(float(x),'.17g') if np.issubdtype(dtype,np.floating) else int(x)
                for name,(_,dtype) in DELIVERY_SPEC.items() for x in np.asarray(delivery[name]).reshape(-1)]
        feedback=feedback_snapshot(self.attempt,fault=not fresh)
        row += [format(float(x),'.17g') if np.issubdtype(dtype,np.floating) else int(x)
                for name,(_,dtype) in FEEDBACK_SPEC.items() for x in np.asarray(feedback[name]).reshape(-1)]
        row += [format(self._probe_control_dt,'.17g')]
        row += list(self._extra_record_values())
        if not self.writer.submit(row) and self.enabled:self.fault('recording_fault:'+str(self.writer.error))
        self.rows+=1
        self.snapshot=dict(phase=self.phase,reason=self.reason,motors_enabled=self.enabled,released=self.released,
            fault_count=self.fault_count,fault_reasons=list(self.fault_reasons),
            rows_submitted=self.rows,gravity_ready=self.c.load_support_ready,
            q_deg=None if f is None else np.degrees(f.position).tolist(),
            gravity_activation=self.c.gravity_support.frame.activation,host_mono_ns=now,
            completed_legs=self.probe.index if self.probe else 0,planned_legs=16,
            observation_current=fresh,writer_error=self.writer.error)

    def _extra_record_values(self):return ()
