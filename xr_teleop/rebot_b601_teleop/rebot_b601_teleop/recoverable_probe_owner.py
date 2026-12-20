"""Explicit checked recovery for a future probe-owner launch.

This module is not imported by the currently running identification program.
RECHECK only returns to awaiting_start after healthy stationary hold and a new
geometry check. It never enables/disables, resets the controller, or starts a
trajectory. Communication, thermal and controller faults remain unrecoverable.
"""
import queue

import numpy as np

from . import config as C
from .joint_identification import validate_feedback
from .joint_probe_owner import ProbeOwner


class RecoverableProbeOwner(ProbeOwner):
    # Same reviewed paths and endpoints; collect the missing J3 directions
    # before returning to the J2 motion that aborted the original pilot.
    probe_joint_order=(2,1)
    recoverable_reasons=frozenset(('unprobed_joint_moved','tracking_error',
        'baseline_not_stationary','dwell_not_stationary','operator_stop','complete'))

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.recovery_requests=queue.SimpleQueue()
        self.recovery_events=[];self.fatal_recovery_reasons=[]
        self.settle_frames=[];self.recovery_pending=None;self.recovery_count=0
        self.previous_recovery_frame=None
        self.recoverable_feedback_reasons=set();self.timing_only_feedback_stops=0

    def request(self,action):
        if str(action).upper()=='RECHECK':self.recovery_requests.put('RECHECK')
        else:super().request(action)

    def fault(self,reason):
        warming=self.phase=='warming_support'
        # A cancelled geometry job has no response token in the original
        # service. Refuse another recovery rather than consume its stale result
        # as if it belonged to a newly checked path.
        if self.recovery_pending is not None or self.geometry_pending is not None:
            if 'recovery_geometry_interrupted' not in self.fatal_recovery_reasons:
                self.fatal_recovery_reasons.append('recovery_geometry_interrupted')
        timing_only=self._timing_only_feedback_failure(str(reason))
        if timing_only:
            self.timing_only_feedback_stops+=1
            if self.timing_only_feedback_stops<=2:self.recoverable_feedback_reasons.add(str(reason))
            else:timing_only=False
        if str(reason) not in self.recoverable_reasons and not timing_only:
            if str(reason) not in self.fatal_recovery_reasons:
                self.fatal_recovery_reasons.append(str(reason))
        self.fatal_recovery_reasons=self.fatal_recovery_reasons[-32:]
        self.recovery_pending=None
        super().fault(reason)
        if (warming and timing_only and self.c._holding and self.history.state is not None
                and np.all(self.history.known) and np.all(self.history.final_accepted)
                and not self.history.fault and not self.c.load_support_fault):
            # The accepted warm-up hold already owns its reference/support.
            # Keep its gravity ramp instead of rebasing partial startup support
            # and cancelling the rest of that ramp as inherited external force.
            self._fault_needs_rebase=False

    def _timing_only_feedback_failure(self,reason):
        frame=self.attempt
        if not reason.startswith('feedback:') or frame is None or frame.complete:return False
        allowed={'host_deadline_exceeded','cache_age_upper_bound_exceeded','acquisition_deadline_exceeded'}
        if not frame.issues or not set(frame.issues)<=allowed or frame.status!=0:return False
        arrays=(frame.position,frame.velocity,frame.torque,frame.temperature_mos,frame.temperature_rotor)
        if any(np.asarray(a).shape!=(7,) for a in arrays) or not np.isfinite(np.concatenate(arrays)).all():return False
        if (not np.all(frame.valid) or not np.all(frame.fresh) or np.any(frame.sequence==0)
                or not np.all(frame.request_submitted) or np.any(frame.request_error)
                or np.any(frame.motor_status!=1) or max(np.max(frame.temperature_mos),np.max(frame.temperature_rotor))>60):return False
        # Only a complete native transaction delayed at the host boundary is
        # eligible for later explicit requalification. Its raw frame is still
        # rejected for control; no automatic trajectory continuation occurs.
        return (0<frame.native_elapsed_ns<=8_000_000
            and 0<frame.read_end_ns-frame.read_start_ns<=40_000_000)

    def _event(self,kind,reason):
        self.recovery_events.append(dict(kind=kind,reason=str(reason),host_mono_ns=int(self.clock_ns())))
        self.recovery_events=self.recovery_events[-64:]

    def _geometry_result(self):
        previous=self.probe
        super()._geometry_result()
        if self.probe is not None and self.probe is not previous:
            if self.probe.phase!='baseline':raise RuntimeError('Reordering is only allowed before probe motion')
            original=self.probe.legs
            self.probe.legs=tuple(leg for joint in self.probe_joint_order for leg in original if leg.joint==joint)
            if len(self.probe.legs)!=len(original):raise RuntimeError('Probe plan lost legs')

    def _healthy_hold(self):
        if (not self.enabled or self.released or self.frame is None
                or self.phase not in ('fault_hold','complete_hold')
                or not self.snapshot.get('observation_current')):return False
        issue=validate_feedback(self.frame,self.clock_ns(),self.previous_recovery_frame)
        if issue:
            # This second check runs after send/logging. A scheduling delay
            # here resets the settling window; input freshness was already
            # checked by _read(). A real stale input still calls fault().
            if issue=='feedback_stale':return False
            reason='recovery_feedback:'+issue
            if reason not in self.fatal_recovery_reasons:self.fatal_recovery_reasons.append(reason)
            self.fatal_recovery_reasons=self.fatal_recovery_reasons[-32:]
            return False
        if (self.history.state is None or self.history.fault or not np.all(self.history.known)
                or not np.all(self.history.final_accepted)
                or getattr(self.transport,'_mit_tick_fault',False)):return False
        if (self.writer.error or self.c.load_support_fault or self.c.limit_guard_emergency
                or not self.c.load_support_ready or not self.c._holding
                or self.command is None or np.max(abs(self.command.vel))>1e-10):return False
        if np.any(self.frame.position[:6]<C.ARM_LOWER) or np.any(self.frame.position[:6]>C.ARM_UPPER):return False
        if not C.GRIPPER_COMMAND_MIN_RAD<=self.frame.position[6]<=C.GRIPPER_COMMAND_MAX_RAD:return False
        return True

    def _stationary_hold(self):
        if len(self.settle_frames)<90:return False
        span=self.settle_frames[-1][0]-self.settle_frames[0][0]
        return (span>=1_950_000_000
            and np.max(abs(np.array([x[2] for x in self.settle_frames])))<.03
            and np.max(np.ptp(np.array([x[1] for x in self.settle_frames]),axis=0))<np.radians(.15))

    def _recheck(self):
        if self.recovery_pending is not None:raise ValueError('A recovery path check is already pending')
        if self.fatal_recovery_reasons:raise ValueError('Nonrecoverable fault history:'+str(self.fatal_recovery_reasons))
        if self.reason not in self.recoverable_reasons and self.reason not in self.recoverable_feedback_reasons:
            raise ValueError('Cause is not a recoverable probe stop')
        if self.recovery_count>=1 and self.reason!='complete' and self.reason not in self.recoverable_feedback_reasons:
            raise ValueError('One checked non-timing fault recovery per owner launch; repeated faults need review')
        if not self._stationary_hold():raise ValueError('Two seconds of healthy stationary powered hold required')
        q=self.frame.position[:6].copy();grip=float(self.frame.position[6])
        # Enforce the ordinary endpoint bounds before dispatching geometry.
        from .joint_identification import make_legs
        make_legs(q,self.settings)
        self.geometry.request(q,grip)
        self.recovery_pending=(q,grip,int(self.clock_ns()))
        self._event('checking','fresh_current_pose')

    def _finish_recheck(self,healthy):
        if self.recovery_pending is None:return
        q,grip,started=self.recovery_pending
        result=self.geometry.poll()
        if result is None:
            if self.clock_ns()-started>5_000_000_000:
                self.recovery_pending=None;self._event('rejected','geometry_timeout')
                self.fatal_recovery_reasons.append('recovery_geometry_timeout')
            return
        self.recovery_pending=None
        if not healthy or not self._stationary_hold() or self.fatal_recovery_reasons:
            self._event('rejected','hold_health_changed');return
        if result.get('error') or result.get('issues'):
            self._event('rejected','geometry_rejected:'+str(result));return
        if (np.max(abs(self.frame.position[:6]-q))>np.radians(.05)
                or abs(float(self.frame.position[6])-grip)>.005):
            self._event('rejected','pose_changed_during_geometry_check');return
        # Protocol state only. Do not reset/rebase/relabel the held force, the
        # accepted SDK history, reference, gravity provider or friction states.
        self.probe=None;self._born_frame_ns=None;self.stop_latched=False
        self._fault_needs_rebase=False;self.reason=None;self.phase='awaiting_start'
        self.target=self.c.shaper.p.copy();self.recovery_count+=1
        self._event('ready','separate_START_required')

    def tick(self):
        super().tick()
        if self.released or self.release_failed:return
        healthy=self._healthy_hold()
        now=int(self.clock_ns())
        if healthy:
            self.settle_frames.append((now,self.frame.position[:6].copy(),self.frame.velocity[:6].copy()))
            self.settle_frames=[x for x in self.settle_frames if now-x[0]<=2_000_000_000]
        else:self.settle_frames=[]
        self.previous_recovery_frame=self.frame
        self._finish_recheck(healthy)
        while not self.recovery_requests.empty():
            self.recovery_requests.get()
            try:self._recheck()
            except Exception as error:self._event('rejected',str(error))
        self.snapshot.update(phase=self.phase,reason=self.reason,recovery_count=self.recovery_count,
            planned_joint_order=[j+1 for j in self.probe_joint_order],
            recovery_pending=self.recovery_pending is not None,
            recovery_events=list(self.recovery_events),fatal_recovery_reasons=list(self.fatal_recovery_reasons))
        self.snapshot.update(timing_only_feedback_stops=self.timing_only_feedback_stops)
