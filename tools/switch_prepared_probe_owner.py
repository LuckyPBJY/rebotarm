#!/usr/bin/env python3
"""One supported RELEASE -> CONNECT -> ENABLE transition, never START motion.

Requires the operator's current explicit supported-arm confirmation. The tool
does not open hardware. Existing owners perform every bus/enable operation.
No repeated enable, process kill, serial takeover or automatic motion fallback.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C


class TransitionError(RuntimeError):pass


def atomic(path,value):
    temporary=path.with_suffix('.switching')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def alive(pid):
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False


def check_status(status,clock_ns):
    if not 0<=clock_ns()-int(status['host_mono_ns'])<=600_000_000:
        raise TransitionError('Status is stale; no transition command issued')


def transition(live,prepared,*,operator_support_confirmed=False,
               process_alive=alive,clock_ns=time.monotonic_ns,sleep=time.sleep,notify=print):
    if not operator_support_confirmed:raise TransitionError('Current operator support confirmation is required')
    old=Path(live['output']);new=Path(prepared['output'])
    if old==new or live['pid']==prepared['pid']:raise TransitionError('Owners must be distinct')
    if not process_alive(live['pid']) or not process_alive(prepared['pid']):raise TransitionError('A required owner is not live')
    old_status=json.loads((old/'status.json').read_text());new_status=json.loads((new/'status.json').read_text())
    for status,pid in ((old_status,live['pid']),(new_status,prepared['pid'])):
        check_status(status,clock_ns)
        if status['pid']!=pid:raise TransitionError('Status PID does not match locator')
    if (not old_status.get('motors_enabled') or old_status.get('released')
            or old_status['phase'] not in ('fault_hold','complete_hold','awaiting_start')
            or not old_status.get('observation_current') or not old_status.get('gravity_ready')):
        raise TransitionError('Old owner must have current healthy powered hold')
    q=np.radians(np.asarray(old_status['q_deg'],float))
    if (q.shape!=(7,) or not np.isfinite(q).all() or np.any(q[:6]<C.ARM_LOWER)
            or np.any(q[:6]>C.ARM_UPPER) or not C.GRIPPER_COMMAND_MIN_RAD<=q[6]<=C.GRIPPER_COMMAND_MAX_RAD):
        raise TransitionError('Current measured pose cannot seed a supported enable')
    if (new_status['phase']!='prewarmed_waiting_connect' or new_status.get('bus_open') is not False
            or new_status.get('controls_motors') is not False or not new_status.get('geometry_ready')):
        raise TransitionError('New process must be prewarmed with no motor bus')
    manifest=json.loads((new/'manifest.json').read_text())
    for relative,expected in manifest['source_sha256'].items():
        if hashlib.sha256((PACKAGE/relative).read_bytes()).hexdigest()!=expected:
            raise TransitionError('Prepared source changed; no transition command issued')
    journal=dict(operator_support_confirmed=True,old=live,prepared=prepared,events=[],complete=False,motion_started=False)
    def event(phase):
        journal['events'].append(dict(phase=phase,host_mono_ns=int(clock_ns())))
        atomic(new/'switch_journal.json',journal);notify(phase)
    def send(folder,action,**extra):
        atomic(folder/'control.json',dict(id=int(clock_ns()),action=action,**extra))
    def timing_only_stop(status):
        return (status.get('phase')=='fault_hold' and status.get('timing_only_feedback_stops',0)>0
            and not status.get('fatal_recovery_reasons'))
    def recovered_timing_hold(status):return timing_only_stop(status) and status.get('observation_current')
    def wait(folder,pid,predicate,seconds,*,released_owner_may_exit=False):
        deadline=clock_ns()+int(seconds*1e9)
        while clock_ns()<deadline:
            try:status=json.loads((folder/'status.json').read_text())
            except (OSError,ValueError):status=None
            live_now=process_alive(pid)
            if status is not None:
                if status.get('pid')!=pid:raise TransitionError('Transition status PID changed')
                if status.get('release_failed') or status.get('phase')=='release_failed':
                    raise TransitionError('Disable submission failed; motor state is unknown, keep supporting: '+str(status.get('release_error')))
                # The manager may publish its first identity/phase snapshot
                # before the control thread has completed its first read.
                # Keep observing that same live process until a timed frame.
                fresh='host_mono_ns' in status and 0<=clock_ns()-int(status['host_mono_ns'])<=600_000_000
                terminal_release=(released_owner_may_exit and status.get('released') and not status.get('motors_enabled'))
                if (fresh or terminal_release) and predicate(status) and (live_now or released_owner_may_exit):return status
                if folder==new and (status['phase'] in ('refused_disabled','released')
                        or status['phase']=='fault_hold' and not timing_only_stop(status)):
                    raise TransitionError('New owner refused transition: '+str(status.get('reason')))
            if not live_now:raise TransitionError('Owner exited during transition; keep supporting the arm')
            # Blocking bus/enable transactions may leave the previous snapshot
            # temporarily stale. Observe the same live process until its stage
            # deadline; stale observations never trigger a restart or re-enable.
            sleep(.02)
        raise TransitionError('Transition timed out; keep supporting the arm, no automatic retry')
    try:
        event('preflight_passed_keep_supporting')
        send(old,'RELEASE',operator_support_confirmed=True)
        wait(old,live['pid'],lambda s:s.get('released') and not s.get('motors_enabled'),3.,released_owner_may_exit=True)
        event('old_owner_released_keep_supporting')
        send(new,'CONNECT')
        wait(new,prepared['pid'],lambda s:s['phase']=='awaiting_enable',5.)
        event('new_owner_connected_disabled_keep_supporting')
        send(new,'ENABLE',operator_support_confirmed=True)
        wait(new,prepared['pid'],lambda s:s.get('motors_enabled') and (
            s['phase'] in ('warming_support','awaiting_start') or recovered_timing_hold(s)),3.)
        event('new_owner_enabled_keep_supporting_until_gravity_ready')
        wait(new,prepared['pid'],lambda s:(s['phase']=='awaiting_start' or recovered_timing_hold(s)) and s.get('gravity_ready'),12.)
        journal['complete']=True;event('powered_hold_ready_wait_for_hands_off_before_START')
        return journal
    except Exception as error:
        journal['error']=str(error);event('transition_failed_keep_supporting_no_automatic_retry')
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-operator-support',action='store_true')
    args=parser.parse_args()
    live_path=PACKAGE/'logs/joint_identification_live_current.json'
    live=json.loads(live_path.read_text())
    prepared=json.loads((PACKAGE/'logs/joint_identification_prepared_current.json').read_text())
    transition(live,prepared,operator_support_confirmed=args.confirm_operator_support,
               notify=lambda message:print(message,flush=True))
    atomic(live_path,{**prepared,'mode':'active_powered_hold_waiting_hands_off',
        'previous_owner':live,'transition_journal':str(Path(prepared['output'])/'switch_journal.json')})


if __name__=='__main__':main()
