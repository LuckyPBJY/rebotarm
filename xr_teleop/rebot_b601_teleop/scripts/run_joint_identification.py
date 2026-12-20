#!/usr/bin/env python3
"""One current-pose real identification block. Default is a device-free dry run.

--execute opens feedback while disabled. ENABLE requires supported-arm notice;
START requires hands-off notice. STOP/SIGINT/SIGTERM latch supported hold.
RELEASE alone unloads. Never moves between historical posture proposals.
"""
import argparse
import hashlib
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_identification import ProbeSettings,make_legs
from rebot_b601_teleop.joint_probe_owner import ProbeOwner,csv_header
from rebot_b601_teleop.diagnostic_io import require_recording_capacity,protect_standard_streams,safe_print as print
from prepare_joint_identification import build_recorded_controller,digest


def geometry_process(inbox,outbox):
    from plan_static_identification import build_geometry,inspect_path
    model,geometry=build_geometry();outbox.put({'ready':True})
    while True:
        item=inbox.get()
        if item is None:return
        q,grip=item
        try:
            legs=make_legs(np.asarray(q,float))
            result=inspect_path([np.asarray(q,float)]+[leg.end for leg in legs],model,geometry,
                                C.gripper_motor_rad_to_travel(grip))
        except Exception as error:result={'error':str(error)}
        outbox.put(result)


class GeometryService:
    def __init__(self):
        ctx=mp.get_context('spawn');self.input=ctx.Queue(1);self.output=ctx.Queue(1)
        self.process=ctx.Process(target=geometry_process,args=(self.input,self.output),daemon=True)
        self.process.start()
        if self.output.get(timeout=15.)!={'ready':True}:raise RuntimeError('Geometry worker startup failed')

    def request(self,q,grip):self.input.put_nowait((np.asarray(q,float).copy(),float(grip)))
    def poll(self):
        try:return self.output.get_nowait()
        except queue.Empty:
            if not self.process.is_alive():return {'error':'geometry worker exited'}
            return None
    def check(self,q,grip):
        self.request(q,grip);result=self.output.get(timeout=5.)
        if result.get('error'):raise ValueError(result['error'])
        return result
    def close(self):
        self.process.terminate();self.process.join(1.)
        self.input.cancel_join_thread();self.output.cancel_join_thread()
        self.input.close();self.output.close()


def close_readonly(device):
    """Close the bus without RebotArm.disconnect(), which disables motors."""
    for controller in device._arm._ctrl_map.values():controller.close_bus()
    for motor in device._arm._motor_map.values():motor.close()
    for controller in device._arm._ctrl_map.values():controller.close()
    device._arm._ctrl_map.clear();device._arm._motor_map.clear()
    device._arm._connected=False;device._connected=False


def atomic_json(path,value):
    temporary=path.with_suffix('.writing');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def wait_for_exclusive_connect(output,port,check_exclusive):
    """Prewarm without a bus; explicit CONNECT still must pass exclusivity.

    Used to shorten the later supported process transition. No motor interface
    has been constructed when this function runs. Cancellation only tears down
    prewarmed mathematical/recording workers, never the existing motor owner.
    """
    cancelled=threading.Event();last_id=None;error=None
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:cancelled.set())
    while not cancelled.is_set():
        status=dict(phase='prewarmed_waiting_connect',pid=os.getpid(),controls_motors=False,
            bus_open=False,geometry_ready=True,host_mono_ns=time.monotonic_ns(),connect_error=error)
        path=output/'control.json'
        if path.exists():
            try:
                message=json.loads(path.read_text())
                if message['id']!=last_id:
                    last_id=message['id'];action=message['action'].upper()
                    if action=='CANCEL':return False
                    if action=='CONNECT':
                        check_exclusive(port)
                        atomic_json(output/'status.json',{**status,'phase':'connecting_exclusive_bus'})
                        return True
                    error='Prewarmed process accepts CONNECT or CANCEL only'
            except Exception as failure:error=str(failure)
        status['connect_error']=error
        atomic_json(output/'status.json',status)
        cancelled.wait(.1)
    return False


def owner_action(message,*,prewarm_mode=False):
    """Validate manager requests; consume the pre-device CONNECT exactly once.

    CONNECT belongs to the prewarm manager and is never a motor-owner command.
    """
    action=message['action'].upper()
    if action=='ENABLE' and not message.get('operator_support_confirmed'):
        raise ValueError('ENABLE requires the operator to be supporting the arm')
    if action=='START' and not message.get('hands_off_confirmed'):
        raise ValueError('START requires removal of external support/contact')
    if action=='CONNECT' and prewarm_mode:return None
    return action


def main(*,owner_factory=ProbeOwner,controller_prepare=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--deps-dir',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--port',default=C.DEFAULT_ARM_PORT)
    ap.add_argument('--wait-for-connect',action='store_true',
        help='Prewarm with no motor bus; CONNECT requires the previous owner to have closed.')
    ap.add_argument('--control-cpu',type=int);ap.add_argument('--manager-cpu',type=int);ap.add_argument('--receiver-cpu',type=int)
    group=ap.add_mutually_exclusive_group();group.add_argument('--execute',action='store_true');group.add_argument('--dry-run',action='store_true')
    args=ap.parse_args();sys.path.insert(0,str(args.deps_dir.resolve()));protect_standard_streams()
    allowed=os.sched_getaffinity(0)
    for cpu in (args.control_cpu,args.manager_cpu,args.receiver_cpu):
        if cpu is not None and cpu not in allowed:raise ValueError('Requested CPU outside allowed affinity')
    if args.manager_cpu is not None:os.sched_setaffinity(0,{args.manager_cpu})
    plan=json.loads(args.plan.read_text())
    for name,expected in plan['source_sha256'].items():
        if digest(PACKAGE/name)!=expected:raise ValueError('Reviewed preparation source changed:'+name)
    if digest(plan['urdf_path'])!=plan['urdf_sha256']:raise ValueError('Reviewed URDF changed')
    live=plan['controller_live'];settings=ProbeSettings(**plan['settings'])
    controller=build_recorded_controller(live,plan['controller_info'],plan['urdf_path'])
    experiment=controller_prepare(controller) if controller_prepare is not None else None
    feedback=live['feedback_acquisition'];library=Path(feedback['library_path'])
    if digest(library)!=feedback['library_sha256']:raise ValueError('Reviewed ordered SDK changed')
    manifest=dict(kind='single_pose_J2_J3_identification',simulated=False,execute=args.execute,
        source_plan=str(args.plan.resolve()),plan_sha256=digest(args.plan),
        controller_live=controller.describe() if experiment is not None else live,
        baseline_controller_live=live if experiment is not None else None,
        experiment_profile=experiment,
        controller_parameters_changed=experiment is not None,automatic_pose_transitions=False,
        generated_target_amplitude_deg=float(np.degrees(settings.amplitude_rad)),generated_target_speeds_rad_s=list(settings.speeds_rad_s),
        planned_joint_order=[j+1 for j in getattr(owner_factory,'probe_joint_order',(1,2))],
        source_sha256={str(p.relative_to(PACKAGE)):digest(p) for p in (
            Path(__file__).resolve(),PACKAGE/'rebot_b601_teleop/joint_probe_owner.py',
            Path(inspect.getfile(owner_factory)).resolve(),
            *([Path(inspect.getfile(controller_prepare)).resolve()] if controller_prepare is not None else []),
            *[Path(p) for p in (experiment or {}).get('source_files',[])])},
        owner_class=owner_factory.__module__+'.'+owner_factory.__name__,
        checked_recovery_supported=hasattr(owner_factory,'recoverable_reasons'),
        prewarm_requires_explicit_connect=args.wait_for_connect,
        execution_affinity=dict(control_cpu=args.control_cpu,manager_cpu=args.manager_cpu,receiver_cpu=args.receiver_cpu),
        protocol='Disabled feedback -> explicit supported ENABLE -> startup support -> hands-off START -> probe -> supported hold'
            + (' -> explicit RECHECK -> fresh healthy hold and geometry -> separate START' if hasattr(owner_factory,'recoverable_reasons') else '')
            + ' -> explicit RELEASE',
        signals='SIGINT/SIGTERM enqueue STOP, never automatic disable',
        control_file=str((args.output/'control.json').resolve()),status_file=str((args.output/'status.json').resolve()),
        gripper='Existing calibrated MIT gains; hold startup measured angle; no open/close command',
        raw_position_units='radians for all seven motors; dimension7 is raw gripper motor angle, not normalized travel')
    print(json.dumps(manifest,indent=2),flush=True)
    if not args.execute:return
    if experiment is not None and experiment.get('live_trial_allowed') is False:
        raise ValueError('Offline physical-reproduction verification has not passed; no motor bus opened')
    require_recording_capacity(args.output)
    from collect_static_support import assert_exclusive
    if os.environ.get('MOTORBRIDGE_LIB')!=str(library):
        raise ValueError('Set MOTORBRIDGE_LIB to the exact reviewed isolated library before launch')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise ValueError('Live output must be empty; no capture is overwritten')
    atomic_json(args.output/'manifest.json',manifest)
    from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader
    from rebot_b601_teleop.async_telemetry import AsyncTelemetry
    from rebot_b601_teleop.interface import RebotB601DMInterface
    reader=NativeFeedbackReader(timeout_s=feedback['timeout_s'],maximum_skew_s=feedback['maximum_decoder_skew_s'],
        total_timeout_s=feedback['total_timeout_s'],expected_library_hash=feedback['library_sha256'])
    geometry=GeometryService();writer=None;device=None;owner=None;worker=None
    try:
        writer=AsyncTelemetry(args.output/'raw.csv',csv_header(getattr(owner_factory,'extra_csv_columns',())),capacity=512)
        if args.wait_for_connect and not wait_for_exclusive_connect(args.output,args.port,assert_exclusive):return
        assert_exclusive(args.port)
        device=RebotB601DMInterface(port=args.port,control_mode='mit',feedback_reader=reader)
        # connect()'s error cleanup disables; this read-only handshake must not.
        prior_threads={int(p.name) for p in Path('/proc/self/task').iterdir()}
        device._arm.connect();device._connected=True
        if args.receiver_cpu is not None:
            for task in Path('/proc/self/task').iterdir():
                if int(task.name) not in prior_threads:os.sched_setaffinity(int(task.name),{args.receiver_cpu})
        device.read_state()
        if np.any(device.last_feedback_frame.motor_status!=0):raise ValueError('Existing powered motors found; refusing controller takeover')
        owner=owner_factory(device,controller,writer,geometry,settings)
        def control_loop():
            if args.control_cpu is not None:os.sched_setaffinity(0,{args.control_cpu})
            deadline=time.monotonic()
            while not owner.released and not owner.release_failed:
                try:owner.tick()
                except BaseException as error:
                    owner.fault(type(error).__name__+':'+str(error))
                    if not owner.enabled:break
                deadline+=.02;delay=deadline-time.monotonic()
                if delay>0:time.sleep(delay)
                elif delay<-.04:deadline=time.monotonic()
        worker=threading.Thread(target=control_loop,name='identification_motor_owner',daemon=False)
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:owner.request('STOP'))
        worker.start();last_id=None
        while worker.is_alive():
            status={**owner.snapshot,'pid':os.getpid(),'phase':owner.phase,'reason':owner.reason,
                    'motors_enabled':owner.motor_enable_status,'released':owner.released}
            try:
                atomic_json(args.output/'status.json',status)
                path=args.output/'control.json'
                if path.exists():
                    message=json.loads(path.read_text())
                    if message['id']!=last_id:
                        action=owner_action(message,prewarm_mode=args.wait_for_connect)
                        # CONNECT was consumed before device construction; it
                        # must never be forwarded into the motor command queue.
                        if action is not None:
                            owner.request(action)
                        last_id=message['id']
            except Exception as error:
                print('[采样管理]',error,flush=True)
                if owner.enabled:owner.request('STOP')
            time.sleep(.1)
        worker.join()
        atomic_json(args.output/'status.json',{**owner.snapshot,'phase':owner.phase,'reason':owner.reason,
            'motors_enabled':owner.motor_enable_status,'released':owner.released,'pid':os.getpid()})
    finally:
        # A powered owner is never torn down by manager/file/camera cleanup.
        if worker is not None and worker.is_alive():
            owner.request('STOP');worker.join()
        if device is not None and device._connected:close_readonly(device)
        if writer is not None:writer.close()
        geometry.close()


if __name__=='__main__':main()
