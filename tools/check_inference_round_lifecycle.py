#!/usr/bin/env python3
"""Real GPU inference / simulated-device restart + home lifecycle, without hardware."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deploy/tests'))
import validate_integrated_runtime as v
from robot_inference.tasks import activate_task, validation_directory, task_fingerprint, recap_enabled
from robot_inference.preflight import require_report, implementation_fingerprint
from robot_inference.control_runtime import ControlRuntime
from robot_inference.controller import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recap',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--task',required=True)
    parser.add_argument('--model',choices=('baseline','rtc'),required=True)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--seconds',type=float,default=10.)
    args=parser.parse_args()
    if args.rounds<2 or args.seconds<2:parser.error('Require at least two rounds and two seconds')
    deployment=activate_task(v.ROOT,args.task,recap=args.recap)
    rtc=args.model=='rtc';method='trained' if rtc else 'none'
    rpc=require_report(v.ROOT,args.model,method)
    kwargs,values=v.controller_arguments(v.setup.BASELINE,deployment['prompt'],None)
    captured={}
    def capture(**options):captured.update(options);return SimpleNamespace(run=lambda:None)
    with patch.object(v.teleop_real,'RebotB601DMHardwareController',capture):v.tyro.cli(v.teleop_real.main,args=values)
    captured.update(telemetry_path=None,enable_camera=False,enable_record=False,
        feedback_batch=False,feedback_sdk_hash=None,feedback_total_timeout_ms=None)
    stop=threading.Event();workers=[];rounds=[];controller=None;outcome={}
    def wait_for(predicate,timeout,description):
        deadline=time.monotonic()+timeout
        while not predicate():
            if controller.policy_session.phase=='fault':raise RuntimeError(controller.policy_session.error)
            if not all(w.is_alive() for w in workers):raise RuntimeError('An owned simulated-device worker exited')
            if time.monotonic()>deadline:raise TimeoutError(description)
            time.sleep(.005)
    with tempfile.TemporaryDirectory() as temp, \
         patch.object(v.SimulatedDevice,'initial_gripper_position',v.C.GRIPPER_CLOSED_RAD), \
         patch.object(v.RebotB601DMInterface,'__init__',side_effect=AssertionError('Physical SDK forbidden')), \
         patch('xrobotoolkit_sdk.init',side_effect=AssertionError('Pico forbidden')):
        temp=Path(temp);commands=temp/'commands';commands.mkdir()
        library=temp/'fixture.so'
        subprocess.run(['gcc','-std=c11','-O2','-shared','-fPIC',str(v.ROOT/'tests/fixtures/feedback_boundary.c'),'-o',str(library)],check=True)
        v.SimulatedDevice.fixture_library=str(library)
        controller_cls=v.recap_controller_class() if recap_enabled() else v.OfflineController
        controller=controller_cls(**kwargs,**captured,
            transport_factory=functools.partial(v.TimedPolicyClient,'127.0.0.1',args.port,2.),
            control_path=commands,status_path=temp/'status.json',session_id='offline-round-lifecycle',
            rtc_delay=rpc['recommended_delay'],request_threshold=rpc['recommended_request_threshold'],
            model_name=args.model,rtc_enabled=rtc)
        controller._stop_event=stop;controller.recorder=None;controller.measured_periods=[]
        if recap_enabled():controller.xr_client=v.FakePico()
        jpegs={}
        with v.np.load(deployment['sample_observation']) as fixture:
            for role in ('base_camera','wrist_camera'):
                ok,jpeg=v.cv2.imencode('.jpg',v.cv2.cvtColor(fixture['obs/images/'+role],v.cv2.COLOR_RGB2BGR))
                if not ok:raise RuntimeError('JPEG replay encode failed')
                jpegs[role]=jpeg.tobytes()
        def images():
            while not stop.is_set():
                stamp=time.monotonic_ns()
                for role,jpeg in jpegs.items():controller.policy_observations.image(role,jpeg,stamp)
                stop.wait(1/30)
        def command(name,index):
            atomic_json(commands/f'{time.monotonic_ns()}_{name}.json',
                dict(session_id='offline-round-lifecycle',id=f'{index}-{name}',command=name))
        with ControlRuntime() as runtime:
            controller._control_runtime=runtime
            try:
                controller._start_hardware()  # SimulatedDevice only.
                workers=[threading.Thread(target=fn,args=a,name=n) for fn,a,n in (
                    (controller._control_thread,(stop,),'offline-round-control'),
                    (controller._ik_thread,(stop,),'offline-round-manager'),(images,(),'offline-round-images'))]
                controller._owned_worker_threads=workers
                for worker in list(workers):worker.start()
                wait_for(lambda:controller.joint_controller.load_support_ready and not controller.policy_mailbox.health_error,15,'Support initialization')
                initial_gripper=float(controller._gripper_meas[0])
                command('home','initial')
                wait_for(lambda:controller._home_phase=='complete',20,'Initial arm and closed-gripper homing')
                initial_home=dict(controller._home_result)
                assert initial_home['gripper']['complete']
                assert abs(initial_gripper-v.C.GRIPPER_CLOSED_RAD)<.1
                for index in range(args.rounds):
                    command('start',index)
                    wait_for(lambda:controller.policy_session.phase=='running',25,'Round bootstrap')
                    worker=controller.policy_session._transport
                    pid=worker.describe()['pid'];generation=controller.policy_session.generation
                    start_actions=controller.policy_session.actions_published
                    begin=time.monotonic();end=begin+args.seconds
                    while time.monotonic()<end:
                        if controller.policy_session.phase=='fault':raise RuntimeError(controller.policy_session.error)
                        if controller.policy_mailbox.health_error:raise RuntimeError(controller.policy_mailbox.health_error)
                        time.sleep(.005)
                    command('hold',index)
                    wait_for(lambda:controller.policy_session.phase=='held' and controller._frozen and not worker.describe()['running'],10,'Round hold and RPC worker shutdown')
                    row=dict(index=index,generation=generation,worker_pid=pid,
                        actions_published=controller.policy_session.actions_published-start_actions,
                        actual_seconds=time.monotonic()-begin,worker_stopped=True,
                        late_responses=controller.policy_session.late_responses)
                    if index+1<args.rounds:
                        previous_home_result=controller._home_result
                        command('home',index)
                        wait_for(lambda:controller._home_phase=='complete' and
                            controller._home_result is not previous_home_result,20,'Simulated homing')
                        row['home']=dict(controller._home_result)
                        assert row['home']['gripper']['complete']
                    rounds.append(row);print('ROUND '+json.dumps(row),flush=True)
                assert len(set(r['worker_pid'] for r in rounds))==args.rounds
                assert all(r['actions_published']>0 and r['late_responses']==0 for r in rounds)
                outcome=dict(passed=True,initial_home=initial_home,
                    initial_gripper_motor_rad=initial_gripper,gripper_homing_verified=True)
            except Exception as error:
                outcome=dict(passed=False,error=repr(error))
            finally:
                stop.set()
                for worker in workers:worker.join(20)
                controller.policy_session.close()
                outcome['control_runtime_before_restore']=runtime.describe()
    periods=v.np.asarray(controller.measured_periods)*1000
    outcome.update(task_name=deployment['task_name'],task_fingerprint=task_fingerprint(v.ROOT),
        model=args.model,rtc_method=method,rounds=rounds,hardware_accessed=False,
        all_workers_stopped=not any(w.is_alive() for w in workers),
        control_ticks=len(periods),maximum_control_period_ms=float(max(periods)) if len(periods) else None,
        implementation_fingerprint=implementation_fingerprint(v.ROOT),
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Real GPU inference; C simulated motor feedback and replay images. Physical SDK/Pico forbidden.')
    outcome['passed']=bool(outcome['passed'] and outcome['all_workers_stopped'] and not controller._control_period_fault)
    path=validation_directory(v.ROOT)/f'round_lifecycle_{args.model}_{method}.json'
    path.write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome),flush=True)
    return 0 if outcome['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
