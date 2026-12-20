"""Actual V5 CPU control + GPU policy + JPEG replay, with physical SDK forbidden."""
import argparse
import ctypes as ct
import functools
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

# Match the accepted SDK launcher's CPU limits before NumPy/OpenCV import.
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENCV_FOR_THREADS_NUM='1')
import test_robot_inference as setup
import cv2
import numpy as np
import tyro
import teleop_real
from timed_client import TimedPolicyClient
from robot_inference.baseline import controller_arguments
from robot_inference.controller import InferenceController, atomic_json
from robot_inference.preflight import implementation_fingerprint
from robot_inference.mode import resolve_method
from rebot_b601_teleop import config as C
from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface
from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader
from robot_inference.feedback_timing import protect_feedback_call
from robot_inference.control_runtime import ControlRuntime

ROOT = setup.ROOT


class SimulatedDevice:
    """Perfect position servo with synthetic feedback; no dynamics claim."""
    has_gripper = engage_gripper_motor = _connected = True
    last_arm_mit_command = last_gripper_mit_command = last_feedback_frame = None
    gripper_limits = C.GRIPPER_COMMAND_MIN_RAD, C.GRIPPER_COMMAND_MAX_RAD
    fixture_library = None
    initial_gripper_position = C.GRIPPER_OPEN_RAD
    def __init__(self):
        self.q = np.r_[np.zeros(6),self.initial_gripper_position]
        self.velocity = np.zeros(7)
        self.lib = ct.CDLL(self.fixture_library)
        self.lib.fixture_configure(0, 2400, 0, 0)
        self.reader = NativeFeedbackReader(timeout_s=.008, maximum_skew_s=.004,
            total_timeout_s=.012, _lib=self.lib)
        protect_feedback_call(self.reader)
        from robot_inference.feedback_runtime import InferenceFeedbackReader
        self.reader = InferenceFeedbackReader(self.reader)
        self._set_state = ct.PYFUNCTYPE(None, ct.POINTER(ct.c_float), ct.POINTER(ct.c_float))(
            ct.cast(self.lib.fixture_set_state, ct.c_void_p).value)
    def read_state(self):
        q, v = self.q.astype(np.float32), self.velocity.astype(np.float32)
        self._set_state(q.ctypes.data_as(ct.POINTER(ct.c_float)), v.ctypes.data_as(ct.POINTER(ct.c_float)))
        self.last_feedback_frame = self.reader.read(SimpleNamespace(_require_open=lambda: 123), list(range(1,8)))
        frame = self.last_feedback_frame.require_complete()
        return frame.position.copy(), frame.velocity.copy(), frame.torque.copy()
    def read_temperatures(self):return np.zeros(7),np.zeros(7)
    def enable(self,**kwargs):pass
    def send_mit(self,pos,vel,kp,kd,tau,grip,**kwargs):
        self.velocity[:6] = (pos-self.q[:6])/.02
        self.q[:6] = pos
        if grip is not None:
            self.velocity[6] = (float(grip[0])-self.q[6])/.02
            self.q[6] = float(grip[0])
        return np.asarray(pos).copy()
    def close(self):pass


class OfflineController(InferenceController):
    injected_status_delay = 0.
    def _robot_setup(self):
        self.robot = SimulatedDevice()
        self._feedback_reader = self.robot.reader
        self._feedback_call_boundary = self.robot.reader._read
        self._q_meas = self.robot.q[:6].copy()
        self._vel_meas = self._torq_meas = np.zeros(6)
        self._gripper_meas = self.robot.q[6:].copy()
        self._gripper_vel = self._gripper_torq = np.zeros(1)
    def _control_tick(self,next_t):
        result = super()._control_tick(next_t)
        self.measured_periods.append(self._last_control_dt)
        return result
    def _write_policy_status(self, running=True):
        if self.injected_status_delay:time.sleep(self.injected_status_delay)
        return super()._write_policy_status(running=running)



class FakePico:
    def __init__(self):
        self.toggle = False
        self.x = False
        self.grip = 0.
        self.offset = 0.
    def get_pose_by_name(self, name): return np.array([self.offset,0.,0.,0.,0.,0.,1.])
    def get_button_state_by_name(self, name):
        return self.toggle if name == 'A' else self.x if name == 'X' else False
    def get_key_value_by_name(self, name): return self.grip if 'grip' in name else 0.
    def get_motion_tracker_data(self): return []
    def close(self): pass



class RecapFakeTransport:
    def __init__(self, model, method):
        from robot_inference.tasks import load_deployment, task_fingerprint
        from robot_inference.recap import conditioning_metadata
        base={('rtc','trained'):setup.FakeTransport,('rtc','inference'):setup.FakeGuidedTrainedTransport,
              ('rtc','none'):setup.FakeTrainedOrdinaryTransport,('baseline','inference'):setup.FakeGuidedTransport,
              ('baseline','none'):setup.FakeBaselineTransport}[(model,method)]
        self.delegate=base()
        deployment=load_deployment(ROOT)
        self.metadata=dict(self.delegate.metadata,**conditioning_metadata(True,deployment['advantage_condition']),
            task_name=deployment['task_name'],prompt=deployment['prompt'],
            checkpoint_step=deployment['profiles'][model]['step'],task_fingerprint=task_fingerprint(ROOT),
            normalization_sha256=deployment['profiles'][model]['normalization_sha256'],
            implementation_fingerprint=implementation_fingerprint(ROOT))
    def infer(self, obs):return self.delegate.infer(obs)
    def abort(self):return self.delegate.abort()


def recap_controller_class():
    from robot_inference.recap_controller import RecapInferenceController
    from robot_inference.controller import without_xr_constructor
    class OfflineRecap(RecapInferenceController, OfflineController):
        def _xr_construction_context(self): return without_xr_constructor()
        def _pc_service_has_peer(self): return True
        def _grab_camera_frames(self): return getattr(self, '_replay_frames', {})
        def _capture_policy_images(self): pass
    return OfflineRecap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--seconds',type=float,default=90.)
    parser.add_argument('--model',choices=('baseline','rtc'),default='rtc')
    parser.add_argument('--recap',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--task')
    parser.add_argument('--rtc',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--rtc-method',choices=('auto','trained','inference'),default='auto')
    parser.add_argument('--fake-policy',action='store_true',help='Fixture smoke test only; never writes the deployment gate report')
    parser.add_argument('--status-delay-ms',type=float,default=0.,help='Inject manager I/O stalls without changing policy deadlines')
    args=parser.parse_args()
    from robot_inference.tasks import activate_task, validation_directory, task_fingerprint, recap_enabled
    from robot_inference.preflight import report_path
    deployment=activate_task(ROOT,args.task,recap=args.recap)
    method=resolve_method(args.model,args.rtc,args.rtc_method)
    report=(dict(passed=True,implementation_fingerprint=implementation_fingerprint(ROOT),recommended_delay=10 if args.rtc else None,
                 recommended_request_threshold=20) if args.fake_policy else
            json.loads(report_path(ROOT,args.model,method).read_text()))
    if not report['passed'] or report['implementation_fingerprint']!=implementation_fingerprint(ROOT):
        raise RuntimeError('Matching RPC validation is required before integrated fake-SDK test')
    kwargs,values=controller_arguments(setup.BASELINE,deployment['prompt'],None)
    captured={}
    def capture(**options):captured.update(options);return SimpleNamespace(run=lambda:None)
    with patch.object(teleop_real,'RebotB601DMHardwareController',capture):tyro.cli(teleop_real.main,args=values)
    captured.update(telemetry_path=None,enable_camera=False,enable_record=False,
        feedback_batch=False,feedback_sdk_hash=None,feedback_total_timeout_ms=None)
    controller=None;workers=[];stop=threading.Event();outcome={};timestamps=[]
    with tempfile.TemporaryDirectory() as temp, \
         patch.object(SimulatedDevice,'initial_gripper_position',C.GRIPPER_CLOSED_RAD), \
         patch.object(RebotB601DMInterface,'__init__',side_effect=AssertionError('Physical SDK forbidden')), \
         patch('xrobotoolkit_sdk.init',side_effect=AssertionError('Pico forbidden')):
        commands=Path(temp)/'commands';commands.mkdir()
        fixture = Path(temp)/'feedback_fixture.so'
        subprocess.run(['gcc','-std=c11','-O2','-shared','-fPIC',
            str(ROOT/'tests/fixtures/feedback_boundary.c'),'-o',str(fixture)],check=True)
        SimulatedDevice.fixture_library = str(fixture)
        factory=functools.partial(TimedPolicyClient,args.host,args.port,2.)
        if args.fake_policy:
            factory={('rtc','trained'):setup.FakeTransport,('rtc','inference'):setup.FakeGuidedTrainedTransport,
                     ('rtc','none'):setup.FakeTrainedOrdinaryTransport,('baseline','inference'):setup.FakeGuidedTransport,
                     ('baseline','none'):setup.FakeBaselineTransport}[(args.model,method)]
            if recap_enabled(): factory=functools.partial(RecapFakeTransport,args.model,method)
        status_dir=Path(temp)/'var';status_dir.mkdir()
        status_path=status_dir/'robot_status.json' if recap_enabled() else Path(temp)/'status.json'
        controller_cls=recap_controller_class() if recap_enabled() else OfflineController
        controller=controller_cls(**kwargs,**captured,transport_factory=factory,
            control_path=commands,status_path=status_path,session_id='offline',
            rtc_delay=report['recommended_delay'],request_threshold=report['recommended_request_threshold'],
            model_name=args.model,rtc_enabled=args.rtc,rtc_method=args.rtc_method)
        controller.measured_periods=[];controller._stop_event=stop;controller.recorder=None
        if recap_enabled():
            from robot_inference.recap_recording import RecapAsyncRecorder
            controller.xr_client=FakePico()
            controller.recorder=RecapAsyncRecorder(temp, disk_reserve_bytes=0, simulated=False,
                camera_expected=True,camera_trigger='wrist',
                camera_info=[dict(serial='base',fps=30),dict(serial='wrist',fps=30)],wrist_driven=True)
            controller._camera_pair_health=None
            controller._rec_task_text=deployment['prompt']
            controller._img_checked=False

        controller.injected_status_delay=args.status_delay_ms/1000
        with np.load(deployment['sample_observation']) as fixture:
            jpegs={}
            for role in ('base_camera','wrist_camera'):
                ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(fixture['obs/images/'+role],cv2.COLOR_RGB2BGR))
                if not ok:raise RuntimeError('JPEG fixture encode failed')
                jpegs[role]=jpeg.tobytes()
        def images():
            number=0
            while not stop.is_set():
                now=time.monotonic_ns()
                for role,jpeg in jpegs.items():controller.policy_observations.image(role,jpeg,now)
                controller._replay_frames={('base' if role=='base_camera' else 'wrist'):
                    dict(jpeg=jpeg,frame_number=number,t_image_mono_ns=now,host_rx_mono_ns=now)
                    for role,jpeg in jpegs.items()}
                number+=1
                stop.wait(1/30)
        runtime = ControlRuntime()
        runtime.__enter__()
        controller._control_runtime = runtime
        try:
            controller._start_hardware()  # SimulatedDevice.enable only.
            workers=[threading.Thread(target=fn,args=arg,name=name) for fn,arg,name in (
                (controller._control_thread,(stop,),'offline-v5-control'),
                (controller._ik_thread,(stop,),'offline-policy'),(images,(),'offline-images'))]
            controller._owned_worker_threads=workers
            for worker in list(workers):worker.start()
            deadline=time.monotonic()+15
            while not controller.joint_controller.load_support_ready or controller.policy_mailbox.health_error:
                if not all(w.is_alive() for w in workers):raise RuntimeError('Offline worker exited during support initialization')
                if time.monotonic()>deadline:raise RuntimeError('V5 support initialization timed out')
                time.sleep(.01)
            initial_gripper=float(controller._gripper_meas[0])
            atomic_json(commands/'initial_home.json',dict(session_id='offline',id='initial-home',command='home'))
            deadline=time.monotonic()+20
            while controller._home_phase!='complete':
                if controller._home_phase=='failed':raise RuntimeError(controller._home_error)
                if time.monotonic()>deadline:raise RuntimeError('Arm/gripper initial homing timeout')
                time.sleep(.01)
            initial_home=dict(controller._home_result)
            if abs(initial_gripper-C.GRIPPER_CLOSED_RAD)>.1 or not initial_home['gripper']['complete']:
                raise RuntimeError('Closed-to-open gripper homing was not exercised')
            if recap_enabled():
                atomic_json(commands/'record.json',dict(session_id='offline',id='record',command='record'))
                deadline=time.monotonic()+10
                while not controller.recorder.recording:
                    if controller.recorder.error:raise RuntimeError(controller.recorder.error)
                    if time.monotonic()>deadline:raise RuntimeError('RECAP recorder start timeout')
                    time.sleep(.01)
            atomic_json(commands/'start.json',dict(session_id='offline',id='start',command='start'))
            deadline=time.monotonic()+20
            while controller.policy_session.phase!='running':
                if controller.policy_session.phase=='fault':raise RuntimeError(controller.policy_session.error)
                if time.monotonic()>deadline:raise RuntimeError('Policy bootstrap timed out')
                time.sleep(.005)
            started=time.monotonic();end=started+args.seconds;previous=-1
            recap_modes=set();toggle_events=0;manual_idle_label_verified=False
            while time.monotonic()<end:
                if controller.policy_session.phase=='fault':raise RuntimeError(controller.policy_session.error)
                if not all(w.is_alive() for w in workers):raise RuntimeError('An offline worker exited')
                if recap_enabled():
                    elapsed=time.monotonic()-started
                    controller.xr_client.toggle=any(t<=elapsed<t+.12 for t in (2.,5.,8.,11.))
                    controller.xr_client.grip=0. if 2.2<=elapsed<3.2 or 8.2<=elapsed<9.2 else 1.
                    mode,epoch,human=controller.intervention.snapshot()
                    if (mode=='human' and human is not None and not human.active and human.gripper==0
                            and controller._recap_source==3 and controller._human_consuming is not None):
                        manual_idle_label_verified=True
                    controller.xr_client.offset=.002*np.sin(elapsed)
                    controller.xr_client.x = elapsed >= args.seconds-1.
                    recap_modes.add(controller.intervention.snapshot()[0])
                target=controller.policy_mailbox.snapshot()
                if target.action is not None and target.sequence!=previous:
                    timestamps.append(target.created_ns);previous=target.sequence
                time.sleep(.003)
            recap_result={}
            if recap_enabled():
                import h5py, shutil
                deadline=time.monotonic()+15
                while not (controller.recorder.last_result and controller.recorder.last_result.get('pending_label')):
                    controller.recorder._poll()
                    if controller.recorder.error:raise RuntimeError(controller.recorder.error)
                    if time.monotonic()>deadline:raise RuntimeError('RECAP task cutoff timeout')
                    time.sleep(.01)
                cutoff=controller._task_end_ns
                if controller._task_reason != 'pico_x':raise RuntimeError('Pico X did not end the task')
                if cutoff is None or cutoff >= int(end*1e9):raise RuntimeError('Pico X cutoff was not early')
                time.sleep(.1)  # This human label delay must not become data.
                from robot_inference.supervisor import Backend
                backend=Backend(Path(temp),SimpleNamespace(pid=os.getpid(),poll=lambda:None),Path(temp)/'controller.log')
                path=backend.save(controller.recorder.current_path,task_success=True)
                with h5py.File(path) as f:
                    sources=f['action/source'][:]
                    stamps=f['t_mono_ns'][:]
                    if not set(sources.tolist()).issubset({0,1,2,3}):raise RuntimeError('Unknown action source')
                    if not {0,1,3}.issubset(set(sources.tolist())):raise RuntimeError('Model, Pico and handoff sources were not recorded')
                    if max(stamps)>cutoff or int(f['success'][()])!=1:raise RuntimeError('Wrong task boundary or outcome')
                    if not {'model','human','resuming'}.issubset(recap_modes):raise RuntimeError('Intervention lifecycle was not exercised')
                    if not manual_idle_label_verified:raise RuntimeError('Manual idle input was not labelled as support')
                    paths=[];f.visititems(lambda n,v:paths.append(n) if isinstance(v,h5py.Dataset) else None)
                    if any(len(f[n])!=len(stamps) for n in paths if n!='success'):raise RuntimeError('Unequal H5 columns')
                    pico_worker=getattr(controller,'_pico_input_worker',None)
                    if pico_worker is None or not pico_worker.is_alive():raise RuntimeError('Dedicated Pico input worker is missing')
                    if args.status_delay_ms<100:raise RuntimeError('RECAP status-blocking regression needs at least 100 ms injected I/O')
                    recap_result=dict(pico_input_isolated=True,pico_input_timeout_ms=100,
                        recap_intervention_exercised=True,pico_input='synthetic',
                        manual_idle_label_verified=manual_idle_label_verified,
                        modes=sorted(recap_modes),rows=len(stamps),source_counts={str(i):int(np.count_nonzero(sources==i)) for i in range(4)},
                        outcome=1,logical_cutoff_verified=True,recap_save_acknowledged=True,
                        pico_early_end_verified=True,task_end_reason=controller._task_reason)
                dest=validation_directory(ROOT)/f'recap_integrated_replay_{args.model}_{method}.h5';shutil.copyfile(path,dest)
                recap_result['recording']=str(dest)
            outcome=dict(passed=True,session=controller.policy_session.status(),**recap_result,
                gripper_homing_verified=True,initial_home=initial_home,initial_gripper_motor_rad=initial_gripper)
        except Exception as error:
            outcome=dict(passed=False,error=str(error),session=controller.policy_session.status())
        finally:
            stop.set()
            for worker in workers:worker.join(20)
            controller.policy_session.close()
            outcome['control_runtime_before_shutdown'] = runtime.describe()
            runtime.__exit__(None,None,None)
        periods=np.asarray(controller.measured_periods)*1000
        intervals=np.diff(timestamps)/1e6
        outcome.update(scope='Actual V5 computation, C/ctypes synthetic feedback and replay cameras; no physical SDK',
            native_feedback_fixture=True,feedback_call_boundary=controller._feedback_call_boundary.describe(),
            feedback_delivery=controller._feedback_reader.runtime_status(),
            feedback_delivery_verified=controller._feedback_reader.reads>0,
            policy_io_isolated=bool(outcome['session'].get('policy_io_worker',{}).get('isolated')),
            policy_io_worker_stopped=not controller.policy_session._transport.describe()['running'] if controller.policy_session._transport else False,
            task_name=deployment['task_name'],task_fingerprint=task_fingerprint(ROOT),
            hardware_accessed=False,seconds=args.seconds,opencv_threads=cv2.getNumThreads(),
            model=args.model,rtc_method=method,
            policy_backend='fake' if args.fake_policy else 'gpu',
            injected_status_delay_ms=args.status_delay_ms,management_timing=controller._management_timing,
            control_ticks=len(periods),maximum_control_period_ms=float(max(periods)) if len(periods) else None,
            maximum_publication_gap_ms=float(max(intervals)) if len(intervals) else None,
            all_workers_stopped=not any(w.is_alive() for w in workers),
            implementation_fingerprint=implementation_fingerprint(ROOT))
        outcome['passed']=bool(outcome['passed'] and outcome['all_workers_stopped'] and
            outcome['session']['late_responses']==0 and not controller._control_period_fault)
    output=('integrated_cpu_probe.json' if args.fake_policy else
            f'integrated_runtime_validation_{args.model}_{method}.json' if recap_enabled() else
            'integrated_runtime_validation.json')
    (validation_directory(ROOT)/output).write_text(json.dumps(outcome,indent=2)+'\n')
    print('INTEGRATED '+json.dumps(outcome),flush=True)
    raise SystemExit(0 if outcome['passed'] else 1)


if __name__=='__main__':main()
