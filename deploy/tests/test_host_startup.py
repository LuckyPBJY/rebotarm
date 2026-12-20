"""SDK-vs-ASIC regression and device-free Pico service lifecycle tests."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_robot_inference as setup
from robot_inference.host_startup import validate_camera_identities, service_environment, ensure_pico_service

ROOT=setup.ROOT
CAMERAS=[dict(serial='233722070853',mount='base',width=1280,height=720,fps=30,rotate=0),
         dict(serial='412622270826',mount='wrist',width=848,height=480,fps=30,rotate=180)]
DEVICES=[dict(serial='233722070853',asic_serial='229123061576',name='RealSense D435I',usb_type='3.2',
              color_profiles=[dict(width=1280,height=720,fps=30,format='format.bgr8')]),
         dict(serial='412622270826',asic_serial='408623070554',name='RealSense D405',usb_type='3.2',
              color_profiles=[dict(width=848,height=480,fps=30,format='format.bgr8')])]


class CameraTests(unittest.TestCase):
    def test_correct_sdk_identities_and_roles_pass_without_streaming(self):
        result=validate_camera_identities(CAMERAS,DEVICES)
        self.assertTrue(result['passed']);self.assertFalse(result['streams_started'])
        self.assertEqual(result['cameras'][0]['serial'],'233722070853')

    def test_exact_reported_failure_is_reproduced_with_usb_asic_ids(self):
        wrong=copy.deepcopy(CAMERAS)
        wrong[0]['serial']='229123061576';wrong[1]['serial']='408623070554'
        with self.assertRaisesRegex(ValueError,'ASIC/USB.*233722070853'):
            validate_camera_identities(wrong,DEVICES)

    def test_missing_swapped_and_unsupported_profiles_fail_closed(self):
        with self.assertRaises(ValueError):validate_camera_identities(CAMERAS,DEVICES[:1])
        swapped=copy.deepcopy(CAMERAS);swapped[0]['mount']='wrist'
        with self.assertRaises(ValueError):validate_camera_identities(swapped,DEVICES)
        bad=copy.deepcopy(CAMERAS);bad[0]['fps']=60
        with self.assertRaises(ValueError):validate_camera_identities(bad,DEVICES)

    def test_camera_failure_precedes_any_model_or_controller_process(self):
        from robot_inference.supervisor import _launch_owned
        from test_task_supervisor import FakeConsole
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'var').mkdir()
            args=SimpleNamespace(model='rtc',rtc=True,rtc_method='auto',tasks=1,
                                 task_seconds=1.,port=0,record=True,task='task',recap=True)
            with patch('robot_inference.host_startup.check_camera_devices',side_effect=ValueError('ASIC/USB mismatch')),\
                 patch('robot_inference.supervisor.subprocess.Popen') as popen:
                with self.assertRaisesRegex(RuntimeError,'ASIC/USB mismatch'):
                    _launch_owned(root,args,'trained',FakeConsole([]))
                popen.assert_not_called()

    def test_service_and_cameras_are_ready_before_model_start(self):
        from robot_inference.supervisor import _launch_owned
        from test_task_supervisor import FakeConsole
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'var').mkdir();events=[]
            args=SimpleNamespace(model='rtc',rtc=True,rtc_method='auto',tasks=1,
                                 task_seconds=1.,port=0,record=True,task='task',recap=True)
            def cameras(_):events.append('cameras');return {'passed':True}
            def pico(_):events.append('pico');return {'ready':True,'pc_ipv4':'10.0.0.2'}
            def model(*args,**kwargs):events.append('model');raise RuntimeError('model_start_sentinel')
            with patch('robot_inference.host_startup.check_camera_devices',side_effect=cameras),\
                 patch('robot_inference.host_startup.ensure_pico_service',side_effect=pico),\
                 patch('robot_inference.supervisor.subprocess.Popen',side_effect=model):
                with self.assertRaisesRegex(RuntimeError,'model_start_sentinel'):
                    _launch_owned(root,args,'trained',FakeConsole([]))
            self.assertEqual(events,['cameras','pico','model'])


class ServiceTests(unittest.TestCase):
    def test_proxy_removal_is_local_and_qt_paths_are_set(self):
        original=dict(HTTP_PROXY='proxy',all_proxy='proxy',DISPLAY=':0',KEEP='x')
        result=service_environment(Path('/service'),original)
        self.assertIn('HTTP_PROXY',original);self.assertNotIn('HTTP_PROXY',result)
        self.assertEqual(result['DISPLAY'],':0');self.assertEqual(result['QT_PLUGIN_PATH'],'/service/plugins')

    def fixture(self,tmp):
        root=Path(tmp);directory=root/'service';directory.mkdir()
        (directory/'RoboticsServiceProcess').write_bytes(b'fake')
        return root,directory

    def test_reuse_does_not_start_or_stop_an_existing_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,directory=self.fixture(tmp)
            with patch('robot_inference.host_startup.service_pids',return_value=[123]),\
                 patch('robot_inference.host_startup.ports_ready',return_value={'60061':True,'63901':True}),\
                 patch('robot_inference.host_startup.subprocess.Popen') as popen:
                result=ensure_pico_service(root,directory=directory)
                self.assertTrue(result['reused']);self.assertTrue(result['ready']);popen.assert_not_called()

    def test_new_service_is_owned_but_kept_available_for_headset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,directory=self.fixture(tmp)
            child=SimpleNamespace(pid=321,poll=lambda:None)
            states=[{'60061':False,'63901':False},{'60061':True,'63901':True}]
            with patch('robot_inference.host_startup.service_pids',return_value=[]),\
                 patch('robot_inference.host_startup.ports_ready',side_effect=states),\
                 patch('robot_inference.host_startup.subprocess.Popen',return_value=child) as popen:
                result=ensure_pico_service(root,directory=directory)
                self.assertFalse(result['reused']);self.assertEqual(result['pids'],[321])
                self.assertTrue(popen.call_args.kwargs['start_new_session'])
                self.assertTrue((root/'var/pico_pc_service.json').is_file())

    def test_unrelated_port_owner_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,directory=self.fixture(tmp)
            with patch('robot_inference.host_startup.service_pids',return_value=[]),\
                 patch('robot_inference.host_startup.ports_ready',return_value={'60061':True,'63901':False}),\
                 patch('robot_inference.host_startup.subprocess.Popen') as popen:
                with self.assertRaisesRegex(RuntimeError,'different process'):
                    ensure_pico_service(root,directory=directory)
                popen.assert_not_called()

    def test_child_failure_reports_service_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,directory=self.fixture(tmp)
            child=SimpleNamespace(pid=321,poll=lambda:1,returncode=1)
            with patch('robot_inference.host_startup.service_pids',return_value=[]),\
                 patch('robot_inference.host_startup.ports_ready',return_value={'60061':False,'63901':False}),\
                 patch('robot_inference.host_startup.subprocess.Popen',return_value=child):
                with self.assertRaisesRegex(RuntimeError,'pico_pc_service.log'):
                    ensure_pico_service(root,directory=directory)

    def test_backend_error_includes_real_camera_failure_and_log(self):
        from robot_inference.supervisor import Backend
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'controller.log';log.write_text('Traceback:\nRuntimeError: No device connected\n')
            b=Backend(tmp,SimpleNamespace(poll=lambda:1),log)
            with self.assertRaisesRegex(RuntimeError,'No device connected.*controller.log'):b.state()


class DisabledFeedbackStartupTests(unittest.TestCase):
    def fixture(self, frames):
        from test_feedback_runtime import frame, BASE
        from dataclasses import replace
        from robot_inference.startup_feedback import StartupFeedbackReader
        import numpy as np
        clock=SimpleNamespace(ns=BASE)
        class Reader:
            calls=0
            def read(self, *_):
                self.calls+=1;clock.ns+=12_000_000
                return frames[min(self.calls-1,len(frames)-1)]
        reader=Reader()
        def sleep(seconds):clock.ns+=round(seconds*1e9)
        gate=StartupFeedbackReader(reader,is_disabled=lambda:True,
            clock_ns=lambda:clock.ns,sleep=sleep)
        return gate,reader,clock

    def good(self):
        from test_feedback_runtime import frame, BASE
        from dataclasses import replace
        import numpy as np
        return replace(frame(BASE,BASE+2_000_000),motor_status=np.zeros(7,np.uint8),
                       velocity=np.zeros(7))

    def missing(self, axis=2):
        from dataclasses import replace
        import numpy as np
        f=self.good();changes={}
        for name in ('position','velocity','torque','temperature_mos','temperature_rotor'):
            v=getattr(f,name).copy();v[axis]=np.nan;changes[name]=v
        for name in ('valid','fresh'):
            v=getattr(f,name).copy();v[axis]=False;changes[name]=v
        seq=f.sequence.copy();seq[axis]=0;changes['sequence']=seq
        lower=f.decoded_time_lower_ns.copy();lower[axis]=-1;changes['decoded_time_lower_ns']=lower
        return replace(f,**changes,complete=False,status=1,issues=('native_status_1',
            'missing_or_invalid_samples','unknown_cache_provenance',
            'not_all_axes_fresh','host_deadline_exceeded'))

    def test_cold_missing_flags_recover_only_with_new_whole_complete_frame(self):
        gate,reader,_=self.fixture([self.missing(),self.good()])
        accepted=gate.read(None,list(range(1,8)))
        self.assertEqual(reader.calls,2);self.assertTrue(accepted.complete)
        self.assertEqual(gate.reports[0]['attempts'][0]['invalid_axes'],['J3'])
        self.assertEqual(gate.reports[0]['attempts'][0]['unknown_axes'],['J3'])
        self.assertIs(accepted,reader.read(None,[]))

    def test_success_uses_one_read_and_no_retry_wait(self):
        gate,reader,clock=self.fixture([self.good()]);start=clock.ns
        gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,1);self.assertEqual(clock.ns-start,12_000_000)

    def test_persistent_missing_stops_after_five_and_names_gripper(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        gate,reader,_=self.fixture([self.missing(6)])
        with self.assertRaisesRegex(StartupFeedbackError,'attempt limit.*gripper'):
            gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,5)

    def test_total_window_rejects_even_a_late_complete_frame(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        gate,reader,clock=self.fixture([self.good()]);original=reader.read
        def stalled(*args):
            out=original(*args);clock.ns+=201_000_000;return out
        reader.read=stalled
        with self.assertRaisesRegex(StartupFeedbackError,'window exhausted'):
            gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,1)

    def test_enabled_device_never_issues_a_read(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        gate,reader,_=self.fixture([self.good()]);gate.is_disabled=lambda:False
        with self.assertRaisesRegex(StartupFeedbackError,'Device is enabled'):
            gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,0)

    def test_enabled_faulted_or_moving_feedback_is_not_retried(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        from dataclasses import replace
        import numpy as np
        for code in (1,8,12,14):
            s=np.zeros(7,np.uint8);s[2]=code
            gate,reader,_=self.fixture([replace(self.good(),motor_status=s),self.good()])
            with self.assertRaisesRegex(StartupFeedbackError,'enabled or faulted'):
                gate.read(None,list(range(7)))
            self.assertEqual(reader.calls,1)
        gate,reader,_=self.fixture([replace(self.good(),velocity=np.ones(7)*.04)])
        with self.assertRaisesRegex(StartupFeedbackError,'Arm is moving'):
            gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,1)

    def test_nonfinite_present_packet_is_never_treated_as_missing(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        from dataclasses import replace
        import numpy as np
        f=self.good();q=f.position.copy();q[2]=np.nan
        for valid in (f.valid,np.zeros(7,bool)):
            gate,reader,_=self.fixture([replace(f,position=q,valid=valid,
                complete=False,issues=('missing_or_invalid_samples',))])
            with self.assertRaisesRegex(StartupFeedbackError,'Malformed'):
                gate.read(None,list(range(7)))
            self.assertEqual(reader.calls,1)

    def test_bad_request_and_invalid_native_timestamps_fail_immediately(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        from dataclasses import replace
        for reason in ('feedback_request_not_fully_submitted','invalid_native_time_bounds','native_status_2'):
            gate,reader,_=self.fixture([replace(self.good(),complete=False,issues=(reason,))])
            with self.assertRaisesRegex(StartupFeedbackError,'Non-retryable'):
                gate.read(None,list(range(7)))
            self.assertEqual(reader.calls,1)

    def test_different_partial_batches_are_not_combined(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        gate,reader,_=self.fixture([self.missing(1),self.missing(2)])
        with self.assertRaises(StartupFeedbackError):gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,5);self.assertFalse(gate.reports[0]['accepted'])

    def test_reader_exception_is_diagnosed_without_blind_retry(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        gate,reader,_=self.fixture([self.good()])
        reader.read=lambda *_:(_ for _ in ()).throw(RuntimeError('native call failed'))
        with self.assertRaisesRegex(StartupFeedbackError,'reader raised'):
            gate.read(None,list(range(7)))
        self.assertEqual(gate.reports[0]['reader_error'],'native call failed')

    def test_no_initial_frame_and_no_wrong_axis_order_length(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        gate,reader,_=self.fixture([self.good()])
        with self.assertRaisesRegex(StartupFeedbackError,'seven axes'):
            gate.read(None,[1,2])
        self.assertEqual(reader.calls,0)

    def test_partial_enabled_feedback_is_terminal(self):
        from robot_inference.startup_feedback import StartupFeedbackError
        from dataclasses import replace
        f=self.missing();status=f.motor_status.copy();status[0]=1
        gate,reader,_=self.fixture([replace(f,motor_status=status)])
        with self.assertRaisesRegex(StartupFeedbackError,'enabled or faulted'):
            gate.read(None,list(range(7)))
        self.assertEqual(reader.calls,1)

    def test_diagnostics_preserve_attempts_and_are_outside_read(self):
        import contextlib,io
        gate,reader,_=self.fixture([self.missing(),self.good()])
        gate.read(None,list(range(7)))
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            path=Path(tmp)/'startup.jsonl';gate.write_diagnostics(path,phase='test')
            report=json.loads(path.read_text())
            self.assertTrue(report['accepted']);self.assertEqual(len(report['attempts']),2)
            self.assertEqual(report['attempts'][0]['invalid_axes'],['J3'])
        self.assertFalse(gate.reports)

    def test_controller_restores_runtime_reader_on_success_and_failure(self):
        from robot_inference.controller import InferenceController,FormalTeleopController
        from robot_inference.feedback_runtime import InferenceFeedbackReader
        from robot_inference.startup_feedback import StartupFeedbackReader
        from types import SimpleNamespace
        for fails in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                reader=SimpleNamespace(total_timeout_us=12000)
                runtime=InferenceFeedbackReader(reader)
                c=InferenceController.__new__(InferenceController)
                c.robot=None;c._feedback_reader=runtime
                c._policy_status_path=Path(tmp)/'status.json';c._policy_session_id='unit'
                def setup_robot(*_):
                    self.assertIsInstance(c._feedback_reader,StartupFeedbackReader)
                    c.robot=SimpleNamespace(_connected=True,_enabled=False,_feedback_reader=c._feedback_reader,
                        _arm=SimpleNamespace(_motor_map={},_groups={}))
                    if fails:raise RuntimeError('connect failed')
                with patch('robot_inference.feedback_timing.protect_feedback_call'),\
                     patch.object(FormalTeleopController,'_robot_setup',setup_robot):
                    if fails:
                        with self.assertRaisesRegex(RuntimeError,'connect failed'):c._robot_setup()
                    else:c._robot_setup()
                self.assertIs(c._feedback_reader,runtime)
                self.assertIs(c.robot._feedback_reader,runtime)

    def test_actual_interface_connect_cold_read_old_fails_new_recovers(self):
        import contextlib,io
        from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface
        from rebot_b601_teleop.feedback_acquisition import FeedbackAcquisitionError
        for admitted in (False,True):
            gate,reader,_=self.fixture([self.missing(),self.good()])
            device=RebotB601DMInterface.__new__(RebotB601DMInterface)
            device._connected=False
            device._arm=SimpleNamespace(_channel='fake-device-no-SDK',connect=lambda:None,
                _ctrl_map={'damiao':object()},_all_joints=[SimpleNamespace(motor_id=i) for i in range(7)])
            device._feedback_reader=gate if admitted else reader
            closed=[]
            device.close=lambda:closed.append(True)
            with contextlib.redirect_stdout(io.StringIO()):
                if admitted:
                    device.connect();self.assertEqual(reader.calls,2)
                    self.assertFalse(closed);self.assertTrue(device.last_feedback_frame.complete)
                else:
                    with self.assertRaises(FeedbackAcquisitionError):device.connect()
                    self.assertEqual(reader.calls,1);self.assertTrue(closed)


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    from robot_inference.preflight import implementation_fingerprint
    (ROOT/'var/host_startup_validation.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),hardware_accessed=False,
        implementation_fingerprint=implementation_fingerprint(ROOT)),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
