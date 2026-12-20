"""No-device checks of task timing, labels, keyboard stages and MIT initialization."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_robot_inference as setup
from robot_inference.supervisor import TaskRunner, home_with_confirmation, RecordingError, ControllerWaitTimeout
from robot_inference.homing import home_result, gripper_home_result
from rebot_b601_teleop import config as C
from robot_inference.startup import restore_disabled_mit
import numpy as np

ROOT = setup.ROOT


class FakeBackend:
    def __init__(self, directory, fail_home=False):
        self.directory = Path(directory);self.fail_home = fail_home
        self.calls = [];self.index = 0;self.elapsed = 0
        self.current = dict(phase='held', frozen=True, stationary=True, control_health='', task={})
    def state(self):
        if self.current['phase'] == 'running':
            self.elapsed += 1
            self.current['task']['elapsed_s'] = self.elapsed
            if self.elapsed >= self.current['task']['duration_s']:
                self.current.update(phase='held', frozen=True)
                self.current['task'].update(ended=True, reason='time_limit')
        return self.current
    def command(self, name, **values):
        self.calls.append(name)
        if name == 'start':
            self.elapsed = 0
            self.current.update(phase='running', frozen=False,
                task=dict(id=values['task_id'], duration_s=values['duration_s'], ended=False, elapsed_s=0))
    def request_exit(self):
        self.command('exit')
    def wait(self, predicate, timeout=30):
        assert predicate(self.current)
        return self.current
    def hold(self):
        self.calls.append('hold');self.current.update(phase='held', frozen=True)
        self.current['task'].setdefault('reason', 'operator_hold')
        return self.current
    def home(self):
        self.calls.append('home')
        if self.fail_home:raise RuntimeError('not at zero')
        return dict(phase='complete')
    def record(self):
        self.calls.append('record')
        p = self.directory/f'ep_{self.index:04d}.tmp';p.write_bytes(b'fake capture')
        return str(p)
    def save(self, path):
        self.calls.append('save');p = Path(path);final = p.with_suffix('.h5');p.rename(final)
        self.index += 1
        return str(final)
    def skip_recording(self):
        self.calls.append('skip_recording');self.index += 1


class FakeConsole:
    def __init__(self, labels, early=False):
        self.labels = iter(labels);self.enters = [];self.early = early
    def enter(self, prompt):
        self.enters.append(prompt)
    def label(self):
        value = next(self.labels)
        if isinstance(value, BaseException):raise value
        return value
    def end_requested(self, timeout=.1):
        return self.early


class TaskWorkflowTests(unittest.TestCase):
    def launch_owned_case(self, fail_initial_home=False, near_initial_home=False, task=None):
        from robot_inference.supervisor import _launch_owned
        class Child:
            def __init__(self, pid):self.pid, self.returncode, self.signals = pid, None, []
            def poll(self):return self.returncode
            def send_signal(self, value):self.signals.append(value);self.returncode = 0
            def terminate(self):self.returncode = 0
            def wait(self, timeout=None):self.returncode = 0;return 0
        class Response:
            status = 200
            def __enter__(self):return self
            def __exit__(self, *args):pass
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);(root/'var').mkdir()
            children, commands, backends = [], [], []
            def popen(command, **kwargs):
                commands.append((command, kwargs));child = Child(900000+len(children))
                children.append(child);return child
            class OwnedBackend(FakeBackend):
                def __init__(self, root, controller, log):
                    super().__init__(root/'var', fail_home=fail_initial_home);self.controller = controller
                    self.current['gravity_ready'] = True
                    backends.append(self)
                def command(self, name, **values):
                    super().command(name, **values)
                    if name == 'exit':self.controller.returncode = 0
                def home(self):
                    result = super().home()
                    if near_initial_home and self.calls.count('home') == 1:
                        return home_result(np.radians([2.07,0,0,0,0,0]), np.zeros(6), np.zeros(6), np.zeros(6))
                    return result
                def confirm_home(self):
                    self.calls.append('confirm_home')
                    return dict(phase='confirmed', operator_confirmed=True, max_error_deg=2.07)
            console = FakeConsole([True, False])
            args = SimpleNamespace(model='baseline', rtc=False, rtc_method='auto',
                tasks=2, task_seconds=2, port=0, record=False, task=task)
            with patch('robot_inference.supervisor.subprocess.Popen', side_effect=popen), \
                 patch('robot_inference.supervisor.urllib.request.build_opener',
                       return_value=SimpleNamespace(open=lambda *a, **k:Response())), \
                 patch('robot_inference.supervisor.Backend', OwnedBackend):
                if fail_initial_home:
                    with self.assertRaisesRegex(RuntimeError, 'not at zero'):
                        _launch_owned(root, args, 'none', console)
                else:
                    _launch_owned(root, args, 'none', console)
            self.assertEqual(len(children), 2)
            self.assertTrue(all(child.poll() == 0 for child in children))
            self.assertEqual(children[1].signals, [])
            self.assertEqual(commands[0][0][1], 'serve')
            self.assertIn('--no-rtc', commands[0][0])
            self.assertIn('--prepare-mit-mode', commands[1][0])
            self.assertIn('REBOT_MANAGED_OWNER_PID', commands[1][1]['env'])
            if task is not None:
                for command, options in commands:
                    self.assertEqual(command[command.index('--task') + 1], task)
            pointer = json.loads((root/'var/live_inference_current.json').read_text())
            self.assertEqual(pointer['phase'], 'closed')
            self.assertEqual(pointer['task'], task)
            self.assertIn('使能', console.enters[0]);self.assertIn('回零', console.enters[1])
            self.assertIn('卸力', console.enters[-1])
            self.assertEqual(backends[0].calls[0], 'home')
            if fail_initial_home:
                self.assertNotIn('start', backends[0].calls)
                self.assertNotIn('record', backends[0].calls)
                self.assertFalse(Path(pointer['tasks_file']).exists())
                self.assertNotIn('initial_home', pointer)
                return
            self.assertEqual(backends[0].calls.count('home'), 3)
            self.assertEqual(pointer['initial_home']['phase'], 'confirmed' if near_initial_home else 'complete')
            if near_initial_home:
                self.assertEqual(backends[0].calls[:2], ['home', 'confirm_home'])
                self.assertIn('接受该残差', console.enters[2])
            result = json.loads(Path(pointer['tasks_file']).read_text())
            self.assertEqual([task['success'] for task in result['tasks']], [True, False])

    def test_one_command_homes_before_first_task_and_closes_owned_children(self):
        self.launch_owned_case()

    def test_task_selection_reaches_both_model_server_and_controller(self):
        self.launch_owned_case(task='Stack all three blocks on top of one another in the plate')

    def test_failed_initial_home_prevents_inference_and_recording(self):
        self.launch_owned_case(fail_initial_home=True)

    def test_initial_near_zero_requires_confirmation_before_first_start(self):
        self.launch_owned_case(near_initial_home=True)

    def test_two_tasks_label_then_enter_home_then_enter_next(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = FakeBackend(temp);console = FakeConsole([True, False])
            runner = TaskRunner(backend, console, count=2, seconds=3, record=True,
                output=Path(temp)/'tasks.json', model='baseline', method='none')
            tasks = runner.run()
            self.assertEqual([task['success'] for task in tasks], [True, False])
            self.assertEqual(len(console.enters), 4)
            self.assertIn('1/2', console.enters[0]);self.assertIn('回零', console.enters[1])
            self.assertIn('2/2', console.enters[2]);self.assertIn('回零', console.enters[3])
            self.assertEqual(backend.calls, ['record','start','hold','save','home']*2)
            # A failed task is still a confirmed, saved capture, not an aborted.tmp.
            self.assertTrue(Path(tasks[1]['episode_file']).is_file())
            self.assertFalse(list(Path(temp).glob('*.tmp')))
            self.assertFalse(json.loads((Path(temp)/'tasks.json').read_text())['tasks'][1]['success'])

    def test_early_enter_stops_and_no_record_is_default(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = FakeBackend(temp);console = FakeConsole([True], early=True)
            tasks = TaskRunner(backend, console, count=1, seconds=30, record=False,
                output=Path(temp)/'tasks.json', model='rtc', method='trained').run()
            self.assertLess(tasks[0]['elapsed_s'], 30)
            self.assertNotIn('record', backend.calls)

    def test_failed_capture_keeps_tmp_and_continues_home_and_next_task(self):
        class RejectFirst(FakeBackend):
            def save(self, path):
                if self.index == 0:raise RecordingError('Capture quality failed')
                return super().save(path)
        with tempfile.TemporaryDirectory() as temp:
            backend=RejectFirst(temp)
            tasks=TaskRunner(backend,FakeConsole([False,True]),count=2,seconds=2,record=True,
                output=Path(temp)/'tasks.json',model='baseline',method='none').run()
            self.assertEqual([t['status'] for t in tasks],['complete','complete'])
            self.assertEqual([t['recording_status'] for t in tasks],['skipped','saved'])
            self.assertFalse(tasks[0]['success']);self.assertNotIn('episode_file',tasks[0])
            self.assertTrue(Path(tasks[0]['episode_tmp']).is_file())
            self.assertTrue(Path(tasks[1]['episode_file']).is_file())
            self.assertEqual(backend.calls.count('home'),2)
            self.assertEqual(backend.calls.count('start'),2)

    def test_unavailable_writer_does_not_prevent_inference_or_human_labels(self):
        class Unavailable(FakeBackend):
            def record(self):raise RecordingError('writer unavailable')
        with tempfile.TemporaryDirectory() as temp:
            backend=Unavailable(temp)
            tasks=TaskRunner(backend,FakeConsole([True,False]),count=2,seconds=2,record=True,
                output=Path(temp)/'tasks.json',model='rtc',method='trained').run()
            self.assertEqual([t['success'] for t in tasks],[True,False])
            self.assertTrue(all(t['recording_status']=='skipped' for t in tasks))
            self.assertEqual(backend.calls.count('start'),2)

    def test_seal_failure_keeps_label_and_allows_next_recording(self):
        class BadSeal(FakeBackend):
            def seal(self,path):
                if self.index==0:raise RecordingError('sealed capture unavailable')
            def save(self,path,task_success=None):return super().save(path)
        with tempfile.TemporaryDirectory() as temp:
            backend=BadSeal(temp)
            tasks=TaskRunner(backend,FakeConsole([False,True]),count=2,seconds=2,record=True,
                output=Path(temp)/'tasks.json',model='rtc',method='trained',recap=True).run()
            self.assertEqual([t['recording_status'] for t in tasks],['skipped','saved'])
            self.assertEqual([t['label'] for t in tasks],['n','y'])
            self.assertTrue(Path(tasks[0]['episode_tmp']).is_file())
            self.assertEqual(backend.calls.count('home'),2)

    def test_control_failure_during_save_still_stops_all_tasks(self):
        class ControlFailure(FakeBackend):
            def save(self, path):raise RuntimeError('Feedback is incomplete')
        with tempfile.TemporaryDirectory() as temp:
            backend=ControlFailure(temp)
            runner=TaskRunner(backend,FakeConsole([True,False]),count=2,seconds=2,record=True,
                output=Path(temp)/'tasks.json',model='rtc',method='trained')
            with self.assertRaisesRegex(RuntimeError,'Feedback is incomplete'):runner.run()
            self.assertEqual(backend.calls.count('start'),1)
            self.assertNotIn('skip_recording',backend.calls)
            self.assertNotIn('home',backend.calls)

    def test_label_interrupt_keeps_tmp_and_holds(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = FakeBackend(temp);console = FakeConsole([KeyboardInterrupt()])
            runner = TaskRunner(backend, console, count=2, seconds=2, record=True,
                output=Path(temp)/'tasks.json', model='baseline', method='inference')
            with self.assertRaises(KeyboardInterrupt):runner.run()
            self.assertEqual(backend.calls.count('start'), 1)
            self.assertIsNone(runner.tasks[0]['success'])
            self.assertTrue(list(Path(temp).glob('*.tmp')))
            self.assertNotIn('home', backend.calls)
            self.assertTrue(backend.current['frozen'])

    def test_failed_home_prevents_next_task(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = FakeBackend(temp, fail_home=True)
            runner = TaskRunner(backend, FakeConsole([False, True]), count=2, seconds=2, record=False,
                output=Path(temp)/'tasks.json', model='baseline', method='none')
            with self.assertRaises(RuntimeError):runner.run()
            self.assertEqual(backend.calls.count('start'), 1)
            self.assertEqual(runner.tasks[0]['status'], 'interrupted')
            self.assertFalse(runner.tasks[0]['success'])

    def test_launch_preview_never_starts_processes(self):
        result = subprocess.run([sys.executable, str(ROOT/'scripts/robot.py'), 'launch', '--model', 'baseline',
            '--no-rtc', '--tasks', '3', '--task-seconds', '12'], capture_output=True, text=True, check=True)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['tasks'], 3);self.assertEqual(plan['task_seconds'], 12)
        self.assertFalse(plan['hardware_execution_requested'])

    def test_task_ending_before_first_status_is_still_labelled(self):
        class ShortTaskBackend(FakeBackend):
            def command(self, name, **values):
                super().command(name, **values)
                if name == 'start':
                    self.current.update(phase='held', frozen=True)
                    self.current['task'].update(ended=True, elapsed_s=.05, reason='time_limit')
        with tempfile.TemporaryDirectory() as temp:
            tasks = TaskRunner(ShortTaskBackend(temp), FakeConsole([True]), count=1,
                seconds=.05, record=False, output=Path(temp)/'tasks.json',
                model='baseline', method='none').run()
            self.assertEqual(tasks[0]['status'], 'complete')
            self.assertEqual(tasks[0]['end_reason'], 'time_limit')

    def test_stale_workflow_report_blocks_hardware_gate(self):
        from robot_inference.preflight import require_report
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)/'var';directory.mkdir()
            report = dict(passed=True, implementation_fingerprint='current', executed_policy='baseline',
                session=dict(rtc_method='none', late_responses=0), control_deadlines_missed=0)
            (directory/'preflight_baseline_none.json').write_text(json.dumps(report))
            (directory/'robot_unit_test_results.json').write_text(json.dumps(
                dict(success=True, implementation_fingerprint='current')))
            (directory/'task_workflow_tests.json').write_text(json.dumps(
                dict(passed=True, implementation_fingerprint='old')))
            with patch('robot_inference.preflight.implementation_fingerprint', return_value='current'):
                with self.assertRaisesRegex(ValueError, 'task timing'):require_report(temp, 'baseline', 'none')


class RecordingBackendTests(unittest.TestCase):
    def backend(self):
        from robot_inference.supervisor import Backend
        return Backend('/unused',SimpleNamespace(pid=123,poll=lambda:None),'/unused/controller.log')

    def test_rejected_publication_is_an_episode_error_without_waiting_for_h5(self):
        backend=self.backend();temporary='/unused/ep_0000.tmp'
        state=dict(phase='held',control_health='',recording_last_result=dict(
            path=temporary,success=False,skipped=True,error='Capture quality failed'))
        def wait(predicate,timeout):
            self.assertTrue(predicate(state));return state
        with patch.object(backend,'command'),patch.object(backend,'wait',side_effect=wait):
            with self.assertRaisesRegex(RecordingError,'Capture quality failed'):
                backend.save(temporary,task_success=False)

    def test_new_record_request_waits_for_its_own_admission_not_old_camera_error(self):
        backend=self.backend()
        stale=dict(recording_request_id='old',recording_request_error='Cameras are not ready',recording=False)
        waiting=dict(recording_request_id='new',recording_request_error=None,recording=False)
        accepted=dict(recording_request_id='new',recording_request_error=None,recording=True,
                      recording_current_path='/unused/ep_0000.tmp')
        def wait(predicate,timeout):
            self.assertFalse(predicate(stale));self.assertFalse(predicate(waiting))
            self.assertTrue(predicate(accepted));return accepted
        with patch.object(backend,'command',return_value=dict(id='new')),patch.object(backend,'wait',side_effect=wait):
            self.assertEqual(backend.record(),accepted['recording_current_path'])

    def test_current_admission_failure_is_a_recording_error(self):
        backend=self.backend()
        state=dict(recording_request_id='new',recording_request_error='Cameras are not ready',recording=False)
        def wait(predicate,timeout):
            self.assertTrue(predicate(state));return state
        with patch.object(backend,'command',return_value=dict(id='new')),patch.object(backend,'wait',side_effect=wait):
            with self.assertRaisesRegex(RecordingError,'Cameras are not ready'):backend.record()

    def test_verified_offload_after_publication_does_not_turn_save_into_failure(self):
        backend=self.backend();temporary='/does-not-exist/ep_0000.tmp';expected='/does-not-exist/ep_0000.h5'
        state=dict(phase='held',control_health='',recording_last_result=dict(path=expected,success=True))
        def wait(predicate,timeout):
            self.assertTrue(predicate(state));return state
        with patch.object(backend,'command'),patch.object(backend,'wait',side_effect=wait):
            self.assertEqual(backend.save(temporary,task_success=True),expected)

    def test_only_recording_wait_timeout_is_recoverable_control_fault_is_fatal(self):
        backend=self.backend()
        with patch.object(backend,'wait',side_effect=ControllerWaitTimeout('publication not ready')):
            with self.assertRaises(RecordingError):backend._recording_wait(lambda s:False,1.)
        def control_fault(predicate,timeout):
            return predicate(dict(phase='fault',control_health='Feedback is incomplete'))
        with patch.object(backend,'wait',side_effect=control_fault):
            with self.assertRaisesRegex(RuntimeError,'Feedback is incomplete') as error:
                backend._recording_wait(lambda s:True,1.)
            self.assertNotIsInstance(error.exception,RecordingError)


class ShutdownTests(unittest.TestCase):
    def test_exit_is_enqueued_without_waiting_for_a_dying_status_writer(self):
        from robot_inference.supervisor import Backend
        for running in (True,False):
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);(root/'var').mkdir();commands=root/'commands';commands.mkdir()
                state=dict(pid=123,running=running,session_id='test',control_path=str(commands))
                (root/'var/robot_status.json').write_text(json.dumps(state))
                backend=Backend(root,SimpleNamespace(pid=123,poll=lambda:None),root/'log')
                with patch.object(backend,'wait',side_effect=AssertionError('Exit must not wait for ack')):
                    backend.request_exit()
                files=list(commands.glob('*.json'))
                self.assertEqual(len(files),int(running))
                if files:self.assertEqual(json.loads(files[0].read_text())['command'],'exit')

    def test_sigint_requests_stop_without_interrupting_worker_join(self):
        import threading,signal
        from robot_inference.controller import InferenceController
        controller=object.__new__(InferenceController)
        controller._stop_event=threading.Event()
        controller._owned_worker_threads=[SimpleNamespace(is_alive=lambda:False)]
        controller._orderly_interrupt(signal.SIGINT,None)
        self.assertTrue(controller._stop_event.is_set())

    def test_signal_handler_is_scoped_to_controller_run(self):
        import signal
        from robot_inference.controller import InferenceController,FormalTeleopController
        controller=object.__new__(InferenceController)
        controller.policy_session=SimpleNamespace(close=lambda:None)
        old=signal.getsignal(signal.SIGINT)
        def check():self.assertEqual(signal.getsignal(signal.SIGINT),controller._orderly_interrupt)
        with patch.object(FormalTeleopController,'run',side_effect=check):controller.run()
        self.assertEqual(signal.getsignal(signal.SIGINT),old)


class HomeInterruptionTests(unittest.TestCase):
    def controller(self):
        import threading
        from queue import SimpleQueue
        from robot_inference.controller import InferenceController
        c=InferenceController.__new__(InferenceController)
        c._motion_requests=SimpleQueue()
        c.policy_mailbox=SimpleNamespace(lock=threading.Lock(),health_error='')
        c._policy_home_active=c._returning=True
        c._home_phase='running';c._home_error='';c._home_result={}
        c._home_interruption=None;c._home_reference=None
        c._frozen=False;c._formal_home_publish_pending=False;c.enable_gripper=False
        c._q_meas=np.radians([-1.45,-18.68,-18.68,18.28,-1.04,-1.02])
        c._vel_meas=np.r_[0.,.28,.28,0.,0.,0.]
        c.joint_controller=SimpleNamespace(shaper=SimpleNamespace(
            p=np.radians([-1.45,-19.55,-19.62,18.98,-1.04,-1.04]),v=np.zeros(6)))
        attempt=SimpleNamespace(status=1,fresh=[True]*6+[False],
            read_start_ns=0,read_end_ns=8_390_000,native_elapsed_ns=8_370_000)
        c._feedback_last_frame=SimpleNamespace(attempts=(attempt,))
        c._health_error=lambda:'Feedback is incomplete: not_all_axes_fresh'
        return c

    def test_failed_tick_latches_cause_before_feedback_recovers_and_backend_reports_it(self):
        from robot_inference.controller import FormalTeleopController
        from robot_inference.supervisor import Backend
        c=self.controller();error=c._health_error()
        # The hardware guard skips _send_command on a bad-feedback tick.
        def bad_tick(self,next_t):self._returning=False;self._frozen=True;return next_t+.02
        with patch.object(FormalTeleopController,'_control_tick',bad_tick):c._control_tick(0.)
        self.assertEqual(c._home_phase,'failed')
        self.assertEqual(c._home_error,error)
        self.assertEqual(c._home_result['interruption']['feedback_attempts'][0]['missing_fresh_axes'],['gripper'])
        c._health_error=lambda:''
        with patch.object(FormalTeleopController,'_drive_return_to_zero') as drive, \
             patch.object(FormalTeleopController,'_send_command'):
            c._send_command()
        drive.assert_not_called()
        self.assertEqual(c._home_result['error'],error)
        self.assertTrue(c._frozen);self.assertFalse(c._returning or c._policy_home_active)
        backend=Backend.__new__(Backend);backend.command=lambda name:None
        backend.wait=lambda predicate,timeout:dict(home=c._home_result)
        with self.assertRaisesRegex(RuntimeError,'not_all_axes_fresh'):backend.home()

    def test_first_interruption_survives_later_errors_and_already_near_zero_feedback(self):
        from robot_inference.controller import FormalTeleopController
        c=self.controller();error=c._health_error()
        c._remember_home_interruption(error);first=c._home_interruption
        c._remember_home_interruption('Later health error')
        self.assertIs(c._home_interruption,first)
        c._q_meas=np.radians([2.9,0.,0.,0.,0.,0.]);c._vel_meas=np.zeros(6)
        c.joint_controller.shaper.p=np.zeros(6);c._health_error=lambda:''
        with patch.object(FormalTeleopController,'_send_command'):c._send_command()
        self.assertEqual(c._home_phase,'failed')
        self.assertEqual(c._home_result['error'],error)
        self.assertFalse(c._home_result['operator_confirmed'])

    def test_only_a_new_explicit_home_clears_interruption(self):
        from robot_inference.controller import FormalTeleopController
        c=self.controller();c._remember_home_interruption(c._health_error())
        c._policy_home_active=False;c._health_error=lambda:''
        c._motion_requests.put('home')
        def start():c._returning=True;c._frozen=False
        c._start_return_to_zero=start
        with patch.object(FormalTeleopController,'_drive_return_to_zero'), \
             patch.object(FormalTeleopController,'_send_command'):c._send_command()
        self.assertIsNone(c._home_interruption)
        self.assertEqual(c._home_phase,'running')
        self.assertTrue(c._policy_home_active)

    def test_non_homing_fault_does_not_create_a_home_interruption(self):
        from robot_inference.controller import FormalTeleopController
        c=self.controller();c._policy_home_active=False
        with patch.object(FormalTeleopController,'_control_tick',return_value=.02):c._control_tick(0.)
        self.assertIsNone(c._home_interruption)
        self.assertEqual(c.policy_mailbox.health_error,c._health_error())


class HomeConfirmationTests(unittest.TestCase):
    def test_gripper_home_requires_open_feedback_stopped_and_open_reference(self):
        target=C.GRIPPER_COMMAND_MIN_RAD
        self.assertTrue(gripper_home_result(target+.02,0.,target,0.,target)['complete'])
        for position,velocity,reference in ((C.GRIPPER_CLOSED_RAD,0.,target),
                (target,.2,target),(target,0.,C.GRIPPER_CLOSED_RAD),(float('nan'),0.,target)):
            self.assertFalse(gripper_home_result(position,velocity,reference,0.,target)['complete'])

    def test_home_request_replaces_a_retained_closed_gripper_with_open(self):
        from queue import SimpleQueue
        from robot_inference.controller import InferenceController, FormalTeleopController
        c=InferenceController.__new__(InferenceController)
        c._motion_requests=SimpleQueue();c._motion_requests.put('home')
        c.enable_gripper=True;c.gripper_pos_target={'right_arm':{C.GRIPPER_JOINT_NAME:0.}}
        c._health_error=lambda:'';c._policy_home_active=c._returning=False
        c._formal_home_publish_pending=False
        c._start_return_to_zero=lambda:setattr(c,'_returning',True)
        seen=[]
        with patch.object(FormalTeleopController,'_drive_return_to_zero'), \
             patch.object(FormalTeleopController,'_send_command',side_effect=lambda:seen.append(c._current_gripper_travel())):
            c._send_command()
        self.assertEqual(seen,[C.GRIPPER_TRAVEL_M])

    def test_gripper_zero_reference_survives_hold_rebase_and_confirmation_rechecks_it(self):
        from queue import SimpleQueue
        from robot_inference.controller import InferenceController, FormalTeleopController
        c=InferenceController.__new__(InferenceController)
        c._motion_requests=SimpleQueue();c._policy_home_active=c._returning=True
        c._home_phase='running';c._formal_home_publish_pending=False
        c._q_meas=np.radians([2.07,0,0,0,0,0]);c._vel_meas=np.zeros(6)
        c.joint_controller=SimpleNamespace(shaper=SimpleNamespace(p=np.zeros(6),v=np.zeros(6)))
        c.enable_gripper=True;c.robot=SimpleNamespace(has_gripper=True,
            gripper_limits=(C.GRIPPER_COMMAND_MIN_RAD,C.GRIPPER_COMMAND_MAX_RAD))
        c.gripper_pos_target={'right_arm':{C.GRIPPER_JOINT_NAME:0.}}
        c._gripper_meas=np.array([C.GRIPPER_COMMAND_MIN_RAD+.04]);c._gripper_vel=np.zeros(1)
        shaper=SimpleNamespace(p=np.array([C.GRIPPER_COMMAND_MIN_RAD]),v=np.zeros(1))
        c.gripper_controller=SimpleNamespace(shaper=shaper)
        c._health_error=lambda:''
        def finish():c._returning=False;c._frozen=True
        def rebase():shaper.p=c._gripper_meas.copy()
        with patch.object(FormalTeleopController,'_drive_return_to_zero',side_effect=finish), \
             patch.object(FormalTeleopController,'_send_command',side_effect=rebase):c._send_command()
        self.assertEqual(c._home_phase,'near_zero')
        self.assertTrue(c._home_result['gripper']['complete'])
        self.assertAlmostEqual(c._home_gripper_reference[0][0],C.GRIPPER_COMMAND_MIN_RAD)
        c._gripper_meas[:]=C.GRIPPER_CLOSED_RAD
        c._motion_requests.put('confirm_home')
        c.policy_mailbox=SimpleNamespace(snapshot=lambda:SimpleNamespace(action=None))
        with patch.object(FormalTeleopController,'_send_command'):c._send_command()
        self.assertEqual(c._home_phase,'failed')
        self.assertFalse(c._home_result['gripper']['complete'])
        self.assertFalse(c._home_result['operator_confirmed'])

    def evaluate(self, degrees=2.07, speed=0., reference_degrees=0., error=''):
        return home_result(np.radians([degrees,0,0,0,0,0]), [speed,0,0,0,0,0],
            np.radians([reference_degrees,0,0,0,0,0]), np.zeros(6), error)

    def test_actual_reported_residuals_require_confirmation(self):
        for value in (2.07, -3.27, 1.5, 5.):
            result = self.evaluate(value)
            self.assertEqual(result['phase'], 'near_zero')
            self.assertAlmostEqual(result['joint_error_deg'][0], value)
            self.assertFalse(result['operator_confirmed'])
        self.assertEqual(self.evaluate(1.)['phase'], 'complete')

    def test_large_moving_faulted_invalid_or_unfinished_home_is_rejected(self):
        for options in (dict(degrees=5.01), dict(speed=.05), dict(reference_degrees=.1),
                        dict(error='Feedback is incomplete'), dict(degrees=float('nan'))):
            self.assertEqual(self.evaluate(**options)['phase'], 'failed', options)

    def test_enter_confirms_near_home_but_never_starts_inference(self):
        calls = []
        backend = SimpleNamespace(home=lambda:self.evaluate(),
            confirm_home=lambda:(calls.append('confirm_home') or dict(phase='confirmed')))
        console = FakeConsole([])
        self.assertEqual(home_with_confirmation(backend, console)['phase'], 'confirmed')
        self.assertEqual(calls, ['confirm_home']);self.assertEqual(len(console.enters), 1)
        self.assertIn('接受该残差', console.enters[0])

    def test_interrupt_does_not_confirm_residual(self):
        calls = []
        backend = SimpleNamespace(home=lambda:self.evaluate(), confirm_home=lambda:calls.append('confirm_home'))
        console = SimpleNamespace(enter=lambda prompt:(_ for _ in ()).throw(KeyboardInterrupt()))
        with self.assertRaises(KeyboardInterrupt):home_with_confirmation(backend, console)
        self.assertFalse(calls)

    def test_control_owner_rechecks_current_feedback_on_confirmation(self):
        from queue import SimpleQueue
        from robot_inference.controller import InferenceController, FormalTeleopController
        for degrees, speed, health, expected in ((2.07,0,'','confirmed'), (6.,0,'','failed'),
            (2.07,.1,'','failed'), (2.07,0,'Feedback is incomplete','failed')):
            controller = object.__new__(InferenceController)
            controller._motion_requests = SimpleQueue();controller._motion_requests.put('confirm_home')
            controller._policy_home_active = controller._returning = False
            controller._frozen = True;controller._home_phase = 'near_zero';controller._home_error = ''
            controller._q_meas = np.radians([degrees,0,0,0,0,0]);controller._vel_meas = np.array([speed,0,0,0,0,0])
            controller.joint_controller = SimpleNamespace(shaper=SimpleNamespace(p=np.zeros(6),v=np.zeros(6)))
            controller._home_reference = (np.zeros(6),np.zeros(6))
            controller._health_error = lambda:health
            controller.policy_mailbox = SimpleNamespace(snapshot=lambda:SimpleNamespace(action=None))
            with patch.object(FormalTeleopController, '_send_command'):controller._send_command()
            self.assertEqual(controller._home_phase, expected)
            self.assertTrue(controller._frozen)
            self.assertEqual(controller._home_result['operator_confirmed'], expected == 'confirmed')

    def test_zero_reference_is_captured_before_formal_hold_rebase(self):
        from queue import SimpleQueue
        from robot_inference.controller import InferenceController, FormalTeleopController
        controller = object.__new__(InferenceController)
        controller._motion_requests = SimpleQueue()
        controller._policy_home_active = controller._returning = True
        controller._home_phase = 'running';controller._formal_home_publish_pending = False
        controller._q_meas = np.radians([2.07,0,0,0,0,0]);controller._vel_meas = np.zeros(6)
        shaper = SimpleNamespace(p=np.zeros(6),v=np.zeros(6))
        controller.joint_controller = SimpleNamespace(shaper=shaper)
        controller._health_error = lambda:''
        def finish_home():controller._returning = False;controller._frozen = True
        def formal_hold():shaper.p = controller._q_meas.copy()
        with patch.object(FormalTeleopController, '_drive_return_to_zero', side_effect=finish_home), \
             patch.object(FormalTeleopController, '_send_command', side_effect=formal_hold):
            controller._send_command()
        self.assertEqual(controller._home_phase, 'near_zero')
        self.assertTrue(controller._home_result['reference_arrived'])
        np.testing.assert_array_equal(shaper.p, controller._q_meas)
        controller.policy_mailbox = SimpleNamespace(snapshot=lambda:SimpleNamespace(action=None))
        controller._motion_requests.put('confirm_home')
        with patch.object(FormalTeleopController, '_send_command'):controller._send_command()
        self.assertEqual(controller._home_phase, 'confirmed')

    def test_start_cannot_bypass_pending_home_confirmation(self):
        from robot_inference.controller import InferenceController
        controller = object.__new__(InferenceController)
        controller._policy_home_active = False;controller._home_phase = 'near_zero'
        controller._policy_session_id = 'test'
        with tempfile.TemporaryDirectory() as temp:
            controller._policy_control_path = Path(temp)
            (Path(temp)/'start.json').write_text(json.dumps(dict(session_id='test',id='1',command='start')))
            with self.assertRaisesRegex(ValueError, 'confirm'):controller._read_policy_command()


class DisabledModeTests(unittest.TestCase):
    def fake_device(self, mode=2, enabled=False):
        calls = []
        class Motor:
            def __init__(self):self.mode = mode
            def get_register_u32(self, rid, timeout):assert rid == 10;return self.mode
            def get_register_f32(self, rid, timeout):assert rid == 23;return 10.
            def write_register_u32(self, rid, value):
                assert rid == 10 and value == 1;calls.append((rid, value));self.mode = value
        motors = {name: Motor() for name in ['joint1','joint2','joint3','joint4','joint5','joint6','gripper']}
        frame = SimpleNamespace(complete=True, valid=np.ones(7, bool), fresh=np.ones(7, bool),
            motor_status=np.ones(7, int) if enabled else np.zeros(7, int), velocity=np.zeros(7))
        device = SimpleNamespace(_arm=SimpleNamespace(_motor_map=motors), last_feedback_frame=frame, read_state=lambda: None)
        return device, calls

    def test_only_mode_register_is_restored(self):
        device, calls = self.fake_device()
        report = restore_disabled_mit(device)
        self.assertEqual(calls, [(10,1)]*7)
        self.assertFalse(report['enabled']);self.assertFalse(report['stored_parameters'])
        self.assertTrue(all(value == 1 for value in report['after'].values()))

    def test_enabled_or_unknown_mode_is_rejected_before_writes(self):
        for mode, enabled in ((2,True),(9,False)):
            device, calls = self.fake_device(mode, enabled)
            with self.assertRaises(RuntimeError):restore_disabled_mit(device)
            self.assertFalse(calls)

    def test_already_mit_is_read_only(self):
        device, calls = self.fake_device(mode=1)
        restore_disabled_mit(device);self.assertFalse(calls)


class TaskDeadlineTests(unittest.TestCase):
    def test_hold_cancels_active_home_before_another_home_step(self):
        from queue import SimpleQueue
        from robot_inference.controller import InferenceController, FormalTeleopController
        controller = object.__new__(InferenceController)
        controller._motion_requests = SimpleQueue();controller._motion_requests.put('cancel_home')
        controller._policy_home_active = controller._returning = True
        controller._frozen = False;controller._formal_home_publish_pending = True
        controller._home_phase, controller._home_error = 'running', ''
        controller._q_meas = np.zeros(6);controller._vel_meas = np.zeros(6)
        controller._health_error = lambda: ''
        with patch.object(FormalTeleopController, '_send_command') as send, \
             patch.object(FormalTeleopController, '_drive_return_to_zero') as drive:
            controller._send_command()
        send.assert_called_once();drive.assert_not_called()
        self.assertTrue(controller._frozen)
        self.assertFalse(controller._returning or controller._policy_home_active)
        self.assertEqual(controller._home_phase, 'cancelled')

    def test_task_deadline_precedes_slow_network_shutdown(self):
        from robot_inference.controller import InferenceController
        clock = [10_000_000_000]
        controller = object.__new__(InferenceController)
        controller._task_start_ns = clock[0]
        controller._task_end_ns = None;controller._task_duration = 2;controller._task_reason = ''
        def hold(reason):clock[0] += 2_000_000_000
        controller.policy_session = SimpleNamespace(phase='running', hold=hold)
        clock[0] += 2_000_000_000
        with patch('time.monotonic_ns', side_effect=lambda:clock[0]):controller._task_tick()
        self.assertEqual(controller._task_end_ns, 12_000_000_000)
        self.assertEqual(controller._task_reason, 'time_limit')


if __name__ == '__main__':
    from robot_inference.preflight import implementation_fingerprint
    result = unittest.main(verbosity=2, exit=False).result
    (ROOT/'var/task_workflow_tests.json').write_text(json.dumps(dict(tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), passed=result.wasSuccessful(),
        hardware_accessed=False, implementation_fingerprint=implementation_fingerprint(ROOT)), indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
