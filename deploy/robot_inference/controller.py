"""Reuses the pinned recording controller; replaces only its XR/IK producer.

This module is imported only by an explicitly selected hardware launcher.
It never imports JAX or the model's Python environment.
"""
from contextlib import contextmanager
import json
import signal
import threading
from pathlib import Path
from queue import SimpleQueue, Empty
import time

import numpy as np

from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController, CompletedArmInput
from rebot_b601_teleop.formal_teleop import FormalTeleopController
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HW
from rebot_b601_teleop.parameter_preserving_trial import ParameterPreservingDevice
from rebot_b601_teleop.recording_layout import state_values

from .bridge import ActionCodec, ActionMailbox, ObservationStore, InferenceSession
from .homing import home_result, gripper_home_result


class NoXR:
    """Constructor/lifecycle compatibility only; no Pico SDK initialization."""
    def get_pose_by_name(self, name):
        # The inherited session has a headset startup probe. No motion producer
        # ever uses this value; the inference worker below replaces the IK loop.
        if name != 'headset':
            raise RuntimeError('XR pose access is forbidden in inference mode')
        return np.array([0., 0., 0., 0., 0., 0., 1.])

    def close(self):
        pass


@contextmanager
def without_xr_constructor():
    # The upstream constructor has no client injection hook. Scope its factory
    # replacement to single-threaded construction; restore before any workers.
    from xrobotoolkit_teleop.common import base_teleop_controller as base
    previous = base.XrClient
    base.XrClient = NoXR
    try:
        yield
    finally:
        base.XrClient = previous


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


class InferenceController(FormalTeleopController):
    """One50Hz motor owner, one camera owner and one30Hz policy producer."""
    def __init__(self, *args, transport_factory, control_path, status_path, session_id,
                 rtc_delay=10, request_threshold=20, rtc_enabled=True,
                 model_name='rtc', rtc_method='auto', **kwargs):
        from .process_transport import ProcessTransportFactory
        if not isinstance(transport_factory, ProcessTransportFactory):
            transport_factory = ProcessTransportFactory(transport_factory)
        self.policy_mailbox = ActionMailbox()
        self.policy_observations = ObservationStore(kwargs.get('task_text', 'pick fruits and put them in the basket'))
        self.policy_session = InferenceSession(self.policy_observations, self.policy_mailbox,
            transport_factory, ActionCodec(C.ARM_LOWER, C.ARM_UPPER),
            delay=rtc_delay, request_threshold=request_threshold, rtc=rtc_enabled,
            model=model_name, method=rtc_method)
        self._policy_control_path, self._policy_status_path = Path(control_path), Path(status_path)
        self._policy_session_id = session_id
        self._policy_seen_control = None
        self._policy_record_commands = SimpleQueue()
        self._policy_commands = SimpleQueue()
        self._management_timing = {}
        self._policy_generation = 0
        self._policy_blocked_generation = -1
        self._policy_active = False
        self._policy_last_error = ''
        self._motion_requests = SimpleQueue()
        self._policy_home_active = False
        self._home_phase, self._home_error = 'idle', ''
        self._home_result = {}
        self._home_reference = None
        self._home_gripper_reference = None
        self._home_interruption = None
        self._task_id, self._task_duration = None, None
        self._task_start_ns = self._task_end_ns = None
        self._task_reason = ''
        self._managed_owner_pid = int(__import__('os').environ.get('REBOT_MANAGED_OWNER_PID', '0'))
        self._owner_lost = False
        try:
            with self._xr_construction_context():
                super().__init__(*args, **kwargs)
        except BaseException:
            self.policy_session.close()
            raise

    def _xr_construction_context(self):
        return without_xr_constructor()

    def _robot_setup(self):
        if getattr(self, 'robot', None) is not None and self.robot._connected:
            return
        from .feedback_timing import protect_feedback_call
        reader = getattr(self, '_feedback_reader', None)
        if reader is not None:
            self._feedback_call_boundary = protect_feedback_call(reader)
            from .feedback_runtime import InferenceFeedbackReader
            if not isinstance(reader, InferenceFeedbackReader):
                self._feedback_reader = InferenceFeedbackReader(reader)
        from .startup_feedback import StartupFeedbackReader
        runtime_reader = getattr(self, '_feedback_reader', None)
        startup_reader = (StartupFeedbackReader(runtime_reader,
            is_disabled=lambda: not getattr(getattr(self, 'robot', None), '_enabled', False))
            if runtime_reader is not None else None)
        self._feedback_reader = startup_reader
        try:
            super()._robot_setup()
        finally:
            # Only connection/initial snapshots use startup admission. Every
            # later 50Hz read retains the original runtime reader and deadlines.
            self._feedback_reader = runtime_reader
            if getattr(self, 'robot', None) is not None and getattr(self.robot, '_feedback_reader', None) is startup_reader:
                self.robot._feedback_reader = runtime_reader
            if startup_reader is not None:
                startup_reader.write_diagnostics(self._policy_status_path.with_name(
                    'startup_feedback_'+self._policy_session_id+'.jsonl'), phase='controller_connect')
        if not isinstance(self.robot, ParameterPreservingDevice):
            self.robot = ParameterPreservingDevice(self.robot)

    def _poll_auxiliary_input(self):
        pass

    def _augment_policy_status(self, status):
        pass

    def _recording_result_fields(self):
        return ('episode_index', 'success', 'path')

    def _read_hardware_feedback(self):
        with self.policy_mailbox.lock:
            before_step = self.policy_mailbox.step
        super()._read_hardware_feedback()
        snapshot = getattr(self, '_feedback_record_snapshot', None)
        with self.policy_mailbox.lock:
            after_step = self.policy_mailbox.step
        if snapshot is not None and before_step == after_step:
            # Match the FINAL HDF5 schema, not raw motor angle/travel fields.
            canonical = state_values({'obs': snapshot['obs'], 'action': snapshot['obs']})
            self.policy_observations.state(canonical['obs/joints/qpos'], snapshot['read_end_ns'],
                                           before_step, snapshot['sequence'])

    def _health_error(self):
        jc = self.joint_controller
        if not jc.load_support_ready:
            return 'Gravity support is not ready'
        if jc.load_support_fault:
            return 'Gravity support fault: '+str(jc.load_support_fault)
        if not getattr(self, '_feedback_delivery_healthy', False):
            from .feedback_timing import feedback_fault_message
            return feedback_fault_message(getattr(self, '_feedback_last_frame', None))
        if not getattr(self, '_mit_delivery_healthy', True):
            return 'MIT submission is incomplete'
        if getattr(self, '_control_period_fault', False):
            return 'Low-level control missed its deadline'
        if getattr(jc, 'limit_guard_emergency', False):
            return 'Joint limit protection is active'
        return ''

    def _control_tick(self, next_t):
        try:
            return super()._control_tick(next_t)
        finally:
            error = self._health_error()
            # A bad-feedback tick skips _send_command. Preserve the cause now,
            # before the next valid read clears health and completes the home.
            if getattr(self, '_policy_home_active', False) and error:
                self._remember_home_interruption(error)
            with self.policy_mailbox.lock:
                self.policy_mailbox.health_error = error

    def _remember_home_interruption(self, error):
        if getattr(self, '_home_interruption', None) is not None: return
        fault = dict(error=str(error), at_mono_ns=time.monotonic_ns())
        frame = getattr(self, '_feedback_last_frame', None)
        if frame is not None:
            attempts = getattr(frame, 'attempts', ()) or (frame,)
            fault['feedback_attempts'] = [dict(status=int(a.status),
                missing_fresh_axes=[f'J{i+1}' if i < 6 else 'gripper'
                                    for i, fresh in enumerate(a.fresh) if not fresh],
                host_ms=(a.read_end_ns-a.read_start_ns)/1e6,
                native_ms=a.native_elapsed_ns/1e6) for a in attempts]
        self._home_interruption = fault
        self._returning = False; self._frozen = True
        self._formal_home_publish_pending = False
        self._home_phase, self._home_error = 'failed', str(error)
        self._home_result = dict(phase='failed', error=str(error), interruption=fault)

    def _command_target_input(self):
        if self._policy_home_active:
            snapshot = self._completed_arm_input
            if isinstance(snapshot, CompletedArmInput):
                self._command_input_snapshot = snapshot
                return False, snapshot.target.copy()
            return False, self._hold_target.copy()
        target = self._policy_consuming
        action = target.action
        active = self._policy_active and not self._frozen and action is not None
        if active:
            # Arm and gripper from ONE atomic publication, on the motor owner.
            self.set_gripper_binary(int(action[6]))
            travel = self._current_gripper_travel()
            pos, quat = self._fk_ee_pose(action[:6], travel)
            goal = np.r_[pos, quat]
            self._command_input_snapshot = CompletedArmInput(True, action[:6], goal,
                target.created_ns, getattr(self, '_feedback_sequence', -1))
            with self.policy_mailbox.lock:
                self.policy_mailbox.consumed = target.sequence
            return True, action[:6].copy()
        return False, None

    def _send_command(self):
        # Homing production and all handoffs belong to the motor owner.
        while True:
            try:request = self._motion_requests.get_nowait()
            except Empty:break
            if request == 'home':
                self._home_result = {}
                self._home_reference = None
                self._home_gripper_reference = None
                self._home_interruption = None
                error = self._health_error()
                if error:
                    self._home_phase, self._home_error = 'failed', error
                else:
                    self._formal_home_x_edge = False
                    self._start_return_to_zero()
                    self._policy_home_active = bool(self._returning)
                    if self._policy_home_active and getattr(self, 'enable_gripper', False):
                        self.set_gripper_binary(0)
                    self._home_phase, self._home_error = ('running', '') if self._returning else ('failed', 'Homing did not start')
            elif request == 'confirm_home':
                # Confirmation is evaluated on the motor owner with current
                # feedback, not the UI's potentially older residual snapshot.
                if self._home_phase != 'near_zero' or self._returning or not self._frozen:
                    self._home_phase, self._home_error = 'failed', 'No stopped near-zero home is awaiting confirmation'
                else:
                    result = self._stopped_home_result()
                    accepted = result['phase'] in ('complete', 'near_zero')
                    result.update(phase='confirmed' if accepted else 'failed', operator_confirmed=accepted)
                    self._home_result = result
                    self._home_phase, self._home_error = result['phase'], result['error']
            elif request == 'cancel_home' and self._policy_home_active:
                self._returning = False;self._frozen = True
                self._formal_home_publish_pending = False
                self._home_phase, self._home_error = 'cancelled', 'Operator hold'
        if self._policy_home_active:
            error = self._health_error()
            if error: self._remember_home_interruption(error)
            if getattr(self, '_home_interruption', None) is not None:
                self._returning = False; self._frozen = True
                self._formal_home_publish_pending = False
            if self._returning and getattr(self, 'enable_gripper', False):
                # The existing gripper shaper/guard/contact path owns motion;
                # no old model/human closing intent may survive a home.
                self.set_gripper_binary(0)
            if self._returning:
                self._drive_return_to_zero()
                if self._formal_home_publish_pending:
                    self._publish_completed_arm_input()
            if not self._returning and self._home_phase != 'cancelled':
                # Formal V5 rebases its shaper to measured q during the hold
                # handoff. Preserve evidence of the finished ZERO reference
                # before that handoff; never test the rebased hold against zero.
                shaper = self.joint_controller.shaper
                self._home_reference = shaper.p.copy(), shaper.v.copy()
                if getattr(self, 'enable_gripper', False):
                    shaper = self.gripper_controller.shaper
                    self._home_gripper_reference = shaper.p.copy(), shaper.v.copy()
            super()._send_command()
            if not self._returning:
                if self._home_phase != 'cancelled':
                    self._home_result = self._stopped_home_result()
                    self._home_phase, self._home_error = self._home_result['phase'], self._home_result['error']
                self._policy_home_active = False;self._frozen = True
            return
        target = self.policy_mailbox.snapshot()
        self._policy_consuming = target
        now = time.monotonic_ns()
        error = self._health_error()
        if target.action is not None and now-target.created_ns > 100_000_000:
            error = 'Policy target expired'
        if target.action is None:
            self._frozen = True
            self._policy_active = False
        elif target.generation <= self._policy_blocked_generation or error:
            self._frozen = True
            self._policy_active = False
            self._policy_last_error = error or 'Explicit restart required after a fault'
            self._policy_blocked_generation = max(self._policy_blocked_generation, target.generation)
        else:
            if target.generation != self._policy_generation:
                self._policy_generation = target.generation
                self._frozen = False
            self._policy_active = not self._frozen
        self._tracking_motion_requested = self._policy_active
        super()._send_command()
        if self._policy_active and (self._frozen or self._health_error()):
            self._policy_blocked_generation = max(self._policy_blocked_generation, target.generation)
            self._policy_last_error = self._health_error() or 'Controller entered supported hold'
            self._policy_active = False

    def _stopped_home_result(self):
        reference = getattr(self, '_home_reference', None)
        if reference is None:
            return dict(phase='failed', error='No completed home reference before hold handoff', operator_confirmed=False)
        interruption = getattr(self, '_home_interruption', None)
        error = interruption['error'] if interruption else self._health_error()
        result = home_result(self._q_meas, self._vel_meas, *reference, error)
        if interruption: result['interruption'] = interruption
        if getattr(self, 'enable_gripper', False) and self.robot.has_gripper:
            try:
                reference = self._home_gripper_reference
                target = float(np.clip(C.gripper_travel_to_motor_rad(C.GRIPPER_TRAVEL_M), *self.robot.gripper_limits))
                gripper = gripper_home_result(self._gripper_meas[0], self._gripper_vel[0],
                    reference[0][0], reference[1][0], target)
            except (AttributeError, TypeError, IndexError, ValueError):
                gripper = dict(complete=False, error='夹爪回零反馈或参考缺失')
            result['gripper'] = gripper
            if result['phase'] in ('complete', 'near_zero') and not gripper['complete']:
                result.update(phase='failed', error=gripper['error'])
        return result

    def _capture_policy_images(self):
        for spec, cam in zip(self.camera_specs, self.camera_interfaces):
            role = {'base': 'base_camera', 'wrist': 'wrist_camera'}.get(spec['mount'])
            frame = (cam.get_compressed_frames() or {}).get(cam.serial)
            if frame and frame.get('jpeg'):
                # Host receive uses the exact same monotonic clock as state
                # acquisition and policy scheduling. Global camera timestamps
                # may move as RealSense adjusts its epoch mapping at runtime.
                stamp = int(frame.get('host_rx_mono_ns') or 0)
                if stamp <= 0:
                    raise ValueError('Camera '+role+' is missing its host receive timestamp')
                # Read cached JPEGs only: no second ring drain or camera.tick().
                self.policy_observations.image(role, frame['jpeg'], stamp,
                    capture_ns=frame.get('t_image_mono_ns', 0), frame_number=frame.get('frame_number'),
                    time_source='host_receive')

    def _read_policy_command(self, *, enqueue=False):
        # The manager owns disk I/O; only the policy clock changes session state.
        for path in sorted(self._policy_control_path.glob('*.json'))[:32]:
            command = json.loads(path.read_text())
            path.unlink()
            if command.get('session_id') != self._policy_session_id:
                continue
            if enqueue:self._policy_commands.put(command)
            else:self._handle_policy_command(command)

    def _handle_policy_command(self, command):
        self._policy_seen_control = command.get('id', getattr(self, '_policy_seen_control', None))
        name = command.get('command')
        if name == '_fault':
            self.policy_session.hold(command['reason'], fault=True)
        elif name == 'start':
            if self._policy_home_active or self._home_phase in ('requested', 'running', 'near_zero'):
                raise ValueError('Wait for homing to finish and confirm any near-zero residual before starting another task')
            duration = command.get('duration_s')
            if duration is not None and (not np.isfinite(duration) or duration <= 0):
                raise ValueError('Task duration must be finite and positive')
            self.policy_session.start()
            self._task_id, self._task_duration = command.get('task_id'), duration
            self._task_start_ns = self._task_end_ns = None;self._task_reason = ''
        elif name == 'hold':
            self._finish_task('operator_hold')
            self.policy_session.hold()
            self._motion_requests.put('cancel_home')
        elif name == 'home':
            self._finish_task('homing_requested')
            self.policy_session.hold('operator homing')
            self._home_phase = 'requested'
            self._motion_requests.put('home')
        elif name == 'confirm_home':
            self._motion_requests.put('confirm_home')
        elif name in ('record', 'save', 'discard', 'skip_recording'):
            self._policy_record_commands.put(name)
        elif name == 'exit':
            self.policy_session.hold('operator requested exit')
            self._stop_event.set()
            return
        else:
            raise ValueError('Unknown control command: '+str(name))

    def _finish_task(self, reason):
        if self._task_start_ns is not None and self._task_end_ns is None:
            self._task_end_ns = time.monotonic_ns();self._task_reason = reason

    def _task_tick(self):
        now = time.monotonic_ns()
        if self.policy_session.phase == 'running' and self._task_start_ns is None:
            self._task_start_ns = now
        if (self._task_duration is not None and self._task_start_ns is not None
                and self._task_end_ns is None and now-self._task_start_ns >= self._task_duration*1e9):
            self._finish_task('time_limit');self.policy_session.hold('task_duration_elapsed')
        elif self.policy_session.phase == 'fault':
            self._finish_task('fault: '+self.policy_session.error)

    def _apply_record_buttons(self):
        # Reuse precisely the recorder's start/save/discard logic and schema.
        # Recording keeps running through model holds, just as during Pico release.
        while True:
            try:
                name = self._policy_record_commands.get_nowait()
            except Empty:
                break
            if self.recorder is None:
                continue
            if name == 'skip_recording':
                if self.recorder.recording:
                    self.recorder.end_episode(success=False, aborted=True)
                continue
            if name == 'record' and self.recorder.recording or name == 'save' and not self.recorder.recording:
                continue
            self._xr_buttons = {'B': name in ('record', 'save'), 'Y': name == 'discard', 'right_axis_click': False}
            super()._apply_record_buttons()
            self._xr_buttons = dict.fromkeys(self._xr_buttons, False)
            super()._apply_record_buttons()

    def _policy_clock(self, stop_event):
        """Single session owner: no image decode, file polling or status writes."""
        try:
            while not stop_event.is_set():
                try:
                    for _ in range(32):
                        try:command = self._policy_commands.get_nowait()
                        except Empty:break
                        self._handle_policy_command(command)
                    if self._managed_owner_pid and __import__('os').getppid() != self._managed_owner_pid and not self._owner_lost:
                        self._owner_lost = True
                        self.policy_session.hold('supervisor_exited')
                        self._motion_requests.put('cancel_home');self._finish_task('supervisor_exited')
                    if self._policy_last_error:
                        self.policy_session.hold(self._policy_last_error, fault=True)
                        self._policy_last_error = ''
                    self.policy_session.tick()
                    self._task_tick()
                except Exception as error:
                    self.policy_session.hold(str(error), fault=True)
                stop_event.wait(.002)
        finally:
            self.policy_session.close()

    def _ik_thread(self, stop_event):
        """Input/status manager; its file I/O cannot delay the policy clock."""
        last_status = 0.
        clock_worker = threading.Thread(target=self._policy_clock, args=(stop_event,),
                                        name='policy-clock', daemon=True)
        if not hasattr(self, '_owned_worker_threads'):self._owned_worker_threads = []
        clock_worker.start()
        self._owned_worker_threads.append(clock_worker)
        try:
            while not stop_event.is_set():
                try:
                    begin = time.monotonic_ns()
                    self._poll_auxiliary_input()
                    self._capture_policy_images()
                    capture_end = time.monotonic_ns()
                    self._read_policy_command(enqueue=True)
                    self._management_timing.update(camera_capture_ms=(capture_end-begin)/1e6,
                        command_io_ms=(time.monotonic_ns()-capture_end)/1e6)
                except Exception as error:
                    self._policy_commands.put(dict(command='_fault',reason=str(error)))
                now = time.monotonic()
                if now-last_status > .2:
                    begin = time.monotonic_ns()
                    self._write_policy_status()
                    elapsed = (time.monotonic_ns()-begin)/1e6
                    self._management_timing.update(status_write_ms=elapsed,
                        maximum_status_write_ms=max(elapsed,self._management_timing.get('maximum_status_write_ms',0.)))
                    last_status = now
                if not clock_worker.is_alive():
                    stop_event.set();break
                stop_event.wait(.005)
        finally:
            stop_event.set()
            clock_worker.join(20.)
            if clock_worker.is_alive():raise RuntimeError('Policy clock did not finish shutdown')
            self._write_policy_status(running=False)

    def _write_policy_status(self, running=True):
        import os
        status = self.policy_session.status()
        self._augment_policy_status(status)
        runtime = getattr(self, '_control_runtime', None)
        if runtime is not None:
            status['control_runtime'] = runtime.describe()
        boundary = getattr(self, '_feedback_call_boundary', None)
        if boundary is not None:
            status['feedback_call_boundary'] = boundary.describe()
        reader = getattr(self, '_feedback_reader', None)
        if reader is not None and hasattr(reader, 'runtime_status'):
            status['feedback_delivery'] = reader.runtime_status()
        elapsed = (0. if self._task_start_ns is None else
            ((self._task_end_ns or time.monotonic_ns())-self._task_start_ns)/1e9)
        recorder = getattr(self, 'recorder', None)
        result = getattr(recorder, 'last_result', None)
        status.update(management_timing=self._management_timing.copy(),session_id=self._policy_session_id, pid=os.getpid(), running=running,
            controller_hz=self.control_rate_hz, frozen=self._frozen,
            gravity_ready=self.joint_controller.load_support_ready,
            control_health=self._health_error(), recording=bool(getattr(self, 'recorder', None) and self.recorder.recording),
            updated_mono_ns=time.monotonic_ns(), control_path=str(self._policy_control_path),
            last_command_id=self._policy_seen_control, camera_sources=self.camera_specs, hardware_verified=False,
            stationary=bool(self._vel_meas is not None and np.max(abs(self._vel_meas)) < .05),
            motors_enabled=bool(getattr(self, '_started', False)),
            home={**getattr(self, '_home_result', {}), 'phase': self._home_phase,
                  'error': self._home_error, 'returning': self._returning},
            task=dict(id=self._task_id, duration_s=self._task_duration, elapsed_s=elapsed,
                      ended=self._task_end_ns is not None, reason=self._task_reason),
            recording_dir=str(getattr(recorder, 'out_dir', '')),
            recording_current_path=getattr(recorder, 'current_path', None),
            recording_error=getattr(recorder, 'error', None),
            recording_last_result=({k: result.get(k) for k in self._recording_result_fields()} if result else None))
        atomic_json(self._policy_status_path, status)

    def _orderly_interrupt(self, signum, frame):
        # Interrupting Thread.join can mark a still-unloading thread as dead.
        # Request normal worker shutdown instead, preserving one serial owner.
        if getattr(self, '_owned_worker_threads', []):
            self._stop_event.set()
        else:
            raise KeyboardInterrupt()

    def run(self):
        from .control_runtime import ControlRuntime
        with ControlRuntime() as runtime:
            self._control_runtime = runtime
            return self._run_managed()

    def _run_managed(self):
        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGINT, self._orderly_interrupt)
        try:
            super().run()
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
            # Inherited startup failures occur before owned workers exist.
            self.policy_session.close()
            # Startup rejection precedes the original worker-owned shutdown.
            # Close only this controller's cameras, including partial startup.
            if not getattr(self, '_started', False) and not any(t.is_alive() for t in getattr(self, '_owned_worker_threads', [])):
                for cam in getattr(self, 'camera_interfaces', []):
                    proc = getattr(cam, '_proc', None)
                    if getattr(cam, '_reader', None) is not None or proc is not None and proc.is_alive():
                        cam.stop()
            if hasattr(self, 'joint_controller'):
                self._write_policy_status(running=False)
