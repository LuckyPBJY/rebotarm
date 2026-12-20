"""RECAP-only Pico arbitration and episode lifecycle on the existing controller."""
from contextlib import nullcontext
from queue import Empty
import time
import threading
import numpy as np

from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController, CompletedArmInput
from rebot_b601_teleop.formal_teleop import FormalTeleopController
from rebot_b601_teleop.image_layout import camera_names
from rebot_b601_teleop.binary_gripper import closed_from_travel
from .controller import InferenceController
from .intervention import Intervention, HumanInput
from .recap_recording import RecapAsyncRecorder
from .recording_admission import ReceiveCameraHealth, camera_admission, ADMISSION_WAIT_NS
from .gripper_handoff import GripperTakeover


class RecapInferenceController(InferenceController):
    def __init__(self, *args, **kwargs):
        self.intervention = Intervention()
        self._gripper_takeover = GripperTakeover()
        self._recap_source = 2
        self._source_gripper_button = None
        self._source_human_input = None
        self._manual_motor_epoch = -1
        self._manual_ik_epoch = -1
        self._human_consuming = None
        self._recap_stop = None
        self._xr_poll_ns = 0
        self._xr_check_ns = 0
        self._recap_x_down = False
        self._pico_input_stage = ('idle', 0)
        self._pico_input_stale = None
        self._task_requested_ns = None
        self._manual_anchor = None
        self._manual_anchor_pending = False
        self._resume_requested = False
        self._record_admission = dict(id=None, phase='idle', error=None)
        self._record_admission_deadline_ns = None
        super().__init__(*args, **kwargs)

    def _xr_construction_context(self):
        # Only the hardware controller process creates the sole XR client.
        return nullcontext()

    def _init_recording(self, *, enabled, record_dir, task_text, robot, urdf_path,
                        control_rate_hz, camera_info=None, simulated=False,
                        shaper_info=None, controller_info=None, camera_trigger=None,
                        camera_expected=False, notes='', ee_frame=None, asynchronous=False):
        self.recorder = None
        self._rec_enabled = bool(enabled); self._rec_task_text = str(task_text)
        self._prev_b_button = self._prev_rclick = self._prev_y_button = False
        self._img_checked = False; self._camera_pair_health = None
        if enabled and camera_expected and len(camera_info or []) > 1:
            self._camera_pair_health = ReceiveCameraHealth([c['serial'] for c in camera_info])
            camera_trigger = next(s for s, role in camera_names(camera_info).items() if role == 'wrist_camera')
        if enabled:
            self.recorder = RecapAsyncRecorder(record_dir, robot=robot, urdf_path=urdf_path,
                ee_frame=ee_frame, control_rate_hz=control_rate_hz, camera_info=camera_info,
                simulated=simulated, camera_trigger=camera_trigger, camera_expected=camera_expected,
                structured_state=True, save_diagnostics=False, save_configuration=False, save_runtime_flags=False,
                wrist_driven=bool(camera_expected))

    def _handle_policy_command(self, command):
        name = command.get('command')
        if name == 'record':
            self._policy_record_commands.put(('record', command.get('id')))
            self._policy_seen_control = command.get('id', getattr(self, '_policy_seen_control', None))
            return
        if name == 'end_task':
            # A delayed headset event must never end a later round.
            if (command.get('task_id') != self._task_id or self._task_requested_ns is None
                    or self._task_end_ns is not None):
                return
            self._finish_task('pico_x')
            super()._handle_policy_command(dict(command, command='hold'))
            return
        if name == 'toggle_human':
            if self._task_start_ns is None or self._task_end_ns is not None:
                return
            error = self._health_error()
            if error: raise RuntimeError(error)
            anchor = self._action_reference()
            change = self.intervention.toggle()
            if change is None: return
            mode, _ = change
            self._resume_requested = mode == 'resuming'
            if mode == 'human':
                self._manual_anchor = anchor
                self._manual_anchor_pending = True
            self.policy_session.hold('human_handoff')
            return
        if name == 'save':
            if type(command.get('task_success')) is not bool:
                raise ValueError('RECAP save requires an explicit human success label')
            self._policy_record_commands.put(('label', command['task_success']))
            self._policy_seen_control = command.get('id', getattr(self, '_policy_seen_control', None))
            return
        super()._handle_policy_command(command)
        if name == 'start':
            self._task_requested_ns = time.monotonic_ns()
            self.intervention.start()
        elif name in ('hold', 'home', 'exit', '_fault'): self.intervention.stop()

    def _finish_task(self, reason):
        if (self._task_start_ns is None and self._task_end_ns is None
                and self._task_requested_ns is not None):
            self._task_start_ns = self._task_requested_ns
        was_running = self._task_start_ns is not None and self._task_end_ns is None
        super()._finish_task(reason)
        if was_running:
            self._resume_requested = False
            self.intervention.stop()
            self._recap_stop = (self._task_end_ns, reason, reason.startswith('fault') or reason in ('supervisor_exited', 'shutdown'))

    def _task_tick(self):
        mode, _, _ = self.intervention.snapshot()
        if self._resume_requested and mode == 'resuming':
            closing = self.policy_session._bootstrap
            if closing is None or closing.done():
                self.policy_session.start()
                with self.intervention.lock:
                    self.intervention.model_generation = self.policy_session.generation
                self._resume_requested = False
        super()._task_tick()

    def _action_reference(self):
        mode, epoch, _ = self.intervention.snapshot()
        if mode == 'human' and self._manual_anchor_pending and self._manual_anchor is not None:
            return self._manual_anchor.copy()
        return super()._action_reference()

    def _pre_ik_update(self):
        # Button arbitration belongs to the policy clock; never let an IK
        # callback change motor freeze/home state concurrently.
        pass

    def _poll_return_button(self):
        pass

    def _sample_xr_health(self):
        super()._sample_xr_health()
        self._xr_buttons = dict(B=False, Y=False, right_axis_click=False)
        self._xr_a_val = 0.

    def _poll_auxiliary_input(self):
        # The inherited manager owns images/files/status, never Pico or IK.
        pass

    def _ik_thread(self, stop_event):
        worker = threading.Thread(target=self._pico_input_loop, args=(stop_event,),
                                  name='recap-pico-input', daemon=True)
        self._pico_input_worker = worker
        if not hasattr(self, '_owned_worker_threads'): self._owned_worker_threads = []
        worker.start()
        self._owned_worker_threads.append(worker)
        try:
            super()._ik_thread(stop_event)
        finally:
            stop_event.set()
            worker.join(20.)
            if worker.is_alive(): raise RuntimeError('Pico input worker did not finish shutdown')

    def _pico_input_loop(self, stop_event):
        # One SDK/IK producer; manager I/O must not consume its 100 ms budget.
        while not stop_event.is_set():
            try:
                self._poll_pico_input()
            except Exception as error:
                self._policy_commands.put(dict(command='_fault', reason=str(error)))
            stop_event.wait(.005)

    def _pico_input_status(self):
        now = time.monotonic_ns()
        mode, epoch, sample = self.intervention.snapshot()
        stage, started = getattr(self, '_pico_input_stage', ('not_started', 0))
        worker = getattr(self, '_pico_input_worker', None)
        return dict(updated_mono_ns=now, worker_alive=bool(worker and worker.is_alive()),
            stage=stage, stage_age_ms=(now-started)/1e6 if started else None,
            mode=mode, epoch=epoch,
            sample_age_ms=(now-sample.stamp_ns)/1e6 if sample is not None else None)

    def _poll_pico_input(self):
        now = time.monotonic_ns()
        if now-self._xr_poll_ns < 20_000_000: return
        self._xr_poll_ns = now
        mode, epoch, _ = self.intervention.snapshot()
        self._pico_input_stage = ('buttons', now)
        try:
            pressed = bool(self.xr_client.get_button_state_by_name('A'))
            toggle = self.intervention.button(pressed)
            x = bool(self.xr_client.get_button_state_by_name('X'))
            end_pressed = x and not self._recap_x_down
            self._recap_x_down = x
            if end_pressed and self._task_end_ns is None:
                if self._task_requested_ns is not None:
                    self._policy_commands.put(dict(command='end_task', task_id=self._task_id))
                else:
                    self._policy_commands.put(dict(command='hold'))
                return  # Ending wins over takeover or a new human IK sample.
            if toggle:
                self._policy_commands.put(dict(command='toggle_human'))
            if mode != 'human': return
            if now-self._xr_check_ns > 200_000_000:
                self._xr_check_ns = now
                self._pico_input_stage = ('peer_check', time.monotonic_ns())
                if not self._pc_service_has_peer(): raise RuntimeError('Pico disconnected during intervention')
            if self._manual_ik_epoch != epoch:
                for field in ('ref_ee_xyz', 'ref_ee_quat', 'ref_controller_xyz', 'ref_controller_quat'):
                    getattr(self, field)['right_arm'] = None
                self._completed_arm_input = (False, None)
                self._completed_cartesian_goal = None
            self._pico_input_stage = ('ik', time.monotonic_ns())
            self._update_ik()
            self._manual_ik_epoch = epoch
            sample = self._completed_arm_input
            grip_config = self.manipulator_config['right_arm']['gripper_config']
            self._pico_input_stage = ('gripper', time.monotonic_ns())
            trigger = float(self.xr_client.get_key_value_by_name(grip_config['gripper_trigger']))
            if not np.isfinite(trigger): raise ValueError('Invalid Pico gripper trigger')
            accepted = self.intervention.publish(HumanInput(epoch, time.monotonic_ns(), sample.active,
                sample.target, int(trigger >= .5), sample.goal))
            if accepted and sample.active: self._manual_anchor_pending = False
        except Exception as error:
            if mode == 'human': self._policy_commands.put(dict(command='_fault', reason=str(error)))
        finally:
            self._pico_input_stage = ('idle', time.monotonic_ns())

    def _command_target_input(self):
        if self._human_consuming is not None and not self._policy_home_active:
            sample = self._human_consuming
            takeover = self._gripper_takeover
            if takeover.epoch != sample.epoch:
                retained = closed_from_travel(self._current_gripper_travel(), C.GRIPPER_TRAVEL_M)
                takeover.begin(sample.epoch, retained)
            self.set_gripper_binary(takeover.adopt(sample.epoch, sample.gripper))
            self._command_input_snapshot = CompletedArmInput(sample.active, sample.joints, sample.goal,
                sample.stamp_ns, getattr(self, '_feedback_sequence', -1))
            return bool(sample.active), sample.joints.copy()
        return super()._command_target_input()

    def _human_action_source(self, sample):
        # Annotation only: keep support/control/gripper adoption unchanged.
        # Reusing one immutable input must not lose its trigger-release label.
        previous = self._source_human_input
        if previous is not None and previous[0] is sample:
            return previous[1]
        released = self._source_gripper_button == (sample.epoch, 1) and sample.gripper == 0
        source = 1 if sample.active or sample.gripper or released else 3
        self._source_gripper_button = (sample.epoch, sample.gripper)
        self._source_human_input = (sample, source)
        return source

    def _send_command(self):
        self._human_consuming = None
        mode, epoch, sample = self.intervention.snapshot()
        if mode == 'resuming':
            target = self.policy_mailbox.snapshot()
            if target.action is not None and target.generation == self.intervention.model_generation:
                self.intervention.accept_model(target.generation)
                mode = 'model'
        if mode in ('human', 'resuming') and not self._policy_home_active:
            error = self._health_error()
            if mode == 'human' and sample is not None and time.monotonic_ns()-sample.stamp_ns > 100_000_000:
                error = 'Pico action producer is stale'
                self._pico_input_stale = self._pico_input_status()
            if error:
                self._frozen = True; self._recap_source = 2
                self._policy_last_error = error
            elif mode == 'human' and sample is not None:
                if self._manual_motor_epoch != epoch:
                    self._manual_motor_epoch = epoch; self._frozen = False
                self._human_consuming = sample
                self._recap_source = self._human_action_source(sample)
            else:
                self._frozen = True; self._recap_source = 3
            self._policy_active = False
            self._tracking_motion_requested = bool(self._human_consuming and self._human_consuming.active)
            # Same V5 control path; bypass only the model-mailbox selection.
            FormalTeleopController._send_command(self)
        else:
            self._recap_source = 0 if mode == 'model' else 2
            super()._send_command()
            if self._health_error() or (self._frozen and self.policy_session.phase == 'fault'):
                self._recap_source = 2

    def _recording_tick(self, *, action, **kwargs):
        # Called synchronously by the motor owner after consuming the target.
        source = int(self._recap_source)
        if self._health_error() or (source == 0 and not self._policy_active): source = 2
        action = dict(action, source=source)
        return super()._recording_tick(action=action, **kwargs)

    def _apply_record_buttons(self):
        recorder = self.recorder
        if recorder is None: return
        if self._recap_stop is not None:
            stamp, reason, aborted = self._recap_stop
            recorder.stop_data(stamp, reason, aborted=aborted)
            self._recap_stop = None
        while True:
            try: command = self._policy_record_commands.get_nowait()
            except Empty: break
            if command == 'record' or isinstance(command, tuple) and command[0] == 'record':
                self._record_admission = dict(id=command[1] if isinstance(command, tuple) else None,
                                              phase='waiting', error=None)
                self._record_admission_deadline_ns = time.monotonic_ns()+ADMISSION_WAIT_NS
            elif isinstance(command, tuple) and command[0] == 'label':
                try: recorder.label(command[1])
                except (ValueError, RuntimeError) as error: recorder.error = str(error)
            elif command == 'skip_recording':
                if getattr(self, '_record_admission_deadline_ns', None) is not None:
                    self._record_admission.update(phase='skipped', error='Recording admission cancelled')
                    self._record_admission_deadline_ns = None
                recorder.skip_episode('本轮录制失败，保留临时文件并继续后续任务')
            elif command == 'discard': recorder.discard_episode()
        self._try_record_admission()

    def _recording_ready(self):
        if not self.enable_camera:
            self._record_camera_status = dict(ready=True, reasons=[], freshness_clock='host_receive')
            return True
        cameras = self.camera_interfaces or ([self.camera_interface] if self.camera_interface else [])
        self._record_camera_status = camera_admission(cameras, self.camera_specs,
            getattr(self, '_camera_pair_health', None), time.monotonic_ns())
        return self._record_camera_status['ready']

    def _try_record_admission(self):
        deadline = getattr(self, '_record_admission_deadline_ns', None)
        if deadline is None:return
        recorder = self.recorder
        # Poll only the writer status; do not clear disk/backlog/process errors.
        recording = recorder.recording
        error = recorder.error
        if not error and recording:error = 'A previous capture is still recording'
        if not error and self._recording_ready():
            try:
                index = recorder.start_episode(self._rec_task_text)
                if index is None:raise RuntimeError(recorder.error or 'Writer did not accept recording')
            except (ValueError, RuntimeError) as failure:error = str(failure)
            else:
                self._record_admission.update(phase='recording', error=None)
                self._record_admission_deadline_ns = None
                return
        if not error and time.monotonic_ns() < deadline:return
        if not error:
            reasons = getattr(self, '_record_camera_status', {}).get('reasons', [])
            error = 'Cameras are not ready for RECAP recording'+(': '+', '.join(reasons) if reasons else '')
        self._record_admission.update(phase='failed', error=error)
        self._record_admission_deadline_ns = None

    def _augment_policy_status(self, status):
        mode, epoch, _ = self.intervention.snapshot()
        status['pico_input'] = dict(self._pico_input_status(), last_stale=getattr(self, '_pico_input_stale', None))
        status.update(recap_enabled=True, control_source=mode, intervention_epoch=epoch,
                      action_source=self._recap_source, had_intervention=self.intervention.had_intervention)
        if hasattr(self, '_gripper_takeover'):
            status['gripper_takeover'] = dict(self._gripper_takeover.status(),
                active=mode == 'human' and self._gripper_takeover.epoch == epoch)
        admission = getattr(self, '_record_admission', {})
        status.update(recording_request_id=admission.get('id'), recording_request_error=admission.get('error'),
                      recording_admission=dict(admission, cameras=getattr(self, '_record_camera_status', None)))
        if self._task_start_ns is not None and self._task_end_ns is None and mode in ('human', 'resuming'):
            if status['phase'] != 'fault': status['phase'] = 'running'

    def _recording_result_fields(self):
        return ('episode_index', 'success', 'path', 'pending_label', 'task_success', 'aborted',
                'termination_reason', 'skipped', 'error', 'quality')

    def _close_recording(self):
        if self.recorder is not None:
            if self.recorder.recording:
                self.recorder.stop_data(self._task_end_ns or time.monotonic_ns(),
                    self._task_reason or 'shutdown', aborted=True)
            self.recorder.close()
            self.recorder = None
