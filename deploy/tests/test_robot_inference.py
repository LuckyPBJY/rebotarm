"""Offline tests: fake network and fake SDK, including the actual pinned controller."""
import contextlib
import io
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent/'xr_teleop/rebot_b601_teleop'
sys.path.insert(0, str(PACKAGE/'scripts'))
from launch_current_recording import load_verified_manifest
BASELINE = load_verified_manifest()
os.environ['MOTORBRIDGE_LIB'] = BASELINE['sdk_library']
sys.path[:0] = [BASELINE['deps_dir'], str(PACKAGE), str(ROOT), str(ROOT/'scripts'),
               str(ROOT/'code/openpi/packages/openpi-client/src'), str(ROOT/'var/client_deps')]

import numpy as np
from robot_inference.bridge import (ActionCodec, ActionMailbox, ObservationStore,
                                   ObservationUnavailable, RTCSession, ScheduledPolicy)
from robot_inference.mode import validate_metadata, resolve_method
from robot_inference.ordinary import OrdinaryActionQueue
from robot_inference.preflight import implementation_fingerprint, require_report, report_path


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000
    def __call__(self):
        return self.ns


class FakeTransport:
    metadata = dict(profile='rtc', checkpoint_step=67500, action_dim=7, action_horizon=50,
                    control_hz=30, action_space='absolute_joint_positions',
                    state_key='obs/joints/qpos',
                    camera_keys=['obs/images/base_camera', 'obs/images/wrist_camera'],
                    execution=dict(rtc_enabled=True, rtc_method='trained'),
                    rtc=dict(mode='trained', max_delay=10))
    def __init__(self, latency=0):
        self.requests = []
        self.aborted = False
        self.latency = latency
    def infer(self, obs):
        if self.latency:
            time.sleep(self.latency)
        self.requests.append(obs)
        actions = np.zeros((50, 7), np.float32)
        actions[:, 0] = np.linspace(0, .15, 50)
        actions[:, 6] = .8
        if 'rtc' in obs:
            d = obs['rtc']['delay']
            actions[:d] = obs['rtc']['prefix']
        return {'actions': actions}
    def abort(self):
        self.aborted = True


class FakeBaselineTransport(FakeTransport):
    metadata = {**{k: v for k, v in FakeTransport.metadata.items() if k != 'rtc'},
                'profile': 'baseline', 'checkpoint_step': 130000,
                'execution': dict(rtc_enabled=False, rtc_method='none')}

    def infer(self, observation):
        if 'rtc' in observation:
            raise AssertionError('Baseline received RTC conditioning')
        return super().infer(observation)


class FakeGuidedTransport(FakeTransport):
    metadata = {**FakeBaselineTransport.metadata, 'rtc': dict(mode='inference', max_delay=24),
                'execution': dict(rtc_enabled=True, rtc_method='inference')}


class FakeTrainedOrdinaryTransport(FakeBaselineTransport):
    metadata = {**FakeTransport.metadata, 'execution': dict(rtc_enabled=False, rtc_method='none')}
    metadata.pop('rtc')


class FakeGuidedTrainedTransport(FakeGuidedTransport):
    metadata = {**FakeGuidedTransport.metadata, 'profile': 'rtc', 'checkpoint_step': 67500}


class BridgeTests(unittest.TestCase):
    rtc_enabled = True
    model_name = 'rtc'
    rtc_method = 'auto'
    transport_type = FakeTransport
    def setUp(self):
        self.clock = Clock()
        self.store = ObservationStore('fruit', decoder=lambda raw: np.full((2, 3, 3), raw[0], np.uint8))
        self.box = ActionMailbox()
        self.box.health_error = ''
        self.codec = ActionCodec([-1]*6, [1]*6)
    def observation(self, step=0):
        self.store.state([0, 0, 0, 0, 0, 0, 1], self.clock.ns-1_000_000, step, step+1)
        self.store.image('base_camera', b'\x21', self.clock.ns-3_000_000)
        self.store.image('wrist_camera', b'\x42', self.clock.ns-2_000_000)

    def test_nearest_pair_binary_state_and_true_step(self):
        self.observation(4)
        obs = self.store.observe(4, self.clock.ns)
        self.assertEqual(obs.controller_step, 4)
        self.assertEqual(obs.payload['obs/joints/qpos'][6], 1)
        self.assertEqual(obs.payload['obs/images/base_camera'][0, 0, 0], 0x21)
        self.assertEqual(obs.payload['obs/images/wrist_camera'][0, 0, 0], 0x42)
        with self.assertRaises(ObservationUnavailable):
            self.store.observe(5, self.clock.ns)  # Do not relabel a stale observation.
        with self.assertRaises(ObservationUnavailable):
            self.store.observe(4, self.clock.ns+600_000_000)

    def test_bounding_and_gripper_before_rtc_prefix(self):
        raw = np.zeros((50, 7), np.float32)
        raw[:, 0] = 3
        raw[:, 6] = np.tile([-.3, .49, .5, 1.3, .1], 10)
        result = self.codec.convert(raw)
        np.testing.assert_array_equal(result[:, 0], 1)
        np.testing.assert_array_equal(result[:5, 6], [0, 0, 1, 1, 0])
        transport = FakeTransport()
        scheduled = ScheduledPolicy(transport, self.codec)
        prefix = result[:3]
        out = scheduled.infer({'rtc': {'delay': 3, 'prefix': prefix}})
        np.testing.assert_array_equal(out['actions'][:3], prefix)
        raw[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.codec.convert(raw)

    def test_start_requires_newly_acquired_state(self):
        self.observation()
        session = RTCSession(self.store, self.box, self.transport_type, self.codec,
                             clock_ns=self.clock, rtc=self.rtc_enabled, model=self.model_name, method=self.rtc_method)
        try:
            session.start();session.tick()
            self.assertEqual(session.phase, 'observing')
            self.assertIsNone(session._bootstrap)
        finally:
            session.close()

    def test_real_jpeg_is_decoded_as_rgb(self):
        import cv2
        bgr = np.zeros((16, 16, 3), np.uint8)
        bgr[:, :, 2] = 255
        ok, jpeg = cv2.imencode('.jpg', bgr)
        self.assertTrue(ok)
        rgb = ObservationStore.decode_rgb(jpeg.tobytes())
        self.assertGreater(rgb[0, 0, 0], 250)
        self.assertLess(rgb[0, 0, 2], 5)

    def boot(self, transport=None):
        transport = transport or self.transport_type()
        session = RTCSession(self.store, self.box, lambda: transport, self.codec,
                             clock_ns=self.clock, rtc=self.rtc_enabled, model=self.model_name, method=self.rtc_method)
        self.observation()
        session.start();self.observation();session.tick()
        session._bootstrap.result(timeout=3)
        session.tick()
        self.assertEqual(session.phase, 'running', session.error)
        return session, transport

    def test_30hz_producer_and_50hz_consumer(self):
        session, transport = self.boot()
        try:
            origin = self.clock.ns
            seen = []
            for index in range(1, 801):  # 4 seconds,5ms polling; actual consumption every20ms.
                self.clock.ns = origin+index*5_000_000
                self.observation(self.box.step)
                if index % 4 == 0:
                    with self.box.lock:
                        self.box.consumed = self.box.target.sequence
                    seen.append(self.box.target.sequence)
                session.tick()
                time.sleep(.0001)  # Let the fake asynchronous inference worker run.
            self.assertEqual(session.phase, 'running', session.error)
            self.assertTrue(119 <= session.actions_published <= 121, session.status())
            self.assertEqual(any('rtc' in request for request in transport.requests), self.rtc_enabled)
            self.assertEqual(session.status()['rtc_enabled'], self.rtc_enabled)
            self.assertEqual(session.status()['policy'], self.model_name)
            self.assertEqual(len(seen), 200)
        finally:
            session.close()

    def test_controller_miss_cannot_silently_drop_an_action(self):
        session, _ = self.boot()
        try:
            self.clock.ns += 34_000_000
            self.observation(self.box.step)
            session.tick()
            self.assertEqual(session.phase, 'fault')
            self.assertIn('did not consume', session.error)
            self.assertIsNone(self.box.snapshot().action)
        finally:
            session.close()

    def test_missed_tick_holds_instead_of_burst(self):
        session, _ = self.boot()
        try:
            self.box.consumed = self.box.target.sequence
            self.clock.ns += 100_000_000
            self.observation(self.box.step)
            session.tick()
            self.assertEqual(session.phase, 'fault')
            self.assertIn('no catch-up burst', session.error)
        finally:
            session.close()

    def test_stale_camera_or_feedback_fault_holds(self):
        session, _ = self.boot()
        try:
            self.box.health_error = 'Feedback incomplete'
            session.tick()
            self.assertEqual(session.phase, 'fault')
            self.assertIsNone(self.box.snapshot().action)
        finally:
            session.close()

    def test_camera_failure_stops_even_with_a_full_queue(self):
        session, _ = self.boot()
        try:
            initial = self.clock.ns
            for index in range(1, 130):
                self.clock.ns = initial+index*5_000_000
                self.store.state([0, 0, 0, 0, 0, 0, 1], self.clock.ns, self.box.step, index)
                self.box.consumed = self.box.target.sequence
                session.tick()
                if session.phase == 'fault':
                    break
            self.assertEqual(session.phase, 'fault')
            self.assertIn('Camera', session.error)
            self.assertIsNone(self.box.snapshot().action)
            self.assertEqual(session.last_fault['details']['code'], 'camera_stale')
            self.assertIn(session.last_fault['details']['camera'], ('base_camera','wrist_camera'))
        finally:
            session.close()
        self.assertIsNotNone(session.status()['last_fault'])

    def test_late_result_preserves_committed_queue(self):
        from openpi_client.rtc import ActionQueue
        queue = ActionQueue(50, 7, 10)
        actions = np.zeros((50, 7), np.float32)
        queue.bootstrap(actions)
        token = queue.request(0, 3)
        for _ in range(4):
            queue.pop()
        self.assertFalse(queue.merge(token, actions))
        self.assertEqual(queue.remaining, 46)


class CameraClockTests(unittest.TestCase):
    def store(self, now):
        store = ObservationStore('fruit', decoder=lambda jpeg:np.full((2,3,3),jpeg[0],np.uint8))
        store.state([0]*7,now,0,1)
        return store

    def test_camera_global_clock_future_and_rollback_do_not_change_receive_clock(self):
        from types import SimpleNamespace
        from robot_inference.controller import InferenceController
        now = 10_000_000_000
        store = self.store(now)
        controller = object.__new__(InferenceController)
        controller.policy_observations = store
        controller.camera_specs = [dict(mount='base'),dict(mount='wrist')]
        frames = [dict(jpeg=b'\x21',host_rx_mono_ns=now-2_000_000,t_image_mono_ns=now+2_000_000_000,frame_number=1),
                  dict(jpeg=b'\x42',host_rx_mono_ns=now-1_000_000,t_image_mono_ns=now+2_000_000_000,frame_number=1)]
        controller.camera_interfaces = [SimpleNamespace(serial=str(i),get_compressed_frames=lambda i=i:{str(i):frames[i]}) for i in range(2)]
        # Reproduce the previous selection of a camera-clock timestamp.
        legacy = self.store(now)
        for role,frame in zip(('base_camera','wrist_camera'),frames):legacy.image(role,frame['jpeg'],frame['t_image_mono_ns'])
        with self.assertRaises(ObservationUnavailable) as failed:legacy.observe(0,now)
        self.assertEqual(failed.exception.details['code'],'camera_future')
        controller._capture_policy_images()
        self.assertEqual(store.observe(0,now).wrist_ns,now-1_000_000)
        self.assertLess(store.status(now)['wrist_camera']['capture_age_ms'],0)
        # Camera clock jumps backwards; new host receives must keep advancing.
        now += 33_000_000
        for frame in frames:
            frame.update(host_rx_mono_ns=now-1_000_000,t_image_mono_ns=now-5_000_000_000,frame_number=2,jpeg=b'\x65')
        store.state([0]*7,now,0,2);controller._capture_policy_images()
        observation = store.observe(0,now)
        self.assertEqual(observation.payload['obs/images/wrist_camera'][0,0,0],0x65)
        self.assertEqual(store.status(now)['wrist_camera']['received'],2)

    def test_stopped_camera_is_identified_without_relaxing_staleness(self):
        now=10_000_000_000;store=self.store(now)
        store.image('base_camera',b'\x01',now-600_000_000,frame_number=7)
        store.image('wrist_camera',b'\x02',now-1_000_000,frame_number=99)
        with self.assertRaises(ObservationUnavailable) as error:store.observe(0,now)
        self.assertEqual(error.exception.details['camera'],'base_camera')
        self.assertEqual(error.exception.details['code'],'camera_stale')
        self.assertEqual(error.exception.details['frame_number'],7)
        self.assertEqual(error.exception.details['maximum_age_ms'],500)

    def test_future_host_timestamp_is_still_rejected(self):
        now=10_000_000_000;store=self.store(now)
        for role in ('base_camera','wrist_camera'):store.image(role,b'\x01',now+30_000_000)
        with self.assertRaises(ObservationUnavailable) as error:store.observe(0,now)
        self.assertEqual(error.exception.details['code'],'camera_future')


class AsyncObservationTests(unittest.TestCase):
    def test_encoded_snapshot_never_decodes_on_scheduler_or_relabels_state(self):
        import copy,threading
        calls=[];now=time.monotonic_ns()
        def decode(jpeg):calls.append(threading.current_thread().name);return np.zeros((2,3,3),np.uint8)
        store=ObservationStore('fruit',decoder=decode)
        store.state([0]*7,now,4,7)
        for role in ('base_camera','wrist_camera'):store.image(role,b'jpeg',now)
        raw=store.observe(4,now,decode=False)
        self.assertFalse(calls)
        self.assertEqual(raw.controller_step,4)
        snapshot=raw.payload['_encoded_observation']
        self.assertIs(copy.deepcopy(raw.payload)['_encoded_observation'],snapshot)
        store.state([1,0,0,0,0,0,1],now+1,5,8)
        transport=FakeTransport();policy=ScheduledPolicy(transport,ActionCodec([-1]*6,[1]*6),decoder=decode)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='image-rpc') as pool:pool.submit(policy.infer,raw.payload).result()
        self.assertTrue(all(name.startswith('image-rpc') for name in calls))
        self.assertNotIn('_encoded_observation',transport.requests[0])
        self.assertEqual(transport.requests[0]['obs/joints/qpos'][0],0)
        self.assertEqual(transport.requests[0]['obs/joints/qpos'][6],0)

    def test_slow_replan_decode_does_not_block_30hz_publication(self):
        import threading
        entered=threading.Event();calls=[]
        def decode(jpeg):
            calls.append(threading.current_thread().name)
            if threading.current_thread().name.startswith('rtc'):
                entered.set();time.sleep(.06)
            return np.zeros((2,3,3),np.uint8)
        store=ObservationStore('fruit',decoder=decode);box=ActionMailbox();box.health_error=''
        transport=FakeTransport()
        session=RTCSession(store,box,lambda:transport,ActionCodec([-1]*6,[1]*6),delay=10)
        def feedback():
            now=time.monotonic_ns();store.state([0]*7,now,box.step,box.step+1)
            for role in ('base_camera','wrist_camera'):store.image(role,b'jpeg',now)
            box.consumed=box.target.sequence
        try:
            session.start();deadline=time.monotonic()+2.1;count_at_decode=None
            while time.monotonic()<deadline:
                feedback();session.tick()
                self.assertNotEqual(session.phase,'fault',session.error)
                if entered.is_set() and count_at_decode is None:count_at_decode=session.actions_published
                time.sleep(.003)
            self.assertIsNotNone(count_at_decode)
            self.assertGreater(session.actions_published,count_at_decode+10)
            self.assertTrue(all(name!=threading.current_thread().name for name in calls))
            self.assertTrue(all('obs/images/base_camera' in request for request in transport.requests))
        finally:session.close()

    def test_default_image_runtime_limits_opencv_and_spawn_children(self):
        import cv2
        from robot_inference.bridge import configure_image_runtime
        configure_image_runtime()
        self.assertEqual(cv2.getNumThreads(),1)
        self.assertEqual(os.environ['OPENCV_FOR_THREADS_NUM'],'1')

    def test_bootstrap_warmup_does_not_publish_and_then_takes_fresh_state(self):
        clock=Clock();store=ObservationStore('fruit',decoder=lambda raw:np.zeros((2,3,3),np.uint8))
        box=ActionMailbox();box.health_error=''
        def acquire(value):
            store.state([value,0,0,0,0,0,0],clock.ns,0,1)
            for role in ('base_camera','wrist_camera'):store.image(role,b'jpeg',clock.ns)
        class PrimingTransport(FakeTransport):
            def infer(self,obs):
                result=super().infer(obs)
                self.assert_not_published=box.snapshot().action is None
                if len(self.requests)==5:
                    clock.ns+=2_000_000;acquire(.25)
                return result
        transport=PrimingTransport();session=RTCSession(store,box,lambda:transport,
            ActionCodec([-1]*6,[1]*6),clock_ns=clock)
        try:
            session.start();acquire(0);session.tick();session._bootstrap.result(timeout=3)
            self.assertTrue(transport.assert_not_published)
            self.assertAlmostEqual(transport.requests[-1]['obs/joints/qpos'][0],.25)
            self.assertEqual(len(session.bootstrap_warmup_ms),4)
            self.assertIsNone(box.snapshot().action)
        finally:session.close()


class CoverageTests(unittest.TestCase):
    def test_maximum_is_covered_even_when_p95_would_choose_less(self):
        from robot_inference.mode import measured_coverage_steps
        self.assertEqual(measured_coverage_steps(250,310,'trained'),10)
        self.assertEqual(measured_coverage_steps(390,450,'inference'),14)

    def test_training_budget_and_p95_margin_remain_enforced(self):
        from robot_inference.mode import measured_coverage_steps
        for p95,maximum in ((280,340),(310,315)):
            with self.assertRaises(RuntimeError):measured_coverage_steps(p95,maximum,'trained')

class OrdinaryBridgeTests(BridgeTests):
    rtc_enabled = False
    model_name = 'baseline'
    transport_type = FakeBaselineTransport


class GuidedBridgeTests(BridgeTests):
    model_name = 'baseline'
    transport_type = FakeGuidedTransport


class TrainedOrdinaryBridgeTests(BridgeTests):
    rtc_enabled = False
    transport_type = FakeTrainedOrdinaryTransport


class GuidedTrainedBridgeTests(BridgeTests):
    rtc_method = 'inference'
    transport_type = FakeGuidedTrainedTransport


class OrdinaryQueueTests(unittest.TestCase):
    def test_delayed_response_skips_elapsed_rows_and_replaces_future(self):
        queue = OrdinaryActionQueue()
        queue.bootstrap(np.zeros((50, 7), np.float32))
        for _ in range(2):queue.pop()
        request = queue.request(2)
        for _ in range(4):queue.pop()
        prediction = np.repeat(np.arange(100, 150, dtype=np.float32)[:, None], 7, axis=1)
        self.assertTrue(queue.merge(request, prediction))
        self.assertEqual(queue.remaining, 46)
        np.testing.assert_array_equal(queue.pop(), [104]*7)
        self.assertFalse(queue.merge(request, prediction))

    def test_ordinary_reply_can_arrive_after_ten_steps(self):
        queue = OrdinaryActionQueue()
        actions = np.zeros((50, 7), np.float32)
        queue.bootstrap(actions)
        request = queue.request(0)
        for _ in range(11):queue.pop()
        self.assertTrue(queue.merge(request, actions))
        self.assertEqual(queue.remaining, 39)

    def test_stale_generation_and_expired_horizon_are_rejected(self):
        queue = OrdinaryActionQueue()
        actions = np.zeros((50, 7), np.float32)
        queue.bootstrap(actions)
        request = queue.request(0)
        queue.reset();queue.bootstrap(actions)
        self.assertFalse(queue.merge(request, actions))
        request = queue.request(0)
        for _ in range(50):queue.pop()
        self.assertFalse(queue.merge(request, actions))
        with self.assertRaises(RuntimeError):queue.pop()
        with self.assertRaises(ValueError):queue.request(0)

    def test_model_and_mode_must_match(self):
        validate_metadata(FakeTransport.metadata, True)
        validate_metadata(FakeBaselineTransport.metadata, False, 'baseline')
        validate_metadata(FakeGuidedTransport.metadata, True, 'baseline')
        validate_metadata(FakeTrainedOrdinaryTransport.metadata, False, 'rtc')
        with self.assertRaises(ValueError):validate_metadata(FakeTransport.metadata, False, 'rtc')
        with self.assertRaises(ValueError):validate_metadata(FakeBaselineTransport.metadata, True)
        with self.assertRaises(ValueError):resolve_method('baseline', True, 'trained')

    def test_cli_defaults_to_rtc_and_switches_to_baseline(self):
        for flags, expected, method in (([], 'rtc_67500', 'trained'), (['--rtc'], 'rtc_67500', 'trained'),
                (['--no-rtc'], 'rtc_67500', 'none'),
                (['--model', 'baseline', '--rtc'], 'baseline_130000', 'inference'),
                (['--model', 'baseline', '--no-rtc'], 'baseline_130000', 'none')):
            result = subprocess.run([sys.executable, str(ROOT/'scripts/robot.py'), 'run', *flags],
                                    capture_output=True, text=True, check=True)
            plan = json.loads(result.stdout)
            self.assertEqual(plan['required_policy'], expected)
            self.assertFalse(plan['hardware_execution_requested'])
            self.assertEqual(plan['rtc_enabled'], method != 'none')
            self.assertEqual(plan['rtc_method'], method)

    def test_missing_or_stale_validation_cannot_open_hardware(self):
        import importlib.util
        module_spec = importlib.util.spec_from_file_location('robot_launch_test', ROOT/'scripts/robot.py')
        module = importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'var').mkdir()
            (root/'manifest.json').write_text((ROOT/'manifest.json').read_text())
            with self.assertRaises(ValueError):require_report(root, 'baseline', 'inference')
            p = report_path(root, 'baseline', 'inference')
            p.write_text(json.dumps(dict(passed=True, implementation_fingerprint='old',
                executed_policy='baseline', session=dict(rtc_method='inference', late_responses=0),
                control_deadlines_missed=0)))
            with patch('robot_inference.preflight.implementation_fingerprint', return_value='current'):
                with self.assertRaises(ValueError):require_report(root, 'baseline', 'inference')
            # Missing/failing validation exits BEFORE even re-executing the SDK interpreter.
            with patch.object(module, 'ROOT', root), patch.object(module, 'verified_baseline', return_value=BASELINE), \
                    patch.object(sys, 'argv', ['robot.py', 'run', '--execute-hardware']), \
                    patch.object(os, 'execve', side_effect=AssertionError('SDK must remain unopened')), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:module.main()
                self.assertEqual(error.exception.code, 2)


class ControllerParityTests(unittest.TestCase):
    """Replay the SAME target through the formal and inference control paths."""
    rtc_enabled = True
    def test_pinned_control_and_hold_are_identical_without_devices(self):
        from types import SimpleNamespace
        import tyro
        import teleop_real
        from robot_inference.baseline import controller_arguments
        from robot_inference.controller import InferenceController, without_xr_constructor
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        from rebot_b601_teleop.continuous_load_test import CompletedArmInput
        from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface
        from rebot_b601_teleop import config as C

        class FakeRobot:
            has_gripper = engage_gripper_motor = _connected = True
            last_arm_mit_command = last_gripper_mit_command = last_feedback_frame = None
            gripper_limits = (C.GRIPPER_COMMAND_MIN_RAD, C.GRIPPER_COMMAND_MAX_RAD)
            def __init__(self):
                self.q = np.r_[np.zeros(6), C.GRIPPER_OPEN_RAD]
                self.sent = []
                self.sent_gripper = []
            def read_state(self):
                return self.q.copy(), np.zeros(7), np.zeros(7)
            def read_temperatures(self):
                return np.zeros(7), np.zeros(7)
            def enable(self, **kwargs):
                pass
            def send_mit(self, pos, vel, kp, kd, tau, grip, **kwargs):
                self.sent.append(tuple(np.asarray(x).copy() for x in (pos, vel, kp, kd, tau)))
                self.sent_gripper.append(np.r_[grip, kwargs['gripper_gains']])
                return np.asarray(pos).copy()
            def close(self):
                pass

        def fake_setup(self):
            self.robot = FakeRobot()
            self._q_meas = self.robot.q[:6].copy()
            self._vel_meas = self._torq_meas = np.zeros(6)
            self._gripper_meas = self.robot.q[6:].copy()
            self._gripper_vel = self._gripper_torq = np.zeros(1)

        kwargs, values = controller_arguments(BASELINE, 'pick fruits and put them in the basket', '/tmp/unused.csv')
        captured = {}
        def capture(**options):
            captured.update(options)
            return SimpleNamespace(run=lambda: None)
        with patch.object(teleop_real, 'RebotB601DMHardwareController', capture):
            tyro.cli(teleop_real.main, args=values)
        captured.update(telemetry_path=None, enable_camera=False, enable_record=False, feedback_batch=False,
                        feedback_sdk_hash=None, feedback_total_timeout_ms=None)

        class FakeFormal(FormalTeleopController):
            _robot_setup = fake_setup
        class FakeInference(InferenceController):
            _robot_setup = fake_setup

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(RebotB601DMInterface, '__init__', side_effect=AssertionError('Physical SDK forbidden')), \
                patch('xrobotoolkit_sdk.init', side_effect=AssertionError('Pico forbidden')):
            with without_xr_constructor():
                formal = FakeFormal(**kwargs, **captured)
            inference = FakeInference(**kwargs, **captured, transport_factory=FakeTransport,
                control_path=Path(temp)/'control.json', status_path=Path(temp)/'status.json', session_id='test',
                rtc_enabled=self.rtc_enabled)
            try:
                formal.recorder = inference.recorder = None
                formal._start_hardware();inference._start_hardware()
                start = time.monotonic_ns()
                for index in range(350):
                    now = start+index*20_000_000
                    with patch('time.monotonic_ns', return_value=now):
                        formal._read_hardware_feedback();inference._read_hardware_feedback()
                        active = 250 <= index < 330
                        if active:
                            self.assertTrue(formal.joint_controller.load_support_ready)
                            self.assertTrue(inference.joint_controller.load_support_ready)
                            action = np.r_[.04*np.sin((index-250)/30), np.zeros(5), float(index % 20 < 10)].astype(np.float32)
                            formal._frozen = False
                            formal.active['right_arm'] = True
                            formal._tracking_motion_requested = True
                            formal.set_gripper_binary(int(action[6]))
                            pos, quat = formal._fk_ee_pose(action[:6], formal._current_gripper_travel())
                            formal._completed_arm_input = CompletedArmInput(True, action[:6], np.r_[pos, quat], now, index)
                            inference.policy_mailbox.publish(action, 1, now)
                        else:
                            formal._frozen = True
                            formal.active['right_arm'] = False
                            formal._tracking_motion_requested = False
                            inference.policy_mailbox.publish(None, 1, now)
                        formal._send_command();inference._send_command()
                    for original, adapted in zip(formal.robot.sent[-1], inference.robot.sent[-1]):
                        np.testing.assert_allclose(adapted, original, rtol=0, atol=1e-12,
                            err_msg=f'control parity tick{index} '+repr([(c._frozen, c._was_following,
                                c.joint_controller._holding, c.joint_controller.load_support_ready,
                                c.joint_controller.gravity_support.frame.activation,
                                getattr(c, "_policy_last_error", "")) for c in (formal, inference)]))
                    np.testing.assert_allclose(inference.robot.sent_gripper[-1], formal.robot.sent_gripper[-1],
                                               rtol=0, atol=1e-12)
                self.assertTrue(inference._frozen)
                self.assertGreater(inference.policy_mailbox.consumed, 0)
                self.assertEqual(inference.policy_observations._states[-1][3][6], 0)
                np.testing.assert_array_equal(inference.joint_controller.kp, [33]*6)
                np.testing.assert_array_equal(inference.joint_controller.shaper.vmax, [.7, .7, .7, .6, .6, .6])
                # The new keyboard home must reproduce the accepted formal
                # home through the SAME shaper/support/MIT dispatch path.
                home_clock = [start+350*20_000_000]
                formal._home_now = inference._home_now = lambda: home_clock[0]/1e9
                formal._start_return_to_zero()
                inference._motion_requests.put('home')
                for step in range(160):
                    home_clock[0] = start+(350+step)*20_000_000
                    with patch('time.monotonic_ns', side_effect=lambda:home_clock[0]):
                        formal._read_hardware_feedback();inference._read_hardware_feedback()
                        if formal._returning:
                            formal._drive_return_to_zero()
                            if formal._formal_home_publish_pending:formal._publish_completed_arm_input()
                        formal._send_command();inference._send_command()
                    for original, adapted in zip(formal.robot.sent[-1], inference.robot.sent[-1]):
                        np.testing.assert_allclose(adapted, original, rtol=0, atol=1e-12,
                                                   err_msg=f'home parity tick{step}')
                self.assertEqual(inference._home_phase, 'complete')
                self.assertTrue(inference._frozen)
                class FakeRecorder:
                    recording = False
                    events = []
                    def start_episode(self, *args, **kwargs):
                        self.recording = True;self.events.append('record')
                    def end_episode(self, **kwargs):
                        self.recording = False;self.events.append('save')
                    def discard_episode(self):
                        self.recording = False;self.events.append('discard')
                inference.recorder = FakeRecorder()
                inference._rec_task_text = 'fruit'
                inference._prev_b_button = inference._prev_rclick = inference._prev_y_button = False
                # The model is frozen: recording commands must still work.
                inference._policy_control_path.mkdir()
                for index, command in enumerate(('record', 'save', 'record', 'discard')):
                    (inference._policy_control_path/f'{index:03d}.json').write_text(json.dumps(
                        dict(session_id='test', id=str(index), command=command)))
                inference._read_policy_command()
                inference._apply_record_buttons()
                self.assertEqual(inference.recorder.events, ['record', 'save', 'record', 'discard'])
                self.assertEqual(inference._policy_seen_control, '3')
                self.assertFalse(list(inference._policy_control_path.glob('*.json')))
            finally:
                inference.policy_session.close()


class OrdinaryControllerParityTests(ControllerParityTests):
    rtc_enabled = False


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    report = dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  skipped=len(result.skipped), success=result.wasSuccessful(), hardware_accessed=False,
                  control_parity_ticks=350, home_parity_ticks=160, control_absolute_tolerance=1e-12,
                  control_mode_coverage=['rtc', 'baseline'],
                  implementation_fingerprint=implementation_fingerprint(ROOT),
                  baseline_fingerprints_verified=True)
    (ROOT/'var/robot_unit_test_results.json').write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
