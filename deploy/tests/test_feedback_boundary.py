"""Real ctypes/GIL boundary tests with a C-only fixture, never a robot device."""
import ctypes as ct
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import test_robot_inference as setup
from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader
from robot_inference.feedback_timing import protect_feedback_call, feedback_fault_message
from robot_inference.preflight import implementation_fingerprint

EVIDENCE = []


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        library = Path(cls.temp.name)/'fixture.so'
        subprocess.run(['gcc', '-std=c11', '-O2', '-shared', '-fPIC',
            str(Path(__file__).parent/'fixtures/feedback_boundary.c'), '-o', str(library)], check=True)
        cls.library = str(library)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.lib = ct.CDLL(self.library)
        self.lib.fixture_configure.argtypes = [ct.c_uint]*3+[ct.c_int]
        for name in ('fixture_enter_ns', 'fixture_leave_ns'):
            getattr(self.lib, name).restype = ct.c_uint64
        self.hold_gil = ct.PYFUNCTYPE(None, ct.c_uint)(
            ct.cast(self.lib.fixture_hold_for_us, ct.c_void_p).value)
        self.control = NS(_require_open=lambda: 123)  # Opaque fixture token, never a handle.

    def reader(self, protected=True, before=0, native=2400, after=0, missing=0):
        self.lib.fixture_configure(before, native, after, missing)
        r = NativeFeedbackReader(timeout_s=.008, maximum_skew_s=.004,
            total_timeout_s=.012, _lib=self.lib)
        if protected:
            protect_feedback_call(r)
        return r

    def acquire(self, reader):
        return reader.read(self.control, list(range(1, 8)))

    def contended(self, protected, milliseconds):
        r = self.reader(protected)
        ready = threading.Event()
        errors = []
        def contend():
            try:
                ready.set()
                deadline = time.monotonic()+2
                while self.lib.fixture_phase() == 0:
                    if time.monotonic() > deadline:
                        raise RuntimeError('Native fixture never entered')
                    time.sleep(.00005)
                # A C extension holding the GIL (e.g. a collector/serializer)
                # cannot be preempted by Python's normal switch interval.
                self.hold_gil(milliseconds*1000)
            except BaseException as error:
                errors.append(error)
        worker = threading.Thread(target=contend)
        try:
            worker.start()
            self.assertTrue(ready.wait(1))
            frame = self.acquire(r)
        finally:
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(errors, errors)
        EVIDENCE.append(dict(case='gil_contention', protected=protected,
            injected_gil_hold_ms=milliseconds, complete=frame.complete,
            native_ms=frame.native_elapsed_ns/1e6,
            host_ms=(frame.read_end_ns-frame.read_start_ns)/1e6,
            after_native_ms=(frame.read_end_ns-self.lib.fixture_leave_ns())/1e6,
            issues=frame.issues))
        return frame

    def test_real_ffi_reproduces_both_recorded_failure_classes_and_removes_gil_wait(self):
        for hold in (20, 24):
            for repeat in range(5):
                with self.subTest(hold=hold, repeat=repeat):
                    baseline = self.contended(False, hold)
                    self.assertFalse(baseline.complete)
                    self.assertTrue(baseline.valid.all())
                    self.assertTrue(baseline.fresh.all())
                    self.assertEqual(baseline.status, 0)
                    self.assertIn('host_deadline_exceeded', baseline.issues)
                    self.assertIn('acquisition_deadline_exceeded', baseline.issues)
                    self.assertLess(baseline.native_elapsed_ns, 8_000_000)
                    fixed = self.contended(True, hold)
                    self.assertTrue(fixed.complete, fixed.issues)
                    self.assertLess(fixed.read_end_ns-fixed.read_start_ns, 8_000_000)

    def test_native_and_external_stalls_still_fail_with_unchanged_deadlines(self):
        for timing in (dict(before=17000), dict(after=21000), dict(native=14000)):
            with self.subTest(timing=timing):
                r = self.reader(**timing)
                frame = self.acquire(r)
                self.assertFalse(frame.complete)
                self.assertIn('host_deadline_exceeded', frame.issues)
                self.assertIn('acquisition_deadline_exceeded', frame.issues)
                self.assertEqual(len(frame.attempts), 1)
                self.assertEqual((r.timeout_us, r.total_timeout_us, r.skew_us), (8000,12000,4000))
                EVIDENCE.append(dict(case='real_delay_not_masked', timing=timing,
                    complete=frame.complete, issues=frame.issues))

    def test_inference_delivery_adapter_keeps_real_native_stall_and_missing_axis_rejections(self):
        from robot_inference.feedback_runtime import InferenceFeedbackReader
        for timing in (dict(native=14000),dict(after=21000),dict(missing=1),dict(missing=2)):
            with self.subTest(timing=timing):
                base=self.reader(**timing)
                runtime=InferenceFeedbackReader(base)
                frame=self.acquire(runtime)
                self.assertFalse(frame.complete)
                self.assertEqual((base.timeout_us,base.total_timeout_us,base.skew_us),(8000,12000,4000))
                self.assertLessEqual(len(frame.attempts),2)

    def test_inference_delivery_adapter_preserves_actual_c_snapshot_and_readonly_arrays(self):
        from robot_inference.feedback_runtime import InferenceFeedbackReader
        runtime=InferenceFeedbackReader(self.reader())
        frame=self.acquire(runtime).require_complete()
        self.assertTrue(frame.valid.all() and frame.fresh.all())
        self.assertTrue(frame.sequence.min()>0)
        self.assertFalse(frame.position.flags.writeable)
        self.assertEqual(runtime.describe()['delivery_policy']['io_total_budget_us'],12000)

    def test_missing_axis_is_rejected_without_retry_or_partial_acceptance(self):
        frame = self.acquire(self.reader(missing=1))
        self.assertFalse(frame.complete)
        self.assertEqual(len(frame.attempts), 1)
        self.assertIn('missing_or_invalid_samples', frame.issues)
        self.assertFalse(frame.valid[-1])

    def test_stale_axis_retries_whole_group_but_never_accepts_partial_feedback(self):
        frame = self.acquire(self.reader(missing=2))
        self.assertFalse(frame.complete)
        self.assertEqual(len(frame.attempts), 2)
        self.assertIn('not_all_axes_fresh', frame.issues)
        self.assertFalse(frame.fresh[-1])

    def test_same_native_values_provenance_library_and_budget_are_preserved(self):
        before = self.reader(False)
        original = before._read
        identity = (before.library_path, before.library_sha256, before.describe())
        original_values = self.acquire(before).require_complete().position.tolist()
        boundary = protect_feedback_call(before)
        self.assertIs(boundary.original, original)
        self.assertIs(protect_feedback_call(before), boundary)
        frame = self.acquire(before).require_complete()
        self.assertEqual((before.library_path, before.library_sha256, before.describe()), identity)
        self.assertEqual(frame.position.tolist(), original_values)
        self.assertTrue(frame.sequence.min() > 0)
        self.assertEqual(boundary.describe()['mode'], 'gil_held_native_feedback_only')
        self.assertEqual(boundary.calls, 1)

    def test_other_sdk_symbols_are_not_rebound(self):
        r = self.reader(False)
        original = self.lib.fixture_phase
        protect_feedback_call(r)
        self.assertIs(self.lib.fixture_phase, original)
        self.assertFalse(original._flags_ & ct._FUNCFLAG_PYTHONAPI)
        self.assertTrue(r._read._call._flags_ & ct._FUNCFLAG_PYTHONAPI)

    def test_wrong_function_signature_is_rejected_without_invocation(self):
        wrong = self.lib.fixture_phase
        wrong.argtypes = []
        r = NS(_read=wrong)
        with self.assertRaisesRegex(ValueError, 'signature'):
            protect_feedback_call(r)
        with self.assertRaises(TypeError):
            protect_feedback_call(NS(_read=lambda: None))

    def test_fault_message_contains_timing_and_actual_rejection_reasons(self):
        f = self.acquire(self.reader(after=17000))
        text = feedback_fault_message(f)
        self.assertIn('host_deadline_exceeded', text)
        self.assertIn('host=', text)
        self.assertIn('native=', text)
        self.assertEqual(feedback_fault_message(None), 'Feedback is incomplete')

    def test_inference_configures_boundary_before_device_setup(self):
        from robot_inference.controller import InferenceController
        from rebot_b601_teleop.formal_teleop import FormalTeleopController
        from rebot_b601_teleop.parameter_preserving_trial import ParameterPreservingDevice
        h = object.__new__(InferenceController)
        h.robot = None
        h._policy_status_path = setup.ROOT/'var/startup_boundary_test_status.json'
        h._policy_session_id = 'boundary-unit'
        h._feedback_reader = self.reader(False)
        def setup_device(_self):
            self.assertTrue(hasattr(h, '_feedback_call_boundary'))
            h.robot = ParameterPreservingDevice(NS(_feedback_reader=h._feedback_reader,
                _arm=NS(_motor_map={},_groups={})))
        with patch.object(FormalTeleopController, '_robot_setup', setup_device):
            h._robot_setup()
        self.assertIs(h._feedback_reader._read, h._feedback_call_boundary)


if __name__ == '__main__':
    # Constructor guards make accidental real-device access a hard failure.
    from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface
    with patch.object(RebotB601DMInterface, '__init__', side_effect=AssertionError('Physical SDK forbidden')):
        result = unittest.main(verbosity=2, exit=False).result
    report = dict(passed=result.wasSuccessful(), tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors),
        hardware_accessed=False, fixture='C-only; no serial/CAN/SDK/device constructor',
        production_switch_interval_unchanged=True, evidence=EVIDENCE,
        implementation_fingerprint=implementation_fingerprint(setup.ROOT),
        limitation='Reproduces a sufficient GIL cause; historical logs cannot prove the exact cause of the two physical pauses.')
    (setup.ROOT/'var/feedback_boundary_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(0 if report['passed'] else 1)
