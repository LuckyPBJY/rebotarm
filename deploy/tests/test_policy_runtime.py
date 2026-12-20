"""Device-free causal tests for GIL isolation, GC scope and worker cleanup."""
import ctypes as ct
import functools
import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import test_robot_inference as setup
import cv2
import numpy as np
from robot_inference.bridge import EncodedObservation, ActionCodec, ScheduledPolicy
from robot_inference.control_runtime import ControlRuntime
from robot_inference.process_transport import ProcessTransport
from robot_inference.preflight import implementation_fingerprint

EVIDENCE = []


class EchoTransport:
    def __init__(self, library=None):
        self.metadata = {'pid': os.getpid()}
        self.library = ct.PyDLL(library) if library else None
        if self.library:
            self.library.fixture_hold_for_us.argtypes = [ct.c_uint]

    def infer(self, observation):
        if observation.get('fail'):
            raise ValueError('injected transport failure')
        if self.library:
            self.library.fixture_hold_for_us(observation.get('hold_us', 0))
        actions = np.zeros((50, 7), np.float32)
        if 'rtc' in observation:
            d = observation['rtc']['delay']
            actions[:d] = observation['rtc']['prefix']
        marker = observation.get('fd_marker')
        inherited = []
        if marker:
            for fd in Path('/proc/self/fd').iterdir():
                try:
                    if os.readlink(fd) == marker:
                        inherited.append(str(fd))
                except OSError:
                    pass
        return dict(actions=actions, pid=os.getpid(), keys=list(observation),
                    prompt=observation.get('prompt'), qpos=observation.get('obs/joints/qpos'),
                    base=observation.get('obs/images/base_camera'), inherited_marker_fds=inherited)

    def abort(self):
        pass


class RuntimeTests(unittest.TestCase):
    def test_native_sigchld_reaper_cannot_make_a_dead_worker_look_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp)/'probe.py'
            script.write_text('import sys, signal\n'
                +f'sys.path.insert(0, {str(setup.ROOT/"tests")!r})\n'
                +'from test_policy_runtime import EchoTransport\n'
                +'from robot_inference.process_transport import ProcessTransport\n'
                +'if __name__ == "__main__":\n'
                +'    signal.signal(signal.SIGCHLD, signal.SIG_IGN)\n'
                +'    for _ in range(3):\n'
                +'        worker=ProcessTransport(EchoTransport)\n'
                +'        worker.abort();worker.abort()\n'
                +'        assert not worker.describe()["running"]\n'
                +'        assert worker._process.exitcode is None\n'
                +'    print("externally_reaped_workers_stopped")\n')
            result = subprocess.run([__import__('sys').executable,str(script)],
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stdout)
            self.assertIn('externally_reaped_workers_stopped',result.stdout)

    def test_status_polling_does_not_reap_children_while_abort_joins(self):
        for _ in range(5):
            p=ProcessTransport(EchoTransport);stop=threading.Event()
            def monitor():
                while not stop.wait(.0005):p.describe()
            thread=threading.Thread(target=monitor);thread.start()
            try:
                p.abort();self.assertFalse(p.describe()['running'])
            finally:
                stop.set();thread.join(2);p.abort()

    def test_gc_is_collected_before_scope_and_disabled_through_worker_shutdown(self):
        was_enabled, threshold = gc.isenabled(), gc.get_threshold()
        gc.enable()
        events = []
        def callback(phase, info):
            events.append((phase, info['generation']))
        gc.callbacks.append(callback)
        try:
            gc.set_threshold(20, 1, 1)
            with ControlRuntime() as runtime:
                self.assertFalse(gc.isenabled())
                self.assertFalse(runtime.describe()['numpy_hugepage_madvise'])
                events.clear()
                for _ in range(10000):
                    value = []; value.append(value)
                self.assertEqual(events, [])
                EVIDENCE.append(dict(case='automatic_gc_during_control', collections=len(events)))
            self.assertTrue(gc.isenabled())
        finally:
            gc.callbacks.remove(callback);gc.set_threshold(*threshold)
            gc.collect()
            if not was_enabled:
                gc.disable()

    def test_nested_scope_preserves_disabled_gc_and_previous_numpy_setting(self):
        core = np._core.multiarray
        original = core._get_madvise_hugepage()
        with ControlRuntime():
            with ControlRuntime():
                self.assertFalse(gc.isenabled())
            self.assertFalse(gc.isenabled())
        self.assertEqual(core._get_madvise_hugepage(), original)

    def test_failed_entry_restores_allocator_and_gc_settings(self):
        enabled = gc.isenabled();old = np._core.multiarray._get_madvise_hugepage()
        gc.enable()
        try:
            with patch('robot_inference.control_runtime.gc.collect', side_effect=RuntimeError('injected startup failure')):
                with self.assertRaises(RuntimeError):
                    with ControlRuntime():
                        self.fail('Entry must fail')
            self.assertTrue(gc.isenabled())
            self.assertEqual(np._core.multiarray._get_madvise_hugepage(), old)
        finally:
            if not enabled:
                gc.disable()

    def test_controller_runtime_guard_restores_on_run_failure(self):
        from robot_inference.controller import InferenceController
        h = object.__new__(InferenceController)
        enabled = gc.isenabled()
        def fail():
            self.assertFalse(gc.isenabled())
            raise RuntimeError('injected stopped lifecycle')
        h._run_managed = fail
        with self.assertRaises(RuntimeError):
            h.run()
        self.assertEqual(gc.isenabled(), enabled)


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.library = str(Path(cls.temp.name)/'fixture.so')
        subprocess.run(['gcc','-O2','-shared','-fPIC',
            str(Path(__file__).parent/'fixtures/feedback_boundary.c'),'-o',cls.library],check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def worker(self, **kwargs):
        p = ProcessTransport(functools.partial(EchoTransport, self.library), **kwargs)
        self.addCleanup(p.abort)
        return p

    def test_spawned_worker_owns_transport_and_preserves_actions(self):
        p = self.worker()
        self.assertNotEqual(p.metadata['pid'], os.getpid())
        out = p.infer({})
        self.assertEqual(out['pid'], p.metadata['pid'])
        self.assertEqual(out['actions'].shape, (50, 7))
        self.assertEqual(p.describe()['start_method'], 'spawn')
        self.assertTrue(p.describe()['worker_runtime']['static_heap_frozen'])
        self.assertTrue(p.describe()['worker_runtime']['automatic_gc_enabled'])
        p.abort();p.abort()
        self.assertFalse(p.describe()['running'])

    def test_spawn_does_not_reenable_gc_in_the_control_process(self):
        with ControlRuntime():
            p=self.worker()
            self.assertFalse(gc.isenabled())
            p.infer({})
            self.assertFalse(gc.isenabled())
            p.abort()

    def test_images_are_decoded_in_child_and_physical_rtc_prefix_is_preserved(self):
        p = self.worker()
        rgb = np.zeros((20, 24, 3), np.uint8);rgb[:,:,0] = 200
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR));self.assertTrue(ok)
        q = np.arange(7,dtype=np.float32);q[-1]=0;q.setflags(write=False)
        encoded = EncodedObservation(q,'selected task',tuple((r,jpeg.tobytes()) for r in ('base_camera','wrist_camera')))
        prefix=np.zeros((10,7),np.float32);prefix[:,0]=.1;prefix[:,6]=1
        policy=ScheduledPolicy(p,ActionCodec([-1]*6,[1]*6),decoder=lambda _:self.fail('Parent decode forbidden'))
        out=policy.infer({'_encoded_observation':encoded,'rtc':dict(delay=10,prefix=prefix)})
        self.assertNotIn('_encoded_observation',out['keys'])
        self.assertEqual(out['prompt'],'selected task');np.testing.assert_array_equal(out['qpos'],q)
        np.testing.assert_array_equal(out['actions'][:10],prefix)
        self.assertEqual(out['base'].shape,rgb.shape)

    def test_spawn_does_not_inherit_even_explicitly_inheritable_device_like_fd(self):
        marker=str(Path(self.temp.name)/'owned_fd_marker')
        fd=os.open(marker,os.O_CREAT|os.O_RDWR,0o600);os.set_inheritable(fd,True)
        try:
            p=self.worker();out=p.infer({'fd_marker':marker})
            self.assertEqual(out['inherited_marker_fds'],[])
        finally:
            os.close(fd)

    def test_worker_exception_reaches_parent_without_leaving_worker_alive(self):
        p=self.worker()
        with self.assertRaisesRegex(RuntimeError,'injected transport failure'):
            p.infer({'fail':True})
        p.abort();self.assertFalse(p.describe()['running'])

    def test_timeout_and_abort_interrupt_outstanding_io(self):
        p=self.worker(response_timeout=.05)
        with self.assertRaises(TimeoutError):
            p.infer({'hold_us':500000})
        p.abort();self.assertFalse(p.describe()['running'])
        p=self.worker();errors=[];ready=threading.Event()
        def call():
            ready.set()
            try:p.infer({'hold_us':5000000})
            except Exception as e:errors.append(type(e).__name__)
        thread=threading.Thread(target=call);thread.start();self.assertTrue(ready.wait(1));time.sleep(.05)
        p.abort();thread.join(1)
        self.assertFalse(thread.is_alive());self.assertTrue(errors)
        self.assertFalse(p.describe()['running'])

    def test_reproduces_shared_gil_pause_and_keeps_it_out_of_parent_clock(self):
        local=EchoTransport(self.library);remote=self.worker()
        results=[]
        for isolated,transport in [(False,local),(True,remote)]:
            start=threading.Event();done=threading.Event();errors=[]
            def infer():
                start.wait()
                try:transport.infer({'hold_us':80000})
                except Exception as e:errors.append(repr(e))
                finally:done.set()
            thread=threading.Thread(target=infer);thread.start();stamps=[]
            with ControlRuntime():
                for i in range(65):
                    stamps.append(time.monotonic_ns())
                    if i==4:start.set()
                    time.sleep(.002)
            thread.join(2);self.assertFalse(thread.is_alive());self.assertFalse(errors)
            largest=max(np.diff(stamps))/1e6
            results.append(dict(isolated=isolated,maximum_clock_gap_ms=float(largest)))
        self.assertGreater(results[0]['maximum_clock_gap_ms'],60)
        self.assertLess(results[1]['maximum_clock_gap_ms'],33.333)
        EVIDENCE.append(dict(case='native_80ms_gil_pause',results=results,
            scope='Synthetic sufficient-cause reproduction, not attribution of historical pauses'))


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    report=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),hardware_accessed=False,evidence=EVIDENCE,
        implementation_fingerprint=implementation_fingerprint(setup.ROOT))
    (setup.ROOT/'var/policy_runtime_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if report['passed'] else 1)
