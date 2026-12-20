#!/usr/bin/env python3
"""Offline-only policy-thread trace around the existing simulated-device runner.

Does not change production code, deadlines or active launch-gate reports. The
input is a preserved successful RPC report; output goes to a separate folder.
All device construction remains forbidden by validate_integrated_runtime.
"""
import argparse
import ctypes as ct
import gc
import json
import sys
import threading
import time
import subprocess
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'deploy/tests'))
import validate_integrated_runtime as runner
import numpy as np
from robot_inference import tasks, preflight
from robot_inference.bridge import InferenceSession, ObservationStore, ActionMailbox
from openpi_client.rtc import AsyncRTCClient

CODES = dict(tick=1, wait=2, observe=3, poll=4, request=5, control=6,
             status=7, image=8, state=9, task=10, command=11,
             gc=20, lock_wait=21, lock_hold=22)


class Trace:
    def __init__(self):
        self.rows = np.empty((262144, 8), np.int64)
        self.rows.fill(0)  # No diagnostic buffer first-touch faults in the control loop.
        self.sequence = 0
        self.policy_ident = self.policy_native = None
        self.last_progress = 0
        self.snapshots = []
        self.stop = threading.Event()

    def mark(self, code, edge, extra=0):
        wall, cpu, ident = time.monotonic_ns(), time.thread_time_ns(), threading.get_ident()
        seq = self.sequence
        self.sequence += 1
        i = seq % len(self.rows)
        self.rows[i] = (seq, wall, cpu, ident, code, edge, extra, threading.get_native_id())
        return wall

    def gc_event(self, phase, info):
        self.mark(CODES['gc'], int(phase == 'stop'), info['generation'])

    def watchdog(self):
        previous = 0
        while not self.stop.wait(.005):
            now = time.monotonic_ns()
            if not self.last_progress or now-self.last_progress < 15_000_000 or now-previous < 15_000_000:
                continue
            frame = sys._current_frames().get(self.policy_ident)
            if frame is None:
                continue
            stack = []
            while frame is not None and len(stack) < 20:
                stack.append(dict(file=frame.f_code.co_filename, function=frame.f_code.co_name, line=frame.f_lineno))
                frame = frame.f_back
            try:
                sched = Path(f'/proc/self/task/{self.policy_native}/schedstat').read_text().strip()
            except OSError:
                sched = None
            self.snapshots.append(dict(at_ns=now, no_progress_ms=(now-self.last_progress)/1e6,
                                       stack=stack, schedstat=sched))
            self.snapshots = self.snapshots[-100:]
            previous = now


class TracedLock:
    def __init__(self, original, trace, number):
        self.original, self.trace, self.number = original, trace, number
        self.owner_since = 0

    def acquire(self, *args, **kwargs):
        begin = time.monotonic_ns()
        result = self.original.acquire(*args, **kwargs)
        if result:
            end = time.monotonic_ns()
            if end-begin > 250_000:
                self.trace.mark(CODES['lock_wait'], self.number, end-begin)
            self.owner_since = end
        return result

    def release(self):
        duration = time.monotonic_ns()-self.owner_since
        self.original.release()
        if duration > 250_000:
            self.trace.mark(CODES['lock_hold'], self.number, duration)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class PolicyEvent:
    def __init__(self, original, trace):
        self.original, self.trace = original, trace

    def __getattr__(self, name):
        return getattr(self.original, name)

    def wait(self, seconds):
        self.trace.mark(CODES['wait'], 0)
        try:
            return self.original.wait(seconds)
        finally:
            self.trace.mark(CODES['wait'], 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', required=True)
    p.add_argument('--rpc-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--seconds', type=float, default=60.)
    p.add_argument('--status-delay-ms', type=float, default=0.)
    p.add_argument('--native-sampling', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rpc = json.loads(args.rpc_report.read_text())
    assert rpc['passed'] and rpc['implementation_fingerprint'] == preflight.implementation_fingerprint(ROOT/'deploy')
    assert rpc['task_name'] == args.task and rpc['session']['rtc_method'] == 'trained'
    trace = Trace()
    patches = []
    native = None
    if args.native_sampling:
        library = args.output/'cpu_sampler.so'
        subprocess.run(['gcc','-std=c11','-O2','-shared','-fPIC','-pthread',
            str(ROOT/'tools/policy_cpu_sampler.c'),'-lrt','-o',str(library)],check=True)
        native = ct.PyDLL(str(library))
        native.sampler_start.argtypes = [ct.c_uint]
        native.sampler_start.restype = ct.c_int
        native.sampler_stop.argtypes = []
        native.sampler_count.restype = ct.c_ulong
        native.sampler_data.restype = ct.c_void_p

    def sample_thread(cls, method, role):
        original = getattr(cls, method)
        def call(self, *a, **kw):
            result = native.sampler_start(role)
            if result:
                raise OSError(-result, 'Offline CPU sampler could not start')
            try:
                return original(self, *a, **kw)
            finally:
                native.sampler_stop()
        patches.append(patch.object(cls, method, call))

    def wrap(cls, method, code):
        original = getattr(cls, method)
        def call(self, *a, **kw):
            if code == CODES['tick']:
                trace.policy_ident, trace.policy_native = threading.get_ident(), threading.get_native_id()
                trace.last_progress = time.monotonic_ns()
            trace.mark(code, 0)
            try:
                return original(self, *a, **kw)
            finally:
                trace.mark(code, 1)
                if code == CODES['tick']:
                    trace.last_progress = time.monotonic_ns()
        patches.append(patch.object(cls, method, call))

    for cls, method, code in [(InferenceSession, 'tick', 'tick'), (ObservationStore, 'observe', 'observe'),
        (ObservationStore, 'image', 'image'), (ObservationStore, 'state', 'state'),
        (AsyncRTCClient, 'poll', 'poll'), (AsyncRTCClient, 'request', 'request'),
        (runner.OfflineController, '_control_tick', 'control'),
        (runner.OfflineController, '_write_policy_status', 'status'),
        (runner.OfflineController, '_task_tick', 'task'),
        (runner.OfflineController, '_handle_policy_command', 'command')]:
        wrap(cls, method, CODES[code])
    original_clock = runner.OfflineController._policy_clock
    def clock(self, stop):
        if native is not None:
            result = native.sampler_start(1)
            if result:
                raise OSError(-result, 'Offline CPU sampler could not start')
        try:
            return original_clock(self, PolicyEvent(stop, trace))
        finally:
            if native is not None:
                native.sampler_stop()
    patches.append(patch.object(runner.OfflineController, '_policy_clock', clock))
    if native is not None:
        sample_thread(runner.OfflineController, '_control_thread', 2)
        sample_thread(runner.OfflineController, '_ik_thread', 3)
        from robot_inference.bridge import ScheduledPolicy
        sample_thread(ScheduledPolicy, 'infer', 4)
    original_store_init, original_mailbox_init = ObservationStore.__init__, ActionMailbox.__init__
    def store_init(self, *a, **kw):
        original_store_init(self, *a, **kw)
        self._lock = TracedLock(self._lock, trace, 1)
    def mailbox_init(self, *a, **kw):
        original_mailbox_init(self, *a, **kw)
        self.lock = TracedLock(self.lock, trace, 2)
    patches.extend([patch.object(ObservationStore, '__init__', store_init),
                    patch.object(ActionMailbox, '__init__', mailbox_init),
                    patch.object(preflight, 'report_path', lambda *a, **kw: args.rpc_report),
                    patch.object(tasks, 'validation_directory', lambda *a, **kw: args.output)])
    # Patches affect only this simulated-device diagnostic process. In
    # particular, failed production gate files are never changed or bypassed.
    previous_argv = sys.argv
    sys.argv = [str(ROOT/'deploy/tests/validate_integrated_runtime.py'), '--task', args.task,
        '--port', str(args.port), '--seconds', str(args.seconds), '--status-delay-ms', str(args.status_delay_ms)]
    observer = threading.Thread(target=trace.watchdog, name='offline-timing-observer', daemon=True)
    if native is not None:
        result = native.sampler_start(5)  # Include GC triggered by the supervisor thread.
        if result:
            raise OSError(-result, 'Offline main-thread CPU sampler could not start')
    observer.start()
    for item in patches:
        item.start()
    gc.callbacks.append(trace.gc_event)
    code = 0
    try:
        runner.main()
    except SystemExit as error:
        code = error.code
    finally:
        gc.callbacks.remove(trace.gc_event)
        for item in reversed(patches):
            item.stop()
        sys.argv = previous_argv
        trace.stop.set(); observer.join(2)
        count = min(trace.sequence, len(trace.rows))
        indices = np.arange(trace.sequence-count, trace.sequence) % len(trace.rows)
        rows = trace.rows[indices].copy()
        np.save(args.output/'trace.npy', rows)
        if native is not None:
            native.sampler_stop()
            n = native.sampler_count()
            data = np.frombuffer(ct.string_at(native.sampler_data(), n*48), np.uint64).reshape(-1,6)
            np.save(args.output/'native_samples.npy', data)
            (args.output/'process_maps.txt').write_text(Path('/proc/self/maps').read_text())
        (args.output/'trace_metadata.json').write_text(json.dumps(dict(codes=CODES,
            columns=['sequence','wall_ns','thread_cpu_ns','python_ident','code','edge_or_lock','extra','native_tid'],
            status_delay_ms=args.status_delay_ms, seconds=args.seconds, exit_code=code,
            samples=len(rows), watchdog_snapshots=trace.snapshots,
            scope='Instrumented simulated-device diagnostic, not a launch-gate validation',
            hardware_accessed=False), indent=2)+'\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
