#!/usr/bin/env python3
"""Offline dense native-feedback owner tests; no serial bus is opened."""
from pathlib import Path
from dataclasses import replace
import csv
import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from check_joint_identification import rig
from check_joint_probe_owner import Clock, Writer, Geometry
from check_sdk_submission_trace import TracingDevice, Sink
from rebot_b601_teleop.dense_feedback_probe import DenseFeedbackProbeOwner, OBSERVATION_FIELDS
from rebot_b601_teleop.joint_identification import ProbeSettings
from rebot_b601_teleop.sdk_submission_trace import TraceProbeOwner


def fixture(folder, dense=True, runner=False, actual_writer=False):
    from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
    c, _, _ = rig()
    Path(folder).mkdir(parents=True, exist_ok=True)
    clock = Clock()
    device = TracingDevice(clock, c)
    raw, trace, observations = Writer(), Sink(), Sink()
    kwargs = dict(trace_path=Path(folder) / 'trace.csv',
                  trace_writer_factory=lambda *a, **k: trace,
                  dispatch=HC._dispatch_mit, clock_ns=clock)
    if dense:
        def wait(seconds):
            clock.ns += round(seconds * 1e9)
        kwargs.update(observation_path=Path(folder) / 'observations.csv',
                      observation_writer_factory=lambda *a, **k: observations,
                      midpoint_wait=wait)
        if actual_writer:
            from rebot_b601_teleop.async_telemetry import AsyncTelemetry
            kwargs['observation_writer_factory'] = AsyncTelemetry
    cls = DenseFeedbackProbeOwner if dense else TraceProbeOwner
    if runner:
        import run_dense_feedback_probe as run
        review = Path(folder) / 'test_review.json'; review.write_text('{}')
        run.OUTPUT, run.TRACE_REVIEW, run.DENSE_REVIEW = Path(folder), review, review
        kwargs.pop('trace_path'); kwargs.pop('observation_path')
        cls = run.Owner
    owner = cls(device, c, raw, Geometry(), ProbeSettings(), **kwargs)
    owner._test_deadline = clock.ns
    return owner, clock, device, raw, trace, observations


def tick(owner, clock, count=1):
    for _ in range(count):
        owner._test_deadline += 20_000_000
        clock.ns = max(clock.ns, owner._test_deadline)
        owner.tick()


def ready(owner, clock):
    owner.request('ENABLE')
    for _ in range(500):
        tick(owner, clock)
        if owner.phase == 'awaiting_start':
            return
    raise AssertionError((owner.phase, owner.reason))


class Tests(unittest.TestCase):
    def test_healthy_extra_reads_preserve_every_control_command(self):
        with TemporaryDirectory() as folder:
            baseline = fixture(Path(folder) / 'baseline', dense=False)
            dense = fixture(Path(folder) / 'dense')
            for owner, clock, *_ in (baseline, dense):
                ready(owner, clock)
                owner.request('START')
                tick(owner, clock, 500)
            a, b = baseline[4].rows, dense[4].rows
            self.assertEqual(len(a), len(b))
            self.assertEqual([row[9:14] for row in a], [row[9:14] for row in b])
            self.assertGreater(dense[2].reads, baseline[2].reads)
            extra = [row for row in dense[5].rows if row[1] == 'intermediate_native']
            self.assertGreater(len(extra), 400)
            self.assertEqual(dense[0].phase, 'sampling')
            self.assertFalse(dense[0].stop_latched)

    def test_dense_csv_preserves_raw_values_and_distinct_native_epochs(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            ready(o, t)
            tick(o, t, 3)
            records = [dict(zip(OBSERVATION_FIELDS, row)) for row in sink.rows]
            self.assertTrue(all(len(row) == len(OBSERVATION_FIELDS) for row in sink.rows))
            complete = [r for r in records if r['observation_current']]
            epochs = [r['feedback_read_end_ns'] for r in complete]
            self.assertTrue(np.all(np.diff(epochs) > 0))
            self.assertEqual(float(records[-1]['feedback_raw_position3']), d.last_feedback_frame.position[2])
            self.assertEqual(records[-1]['feedback_update_sequence3'], d.last_feedback_frame.sequence[2])

    def test_intermediate_speed_stop_holds_without_disable_or_reenable(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, trace, _ = fixture(folder)
            ready(o, t)
            o.request('START'); tick(o, t, 3)
            original_wait = o.midpoint_wait
            def spike(seconds):
                original_wait(seconds)
                d.velocity[2] = .201
            o.midpoint_wait = spike
            tick(o, t)
            self.assertEqual(o.reason, 'measured_speed')
            self.assertEqual(o.phase, 'fault_hold')
            self.assertTrue(o.enabled)
            self.assertEqual(d.closes, 0)
            self.assertEqual(d.enables, 1)
            np.testing.assert_array_equal(o.command.vel, np.zeros(6))
            self.assertGreater(o.command.tau[1], 11.)

    def test_failed_intermediate_read_keeps_original_epoch_and_support(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            ready(o, t)
            original_wait = o.midpoint_wait
            def fail(seconds):
                original_wait(seconds); d.fail_read = True
            o.midpoint_wait = fail
            tick(o, t)
            self.assertEqual(o.phase, 'fault_hold')
            self.assertEqual(d.closes, 0)
            self.assertGreater(o.command.tau[1], 11.)
            control, extra = [dict(zip(OBSERVATION_FIELDS, row)) for row in sink.rows[-2:]]
            self.assertEqual(extra['observation_current'], 0)
            self.assertEqual(extra['feedback_fault'], 1)
            self.assertEqual(extra['feedback_read_end_ns'], control['feedback_read_end_ns'])

    def test_release_interrupts_wait_before_extra_read_or_send(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, trace, sink = fixture(folder)
            ready(o, t); observed = {}
            def release(_):
                observed.update(reads=d.reads, calls=len(trace.rows))
                o.request('RELEASE')
            o.midpoint_wait = release
            tick(o, t)
            self.assertTrue(o.released)
            self.assertEqual(d.reads, observed['reads'])
            self.assertEqual(len(trace.rows), observed['calls'])
            self.assertEqual(d.closes, 1)
            self.assertTrue(sink.closed)

    def test_failed_disable_is_terminal_without_retrying_mit(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, trace, _ = fixture(folder)
            ready(o, t)
            def fail_close():
                raise RuntimeError('injected disable failure')
            d.close = fail_close
            o.request('RELEASE'); tick(o, t)
            count, reads = len(trace.rows), d.reads
            tick(o, t, 3)
            self.assertTrue(o.release_failed)
            self.assertIsNone(o.motor_enable_status)
            self.assertEqual(len(trace.rows), count)
            self.assertEqual(d.reads, reads)

    def test_dead_observation_writer_refuses_enable(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            sink.error = 'injected writer death'
            o.request('ENABLE'); tick(o, t)
            self.assertFalse(o.enabled)
            self.assertEqual(d.enables, 0)

    def test_writer_failure_during_extra_read_latches_supported_hold(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            ready(o, t)
            original_wait = o.midpoint_wait
            def reject(seconds):
                original_wait(seconds); sink.reject = True
            o.midpoint_wait = reject
            tick(o, t)
            self.assertEqual(o.phase, 'fault_hold')
            self.assertEqual(d.closes, 0)
            self.assertGreater(o.command.tau[1], 11.)

    def test_missed_midpoint_is_skipped_without_synthetic_observations(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            ready(o, t)
            old = o._observe
            def slow(role, fresh):
                result = old(role, fresh)
                if role == 'control_snapshot':
                    t.ns += 11_000_000
                return result
            o._observe = slow
            count = len(sink.rows); skipped = o.midpoints_skipped
            tick(o, t)
            self.assertEqual(len(sink.rows), count + 1)
            self.assertEqual(o.midpoints_skipped, skipped + 1)

    def test_late_wakeup_skips_read_in_next_control_slot(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            ready(o, t); count = d.reads
            def late(_):
                t.ns += 25_000_000
            o.midpoint_wait = late
            tick(o, t)
            self.assertEqual(d.reads, count + 1)
            self.assertEqual(sink.rows[-1][1], 'control_snapshot')

    def test_repeated_native_sequence_is_explicitly_faulted(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, sink = fixture(folder)
            ready(o, t)
            original_wait, original_read = o.midpoint_wait, d.read_state
            def stale_read():
                value = original_read()
                d.last_feedback_frame = replace(d.last_feedback_frame,
                    sequence=o.previous_observation.sequence.copy())
                return value
            def stale(seconds):
                original_wait(seconds); d.read_state = stale_read
            o.midpoint_wait = stale
            tick(o, t)
            self.assertEqual(o.reason, 'dense_feedback_not_advancing')
            self.assertEqual(o.phase, 'fault_hold')
            self.assertEqual(dict(zip(OBSERVATION_FIELDS, sink.rows[-1]))['observation_current'], 0)
            self.assertEqual(d.closes, 0)

    def test_actual_runner_selects_eight_J3_legs_with_original_guard(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, _ = fixture(folder, runner=True)
            ready(o, t); o.request('START'); tick(o, t, 3)
            self.assertEqual(len(o.probe.legs), 8)
            self.assertEqual({leg.joint for leg in o.probe.legs}, {2})
            self.assertEqual(o.probe.settings.measured_speed_rad_s, .2)
            self.assertEqual(o.snapshot['planned_legs'], 8)
            self.assertEqual(d.enables, 1)

    def test_actual_async_writer_preserves_integer_epochs_and_raw_scalars(self):
        with TemporaryDirectory() as folder:
            o, t, d, _, _, _ = fixture(folder, actual_writer=True)
            t.ns = o._test_deadline = 2 ** 54 + 123
            ready(o, t); tick(o, t, 3)
            expected_ns = o.frame.read_end_ns
            expected_position = o.frame.position[2]
            o.request('RELEASE'); tick(o, t)
            self.assertIsNone(o.observation_writer.error)
            with (Path(folder) / 'observations.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), o.observation_rows)
            self.assertEqual(int(rows[-1]['feedback_read_end_ns']), expected_ns)
            self.assertEqual(float(rows[-1]['feedback_raw_position3']), expected_position)
            self.assertIn('intermediate_native', {row['role'] for row in rows})

    def test_cli_offline_gate_rejects_execute_and_its_abbreviation(self):
        package = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            # Minimal files suffice for this negative control: a missing
            # --deps-dir and an empty plan independently prevent any bus access
            # even if the execution-gate assertion were to regress.
            plan = Path(folder) / 'plan.json'; plan.write_text('{}')
            digest = hashlib.sha256(plan.read_bytes()).hexdigest()
            review = dict(schema='dense_feedback_probe_review_v1', baseline_plan_sha256=digest,
                live_trial_allowed=False, source_sha256={str(package / 'scripts/run_dense_feedback_probe.py'):
                    hashlib.sha256((package / 'scripts/run_dense_feedback_probe.py').read_bytes()).hexdigest()})
            path = Path(folder) / 'offline_only.json'; path.write_text(json.dumps(review))
            trace = Path(folder) / 'trace_review.json'
            trace.write_text(json.dumps(dict(schema='sdk_trace_source_review_v1',
                baseline_plan_sha256=digest, source_sha256={})))
            for flag in ('--execute', '--exec'):
                with self.subTest(flag=flag):
                    result = subprocess.run([sys.executable, str(package / 'scripts/run_dense_feedback_probe.py'),
                        '--plan', str(plan), '--trace-review', str(trace),
                        '--dense-review', str(path), '--output', str(Path(folder) / 'unused'), flag],
                        capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('prepared for offline review only; no motor bus opened', result.stderr)
                    self.assertFalse((Path(folder) / 'unused').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
