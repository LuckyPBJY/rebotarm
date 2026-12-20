#!/usr/bin/env python3
"""Read-only benchmark tests using a device exposing state queries only."""
import csv
from dataclasses import replace
import io
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_disabled_native_feedback import collect
from prepare_joint_identification import synthetic_frame


class Clock:
    def __init__(self):
        self.ns = 2 ** 54 + 123

    def __call__(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)


class ReadOnlyDevice:
    def __init__(self, clock, *, duration=2_400_000, fail=None, enabled=False, stale=False):
        self.clock, self.duration, self.fail = clock, duration, fail
        self.enabled, self.stale, self.reads = enabled, stale, 0
        self.last_feedback_frame = None

    def read_state(self):
        start = self.clock.ns; self.clock.ns += self.duration; self.reads += 1
        if self.reads == self.fail:
            raise RuntimeError('injected missing native result')
        q = np.zeros(6); q[2] = .12345678901234566
        frame = synthetic_frame(q, np.zeros(6), np.zeros(6), self.reads)
        self.last_feedback_frame = replace(frame,
            read_start_ns=start, read_end_ns=self.clock.ns,
            sequence=np.full(7, 1 if self.stale else self.reads, np.uint64),
            motor_status=np.full(7, int(self.enabled), np.uint8))

    def __getattr__(self, name):
        raise AssertionError('Forbidden device operation: ' + name)


class Tests(unittest.TestCase):
    def test_queries_only_with_original_precision_and_ms_units(self):
        clock = Clock(); device = ReadOnlyDevice(clock); stream = io.StringIO()
        result = collect(device, stream, count=40, clock=clock, sleep=clock.sleep)
        self.assertTrue(result['readonly_rate_test_passed'])
        self.assertEqual(result['achieved_decoder_group_rate_hz'], 100.)
        np.testing.assert_allclose(result['query_duration_ms_p50_p95_p99_max'], [2.4] * 4, atol=1e-12)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 40)
        self.assertEqual(int(rows[-1]['feedback_read_end_ns']), device.last_feedback_frame.read_end_ns)
        self.assertEqual(float(rows[-1]['feedback_raw_position3']), .12345678901234566)

    def test_missing_result_is_unknown_without_relabeling_cached_frame(self):
        clock = Clock(); device = ReadOnlyDevice(clock, fail=3); stream = io.StringIO()
        result = collect(device, stream, count=8, clock=clock, sleep=clock.sleep)
        self.assertFalse(result['readonly_rate_test_passed'])
        self.assertEqual(result['failed_acquisitions'], 1)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(rows[2]['feedback_known'], '0')
        self.assertEqual(rows[2]['feedback_fault'], '1')
        self.assertEqual(rows[2]['feedback_read_end_ns'], '0')
        self.assertTrue(np.isnan(float(rows[2]['feedback_raw_position3'])))

    def test_nonzero_motor_status_stops_queries_without_changing_motor_state(self):
        clock = Clock(); device = ReadOnlyDevice(clock, enabled=True)
        result = collect(device, io.StringIO(), count=10, clock=clock, sleep=clock.sleep)
        self.assertEqual(device.reads, 1)
        self.assertTrue(device.enabled)
        self.assertTrue(result['nonzero_motor_status_observed'])
        self.assertFalse(result['readonly_rate_test_passed'])

    def test_repeated_sequences_fail_coverage(self):
        clock = Clock(); device = ReadOnlyDevice(clock, stale=True)
        result = collect(device, io.StringIO(), count=8, clock=clock, sleep=clock.sleep)
        self.assertFalse(result['all_sequences_advanced'])
        self.assertFalse(result['readonly_rate_test_passed'])

    def test_slow_queries_report_actual_rate_without_catchup_or_interpolation(self):
        clock = Clock(); device = ReadOnlyDevice(clock, duration=15_000_000)
        result = collect(device, io.StringIO(), count=8, clock=clock, sleep=clock.sleep)
        self.assertEqual(result['achieved_decoder_group_rate_hz'], 40.)
        self.assertFalse(result['readonly_rate_test_passed'])
        self.assertEqual(device.reads, 8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
