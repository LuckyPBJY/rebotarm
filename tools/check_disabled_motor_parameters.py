#!/usr/bin/env python3
"""Verify that prepared register collection has only read-only capabilities."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from read_disabled_motor_parameters import collect, REGISTERS, PACKAGE
from check_disabled_native_feedback import Clock, ReadOnlyDevice


class Motor:
    def __init__(self, fail=None, nan=False):
        self.calls = []; self.fail = fail; self.nan = nan

    def get_register_f32(self, rid, timeout):
        self.calls.append(('read_f32', rid, timeout))
        if rid == self.fail:
            raise TimeoutError('injected no reply')
        return float('nan') if self.nan else rid + .123456789

    def get_register_u32(self, rid, timeout):
        self.calls.append(('read_u32', rid, timeout)); return rid

    def __getattr__(self, name):
        raise AssertionError('Forbidden motor capability: ' + name)


class Checks(unittest.TestCase):
    def setup_rig(self, **kwargs):
        clock = Clock(); return clock, ReadOnlyDevice(clock, **kwargs), [Motor() for _ in range(3)]

    def test_complete_read_only_collection_preserves_values_and_states(self):
        clock, device, motors = self.setup_rig(); events = []
        r = collect(device, motors, events.append, clock=clock)
        self.assertTrue(r['readonly_parameter_query_complete'])
        self.assertEqual(r['register_queries_attempted'], 3 * len(REGISTERS))
        self.assertEqual(device.reads, 3 * len(REGISTERS) + 1)
        self.assertEqual(events[0]['frame']['raw_position'][2], .12345678901234566)
        self.assertEqual(r['values'][0]['value'], 1.123456789)
        for motor in motors:
            self.assertEqual(len(motor.calls), len(REGISTERS))
        self.assertFalse(any(r[k] for k in ('enable_called', 'disable_called', 'mode_written',
            'registers_written', 'MIT_commands_sent')))
        json.dumps(events, allow_nan=False)

    def test_enabled_arm_is_not_disabled_and_no_register_is_queried(self):
        clock, device, motors = self.setup_rig(enabled=True)
        r = collect(device, motors, lambda _: None, clock=clock)
        self.assertFalse(r['readonly_parameter_query_complete'])
        self.assertTrue(device.enabled)
        self.assertEqual(sum(len(m.calls) for m in motors), 0)

    def test_stale_state_stops_followup_queries(self):
        clock, device, motors = self.setup_rig(stale=True)
        r = collect(device, motors, lambda _: None, clock=clock)
        self.assertFalse(r['readonly_parameter_query_complete'])
        self.assertEqual(r['register_queries_attempted'], 1)

    def test_read_timeout_is_preserved_without_retry_or_write(self):
        clock, device, motors = self.setup_rig(); motors[0] = Motor(fail=11); events = []
        r = collect(device, motors, events.append, clock=clock)
        self.assertFalse(r['readonly_parameter_query_complete'])
        self.assertEqual(len(motors[0].calls), 2)
        self.assertEqual(len(motors[1].calls), 0)
        self.assertIn('TimeoutError', r['values'][-1]['error'])
        self.assertIsNone(r['values'][-1]['value'])

    def test_nonfinite_register_response_is_explicitly_invalid(self):
        clock, device, motors = self.setup_rig(); motors[0] = Motor(nan=True)
        r = collect(device, motors, lambda _: None, clock=clock)
        self.assertFalse(r['readonly_parameter_query_complete'])
        self.assertEqual(r['register_queries_attempted'], 1)
        self.assertIsNone(r['values'][0]['value'])
        self.assertEqual(r['values'][0]['invalid_value_repr'], 'nan')

    def test_default_cli_stays_offline_with_unloadable_hardware_library(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'review'
            env = os.environ.copy(); env['MOTORBRIDGE_LIB'] = '/no/device/library/may/be/loaded.so'
            r = subprocess.run([sys.executable, str(Path(__file__).with_name('read_disabled_motor_parameters.py')),
                '--plan', str(PACKAGE / 'logs/joint_identification_preparation_20261109_v5/plan.json'),
                '--trace-review', str(PACKAGE / 'logs/offline_damping_verification_20261109/sdk_call_trace_review/source_review.json'),
                '--output', str(target)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            review = json.loads((target / 'source_review.json').read_text())
            self.assertFalse(review['query_requested'])
            self.assertFalse(review['hardware_commands_issued'])
            self.assertFalse((target / 'native_query_events.jsonl').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
