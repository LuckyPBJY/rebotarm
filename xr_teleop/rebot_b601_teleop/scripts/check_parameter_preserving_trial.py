#!/usr/bin/env python3
"""Device-free tests: existing-parameter verification cannot write motors."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.parameter_preserving_trial import NoRegisterWriteMotor, ParameterPreservingDevice


class Motor:
    def __init__(self, mode=1, tmax=10.):
        self.mode, self.tmax, self.calls = mode, tmax, []
    def get_register_u32(self, rid, timeout_ms):
        self.calls.append(('read_u32', rid)); return self.mode
    def get_register_f32(self, rid, timeout_ms):
        self.calls.append(('read_f32', rid)); return self.tmax
    def ensure_mode(self, *args): raise AssertionError('Original ensure_mode must not run')
    def write_register_f32(self, *args): raise AssertionError('write')


def rig():
    a, g = Motor(), Motor()
    mapping = dict(joint1=a, gripper=g)
    arm = NS(_jn=['joint1'], _mm=mapping)
    grip = NS(_jn=['gripper'], _mm=mapping, num_joints=1)
    device = NS(control_mode='mit', _arm=NS(_motor_map=mapping,
        _groups=dict(arm=arm, gripper=grip), arm=arm, gripper=grip), _enabled=False)
    return ParameterPreservingDevice(device), device, a, g


class Checks(unittest.TestCase):
    def test_existing_mit_only_reads(self):
        m = Motor(); NoRegisterWriteMotor(m).ensure_mode(1)
        self.assertEqual(m.calls, [('read_u32', 10)])
    def test_mode_mismatch_never_changes_mode(self):
        m = Motor(2)
        with self.assertRaises(RuntimeError): NoRegisterWriteMotor(m).ensure_mode(1)
        self.assertEqual(m.mode, 2)
    def test_other_mode_request_is_rejected_without_io(self):
        m = Motor()
        with self.assertRaises(RuntimeError): NoRegisterWriteMotor(m).ensure_mode(2)
        self.assertEqual(m.calls, [])
    def test_writes_store_and_zero_forbidden(self):
        m = NoRegisterWriteMotor(Motor())
        for name in ('write_register_f32', 'write_register_u32', 'store_parameters',
                     'set_zero_position', 'set_can_timeout_ms', 'robstride_write_param_f32'):
            with self.subTest(name=name), self.assertRaises(RuntimeError): getattr(m, name)
    def test_all_existing_values_verified_and_assignments_forwarded(self):
        proxy, device, a, g = rig(); proxy.verify_existing_parameters()
        self.assertEqual(a.calls, [('read_u32', 10)])
        self.assertEqual(g.calls, [('read_u32', 10), ('read_f32', 23)])
        self.assertIs(proxy._arm.arm._mm['joint1'], proxy._arm._motor_map['joint1'])
        proxy._enabled=True; self.assertTrue(device._enabled)
    def test_tmax_mismatch_or_nan_is_rejected(self):
        for value in (9., float('nan')):
            proxy, _, _, g = rig(); g.tmax=value
            with self.assertRaises(RuntimeError): proxy.verify_existing_parameters()
            self.assertEqual(g.calls[-1], ('read_f32', 23))
    def test_enable_checks_before_original_enable(self):
        proxy, _, a, _ = rig(); a.mode=2
        with patch('rebot_b601_teleop.interface.rebot_b601_dm_interface.RebotB601DMInterface.enable') as original:
            with self.assertRaises(RuntimeError): proxy.enable()
            original.assert_not_called()


if __name__ == '__main__': unittest.main(verbosity=2)
