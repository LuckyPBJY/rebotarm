#!/usr/bin/env python3
"""Production test-wrapper checks using objects without device construction."""
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.supervised_sync_test import SupervisedSyncTestController as HC
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as Base
from rebot_b601_teleop.joint_controller import JointController, Command
from rebot_b601_teleop import config as C


def fixture():
    h = HC.__new__(HC)
    q = np.array([.1, -1., -.8, .1, 0., .1])
    jc = JointController(6, kp=33, kd=2, ki=0, friction_comp=False,
        enable_hold_transfer=True, smooth_velocity_limit=True, continuous_limit_guard=True,
        joint_lower=C.ARM_LOWER, joint_upper=C.ARM_UPPER)
    jc.reset(q)
    jc._last_command = Command(q.copy(), np.zeros(6), jc.kp.copy(), jc.kd.copy(), np.zeros(6))
    h.__dict__.update(joint_controller=jc, _q_meas=q.copy(),
        _frozen=False, _was_following=True, _returning=False, _test_warnings=0, _test_last_warning_ns=0,
        _test_last_event=None, _tracking_motion_requested=True)
    return h, jc, q


class Tests(unittest.TestCase):
    def prepare_x(self, h, grip=0.):
        h._prev_x_button = False
        h.xr_client = SimpleNamespace(get_button_state_by_name=lambda name: True,
                                       get_key_value_by_name=lambda name: grip)
        h.manipulator_config = {'right_arm': {'control_trigger': 'right_grip'}}
        h._vel_meas = np.zeros(6)

    def test_unfreeze_preserves_support_and_reference(self):
        h, jc, q = fixture();h._q_meas[0] += np.radians(16)
        jc._last_command.pos = h._q_meas.copy();h._frozen = True
        jc.enter_hold(h._q_meas);jc.hold_bias[2] = -3.
        bias = jc.hold_bias.copy();reference = jc.shaper.p.copy()
        self.prepare_x(h);h._pre_ik_update()
        self.assertFalse(h._frozen)
        np.testing.assert_array_equal(jc.hold_bias, bias)
        np.testing.assert_array_equal(jc.shaper.p, reference)
        jc._holding = False;h._test_guard();self.assertFalse(h._frozen)

    def test_unfreeze_requires_released_grip_and_stopped_arm(self):
        h, _, _ = fixture();h._frozen = True;self.prepare_x(h, grip=1.)
        h._pre_ik_update();self.assertTrue(h._frozen)
        self.prepare_x(h);h._vel_meas[0] = .1
        h._pre_ik_update();self.assertTrue(h._frozen)

    def test_unfreeze_preserves_normal_load_above_warning_threshold(self):
        h, jc, _ = fixture();h._frozen = True;self.prepare_x(h)
        jc.hold_bias[4] = .71*jc.hold_bias_limit[4]
        bias = jc.hold_bias.copy()
        h._pre_ik_update();self.assertFalse(h._frozen)
        np.testing.assert_array_equal(jc.hold_bias, bias)

    def test_budget_warning_does_not_freeze_and_support_remains_transferable(self):
        h, jc, q = fixture()
        jc._last_command.pos[4] += .71*jc.hold_bias_limit[4]/jc.kp[4]
        expected = jc.kp*(jc._last_command.pos-q)
        h._test_guard()
        self.assertFalse(h._frozen)
        self.assertTrue(h._tracking_motion_requested)
        self.assertEqual(h._test_last_event['action'], 'diagnostic_only')
        jc.enter_hold(q);cmd = jc.step(q, q, .02, np.zeros(6))
        self.assertFalse(jc.hold_bias_saturated)
        np.testing.assert_allclose(cmd.tau, expected, atol=1e-10)
        np.testing.assert_array_equal(cmd.vel, np.zeros(6))

    def test_normal_small_motion_is_not_frozen(self):
        h, jc, q = fixture();jc._last_command.pos += .01
        h._test_guard();self.assertFalse(h._frozen)

    def test_large_legal_pose_changes_do_not_cause_amplitude_freezes(self):
        h, jc, q = fixture();h._q_meas[0] += np.radians(90)
        jc._last_command.pos = h._q_meas.copy()
        h._test_guard();self.assertFalse(h._frozen)
        self.assertIsNone(h._test_last_event)

    def test_startup_is_frozen(self):
        h, jc, q = fixture()
        with patch.object(Base, '_start_hardware', return_value=None):h._start_hardware()
        self.assertTrue(h._frozen)

    def test_a_button_does_not_start_an_autonomous_return(self):
        h, _, _ = fixture();h._start_return_to_zero()
        self.assertTrue(h._frozen);self.assertFalse(h._returning)

    def test_invalid_test_configuration_fails_before_hardware(self):
        with patch.object(Base, '__init__') as base:
            with self.assertRaises(ValueError):HC(continuous_limit_guard=False)
            base.assert_not_called()


if __name__ == '__main__':unittest.main(verbosity=2)
