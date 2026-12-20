#!/usr/bin/env python3
"""Offline release policy checks: production control/model, fake motor transport."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from check_continuous_load_hardware import old_controller
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController as HC, replace_joint_controller
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HW
from rebot_b601_teleop.motion_friction import load_motion_friction
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper

Q = np.array([.1, -1.2, -1., .2, -.2, .1])
GOAL = Q + np.array([.25, .12, -.1, .06, .03, -.04])


def controller(finish=True):
    """Build the accepted numerical stack without constructing any hardware."""
    h = HC.__new__(HC)
    model_dir = PACKAGE / 'profiles/accepted_20261110_dual_camera/models'
    model = GravityFF(model_dir / 'nominal_candidate.json',
                      urdf_path=C.DEFAULT_REAL_URDF_PATH, allow_unvalidated=True)
    friction, _ = load_motion_friction(model_dir / 'friction_candidate_conservative.json',
                                      C.DEFAULT_REAL_URDF_PATH, allow_unvalidated=True)
    old = old_controller()
    old.shaper = SynchronizedReferenceShaper([.7]*3+[.6]*3, old.shaper.amax,
        old.shaper.jmax, omega=old.shaper.omega, lower=C.ARM_LOWER, upper=C.ARM_UPPER,
        synchronization='time', target_filter_tau=.04, target_filter_tau_max=.2)
    jc = replace_joint_controller(old, model, progress_candidate=True, motion_friction=friction)
    jc.reset(Q)
    for _ in range(400):
        jc.step(Q, Q, .02, np.zeros(6))
    assert jc.load_support_ready
    jc.enter_hold(Q)
    noop = lambda *args, **kwargs: None
    for name, value in dict(_finish_action_on_release=finish,
        joint_controller=jc, _hold_target=Q.copy(), _q_meas=Q.copy(),
        _vel_meas=np.zeros(6), _started=True, _frozen=False, _returning=False,
        active={'right_arm':True}, _completed_arm_input=(True, GOAL.copy()),
        _was_following=False, _cmd_was_returning=False, _tracking_motion_requested=False,
        _stop_reference=None, _last_cmd_ns=980_000_000, _last_control_dt=.02,
        camera_interfaces=[], camera_interface=None, enable_gripper=False,
        _gripper_meas=None, _gripper_torq=None, profile=False,
        _maybe_reload_tune=noop, _telemetry_tick=noop,
        _record_tick=lambda q, *args: setattr(h, 'recorded', q.copy())).items():
        setattr(h, name, value)
    h.robot = NS(has_gripper=False, send_mit=lambda p, *args, **kwargs: p.copy())
    h.clock_ns = 1_000_000_000
    return h


def tick(h, *, feedback=True):
    with patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns', return_value=h.clock_ns):
        HW._send_command(h)
    h.clock_ns += 20_000_000
    cmd = h.joint_controller._last_command
    if feedback:
        # Ideal tracking is only a deterministic software input, not a plant model.
        h._q_meas = cmd.pos.copy()
        h._vel_meas = cmd.vel.copy()
    return cmd


def release(h):
    h.active['right_arm'] = False
    # An inactive IK result must never replace the last consumed action.
    h._completed_arm_input = (False, Q + .8)


class Tests(unittest.TestCase):
    def test_release_is_identical_to_continuing_the_same_target_until_settled(self):
        h = controller(); reference = controller()
        max_v = np.zeros(6); max_a = np.zeros(6); max_j = np.zeros(6)
        before_release = None
        for i in range(350):
            if i == 10:
                before_release = h.joint_controller.shaper.v.copy()
                self.assertGreater(np.max(abs(before_release)), .01)
                self.assertGreater(np.max(abs(h._q_meas-GOAL)), .05)
                release(h)
            cmd = tick(h); expected = tick(reference)
            for field in ('pos', 'vel', 'tau', 'kp', 'kd'):
                np.testing.assert_array_equal(getattr(cmd, field), getattr(expected, field))
            np.testing.assert_array_equal(h.recorded, GOAL)
            self.assertFalse(h.joint_controller._holding)
            self.assertIsNone(h._stop_reference)
            max_v = np.maximum(max_v, abs(h.joint_controller.shaper.v))
            max_a = np.maximum(max_a, abs(h.joint_controller.shaper.a))
            if i:
                max_j = np.maximum(max_j, abs(h.joint_controller.shaper.a-previous_a)/.02)
            previous_a = h.joint_controller.shaper.a.copy()
        np.testing.assert_allclose(h._q_meas, GOAL, atol=1e-7)
        np.testing.assert_allclose(cmd.vel, 0., atol=1e-7)
        self.assertTrue(np.all(max_v <= h.joint_controller.shaper.vmax+1e-8))
        self.assertTrue(np.all(max_a <= h.joint_controller.shaper.amax+1e-8))
        self.assertTrue(np.all(max_j <= h.joint_controller.shaper.jmax+1e-6))

    def test_default_policy_still_fast_stops_and_preserves_action(self):
        h = controller(False)
        for _ in range(10):tick(h)
        stop = h._q_meas.copy(); release(h); tick(h)
        self.assertTrue(h.joint_controller._holding)
        np.testing.assert_array_equal(h._stop_reference, stop)
        np.testing.assert_array_equal(h.joint_controller.shaper.v, np.zeros(6))
        np.testing.assert_array_equal(h.recorded, GOAL)

    def test_freeze_interrupts_completion_and_unfreeze_does_not_restart_it(self):
        h = controller()
        for _ in range(10):tick(h)
        release(h); tick(h)
        h._frozen = True; stop = h._q_meas.copy(); tick(h)
        self.assertTrue(h.joint_controller._holding)
        np.testing.assert_array_equal(h.joint_controller.shaper.p, stop)
        np.testing.assert_array_equal(h.joint_controller.shaper.v, np.zeros(6))
        h._frozen = False
        for _ in range(10):tick(h)
        self.assertTrue(h.joint_controller._holding)
        np.testing.assert_array_equal(h.joint_controller.shaper.p, stop)

    def test_a_button_keeps_its_supported_stop(self):
        h = controller()
        for _ in range(10):tick(h)
        release(h); tick(h)
        h._start_return_to_zero(); tick(h)
        self.assertTrue(h._frozen)
        self.assertTrue(h.joint_controller._holding)
        np.testing.assert_array_equal(h.joint_controller.shaper.v, np.zeros(6))

    def test_startup_without_any_follow_does_not_start_retained_goal(self):
        h = controller(); h.active['right_arm'] = False
        for _ in range(10):tick(h)
        self.assertFalse(h._was_following)
        self.assertTrue(h.joint_controller._holding)
        np.testing.assert_array_equal(h.joint_controller.shaper.p, Q)

    def test_repress_during_completion_keeps_existing_trajectory(self):
        h = controller(); reference = controller()
        for i in range(100):
            if i == 10:release(h)
            if i == 20:
                h.active['right_arm'] = True
                h._completed_arm_input = (True, GOAL.copy())
            cmd = tick(h); expected = tick(reference)
            np.testing.assert_array_equal(cmd.pos, expected.pos)
            np.testing.assert_array_equal(cmd.vel, expected.vel)
            np.testing.assert_array_equal(cmd.tau, expected.tau)

    def test_load_fault_still_latches_supported_hold(self):
        h = controller()
        for _ in range(10):tick(h)
        release(h); tick(h)
        h.joint_controller.gravity_support.fail('offline injected model fault')
        tick(h)
        self.assertTrue(h.joint_controller._holding)
        np.testing.assert_array_equal(h.joint_controller.shaper.v, np.zeros(6))


if __name__ == '__main__':
    unittest.main(verbosity=2)
