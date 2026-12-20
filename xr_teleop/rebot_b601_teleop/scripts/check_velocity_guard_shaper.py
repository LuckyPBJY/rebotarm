#!/usr/bin/env python3
"""Offline reference derivative tests; no hardware objects are created."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.reference_shaper import JointReferenceShaper
from rebot_b601_teleop.velocity_guard_shaper import VelocityGuardShaper
from rebot_b601_teleop.joint_controller import JointController
from rebot_b601_teleop import config


class GuardTests(unittest.TestCase):
    def assert_trajectory(self, target_fn, steps=1000, jitter=False, vmax=.9, limits=None):
        v, a, j = config.shaper_limits(vmax)
        if limits is not None:
            a, j = map(lambda value: np.asarray(value, dtype=float), limits)
        s = VelocityGuardShaper(v, a, j, omega=13)
        s.reset(np.zeros(6))
        rng = np.random.default_rng(34)
        t = 0.
        for k in range(steps):
            dt = rng.uniform(.01, .03) if jitter else .02
            old_p, old_v, old_a = s.state
            s.step(target_fn(k, t), dt)
            actual_v = (s.p-old_p)/dt
            actual_a = (s.v-old_v)/dt
            actual_j = (actual_a-old_a)/dt
            np.testing.assert_allclose(actual_v, s.v, atol=1e-10)
            np.testing.assert_allclose(actual_a, s.a, atol=1e-10)
            self.assertTrue(np.all(abs(s.v) <= v+1e-10))
            self.assertTrue(np.all(abs(actual_a) <= a+1e-10))
            self.assertTrue(np.all(abs(actual_j) <= j+1e-8))
            t += dt
        return s

    def test_velocity_boundary_and_settling_both_signs(self):
        for vmax in [.3, .9, 1.]:
            for sign in [-1, 1]:
                s = self.assert_trajectory(lambda k,t: np.full(6, sign*1.5), vmax=vmax)
                np.testing.assert_allclose(s.p, np.full(6, sign*1.5), atol=1e-8)

    def test_reversals_and_period_jitter(self):
        self.assert_trajectory(lambda k,t: np.full(6, 1.5 if (k//60)%2 else -1.5), jitter=True)

    def test_random_target_jumps(self):
        rng = np.random.default_rng(41)
        targets = rng.uniform(-2, 2, (1000,6))
        self.assert_trajectory(lambda k,t: targets[k], jitter=True)

    def test_softer_limits_with_jitter_and_reversals(self):
        limits = ([5,5,5,3,3,3], [100,100,100,50,50,50])
        self.assert_trajectory(lambda k,t: np.full(6, 1.5 if (k//60)%2 else -1.5),
                               vmax=.75, limits=limits, jitter=True)

    def test_arm_limit_vectors_and_fast_stop(self):
        jc=JointController(6, vmax=.75, amax=[5,5,5,3,3,3], jmax=[100,100,100,50,50,50],
                           smooth_velocity_limit=True, enable_hold_transfer=True)
        jc.reset(np.zeros(6));jc.set_tracking_motion(True)
        for _ in range(30):jc.step(np.ones(6),np.zeros(6),.02,np.zeros(6))
        np.testing.assert_array_equal(jc.shaper.amax,[5,5,5,3,3,3])
        np.testing.assert_array_equal(jc.shaper.jmax,[100,100,100,50,50,50])
        jc.enter_hold(np.zeros(6))
        cmd=jc.step(np.zeros(6),np.zeros(6),.02,np.zeros(6))
        np.testing.assert_array_equal(cmd.vel,np.zeros(6))
        np.testing.assert_array_equal(cmd.pos,np.zeros(6))
        for limits in ([1,2], [1,1,1,1,1,0], [float('nan')]):
            with self.assertRaises(ValueError):JointController(6,amax=limits)

    def test_legacy_hard_clip_regression_is_detectable(self):
        s = JointReferenceShaper([.9], [8], [200], omega=13)
        s.reset([0]); prev_a = 0.; peak = 0.
        for _ in range(100):
            old_v = s.v.copy();s.step([1.5],.02)
            actual_a = float((s.v-old_v)[0]/.02)
            peak = max(peak, abs(actual_a-prev_a)/.02);prev_a=actual_a
        self.assertGreater(peak, 300.)

    def test_arm_handoff_still_stops_immediately(self):
        jc = JointController(6, smooth_velocity_limit=True, enable_hold_transfer=True)
        q = np.full(6,-.2);jc.reset(q)
        jc.set_tracking_motion(True)
        for _ in range(30):jc.step(np.full(6,.8),q,.02,np.zeros(6))
        jc.enter_hold(q)
        np.testing.assert_array_equal(jc.shaper.v,np.zeros(6))
        np.testing.assert_array_equal(jc.shaper.a,np.zeros(6))
        jc.step(q,q,.02,np.zeros(6))
        jc.resume_tracking(q)
        for _ in range(100):
            cmd=jc.step(np.full(6,.5),q,.02,np.zeros(6))
            np.testing.assert_allclose(cmd.pos,q,atol=1e-12)
            np.testing.assert_array_equal(cmd.vel,np.zeros(6))
        jc.set_tracking_motion(True)
        for _ in range(10):cmd=jc.step(np.full(6,.5),q,.02,np.zeros(6))
        self.assertTrue(np.all(cmd.pos>q))

    def test_default_still_legacy_for_gripper_and_arm(self):
        for n in [1,6]:
            jc=JointController(n)
            self.assertIs(type(jc.shaper),JointReferenceShaper)

    def test_invalid_inputs_do_not_poison_state(self):
        s=VelocityGuardShaper([.9],[8],[200],omega=13);s.reset([0.])
        for dt in [0.,-1.,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):s.step([1.],dt)
        with self.assertRaises(ValueError):s.step([float('nan')],.02)
        np.testing.assert_array_equal(s.p,[0.])


if __name__ == '__main__':
    unittest.main(verbosity=2)
