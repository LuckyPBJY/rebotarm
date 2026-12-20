#!/usr/bin/env python3
"""Optional offline trajectory tests; no devices, runtime dependency, or profile changes."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

if '--deps-dir' in sys.argv:
    i = sys.argv.index('--deps-dir')
    sys.path.insert(0, str(Path(sys.argv[i+1]).resolve()))
    del sys.argv[i:i+2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import JointController
from rebot_b601_teleop.synchronized_reference_shaper import (
    SynchronizedReferenceShaper as Shaper, TrajectoryPlanningError, trajectory_position_bounds)
from rebot_b601_teleop.velocity_guard_shaper import VelocityGuardShaper


def shaper(n=6, **kw):
    return Shaper([.6]*n, [1.5]*min(n, 3)+[1.25]*max(n-3, 0),
                  [100.]*min(n, 3)+[50.]*max(n-3, 0), **kw)


class Tests(unittest.TestCase):
    def test_random_targets_jitter_and_continuous_motion_limits(self):
        for tau, max_tau in ((0., None), (.04, None), (.08, None), (.04, .2)):
            s = shaper(lower=[-1.]*6, upper=[1.]*6,
                       synchronization='time', target_filter_tau=tau, target_filter_tau_max=max_tau)
            s.reset(np.zeros(6))
            rng = np.random.default_rng(100)
            for _ in range(1200):
                dt = rng.uniform(.012, .028)
                p0, v0, a0 = s.state
                s.step(rng.uniform(-2, 2, 6), dt)
                self.assertTrue(np.all(abs(s.p) <= 1.+1e-9))
                self.assertTrue(np.all(abs(s.p-p0) <= s.vmax*dt+1e-9))
                self.assertTrue(np.all(abs(s.v) <= s.vmax+1e-9))
                self.assertTrue(np.all(abs(s.a) <= s.amax+1e-9))
                self.assertTrue(np.all(abs(s.v-v0) <= s.amax*dt+1e-9))
                self.assertTrue(np.all(abs(s.a-a0) <= s.jmax*dt+1e-7))

    def test_fixed_phase_compatible_step_follows_joint_line_and_settles(self):
        target = np.array([.4, -.5, .15, -.3, .2, .05])
        # Proportional limits give Ruckig an exactly phase-compatible problem.
        scale = abs(target)/.5
        s = Shaper(.6*scale, 1.5*scale, 100.*scale, synchronization='phase')
        s.reset(np.zeros(6))
        for _ in range(250):
            s.step(target, .02)
            self.assertLess(np.ptp(s.p/target), 1e-8)
        np.testing.assert_allclose(s.p, target, atol=1e-9)
        np.testing.assert_allclose(s.v, 0., atol=1e-9)
        np.testing.assert_allclose(s.a, 0., atol=1e-9)

    def test_unchanged_target_reuses_the_accepted_plan(self):
        s = shaper(1)
        s.reset([0.]);s.step([1.], .02)
        s._otg = SimpleNamespace(validate_input=lambda *a: self.fail('Unnecessary replanning'))
        s.step([1.], .02)
        self.assertFalse(s.last_diagnostic['replanned'])
        self.assertFalse(s.last_diagnostic['fallback'])

    def test_failed_plan_continues_old_valid_plan_and_stops_at_its_end(self):
        s = shaper(1)
        s.reset([0.]);s.step([.2], .02)
        previous, elapsed = s._cache, s._elapsed
        expected = previous.at_time(elapsed+.02)
        s._otg = SimpleNamespace(validate_input=lambda *a: True, calculate=lambda *a: -110)
        s.step([-.2], .02)
        for actual, value in zip(s.state, expected):
            np.testing.assert_allclose(actual, value, atol=1e-12)
        self.assertEqual(s.fallback_count, 1)
        for _ in range(500):
            s.step([-.2], .02)
        np.testing.assert_allclose(s.p, [.2], atol=1e-10)
        np.testing.assert_allclose(s.v, 0., atol=1e-10)
        np.testing.assert_allclose(s.a, 0., atol=1e-10)
        self.assertEqual(s._elapsed, previous.duration)

    def test_failed_plan_cannot_continue_an_invalid_cache(self):
        s = shaper(1)
        s.reset([0.]);s.step([.2], .02)
        s.p += .01
        before = s.p.copy()
        s._otg = SimpleNamespace(validate_input=lambda *a: True, calculate=lambda *a: -110)
        with self.assertRaises(TrajectoryPlanningError):
            s.step([-.2], .02)
        np.testing.assert_array_equal(s.p, before)

    def test_infeasible_position_braking_is_explicit_not_a_position_jump(self):
        s = shaper(1, lower=[-1.], upper=[1.])
        s.reset([.99], v=[.4])
        before = s.state
        with self.assertRaises(TrajectoryPlanningError):
            s.step([-.5], .02)
        for actual, expected in zip(s.state, before):
            np.testing.assert_array_equal(actual, expected)

    def test_polynomial_extrema_include_interior_velocity_zero(self):
        s = shaper(1)
        s.reset([.99], v=[.4]);s.step([-.5], .02)
        lower, upper = trajectory_position_bounds(s._cache)
        dense = np.array([s._cache.at_time(t)[0] for t in np.linspace(0, s._cache.duration, 10000)])
        self.assertGreater(upper[0], 1.04)
        self.assertGreaterEqual(upper[0]+1e-10, dense[:, 0].max())
        self.assertLessEqual(lower[0]-1e-10, dense[:, 0].min())

    def test_invalid_inputs_and_configuration_do_not_poison_state(self):
        s = shaper(1);s.reset([0.])
        for dt in (0., -1., np.nan, np.inf, .5):
            with self.assertRaises(ValueError):s.step([.1], dt)
        for target in ([np.nan], [np.inf], [1., 2.]):
            with self.assertRaises(ValueError):s.step(target, .02)
        np.testing.assert_array_equal(s.p, [0.])
        for tau in (-1., np.nan):
            with self.assertRaises(ValueError):shaper(target_filter_tau=tau)
        for args in (([0.], [.6], [1.]), ([.6], [-1.], [100.])):
            with self.assertRaises(ValueError):Shaper(*args)
        with self.assertRaises(ValueError):s.reset([0.], v=[.6], a=[1.])

    def test_reset_clears_old_trajectory_and_filtered_target(self):
        s = shaper(1, target_filter_tau=.04)
        s.reset([0.])
        for _ in range(50):s.step([.8], .02)
        s.sync_to([-.5])
        self.assertIsNone(s._cache)
        np.testing.assert_array_equal(s.effective_target, [-.5])
        for _ in range(20):s.step([-.5], .02)
        np.testing.assert_array_equal(s.p, [-.5])
        np.testing.assert_array_equal(s.v, [0.])

    def test_input_filter_uses_targets_without_mutating_the_source(self):
        s = shaper(1, target_filter_tau=.04);s.reset([0.])
        goal = np.array([.1]);s.step(goal, .02)
        np.testing.assert_array_equal(goal, [.1])
        self.assertGreater(s.effective_target[0], 0.)
        self.assertLess(s.effective_target[0], .1)

    def test_fast_hold_support_transfer_and_reengagement_still_work(self):
        for tau in (0., .04):
            jc = JointController(6, kp=33, kd=[20,20,20,2,2,2], ki=0, vmax=.6,
                amax=[1.5]*3+[1.25]*3, jmax=[100.]*3+[50.]*3, friction_comp=False,
                joint_lower=C.ARM_LOWER, joint_upper=C.ARM_UPPER,
                smooth_velocity_limit=True, continuous_limit_guard=True, enable_hold_transfer=True)
            jc.shaper = shaper(lower=C.ARM_LOWER, upper=C.ARM_UPPER,
                               synchronization='time', target_filter_tau=tau)
            q = np.array([.2, -1., -.8, .2, 0., .1]);jc.reset(q)
            target = q+np.array([.1, -.1, -.1, .1, .1, .1]);jc.set_tracking_motion(True)
            for _ in range(30):before = jc.step(target, q, .02, np.zeros(6))
            support = before.kp*(before.pos-q)+before.tau
            jc.enter_hold(q);after = jc.step(q, q, .02, np.zeros(6))
            np.testing.assert_array_equal(after.vel, np.zeros(6))
            np.testing.assert_allclose(after.tau, support, atol=1e-9)
            jc.resume_tracking(q)
            for _ in range(30):
                cmd = jc.step(target, q, .02, np.zeros(6))
                np.testing.assert_allclose(cmd.pos, q, atol=1e-12)
                np.testing.assert_allclose(cmd.vel, 0., atol=1e-12)
            jc.set_tracking_motion(True)
            for _ in range(10):cmd = jc.step(target, q, .02, np.zeros(6))
            self.assertGreater(np.linalg.norm(cmd.pos-q), 0.)

    def test_current_limit_ramp_has_less_extra_lag(self):
        delays = []
        for s in (VelocityGuardShaper([.6], [1.5], [100.], omega=7.5),
                  shaper(1, synchronization='time', target_filter_tau=.04)):
            s.reset([0.]);lag = []
            for k in range(1, 501):
                s.step([.1*k*.02], .02)
                if k > 300:lag.append((.1*k*.02-s.p[0])/.1)
            delays.append(np.mean(lag))
        self.assertLess(delays[1], delays[0]*.5)

    def test_adaptive_target_filter_reduces_quiet_noise_without_buttons(self):
        for seed in (912, 1452):
            rng = np.random.default_rng(seed)
            targets = rng.normal(0., .001, (1000, 6))
            deviations = []
            for max_tau in (None, .2):
                s = shaper(synchronization='time', target_filter_tau=.04,
                           target_filter_tau_max=max_tau)
                s.reset(np.zeros(6));positions = []
                for target in targets:
                    s.step(target, .02);positions.append(s.p.copy())
                deviations.append(np.std(positions[300:], axis=0))
            self.assertLess(np.mean(deviations[1]), .9*np.mean(deviations[0]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
