#!/usr/bin/env python3
"""Analytic integration/command-clock checks; synthetic fixtures, no hardware."""
import math
import unittest

import numpy as np

from fit_timed_friction_model import POSITION_CODE, VELOCITY_CODE, rollout
from audit_native_actuator_response import wire_value


def fixture(*, mass=.2, steps=None, times=None):
    t = np.arange(0., 1.00001, .01) if times is None else np.array(times)
    q = np.zeros((len(t), 6)); q[:, 2] = -POSITION_CODE / 2.
    v = np.zeros_like(q); v[:, 2] = -VELOCITY_CODE / 2.
    return dict(t=t, q=q, v=v, mass=np.broadcast_to(np.eye(6) * mass, (len(t), 6, 6)),
                gravity_coefficients=[0., 0.], command_t=np.array([-.1] if steps is None else steps),
                command=np.array([[.1, 0., 10., 1., 0.]]))


class Tests(unittest.TestCase):
    def test_matches_analytic_pd_trajectory_and_converges(self):
        c = fixture(); t = c['t']; omega = math.sqrt(10. / .2)
        decay = 1. / (.2 * 2.); wd = math.sqrt(omega ** 2 - decay ** 2)
        expected_q = .1 * (1 - np.exp(-decay * t) * (np.cos(wd * t) + decay / wd * np.sin(wd * t)))
        expected_v = .1 * omega ** 2 / wd * np.exp(-decay * t) * np.sin(wd * t)
        expected_q = wire_value(expected_q, -12.5, 12.5, 16)
        expected_v = wire_value(expected_v, -10., 10., 12)
        q, v = rollout(c, [1., 0., 0., 0., 0.], .02)
        fine_q, fine_v = rollout(c, [1., 0., 0., 0., 0.], .02, substep=.00025)
        self.assertLess(max(abs(q - expected_q)), .001)
        self.assertLess(max(abs(v - expected_v)), .006)
        self.assertLess(np.sqrt(np.mean((fine_q - expected_q) ** 2)), np.sqrt(np.mean((q - expected_q) ** 2)))

    def test_actual_command_epoch_is_respected(self):
        change = .1234567
        c = fixture(steps=[-.1, change]); c['command'] = np.array([[0., 0., 10., 1., 0.], [.1, 0., 10., 1., 0.]])
        q, _ = rollout(c, [1., 0., 0., 0., 0.], .02)
        self.assertTrue(np.all(abs(q[c['t'] <= .12]) <= POSITION_CODE))
        self.assertGreater(q[c['t'] >= .3][0], .02)

    def test_asymmetric_static_threshold_uses_impending_direction_at_rest(self):
        for torque, should_move in ((.9, False), (1.5, True), (-1.5, False), (-2.5, True)):
            with self.subTest(torque=torque):
                c = fixture(); c['command'] = np.array([[0., 0., 0., 0., torque]])
                q, _ = rollout(c, [1., 0., .4, .6, 1.6, 0.], .02)
                if should_move:
                    self.assertGreater(abs(q[-1]), .01)
                else:
                    self.assertLessEqual(abs(q[-1]), POSITION_CODE)

    def test_constant_kinetic_force_matches_analytic_velocity(self):
        c = fixture(); c['command'] = np.array([[0., 0., 0., 2., 6.]])
        _, v = rollout(c, [1., 0., 1., 0., 1.], .02)
        expected = 5. / 3. * (1 - np.exp(-3. * c['t'] / .2))
        self.assertLess(max(abs(v - expected)), .008)


if __name__ == '__main__':
    unittest.main(verbosity=2)
