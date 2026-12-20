#!/usr/bin/env python3
"""Analytic checks of the offline bristle solver, never motor APIs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fit_bristle_friction_model import solver, rollout
from check_timed_friction_rollout import fixture


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.lib, _ = solver(Path(cls.directory.name))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_constant_speed_matches_closed_form_force_integral(self):
        dq, dt = np.full(10, .01), np.full(10, .1); actual = np.empty(10)
        self.lib.bristle_intervals(10, dq, dt, 1., .5, .2, 100., .2, 0., actual)
        limit = 1. + .5 * np.exp(-(.1 / .2) ** 2)
        distance = 100. * .1 / limit
        expected = limit + (.2 - limit) * -np.expm1(-distance) / distance
        self.assertAlmostEqual(np.mean(actual), expected, places=12)

    def test_displacement_history_changes_reversal_force(self):
        dt = np.full(2, .1); history = np.array([.01, -.01]); result = np.empty(2)
        self.lib.bristle_intervals(2, history, dt, 1., 0., .02, 100., 0., 0., result)
        virgin = np.empty(1)
        self.lib.bristle_intervals(1, np.array([-.01]), np.array([.1]), 1., 0., .02, 100., 0., 0., virgin)
        self.assertGreater(result[1], virgin[0])

    def test_static_equilibrium_has_no_artificial_motion(self):
        c = fixture(); c['command'] = np.array([[0., 0., 0., 0., .6]])
        c['tau'] = np.zeros_like(c['q']); c['tau'][:, 2] = .6
        c['nonlinear'] = np.zeros_like(c['q'])
        q, v = rollout(self.lib, c, [1., 0., 1., 1., .02, 200., 0.])
        self.assertLess(np.ptp(q), 1e-12)
        self.assertLess(np.ptp(v), 1e-12)

    def test_forward_integration_converges_with_smaller_step(self):
        c = fixture(); c['tau'] = np.zeros_like(c['q']); c['nonlinear'] = np.zeros_like(c['q'])
        parameters = [1., 0., 100., 1., .02, 200., 0.]
        q, _ = rollout(self.lib, c, parameters, step=.001)
        fine, _ = rollout(self.lib, c, parameters, step=.00025)
        reference, _ = rollout(self.lib, c, parameters, step=.0000625)
        self.assertLessEqual(np.sqrt(np.mean((fine - reference) ** 2)), np.sqrt(np.mean((q - reference) ** 2)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
