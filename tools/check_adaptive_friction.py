#!/usr/bin/env python3
"""Independent analytic and Radau checks of fast adaptive offline dynamics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from adaptive_friction_integration import adaptive_solver, adaptive_trajectory
from reference_friction_integration import integrate
from check_timed_friction_rollout import fixture


def encoded(values):
    return np.r_[np.log(values[0]), values[1], np.log(values[2:6]), values[6:8],
                 *([values[8], np.log(values[9]), np.log(values[10])] if len(values) == 11 else [])]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory(); cls.lib, _ = adaptive_solver(Path(cls.directory.name))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def compare(self, parameters, elastic=False):
        c = fixture(); c['tau'] = np.zeros_like(c['q']); c['nonlinear'] = np.zeros_like(c['q'])
        actual, counts = adaptive_trajectory(self.lib, c, encoded(parameters), statistics=True)
        reference, _ = integrate(c, parameters, elastic=elastic, rtol=1e-10)
        np.testing.assert_allclose(actual, reference, atol=2e-7, rtol=0)
        self.assertGreater(counts['accepted_steps'], 0)

    def test_linear_pd_matches_independent_reference(self):
        self.compare([1., 0., 1., 1e-30, .02, 1e-30, 0., 0.])

    def test_rigid_stiff_friction_matches_independent_reference(self):
        self.compare([.1, 0., 1., 1.5, .02, 10000., 0., 0.])

    def test_elastic_stiff_friction_matches_independent_reference(self):
        self.compare([.1, 0., 1., 1.5, .02, 10000., 0., 0., .05, 2000., .2], elastic=True)

    def test_loaded_equilibrium_does_not_move(self):
        c = fixture(); c['command'] = np.array([[0., 0., 0., 0., 1.3]])
        c['tau'] = np.zeros_like(c['q']); c['tau'][:, 2] = 1.3; c['nonlinear'] = np.zeros_like(c['q'])
        parameters = [1., 1., 1., 1., .02, 200., 0., 0., .1, 1000., .2]
        actual, _ = adaptive_trajectory(self.lib, c, encoded(parameters), statistics=True)
        np.testing.assert_allclose(actual[:, 0], 0., atol=1e-9)
        np.testing.assert_allclose(actual[:, 1], 0., atol=1e-9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
