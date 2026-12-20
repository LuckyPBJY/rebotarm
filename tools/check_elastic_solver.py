#!/usr/bin/env python3
"""Offline analytic/limit tests of the two-inertia numerical hypothesis."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_timed_friction_rollout import fixture
from fit_bristle_friction_model import solver
from forward_fit_bristle_model import trajectory


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory(); cls.lib, _ = solver(Path(cls.directory.name), elastic=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_rigid_transmission_limit_matches_rigid_model(self):
        c = fixture(); c['tau'] = np.zeros_like(c['q']); c['nonlinear'] = np.zeros_like(c['q'])
        # Negligible bristle stiffness isolates the independently testable
        # linear two-inertia/rigid-inertia limit.
        base = np.array([0., 0., 0., -100., np.log(.02), -100., 0., 0.])
        elastic = np.r_[base, .1, np.log(1e8), np.log(.2)]
        q, v = trajectory(self.lib, c, base, step=.0001)
        eq, ev = trajectory(self.lib, c, elastic, step=.0001)
        np.testing.assert_allclose(eq, q, atol=2e-6, rtol=0)
        np.testing.assert_allclose(ev, v, atol=2e-5, rtol=0)

    def test_static_load_and_friction_equilibrium_remain_stationary(self):
        c = fixture(); c['command'] = np.array([[0., 0., 0., 0., 1.3]])
        c['tau'] = np.zeros_like(c['q']); c['tau'][:, 2] = 1.3
        c['nonlinear'] = np.zeros_like(c['q'])
        parameters = np.array([0., 1., 0., 0., np.log(.02), np.log(200.), 0., 0., .1, np.log(1000.), np.log(.2)])
        q, v, load = trajectory(self.lib, c, parameters, include_load=True)
        np.testing.assert_allclose(q, 0., atol=1e-9)
        np.testing.assert_allclose(v, 0., atol=1e-9)
        np.testing.assert_allclose(load, -.001, atol=1e-9)

    def test_step_refinement_reduces_integration_error(self):
        c = fixture(); c['tau'] = np.zeros_like(c['q']); c['nonlinear'] = np.zeros_like(c['q'])
        parameters = np.array([0., 0., 0., 0., np.log(.02), np.log(200.), 0., 0., .1, np.log(1000.), np.log(.2)])
        q, _ = trajectory(self.lib, c, parameters, step=.001)
        fine, _ = trajectory(self.lib, c, parameters, step=.00025)
        reference, _ = trajectory(self.lib, c, parameters, step=.0000625)
        self.assertLess(np.sqrt(np.mean((fine - reference) ** 2)), np.sqrt(np.mean((q - reference) ** 2)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
