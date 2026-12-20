#!/usr/bin/env python3
"""Analytic tests for independent adaptive integration; synthetic data only."""
import math
import unittest

import numpy as np

from check_timed_friction_rollout import fixture
from reference_friction_integration import integrate


class Tests(unittest.TestCase):
    def test_analytic_pd_response(self):
        c = fixture(); c['tau'] = np.zeros_like(c['q']); c['nonlinear'] = np.zeros_like(c['q'])
        coefficients = [1., 0., 1., 0., .02, 0., 0., 0.]
        y, _ = integrate(c, coefficients, rtol=1e-10)
        t = c['t']; omega = math.sqrt(10. / .2); decay = 2.5; wd = math.sqrt(omega ** 2 - decay ** 2)
        q = .1 * (1 - np.exp(-decay * t) * (np.cos(wd * t) + decay / wd * np.sin(wd * t)))
        v = .1 * omega ** 2 / wd * np.exp(-decay * t) * np.sin(wd * t)
        np.testing.assert_allclose(y[:, 0], q, atol=1e-10, rtol=0)
        np.testing.assert_allclose(y[:, 1], v, atol=1e-9, rtol=0)

    def test_loaded_equilibrium(self):
        c = fixture(); c['command'] = np.array([[0., 0., 0., 0., 1.3]])
        c['tau'] = np.zeros_like(c['q']); c['tau'][:, 2] = 1.3; c['nonlinear'] = np.zeros_like(c['q'])
        for elastic in (False, True):
            with self.subTest(elastic=elastic):
                coefficients = [1., 1., 1., 1., .02, 200., 0., 0.]
                if elastic: coefficients += [.1, 1000., .2]
                y, _ = integrate(c, coefficients, elastic=elastic)
                np.testing.assert_allclose(y[:, 0], 0., atol=1e-10)
                np.testing.assert_allclose(y[:, 1], 0., atol=1e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
