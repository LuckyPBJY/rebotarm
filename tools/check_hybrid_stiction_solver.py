#!/usr/bin/env python3
"""Analytic mode-switch checks; these do not qualify the physical hypothesis."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fit_hybrid_stiction_model import solver, trajectory
from fit_timed_friction_model import POSITION_CODE, VELOCITY_CODE


class HybridChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.lib, _ = solver(Path(cls.directory.name))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def capture(self, forces, epochs):
        t = np.linspace(0., 1., 101)
        commands = np.zeros((len(forces), 5)); commands[:, 4] = forces
        return dict(t=t, command_t=np.array(epochs), command=commands,
            q=np.full((len(t), 6), -POSITION_CODE / 2),
            v=np.full((len(t), 6), -VELOCITY_CODE / 2),
            mass=np.tile(np.eye(6), (len(t), 1, 1)), gravity_coefficients=[0., 0.])

    def test_subthreshold_static_balance_both_signs(self):
        for drive in (-2., 2.):
            q, v = trajectory(self.lib, self.capture([drive], [-.1]), [1., 0., 1., 2., 2., 0., 0.])
            np.testing.assert_array_equal(v, 0.)
            np.testing.assert_array_equal(q, 0.)

    def test_breakaway_uses_kinetic_force_both_signs(self):
        for drive in (-4., 4.):
            c = self.capture([drive], [-.1]); acceleration = np.sign(drive) * 3.
            q, v = trajectory(self.lib, c, [1., 0., 1., 2., 2., 0., 0.], step=.0001)
            np.testing.assert_allclose(v, acceleration * c['t'], atol=1e-9)
            np.testing.assert_allclose(q, .5 * acceleration * c['t'] ** 2, atol=.000151)

    def test_command_boundary_preserves_sticking_until_breakaway(self):
        c = self.capture([2., 4.], [-.1, .5])
        q, v = trajectory(self.lib, c, [1., 0., 1., 2., 2., 0., 0.], step=.0001)
        np.testing.assert_array_equal(v[c['t'] <= .5], 0.)
        np.testing.assert_allclose(v, 3 * np.maximum(c['t'] - .5, 0.), atol=1e-9)

    def test_half_step_convergence_after_breakaway(self):
        c = self.capture([2., 4.], [-.1, .5]); p = [1., 0., 1., 2., 2., 2., 0.]
        coarse = trajectory(self.lib, c, p, step=.0002)
        fine = trajectory(self.lib, c, p, step=.0001)
        self.assertLess(float(np.max(abs(coarse - fine))), .0002)


if __name__ == '__main__':
    unittest.main()
