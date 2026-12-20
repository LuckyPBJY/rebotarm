#!/usr/bin/env python3
"""Independent momentum checks of the readback-constrained offline model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from adaptive_friction_integration import adaptive_solver, adaptive_trajectory
from check_timed_friction_rollout import fixture
from drive_constrained_elastic import DriveConstrainedElasticPlant


QUERY = Path(__file__).resolve().parents[1] / 'xr_teleop/rebot_b601_teleop/logs/readonly_motor_parameters_20261109_query_01/query_result.json'


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory(); cls.lib, _ = adaptive_solver(Path(cls.directory.name))
        cls.plant = DriveConstrainedElasticPlant(cls.lib, QUERY)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def parameters(self, scale=1.):
        return np.array([np.log(scale), 0., 0., np.log(1e-20), np.log(.02),
            np.log(1e-20), 0., 0., np.log(2000.), np.log(.2)])

    def test_motor_and_load_angular_momentum_matches_constant_external_torque(self):
        c = fixture(); c['command'] = np.array([[0., 0., 0., 0., 1.]])
        c['tau'] = np.zeros_like(c['q']); c['nonlinear'] = np.zeros_like(c['q'])
        for scale in (.5, 1., 2.):
            parameters = self.parameters(scale)
            encoded = self.plant.solver_parameters(c, parameters)
            states, _ = adaptive_trajectory(self.lib, c, encoded, statistics=True)
            jm, jl = self.plant.reflected_inertia, .2 * scale
            weighted_q = (jm * states[:, 0] + jl * states[:, 2]) / (jm + jl)
            weighted_v = (jm * states[:, 1] + jl * states[:, 3]) / (jm + jl)
            np.testing.assert_allclose(weighted_q, .5 * c['t'] ** 2 / (jm + jl), atol=1e-9)
            np.testing.assert_allclose(weighted_v, c['t'] / (jm + jl), atol=1e-9)

    def test_rotor_parameter_is_fixed_when_link_inertia_changes(self):
        c = fixture(); values = []
        for scale in (.5, 1., 2.):
            p = self.plant.solver_parameters(c, self.parameters(scale))
            total = .2 * np.exp(p[0]); motor = total * p[8]; load = total * (1. - p[8])
            self.assertAlmostEqual(motor, self.plant.reflected_inertia, places=14)
            self.assertAlmostEqual(load, .2 * scale, places=14)
            values.append(total)
        self.assertGreater(values[-1], values[0])

    def test_failed_query_cannot_become_a_parameter_constraint(self):
        p = Path(self.directory.name) / 'failed_query.json'
        p.write_text(json.dumps(dict(readonly_parameter_query_complete=False, error='missing reply')))
        with self.assertRaises(ValueError):
            DriveConstrainedElasticPlant(self.lib, p)


if __name__ == '__main__':
    unittest.main(verbosity=2)
