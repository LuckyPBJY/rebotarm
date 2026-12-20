#!/usr/bin/env python3
"""Check local diagnostic provenance and absence of measurement forcing."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pinocchio as pin

from audit_local_torque_replay import local_capture, torque_driven
from fit_timed_friction_model import load
from adaptive_friction_integration import adaptive_solver, adaptive_trajectory
from fit_hybrid_stiction_model import solver, trajectory
from validate_frozen_post_stop_models import encode_parameters


BASE = Path(__file__).resolve().parents[1] / 'xr_teleop/rebot_b601_teleop/logs'
DIAGNOSIS = BASE / 'dense_feedback_trial_20261109_172252/diagnosis'


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load(BASE / 'traced_joint_identification_20261109_132840', post_stop_s=2.)
        cls.local, cls.begin, cls.end = local_capture(cls.original)

    def test_local_observations_are_exact_original_rows(self):
        for name in ('q', 'v', 'tau', 'ns'):
            np.testing.assert_array_equal(self.local[name], self.original[name][self.begin:self.end])

    def test_local_gravity_uses_the_actual_initial_pose(self):
        manifest = json.loads((Path(self.original['folder']) / 'manifest.json').read_text())
        plan = json.loads(Path(manifest['source_plan']).read_text())
        model = pin.buildModelFromUrdf(plan['urdf_path']); data = model.createData()
        gcos, gsin = self.local['gravity_coefficients']
        for angle in (-.2, .05, .3):
            q = np.r_[self.local['q'][0], 0., 0.]; q[2] += angle
            reference = pin.computeGeneralizedGravity(model, data, q)[2]
            self.assertAlmostEqual(gcos * np.cos(angle) + gsin * np.sin(angle), reference, places=11)

    def test_torque_input_contains_original_samples_and_zero_feedback_gains(self):
        driven = torque_driven(self.local, self.original, self.begin, self.end, .01)
        first = max(0, self.begin - 10)
        np.testing.assert_array_equal(driven['command'][:, 4], self.original['tau'][first:self.end, 2])
        np.testing.assert_array_equal(driven['command'][:, :4], 0.)
        for name in ('q', 'v', 'tau', 'ns'):
            np.testing.assert_array_equal(driven[name], self.local[name])

    def test_later_observed_q_v_cannot_force_either_model(self):
        driven = torque_driven(self.local, self.original, self.begin, self.end, 0.)
        adversarial = copy.deepcopy(driven)
        # Test-only adversarial copies, never modifications of capture files.
        adversarial['q'][1:] += 5.; adversarial['v'][1:] += 20.
        with tempfile.TemporaryDirectory() as d:
            hybrid, _ = solver(Path(d)); adaptive, _ = adaptive_solver(Path(d))
            h = np.array(json.loads((DIAGNOSIS / 'hybrid_stiction_post_stop/review.json').read_text())['parameters'])
            b = encode_parameters(json.loads((DIAGNOSIS / 'adaptive_forward_bristle_post_stop/review.json').read_text())['parameters'])
            h[-1] = 0.; b[7] = 0.
            for run in (lambda c: trajectory(hybrid, c, h), lambda c: adaptive_trajectory(adaptive, c, b)):
                actual, altered = run(driven), run(adversarial)
                for a, z in zip(actual, altered):
                    np.testing.assert_array_equal(a, z)


if __name__ == '__main__':
    unittest.main(verbosity=2)
