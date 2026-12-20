#!/usr/bin/env python3
import unittest
import numpy as np
from audit_velocity_displacement_consistency import held_integral, interval_speed_lower_bound, fit_gain_and_host_shift


class Checks(unittest.TestCase):
    def test_exact_held_integral_on_irregular_epochs_and_endpoints(self):
        result = held_integral([0, .03, .08, .1], [2, -1, 4, 99], [0, .01, .03, .05, .08, .09, .1])
        np.testing.assert_allclose(result, [0, .02, .06, .04, .01, .05, .09], atol=1e-15)

    def test_no_extrapolation_or_duplicate_epochs(self):
        for t, v, points in [([0, 1], [1, 1], [-.01]), ([0, 1], [1, 1], [1.01]),
                             ([0, 0], [1, 1], [0]), ([0, 1], [1, np.nan], [.5])]:
            with self.assertRaises(ValueError):
                held_integral(t, v, points)

    def test_speed_bound_uses_both_endpoint_budgets_and_has_sign_symmetry(self):
        for displacement in (.01, -.01):
            self.assertAlmostEqual(interval_speed_lower_bound(displacement, 2, 2.04, .001, .01), .008 / .06)
        self.assertEqual(interval_speed_lower_bound(.001, 0, 1, .001), 0.)

    def test_invalid_speed_bound_budgets_rejected(self):
        for arguments in [(.1, 1, 1), (.1, 0, 1, -.1), (.1, 0, 1, 0, -.01)]:
            with self.assertRaises(ValueError):
                interval_speed_lower_bound(*arguments)

    def test_held_out_positions_do_not_select_scale_or_timing(self):
        t = np.arange(0, 5, .01); v = .08 * np.sin(5 * t) + .04 * np.cos(9 * t)
        begin = np.arange(.1, 4.6, .08); end = begin + .08
        displacement = 1.1 * (held_integral(t, v, end + .005) - held_integral(t, v, begin + .005)) + .002 * (end - begin)
        training = begin < 2.5; moving = np.ones(len(begin), bool)
        first = fit_gain_and_host_shift(t, v, begin, end, displacement, training, moving)
        contaminated = displacement.copy(); contaminated[~training] += .01
        second = fit_gain_and_host_shift(t, v, begin, end, contaminated, training, moving)
        for key in ('selected_host_shift_s', 'selected_velocity_gain', 'selected_velocity_bin_bias_rad_s'):
            self.assertAlmostEqual(first[key], second[key], places=12)
        self.assertAlmostEqual(first['selected_host_shift_s'], .005, places=12)
        self.assertAlmostEqual(first['selected_velocity_gain'], 1.1, places=10)
        self.assertLess(first['last_four_held_out']['displacement_residual_rms_deg'], 1e-10)
        self.assertGreater(second['last_four_held_out']['displacement_residual_rms_deg'], .5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
