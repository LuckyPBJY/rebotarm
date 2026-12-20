#!/usr/bin/env python3
import unittest
from audit_static_transmission_identifiability import minimum_motor_static_capacity as lower


class Checks(unittest.TestCase):
    def test_static_motor_torque_range_cannot_exceed_two_capacities(self):
        self.assertEqual(lower(3., 0., 0., 1000.), 1.5)

    def test_elastic_load_variation_reduces_motor_friction_requirement(self):
        self.assertAlmostEqual(lower(3., .0001, .0009, 1000.), 1.)
        self.assertEqual(lower(3., .0001, .0009, 4000.), 0.)

    def test_both_endpoint_errors_and_output_gain_are_accounted_for(self):
        # Relative position range: .0001+.0002+(.0006+.0002)/.8=.0013.
        self.assertAlmostEqual(lower(3., .0001, .0006, 1000., .8, .0001, .0001, .1), .75)

    def test_invalid_error_budgets_are_rejected(self):
        for args in [(3, 0, 0, -1), (3, 0, 0, 1, 0), (3, 0, 0, 1, 1, -.1)]:
            with self.assertRaises(ValueError):
                lower(*args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
