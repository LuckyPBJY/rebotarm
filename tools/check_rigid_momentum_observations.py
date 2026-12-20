#!/usr/bin/env python3
import unittest
from audit_rigid_momentum_observations import required_extra_drive


class Checks(unittest.TestCase):
    def test_exact_passive_acceleration_is_admissible(self):
        # M=.3, acceleration2, drive1, dissipative friction.4.
        self.assertAlmostEqual(required_extra_drive(.3, .02, .01, 1., 0.), -.40006)

    def test_insufficient_drive_is_detected(self):
        self.assertGreater(required_extra_drive(.3, .1, .01, 1., 0.), 1.99)

    def test_code_bin_and_endpoint_time_uncertainties_relax_necessary_bound(self):
        exact = required_extra_drive(.3, .1, .01, 1., 0.)
        quantized = required_extra_drive(.3, .1, .01, 1., .02)
        delayed = required_extra_drive(.3, .1, .01, 1., .02, .01)
        self.assertLess(quantized, exact)
        self.assertLess(delayed, 0.)

    def test_invalid_assumptions_rejected(self):
        for arguments in [(0, .1, .01, 1), (.3, .1, 0, 1), (.3, .1, .01, 1, -.01),
                          (.3, .1, .01, 1, .01, -.01)]:
            with self.assertRaises(ValueError):
                required_extra_drive(*arguments)


if __name__ == '__main__':
    unittest.main(verbosity=2)
