#!/usr/bin/env python3
import unittest
import numpy as np
from audit_native_velocity_lag import fit_identity


class Checks(unittest.TestCase):
    def test_known_integral_identity_recovers_lag_on_held_out_rows(self):
        delta=np.sin(np.arange(80)*.8)*.15;duration=np.full(80,.08)
        response=duration*.0024+delta*.025
        rows=np.c_[np.arange(80),np.arange(80)+1,np.arange(80)>=40,duration,delta,response]
        r=fit_identity(rows)
        self.assertAlmostEqual(r['selected_effective_lag_s'],.025,places=10)
        self.assertAlmostEqual(r['selected_velocity_bin_bias_rad_s'],.0024,places=10)
        self.assertTrue(r['held_out20percent_improvement'])
    def test_no_lag_baseline_is_retained(self):
        delta=np.cos(np.arange(80))*.1;duration=np.full(80,.08)
        rows=np.c_[np.arange(80),np.arange(80)+1,np.arange(80)>=40,duration,delta,duration*.002]
        r=fit_identity(rows);self.assertAlmostEqual(r['selected_effective_lag_s'],0,places=10)
        self.assertLess(r['first_order_lag']['held_out_displacement_rms_deg'],1e-12)


if __name__=='__main__':unittest.main(verbosity=2)
