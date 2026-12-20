#!/usr/bin/env python3
"""Bounded diagonal damping and invalid-input checks, with no devices."""
from pathlib import Path
import sys,unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.joint_velocity_damping import JointVelocityDamping


class Tests(unittest.TestCase):
    def test_hold_correction_is_dissipative_on_unmodified_measured_velocity(self):
        baseline=SimpleNamespace(reset=lambda:None,prepare=lambda *args:None,torque=lambda v:np.zeros(6),fault=None,describe=lambda:{})
        rng=np.random.default_rng(11)
        for gain in (2.,5.):
            f=JointVelocityDamping(baseline,gain)
            for _ in range(100):
                v=rng.uniform(-1,1,6);original=v.copy();f.prepare(np.zeros(6),v,np.full(6,33.),np.full(6,5.),.02)
                tau=f.torque(np.zeros(6));self.assertLessEqual(float(tau@v),1e-12)
                self.assertLessEqual(float(abs(tau).max()),2.);np.testing.assert_array_equal(v,original)
                np.testing.assert_array_equal(tau[[0,3,4,5]],np.zeros(4))
    def test_unreviewed_gains_are_rejected(self):
        for value in (-1,6,float('nan')):
            with self.assertRaises(ValueError):JointVelocityDamping(None,value)


if __name__=='__main__':unittest.main(verbosity=2)
