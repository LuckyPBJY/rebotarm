#!/usr/bin/env python3
"""Device-free force-law, slew and dissipative-damping checks."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.motion_friction import MotionFriction
from rebot_b601_teleop.low_speed_friction_candidate import LowSpeedFrictionCandidate,AdditionalJ3VelocityFeedback


def candidate():
    return LowSpeedFrictionCandidate(MotionFriction([0,2.39,1.74,0,0,0],coverage=.6),kinetic_j3=1.86,static_j3=2.77,coverage=1.)


class Tests(unittest.TestCase):
    def test_stationary_reference_has_no_dynamic_force(self):
        f=candidate();f.observe_velocity(np.array([0.,0.,-.2,0.,0.,0.]))
        np.testing.assert_array_equal(f.desired_dynamic(np.zeros(6),np.ones(6),np.full(6,.375)),np.zeros(6))

    def test_startup_force_reduces_to_kinetic_as_measured_speed_rises(self):
        f=candidate();reference=np.array([0.,0.,.04,0.,0.,0.]);amax=np.ones(6);ceiling=np.full(6,.375)
        f.observe_velocity(np.zeros(6));stuck=f.desired_dynamic(reference,amax,ceiling)[2]
        f.observe_velocity(np.array([0.,0.,.1,0.,0.,0.]));moving=f.desired_dynamic(reference,amax,ceiling)[2]
        self.assertGreater(stuck-moving,.9);self.assertLessEqual(stuck,2.77-.375)
        self.assertAlmostEqual(moving,1.86-.375,places=5)

    def test_force_buildup_is_slew_bounded_and_zero_reference_clears_immediately(self):
        f=candidate();reference=np.array([0.,0.,.04,0.,0.,0.]);old=0.
        for _ in range(15):
            f.begin_frame(.02);value=f.advance_dynamic(reference,np.ones(6),np.full(6,.375))[2]
            self.assertLessEqual(abs(value-old),.24+1e-12);old=value
        f.begin_frame(.02);np.testing.assert_array_equal(f.advance_dynamic(np.zeros(6),np.ones(6),np.full(6,.375)),np.zeros(6))

    def test_additional_hold_damping_cannot_add_measured_motion_energy(self):
        fake=SimpleNamespace(reset=lambda:None,prepare=lambda *args:None,torque=lambda v:np.zeros(6),fault=None,describe=lambda:{})
        feedback=AdditionalJ3VelocityFeedback(fake,10.)
        rng=np.random.default_rng(31)
        for _ in range(100):
            velocity=rng.uniform(-.4,.4,6)
            feedback.prepare(np.zeros(6),velocity,np.full(6,33.),np.full(6,5.),.02)
            force=feedback.torque(np.zeros(6));self.assertLessEqual(float(force@velocity),1e-12)
            self.assertLessEqual(abs(force[2]),2.);np.testing.assert_array_equal(force[[0,1,3,4,5]],np.zeros(5))

    def test_invalid_parameters_and_observations_are_rejected(self):
        base=MotionFriction(np.ones(6))
        with self.assertRaises(ValueError):LowSpeedFrictionCandidate(base,kinetic_j3=3.,static_j3=2.)
        f=candidate()
        for value in (np.zeros(5),np.full(6,np.nan)):
            with self.assertRaises(ValueError):f.observe_velocity(value)


if __name__=='__main__':unittest.main(verbosity=2)
