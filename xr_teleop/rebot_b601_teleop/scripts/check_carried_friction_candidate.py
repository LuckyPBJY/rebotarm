#!/usr/bin/env python3
"""Device-free adversarial tests of the opt-in carried-friction candidate."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.motion_friction import MotionFriction
from rebot_b601_teleop.carried_friction_candidate import DissipativeCarriedFriction


def pair():
    base = MotionFriction([0.,2.39,1.74,0.,0.,0.],coverage=.6)
    new = DissipativeCarriedFriction.from_baseline(base)
    for model in (base,new):
        model.capture(np.array([0.,-2.,-3.,0.,0.,0.]),np.array([0.,-.1,-.1,0.,0.,0.]),np.zeros(6))
    return base,new


def advance(model,bias,velocity,reference=None,weights=None):
    model.observe_velocity(velocity)
    return model.retire(bias,np.array([0.,-2.,-3.,0.,0.,0.]),
        np.ones(6) if weights is None else weights,np.ones(6,bool),
        np.zeros(6) if reference is None else reference,
        np.full(6,1.5),np.full(6,.375),.02,4.)


class Tests(unittest.TestCase):
    def test_stopped_joint_and_commanded_motion_preserve_baseline(self):
        for velocity,reference in [(np.zeros(6),np.zeros(6)),
                (np.full(6,-.1),np.full(6,-.02))]:
            base,new=pair();bias=np.array([0.,-2.,-3.,0.,0.,0.])
            np.testing.assert_array_equal(advance(base,bias,velocity,reference),advance(new,bias,velocity,reference))

    def test_releases_only_labelled_share_and_keeps_load_component(self):
        base,new=pair();bias=np.array([0.,-2.,-3.,0.,0.,0.]);velocity=np.array([0.,0.,-.1,0.,0.,0.])
        baseline=advance(base,bias,velocity);changed=advance(new,bias,velocity)
        np.testing.assert_allclose(changed-new.carried,baseline-base.carried,atol=1e-14)
        self.assertAlmostEqual(changed[2]-baseline[2],.08)
        self.assertLess(float((changed-baseline)@velocity),0.)
        np.testing.assert_array_equal(changed[[0,1,3,4,5]],baseline[[0,1,3,4,5]])

    def test_does_not_remove_friction_opposing_measured_motion(self):
        base,new=pair();bias=np.array([0.,-2.,-3.,0.,0.,0.]);v=np.array([0.,0.,.1,0.,0.,0.])
        np.testing.assert_array_equal(advance(base,bias,v),advance(new,bias,v))

    def test_retired_share_does_not_resurrect_when_joint_stops(self):
        _,new=pair();bias=np.array([0.,-2.,-3.,0.,0.,0.]);v=np.array([0.,0.,-.1,0.,0.,0.])
        for _ in range(50):bias=advance(new,bias,v)
        self.assertAlmostEqual(new.carried[2],0.)
        load=bias[2]
        for _ in range(50):bias=advance(new,bias,np.zeros(6))
        self.assertAlmostEqual(new.carried[2],0.);self.assertAlmostEqual(bias[2],load)

    def test_randomized_increment_is_dissipative_and_rate_bounded(self):
        rng=np.random.default_rng(30521)
        for _ in range(1000):
            base,new=pair();origin=rng.uniform(-4.,4.,6);sign=np.sign(origin)
            for m in (base,new):m.capture(origin,sign*.1,np.zeros(6))
            velocity=rng.uniform(-.3,.3,6);reference=rng.uniform(-.006,.006,6)
            args=(origin,np.ones(6),rng.random(6)>.3,reference,np.full(6,1.5),np.full(6,.375),.02,4.)
            base.observe_velocity(velocity);new.observe_velocity(velocity)
            old=base.retire(origin,*args);changed=new.retire(origin,*args);delta=changed-old
            self.assertLessEqual(float(delta@velocity),1e-12)
            self.assertLessEqual(float(np.max(abs(delta))),.08+1e-12)
            np.testing.assert_allclose(changed-new.carried,old-base.carried,atol=1e-12)

    def test_invalid_feedback_and_period_are_rejected(self):
        _,new=pair()
        for v in [np.zeros(5),np.full(6,np.nan)]:
            with self.assertRaises(ValueError):new.observe_velocity(v)
        with self.assertRaises(ValueError):
            new.retire(np.zeros(6),np.zeros(6),np.ones(6),np.ones(6,bool),np.zeros(6),np.ones(6),np.ones(6),.2,4.)


if __name__=='__main__':
    unittest.main(verbosity=2)
