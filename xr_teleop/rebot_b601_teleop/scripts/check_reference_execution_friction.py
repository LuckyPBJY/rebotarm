#!/usr/bin/env python3
"""Offline reference friction: no hidden velocity loop, stop and transfer."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.reference_execution_friction import ReferenceExecutionFriction

ZERO=np.zeros(6);AMAX=np.array([2.]*3+[1.25]*3);CEIL=np.array([.25,.4,.375,.1375,.125,.0875])
def model():
    return ReferenceExecutionFriction([0,2.39,1.74,0,0,0],coverage=.6,
        execution_coverage=1.,execution_rate=12.,breakaway_extra=.76,rate_policy='execution_mixed')
def torque(f,v,measured=ZERO):
    f.begin_frame(.02);f.observe_velocity(measured)
    return f.correction(v,AMAX,CEIL,ZERO)

class Tests(unittest.TestCase):
    def test_measured_velocity_cannot_modulate_moving_friction(self):
        for speed in [-.7,-.05,-.001,0.,.001,.05,.7]:
            output=[]
            for actual in [-1.,-.05,0.,.05,1.]:
                f=model();f.set_static_friction(CEIL)
                for _ in range(30):value=torque(f,np.ones(6)*speed,np.ones(6)*actual)
                output.append(value)
            for value in output[1:]:np.testing.assert_array_equal(output[0],value)

    def test_stop_removes_motion_force_and_reversal_has_no_old_tail(self):
        f=model();v=np.zeros(6);v[2]=-.2
        for _ in range(30):torque(f,v)
        self.assertLess(f.dynamic[2],0.)
        np.testing.assert_array_equal(torque(f,ZERO),ZERO)
        self.assertGreater(torque(f,-v)[2],0.)

    def test_buildup_budget_is_bounded_and_legacy_static_replaced_once(self):
        f=model();f.set_static_friction(CEIL);v=np.zeros(6);v[2]=-.1
        previous=0.
        for _ in range(30):
            out=torque(f,v);self.assertLessEqual(abs(f.total_budget[2])-previous,.24+1e-12)
            self.assertLessEqual(abs(f.total_budget[2]),2.5)
            np.testing.assert_array_equal(out[[0,3,4,5]],np.zeros(4))
            previous=abs(f.total_budget[2])
        self.assertAlmostEqual(f.dynamic[2]+np.tanh(abs(v[2])/.02)*CEIL[2],f.total_budget[2])

    def test_carried_share_subtracted_exactly_once(self):
        a,b=model(),model();v=np.zeros(6);v[2]=-.1;b.carried[2]=-.3
        for _ in range(30):x,y=torque(a,v),torque(b,v)
        self.assertAlmostEqual(x[2],y[2]+b.carried[2])

    def test_inward_guard_is_consistent_without_velocity_catch_dropout(self):
        f=model();lower=np.zeros(6);upper=np.zeros(6);upper[1]=1.
        f.set_guard_weights(lower,upper);v=np.zeros(6);v[1:3]=-.1
        for _ in range(30):out=torque(f,v,v)
        self.assertGreater(f.guard_scale[2],.99);self.assertLess(out[2],-1.)
        self.assertEqual(out[1],0.)

    def test_description_matches_law_and_inconsistent_guard_is_rejected(self):
        d=model().describe();self.assertTrue(d['reference_only'])
        self.assertEqual(d['moving_measured_velocity_gain'],0.)
        self.assertFalse(d['velocity_match_restores_legacy_friction'])
        with self.assertRaises(ValueError):
            ReferenceExecutionFriction([0,2.39,1.74,0,0,0],directional_guard=False)

if __name__=='__main__':unittest.main(verbosity=2)
