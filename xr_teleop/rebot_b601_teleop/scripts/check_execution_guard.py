#!/usr/bin/env python3
"""Offline reproduction of a J3 assistance dropout during inward motion."""
import sys,unittest
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from rebot_b601_teleop.execution_friction import ExecutionFriction
from check_motion_friction import FC,AMAX,STATIC
from check_continuous_load_support import controller,ready,Q


def friction(fixed):
    return ExecutionFriction(FC,coverage=.6,rate_policy='execution_mixed',guard_consistent_baseline=fixed)


class Tests(unittest.TestCase):
    def test_inward_velocity_catch_does_not_revert_to_globally_suppressed_baseline(self):
        v=np.ones(6)*-.2;upper=np.zeros(6);upper[1:3]=1.
        results=[]
        for fixed in [False,True]:
            f=friction(fixed);f.set_guard_weights(np.zeros(6),upper);f.observe_velocity(np.zeros(6))
            for _ in range(25):f.begin_frame(.02);f.correction(v,AMAX,STATIC,np.zeros(6))
            f.observe_velocity(v)
            f.begin_frame(.02);f.correction(v,AMAX,STATIC,np.zeros(6));results.append(f.dynamic.copy())
        self.assertEqual(results[0][2],0.)  # Exact legacy failure, not a loose performance threshold.
        self.assertLess(results[1][2],-.6689)
        self.assertEqual(results[1][1],0.)

    def test_no_outward_or_stationary_buffer_exception(self):
        for v in [np.ones(6)*.2,np.array([0.,0.,-.2,0,0,0]),np.zeros(6)]:
            f=friction(True);upper=np.zeros(6);upper[1:3]=1.
            f.set_guard_weights(np.zeros(6),upper);f.observe_velocity(v)
            for _ in range(50):f.begin_frame(.02);f.correction(v,AMAX,STATIC,np.zeros(6))
            self.assertEqual(f.dynamic[2],0.)

    def test_free_space_and_other_axes_are_bit_exact(self):
        rng=np.random.default_rng(367);old,new=friction(False),friction(True)
        for _ in range(500):
            v=rng.uniform(-.6,.6,6);measured=rng.uniform(-.4,.4,6);static=rng.uniform(-.3,.3,6)
            output=[]
            for f in [old,new]:
                f.begin_frame(.02);f.set_guard_weights(np.zeros(6),np.zeros(6));f.observe_velocity(measured)
                f.set_static_friction(static);output.append(f.correction(v,AMAX,STATIC,np.zeros(6)))
            np.testing.assert_array_equal(output[0],output[1])

    def test_controller_stop_retains_support_and_removes_optional_assistance(self):
        c=controller(motion_friction=friction(True),residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        for _ in range(60):c.step(Q+.1,Q,.02,np.zeros(6))
        c.enter_hold(Q);after=c.step(Q+.1,Q,.02,np.zeros(6))
        np.testing.assert_array_equal(after.vel,np.zeros(6));np.testing.assert_array_equal(c.motion_friction.dynamic,np.zeros(6))
        self.assertGreater(max(abs(after.tau)),1.)


if __name__=='__main__':unittest.main(verbosity=2)
