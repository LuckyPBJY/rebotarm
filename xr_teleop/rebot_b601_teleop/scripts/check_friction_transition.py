#!/usr/bin/env python3
"""Offline motor-free dynamic friction transition and fast-stop regressions."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.joint_controller import JointController


def controller(rate=4., n=6):
    return JointController(n, vmax=.75, amax=[5,5,5,3,3,3][:n],
                           jmax=[100,100,100,50,50,50][:n], kp=33, kd=5, ki=0, tau_max=np.full(n,27.),
                           friction_comp=True, friction_ke=0, enable_hold_transfer=True,
                           smooth_velocity_limit=True, dynamic_friction_rate=rate)


class FrictionTests(unittest.TestCase):
    def test_motion_torque_rate_and_direction(self):
        jc=controller();q=np.zeros(6);jc.reset(q);jc.set_tracking_motion(True)
        previous=np.zeros(6);rng=np.random.default_rng(8)
        for k in range(1200):
            dt=rng.uniform(.01,.03)
            target=np.full(6,1.5 if (k//80)%2 else -1.5)
            cmd=jc.step(target,q,dt,np.zeros(6))
            self.assertTrue(np.all(abs(jc._fric_dynamic-previous)<=4*dt+1e-10))
            self.assertTrue(np.all(jc._fric_dynamic*cmd.vel>=-1e-12))
            previous=jc._fric_dynamic.copy()

    def test_default_preserves_original_curve(self):
        jc=controller(None);jc.reset(np.zeros(6));jc.set_tracking_motion(True)
        for k in range(100):
            cmd=jc.step(np.ones(6),np.zeros(6),.02,np.zeros(6))
            expected=jc.friction_kv*jc.friction_fc*np.tanh(cmd.vel/jc.friction_eps_v)
            np.testing.assert_array_equal(jc._fric_dynamic,expected)

    def test_fast_stop_has_no_compensation_tail(self):
        jc=controller();q=np.zeros(6);jc.reset(q);jc.set_tracking_motion(True)
        for _ in range(15):jc.step(np.ones(6),q,.02,np.zeros(6))
        self.assertTrue(np.any(jc._fric_dynamic))
        jc.enter_hold(q)
        np.testing.assert_array_equal(jc._fric_dynamic,np.zeros(6))
        cmd=jc.step(q,q,.02,np.zeros(6))
        np.testing.assert_array_equal(cmd.vel,np.zeros(6))
        np.testing.assert_array_equal(jc.shaper.a,np.zeros(6))
        np.testing.assert_array_equal(jc._fric_dynamic,np.zeros(6))

    def test_release_preserves_spring_support(self):
        jc=controller(n=1);jc.friction_ke=.25;q=np.array([0.])
        jc.reset(q);jc.set_tracking_motion(True)
        for _ in range(10):cmd=jc.step([.6],q,.02,[0.])
        before=cmd.kp*(cmd.pos-q)+cmd.kd*cmd.vel+cmd.tau
        dynamic=jc._fric_dynamic.copy();speed=cmd.vel.copy()
        jc.enter_hold(q)
        after=jc.hold_bias
        np.testing.assert_allclose(after,before-cmd.kd*speed-dynamic,atol=1e-10)

    def test_reengage_does_not_restart_motion_compensation(self):
        jc=controller();q=np.zeros(6);jc.reset(q);jc.set_tracking_motion(True)
        for _ in range(10):jc.step(np.ones(6),q,.02,q)
        jc.enter_hold(q);jc.step(q,q,.02,q);jc.resume_tracking(q)
        for _ in range(20):
            cmd=jc.step(np.ones(6),q,.02,q)
            np.testing.assert_array_equal(cmd.pos,q)
            np.testing.assert_array_equal(jc._fric_dynamic,q)

    def test_nominal_assistance_at_high_speed(self):
        jc=controller();jc.reset(np.zeros(6));jc.set_tracking_motion(True)
        peak=np.zeros(6)
        for _ in range(100):
            jc.step(np.full(6,2.),np.zeros(6),.02,np.zeros(6))
            peak=np.maximum(peak,abs(jc._fric_dynamic))
        np.testing.assert_allclose(peak,jc.friction_kv*jc.friction_fc,atol=1e-8)

    def test_disable_and_reset_clear_dynamic_term(self):
        jc=controller();q=np.zeros(6);jc.reset(q);jc.set_tracking_motion(True)
        for _ in range(10):jc.step(np.ones(6),q,.02,q)
        jc.friction_comp=False;jc.step(np.ones(6),q,.02,q)
        np.testing.assert_array_equal(jc._fric_dynamic,q)
        jc.reset(q);np.testing.assert_array_equal(jc._fric_dynamic,q)

    def test_rate_validation(self):
        for value in [0.,-1.,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):controller(value)

    def test_same_motion_same_friction_independent_of_hold_flag(self):
        left=controller();right=controller();q=np.zeros(6)
        left.reset(q);right.reset(q)
        for k in range(100):
            # The new friction law must not branch on a teleop-mode flag.
            # No stop/reset is requested; reference trajectories remain identical.
            right._holding=bool(k%2)
            a=left.step(np.ones(6),q,.02,q)
            b=right.step(np.ones(6),q,.02,q)
            np.testing.assert_array_equal(a.vel,b.vel)
            np.testing.assert_array_equal(left._fric_dynamic,right._fric_dynamic)

    def test_continuous_policy_steps_settle_without_button_events(self):
        # A policy continuously supplies targets; no XR/clutch callbacks occur.
        jc=JointController(6,vmax=.75,amax=[5,5,5,3,3,3],jmax=[100,100,100,50,50,50],
                           friction_ke=0, smooth_velocity_limit=True,dynamic_friction_rate=4.)
        q=np.zeros(6);jc.reset(q)
        for goal in [.4,-.3,.2]:
            for _ in range(500):
                cmd=jc.step(np.full(6,goal),q,.02,np.zeros(6))
                q=cmd.pos.copy()
            np.testing.assert_allclose(cmd.pos,np.full(6,goal),atol=1e-9)
            np.testing.assert_allclose(jc._fric_dynamic,np.zeros(6),atol=1e-9)


if __name__=='__main__':unittest.main(verbosity=2)
