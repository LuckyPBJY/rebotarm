#!/usr/bin/env python3
"""Offline mathematical contracts; no claim of physical support qualification."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.offline_support_projection import BoundedSupportProjection,attach_to_offline_controller
from rebot_b601_teleop.motion_friction import MotionFriction
from check_continuous_load_support import controller,ready,Q


class Tests(unittest.TestCase):
    def fixture(self):
        c=controller(motion_friction=MotionFriction([0.,2.39,1.74,0.,0.,0.],coverage=.6,
            retire_static_share=True,rate_policy='force_slew_zero_velocity_reset'))
        c.reset(Q);ready(c)
        bias=np.zeros(6);bias[1]=.892789291
        c.seed_residual(Q,bias);c.motion_friction.last_direction[1]=1.
        c.enter_hold(Q);c.hold_command(Q,.02,np.zeros(6))
        low=np.zeros(6);high=np.zeros(6);low[1]=-.505385;high[1]=-.130468
        p=BoundedSupportProjection(low,high,axes=(1,),stationary_s=.01)
        return c,p

    def test_controller_retirement_does_not_regrow_after_resume(self):
        c,p=self.fixture();attach_to_offline_controller(c,p,interval_qualified=True,operating_healthy=lambda:True)
        bias_part=c.hold_bias-c.motion_friction.carried
        prior=c._last_command.tau.copy()
        for _ in range(350):
            command=c.hold_command(Q,.02,np.zeros(6))
            self.assertLessEqual(np.max(abs(command.tau-prior)),.003+1e-12)
            np.testing.assert_allclose(c.hold_bias-c.motion_friction.carried,bias_part,atol=1e-12)
            prior=command.tau.copy()
        self.assertAlmostEqual(c.hold_bias[1],0.)
        self.assertAlmostEqual(c.motion_friction.origin[1],0.)
        self.assertAlmostEqual(c._residual_origin[1],0.)
        c.resume_tracking(Q)
        for _ in range(50):
            command=c.step(Q,Q,.02,np.zeros(6))
            self.assertAlmostEqual(c.hold_bias[1],0.)
            self.assertAlmostEqual(c.motion_friction.carried[1],0.)
            np.testing.assert_allclose(command.tau,prior,atol=1e-10)

    def test_refresh_false_hold_cannot_retire_on_stale_or_recovery_path(self):
        c,p=self.fixture();attach_to_offline_controller(c,p,interval_qualified=True,operating_healthy=lambda:True)
        bias=c.hold_bias.copy();origin=c._residual_origin.copy()
        for _ in range(150):c.hold_command(Q,.02,np.zeros(6),refresh=False)
        np.testing.assert_array_equal(c.hold_bias,bias)
        np.testing.assert_array_equal(c._residual_origin,origin)
        p.stationary_s=1.
        for _ in range(60):c.hold_command(Q,.02,np.zeros(6))
        c.hold_command(Q,.02,np.zeros(6),refresh=False)
        bias=c.hold_bias.copy()
        for _ in range(40):c.hold_command(Q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,bias)

    def test_unqualified_controller_and_moving_policy_targets_match_baseline(self):
        for qualified,moving in ((False,False),(True,True)):
            c,p=self.fixture();base,_=self.fixture()
            attach_to_offline_controller(c,p,interval_qualified=qualified,operating_healthy=lambda:True)
            if moving:c.resume_tracking(Q);base.resume_tracking(Q)
            target=Q.copy();target[1]+=.1 if moving else 0.
            for _ in range(40):
                a=c.step(target,Q,.02,np.zeros(6)) if moving else c.hold_command(Q,.02,np.zeros(6))
                b=base.step(target,Q,.02,np.zeros(6)) if moving else base.hold_command(Q,.02,np.zeros(6))
                for name in ('pos','vel','tau','kp','kd'):
                    np.testing.assert_allclose(getattr(a,name),getattr(b,name),atol=1e-10)

    def test_small_carried_weight_cannot_reverse_the_origin_or_load_component(self):
        c,p=self.fixture();c.motion_friction.weights[1]=.001
        before=(c._residual_origin-c.motion_friction.origin)*c._residual_joint_weights
        attach_to_offline_controller(c,p,interval_qualified=True,operating_healthy=lambda:True)
        c.hold_command(Q,.02,np.zeros(6))
        self.assertGreaterEqual(c.motion_friction.origin[1],0.)
        after=(c._residual_origin-c.motion_friction.origin)*c._residual_joint_weights
        np.testing.assert_allclose(after,before,atol=1e-12)

    def test_retires_recorded_J2_carry_without_changing_unknown_load_share(self):
        low=np.zeros(6);high=np.zeros(6);low[1]=-.505385;high[1]=-.130468
        p=BoundedSupportProjection(low,high,axes=(1,))
        bias=np.zeros(6);bias[1]=.892789291;carried=bias.copy()
        zero=np.zeros(6)
        for _ in range(400):
            old_bias,old_carried=bias.copy(),carried.copy()
            result=p.step(bias,carried,zero,zero,.02,interval_qualified=True)
            bias,carried=result.bias,result.carried
            np.testing.assert_allclose(bias-carried,old_bias-old_carried,atol=1e-12)
            self.assertLessEqual(abs(result.delta[1]),.003+1e-12)
            for true_load in np.linspace(low[1],high[1],31):
                self.assertLessEqual(abs(bias[1]-true_load),abs(old_bias[1]-true_load)+1e-12)
        self.assertAlmostEqual(bias[1],0.)
        self.assertAlmostEqual(carried[1],0.)

    def test_uncertain_load_inside_interval_is_preserved(self):
        p=BoundedSupportProjection(np.full(6,-1.),np.full(6,1.))
        bias=np.full(6,.5);carried=np.full(6,.2)
        for _ in range(200):
            result=p.step(bias,carried,np.zeros(6),np.zeros(6),.02,interval_qualified=True)
            np.testing.assert_array_equal(result.bias,bias)

    def test_unqualified_or_moving_reference_cannot_retire_support(self):
        p=BoundedSupportProjection(np.full(6,-.5),np.zeros(6))
        bias=np.ones(6);carried=np.ones(6)
        for qualified,rv,mv in ((False,0.,0.),(True,.02,0.),(True,0.,.02)):
            for _ in range(100):
                result=p.step(bias,carried,np.full(6,rv),np.full(6,mv),.02,interval_qualified=qualified)
                np.testing.assert_array_equal(result.bias,bias)
                np.testing.assert_array_equal(result.carried,carried)

    def test_random_bounds_never_increase_load_imbalance_or_friction_magnitude(self):
        rng=np.random.default_rng(336)
        for _ in range(200):
            low=rng.uniform(-2,0,6);high=low+rng.uniform(.1,2,6)
            p=BoundedSupportProjection(low,high,stationary_s=.01)
            bias=rng.uniform(-3,3,6);carry=rng.uniform(-2,2,6)
            original_bias=bias.copy();original_carry=carry.copy()
            result=p.step(bias,carry,np.zeros(6),np.zeros(6),.02,interval_qualified=True)
            true_load=rng.uniform(low,high)
            self.assertTrue(np.all(abs(result.bias-true_load)<=abs(bias-true_load)+1e-12))
            self.assertTrue(np.all(abs(result.carried)<=abs(carry)+1e-12))
            np.testing.assert_allclose(result.bias-result.carried,bias-carry,atol=1e-12)
            np.testing.assert_array_equal(bias,original_bias);np.testing.assert_array_equal(carry,original_carry)
            np.testing.assert_array_equal(result.delta[[0,3,4,5]],np.zeros(4))


if __name__=='__main__':unittest.main(verbosity=2)
