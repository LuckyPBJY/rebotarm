#!/usr/bin/env python3
"""Offline integral saturation/reversal and source-independent hold checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.joint_controller import JointController


def controller(**kwargs):
    settings=dict(kp=33,kd=2,ki=20,use_shaper=False,friction_comp=False,
        integral_deadband=0.,rest_gate_enable=False,joint_lower=np.full(6,-10.),
        joint_upper=np.full(6,10.),enable_hold_transfer=True)
    settings.update(kwargs);c=JointController(6,**settings);c.reset(np.zeros(6));return c


class Tests(unittest.TestCase):
    def test_positive_and_negative_saturation_can_unload_after_error_reversal(self):
        for sign in (-1.,1.):
            c=controller();c.integ=sign*c.tau_max.copy();before=c.integ.copy()
            c.step(np.full(6,-sign*.1),np.zeros(6),.02,np.zeros(6))
            np.testing.assert_allclose(c.integ,before-sign*.04,atol=1e-12)
            for _ in range(1000):c.step(np.full(6,-sign*.1),np.zeros(6),.02,np.zeros(6))
            np.testing.assert_allclose(c.integ,-sign*c.tau_max,atol=1e-12)

    def test_saturation_still_blocks_same_direction_growth_and_enforces_limit(self):
        c=controller();c.integ=c.tau_max.copy()
        c.step(np.full(6,.1),np.zeros(6),.02,np.zeros(6))
        np.testing.assert_array_equal(c.integ,c.tau_max)
        c.integ=c.tau_max-.001
        c.step(np.full(6,.1),np.zeros(6),.02,np.zeros(6))
        np.testing.assert_array_equal(c.integ,c.tau_max)

    def test_recovery_works_at_nonuniform_per_axis_limits(self):
        c=controller();c.integ=c.tau_max*np.array([1.,-1.,1.,-1.,1.,-1.]);initial=c.integ.copy()
        c.step(-np.sign(initial)*.05,np.zeros(6),.02,np.zeros(6))
        np.testing.assert_allclose(abs(c.integ),abs(initial)-.02,atol=1e-12)

    def test_rest_gate_slows_recovery_without_latching_at_limit(self):
        c=controller(rest_gate_enable=True,rest_delay=0.,rest_ramp=.02,rest_ki_scale=1/30)
        c.integ=c.tau_max.copy();before=c.integ.copy()
        c.step(np.full(6,-.1),np.zeros(6),.02,np.zeros(6))
        np.testing.assert_allclose(c.integ,before-.04/30,atol=1e-12)

    def test_physical_boundary_integral_block_is_preserved(self):
        c=controller();c.integ=c.tau_max.copy()
        # An error into the lower physical boundary still freezes integration.
        c.step(np.full(6,-10.1),np.full(6,-10.),.02,np.zeros(6))
        np.testing.assert_array_equal(c.integ,c.tau_max)

    def test_zero_gain_baseline_integral_and_force_are_unchanged(self):
        c=controller(ki=0.)
        for target in (np.full(6,.2),np.full(6,-.2),np.zeros(6)):
            command=c.step(target,np.zeros(6),.02,np.zeros(6))
            np.testing.assert_array_equal(c.integ,np.zeros(6))
            np.testing.assert_array_equal(command.tau,np.zeros(6))


if __name__=='__main__':unittest.main(verbosity=2)
