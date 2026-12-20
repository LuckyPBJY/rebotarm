#!/usr/bin/env python3
"""Strict Ruckig boundary regressions; reference arithmetic only, no devices."""
from pathlib import Path
import sys
import unittest
import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE/'vendor/ruckig_0.19.4_accepted'),str(PACKAGE)]
import ruckig
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper,ruckig_reference_state


def validate(v,a,*,normalize):
    p=np.array([0.]);v=np.array([v]);a=np.array([a])
    limits=(np.array([.6]),np.array([1.5]),np.array([100.]))
    if normalize:p,v,a=ruckig_reference_state(p,v,a,*limits)
    inp=ruckig.InputParameter(1)
    inp.current_position=p.tolist();inp.current_velocity=v.tolist();inp.current_acceleration=a.tolist()
    inp.target_position=[-.5];inp.target_velocity=[0.];inp.target_acceleration=[0.]
    inp.max_velocity=limits[0].tolist();inp.max_acceleration=limits[1].tolist();inp.max_jerk=limits[2].tolist()
    return ruckig.Ruckig(1).validate_input(inp,True,True)


class Tests(unittest.TestCase):
    def test_velocity_ulp_that_strict_backend_rejects_is_not_a_replanning_failure(self):
        for sign in (-1.,1.):
            value=sign*np.nextafter(.6,np.inf)
            with self.assertRaises(ruckig.RuckigError):validate(value,0.,normalize=False)
            self.assertTrue(validate(value,0.,normalize=True))

    def test_acceleration_ulp_that_strict_backend_rejects_is_normalized(self):
        for sign in (-1.,1.):
            value=sign*np.nextafter(1.5,np.inf)
            with self.assertRaises(ruckig.RuckigError):validate(.1,value,normalize=False)
            self.assertTrue(validate(.1,value,normalize=True))

    def test_curved_braking_viability_boundary_is_not_confused_with_real_overspeed(self):
        value=np.nextafter(.6-1.5**2/(2*100),np.inf)
        for sign in (-1.,1.):
            with self.assertRaises(ruckig.RuckigError):validate(sign*value,sign*1.5,normalize=False)
            self.assertTrue(validate(sign*value,sign*1.5,normalize=True))

    def test_material_velocity_acceleration_and_braking_violations_still_fail(self):
        for v,a in [(.60001,0.),(-.60001,0.),(.1,1.50001),(.1,-1.50001),(.6,.01),(-.6,-.01)]:
            with self.subTest(v=v,a=a):
                with self.assertRaises(ruckig.RuckigError):validate(v,a,normalize=True)

    def test_normalization_does_not_modify_inputs_or_change_ordinary_states(self):
        p=np.array([.1,.2]);v=np.array([.2,-.3]);a=np.array([.1,-.2])
        original=[x.copy() for x in (p,v,a)]
        result=ruckig_reference_state(p,v,a,np.full(2,.6),np.full(2,1.5),np.full(2,100.))
        for x,y,z in zip((p,v,a),original,result):
            np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(z,y)
            self.assertFalse(np.shares_memory(x,z))

    def test_new_reversed_goal_replans_instead_of_continuing_cached_forward_motion(self):
        shaper=SynchronizedReferenceShaper([.6],[1.5],[100.],lower=[-2.],upper=[2.],synchronization='time')
        shaper.reset([0.])
        for _ in range(50):
            shaper.step([1.],.02)
            if abs(shaper.v[0]-.6)<1e-14 and abs(shaper.a[0])<1e-14:break
        self.assertAlmostEqual(shaper.v[0],.6)
        shaper.v[0]=np.nextafter(.6,np.inf)
        self.assertTrue(shaper._cache_matches_state())
        shaper.step([-1.],.02)
        self.assertFalse(shaper.last_diagnostic['fallback'])
        self.assertEqual(shaper.fallback_count,0)
        np.testing.assert_array_equal(shaper._cached_target,[-1.])
        for _ in range(500):shaper.step([-1.],.02)
        np.testing.assert_allclose(shaper.p,[-1.],atol=1e-12)
        np.testing.assert_allclose(shaper.v,0.,atol=1e-12)


if __name__=='__main__':unittest.main(verbosity=2)
