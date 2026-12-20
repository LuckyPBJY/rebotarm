#!/usr/bin/env python3
"""Offline coupled-boundary math tests; no hardware or simulation assets."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.continuous_limit_guard import ContinuousLimitGuard
from rebot_b601_teleop.offline_coupled_guard import CoupledAccelerationGuard,CoupledGuardInfeasible

M=np.array([[2.,1.],[1.,1.]])


def guard():return CoupledAccelerationGuard([-1.,-1.],[1.,1.],.052,.02,[27.,27.])


class Tests(unittest.TestCase):
    def test_other_axis_force_can_cross_boundary_despite_local_inward_torque(self):
        q=np.array([0.,.999]);v=np.zeros(2);kp=np.full(2,33.);kd=np.full(2,2.);ff=np.array([-3.,0.])
        old=ContinuousLimitGuard([-1.,-1.],[1.,1.],.052,.02,inward_reserve=True)
        scalar,_=old.apply(q,v,q,kp,kd,ff)
        self.assertLess(scalar[1],0.)
        self.assertGreater(np.linalg.solve(M,scalar)[1],1.)
        g=guard();g.prepare(M,np.zeros(2),np.zeros(2),v,.02)
        p=q.copy();command_v=v.copy();safe,_=g.apply(p,command_v,q,kp,kd,ff)
        for scale in (.7,1.3):
            actual=np.linalg.solve(M*scale,safe)
            self.assertLessEqual(actual[1],g.last['upper'][1]+1e-8)
        np.testing.assert_array_equal(p,q);np.testing.assert_array_equal(command_v,v)

    def test_qp_matches_independent_closed_form_halfspace_projection(self):
        q=np.array([0.,.999]);g=guard();g.prepare(M,np.zeros(2),np.zeros(2),np.zeros(2),.02)
        target=np.array([-3.,0.]);safe,_=g.apply(q,np.zeros(2),q,np.full(2,33.),np.zeros(2),target)
        normal=np.array([-1.,2.]);b=.7*33*.001
        expected=target-normal*((normal@target-b)/(normal@normal))
        np.testing.assert_allclose(safe,expected,atol=1e-8)

    def test_projection_and_support_rebase_are_idempotent(self):
        q=np.array([0.,.999]);g=guard();g.prepare(M,np.zeros(2),np.zeros(2),np.zeros(2),.02)
        kp=np.full(2,33.);zero=np.zeros(2)
        first,_=g.apply(q,zero,q,kp,zero,np.array([-3.,0.]))
        again,_=g.apply(q,zero,q,kp,zero,first)
        np.testing.assert_allclose(first,again,atol=1e-9)
        shifted=q+.01;rebased=first-kp*(shifted-q)
        after,_=g.apply(shifted,zero,q,kp,zero,rebased)
        np.testing.assert_allclose(kp*(shifted-q)+after,first,atol=1e-9)

    def test_upper_and_lower_coupled_protection_are_symmetric(self):
        outputs=[]
        for sign in (1.,-1.):
            q=np.array([0.,sign*.999]);g=guard();zero=np.zeros(2)
            g.prepare(M,zero,zero,zero,.02)
            result,_=g.apply(q,zero,q,np.full(2,33.),zero,np.array([-3.,0.])*sign)
            outputs.append(result)
        np.testing.assert_allclose(outputs[0],-outputs[1],atol=1e-8)

    def test_interior_is_exactly_unchanged_without_dynamics_preparation(self):
        g=guard();q=np.zeros(2);ff=np.array([7.,-6.])
        result,_=g.apply(q,q,q,np.full(2,33.),np.ones(2),ff)
        np.testing.assert_array_equal(result,ff);self.assertFalse(g.last['active'])

    def test_weight_support_is_not_replaced_with_zero_drive(self):
        g=guard();q=np.array([0.,.999]);gravity=np.array([0.,-7.]);zero=np.zeros(2)
        g.prepare(M,gravity,zero,zero,.02)
        result,_=g.apply(q,zero,q,np.full(2,33.),zero,gravity)
        self.assertLess(result[1],-7.)
        self.assertLessEqual(np.linalg.solve(M,result-gravity)[1],g.last['upper'][1]+1e-8)

    def test_impossible_payload_is_explicit_not_silently_clipped(self):
        g=guard();q=np.array([0.,.999]);zero=np.zeros(2)
        g.prepare(M,zero,zero,zero,.02)
        with self.assertRaises(CoupledGuardInfeasible):g.apply(q+100,zero,q,np.full(2,33.),zero,zero)

    def test_invalid_dynamics_and_missing_preparation_reject(self):
        g=guard();z=np.zeros(2);q=np.array([0.,.999])
        with self.assertRaises(RuntimeError):g.apply(q,z,q,np.full(2,33.),z,z)
        for mass,dt in ((-M,.02),(M,0),(np.full((2,2),np.nan),.02)):
            with self.assertRaises((ValueError,np.linalg.LinAlgError)):g.prepare(mass,z,z,z,dt)


if __name__=='__main__':unittest.main(verbosity=2)
