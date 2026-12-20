#!/usr/bin/env python3
"""Offline continuation objective, independent quadrature and viability tests."""
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pinocchio as pin

ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--deps-dir',type=Path,required=True)
options,remaining=ap.parse_known_args();sys.path.insert(0,str(options.deps_dir.resolve()))
PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper,trajectory_position_bounds
from rebot_b601_teleop.offline_continuation_shaper import ContinuationTaskReferenceShaper
MODEL=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
Q=np.array([.2,-1.3,-1.1,.2,.2,.1])


def shaper(candidate=True):
    limits=([.6]*6,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3)
    kw=dict(lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
            target_filter_tau=.04,target_filter_tau_max=.2)
    if candidate:return ContinuationTaskReferenceShaper(*limits,model=MODEL,frame_name='gripper_tcp',**kw)
    return SynchronizedReferenceShaper(*limits,**kw)


class Tests(unittest.TestCase):
    def test_random_targets_keep_constraints_and_terminal_viability(self):
        s=shaper();s.reset(Q);rng=np.random.default_rng(910173736)
        for _ in range(350):
            dt=float(rng.uniform(.012,.028));p0,v0,a0=[x.copy() for x in s.state]
            s.step(np.clip(Q+rng.normal(0,.3,6),C.ARM_LOWER,C.ARM_UPPER),dt)
            self.assertTrue(np.all(abs(s.v)<=s.vmax+1e-8))
            self.assertTrue(np.all(abs(s.a)<=s.amax+1e-8))
            self.assertTrue(np.all(abs(s.a-a0)<=s.jmax*dt+1e-7))
            self.assertTrue(np.all(abs(s.p-p0)<=s.vmax*dt+1e-8))
            lo,hi=trajectory_position_bounds(s._cache)
            self.assertTrue(np.all(lo>=s.lower-1e-9));self.assertTrue(np.all(hi<=s.upper+1e-9))
        self.assertGreater(s.cost_statistics['evaluated'],0)
        self.assertGreater(s.cost_statistics['accepted'],0)

    def test_fixed_target_converges_with_zero_terminal_speed_without_button_events(self):
        s=shaper();s.reset(Q);target=Q+np.array([.15,-.13,.08,.1,-.09,.08])
        for _ in range(600):s.step(target,.02)
        np.testing.assert_allclose(s.p,target,atol=1e-8)
        np.testing.assert_allclose(s.v,0,atol=1e-8);np.testing.assert_allclose(s.a,0,atol=1e-8)

    def test_objective_failure_preserves_native_sample_exactly(self):
        a,b=shaper(),shaper(False)
        for s in (a,b):s.reset(Q)
        rng=np.random.default_rng(17)
        with patch.object(a,'_continuation_costs',side_effect=ValueError('injected cost failure')):
            for _ in range(200):
                target=Q+rng.normal(0,.2,6)
                a.step(target,.02);b.step(target,.02)
                for x,y in zip(a.state,b.state):np.testing.assert_array_equal(x,y)
        self.assertGreater(a.task_rejected,0)

    def test_objective_tie_keeps_native_and_counts_inconclusive(self):
        a,b=shaper(),shaper(False)
        for s in (a,b):s.reset(Q)
        rng=np.random.default_rng(18)
        with patch.object(a,'_continuation_costs',return_value=np.ones((2,2))):
            for _ in range(200):
                target=Q+rng.normal(0,.2,6)
                a.step(target,.02);b.step(target,.02)
                for x,y in zip(a.state,b.state):np.testing.assert_array_equal(x,y)
        self.assertGreater(a.cost_statistics['quadrature_inconclusive'],0)
        self.assertEqual(a.task_accepted,0)

    def test_integral_matches_analytic_linear_translation_cost(self):
        s=shaper();desired=pin.SE3.Identity()
        def linear_pose(q):return pin.SE3(np.eye(3),np.array([q[0],0.,0.]))
        with patch.object(s,'_pose',side_effect=linear_pose):
            # Integral of t^2 from2 to5 equals39; orientation is zero.
            value=s._integrate(lambda t:np.array([t]),2.,3.,desired,32)
            np.testing.assert_allclose(value,[39.,0.],atol=1e-12)

    def test_accepted_cost_decrease_matches_independent_dense_integration(self):
        s=shaper();s.reset(Q);rng=np.random.default_rng(701173736);verified=[]
        original=s._within_position_bounds
        def check(trajectory):
            accepted=original(trajectory)
            if trajectory is s._work or s._cost_result is None or not accepted:return accepted
            p0,v0,a0,dt,previous,elapsed=s._cost_context
            native=s._cache;start=elapsed if native is previous else 0.
            endpoint=s._pose(s.effective_target)
            a1=np.array(trajectory.at_time(0.)[2]);j=(a1-a0)/dt
            horizon=max(native.duration-s._elapsed,trajectory.duration,0.)
            def error(q):
                pose=s._pose(q);d=endpoint.translation-pose.translation;r=pin.log3(pose.rotation.T@endpoint.rotation)
                return d@d+r@r
            # Independent trapezoidal integration; intentionally does not call
            # either production quadrature helper.
            integrals=[]
            for proposed in (False,True):
                prefix_times=np.linspace(0.,dt,33);tail_times=np.linspace(0.,horizon,1025)
                prefix=[error(p0+v0*t+.5*a0*t*t+j*t**3/6 if proposed else
                              native.at_time(min(start+t,native.duration))[0]) for t in prefix_times]
                tail=[error(trajectory.at_time(min(t,trajectory.duration))[0] if proposed else
                            native.at_time(min(s._elapsed+t,native.duration))[0]) for t in tail_times]
                integrals.append(np.trapezoid(prefix,prefix_times)+np.trapezoid(tail,tail_times))
            self.assertLess(integrals[1],integrals[0]+1e-10)
            np.testing.assert_allclose(integrals,np.sum(np.array([s._cost_result['native'],s._cost_result['candidate']]),axis=1),rtol=2e-4,atol=1e-9)
            verified.append(integrals)
            return accepted
        with patch.object(s,'_within_position_bounds',side_effect=check):
            for _ in range(180):
                s.step(Q+rng.normal(0,.3,6),.02)
                if len(verified)>=12:break
        self.assertGreaterEqual(len(verified),6)

    def test_reset_invalid_inputs_and_initialization_leave_no_scoring_context(self):
        s=shaper();s.step(Q,.02)
        self.assertIsNone(s._cost_context);self.assertEqual(s.task_accepted,0)
        before=[x.copy() for x in s.state]
        for target,dt in [(np.full(6,np.nan),.02),(Q,0.),(Q,.3)]:
            with self.assertRaises(ValueError):s.step(target,dt)
            self.assertIsNone(s._cost_context)
        for a,b in zip(s.state,before):np.testing.assert_array_equal(a,b)
        s.reset(Q-.1);self.assertIsNone(s._cache)


if __name__=='__main__':unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
