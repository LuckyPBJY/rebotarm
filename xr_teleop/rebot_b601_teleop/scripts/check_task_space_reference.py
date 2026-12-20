#!/usr/bin/env python3
"""Offline constraints, continuation, fallback and stop tests; no devices."""
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pinocchio as pin

ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--deps-dir',required=True,type=Path)
options,remaining=ap.parse_known_args()
sys.path.insert(0,str(options.deps_dir.resolve()))
PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper,trajectory_position_bounds
from rebot_b601_teleop.task_space_reference_shaper import TaskSpaceReferenceShaper
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController
MODEL=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
Q=np.array([.2,-1.3,-1.1,.2,.2,.1])


def shaper(candidate=True, *, direction_guard=True,characteristic_length=.3):
    kw=dict(omega=7.5,lower=C.ARM_LOWER,upper=C.ARM_UPPER,
            synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
    limits=([.6]*6,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3)
    if candidate:return TaskSpaceReferenceShaper(*limits,model=MODEL,frame_name='gripper_tcp',direction_guard=direction_guard,
                                               characteristic_length=characteristic_length,**kw)
    return SynchronizedReferenceShaper(*limits,**kw)


class Tests(unittest.TestCase):
    def test_cartesian_detour_candidate_preserves_constraints_and_same_terminal_target(self):
        s=shaper();s.joint_distance_guard=False;s.reset(Q)
        rng=np.random.default_rng(801173736)
        for _ in range(1200):
            dt=float(rng.uniform(.012,.028));p0,v0,a0=[x.copy() for x in s.state]
            target=np.clip(Q+rng.normal(0,.35,6),C.ARM_LOWER,C.ARM_UPPER)
            s.step(target,dt)
            self.assertTrue(np.all(abs(s.p-p0)<=s.vmax*dt+1e-8))
            self.assertTrue(np.all(abs(s.v)<=s.vmax+1e-8))
            self.assertTrue(np.all(abs(s.a)<=s.amax+1e-8))
            self.assertTrue(np.all(abs(s.v-v0)<=s.amax*dt+1e-7))
            self.assertTrue(np.all(abs(s.a-a0)<=s.jmax*dt+1e-6))
            lo,hi=trajectory_position_bounds(s._cache)
            self.assertTrue(np.all(lo>=C.ARM_LOWER-1e-9));self.assertTrue(np.all(hi<=C.ARM_UPPER+1e-9))
        for _ in range(700):s.step(Q,.02)
        np.testing.assert_allclose(s.p,Q,atol=1e-8)
        np.testing.assert_allclose(s.v,0,atol=1e-8);np.testing.assert_allclose(s.a,0,atol=1e-8)
        self.assertGreater(s.task_accepted,0)

    def test_fixed_target_converges_without_any_button_callbacks(self):
        s=shaper();s.reset(Q);target=Q+np.array([.12,-.15,.08,.1,-.1,.08])
        for _ in range(600):s.step(target,.02)
        np.testing.assert_allclose(s.p,target,atol=1e-8)
        np.testing.assert_allclose(s.v,0,atol=1e-8)
        np.testing.assert_allclose(s.a,0,atol=1e-8)

    def test_random_targets_jitter_all_constraints_and_future_bounds(self):
        rng=np.random.default_rng(20261108);s=shaper();s.reset(Q)
        for k in range(1300):
            dt=float(rng.uniform(.012,.028));p0,v0,a0=[x.copy() for x in s.state]
            target=np.clip(Q+rng.normal(0,.3,6),C.ARM_LOWER,C.ARM_UPPER)
            s.step(target,dt)
            self.assertTrue(np.isfinite(np.r_[s.p,s.v,s.a]).all())
            self.assertTrue(np.all(abs(s.p-p0)<=s.vmax*dt+1e-8))
            self.assertTrue(np.all(abs(s.v)<=s.vmax+1e-8))
            self.assertTrue(np.all(abs(s.a)<=s.amax+1e-8))
            self.assertTrue(np.all(abs(s.v-v0)<=s.amax*dt+1e-7))
            self.assertTrue(np.all(abs(s.a-a0)<=s.jmax*dt+1e-6))
            lo,hi=trajectory_position_bounds(s._cache)
            self.assertTrue(np.all(lo>=C.ARM_LOWER-1e-9))
            self.assertTrue(np.all(hi<=C.ARM_UPPER+1e-9))
        self.assertGreater(s.task_accepted,0)

    def test_task_solver_failure_matches_native_reference_exactly(self):
        a,b=shaper(),shaper(False)
        for s in (a,b):s.reset(Q)
        rng=np.random.default_rng(12)
        with patch('rebot_b601_teleop.task_space_reference_shaper.lsq_linear',side_effect=np.linalg.LinAlgError('injected')):
            for k in range(350):
                target=np.clip(Q+rng.normal(0,.2,6),C.ARM_LOWER,C.ARM_UPPER)
                a.step(target,.02);b.step(target,.02)
                for x,y in zip(a.state,b.state):np.testing.assert_array_equal(x,y)
        self.assertGreater(a.task_rejected,0)

    def test_prefix_checks_interior_position_and_speed_extrema(self):
        s=shaper();p=Q.copy();p[0]=C.ARM_UPPER[0]-.001
        v=np.zeros(6);v[0]=.4;a=np.zeros(6);j=np.zeros(6)
        self.assertFalse(s._prefix_valid(p,v,a,j,.02))
        p=Q.copy();v[0]=.599;a[0]=1.;j[0]=-100.
        # Endpoint velocity below limit can conceal an interior maximum.
        self.assertFalse(s._prefix_valid(p,v,a,j,.02))

    def test_rejected_future_continuation_keeps_native_sample_and_cache(self):
        a,b=shaper(),shaper(False)
        for s in (a,b):s.reset(Q)
        native_check=a._within_position_bounds
        a._within_position_bounds=lambda trajectory: native_check(trajectory) if trajectory is a._work else False
        rng=np.random.default_rng(9)
        for _ in range(350):
            target=np.clip(Q+rng.normal(0,.2,6),C.ARM_LOWER,C.ARM_UPPER)
            a.step(target,.02);b.step(target,.02)
            for x,y in zip(a.state,b.state):np.testing.assert_array_equal(x,y)
        self.assertGreater(a.task_rejected,0)
        self.assertEqual(a.task_accepted,0)

    def test_invalid_input_and_model_fail_before_mutating_state(self):
        s=shaper();s.reset(Q);before=[x.copy() for x in s.state]
        for target,dt in [(np.full(6,np.nan),.02),(Q,0.),(Q,.3)]:
            with self.assertRaises(ValueError):s.step(target,dt)
        for x,y in zip(before,s.state):np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):TaskSpaceReferenceShaper([.6]*6,[1.5]*6,[100.]*6,model=MODEL,frame_name='missing')

    def test_reset_discards_previous_task_trajectory(self):
        s=shaper();s.reset(Q)
        for _ in range(50):s.step(Q+.2,.02)
        s.reset(Q-.1)
        self.assertIsNone(s._cache)
        for _ in range(40):s.step(Q-.1,.02)
        np.testing.assert_array_equal(s.p,Q-.1)
        np.testing.assert_array_equal(s.v,np.zeros(6))

    def test_small_stationary_target_noise_remains_bounded(self):
        native,candidate=shaper(False),shaper()
        for s in (native,candidate):s.reset(Q)
        rng=np.random.default_rng(2026);samples=[[],[]]
        for k in range(1200):
            target=Q+rng.normal(0,.001,6)
            for j,s in enumerate((native,candidate)):
                s.step(target,.02)
                if k>=300:samples[j].append(s.p.copy())
        amplitudes=[np.degrees(np.std(x,axis=0)) for x in samples]
        self.assertTrue(np.all(amplitudes[1]<=np.maximum(amplitudes[0]*1.5,.02)))

    def test_fast_stop_and_residual_support_are_preserved(self):
        model=SimpleNamespace(torque=lambda q:np.array([0.,12.,-6.,-1.,0.,0.]))
        c=ContinuousLoadJointController(model,kp=33,kd=[20,20,20,2,2,2],ki=0,vmax=.6,
            amax=[1.5]*3+[1.25]*3,jmax=[100.]*3+[50.]*3,enable_hold_transfer=True,
            continuous_limit_guard=True,joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
            friction_comp=False,residual_metric='joint_load')
        c.shaper=shaper();c.reset(Q)
        for _ in range(400):c.step(Q,Q,.02)
        c.shaper.reset(Q+.01,v=np.ones(6)*.1)
        before=c.step(Q+.1,Q,.02)
        expected=before.kp*(before.pos-Q)+before.tau
        c.enter_hold(Q);after=c.step(Q+.2,Q,.02)
        np.testing.assert_array_equal(after.vel,np.zeros(6))
        np.testing.assert_allclose(after.tau,expected,atol=1e-9)
        c.resume_tracking(Q)
        for _ in range(20):cmd=c.step(Q+.05,Q,.02)
        self.assertGreater(np.linalg.norm(cmd.pos-Q),0.)


class FullTaskTests(Tests):
    def setUp(self):
        original=shaper
        experiment=patch(__name__+'.shaper',side_effect=lambda candidate=True:original(candidate,direction_guard=False))
        experiment.start();self.addCleanup(experiment.stop)


class IKMetricFullTaskTests(Tests):
    def setUp(self):
        original=shaper
        experiment=patch(__name__+'.shaper',side_effect=lambda candidate=True:original(candidate,
            direction_guard=False,characteristic_length=1.))
        experiment.start();self.addCleanup(experiment.stop)


class PoseProgressTests(unittest.TestCase):
    def test_cartesian_corrections_never_worsen_position_or_orientation_against_native(self):
        s=shaper();s.joint_distance_guard=False;s.pose_progress_guard=True;s.reset(Q)
        native=[];original=SynchronizedReferenceShaper.step
        def remember(instance,target,dt):
            result=original(instance,target,dt);native[:]=[instance.p.copy()];return result
        rng=np.random.default_rng(8011108)
        with patch.object(SynchronizedReferenceShaper,'step',remember):
            for _ in range(1100):
                target=np.clip(Q+rng.normal(0,.35,6),C.ARM_LOWER,C.ARM_UPPER)
                old=s.task_accepted;s.step(target,.02)
                if s.task_accepted==old:continue
                desired=s._pose(s.effective_target);a=s._pose(s.p);b=s._pose(native[0])
                self.assertLessEqual(np.linalg.norm(desired.translation-a.translation),
                                     np.linalg.norm(desired.translation-b.translation)+1.01e-10)
                self.assertLessEqual(np.linalg.norm(pin.log3(a.rotation.T@desired.rotation)),
                                     np.linalg.norm(pin.log3(b.rotation.T@desired.rotation))+1.01e-10)
                lo,hi=trajectory_position_bounds(s._cache)
                self.assertTrue(np.all(lo>=C.ARM_LOWER-1e-9));self.assertTrue(np.all(hi<=C.ARM_UPPER+1e-9))
        self.assertGreater(s.task_accepted,0)
        for _ in range(700):s.step(Q,.02)
        np.testing.assert_allclose(s.p,Q,atol=1e-8)


if __name__=='__main__':unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
