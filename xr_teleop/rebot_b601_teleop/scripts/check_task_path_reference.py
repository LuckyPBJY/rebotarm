#!/usr/bin/env python3
"""Offline path candidate invariants; no device imports or measured-state edits."""
import argparse
from pathlib import Path
import sys
import unittest
import numpy as np
import pinocchio as pin

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--deps-dir',type=Path,required=True)
args,remaining=parser.parse_known_args()
sys.path[:0]=[str(args.deps_dir.resolve()),str(Path(__file__).resolve().parents[1])]
from rebot_b601_teleop import config as C
from rebot_b601_teleop.offline_task_path_shaper import TaskPathReferenceShaper,TaskPathContinuationShaper,FeedbackTaskPathShaper
from rebot_b601_teleop.synchronized_reference_shaper import trajectory_position_bounds

MODEL=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
Q=np.array([.1,-1.4,-1.1,.2,.2,.1])


def shaper(continuation=False):
    cls=(FeedbackTaskPathShaper if continuation=='feedback' else
         TaskPathContinuationShaper if continuation else TaskPathReferenceShaper)
    return cls([.6]*6,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3,
        model=MODEL,frame_name='gripper_tcp',lower=C.ARM_LOWER,upper=C.ARM_UPPER,
        task_gain=5.,synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)


class Tests(unittest.TestCase):
    def test_feedback_progress_does_not_freeze_or_shrink_constant_legal_goal(self):
        s=FeedbackTaskPathShaper([.6]*6,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3,
            model=MODEL,frame_name='gripper_tcp',lower=C.ARM_LOWER,upper=C.ARM_UPPER,
            task_gain=5.,synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
        s.reset(Q);target=Q+np.array([.12,-.15,.08,.1,-.1,.08]);measured=Q.copy()
        for _ in range(1400):
            s.prepare_feedback(measured,np.full(6,33.),np.ones(6))
            s.step(target,.02)
            self.assertGreater(s.progress_factor,0.)
        np.testing.assert_array_equal(measured,Q)
        np.testing.assert_allclose(s._requested_task_target,target,atol=0.)
        np.testing.assert_allclose(s.p,target,atol=1e-8)
        np.testing.assert_allclose(s.v,0,atol=1e-8)
        self.assertLess(s.progress_factor,1.)
        s.reset(Q)
        with self.assertRaises(RuntimeError):s.step(target,.02)
        for bad in (np.full(6,np.nan),np.zeros(5)):
            with self.assertRaises(ValueError):s.prepare_feedback(bad,np.full(6,33.),np.ones(6))

    def test_random_changing_targets_preserve_prefix_and_terminal_motion_bounds(self):
        rng=np.random.default_rng(20261109)
        for continuation in (False,True,'feedback'):
            s=shaper(continuation);s.reset(Q)
            for _ in range(600):
                dt=float(rng.uniform(.012,.028));p,v,a=[x.copy() for x in s.state]
                target=np.clip(Q+rng.normal(0,.35,6),C.ARM_LOWER,C.ARM_UPPER)
                if hasattr(s,'prepare_feedback'):
                    s.prepare_feedback(s.p+rng.normal(0,.03,6),np.full(6,33.),np.ones(6))
                s.step(target,dt)
                self.assertTrue(np.all(abs(s.p-p)<=s.vmax*dt+1e-8))
                self.assertTrue(np.all(abs(s.v)<=s.vmax+1e-8))
                self.assertTrue(np.all(abs(s.a)<=s.amax+1e-8))
                self.assertTrue(np.all(abs(s.v-v)<=s.amax*dt+1e-7))
                self.assertTrue(np.all(abs(s.a-a)<=s.jmax*dt+1e-6))
                low,high=trajectory_position_bounds(s._cache)
                self.assertTrue(np.all(low>=s.lower-1e-9));self.assertTrue(np.all(high<=s.upper+1e-9))

    def test_constant_target_settles_without_buttons_or_observation_reanchoring(self):
        for continuation in (False,True):
            s=shaper(continuation);s.reset(Q);target=Q+np.array([.12,-.15,.08,.1,-.1,.08])
            original=target.copy()
            for _ in range(650):s.step(target,.02)
            np.testing.assert_array_equal(target,original)
            np.testing.assert_allclose(s.p,target,atol=1e-8)
            np.testing.assert_allclose(s.v,0,atol=1e-8);np.testing.assert_allclose(s.a,0,atol=1e-8)

    def test_invalid_input_cannot_change_reference_state(self):
        s=shaper();s.reset(Q);old=[x.copy() for x in s.state]
        for target,dt in [(Q,0.),(Q,float('nan')),(np.full(6,np.nan),.02)]:
            with self.assertRaises(ValueError):s.step(target,dt)
            for x,y in zip(old,s.state):np.testing.assert_array_equal(x,y)

    def test_reset_stops_reference_immediately_and_clears_cache(self):
        s=shaper();s.reset(Q)
        for _ in range(40):s.step(Q+.2,.02)
        s.reset(Q)
        self.assertIsNone(s._cache)
        np.testing.assert_array_equal(s.p,Q)
        np.testing.assert_array_equal(s.v,np.zeros(6));np.testing.assert_array_equal(s.a,np.zeros(6))


if __name__=='__main__':unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
