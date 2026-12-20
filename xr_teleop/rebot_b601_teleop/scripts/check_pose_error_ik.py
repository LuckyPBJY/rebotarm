#!/usr/bin/env python3
"""Real kinematics and fake-failure regressions; no hardware construction."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_pose_error_ik import build
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController as HC
from rebot_b601_teleop.supervised_sync_test import SupervisedSyncTestController as Base


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot,cls.guard,cls.task,cls.idx=build(.001,scaled_manipulability=.05)

    def seed(self,q):
        self.robot.state.q[self.idx]=q
        self.robot.state.qd[:]=0.;self.robot.state.qdd[:]=0.
        self.robot.update_kinematics()
        self.task.T_world_frame=self.robot.get_T_world_frame('gripper_tcp').copy()

    def test_stationary_fixed_point_at_extended_and_limit_near_poses(self):
        rng=np.random.default_rng(21)
        for q in [np.radians([-11.224,-155.239,-149.665,18.633,-2.83,1.716]),
                  *rng.uniform(C.ARM_LOWER+.02,C.ARM_UPPER-.02,(30,6))]:
            self.seed(q)
            for _ in range(25):self.guard.solve(True)
            np.testing.assert_array_equal(self.robot.state.q[self.idx],q)

    def test_tiny_target_changes_are_not_filtered_by_an_input_deadband(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q)
        target=np.array(self.task.T_world_frame);target[0,3]+=1e-7
        self.task.T_world_frame=target;self.guard.solve(True)
        self.assertGreater(np.max(abs(self.robot.state.q[self.idx]-q)),1e-10)
        self.assertLess(self.guard.last['cost_after'],self.guard.last['cost_before'])

    def test_secondary_weight_is_error_scaled_and_zero_at_the_goal(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q);self.guard.solve(True)
        self.assertEqual(self.guard.last['secondary_weight'],0.)
        target=np.array(self.task.T_world_frame);target[0,3]+=.001;self.task.T_world_frame=target
        self.guard.solve(True);small=self.guard.last['secondary_weight']
        self.assertGreater(small,0.);self.assertLess(small,.00002)
        self.seed(q);target=np.array(self.task.T_world_frame);target[0,3]+=.05;self.task.T_world_frame=target
        self.guard.solve(True)
        self.assertGreater(self.guard.last['secondary_weight'],small)
        self.assertLessEqual(self.guard.last['secondary_weight'],.03)

    def test_large_motion_target_is_not_capped_to_an_anchor_envelope(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q)
        goal_q=q.copy();goal_q[0]+=.5
        self.robot.state.q[self.idx]=goal_q;self.robot.update_kinematics()
        target=self.robot.get_T_world_frame('gripper_tcp').copy();self.seed(q)
        self.task.T_world_frame=target
        for _ in range(100):
            self.guard.solve(True)
            self.assertFalse(self.guard.last['rejected'])
            self.assertLessEqual(self.guard.last['cost_after'],self.guard.last['cost_before']+1e-24)
        self.assertGreater(self.robot.state.q[self.idx][0]-q[0],.45)

    def test_backend_exception_rolls_back_partial_state(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q)
        target=np.array(self.task.T_world_frame);target[0,3]+=.01;self.task.T_world_frame=target
        raw=self.guard.solver
        def fail(integrate):
            self.robot.state.q[self.idx]=np.nan
            raise RuntimeError('injected backend fault')
        self.guard.solver=SimpleNamespace(dt=.02,problem=SimpleNamespace(regularization=.02),solve=fail)
        try:self.guard.solve(True)
        finally:self.guard.solver=raw
        np.testing.assert_array_equal(self.robot.state.q[self.idx],q)
        self.assertTrue(self.guard.last['rejected'])

    def test_nonfinite_goal_does_not_change_state(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q)
        target=np.array(self.task.T_world_frame);target[0,3]=np.nan;self.task.T_world_frame=target
        with self.assertRaises(ValueError):self.guard.solve(True)
        np.testing.assert_array_equal(self.robot.state.q[self.idx],q)

    def test_invalid_backend_result_cannot_escape_transaction(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q)
        target=np.array(self.task.T_world_frame);target[0,3]+=.01;self.task.T_world_frame=target
        raw=self.guard.solver
        def invalid(integrate):self.robot.state.q[self.idx]=C.ARM_UPPER+1.
        self.guard.solver=SimpleNamespace(dt=.02,problem=SimpleNamespace(regularization=.02),solve=invalid)
        try:self.guard.solve(True)
        finally:self.guard.solver=raw
        self.assertTrue(self.guard.last['rejected'])
        np.testing.assert_array_equal(self.robot.state.q[self.idx],q)

    def test_nonlinear_overshoot_is_backtracked_as_one_joint_step(self):
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);self.seed(q)
        goal=q.copy();goal[0]+=.2
        self.robot.state.q[self.idx]=goal;self.robot.update_kinematics()
        target=self.robot.get_T_world_frame('gripper_tcp').copy();self.seed(q);self.task.T_world_frame=target
        raw=self.guard.solver
        def overshoot(integrate):
            candidate=q.copy();candidate[0]+=1.;self.robot.state.q[self.idx]=candidate
        self.guard.solver=SimpleNamespace(dt=.02,problem=SimpleNamespace(regularization=.02),solve=overshoot)
        try:self.guard.solve(True)
        finally:self.guard.solver=raw
        self.assertFalse(self.guard.last['rejected'])
        self.assertGreater(self.guard.last['backtracks'],0)
        self.assertLess(self.guard.last['cost_after'],self.guard.last['cost_before'])

    def test_first_input_joint_and_cartesian_anchors_use_same_retained_action(self):
        h=HC.__new__(HC);h._progress_candidate=True;h._frozen=False
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);measured=q-.15
        h._hold_target=q.copy();h._q_meas=measured.copy()
        h._feedback_record_snapshot=dict(obs=dict(qpos=np.r_[measured,0.]),sequence=5)
        h.manipulator_config={'right_arm':{'link_name':'gripper_tcp'}}
        h._joint_idx=dict(zip(C.ARM_JOINT_NAMES,self.idx))
        h.placo_robot=self.robot;h._completed_arm_input=(False,None)
        self.robot.state.q[self.idx]=q;self.robot.update_kinematics()
        expected=self.robot.get_T_world_frame('gripper_tcp').copy()
        with patch.object(Base,'_update_robot_state'):h._update_robot_state()
        h.R_headset_world=np.eye(3);h.scale_factor=.8
        h.ref_controller_xyz={'right_arm':None};h.ref_controller_quat={'right_arm':None}
        delta,_=h._process_xr_pose([.1,.2,.3,0,0,0,1.],'right_arm')
        np.testing.assert_array_equal(delta,0.)
        np.testing.assert_array_equal(self.robot.state.q[self.idx],q)
        pos,quat=h._get_link_pose('gripper_tcp')
        np.testing.assert_allclose(pos,expected[:3,3],atol=1e-15)
        h.active={'right_arm':True};h._completed_cartesian_goal=None;h._ik_joint_target=q+.2
        h._ik_target_pos=pos;h._ik_target_quat=quat
        h._q_meas[:]=99.  # later feedback cannot replace this cycle's anchor
        h._publish_completed_arm_input()
        np.testing.assert_array_equal(h._completed_arm_input[1],q)

    def test_ik_warm_start_uses_own_published_target(self):
        h=HC.__new__(HC);h._progress_candidate=True
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);h._completed_arm_input=(True,q.copy())
        h._hold_target=q-.01;h._feedback_record_snapshot=object()
        h._joint_idx=dict(zip(C.ARM_JOINT_NAMES,self.idx))
        h.manipulator_config={'right_arm':{'link_name':'gripper_tcp'}}
        h.placo_robot=self.robot
        h.placo_robot.state.qd[:]=.123;h.placo_robot.state.qdd[:]=.234
        with patch.object(Base,'_update_robot_state'):h._update_robot_state()
        np.testing.assert_array_equal(h.placo_robot.state.q[self.idx],q)
        np.testing.assert_array_equal(h.placo_robot.state.qd,np.full_like(h.placo_robot.state.qd,.123))
        np.testing.assert_array_equal(h.placo_robot.state.qdd,np.full_like(h.placo_robot.state.qdd,.234))
        np.testing.assert_array_equal(h._ik_cycle_action_anchor,q-.01)
        self.assertIs(h._ik_cycle_feedback,h._feedback_record_snapshot)

    def test_repeated_goal_can_finish_validated_ik_convergence(self):
        h=HC.__new__(HC);h._progress_candidate=True;h._frozen=False
        q=np.array([.1,-1.2,-1.,.2,-.2,.1]);h.active={'right_arm':True}
        h._completed_arm_input=(True,q.copy());h._ik_target_pos=np.array([.3,0,.2])
        h._ik_target_quat=np.array([1.,0,0,0]);h._completed_cartesian_goal=np.r_[h._ik_target_pos,h._ik_target_quat]
        h._ik_joint_target=q+.001
        h._publish_completed_arm_input()
        np.testing.assert_array_equal(h._completed_arm_input[1],q+.001)


if __name__=='__main__':unittest.main(verbosity=2)
