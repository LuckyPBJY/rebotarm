#!/usr/bin/env python3
"""Production XR/IK engagement flow with real FK/IK and fake inputs. No devices."""
from pathlib import Path
import sys,unittest
from types import SimpleNamespace as NS
import meshcat.transformations as tf
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
from audit_pose_error_ik import build
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController as HC


class ReengagementTests(unittest.TestCase):
    def setUp(self):
        self.robot,self.solver,self.task,self.idx=build(.001,scaled_manipulability=.05)
        self.anchor=np.array([.1,-1.2,-1.,.2,-.2,.1])
        self.measured=self.anchor+np.array([0.,-.25,-.3,0.,0.,0.])
        self.grip=0.;self.pose=np.array([.1,.2,.3,0.,0.,0.,1.])
        self.h=HC.__new__(HC);h=self.h
        for k,v in dict(_progress_candidate=True,_frozen=False,_returning=False,
                _last_q_target=self.anchor.copy(),_hold_target=self.anchor.copy(),
                _q_meas=self.measured.copy(),_completed_arm_input=(False,None),
                _completed_cartesian_goal=None,_ik_joint_target=self.anchor.copy(),
                _ik_target_pos=np.zeros(3),_ik_target_quat=np.array([1.,0,0,0]),
                _joint_idx=dict(zip(C.ARM_JOINT_NAMES,self.idx)),
                placo_robot=self.robot,solver=self.solver,active={'right_arm':False},
                ref_ee_xyz={'right_arm':None},ref_ee_quat={'right_arm':None},
                ref_controller_xyz={'right_arm':None},ref_controller_quat={'right_arm':None},
                effector_task={'right_arm':self.task},effector_control_mode={'right_arm':'pose'},
                manipulator_config={'right_arm':dict(link_name='gripper_tcp',control_trigger='grip',pose_source='controller')},
                R_headset_world=np.eye(3),scale_factor=.8,
                _pre_ik_update=lambda:None,_sample_xr_health=lambda:None,
                _poll_return_button=lambda:None,_drive_return_to_zero=lambda:False,
                _update_motion_tracker_tasks=lambda:None).items():setattr(h,k,v)
        h.xr_client=NS(get_key_value_by_name=lambda name:self.grip,
                       get_pose_by_name=lambda name:self.pose.copy())
        self.feedback(self.measured)

    def fk(self,q):
        old=self.robot.state.q.copy();self.robot.state.q[self.idx]=q
        self.robot.update_kinematics();T=self.robot.get_T_world_frame('gripper_tcp').copy()
        self.robot.state.q=old;self.robot.update_kinematics();return T

    def feedback(self,q):
        T=self.fk(q);self.h._q_meas=q.copy()
        self.h._feedback_record_snapshot=dict(sequence=1,obs=dict(qpos=np.r_[q,0.],
              ee_pos=T[:3,3].copy(),ee_quat=tf.quaternion_from_matrix(T)))

    def tick(self,consume=True):
        self.h._update_ik()
        active,target=self.h._completed_arm_input
        if consume and active:
            self.h._hold_target=target.copy();self.h._last_q_target=target.copy()
        return active,target.copy()

    def test_press_and_stationary_hand_use_retained_action_fk(self):
        self.tick();self.grip=1.
        active,q=self.tick();self.assertTrue(active)
        np.testing.assert_array_equal(q,self.anchor)
        expected=self.fk(self.anchor)
        np.testing.assert_allclose(self.h.ref_ee_xyz['right_arm'],expected[:3,3],atol=1e-14)
        for _ in range(30):
            _,q=self.tick();np.testing.assert_array_equal(q,self.anchor)

    def test_release_hand_reposition_and_new_feedback_cannot_rebase_action(self):
        self.grip=1.;self.tick()
        self.pose[0]+=.01
        for _ in range(20):self.tick()
        latched=self.h._hold_target.copy();self.assertGreater(np.max(abs(latched-self.anchor)),1e-5)
        self.grip=0.
        for _ in range(10):self.tick()
        np.testing.assert_array_equal(self.h._hold_target,latched)
        self.pose[:3]+=[.15,-.07,.1]
        self.pose[3:]=[np.sin(.3),0.,0.,np.cos(.3)]
        self.feedback(self.measured-.03)
        self.grip=1.;active,q=self.tick()
        self.assertTrue(active);np.testing.assert_array_equal(q,latched)
        np.testing.assert_allclose(self.h.ref_ee_xyz['right_arm'],self.fk(latched)[:3,3],atol=1e-14)
        np.testing.assert_allclose(self.task.T_world_frame[:3,:3],self.fk(latched)[:3,:3],atol=1e-14)
        for _ in range(30):
            _,q=self.tick();np.testing.assert_array_equal(q,latched)
        self.pose[0]+=1e-5;self.tick()
        self.assertGreater(np.max(abs(self.h._hold_target-latched)),1e-10)

    def test_cycle_reference_is_an_owned_copy(self):
        self.h._update_robot_state();expected=self.h._ik_cycle_action_anchor.copy()
        self.h._hold_target[:]=99.
        self.grip=1.;self.h.active['right_arm']=True
        self.h._ik_target_pos=self.h._ik_cycle_action_pose[:3,3].copy()
        self.h._ik_target_quat=tf.quaternion_from_matrix(self.h._ik_cycle_action_pose)
        self.h._publish_completed_arm_input()
        np.testing.assert_array_equal(self.h._completed_arm_input.target,expected)
        self.assertFalse(self.h._completed_arm_input.target.flags.writeable)

    def test_first_startup_without_action_can_seed_from_feedback_once(self):
        self.h._hold_target=None;self.h._last_q_target=None
        self.grip=1.;_,q=self.tick()
        np.testing.assert_array_equal(q,self.measured)
        self.grip=0.;self.tick();self.feedback(self.measured+.05)
        self.grip=1.;_,again=self.tick()
        np.testing.assert_array_equal(again,q)

    def test_resume_keeps_action_and_approaches_it_through_existing_motion_limits(self):
        from check_continuous_load_hardware import old_controller
        from rebot_b601_teleop.continuous_load_test import replace_joint_controller
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as Ordinary
        from unittest.mock import patch
        h=self.h
        h.joint_controller=replace_joint_controller(old_controller(),NS(torque=lambda q:np.zeros(6)))
        jc=h.joint_controller;jc.reset(self.measured)
        for _ in range(400):jc.step(self.measured,self.measured,.02,np.zeros(6))
        jc.enter_hold(self.measured)
        sent=[];recorded=[];noop=lambda *args,**kw:None
        for k,v in dict(robot=NS(has_gripper=False,send_mit=lambda p,*args,**kw:sent.append(p.copy()) or p),
                _started=True,_vel_meas=np.zeros(6),camera_interfaces=[],camera_interface=None,
                _was_following=False,_cmd_was_returning=False,_last_cmd_ns=None,_last_control_dt=.02,
                enable_gripper=False,_gripper_meas=None,_gripper_torq=None,
                _maybe_reload_tune=noop,_telemetry_tick=noop,
                _record_tick=lambda q,*args:recorded.append(q.copy()),profile=False).items():setattr(h,k,v)
        self.grip=1.;self.tick()
        with patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns',
                   side_effect=range(1_000_000_000,10_000_000_000,20_000_000)):
            previous=self.measured.copy()
            for _ in range(40):
                Ordinary._send_command(h)
                np.testing.assert_array_equal(recorded[-1],self.anchor)
                self.assertLessEqual(np.max(abs(sent[-1]-previous)-jc.shaper.vmax*.02),1e-8)
                previous=sent[-1].copy()
            self.assertGreater(np.max(abs(sent[-1]-self.measured)),1e-3)
            self.grip=0.;self.tick();Ordinary._send_command(h)
            np.testing.assert_array_equal(recorded[-1],self.anchor)
            np.testing.assert_array_equal(jc._last_command.vel,np.zeros(6))


if __name__=='__main__':unittest.main(verbosity=2)
