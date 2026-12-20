#!/usr/bin/env python3
"""Verify action FK before shaping, using actual URDF and fake hardware only."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest

import h5py
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin
import placo

sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
from rebot_b601_teleop import config as C
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
from rebot_b601_teleop.recorder import EpisodeRecorder
from check_compact_recording import sample
from check_dataset import check_episode


class ActionRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=pin.buildModelFromUrdf(str(C.DEFAULT_REAL_URDF_PATH))
        cls.data=cls.model.createData()
        cls.frame=cls.model.getFrameId('gripper_tcp')

    def fk(self,q):
        pin.framesForwardKinematics(self.model,self.data,np.r_[q,0.,0.])
        return self.data.oMf[self.frame].homogeneous.copy()

    def fake(self):
        robot=placo.RobotWrapper(str(C.DEFAULT_REAL_URDF_PATH))
        robot.state.q[:7]=[0.,0.,0.,0.,0.,0.,1.]
        measured=np.array([-.1,-.25,-.3,.15,-.2,.1])
        pose=self.fk(measured)
        f=NS(recorder=object(), _fk_robot=robot,_fk_idx=C.joint_offsets(robot),
            manipulator_config={'right_arm':{'link_name':'gripper_tcp'}},
            _q_meas=measured.copy(),_vel_meas=np.zeros(6),_torq_meas=np.ones(6),
            _gripper_meas=np.array([C.gripper_travel_to_motor_rad(.04)]),
            _gripper_vel=np.zeros(1),_gripper_torq=np.array([.6]),
            _obs_ee_pos=pose[:3,3].copy(),_obs_ee_quat=tf.quaternion_from_matrix(pose),
            enable_gripper=True,_frozen=False,_returning=False,active={'right_arm':True},
            _current_gripper_travel=lambda:0., _grab_camera_frames=lambda:{},
            _target_pose_for_recording=lambda:{'ee_pos':np.zeros(3),'ee_quat':[1.,0,0,0],'valid':True})
        f._fk_ee_pose=lambda q,g:HC._fk_ee_pose(f,q,g)
        return f

    def assert_pose(self,position,quaternion,q,tol=1e-6):
        expected=self.fk(q)
        np.testing.assert_allclose(position,expected[:3,3],atol=tol,rtol=0)
        np.testing.assert_allclose(tf.quaternion_matrix(quaternion)[:3,:3],expected[:3,:3],atol=tol,rtol=0)

    def test_production_capture_uses_action_joints_and_preserves_obs_and_command(self):
        f=self.fake();captured={};f._recording_tick=lambda **kw:captured.update(kw)
        target=np.array([.3,-.7,-.6,.2,.1,-.2]);command=np.array([.05,-.15,-.2,.1,.2,.05])
        target_copy=target.copy();command_copy=command.copy()
        control=NS(tau=np.linspace(.1,.6,6),vel=np.linspace(.01,.06,6))
        HC._record_tick(f,target,command,f._gripper_meas.copy(),control)
        self.assert_pose(captured['action']['ee_pos'],captured['action']['ee_quat'],target)
        self.assertGreater(np.linalg.norm(captured['action']['ee_pos']-self.fk(command)[:3,3]),.01)
        self.assert_pose(captured['obs']['ee_pos'],captured['obs']['ee_quat'],f._q_meas)
        np.testing.assert_array_equal(captured['cmd']['qpos'][:6],command)
        np.testing.assert_array_equal(captured['cmd']['tau_ff'],control.tau)
        np.testing.assert_array_equal(captured['cmd']['vel_ff'],control.vel)
        np.testing.assert_array_equal(captured['action']['qpos'][:6],target)
        np.testing.assert_array_equal(target,target_copy)
        np.testing.assert_array_equal(command,command_copy)
        self.assertEqual(captured['action']['gripper_binary'],[1])

    def test_written_paired_actions_have_consistent_fk_and_reader_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,simulated=False,camera_expected=True,camera_trigger='base',
                camera_info=[{'serial':'base'},{'serial':'wrist'}])
            base=time.monotonic_ns();r.start_episode('not stored',start_mono_ns=base)
            f=self.fake();command=np.array([.05,-.15,-.2,.1,.2,.05])
            control=NS(tau=np.ones(6)*.1,vel=np.ones(6)*.02)
            for i in range(30):
                s=sample(i,base)
                target=np.array([.3,-.7,-.6,.2,.1,-.2])+i*.001
                captured={};f._recording_tick=lambda **kw:captured.update(kw)
                f._grab_camera_frames=lambda:s['frames']
                pose=self.fk(target)
                f._target_pose_for_recording=lambda:{'ee_pos':pose[:3,3],
                    'ee_quat':tf.quaternion_from_matrix(pose),'valid':True}
                HC._record_tick(f,target,command,f._gripper_meas.copy(),control)
                r.add(t_mono_ns=s['t_mono_ns'],dt=s['dt'],obs=captured['obs'],
                    action=captured['action'],cmd=captured['cmd'],flags=captured['flags'],
                    target=captured['target'],frames=captured['frames'],
                    t_state_mono_ns=s['t_state_mono_ns'],feedback_sequence=i)
            r.end_episode(success=True,end_mono_ns=base+600_000_000)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as file:
                self.assertEqual(list(file.attrs),[])
                for prefix in ('',):
                    a=file[prefix+'action'];self.assertEqual(set(a),{'joints','eef'})
                    qpos=a['joints/qpos'][:];eef=a['eef'][:];self.assertGreater(len(qpos),10)
                    for q,pose in zip(qpos,eef):
                        self.assert_pose(pose[:3],pose[3:7],q[:6])
                    np.testing.assert_array_equal(qpos[:,-1],1)
                    np.testing.assert_array_equal(eef[:,-1],qpos[:,-1])
                    self.assertNotIn(prefix+'cmd',file)
                    self.assertNotIn(prefix+'target',file)
                output=io.StringIO()
                with contextlib.redirect_stdout(output):check_episode('new action semantics',file)
                self.assertNotIn('IK位置残差',output.getvalue())
                self.assertIn('目标到实测偏差（含整形与执行）',output.getvalue())


if __name__=='__main__':unittest.main(verbosity=2)
