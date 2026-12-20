#!/usr/bin/env python3
"""Offline production-path tests for one feedback owner; no device construction."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
from rebot_b601_teleop.joint_controller import JointController


class OwnershipTests(unittest.TestCase):
    def test_command_uses_completed_ik_target_not_mutable_solver_state(self):
        sent=[];noop=lambda *args,**kwargs:None
        jc=JointController(6,friction_comp=False,use_shaper=False)
        jc.reset(np.full(6,-.1))
        shim=SimpleNamespace(robot=SimpleNamespace(has_gripper=False,
            send_mit=lambda p,*args,**kwargs:sent.append(p.copy()) or p),
            _started=True,_q_meas=np.full(6,-.1),_vel_meas=np.zeros(6),
            camera_interfaces=[],camera_interface=None,_hold_target=np.full(6,-.1),
            active={'right_arm':True},_returning=False,_was_following=True,
            _cmd_was_returning=False,_frozen=False,joint_controller=jc,
            _last_cmd_ns=None,_last_control_dt=.02,enable_gripper=False,
            _gripper_meas=None,_gripper_torq=None,_tracking_motion_requested=True,
            _maybe_reload_tune=noop,_telemetry_tick=noop,_record_tick=noop,profile=False,
            _ik_joint_target=np.full(6,-.2),
            placo_robot=SimpleNamespace(state=SimpleNamespace(q=np.full(9,-999.))))
        shim._command_target_input=lambda:HC._command_target_input(shim)
        HC._send_command(shim)
        np.testing.assert_allclose(shim._last_q_target,np.full(6,-.2))
        np.testing.assert_allclose(sent[0],np.full(6,-.2))

    def test_one_feedback_read_per_control_tick_and_no_ik_polling(self):
        reads=[];sent=[];snapshots=[];temperatures=[]
        def read():
            i=len(reads)+1;reads.append(i)
            return np.full(7,i*.01),np.full(7,i*.02),np.full(7,i*.03)
        def read_temperatures():
            temperatures.append(len(reads))
            return np.full(7,30.+len(reads)),np.full(7,40.+len(reads))
        shim=SimpleNamespace(robot=SimpleNamespace(read_state=read,read_temperatures=read_temperatures),_started=True,
            _q_meas=None,_joint_idx=dict(zip(C.ARM_JOINT_NAMES,range(6))),
            placo_robot=SimpleNamespace(state=SimpleNamespace(q=np.zeros(9)),update_kinematics=lambda:None),
            _last_q_target=np.full(6,123.),_returning=False,profile=False,dt=.02,
            _fk_ee_pose=lambda q,g:(q[:3].copy(),np.array([0.,0.,0.,1.])))
        shim._read_hardware_feedback=lambda:HC._read_hardware_feedback(shim)
        def send():
            sent.append(shim._q_meas.copy());snapshots.append(shim._feedback_record_snapshot)
            np.testing.assert_array_equal(shim._t_mos,np.full(7,30.+len(reads)))
        shim._send_command=send
        with patch('rebot_b601_teleop.hardware_controller.time.sleep',return_value=None):
            deadline=0.
            for _ in range(100):
                deadline=HC._control_tick(shim,deadline)
                # Even if upstream calls IK state update twice, motor reads
                # remain exactly one per command tick.
                HC._update_robot_state(shim);HC._update_robot_state(shim)
        self.assertEqual(len(reads),100);self.assertEqual(len(sent),100)
        self.assertEqual(len(temperatures),100)
        for i,(q,snapshot) in enumerate(zip(sent,snapshots),1):
            self.assertEqual(snapshot['sequence'],i)
            np.testing.assert_allclose(q,np.full(6,i*.01))
            np.testing.assert_allclose(snapshot['obs']['qpos'][:6],q)
            np.testing.assert_allclose(snapshot['obs']['ee_pos'],q[:3])
            self.assertLessEqual(snapshot['read_start_ns'],snapshot['read_end_ns'])
        np.testing.assert_array_equal(shim.placo_robot.state.q[:6],np.full(6,123.))

    def test_ik_loop_hooks_once_without_outer_hardware_read(self):
        calls=[]
        class Stop:
            def is_set(self):return bool(calls.count('ik'))
            def wait(self,duration):calls.append('wait')
            def set(self):calls.append('stop')
        shim=SimpleNamespace(dt=.02,visualize_placo=False,
            _update_gripper_target=lambda:calls.append('gripper'),
            _update_ik=lambda:calls.append('ik'),
            _update_robot_state=lambda:(_ for _ in ()).throw(AssertionError('outer state update forbidden')))
        HC._ik_thread(shim,Stop())
        self.assertEqual(calls.count('ik'),1);self.assertEqual(calls.count('gripper'),1)
        self.assertNotIn('stop',calls)

    def test_reference_pose_uses_atomic_feedback_snapshot(self):
        ee='gripper_tcp';shim=SimpleNamespace(manipulator_config={'right_arm':{'link_name':ee}},
            _feedback_record_snapshot={'obs':{'ee_pos':np.array([1.,2.,3.]),'ee_quat':np.array([0.,0.,0.,1.])}},
            _obs_ee_pos=np.full(3,999.),_obs_ee_quat=np.full(4,999.))
        pos,quat=HC._get_link_pose(shim,ee)
        np.testing.assert_array_equal(pos,[1.,2.,3.]);np.testing.assert_array_equal(quat,[0.,0.,0.,1.])
        pos[:]=0.;np.testing.assert_array_equal(shim._feedback_record_snapshot['obs']['ee_pos'],[1.,2.,3.])


if __name__=='__main__':unittest.main(verbosity=2)
