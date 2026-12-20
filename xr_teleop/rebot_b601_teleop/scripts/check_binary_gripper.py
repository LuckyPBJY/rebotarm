#!/usr/bin/env python3
"""Binary open/close mapping and recorder intent tests with fake hardware only."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from rebot_b601_teleop.binary_gripper import closed_from_travel, travel_from_closed
from rebot_b601_teleop import config as C
from rebot_b601_teleop.recording_layout import state_values
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC


class BinaryTests(unittest.TestCase):
    def test_zero_opens_and_one_closes_using_current_calibration(self):
        for command, angle in [(0, C.GRIPPER_OPEN_RAD), (1, C.GRIPPER_CLOSED_RAD)]:
            travel=travel_from_closed(command,C.GRIPPER_TRAVEL_M)
            self.assertEqual(closed_from_travel(travel,C.GRIPPER_TRAVEL_M),command)
            self.assertEqual(C.gripper_travel_to_motor_rad(travel),angle)

    def test_nonbinary_inputs_are_rejected_before_any_target_assignment(self):
        fake=NS(gripper_pos_target={'right_arm':{C.GRIPPER_JOINT_NAME:.05}})
        for value in [-1, .2, 2, float('nan'), float('inf')]:
            with self.assertRaises(ValueError): HC.set_gripper_binary(fake,value)
            self.assertEqual(fake.gripper_pos_target['right_arm'][C.GRIPPER_JOINT_NAME],.05)

    def test_pico_half_trigger_and_model_binary_use_the_same_endpoint_mapping(self):
        fake=NS(gripper_pos_target={'right_arm':{C.GRIPPER_JOINT_NAME:.05}})
        for travel, expected in [(.05,.05),(.026,.05),(.025,0.),(.01,0.),(0.,0.)]:
            fake.gripper_pos_target['right_arm'][C.GRIPPER_JOINT_NAME]=travel
            self.assertEqual(HC._current_gripper_travel(fake),expected)
        for command in [0,1]:
            HC.set_gripper_binary(fake,command)
            self.assertEqual(HC._current_gripper_travel(fake),travel_from_closed(command,.05))

    def test_grasped_object_does_not_turn_close_intent_into_an_open_label(self):
        captured={};grip_angle=C.gripper_travel_to_motor_rad(.04)
        fake=NS(recorder=object(), _gripper_meas=np.array([grip_angle]),
            _gripper_vel=np.zeros(1), _gripper_torq=np.array([.6]),
            _q_meas=np.zeros(6),_vel_meas=np.zeros(6),_torq_meas=np.zeros(6),
            _obs_ee_pos=np.zeros(3),_obs_ee_quat=np.array([1.,0,0,0]),
            enable_gripper=True,_frozen=False,_returning=False,active={'right_arm':True},
            _current_gripper_travel=lambda:0.,
            _fk_ee_pose=lambda q,g:(np.zeros(3),np.array([1.,0,0,0])),
            _target_pose_for_recording=lambda:{'ee_pos':np.zeros(3),'ee_quat':[1.,0,0,0],'valid':True},
            _recording_tick=lambda **kw:captured.update(kw),_grab_camera_frames=lambda:{})
        HC._record_tick(fake,np.zeros(6),np.zeros(6),np.array([grip_angle]))
        self.assertEqual(captured['action']['gripper_binary'],[1])
        values=state_values(captured)
        self.assertEqual(values['action/joints/qpos'][-1],1)
        self.assertEqual(values['action/eef'][-1],1)
        self.assertEqual(values['obs/joints/qpos'][-1],0)
        self.assertEqual(values['obs/eef'][-1],0)
        self.assertNotIn('cmd/gripper',values)
        self.assertEqual(values['obs/joints/qpos'].shape,(7,))
        self.assertEqual(values['obs/joints/qvel'][-1],0)
        self.assertEqual(values['obs/joints/qtau'][-1],0)

    def test_missing_gripper_state_is_not_fabricated(self):
        from check_compact_recording import sample
        s=sample(0,1_000_000_000)
        s['obs']={'qpos':np.zeros(6)}
        with self.assertRaises(ValueError):state_values(s)


if __name__ == '__main__':unittest.main(verbosity=2)
