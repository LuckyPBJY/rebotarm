#!/usr/bin/env python3
"""Per-axis arm-speed propagation and validation, with fake devices only."""
from pathlib import Path
import sys,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
PKG=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PKG/'vendor/ruckig_0.19.4_accepted'),str(PKG),str(PKG/'scripts')]
import tyro
import teleop_real
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import JointController
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HW
from rebot_b601_teleop.continuous_load_test import replace_joint_controller
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
LIMITS=[.7]*3+[.6]*3


class Tests(unittest.TestCase):
    def test_cli_reaches_controller_with_exact_six_axis_limits(self):
        fake=NS(run=lambda:None)
        with patch.object(teleop_real,'RebotB601DMHardwareController',return_value=fake) as make:
            tyro.cli(teleop_real.main,args=['--arm-vmax',*map(str,LIMITS)])
        self.assertEqual(make.call_args.kwargs['arm_vmax'],LIMITS)
        self.assertEqual(make.call_args.kwargs['shaper_vmax'],C.DEFAULT_SHAPER_VMAX)

    def test_bad_vectors_rejected_before_any_controller_construction(self):
        for limits in ([.7]*5,[.7]*7,[.7]*5+[0.],[.7]*5+[-.1],[.7]*5+[float('nan')]):
            with self.subTest(limits=limits),patch.object(teleop_real,'RebotB601DMHardwareController') as make:
                with self.assertRaises(ValueError):teleop_real.main(arm_vmax=limits)
                make.assert_not_called()

    def test_direct_hardware_api_also_rejects_bad_vector_before_device_calls(self):
        with patch('rebot_b601_teleop.hardware_controller.HardwareTeleopController.__init__') as parent:
            with self.assertRaises(ValueError):HW(arm_vmax=[.7]*5)
            parent.assert_not_called()

    def test_limits_survive_continuous_load_and_task_reference_replacement(self):
        old=JointController(6,vmax=LIMITS,amax=[1.5]*3+[1.25]*3,jmax=[100.]*3+[50.]*3,
            kp=33,kd=[20,20,20,2,2,2],ki=0,smooth_velocity_limit=True,
            joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
            enable_hold_transfer=True,continuous_limit_guard=True)
        old.shaper=SynchronizedReferenceShaper(old.shaper.vmax,old.shaper.amax,old.shaper.jmax,
            lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
        model=NS(model=NS(),torque=lambda q:np.zeros(6))
        # Inspect the construction boundary; no kinematics or device startup.
        with patch('rebot_b601_teleop.modal_velocity_feedback.ModalVelocityFeedback'), \
             patch('rebot_b601_teleop.task_space_reference_shaper.TaskSpaceReferenceShaper',return_value=old.shaper) as make:
            new=replace_joint_controller(old,model,progress_candidate=True)
        np.testing.assert_array_equal(make.call_args.args[0],LIMITS)
        np.testing.assert_array_equal(new.shaper.vmax,LIMITS)
        np.testing.assert_array_equal(new.shaper.amax,[1.5]*3+[1.25]*3)
        np.testing.assert_array_equal(new.shaper.jmax,[100.]*3+[50.]*3)
        np.testing.assert_array_equal(new.kp,old.kp);np.testing.assert_array_equal(new.kd,old.kd)

    def test_scalar_compatibility_and_gripper_limits_remain_separate(self):
        old=JointController(6,vmax=.6);new=JointController(6,vmax=LIMITS)
        grip=JointController(1,vmax=C.GRIPPER_VMAX,amax=C.GRIPPER_AMAX,jmax=C.GRIPPER_JMAX)
        self.assertEqual(old.shaper_vmax,.6)
        np.testing.assert_array_equal(old.shaper.vmax,[.6]*6)
        np.testing.assert_array_equal(new.shaper.vmax,LIMITS)
        self.assertEqual(grip.shaper.vmax[0],C.GRIPPER_VMAX)


if __name__=='__main__':unittest.main(verbosity=2)
