#!/usr/bin/env python3
"""Offline production-entry tests, using uninitialized/fake device objects."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController as HC, replace_joint_controller
from rebot_b601_teleop.supervised_sync_test import SupervisedSyncTestController as Base
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as Ordinary
from rebot_b601_teleop.joint_controller import JointController

PACKAGE = Path(__file__).resolve().parents[1]
MODEL = PACKAGE/'logs/load_support_root_audit/nominal_candidate.json'
Q = np.array([.1,-1.2,-1.,.1,.1,.1])


def old_controller():
    return JointController(6,kp=33,kd=[20,20,20,2,2,2],ki=0,vmax=.6,
        omega=7.5,amax=[1.5]*3+[1.25]*3,jmax=[100]*3+[50]*3,
        smooth_velocity_limit=True,dynamic_friction_rate=4.,enable_hold_transfer=True,
        continuous_limit_guard=True,joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER)


def object_only():
    h = HC.__new__(HC)
    h._progress_candidate = False
    old = old_controller()
    h.joint_controller = replace_joint_controller(old,SimpleNamespace(torque=lambda q:np.array([0.,12.,-6.,-1.,0.,0.])))
    h.joint_controller.reset(Q)
    h._q_meas = Q.copy();h._frozen = False;h._prev_x_button = False
    h._load_ready_reported = False;h._load_fault_reported = False
    h._completed_arm_input = (False,None);h._completed_cartesian_goal = None
    h.xr_client = SimpleNamespace(get_button_state_by_name=lambda name:True)
    return h


class Tests(unittest.TestCase):
    def test_force_slew_metadata_names_the_policy_and_keeps_validation_false(self):
        from rebot_b601_teleop.motion_friction import MotionFriction
        h=object_only();h._progress_candidate=True
        h._load_model_metadata={'path':'offline_only','hardware_validated':False}
        h._friction_model_metadata={'path':'offline_only','hardware_validated':False}
        h.solver=SimpleNamespace(describe=lambda:{'type':'offline_test'})
        h.joint_controller.motion_friction=MotionFriction([0,2.39,1.74,0,0,0],
            rate_policy='force_slew_zero_velocity_reset')
        with patch.object(Base,'_live_controller_json',return_value='{}'):
            info=json.loads(h._live_controller_json())
        self.assertEqual(info['progress_candidate']['version'],6)
        self.assertFalse(info['progress_candidate']['hardware_validated'])
        self.assertEqual(info['identified_friction']['rate_policy'],'force_slew_zero_velocity_reset')
        self.assertFalse(info['identified_friction']['uses_buttons'])

    def test_command_and_recorded_cartesian_goal_keep_one_completed_version(self):
        h=object_only();h.active={'right_arm':True};h._was_following=True;h._returning=False
        h._ik_joint_target=Q+.1;h._ik_target_pos=np.array([.3,.1,.2]);h._ik_target_quat=np.array([0.,0.,0.,1.])
        h._publish_completed_arm_input();_,target=h._command_target_input();saved=target.copy()
        h._ik_joint_target=Q+.2;h._ik_target_pos[0]+=.1;h._publish_completed_arm_input()
        # A new IK publication between command and recording must not relabel
        # the older command as if it had already used the newer Cartesian goal.
        record=h._target_pose_for_recording()
        np.testing.assert_array_equal(record['ee_pos'],[.3,.1,.2]);self.assertTrue(record['valid'])
        np.testing.assert_array_equal(h._command_input_snapshot.target,saved)
        h._command_target_input();self.assertAlmostEqual(h._target_pose_for_recording()['ee_pos'][0],.4)

    def test_completed_input_arrays_are_immutable_and_source_independent(self):
        h=object_only();h.active={'right_arm':True};h._ik_joint_target=Q.copy()
        h._ik_target_pos=np.array([.3,.1,.2]);h._ik_target_quat=np.array([0.,0.,0.,1.])
        h._publish_completed_arm_input();snapshot=h._completed_arm_input
        with self.assertRaises(ValueError):snapshot.target[0]=999
        with self.assertRaises(ValueError):snapshot.goal[0]=999
        h._ik_target_pos[0]=999;self.assertEqual(snapshot.goal[0],.3)

    def test_model_validation_fails_before_hardware_construction(self):
        with patch.object(Base,'__init__') as base:
            with self.assertRaisesRegex(ValueError,'not been validated'):
                HC(load_model_path=MODEL)
            base.assert_not_called()

    def test_changed_model_hash_fails_before_hardware(self):
        with patch.object(Base,'__init__') as base:
            with self.assertRaisesRegex(ValueError,'changed after'):
                HC(load_model_path=MODEL,expected_model_hash='wrong')
            base.assert_not_called()

    def test_explicit_validation_mode_keeps_model_label_false_and_does_not_rewrite_it(self):
        before = MODEL.read_bytes()
        def fake_init(h,*a,**kw):
            h.joint_controller = old_controller();h.joint_controller.reset(Q);h._q_meas = Q.copy()
        with patch.object(Base,'__init__',fake_init):
            h = HC(load_model_path=MODEL,supervised_model_validation=True,
                   expected_model_hash=hashlib.sha256(before).hexdigest())
        self.assertFalse(h._load_model_metadata['hardware_validated'])
        self.assertFalse(h.joint_controller.load_support_ready)
        self.assertEqual(MODEL.read_bytes(),before)

    def test_controller_replacement_keeps_gains_and_exact_shaper(self):
        old = old_controller()
        new = replace_joint_controller(old,SimpleNamespace(torque=lambda q:np.zeros(6)))
        self.assertIs(new.shaper,old.shaper)
        for key in ('kp','kd','ki','tau_max','command_tau_limit','friction_fc'):
            np.testing.assert_array_equal(getattr(new,key),getattr(old,key))
        self.assertEqual(new.dynamic_friction_rate,old.dynamic_friction_rate)
        self.assertEqual(new.hold_release_rate,old.hold_release_rate)

    def test_active_controller_cannot_be_replaced_and_unloaded(self):
        old = old_controller();old.reset(Q);old.step(Q,Q,.02)
        with self.assertRaisesRegex(ValueError,'before enable'):
            replace_joint_controller(old,SimpleNamespace(torque=lambda q:np.zeros(6)))

    def test_bad_start_pose_never_calls_enable(self):
        h = object_only();closed = []
        h.robot = SimpleNamespace(read_state=lambda:(np.full(7,np.nan),None,None),close=lambda:closed.append(True))
        with patch.object(Base,'_start_hardware') as start:
            with self.assertRaises(ValueError):h._start_hardware()
            start.assert_not_called()
        self.assertEqual(closed,[True])

    def test_start_read_failure_closes_without_enable(self):
        h = object_only();closed = []
        def read_failure():raise OSError('feedback unavailable')
        h.robot = SimpleNamespace(read_state=read_failure,close=lambda:closed.append(True))
        with patch.object(Base,'_start_hardware') as start:
            with self.assertRaises(OSError):h._start_hardware()
            start.assert_not_called()
        self.assertEqual(closed,[True])

    def test_start_failure_closes_opened_interface(self):
        h = object_only();closed = []
        h.robot = SimpleNamespace(read_state=lambda:(np.r_[Q,0.],None,None),close=lambda:closed.append(True))
        with patch.object(Base,'_start_hardware',side_effect=RuntimeError('startup failed')):
            with self.assertRaises(RuntimeError):h._start_hardware()
        self.assertEqual(closed,[True])

    def test_startup_hold_preserves_support_on_first_measured_pose_engagement(self):
        h=object_only();jc=h.joint_controller
        h.robot=SimpleNamespace(read_state=lambda:(np.r_[Q,0.],None,None),close=lambda:None)
        def start():
            jc.reset(Q)
            h._q_meas=Q.copy();h._frozen=True
        with patch.object(Base,'_start_hardware',side_effect=start):h._start_hardware()
        self.assertTrue(jc._holding)
        for _ in range(400):jc.step(Q,Q-.02,.02)
        h._q_meas=Q-.02
        q=h._q_meas.copy();before=jc._last_command
        torque=before.kp*(before.pos-q)+before.tau
        jc.resume_tracking(q);after=jc.step(q,q,.02,np.zeros(6))
        np.testing.assert_allclose(after.kp*(after.pos-q)+after.tau,torque,atol=1e-8)

    def test_unlock_waits_for_activation_ready(self):
        h = object_only()
        with patch.object(Base,'_pre_ik_update') as parent:
            h._pre_ik_update();self.assertTrue(h._frozen);parent.assert_not_called()
            for _ in range(400):h.joint_controller.step(Q,Q,.02)
            h._pre_ik_update();parent.assert_called_once()

    def test_fault_is_logged_as_frozen_before_recording(self):
        h = object_only()
        for _ in range(400):h.joint_controller.step(Q,Q,.02)
        h.joint_controller.gravity_support.model.torque=lambda q:np.full(6,np.nan)
        cmd = h.joint_controller.step(Q+.1,Q,.02)
        with patch.object(Base,'_telemetry_tick') as parent:
            h._telemetry_tick(cmd,None,True)
            self.assertTrue(h._frozen)
            np.testing.assert_array_equal(h._hold_target,cmd.pos)
            self.assertFalse(parent.call_args.args[2])

    def test_diagnostic_columns_and_default_telemetry_compatibility(self):
        h = object_only();values = h._extra_telemetry_values()
        extra = HC._TELE_HEADER.strip().split(',')[len(Ordinary._TELE_HEADER.strip().split(',')):]
        self.assertEqual(len(extra),130);self.assertEqual(len(values),len(extra))
        self.assertEqual(extra[-8:],[f'inertial_ff{i}' for i in range(1,7)]+['inertial_ff_scale','inertial_ff_fault'])
        np.testing.assert_array_equal(values[-8:],np.zeros(8))
        self.assertEqual(values[1:3],[0,0])
        self.assertEqual(Ordinary._extra_telemetry_values(Ordinary.__new__(Ordinary)),[])

    def test_ik_rejection_telemetry_is_numeric_for_csv_readers(self):
        h=object_only();h._progress_candidate=True
        h.solver=SimpleNamespace(last={'rejected':True},counts={})
        header=HC._TELE_HEADER.strip().split(',')[len(Ordinary._TELE_HEADER.strip().split(',')):]
        values=dict(zip(header,h._extra_telemetry_values()))
        self.assertIs(type(values['ik_pose_rejected']),int)
        self.assertEqual(values['ik_pose_rejected'],1)

    def test_exact_reference_telemetry_preserves_target_and_period_precision(self):
        h=object_only();h._last_control_dt=np.nextafter(.02,1.)
        h._last_q_target=Q+1e-11
        header=HC._TELE_HEADER.strip().split(',')[len(Ordinary._TELE_HEADER.strip().split(',')):]
        values=dict(zip(header,h._extra_telemetry_values()))
        self.assertEqual(float(values['reference_dt_exact']),h._last_control_dt)
        self.assertEqual(float(values['target_exact1']),h._last_q_target[0])

    def test_progress_mode_is_explicit_and_preserves_gains_and_limits(self):
        old=old_controller();previous=old.shaper
        for key,value in dict(synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2,
                              filter_speed_scale=.05,filter_velocity_tau=.1).items():setattr(previous,key,value)
        model=SimpleNamespace(torque=lambda q:np.zeros(6),model=object())
        with patch('rebot_b601_teleop.task_space_reference_shaper.TaskSpaceReferenceShaper',return_value=previous) as make, \
             patch('rebot_b601_teleop.modal_velocity_feedback.ModalVelocityFeedback') as damping:
            candidate=replace_joint_controller(old,model,progress_candidate=True)
        self.assertEqual(candidate.residual_metric,'reference_gated_joint_load')
        self.assertIs(candidate.velocity_feedback,damping.return_value)
        self.assertTrue(make.call_args.kwargs['direction_guard'])
        np.testing.assert_array_equal(candidate.kp,old.kp)
        np.testing.assert_array_equal(candidate.command_tau_limit,old.command_tau_limit)

    def test_live_launch_gate_requires_explicit_supervised_validation(self):
        sys.path.insert(0,str(PACKAGE/'scripts'))
        import start_synchronized_test as launcher
        argv = ['start_synchronized_test.py','--deps-dir','/tmp/unused_offline_deps',
                '--load-model',str(MODEL)]
        # Mock process replacement so this regression cannot enable a device,
        # even if the launch gate were accidentally removed.
        with patch.object(sys,'argv',argv), \
             patch.object(launcher,'check_profile',return_value=[]), \
             patch.dict(sys.modules,{'ruckig':SimpleNamespace(__version__='0.19.4',__file__='offline_fake')}), \
             patch.object(launcher.os,'execve') as launch, patch.object(launcher.os,'chdir'):
            with self.assertRaises(SystemExit) as error:launcher.main()
            self.assertEqual(error.exception.code,2)
            launch.assert_not_called()

    def test_press_waits_for_completed_fresh_target_and_release_is_immediate(self):
        h = object_only();h.active = {'right_arm':True}
        active,target = h._command_target_input()
        self.assertFalse(active);self.assertIsNone(target)
        h._completed_arm_input = (True,Q.copy())
        active,target = h._command_target_input()
        self.assertTrue(active);np.testing.assert_array_equal(target,Q)
        h.active['right_arm'] = False
        self.assertFalse(h._command_target_input()[0])

    def test_command_path_waits_for_new_target_then_moves_without_xr_gate(self):
        h = object_only();jc = h.joint_controller
        for _ in range(400):jc.step(Q,Q,.02)
        sent=[];recorded=[];noop=lambda *a,**kw:None
        h.robot=SimpleNamespace(has_gripper=False,
            send_mit=lambda p,v,*a,**kw:sent.append((p.copy(),v.copy())) or p)
        for name,value in dict(_started=True,_vel_meas=np.zeros(6),camera_interfaces=[],
            camera_interface=None,_hold_target=Q.copy(),active={'right_arm':True},
            _returning=False,_was_following=False,_cmd_was_returning=False,
            _last_cmd_ns=None,_last_control_dt=.02,enable_gripper=False,
            _gripper_meas=None,_gripper_torq=None,_tracking_motion_requested=False,
            _maybe_reload_tune=noop,_telemetry_tick=noop,
            _record_tick=lambda q,*args:recorded.append(q.copy()),profile=False).items():
            setattr(h,name,value)
        h._ik_joint_target=Q+.1  # stale result must not reach control
        h._ik_target_pos=np.array([.3,.1,.2]);h._ik_target_quat=np.array([0.,0.,0.,1.])
        with patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns',
                   side_effect=range(1_000_000_000,10_000_000_000,20_000_000)):
            Ordinary._send_command(h)
            np.testing.assert_array_equal(sent[-1][0],Q)
            h._publish_completed_arm_input();Ordinary._send_command(h)
            np.testing.assert_array_equal(sent[-1][0],Q)
            target=Q.copy();target[0]+=.01
            h._ik_joint_target=target;h._ik_target_pos[0]+=.001
            h._publish_completed_arm_input()
            for _ in range(100):Ordinary._send_command(h)
            self.assertGreater(sent[-1][0][0],Q[0])
            self.assertFalse(jc._awaiting_tracking_motion)
            last_action=recorded[-1].copy()
            self.assertGreater(np.max(abs(last_action-h._q_meas)),0.)
            h.active['right_arm']=False;Ordinary._send_command(h)
            np.testing.assert_array_equal(sent[-1][1],np.zeros(6))
            self.assertTrue(jc._holding)
            np.testing.assert_array_equal(recorded[-1],last_action)
            stopped_reference=sent[-1][0].copy()
            # Feedback changes during the stop must not overwrite the action.
            for drift in (0.,.001,-.001):
                h._q_meas=Q+drift
                Ordinary._send_command(h)
                np.testing.assert_array_equal(recorded[-1],last_action)
                np.testing.assert_array_equal(h._last_q_target,last_action)
                np.testing.assert_array_equal(sent[-1][0],stopped_reference)
                np.testing.assert_array_equal(sent[-1][1],np.zeros(6))

    def test_new_engagement_and_identical_goal_cannot_publish_ik_drift(self):
        h = object_only();h.active = {'right_arm':True}
        h._ik_joint_target = Q+.1
        h._ik_target_pos = np.array([.3,.1,.2]);h._ik_target_quat = np.array([0.,0.,0.,1.])
        h._publish_completed_arm_input()
        np.testing.assert_array_equal(h._completed_arm_input[1],Q)
        h._ik_joint_target = Q+.2
        h._publish_completed_arm_input()
        np.testing.assert_array_equal(h._completed_arm_input[1],Q)
        # No2mm/1degree motion threshold: a tiny actual Cartesian target
        # change publishes its completed IK result immediately.
        h._ik_target_pos[0] += 1e-7
        h._publish_completed_arm_input()
        np.testing.assert_array_equal(h._completed_arm_input[1],Q+.2)

    def test_adapter_publishes_completed_goal_after_ik_and_keeps_copy(self):
        h = object_only();h.active = {'right_arm':False}
        h._ik_joint_target = Q+.1
        h._ik_target_pos = np.array([.3,.1,.2]);h._ik_target_quat = np.array([0.,0.,0.,1.])
        with patch.object(Base,'_update_ik') as update:
            h._update_ik();update.assert_called_once()
        saved = h._completed_arm_input[1].copy()
        h._ik_joint_target[:] = -999.
        np.testing.assert_array_equal(h._completed_arm_input[1],saved)

    def test_unfreeze_reanchors_relative_input_without_low_level_xr_gate(self):
        h = object_only()
        for _ in range(400):h.joint_controller.step(Q,Q,.02)
        h._frozen = True
        h.ref_ee_xyz={'right_arm':np.ones(3)};h.ref_ee_quat={'right_arm':np.ones(4)}
        h.ref_controller_xyz={'right_arm':np.ones(3)};h.ref_controller_quat={'right_arm':np.ones(4)}
        h._completed_arm_input = (True,Q.copy())
        h._hold_target=Q+.02
        def unfreeze():h._frozen=False
        with patch.object(Base,'_pre_ik_update',side_effect=unfreeze):h._pre_ik_update()
        self.assertEqual(h._completed_arm_input,(False,None))
        np.testing.assert_array_equal(h._hold_target,Q+.02)
        np.testing.assert_array_equal(h._action_reference(),Q+.02)
        for field in ('ref_ee_xyz','ref_ee_quat','ref_controller_xyz','ref_controller_quat'):
            self.assertIsNone(getattr(h,field)['right_arm'])

    def test_xr_mapping_preserves_tiny_deltas_without_motion_intent_threshold(self):
        h = object_only();h.R_headset_world=np.eye(3);h.scale_factor=.8
        h.ref_controller_xyz={'right_arm':None};h.ref_controller_quat={'right_arm':None}
        pose=np.array([.1,.2,.3,0.,0.,0.,1.])
        delta,_=h._process_xr_pose(pose,'right_arm')
        np.testing.assert_array_equal(delta,np.zeros(3))
        pose[0]+=1e-5
        delta,_=h._process_xr_pose(pose,'right_arm')
        self.assertAlmostEqual(delta[0],8e-6,places=12)


if __name__=='__main__':unittest.main(verbosity=2)
