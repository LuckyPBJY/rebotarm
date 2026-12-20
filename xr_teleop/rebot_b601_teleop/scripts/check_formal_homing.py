#!/usr/bin/env python3
"""Real V5 controller/FK, synthetic feedback and fake transport. No devices."""
import contextlib,io,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np,pinocchio as pin
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
from check_release_finish import controller as hardware_fixture,Q,GOAL
from check_coordinated_execution import controller as v5
from rebot_b601_teleop.formal_teleop import FormalTeleopController as HC
from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController as Legacy
from rebot_b601_teleop import config as C

def fixture():
    base=hardware_fixture();h=HC.__new__(HC);h.__dict__.update(base.__dict__)
    c=v5();c.reset(Q)
    for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
    c.enter_hold(Q);h.joint_controller=c
    h._record_tick=lambda q,*args:setattr(h,'recorded',q.copy())
    h.return_duration=2.;h.now=0.;h._home_now=lambda:h.now
    model=c.gravity_support.model.model;data=model.createData();frame=model.getFrameId('gripper_tcp')
    state=NS(q=np.r_[Q,0.,0.],qd=np.zeros(8),qdd=np.zeros(8))
    def update():pin.framesForwardKinematics(model,data,state.q)
    h.placo_robot=NS(state=state,update_kinematics=update,get_T_world_frame=lambda name:data.oMf[frame].homogeneous.copy())
    h._joint_idx=dict(zip(C.ARM_JOINT_NAMES,range(6)));h.manipulator_config={'right_arm':dict(control_trigger='grip')}
    for field in ['ref_ee_xyz','ref_ee_quat','ref_controller_xyz','ref_controller_quat']:setattr(h,field,{'right_arm':None})
    update();h._prev_x_button=False
    h.xr_client=NS(get_button_state_by_name=lambda name:False,get_key_value_by_name=lambda name:0.)
    h._mit_delivery_healthy=True;h._feedback_delivery_healthy=True
    return h
def tick(h,feedback=True):
    with patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns',return_value=h.clock_ns):HC._send_command(h)
    h.clock_ns+=20_000_000;cmd=h.joint_controller._last_command
    if feedback:h._q_meas=cmd.pos.copy();h._vel_meas=cmd.vel.copy()
    return cmd
def home_tick(h,feedback=True):
    owned=h._drive_return_to_zero()
    if owned:h._publish_completed_arm_input()
    cmd=tick(h,feedback=feedback);h.now+=.02
    return cmd

class Tests(unittest.TestCase):
    def test_normal_v5_commands_remain_identical_when_not_homing(self):
        h,old=fixture(),fixture()
        for _ in range(60):
            x=tick(h)
            with patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns',return_value=old.clock_ns):Legacy._send_command(old)
            old.clock_ns+=20_000_000;y=old.joint_controller._last_command
            old._q_meas=y.pos.copy();old._vel_meas=y.vel.copy()
            for field in ['pos','vel','tau','kp','kd']:np.testing.assert_array_equal(getattr(x,field),getattr(y,field))
            np.testing.assert_array_equal(h.recorded,old.recorded)

    def test_real_a_poll_publishes_home_action_and_control_consumes_it(self):
        h=fixture();h._prev_a_button=False;h._sample_xr_health=lambda:None
        h.xr_client.get_button_state_by_name=lambda name:name=='A'
        h._ik_target_pos=np.zeros(3);h._ik_target_quat=np.array([1.,0.,0.,0.])
        h._update_ik();self.assertTrue(h._returning)
        duration=h.return_duration_actual;anchor=h._hold_target.copy()
        np.testing.assert_array_equal(h._completed_arm_input.target,anchor)
        h.now=duration/2;h._update_ik()
        self.assertEqual(h.return_duration_actual,duration)
        np.testing.assert_allclose(h._completed_arm_input.target,anchor*.5,atol=1e-14)
        tick(h);np.testing.assert_allclose(h.recorded,anchor*.5,atol=1e-14)

    def test_homing_owns_action_with_no_start_reset_and_respects_v5_limits(self):
        h=fixture()
        for _ in range(10):tick(h)
        retained=h._hold_target.copy();previous_v=h.joint_controller.shaper.v.copy();previous_a=h.joint_controller.shaper.a.copy()
        bias=h.joint_controller.hold_bias.copy();h._start_return_to_zero()
        np.testing.assert_array_equal(h.joint_controller.hold_bias,bias)
        self.assertTrue(h._returning);self.assertFalse(h._frozen)
        home_tick(h);np.testing.assert_array_equal(h.recorded,retained)
        previous_a=h.joint_controller.shaper.a.copy()
        rows=1
        while h._returning and rows<1000:
            before=h._returning;cmd=home_tick(h);rows+=1
            self.assertIsNone(h.joint_controller.load_support_fault);self.assertFalse(h.joint_controller.limit_guard_emergency)
            c=h.joint_controller
            self.assertTrue(np.all(abs(c.shaper.v)<=c.shaper.vmax+1e-9))
            self.assertTrue(np.all(abs(c.shaper.a)<=c.shaper.amax+1e-9))
            self.assertTrue(np.all((cmd.pos>=C.ARM_LOWER-1e-9)&(cmd.pos<=C.ARM_UPPER+1e-9)))
            if h._returning:
                self.assertTrue(np.all(abs(c.shaper.a-previous_a)/.02<=c.shaper.jmax+1e-5))
            previous_a=c.shaper.a.copy()
        self.assertLess(rows,1000);self.assertTrue(h._frozen);self.assertFalse(h._returning)
        np.testing.assert_array_equal(h._hold_target,np.zeros(6))
        self.assertLess(max(abs(h._q_meas)),np.radians(1.5));self.assertGreater(rows,100)
        np.testing.assert_array_equal(h.joint_controller.kp,np.ones(6)*33)
        np.testing.assert_array_equal(h.joint_controller.shaper.amax,[2.,2.,2.,1.25,1.25,1.25])

    def test_x_interrupts_home_without_changing_retained_action(self):
        h=fixture();tick(h);h._start_return_to_zero()
        for _ in range(20):home_tick(h)
        retained=h._hold_target.copy();h.xr_client.get_button_state_by_name=lambda n:n=='X'
        h._pre_ik_update();self.assertFalse(h._returning);self.assertTrue(h._frozen)
        tick(h);np.testing.assert_array_equal(h._hold_target,retained)
        np.testing.assert_array_equal(h.joint_controller.shaper.v,np.zeros(6))
        self.assertFalse(h._drive_return_to_zero())

    def test_pending_feedback_fault_prevents_start_and_cancels_running_home(self):
        h=fixture();h._feedback_delivery_healthy=False;h._start_return_to_zero();self.assertFalse(h._returning)
        h._feedback_delivery_healthy=True;h._start_return_to_zero();self.assertTrue(h._returning)
        h._feedback_delivery_healthy=False;self.assertFalse(h._drive_return_to_zero());self.assertTrue(h._frozen)

    def test_unreached_zero_is_reported_as_failure_and_freezes(self):
        h=fixture();h._start_return_to_zero();h._q_meas=np.ones(6)*.1;h._vel_meas=np.zeros(6)
        h.joint_controller.shaper.p[:]=0.;h.joint_controller.shaper.v[:]=0.
        h.now=h.return_duration_actual;h._drive_return_to_zero()
        h.now+=.6
        with contextlib.redirect_stdout(io.StringIO()) as out:h._drive_return_to_zero()
        self.assertIn('未完全到零位',out.getvalue());self.assertFalse(h._returning);self.assertTrue(h._frozen)

    def test_x_has_priority_over_simultaneous_a(self):
        h=fixture();h.xr_client.get_button_state_by_name=lambda name:True
        h._pre_ik_update();self.assertTrue(h._frozen)
        h._start_return_to_zero();self.assertFalse(h._returning)

if __name__=='__main__':unittest.main(verbosity=2)
