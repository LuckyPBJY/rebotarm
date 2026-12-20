#!/usr/bin/env python3
"""Offline PSD, passivity-sector, noise, fault and handoff checks; no devices."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pinocchio as pin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController
MODEL=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
Q=np.array([.2,-2.4,-2.5,1.,-.3,-.5]);KP=np.full(6,33.);KD=np.array([20,20,20,2,2,2.])


class Tests(unittest.TestCase):
    def test_psd_bounded_torque_and_velocity_error_sector(self):
        rng=np.random.default_rng(15);f=ModalVelocityFeedback(MODEL)
        for _ in range(1000):
            q=rng.uniform(C.ARM_LOWER+.05,C.ARM_UPPER-.05);v=rng.normal(0,.4,6);ref=rng.normal(0,.4,6)
            f.prepare(q,v,KP,KD,float(rng.uniform(.01,.06)));tau=f.torque(ref)
            self.assertIsNone(f.fault)
            self.assertGreaterEqual(float(np.linalg.eigvalsh(f.matrix).min()),-1e-10)
            self.assertGreaterEqual(float((ref-v)@tau),-1e-10)
            self.assertLessEqual(float(abs(tau).max()),3.+1e-10)
            np.testing.assert_array_equal(tau[3:],np.zeros(3))

    def test_stop_feedback_never_pushes_with_measured_velocity(self):
        f=ModalVelocityFeedback(MODEL)
        for sign in (1.,-1.,1.,-1.):
            v=np.array([.3,.5,-.4,0,0,0])*sign
            f.prepare(Q,v,KP,KD,.02);tau=f.torque(np.zeros(6))
            self.assertLessEqual(float(v@tau),1e-12)

    def test_zero_velocity_error_has_zero_torque_despite_filter_memory(self):
        f=ModalVelocityFeedback(MODEL);f.prepare(Q,np.ones(6),KP,KD,.02);f.torque(np.zeros(6))
        f.prepare(Q,np.ones(6)*-.1,KP,KD,.02)
        np.testing.assert_array_equal(f.torque(np.ones(6)*-.1),np.zeros(6))

    def test_model_relative_sampled_damping_budget(self):
        f=ModalVelocityFeedback(MODEL);data=MODEL.createData()
        for dt in (.01,.02,.08,.15):
            f.prepare(Q,np.zeros(6),KP,KD,dt)
            M=pin.crba(MODEL,data,np.r_[Q,0,0])[:3,:3].copy()
            eig,U=np.linalg.eigh(M);inverse_root=(U*(1/np.sqrt(eig)))@U.T
            ratio=np.linalg.eigvalsh(dt*inverse_root@f.matrix@inverse_root).max()
            self.assertLessEqual(float(ratio),.25+1e-10)

    def test_fault_retains_last_psd_matrix_and_latches(self):
        f=ModalVelocityFeedback(MODEL);f.prepare(Q,np.zeros(6),KP,KD,.02);before=f.matrix.copy()
        with patch('rebot_b601_teleop.modal_velocity_feedback.pin.crba',side_effect=RuntimeError('model failed')):
            f.prepare(Q,np.ones(6)*.1,KP,KD,.02)
        self.assertTrue(f.fault);np.testing.assert_array_equal(f.matrix,before)
        f.prepare(Q,np.ones(6)*-.1,KP,KD,.02)
        self.assertTrue(f.fault);self.assertLessEqual(float(f.torque(np.zeros(6))@f.raw_velocity),1e-12)

    def test_reset_clears_fault_and_internal_history(self):
        f=ModalVelocityFeedback(MODEL);f.prepare(Q,None,KP,KD,.02)
        self.assertTrue(f.fault);f.reset();f.prepare(Q,np.zeros(6),KP,KD,.02)
        self.assertIsNone(f.fault)
        np.testing.assert_array_equal(f.torque(np.zeros(6)),np.zeros(6))

    def test_inputs_unchanged_and_stationary_noise_small(self):
        f=ModalVelocityFeedback(MODEL);rng=np.random.default_rng(3);torques=[]
        for _ in range(500):
            velocity=rng.normal(0,.0025,6);before=velocity.copy()
            f.prepare(Q,velocity,KP,KD,.02);torques.append(f.torque(np.zeros(6)))
            np.testing.assert_array_equal(velocity,before)
        self.assertLess(float(np.max(np.abs(torques))),.05)

    def test_unsupported_live_gain_change_is_a_fault(self):
        f=ModalVelocityFeedback(MODEL);bad=KP.copy();bad[1]=10
        f.prepare(Q,np.zeros(6),bad,KD,.02);self.assertTrue(f.fault)

    def test_control_stop_removes_motion_assist_without_folding_damping_into_load(self):
        g=np.array([0.,12.,-6.,-1.,0.,0.]);f=ModalVelocityFeedback(MODEL)
        c=ContinuousLoadJointController(SimpleNamespace(torque=lambda q:g.copy()),kp=33,kd=KD,ki=0,
            vmax=.6,amax=[1.5]*3+[1.25]*3,jmax=[100]*3+[50]*3,
            enable_hold_transfer=True,continuous_limit_guard=True,joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
            friction_comp=False,residual_metric='reference_gated_joint_load',velocity_feedback=f)
        c.reset(Q)
        for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
        c.shaper.reset(Q+.015,v=np.ones(6)*.15)
        before=c.step(Q+.1,Q,.02,np.zeros(6))
        support=before.kp*(before.pos-Q)+before.tau-f.applied
        c.enter_hold(Q);after=c.step(Q+.2,Q,.02,np.zeros(6))
        np.testing.assert_array_equal(after.vel,np.zeros(6))
        np.testing.assert_allclose(after.tau,support,atol=1e-10)
        np.testing.assert_array_equal(f.applied,np.zeros(6))

    def test_damping_model_failure_enters_powered_hold_preserves_gravity(self):
        f=ModalVelocityFeedback(MODEL);g=np.array([0.,12.,-6.,-1.,0.,0.])
        c=ContinuousLoadJointController(SimpleNamespace(torque=lambda q:g.copy()),kp=33,kd=KD,ki=0,
            vmax=.6,enable_hold_transfer=True,continuous_limit_guard=True,
            joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,friction_comp=False,velocity_feedback=f)
        c.reset(Q)
        for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
        with patch('rebot_b601_teleop.modal_velocity_feedback.pin.crba',side_effect=RuntimeError('failed')):
            cmd=c.step(Q+.1,Q,.02,np.zeros(6))
        self.assertTrue(c.load_support_fault);self.assertTrue(c._holding)
        np.testing.assert_array_equal(c.gravity_support.frame.applied,g)
        np.testing.assert_array_equal(cmd.vel,np.zeros(6))

    def test_payload_emergency_rebase_does_not_double_count_feedback(self):
        feedback=ModalVelocityFeedback(MODEL);q=np.full(6,-.04);v=np.full(6,-.1)
        c=ContinuousLoadJointController(SimpleNamespace(torque=lambda q:np.zeros(6)),kp=33,kd=KD,ki=0,
            vmax=.6,tau_max=np.full(6,.05),enable_hold_transfer=True,continuous_limit_guard=True,
            joint_lower=np.full(6,-3.14),joint_upper=np.zeros(6),friction_comp=False,
            residual_metric='reference_gated_joint_load',velocity_feedback=feedback)
        c.reset(q)
        for _ in range(400):c.step(q,q,.02,np.zeros(6))
        c.shaper.reset(q+.02,v=np.ones(6)*.2)
        first=c.step(np.zeros(6),q,.02,v)
        self.assertTrue(c.limit_guard_emergency)
        self.assertLessEqual(float(abs(first.tau).max()),.050000001)
        for _ in range(10):
            after=c.step(q,q,.02,v)
            self.assertLessEqual(float(abs(after.tau).max()),.050000001)
            np.testing.assert_array_equal(after.vel,np.zeros(6))

    def test_continuous_policy_output_is_independent_of_xr_motion_flags(self):
        controllers=[]
        for _ in range(2):
            c=ContinuousLoadJointController(SimpleNamespace(torque=lambda q:np.array([0.,12.,-6.,-1.,0.,0.])),
                kp=33,kd=KD,ki=0,vmax=.6,enable_hold_transfer=True,continuous_limit_guard=True,
                joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,friction_comp=False,
                residual_metric='reference_gated_joint_load',velocity_feedback=ModalVelocityFeedback(MODEL))
            c.reset(Q)
            for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
            controllers.append(c)
        for k in range(120):
            measured=Q.copy();measured[1]+=.0001*k
            if k==40:
                for c in controllers:c.enter_hold(measured)
            if k==60:
                for c in controllers:c.resume_tracking(measured)
            controllers[0].set_tracking_motion(bool(k%2))
            commands=[c.step(Q+.03,measured,.02,np.zeros(6)) for c in controllers]
            for field in ('pos','vel','tau'):
                np.testing.assert_array_equal(getattr(commands[0],field),getattr(commands[1],field))


if __name__=='__main__':unittest.main(verbosity=2)
