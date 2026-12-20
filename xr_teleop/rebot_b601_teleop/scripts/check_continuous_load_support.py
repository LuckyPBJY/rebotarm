#!/usr/bin/env python3
"""Offline load-activation, fault and handoff tests; no device construction."""
from pathlib import Path
import argparse
import sys
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController as Controller

Q = np.array([.1,-1.2,-1.,.1,.1,.1])
SYNC_SHAPER = None


def controller(torque=None, **extra):
    value = np.array([0.,12.,-6.,-1.,0.,0.] if torque is None else torque)
    model = SimpleNamespace(torque=lambda q:value.copy())
    result = Controller(model, kp=33, kd=[20,20,20,2,2,2], ki=0, vmax=.6,
        amax=[1.5]*3+[1.25]*3, jmax=[100.]*3+[50.]*3, omega=7.5,
        smooth_velocity_limit=True, friction_comp=False, enable_hold_transfer=True,
        continuous_limit_guard=True, joint_lower=C.ARM_LOWER, joint_upper=C.ARM_UPPER, **extra)
    if SYNC_SHAPER is not None:
        old = result.shaper
        result.shaper = SYNC_SHAPER(old.vmax,old.amax,old.jmax,omega=old.omega,
            lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
            target_filter_tau=.04,target_filter_tau_max=.2)
    return result


def ready(c, q=Q):
    for _ in range(400):c.step(q, q, .02, np.zeros(6))
    assert c.load_support_ready


def drive(cmd, q):
    return cmd.kp*(cmd.pos-q)+np.clip(cmd.kd,0,5)*cmd.vel+cmd.tau


class Tests(unittest.TestCase):
    def test_optional_boundary_reserve_refreshes_nominal_gravity_without_friction_model(self):
        import pinocchio as pin
        model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
        c=controller();c.gravity_support.model.model=model
        c._continuous_guard.inward_reserve=True
        c.reset(Q)
        np.testing.assert_array_equal(c._continuous_guard.gravity_reference,np.zeros(6))
        ready(c)
        q=Q.copy();q[1]+=.2
        c.step(q,q,.02,np.zeros(6))
        expected=pin.computeGeneralizedGravity(model,model.createData(),np.r_[q,0.,0.])[:6]
        np.testing.assert_allclose(c._continuous_guard.gravity_reference,expected,atol=1e-12)
        self.assertEqual(c._continuous_guard.reserve_activation,1.)
        self.assertIsNone(c.motion_friction)

    def test_startup_ramp_is_bounded_and_locks_motion_until_ready(self):
        c = controller();c.reset(Q)
        prior = np.zeros(6)
        for _ in range(200):
            cmd = c.step(Q+.1, Q, .02, np.zeros(6))
            np.testing.assert_array_equal(cmd.pos, Q)
            np.testing.assert_array_equal(cmd.vel, np.zeros(6))
            applied = c.gravity_support.frame.applied
            self.assertLessEqual(abs(applied-prior).max(), 2.*.02+1e-12)
            prior = applied.copy()
        self.assertFalse(c.load_support_ready)
        ready(c)
        np.testing.assert_allclose(c.gravity_support.frame.applied, [0,12,-6,-1,0,0], atol=1e-12)

    def test_continuous_model_torque_in_hold_and_tracking(self):
        c = controller();c.reset(Q);ready(c)
        c.gravity_support.model.torque = lambda q:np.array([0.,12.+2*(q[1]-Q[1]),-6.,-1.,0.,0.])
        c.enter_hold(Q)
        q = Q.copy();q[1] += .01
        c.step(q, q, .02, np.zeros(6))
        self.assertAlmostEqual(c.gravity_support.frame.applied[1], 12.02)
        c.resume_tracking(q);c.set_tracking_motion(True)
        c.step(q, q, .02, np.zeros(6))
        self.assertAlmostEqual(c.gravity_support.frame.applied[1], 12.02)

    def test_release_and_repeated_resume_do_not_double_count_gravity(self):
        c = controller();c.reset(Q);ready(c)
        c.seed_residual(Q, np.array([0.,1.,-.5,.2,0.,0.]))
        before = c.step(Q, Q, .02, np.zeros(6))
        for _ in range(10):
            c.enter_hold(Q)
            after = c.step(Q, Q, .02, np.zeros(6))
            np.testing.assert_allclose(drive(after,Q), drive(before,Q), atol=1e-10)
            np.testing.assert_array_equal(after.vel, np.zeros(6))
            c.resume_tracking(Q)
            after = c.step(Q, Q, .02, np.zeros(6))
            np.testing.assert_allclose(drive(after,Q), drive(before,Q), atol=1e-10)

    def test_startup_replaces_existing_transferred_support(self):
        c = controller();c.reset(Q)
        bias = np.array([0.,15.,-7.,-1.2,0.,0.])
        c.seed_residual(Q, bias)
        for _ in range(350):
            cmd = c.step(Q, Q, .02, np.zeros(6))
            np.testing.assert_allclose(cmd.tau, bias, atol=1e-10)
        self.assertTrue(c.load_support_ready)
        np.testing.assert_allclose(c.hold_bias, [0,3,-1,-.2,0,0], atol=1e-10)

    def test_release_mid_ramp_keeps_total_support_continuous(self):
        c = controller();c.reset(Q)
        for _ in range(40):before = c.step(Q, Q, .02, np.zeros(6))
        c.enter_hold(Q)
        for _ in range(350):
            after = c.step(Q, Q, .02, np.zeros(6))
            np.testing.assert_allclose(drive(after,Q), drive(before,Q), atol=1e-9)

    def test_stationary_support_never_decays_with_elapsed_time_or_button_flag(self):
        a, b = controller(), controller()
        for c in (a,b):c.reset(Q);ready(c);c.seed_residual(Q, np.ones(6)*.5)
        for _ in range(500):
            a.set_tracking_motion(True);b.set_tracking_motion(False)
            ca, cb = a.step(Q,Q,.02), b.step(Q,Q,.02)
            np.testing.assert_allclose(ca.tau, cb.tau, atol=1e-12)
            np.testing.assert_array_equal(a.hold_bias, np.ones(6)*.5)

    def test_residual_retires_on_measured_pose_change_and_does_not_reappear(self):
        c = controller();c.reset(Q);ready(c);c.seed_residual(Q, np.ones(6))
        moved = Q.copy();moved[0] += .1
        prior = c.hold_bias.copy()
        for _ in range(100):
            c.set_tracking_motion(False);c.step(moved,moved,.02)
            self.assertLessEqual(abs(c.hold_bias-prior).max(), .02000001)
            prior = c.hold_bias.copy()
        self.assertLess(c.hold_bias.max(), .3)
        retired = c.hold_bias.copy()
        for _ in range(100):c.step(Q,Q,.02)
        np.testing.assert_allclose(c.hold_bias, retired, atol=1e-10)

    def test_fault_latches_last_gravity_and_enters_powered_hold(self):
        for failure in ('exception','nan','over_budget'):
            c = controller();c.reset(Q);ready(c)
            before = c.step(Q,Q,.02)
            previous_g = c.gravity_support.frame.applied.copy()
            def fail(q):
                if failure=='exception':raise RuntimeError('model error')
                return np.full(6,np.nan if failure=='nan' else 1000.)
            c.gravity_support.model.torque = fail
            after = c.step(Q+.1,Q,.02)
            self.assertTrue(c.load_support_fault);self.assertTrue(c._holding)
            np.testing.assert_array_equal(c.gravity_support.frame.applied, previous_g)
            np.testing.assert_allclose(drive(after,Q), drive(before,Q), atol=1e-10)
            np.testing.assert_array_equal(after.vel, np.zeros(6))
            c.gravity_support.model.torque = lambda q:np.zeros(6)
            c.step(Q+.2,Q,.02)
            np.testing.assert_array_equal(c.gravity_support.frame.applied, previous_g)
            with self.assertRaises(RuntimeError):c.resume_tracking(Q)

    def test_start_pose_validation_fails_without_discarding_old_state(self):
        c = controller();c.reset(Q);ready(c)
        before = c.shaper.p.copy();gravity = c.gravity_support.frame.applied.copy()
        c.gravity_support.model.torque = lambda q:np.full(6,np.nan)
        with self.assertRaises(ValueError):c.reset(Q+.01)
        np.testing.assert_array_equal(c.shaper.p,before)
        np.testing.assert_array_equal(c.gravity_support.frame.applied,gravity)

    def test_gain_change_cannot_silently_remove_support(self):
        c = controller();c.reset(Q);ready(c);before = c.step(Q,Q,.02)
        c.gravity_ff_scale = 0.
        after = c.step(Q+.1,Q,.02)
        self.assertTrue(c.load_support_fault)
        np.testing.assert_allclose(after.tau,before.tau,atol=1e-10)

    def test_invalid_input_and_configuration(self):
        c = controller();c.reset(Q)
        for dt in (0.,-1.,np.nan,.3):
            with self.assertRaises(ValueError):c.step(Q,Q,dt)
        for opts in ({'startup_rate':0.},{'minimum_startup_s':0.},{'residual_pose_scale':0.}):
            with self.assertRaises(ValueError):controller(**opts)

    def test_moving_release_keeps_support_and_removes_only_velocity_feedforward(self):
        c = controller();c.reset(Q);ready(c)
        c.shaper.reset(Q+.03, v=np.ones(6)*.2)
        before = c.step(Q+.2,Q,.02)
        expected = drive(before,Q)-np.clip(before.kd,0,5)*before.vel
        c.enter_hold(Q);after = c.step(Q,Q,.02)
        np.testing.assert_allclose(drive(after,Q),expected,atol=1e-9)
        np.testing.assert_array_equal(after.vel,np.zeros(6))

    def test_policy_targets_work_without_xr_motion_callbacks(self):
        a,b = controller(),controller()
        for c in (a,b):c.reset(Q);ready(c);c.seed_residual(Q,np.ones(6)*.5)
        for k in range(100):
            q = Q.copy();q[0] += .001*k
            target = Q.copy();target[0] += .002*k
            a.set_tracking_motion(True)
            ca,cb = a.step(target,q,.02),b.step(target,q,.02)
            np.testing.assert_allclose(ca.pos,cb.pos,atol=1e-12)
            np.testing.assert_allclose(ca.tau,cb.tau,atol=1e-12)
        self.assertGreater(cb.pos[0],Q[0])

    def test_resume_consumes_small_targets_without_any_xr_callback(self):
        c = controller();c.reset(Q);ready(c)
        c.enter_hold(Q);c.step(Q,Q,.02);c.resume_tracking(Q)
        target = Q.copy();target[0] += .0001
        for _ in range(100):cmd = c.step(target,Q,.02)
        self.assertFalse(c._awaiting_tracking_motion)
        self.assertGreater(cmd.pos[0],Q[0])
        self.assertAlmostEqual(cmd.pos[0],target[0],places=5)

    def test_resume_rebases_support_without_xr_or_removing_gravity(self):
        c = controller();c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,1.,-.5,.2,0.,0.]))
        c.enter_hold(Q)
        settled = Q.copy();settled[1] -= .01
        before = c.step(Q,settled,.02)
        c.resume_tracking(settled)
        after = c.step(settled,settled,.02)
        np.testing.assert_allclose(drive(after,settled),drive(before,settled),atol=1e-10)
        np.testing.assert_array_equal(c.gravity_support.frame.applied,[0,12,-6,-1,0,0])
        target = settled.copy();target[0] += .03
        for _ in range(100):after = c.step(target,settled,.02)
        self.assertGreater(after.pos[0],settled[0])

    def test_explicit_stop_latches_despite_continuing_target_stream(self):
        c = controller();c.reset(Q);ready(c)
        target = Q.copy();target[0] += .1
        for _ in range(15):c.step(target,Q,.02)
        c.enter_hold(Q)
        for _ in range(100):
            c.set_tracking_motion(True)
            cmd = c.step(target,Q,.02)
            np.testing.assert_array_equal(cmd.pos,Q)
            np.testing.assert_array_equal(cmd.vel,np.zeros(6))
        c.resume_tracking(Q)
        for _ in range(100):cmd = c.step(target,Q,.02)
        self.assertGreater(cmd.pos[0],Q[0])

    def test_constant_target_settles_without_synthetic_button_events(self):
        c = controller();c.reset(Q);ready(c)
        target = Q.copy();target[0] += .1
        for _ in range(15):cmd = c.step(target,Q,.02)
        self.assertGreater(cmd.vel[0],0.)
        reference = cmd.pos.copy()
        # Repeating the same target is a normal trajectory, not a fast stop at
        # the current measured pose. It must still reach the requested target.
        for _ in range(500):cmd = c.step(target,Q,.02)
        self.assertFalse(c._holding)
        self.assertGreater(cmd.pos[0],reference[0])
        np.testing.assert_allclose(cmd.pos,target,atol=1e-8)
        np.testing.assert_allclose(cmd.vel,0.,atol=1e-8)

    def test_button_diagnostics_do_not_change_stop_resume_stream_outputs(self):
        a,b = controller(),controller()
        for c in (a,b):c.reset(Q);ready(c);c.seed_residual(Q,np.ones(6)*.5)
        for k in range(300):
            q = Q.copy();q[0] += .0001*k
            target = Q.copy();target[0] += .001*k
            if k in (60,180):
                for c in (a,b):c.enter_hold(q)
            if k in (80,200):
                for c in (a,b):c.resume_tracking(q)
            a.set_tracking_motion(k%2==0)
            ca,cb = a.step(target,q,.02),b.step(target,q,.02)
            for field in ('pos','vel','kp','kd','tau'):
                np.testing.assert_allclose(getattr(ca,field),getattr(cb,field),atol=1e-12)

    def test_payload_rebase_does_not_regrow_the_rejected_bias(self):
        c = controller();c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,20.,0.,0.,0.,0.]))
        first = c.step(Q,Q,.02)
        self.assertTrue(c.limit_guard_emergency)
        self.assertLessEqual(abs(first.tau[1]),27.)
        residual = c.hold_bias.copy()
        for _ in range(20):c.step(Q,Q,.02)
        np.testing.assert_allclose(c.hold_bias,residual,atol=1e-12)

    def test_large_legal_pose_departure_is_not_an_amplitude_limit(self):
        c = controller();c.reset(Q);ready(c)
        moved = Q.copy();moved[0] += np.pi/2
        c.step(moved,moved,.02)
        self.assertFalse(c._holding)
        self.assertIsNone(c.load_support_fault)

    def test_joint_load_metric_keeps_other_axes_support_during_wrist_motion(self):
        c=controller(residual_metric='joint_load');c.reset(Q);ready(c)
        bias=np.array([.2,1.,-.5,.2,.1,.1]);c.seed_residual(Q,bias)
        moved=Q.copy();moved[5]+=.3
        for _ in range(100):c.step(moved,moved,.02)
        np.testing.assert_allclose(c.hold_bias[1:4],bias[1:4],atol=1e-12)
        self.assertLess(c.hold_bias[0],.001)
        self.assertLess(c.hold_bias[4],.001)
        self.assertLess(c.hold_bias[5],.001)

    def test_joint_load_metric_retires_cross_axis_gravity_change(self):
        c=controller(residual_metric='joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,1.,0.,0.,0.,0.]))
        c.gravity_support.model.torque=lambda q:np.array([0.,12.+60*(q[2]-Q[2]),-6.,-1.,0.,0.])
        moved=Q.copy();moved[2]+=.1
        for _ in range(100):c.step(moved,moved,.02)
        self.assertLess(c.hold_bias[1],.01)

    def test_joint_load_metric_weights_never_resurrect_or_follow_buttons(self):
        a,b=controller(residual_metric='joint_load'),controller(residual_metric='joint_load')
        for c in (a,b):c.reset(Q);ready(c);c.seed_residual(Q,np.ones(6)*.5)
        moved=Q.copy();moved[0]+=.1
        for _ in range(100):
            a.set_tracking_motion(True)
            for c in (a,b):c.step(moved,moved,.02)
        old=a.hold_bias.copy()
        for _ in range(100):
            for c in (a,b):c.step(Q,Q,.02)
        np.testing.assert_allclose(a.hold_bias,old,atol=1e-12)
        np.testing.assert_array_equal(a.hold_bias,b.hold_bias)

    def test_joint_load_metric_fault_still_preserves_last_support(self):
        c=controller(residual_metric='joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.ones(6)*.2);before=c.step(Q,Q,.02)
        c.gravity_support.model.torque=lambda q:np.full(6,np.nan)
        after=c.step(Q+.1,Q,.02)
        self.assertTrue(c.load_support_fault)
        np.testing.assert_allclose(drive(after,Q),drive(before,Q),atol=1e-10)

    def test_commanded_metric_stationary_reference_does_not_unload_on_sag(self):
        c=controller(residual_metric='commanded_joint_load');c.reset(Q);ready(c)
        bias=np.array([.2,2.,-1.,.2,.1,.1]);c.seed_residual(Q,bias);c.enter_hold(Q)
        c.gravity_support.model.torque=lambda q:np.array([0.,12.+5*(q[1]-Q[1]),-6.,-1.,0.,0.])
        for k in range(100):
            drift=Q.copy();drift[1]-=.0008*k
            c.step(Q,drift,.02,np.zeros(6))
        np.testing.assert_allclose(c.hold_bias,bias,atol=1e-12)
        np.testing.assert_array_equal(c.shaper.p,Q)

    def test_commanded_metric_retires_with_reference_without_button_callback(self):
        c=controller(residual_metric='commanded_joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,-1.,0.,0.,0.,0.]))
        target=Q.copy();target[1]+=.15
        for _ in range(200):c.step(target,Q,.02,np.zeros(6))
        self.assertLess(abs(c.hold_bias[1]),.1)
        self.assertGreater(c.shaper.p[1],Q[1]+.1)

    def test_commanded_metric_preserves_static_restoring_stiffness(self):
        c=controller(residual_metric='commanded_joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,5.,0.,0.,0.,0.]));c.enter_hold(Q)
        before=c.step(Q,Q,.02,np.zeros(6));drift=Q.copy();drift[1]-=.04
        after=c.step(Q,drift,.02,np.zeros(6))
        self.assertAlmostEqual(drive(after,drift)[1]-drive(before,Q)[1],33*.04,places=9)

    def test_commanded_reference_model_fault_is_transactional(self):
        c=controller(residual_metric='commanded_joint_load');c.reset(Q);ready(c)
        previous=c.gravity_support.frame.applied.copy()
        c.gravity_support.model.torque=lambda q:np.array([0.,1000. if q[0]>Q[0]+.01 else 12.,-6.,-1.,0.,0.])
        c.shaper.reset(Q+np.array([.05,0,0,0,0,0]))
        after=c.step(Q,Q,.02,np.zeros(6))
        self.assertTrue(c.load_support_fault);self.assertTrue(c._holding)
        np.testing.assert_array_equal(c.gravity_support.frame.applied,previous)
        np.testing.assert_array_equal(after.vel,np.zeros(6))

    def test_reference_gated_residual_cannot_unload_from_uncommanded_sag(self):
        c=controller(residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        bias=np.array([.2,2.,-1.,.2,.1,.1]);c.seed_residual(Q,bias)
        for k in range(100):
            drift=Q.copy();drift[1]-=.001*k
            c.step(Q,drift,.02,np.zeros(6))
        np.testing.assert_allclose(c.hold_bias,bias,atol=1e-12)

    def test_reference_gated_residual_waits_for_actual_progress(self):
        c=controller(residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        bias=np.array([0.,1.,0.,0.,0.,0.]);c.seed_residual(Q,bias)
        target=Q.copy();target[1]+=.15
        for _ in range(100):c.step(target,Q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,bias)

    def test_reference_gated_retirement_needs_no_button_and_stops_with_reference(self):
        c=controller(residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,2.,0.,0.,0.,0.]))
        target=Q.copy();target[1]+=.15;actual=Q.copy()
        for _ in range(30):
            before=c.hold_bias.copy();cmd=c.step(target,actual,.02,np.zeros(6));actual=cmd.pos.copy()
            self.assertLessEqual(float(abs(c.hold_bias-before).max()),.02000001)
        self.assertLess(c.hold_bias[1],2.)
        c.shaper.reset(actual);c.step(actual,actual,.02,np.zeros(6))
        retained=c.hold_bias.copy()
        for _ in range(100):c.step(actual,actual,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,retained)

    def test_reference_gated_wrist_motion_does_not_retire_shoulder_load(self):
        c=controller(residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,1.,-.5,.2,0.,0.]))
        target=Q.copy();target[5]+=.3;actual=Q.copy()
        for _ in range(120):
            cmd=c.step(target,actual,.02,np.zeros(6));actual=cmd.pos.copy()
        np.testing.assert_allclose(c.hold_bias[1:4],[1.,-.5,.2],atol=1e-12)


if __name__=='__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--deps-dir',type=Path)
    options,remaining = parser.parse_known_args()
    if options.deps_dir:
        sys.path.insert(0,str(options.deps_dir.resolve()))
        from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
        SYNC_SHAPER = SynchronizedReferenceShaper
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
