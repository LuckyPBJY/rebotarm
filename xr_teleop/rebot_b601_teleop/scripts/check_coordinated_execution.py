#!/usr/bin/env python3
"""Offline production integration, preflight, stop and recording invariants."""
import sys,json,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.motion_friction import load_motion_friction
from rebot_b601_teleop.continuous_load_test import replace_joint_controller,ContinuousLoadTestController as HC
from rebot_b601_teleop.supervised_sync_test import SupervisedSyncTestController as Base
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
from check_continuous_load_hardware import old_controller
from check_continuous_load_support import Q
MODELS=PACKAGE/'profiles/accepted_20261110_dual_camera/models'
NEW=PACKAGE/'profiles/test_20261111_coordinated_execution/models/execution_friction.json'

def old():
    c=old_controller();c.shaper=SynchronizedReferenceShaper([.7]*3+[.6]*3,[2.]*3+[1.25]*3,
        [100.]*3+[50.]*3,lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
    return c
def controller(enabled=True):
    gravity=GravityFF(MODELS/'nominal_candidate.json',urdf_path=C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
    f,_=load_motion_friction(NEW,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
    return replace_joint_controller(old(),gravity,progress_candidate=True,motion_friction=f,
        tracking_response=True,coordinated_execution=enabled)
def ready(c):
    c.reset(Q)
    for _ in range(200):c.step(Q,Q,.02,np.zeros(6))
    c.resume_tracking(Q)

class Tests(unittest.TestCase):
    def test_opt_in_preserves_reference_limits_gains_and_zero_static_contribution(self):
        a,b=controller(False),controller(True)
        for n in ['kp','kd','ki','command_tau_limit']:np.testing.assert_array_equal(getattr(a,n),getattr(b,n))
        for n in ['vmax','amax','jmax']:np.testing.assert_array_equal(getattr(a.shaper,n),getattr(b.shaper,n))
        for c in [a,b]:ready(c)
        for _ in range(20):
            x,y=[c.step(Q,Q,.02,np.zeros(6)) for c in [a,b]]
            np.testing.assert_array_equal(x.tau,y.tau)
            np.testing.assert_array_equal(b.task_velocity_feedback.applied,np.zeros(6))

    def test_invalid_candidate_rejected_before_device_constructor(self):
        with patch.object(Base,'__init__') as setup:
            with self.assertRaisesRegex(ValueError,'consistent friction'):
                HC(load_model_path=MODELS/'nominal_candidate.json',supervised_model_validation=True,
                    progress_candidate=True,tracking_response=True,coordinated_execution=True,
                    friction_model_path=PACKAGE/'profiles/test_20261110_execution_response/models/execution_friction.json')
            setup.assert_not_called()

    def test_fault_requests_existing_supported_stop_and_reset_clears(self):
        c=controller();ready(c)
        for _ in range(25):c.step(Q+.1,Q,.02,np.zeros(6))
        c.task_velocity_feedback.prepare(Q,np.full(6,np.nan),.02,c.velocity_feedback.matrix)
        self.assertIsNotNone(c.load_support_fault);cmd=c.step(Q+.1,Q,.02,np.zeros(6))
        np.testing.assert_array_equal(cmd.vel,np.zeros(6));self.assertGreater(max(abs(cmd.tau)),1.)
        c.reset(Q);self.assertIsNone(c.load_support_fault)

    def test_policy_stream_is_independent_of_follow_callbacks(self):
        a,b=controller(),controller()
        for c in [a,b]:ready(c)
        for _ in range(60):
            a.set_tracking_motion(True);b.set_tracking_motion(False)
            x,y=[c.step(Q+.05,Q,.02,np.zeros(6)) for c in [a,b]]
            np.testing.assert_array_equal(x.tau,y.tau)

    def test_stop_and_resume_keep_reference_endpoint_and_higher_action(self):
        from check_release_finish import controller as hardware_fixture,tick,release,GOAL
        h=hardware_fixture(True);c=controller();ready(c);c.enter_hold(Q);h.joint_controller=c
        for _ in range(10):tick(h)
        release(h)
        for _ in range(300):tick(h);np.testing.assert_array_equal(h.recorded,GOAL)
        np.testing.assert_allclose(c.shaper.p,GOAL,atol=1e-8)
        h._frozen=True;tick(h);self.assertTrue(c._holding)
        np.testing.assert_array_equal(c.task_velocity_feedback.applied,np.zeros(6))

    def test_optional_telemetry_header_matches_values_and_legacy_header_unchanged(self):
        original=HC._TELE_HEADER
        def fake_setup(h,*a,**kw):h.joint_controller=old();h._q_meas=Q.copy();h.robot=None
        with patch.object(Base,'__init__',fake_setup):
            h=HC(load_model_path=MODELS/'nominal_candidate.json',supervised_model_validation=True,
                progress_candidate=True,tracking_response=True,coordinated_execution=True,friction_model_path=NEW)
        values=h._extra_telemetry_values();self.assertEqual(HC._TELE_HEADER,original)
        self.assertEqual(len(h._TELE_HEADER.strip().split(','))-len(original.strip().split(',')),21)
        plain=HC.__new__(HC);plain.joint_controller=controller(False);plain._progress_candidate=False
        self.assertEqual(len(values)-len(plain._extra_telemetry_values()),21)

    def test_endpoint_velocity_aligns_with_acceleration_without_altering_position(self):
        a,b=controller(False),controller(True)
        for c in [a,b]:ready(c)
        maximum_difference=0.
        for _ in range(80):
            x,y=[c.step(Q+.1,Q,.02,np.zeros(6)) for c in [a,b]]
            np.testing.assert_array_equal(x.pos,y.pos)
            np.testing.assert_array_equal(a.shaper.a,b.shaper.a)
            np.testing.assert_array_equal(y.vel,b.shaper.v)
            maximum_difference=max(maximum_difference,max(abs(x.vel-y.vel)))
        self.assertGreater(maximum_difference,.001)

    def test_capture_excludes_already_replaced_static_and_carried_friction(self):
        c=controller();ready(c)
        # An unchanged ordinary inference target must establish the same
        # equilibrium as teleop, without a release event.
        c.hold_bias[2]=.6;c._fric_static[2]=.2;c.motion_friction.carried[2]=.1
        command=c._last_command
        command.pos[2]+=.01;command.tau[2]=c.gravity_support.frame.applied[2]+.9
        expected=.33+.9-.2-.1
        for _ in range(15):
            c.equilibrium_motion_ff.observe(command.pos,np.zeros(6),Q,np.zeros(6),
                c._holding_residual(Q,np.zeros(6)),c.kp,.02)
        self.assertAlmostEqual(c.equilibrium_motion_ff.preload[2],expected)
        # Explicit rebase changes the static/carried decomposition. Preserve
        # the preceding drive, then remove those newly classified shares.
        drive=c._holding_residual(Q,np.zeros(6),remove_friction=False)[2]
        c.enter_hold(Q)
        wanted=drive-c._fric_static[2]-c.motion_friction.carried[2]
        self.assertAlmostEqual(c.equilibrium_motion_ff.preload[2],wanted)
        np.testing.assert_array_equal(c.equilibrium_motion_ff.applied,np.zeros(6))

    def test_preload_fault_uses_supported_stop_and_does_not_leak_motion_force(self):
        c=controller();ready(c)
        c.equilibrium_motion_ff.fault='bad equilibrium input'
        cmd=c.step(Q+.1,Q,.02,np.zeros(6))
        self.assertTrue(c._holding);self.assertIsNotNone(c.load_support_fault)
        np.testing.assert_array_equal(cmd.vel,np.zeros(6))
        np.testing.assert_array_equal(c.equilibrium_motion_ff.applied,np.zeros(6))
        self.assertGreater(max(abs(cmd.tau)),1.)

    def test_rebase_with_new_pose_cannot_use_previous_quiet_velocity_as_fresh_evidence(self):
        c=controller();ready(c)
        for _ in range(15):c.step(Q,Q,.02,np.zeros(6))
        self.assertGreaterEqual(c.equilibrium_motion_ff.quiet_elapsed,c.equilibrium_motion_ff.quiet_s)
        c.enter_hold(Q+.01)
        self.assertFalse(c.equilibrium_motion_ff.valid)
        np.testing.assert_array_equal(c.equilibrium_motion_ff.applied,np.zeros(6))


if __name__=='__main__':unittest.main(verbosity=2)
