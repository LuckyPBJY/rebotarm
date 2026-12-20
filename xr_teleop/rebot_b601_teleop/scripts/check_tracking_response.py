#!/usr/bin/env python3
"""Offline production tracking-response invariants; no device construction."""
from pathlib import Path
import sys,unittest,json
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
import pinocchio as pin
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from check_continuous_load_hardware import old_controller
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import replace_joint_controller
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.inertial_feedforward import InertialFeedforward
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper

Q=np.array([.1,-1.2,-1.,.2,-.2,.1])


def controller(enabled):
    model=GravityFF(PACKAGE/'profiles/accepted_20261110_dual_camera/models/nominal_candidate.json',
                    urdf_path=C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
    old=old_controller()
    old.shaper=SynchronizedReferenceShaper([.7]*3+[.6]*3,[2. if enabled else 1.5]*3+[1.25]*3,
        [100.]*3+[50.]*3,omega=7.5,lower=C.ARM_LOWER,upper=C.ARM_UPPER,
        synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
    return replace_joint_controller(old,model,progress_candidate=True,tracking_response=enabled)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)

    def test_disabled_candidate_preserves_original_settings(self):
        c=controller(False)
        self.assertIsNone(c.inertial_feedforward)
        self.assertEqual(c.shaper.target_filter_tau,.04)
        self.assertEqual(c.shaper.target_filter_tau_max,.2)
        np.testing.assert_array_equal(c.shaper.amax,[1.5]*3+[1.25]*3)

    def test_candidate_keeps_gains_speed_jerk_and_uses_explicit_acceleration(self):
        old,new=controller(False),controller(True)
        for name in ['kp','kd','ki','command_tau_limit']:
            np.testing.assert_array_equal(getattr(old,name),getattr(new,name))
        for name in ['vmax','jmax','lower','upper']:
            np.testing.assert_array_equal(getattr(old.shaper,name),getattr(new.shaper,name))
        self.assertEqual(new.shaper.target_filter_tau,.02)
        self.assertEqual(new.shaper.target_filter_tau_max,.2)
        np.testing.assert_array_equal(new.shaper.amax,[2.]*3+[1.25]*3)
        self.assertIsNotNone(new.inertial_feedforward)
        with self.assertRaisesRegex(ValueError,'progress'):
            replace_joint_controller(old_controller(),NS(model=self.model),tracking_response=True)

    def test_zero_derivatives_add_exactly_zero_static_force(self):
        ff=InertialFeedforward(self.model)
        for offset in [-.2,0.,.2]:
            np.testing.assert_array_equal(ff.torque(Q+offset,np.zeros(6),np.zeros(6)),np.zeros(6))
        self.assertFalse(ff.describe()['includes_gravity'])
        self.assertFalse(ff.describe()['uses_buttons'])

    def test_feedforward_includes_off_diagonal_inertia(self):
        ff=InertialFeedforward(self.model,gain=1.,torque_limits=[100.]*6)
        a=np.array([0.,1.,0.,0.,0.,0.]);data=self.model.createData()
        mass=pin.crba(self.model,data,np.r_[Q,0.,0.])[:6,:6].copy()
        result=ff.torque(Q,np.zeros(6),a)
        np.testing.assert_allclose(result,mass@a,atol=1e-12)
        self.assertGreater(abs(result[2]),.01)

    def test_coriolis_matches_independent_matrix_expression(self):
        ff=InertialFeedforward(self.model,gain=1.,torque_limits=[100.]*6)
        v=np.array([.2,-.3,.15,.1,-.1,.05]);data=self.model.createData()
        coriolis=pin.computeCoriolisMatrix(self.model,data,np.r_[Q,0.,0.],np.r_[v,0.,0.])[:6,:6].copy()
        np.testing.assert_allclose(ff.torque(Q,v,np.zeros(6)),coriolis@v,atol=1e-12)

    def test_torque_limit_scales_the_coupled_vector_as_a_whole(self):
        ff=InertialFeedforward(self.model)
        out=ff.torque(Q,np.ones(6),np.ones(6)*100.)
        self.assertLess(ff.scale,1.)
        self.assertTrue(np.all(abs(out)<=ff.torque_limits+1e-12))
        np.testing.assert_allclose(out,ff.scale*ff.raw,atol=1e-14)

    def test_invalid_input_latches_fault_and_the_controller_stops_with_support(self):
        c=controller(True);c.reset(Q)
        for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
        c.resume_tracking(Q)
        for _ in range(20):c.step(Q+.05,Q,.02,np.zeros(6))
        c.inertial_feedforward.torque(np.full(6,np.nan),np.zeros(6),np.zeros(6))
        self.assertIsNotNone(c.load_support_fault)
        cmd=c.step(Q+.1,Q,.02,np.zeros(6))
        self.assertTrue(c._holding)
        np.testing.assert_array_equal(cmd.vel,np.zeros(6))
        np.testing.assert_array_equal(c.inertial_feedforward.applied,np.zeros(6))
        self.assertGreater(np.max(abs(cmd.tau)),1.)
        c.reset(Q);self.assertIsNone(c.load_support_fault)

    def test_explicit_stop_removes_inertia_and_preserves_existing_support_transfer(self):
        c=controller(True);c.reset(Q)
        for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
        c.resume_tracking(Q)
        goal=Q+np.array([.1,-.1,-.1,.02,.02,.02])
        for _ in range(15):cmd=c.step(goal,Q,.02,np.zeros(6))
        self.assertGreater(np.max(abs(c.inertial_feedforward.applied)),1e-4)
        expected=c.hold_bias+cmd.kp*(cmd.pos-Q)+c._fric_static
        c.enter_hold(Q);after=c.step(goal,Q,.02,np.zeros(6))
        np.testing.assert_array_equal(after.vel,np.zeros(6))
        np.testing.assert_array_equal(c.inertial_feedforward.applied,np.zeros(6))
        np.testing.assert_allclose(c.hold_bias,expected,atol=1e-10)
        self.assertGreater(np.max(abs(after.tau)),1.)

    def test_near_rest_bound_roundoff_retry_reaches_same_endpoint_then_can_move(self):
        p=np.array([.3583676975846537,-6.452572735284204e-10,-1.4274490394705088e-19,
                    .021199939602132012,.12667185262563413,-.006214620674927348])
        target=np.array([.3583676988307682,-5.027362543203879e-10,-1.432526353023854e-19,
                    .021199939790695062,.12667185409096252,-.00621462096560965])
        s=SynchronizedReferenceShaper([.7]*3+[.6]*3,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3,
            lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time')
        s.reset(p);s.step(target,.02)
        self.assertTrue(s.last_diagnostic['numerical_terminal_retry'])
        self.assertEqual(s.fallback_count,0)
        np.testing.assert_allclose(s.p,target,atol=1e-10)
        self.assertTrue(np.all(s.p<=C.ARM_UPPER))
        later=target.copy();later[1]-=.1
        for _ in range(100):s.step(later,.02)
        np.testing.assert_allclose(s.p,later,atol=1e-9)

    def test_quiet_noise_stays_below_encoder_scale(self):
        for seed in [81,267]:
            rng=np.random.default_rng(seed);goals=Q+rng.normal(0.,.0002,(900,6))
            deviations=[]
            for enabled in [False,True]:
                c=controller(enabled);s=c.shaper;s.reset(Q);positions=[]
                for goal in goals:
                    s.step(goal,.02);positions.append(s.p.copy())
                deviations.append(np.std(np.asarray(positions)[300:],axis=0))
            self.assertLess(np.mean(deviations[1]),np.mean(deviations[0])*1.3)
            self.assertLess(np.max(np.degrees(deviations[1])),.02)

    def test_production_release_finish_keeps_action_and_new_control_until_arrival(self):
        from check_release_finish import controller as hardware_fixture, tick, release, GOAL
        h=hardware_fixture(True);c=controller(True);c.reset(Q)
        for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
        c.enter_hold(Q);h.joint_controller=c
        for _ in range(10):tick(h)
        release(h);tick(h)
        self.assertFalse(c._holding)
        self.assertGreater(np.max(abs(c.shaper.v)),.01)
        for _ in range(300):
            tick(h)
            np.testing.assert_array_equal(h.recorded,GOAL)
        np.testing.assert_allclose(c.shaper.p,GOAL,atol=1e-8)
        h._frozen=True;tick(h)
        self.assertTrue(c._holding)
        np.testing.assert_array_equal(c.inertial_feedforward.applied,np.zeros(6))

    def test_live_description_names_the_actual_filter_and_unvalidated_model(self):
        from rebot_b601_teleop.continuous_load_test import ContinuousLoadTestController as HC
        from rebot_b601_teleop.supervised_sync_test import SupervisedSyncTestController as Base
        h=HC.__new__(HC);h.joint_controller=controller(True)
        h._tracking_response=True;h._progress_candidate=True
        h._load_model_metadata={'hardware_validated':False};h.solver=NS(describe=lambda:{})
        with patch.object(Base,'_live_controller_json',return_value='{"supervised_sync_test":{}}'):
            meta=json.loads(h._live_controller_json())
        self.assertTrue(meta['dynamic_tracking_response']['enabled'])
        self.assertFalse(meta['dynamic_tracking_response']['hardware_validated'])
        self.assertEqual(meta['supervised_sync_test']['target_filter_tau_s'],.02)
        self.assertEqual(meta['supervised_sync_test']['target_filter_tau_max_s'],.2)


if __name__=='__main__':unittest.main(verbosity=2)
