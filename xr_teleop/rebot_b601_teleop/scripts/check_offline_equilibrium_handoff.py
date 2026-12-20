#!/usr/bin/env python3
"""Conditional static certificate and real-controller fixtures; no devices."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import check_offline_support_projection as fixtures
from check_continuous_load_support import Q
from rebot_b601_teleop.offline_equilibrium_handoff import StaticEquilibriumHandoff,StationaryNativeEvidence,attach_equilibrium_handoff_to_offline_controller
from rebot_b601_teleop.mit_delivery import MITSubmissionHistory,SubmittedState
from rebot_b601_teleop.mit_delivery import MITTransportError
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
import check_support_projection_submission as submission_fixtures


def certificate(floor=.39):
    lower=np.zeros(6);upper=np.zeros(6);friction=np.zeros(6)
    lower[1]=-.7433920027413357;upper[1]=-.048526870807350075;friction[1]=floor
    return StaticEquilibriumHandoff(lower,upper,friction,axes=(1,),actuation_uncertainty_nm=np.zeros(6))


class Tests(unittest.TestCase):
    def test_native_zero_codes_need_position_history_and_motion_resets_evidence(self):
        evidence=StationaryNativeEvidence();native=np.array([-.0024423599243164062]*3+[-.0073261260986328125]*3)
        self.assertFalse(evidence.observe(Q,Q,native,np.zeros(6),.02,fresh=True))
        for _ in range(15):stopped=evidence.observe(Q,Q,native,np.zeros(6),.02,fresh=True)
        self.assertTrue(stopped)
        moving=Q.copy();moving[4]+=.002
        self.assertFalse(evidence.observe(moving,Q,native,np.zeros(6),.02,fresh=True))
        self.assertFalse(evidence.observe(Q,Q,native,np.zeros(6),.02,fresh=False))
        self.assertEqual(evidence.samples,[])

    def test_zero_velocity_without_position_evidence_cannot_handoff(self):
        h=certificate();bias=np.ones(6)
        result=h.step(bias,bias,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=np.zeros(6))
        np.testing.assert_array_equal(result.bias,bias)
    def test_midpoint_residual_within_qualified_static_margin_for_every_interval_load(self):
        h=certificate();bias=np.zeros(6);bias[1]=.892789291;carried=bias.copy()
        result=h.step(bias,carried,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=np.zeros(6),stationary_evidence_qualified=True)
        for actual in np.linspace(h.lower[1],h.upper[1],1001):
            self.assertLess(abs(result.bias[1]-actual)+h.margin,h.floor[1])
        self.assertEqual(result.carried[1],0.);self.assertTrue(result.applied[1])

    def test_insufficient_static_floor_never_changes_support(self):
        h=certificate(.3);bias=np.ones(6);carry=bias.copy()
        result=h.step(bias,carry,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=np.zeros(6),stationary_evidence_qualified=True)
        np.testing.assert_array_equal(result.bias,bias);self.assertFalse(result.qualified_axes[1])

    def test_missing_actuation_bound_never_qualifies_a_stationary_handoff(self):
        fixture=certificate();h=StaticEquilibriumHandoff(fixture.lower,fixture.upper,fixture.floor,axes=(1,))
        bias=np.ones(6);result=h.step(bias,bias,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=np.zeros(6),stationary_evidence_qualified=True)
        np.testing.assert_array_equal(result.bias,bias);self.assertFalse(np.any(result.qualified_axes))

    def test_recorded_actuation_residual_exceeding_margin_blocks_handoff(self):
        h=certificate();h.actuation_bound[1]=.029942866996862
        bias=np.ones(6);result=h.step(bias,bias,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=np.zeros(6),stationary_evidence_qualified=True)
        np.testing.assert_array_equal(result.bias,bias);self.assertFalse(result.qualified_axes[1])

    def test_stationary_position_error_and_other_torque_cannot_bypass_static_budget(self):
        h=certificate();bias=np.ones(6);extra=np.zeros(6);extra[1]=33.*np.radians(.2)
        result=h.step(bias,bias,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=extra,stationary_evidence_qualified=True)
        np.testing.assert_array_equal(result.bias,bias);self.assertFalse(result.qualified_axes[1])
        result=h.step(bias,bias,np.zeros(6),np.zeros(6),calibration_qualified=True)
        self.assertFalse(np.any(result.qualified_axes))

    def test_unqualified_calibration_and_any_arm_motion_prevent_handoff(self):
        h=certificate();bias=np.ones(6)
        for qualified,reference,motion in ((False,0.,0.),(True,.01,0.),(True,0.,.01)):
            rv=np.zeros(6);mv=np.zeros(6);rv[4]=reference;mv[4]=motion
            result=h.step(bias,bias,rv,mv,calibration_qualified=qualified,additional_force_nm=np.zeros(6),stationary_evidence_qualified=True)
            np.testing.assert_array_equal(result.bias,bias)

    def test_real_controller_hold_resume_does_not_regrow_friction_or_erase_new_center(self):
        c,_=fixtures.Tests().fixture();h=certificate()
        attach_equilibrium_handoff_to_offline_controller(c,h,calibration_qualified=True,operating_healthy=lambda:True)
        for _ in range(15):c.hold_command(Q,.02,np.zeros(6))
        command=c.hold_command(Q,.02,np.zeros(6));expected=command.tau.copy()
        self.assertAlmostEqual(c.hold_bias[1],h.center[1]);self.assertEqual(c.motion_friction.carried[1],0.)
        c.resume_tracking(Q)
        for _ in range(100):
            command=c.step(Q,Q,.02,np.zeros(6))
            np.testing.assert_allclose(command.tau,expected,atol=1e-10)
            self.assertAlmostEqual(c._residual_origin[1],h.center[1])

    def test_stale_and_unhealthy_holds_preserve_last_submitted_center(self):
        c,_=fixtures.Tests().fixture();h=certificate();health=[False]
        attach_equilibrium_handoff_to_offline_controller(c,h,calibration_qualified=True,operating_healthy=lambda:health[0])
        before=c.hold_bias.copy();c.hold_command(Q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,before)
        health[0]=True;c.hold_command(Q,.02,np.zeros(6),refresh=False)
        np.testing.assert_array_equal(c.hold_bias,before)
        for _ in range(15):c.hold_command(Q,.02,np.zeros(6))
        command=c.hold_command(Q,.02,np.zeros(6));history=MITSubmissionHistory(6)
        history.commit(SubmittedState.capture(c,command),np.ones(6,bool))
        health[0]=False;recovered=history.powered_hold(c,Q,.02,np.zeros(6),refresh=False)
        np.testing.assert_allclose(recovered.tau,command.tau,atol=1e-10)
        self.assertEqual(c.motion_friction.carried[1],0.)

    def test_certificate_for_J2_does_not_rebase_other_joint_components(self):
        c,_=fixtures.Tests().fixture();h=certificate()
        c.motion_friction.origin[2]=.6;c.motion_friction.weights[2]=.5;c.motion_friction.carried[2]=.3
        c._residual_origin[2]=.4;c._residual_joint_weights[2]=.7
        names=('_residual_origin','_residual_pose','_residual_joint_weights','_residual_reference_pose',
            '_retirement_ref_pose','_residual_gravity_anchor','_residual_reference_gravity_anchor','_retirement_ref_gravity')
        before={name:getattr(c,name).copy() for name in names}
        attach_equilibrium_handoff_to_offline_controller(c,h,calibration_qualified=True,operating_healthy=lambda:True)
        for _ in range(15):c.hold_command(Q,.02,np.zeros(6))
        c.hold_command(Q,.02,np.zeros(6));other=np.arange(6)!=1
        for name in names:np.testing.assert_array_equal(getattr(c,name)[other],before[name][other])
        self.assertEqual(c.motion_friction.origin[2],.6);self.assertEqual(c.motion_friction.carried[2],.3)
        self.assertEqual(c.motion_friction.weights[2],.5)

    def test_rejected_equilibrium_handoff_restores_the_failed_axis_old_support(self):
        error=MITTransportError('injected J2 failure',[True,False,True,True,True,True])
        c,p,h,history,sent=submission_fixtures.fixture([error,None],equilibrium=True)
        old=history.state.command.tau.copy();old_carry=history.state.projection_carried.copy()
        proposed=c.hold_command(Q,.02,np.zeros(6))
        self.assertGreater(abs(proposed.tau[1]-old[1]),1.)
        recovered,_,_=HC._dispatch_mit(h,proposed,None,None,False)
        np.testing.assert_allclose(recovered.tau,old,atol=1e-10)
        self.assertAlmostEqual(c.motion_friction.carried[1],old_carry[1])
        self.assertTrue(history.fault);self.assertTrue(h._frozen)

    def test_accepted_equilibrium_handoff_is_the_recovery_source_after_later_failure(self):
        error=MITTransportError('injected later failure',[True,False,True,True,True,True])
        c,p,h,history,sent=submission_fixtures.fixture([None,error,None],equilibrium=True)
        accepted,_,_=HC._dispatch_mit(h,c.hold_command(Q,.02,np.zeros(6)),None,None,False)
        self.assertEqual(history.state.projection_carried[1],0.)
        recovered,_,_=HC._dispatch_mit(h,c.hold_command(Q,.02,np.zeros(6)),None,None,False)
        np.testing.assert_allclose(recovered.tau,accepted.tau,atol=1e-10)
        self.assertEqual(c.motion_friction.carried[1],0.)


if __name__=='__main__':unittest.main(verbosity=2)
