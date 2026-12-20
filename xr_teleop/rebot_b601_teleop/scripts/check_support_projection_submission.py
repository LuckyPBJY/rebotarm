#!/usr/bin/env python3
"""Fault-inject the real MIT dispatcher on mathematical/fake transport fixtures."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import check_offline_support_projection as projection_checks
from check_continuous_load_support import Q
from rebot_b601_teleop.offline_support_projection import attach_to_offline_controller
from rebot_b601_teleop.mit_delivery import MITSubmissionHistory,SubmittedState,MITTransportError
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC


def fixture(outcomes, *, equilibrium=False):
    c,p=projection_checks.Tests().fixture();history=MITSubmissionHistory(6);sent=[]
    def send(pos,vel,kp,kd,tau,*args,**kwargs):
        sent.append((pos.copy(),vel.copy(),tau.copy()))
        outcome=outcomes.pop(0)
        if isinstance(outcome,Exception):raise outcome
        return pos.copy()
    h=SimpleNamespace(joint_controller=c,robot=SimpleNamespace(send_mit=send,has_gripper=False),
        _mit_history=history,_q_meas=Q.copy(),_vel_meas=np.zeros(6),_last_control_dt=.02,
        _frozen=False,_mit_tick_fault=False)
    healthy=lambda:not h._frozen and not h._mit_tick_fault and not history.fault
    if equilibrium:
        from rebot_b601_teleop.offline_equilibrium_handoff import StaticEquilibriumHandoff,StationaryNativeEvidence,attach_equilibrium_handoff_to_offline_controller
        floor=np.zeros(6);floor[1]=.39
        handoff=StaticEquilibriumHandoff(p.lower,p.upper,floor,axes=(1,),actuation_uncertainty_nm=np.zeros(6))
        evidence=StationaryNativeEvidence()
        # Synthetic prior read-only stationary observations while the old
        # accepted payload was held; no proposal has been submitted yet.
        for _ in range(15):evidence.observe(Q,Q,np.zeros(6),np.zeros(6),.02,fresh=True)
        attach_equilibrium_handoff_to_offline_controller(c,handoff,calibration_qualified=True,operating_healthy=healthy,stationary_evidence=evidence)
    else:attach_to_offline_controller(c,p,interval_qualified=True,operating_healthy=healthy)
    history.commit(SubmittedState.capture(c,c._last_command),np.ones(6,bool))
    return c,p,h,history,sent


class Tests(unittest.TestCase):
    def test_partial_submission_restores_failed_axis_carry_with_its_previous_bias(self):
        error=MITTransportError('injected J2 rejection',[True,False,True,True,True,True])
        c,p,h,history,sent=fixture([error,None])
        before=history.state.command.tau.copy();bias=history.state.hold_bias.copy()
        carried=history.state.projection_carried.copy()
        proposal=c.hold_command(Q,.02,np.zeros(6))
        self.assertLess(c.motion_friction.carried[1],carried[1])
        actual,_,following=HC._dispatch_mit(h,proposal,None,None,False)
        self.assertEqual(len(sent),2);self.assertTrue(history.fault)
        self.assertTrue(np.all(history.final_accepted));self.assertFalse(following)
        self.assertAlmostEqual(c.hold_bias[1],bias[1])
        self.assertAlmostEqual(c.motion_friction.carried[1],carried[1])
        self.assertAlmostEqual(history.state.projection_carried[1],carried[1])
        np.testing.assert_allclose(actual.tau,before,atol=1e-10)
        np.testing.assert_array_equal(actual.vel,np.zeros(6))

    def test_latched_transport_fault_blocks_retirement_after_fresh_feedback_returns(self):
        error=MITTransportError('injected partial send',[True,False,True,True,True,True])
        c,p,h,history,sent=fixture([error,None])
        actual,_,_=HC._dispatch_mit(h,c.hold_command(Q,.02,np.zeros(6)),None,None,False)
        history.begin_tick()  # A new tick must not clear the owner's frozen state.
        bias=c.hold_bias.copy();carried=c.motion_friction.carried.copy()
        for _ in range(100):c.hold_command(Q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,bias)
        np.testing.assert_array_equal(c.motion_friction.carried,carried)
        self.assertTrue(h._frozen)

    def test_failed_retry_retains_mixed_submission_provenance(self):
        first=MITTransportError('injected J2 failure',[True,False,True,True,True,True])
        retry=MITTransportError('injected J3 retry failure',[True,True,False,True,True,True])
        c,p,h,history,sent=fixture([first,retry])
        before=history.state.projection_carried.copy()
        HC._dispatch_mit(h,c.hold_command(Q,.02,np.zeros(6)),None,None,False)
        self.assertFalse(h._mit_delivery_healthy);self.assertTrue(history.fault)
        np.testing.assert_array_equal(history.final_accepted,[True,True,False,True,True,True])
        self.assertAlmostEqual(history.state.projection_carried[1],before[1])
        recovered=history.powered_hold(c,Q,.02,np.zeros(6),refresh=False)
        self.assertAlmostEqual(c.motion_friction.carried[1],before[1])
        np.testing.assert_array_equal(recovered.vel,np.zeros(6))

    def test_unknown_legacy_snapshot_is_not_invented_as_retirable_friction(self):
        c,p,h,history,sent=fixture([])
        history.state.projection_carried=None
        accepted=np.ones(6,bool);accepted[1]=False
        command=c.hold_command(Q,.02,np.zeros(6))
        history.commit(SubmittedState.capture(c,command),accepted)
        self.assertTrue(np.isnan(history.state.projection_carried[1]))
        history.powered_hold(c,Q,.02,np.zeros(6),refresh=False)
        self.assertEqual(c.motion_friction.carried[1],0.)
        self.assertEqual(c.motion_friction.origin[1],0.)
        preserved=c.hold_bias.copy();history.begin_tick()
        for _ in range(100):c.hold_command(Q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,preserved)

    def test_per_axis_snapshot_merges_without_aliasing_or_false_unknown_zero(self):
        c,p,h,history,sent=fixture([])
        first=history.state.projection_carried.copy()
        command=c.hold_command(Q,.02,np.zeros(6));attempt=SubmittedState.capture(c,command)
        accepted=np.array([True,False,True,False,True,False])
        attempt.projection_carried=np.linspace(.1,.6,6)
        history.commit(attempt,accepted)
        expected=np.where(accepted,attempt.projection_carried,first)
        np.testing.assert_array_equal(history.state.projection_carried,expected)
        attempt.projection_carried[:]=99.;c.motion_friction.carried[:]=42.
        np.testing.assert_array_equal(history.state.projection_carried,expected)

    def test_calibration_alone_without_owner_health_provider_never_retires(self):
        c,p=projection_checks.Tests().fixture();attach_to_offline_controller(c,p,interval_qualified=True)
        before=c.hold_bias.copy()
        for _ in range(100):c.hold_command(Q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.hold_bias,before)

    def test_nonfinite_submission_component_is_rejected_before_transport(self):
        c,p,h,history,sent=fixture([]);c.motion_friction.carried[1]=np.nan
        with self.assertRaisesRegex(ValueError,'carried-friction'):
            SubmittedState.capture(c,c._last_command)
        self.assertEqual(sent,[])


if __name__=='__main__':unittest.main(verbosity=2)
