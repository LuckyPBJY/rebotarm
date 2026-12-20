#!/usr/bin/env python3
"""Offline probe trajectory/fault/last-submitted-support tests. No device APIs."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController
from rebot_b601_teleop.joint_identification import ProbeSettings,JointProbe,make_legs,cruise
from rebot_b601_teleop.mit_delivery import MITSubmissionHistory,SubmittedState
from prepare_joint_identification import synthetic_frame

Q=np.array([.1,-1.3,-1.2,.1,.1,.1])
G=np.array([0.,12.,-6.,-1.,0.,0.])


def rig(settings=ProbeSettings()):
    c=ContinuousLoadJointController(SimpleNamespace(torque=lambda q:G.copy()),
        kp=33.,kd=[20.,20.,20.,2.,2.,2.],ki=0.,vmax=.6,
        amax=[1.5]*3+[1.25]*3,jmax=[100.]*3+[50.]*3,omega=7.5,
        enable_hold_transfer=True,continuous_limit_guard=True,friction_comp=False,
        joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER)
    c.reset(Q)
    for _ in range(400):c.step(Q,Q,.02,np.zeros(6))
    c.enter_hold(Q);history=MITSubmissionHistory(6)
    history.commit(SubmittedState.capture(c,c._last_command),np.ones(6,bool))
    f=synthetic_frame(Q,np.zeros(6),G,0)
    p=JointProbe(c,Q,f,f.read_end_ns,settings,history=history)
    return c,history,p


def advance(c,h,p,number,*,q=None,confirm=True,**kwargs):
    cmd=c._last_command
    frame=synthetic_frame(cmd.pos if q is None else q,cmd.vel,cmd.tau,number)
    row=p.tick(frame,frame.read_end_ns,**kwargs)
    if confirm:
        h.begin_tick();h.commit(SubmittedState.capture(c,row['command']),np.ones(6,bool))
        assert p.confirm_submission(row['command_id'],h)
    return row


class Tests(unittest.TestCase):
    def test_trajectory_has_real_cruise_and_bounded_derivatives(self):
        settings=ProbeSettings()
        for leg in (make_legs(Q,settings)[0],make_legs(Q,settings)[4]):
            duration=cruise(leg,0.,settings)[4];dt=.001
            times=np.arange(0,duration+dt,dt)
            samples=[cruise(leg,t,settings) for t in times]
            poses=np.array([s[0] for s in samples]);vel=np.array([s[1] for s in samples]);j=leg.joint
            acceleration=np.diff(vel[:,j])/dt;jerk=np.diff(acceleration)/dt
            self.assertLessEqual(np.max(abs(vel)),leg.speed_rad_s+1e-10)
            self.assertLessEqual(np.max(abs(acceleration)),settings.target_acceleration_rad_s2+1e-5)
            self.assertLessEqual(np.max(abs(jerk)),settings.target_jerk_rad_s3+1e-4)
            self.assertGreater(np.count_nonzero([s[2]=='cruise' for s in samples])*dt,1.)
            np.testing.assert_allclose(np.diff(poses[:,j])/dt,.5*(vel[1:,j]+vel[:-1,j]),atol=1e-7)
            np.testing.assert_array_equal(poses[0],leg.begin);np.testing.assert_array_equal(poses[-1],leg.end)
            np.testing.assert_array_equal(vel[-1],np.zeros(6))

    def test_only_selected_target_changes_and_each_bidirectional_probe_returns_to_center(self):
        legs=make_legs(Q);self.assertEqual(len(legs),16)
        for leg in legs:
            other=np.arange(6)!=leg.joint
            for t in np.linspace(0,cruise(leg,0.)[4],15):
                q,v,*_=cruise(leg,t)
                np.testing.assert_array_equal(q[other],Q[other]);np.testing.assert_array_equal(v[other],np.zeros(5))
            self.assertTrue(np.all(leg.end>=C.ARM_LOWER)&np.all(leg.end<=C.ARM_UPPER))
        for k in (3,7,11,15):np.testing.assert_array_equal(legs[k].end,Q)

    def test_invalid_range_or_insufficient_cruise_refuses_without_clipping(self):
        for changes in ({'amplitude_rad':float('nan')},{'speeds_rad_s':(.1,)},{'baseline_s':0.}):
            with self.assertRaises(ValueError):ProbeSettings(**changes)
        with self.assertRaises(ValueError):make_legs(np.array([.1,-.01,-1.,.1,.1,.1]))
        settings=ProbeSettings(amplitude_rad=np.radians(1.))
        with self.assertRaises(ValueError):cruise(make_legs(Q,settings)[0],0.,settings)

    def test_complete_protocol_keeps_recording_supported_hold_without_buttons(self):
        c,h,p=rig();p.start();phases=set()
        for n in range(1,20000):
            row=advance(c,h,p,n);phases.add(row['phase'])
            if p.stop_reason:break
        self.assertEqual(p.stop_reason,'complete');self.assertEqual(p.index,16)
        self.assertTrue({'baseline','move','dwell','complete_hold'}<=phases)
        for k in range(n+1,n+11):
            row=advance(c,h,p,k)
            self.assertTrue(row['observation_current']);self.assertEqual(row['command_status'],'prepared_not_submitted')
            np.testing.assert_array_equal(row['command'].vel,np.zeros(6))
        np.testing.assert_allclose(c.gravity_support.frame.applied,G,atol=1e-12)
        with self.assertRaises(RuntimeError):p.start()

    def test_operator_stop_immediately_removes_desired_velocity_and_preserves_support(self):
        c,h,p=rig();p.start()
        for n in range(1,500):
            row=advance(c,h,p,n)
            if np.max(abs(row['command'].vel))>.01:break
        p.stop();row=advance(c,h,p,n+1)
        np.testing.assert_array_equal(row['command'].vel,np.zeros(6))
        self.assertEqual(row['stop_reason'],'operator_stop');self.assertTrue(c._holding)
        self.assertGreater(abs(row['command'].tau[1]),10.)
        with self.assertRaises(RuntimeError):p.start()

    def test_incomplete_feedback_retains_original_observation_epoch_and_raw_failed_attempt(self):
        c,h,p=rig();p.start();last=p.frame
        f=synthetic_frame(Q,np.zeros(6),G,1)
        f=replace(f,complete=False,position=np.full(7,np.nan))
        row=p.tick(f,f.read_end_ns)
        self.assertFalse(row['observation_current']);self.assertEqual(row['observation_read_end_ns'],last.read_end_ns)
        np.testing.assert_array_equal(row['raw_motor_position_rad'],last.position)
        self.assertTrue(np.isnan(row['feedback']['raw_position']).all())
        self.assertEqual(row['feedback']['fault'],1)
        np.testing.assert_array_equal(row['command'].vel,np.zeros(6))

    def test_each_axis_decoder_sequence_must_advance(self):
        for axis in range(7):
            c,h,p=rig();p.start();f=synthetic_frame(Q,np.zeros(6),G,1)
            seq=f.sequence.copy();seq[axis]=p.frame.sequence[axis];f=replace(f,sequence=seq)
            row=p.tick(f,f.read_end_ns)
            self.assertEqual(row['stop_reason'],'feedback_not_advancing')

    def test_stale_feedback_and_long_cycle_stop_without_rewriting_timestamps(self):
        c,h,p=rig();p.start();f=synthetic_frame(Q,np.zeros(6),G,1)
        row=p.tick(f,f.read_end_ns+30_000_000)
        self.assertEqual(row['stop_reason'],'feedback_stale')
        c,h,p=rig();p.start();f=synthetic_frame(Q,np.zeros(6),G,6)
        row=p.tick(f,f.read_end_ns)
        self.assertEqual(row['stop_reason'],'control_period');self.assertAlmostEqual(row['control_dt'],.12)
        self.assertEqual(row['observation_read_end_ns'],f.read_end_ns)

    def test_missing_submission_confirmation_cannot_advance_motion(self):
        c,h,p=rig();p.start();advance(c,h,p,1,confirm=False)
        row=advance(c,h,p,2)
        self.assertEqual(row['stop_reason'],'submission_unconfirmed')
        np.testing.assert_array_equal(row['command'].vel,np.zeros(6))

    def test_partial_submission_latches_supported_hold(self):
        c,h,p=rig();p.start();row=advance(c,h,p,1,confirm=False)
        h.begin_tick();h.commit(SubmittedState.capture(c,row['command']),[True,False,True,True,True,True])
        self.assertFalse(p.confirm_submission(row['command_id'],h));self.assertEqual(p.stop_reason,'sdk_submission_fault')
        np.testing.assert_array_equal(c._last_command.vel,np.zeros(6))
        self.assertGreater(abs(c._last_command.tau[1]),10.)

    def test_unprobed_measured_drift_and_recording_failure_abort(self):
        c,h,p=rig();p.start()
        for n in range(1,151):advance(c,h,p,n)
        q=Q.copy();q[0]+=.04
        row=advance(c,h,p,151,q=q)
        self.assertEqual(row['stop_reason'],'unprobed_joint_moved')
        c,h,p=rig();p.start();row=advance(c,h,p,1,recording_healthy=False)
        self.assertEqual(row['stop_reason'],'recording_fault')

    def test_baseline_drift_prevents_probe_even_with_zero_reported_velocity(self):
        c,h,p=rig();p.start()
        for n in range(1,600):
            q=Q.copy();q[0]+=.004*np.sin(n*.15)
            row=advance(c,h,p,n,q=q)
            if p.stop_reason:break
            self.assertEqual(row['phase'],'baseline')
        self.assertEqual(p.stop_reason,'baseline_not_stationary')
        self.assertEqual(p.index,0)

    def test_rejected_unsent_torque_does_not_become_hold_support(self):
        c,h,p=rig();p.start();before=h.state.command.tau.copy();step=c.step
        def bad_step(*args,**kwargs):
            command=step(*args,**kwargs);command.pos[0]+=.2;command.tau[1]+=5.
            return command
        with patch.object(c,'step',side_effect=bad_step):row=advance(c,h,p,1)
        self.assertEqual(row['stop_reason'],'unprobed_reference_changed')
        np.testing.assert_allclose(row['command'].tau,before,atol=1e-9)
        np.testing.assert_array_equal(row['command'].vel,np.zeros(6))

    def test_frame_snapshots_are_immutable_and_returned_arrays_are_independent(self):
        c,h,p=rig();f=synthetic_frame(Q,np.zeros(6),G,1)
        with self.assertRaises(ValueError):f.position[0]=99
        row=p.tick(f,f.read_end_ns);row['raw_motor_position_rad'][0]=99
        self.assertEqual(f.position[0],Q[0]);self.assertEqual(p.frame.position[0],Q[0])

    def test_start_requires_exact_fresh_center_and_known_supported_hold(self):
        c,h,p=rig();f=p.frame
        for center in (Q+.001,np.zeros(5)):
            with self.assertRaises(ValueError):JointProbe(c,center,f,f.read_end_ns,history=h)
        h.known[0]=False
        with self.assertRaises(ValueError):JointProbe(c,Q,f,f.read_end_ns,history=h)

    def test_support_model_fault_keeps_previous_gravity_and_stops(self):
        c,h,p=rig();p.start();c.gravity_support.model.torque=lambda q:np.full(6,np.nan)
        row=advance(c,h,p,1)
        self.assertEqual(row['stop_reason'],'controller_guard_or_support_fault')
        np.testing.assert_allclose(c.gravity_support.frame.applied,G,atol=1e-12)
        np.testing.assert_array_equal(row['command'].vel,np.zeros(6))


if __name__=='__main__':unittest.main(verbosity=2)
