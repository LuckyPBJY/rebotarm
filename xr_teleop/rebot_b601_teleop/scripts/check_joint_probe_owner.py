#!/usr/bin/env python3
"""Live-owner integration tests with fake transport/clock, never actual devices."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_joint_identification import rig,Q
from prepare_joint_identification import synthetic_frame
from rebot_b601_teleop.joint_probe_owner import ProbeOwner,csv_header
from rebot_b601_teleop.joint_identification import ProbeSettings
from rebot_b601_teleop.mit_delivery import copy_command,SubmittedState,MITTransportError


class Clock:
    def __init__(self):self.ns=10_000_000_000
    def __call__(self):return self.ns


class Device:
    def __init__(self,clock,c):
        self.clock=clock;self.c=c;self.status=0;self.reads=0;self.closes=0;self.enables=0
        self.position=Q.copy();self.velocity=np.zeros(6);self.torque=np.zeros(6);self.fail_read=False
        self.last_arm_mit_command=copy_command(c._last_command)
        self.last_gripper_mit_command=SimpleNamespace(pos=np.array([-1.73]));self.last_feedback_frame=None
        self.has_gripper=True;self.engage_gripper_motor=True;self.fail_send=False
    def read_state(self):
        if self.fail_read:raise RuntimeError('injected read fault')
        self.reads+=1;f=synthetic_frame(self.position,self.velocity,self.torque,self.reads)
        self.last_feedback_frame=replace(f,read_start_ns=self.clock.ns-2_000_000,read_end_ns=self.clock.ns,
            motor_status=np.full(7,self.status,dtype=np.uint8))
        return f.position,f.velocity,f.torque
    def enable(self,mit_gains):
        self.enables+=1;self.status=1
        self.last_arm_mit_command.pos=self.position.copy();self.last_arm_mit_command.vel[:]=0.;self.last_arm_mit_command.tau[:]=0.
    def close(self):self.closes+=1;self.status=0
    def send_mit(self,p,v,kp,kd,tau,gripper,gripper_gains=None):
        if self.fail_send:
            self.fail_send=False
            raise MITTransportError('injected partial frame',[True,False,True,True,True,True])
        from rebot_b601_teleop.joint_controller import Command
        self.position=p.copy();self.velocity=v.copy();self.torque=tau.copy()
        self.last_arm_mit_command=Command(*[x.copy() for x in (p,v,kp,kd,tau)])
        return p.copy()


class Writer:
    def __init__(self):self.error=None;self.rows=[]
    def submit(self,row):
        if self.error:return False
        self.rows.append(tuple(row));return True


class Geometry:
    def __init__(self):self.pending=False;self.issues=[];self.requests=0
    def check(self,*args):return {'issues':self.issues}
    def request(self,*args):self.pending=True;self.requests+=1
    def poll(self):
        if not self.pending:return None
        self.pending=False;return {'issues':self.issues}


def make_owner():
    c,_,_=rig();clock=Clock();device=Device(clock,c);writer=Writer();geometry=Geometry()
    def dispatch(state,command,gripper,gains,following):
        history=state._mit_history;history.begin_tick()
        history.commit(SubmittedState.capture(c,command),np.ones(6,bool));state._mit_tick_fault=False
        state._mit_gripper_accepted=True;state._mit_delivery_healthy=True
        device.position=command.pos.copy();device.velocity=command.vel.copy();device.torque=command.tau.copy()
        device.last_arm_mit_command=copy_command(command)
        return copy_command(command),command.pos.copy(),following
    owner=ProbeOwner(device,c,writer,geometry,ProbeSettings(),dispatch=dispatch,clock_ns=clock)
    return owner,clock,device,writer,geometry


def tick(owner,clock,n=1):
    for _ in range(n):clock.ns+=20_000_000;owner.tick()


def ready(owner,clock):
    owner.request('ENABLE');tick(owner,clock)
    for _ in range(500):
        tick(owner,clock)
        if owner.phase=='awaiting_start':break
    assert owner.phase=='awaiting_start',(owner.phase,owner.reason)


class Tests(unittest.TestCase):
    def test_opened_device_waits_disabled_and_csv_preserves_raw_state(self):
        o,t,d,w,g=make_owner();tick(o,t,5)
        self.assertFalse(o.enabled);self.assertEqual(d.enables,0);self.assertEqual(d.closes,0)
        names=csv_header().strip().split(',')
        self.assertTrue(all(len(row)==len(names) for row in w.rows))
        last=dict(zip(names,w.rows[-1]));self.assertEqual(last['raw_position2'],Q[1]);self.assertEqual(last['motor_status2'],0)

    def test_startup_builds_gravity_without_canceling_it_as_transferred_support(self):
        o,t,d,w,g=make_owner();ready(o,t)
        self.assertEqual(d.enables,1);self.assertTrue(o.c.load_support_ready)
        self.assertAlmostEqual(o.c.gravity_support.frame.applied[1],12.)
        self.assertGreater(o.command.tau[1],11.9);self.assertAlmostEqual(o.c.hold_bias[1],0.)
        self.assertIsNone(o.probe);self.assertEqual(d.closes,0)

    def test_supported_enable_is_independent_of_probe_range_and_hand_motion(self):
        o,t,d,w,g=make_owner();d.position=Q.copy();d.position[1:3]=np.radians([-2.,-3.]);d.velocity[3]=.08
        o.request('ENABLE');tick(o,t)
        self.assertEqual(d.enables,1);self.assertTrue(o.enabled);self.assertIsNone(o.probe)
        np.testing.assert_allclose(o.c.shaper.p,d.position,atol=1e-10)

    def test_first_start_frame_is_not_reused_as_new_feedback(self):
        o,t,d,w,g=make_owner();ready(o,t);o.request('START');tick(o,t,2)
        self.assertIsNotNone(o.probe);self.assertIsNone(o.probe.stop_reason)
        tick(o,t,200);self.assertIsNone(o.probe.stop_reason);self.assertEqual(o.probe.phase,'move')
        self.assertGreater(np.max(abs(o.probe.target-Q)),1e-5)

    def test_full_block_completes_then_holds_until_explicit_release(self):
        o,t,d,w,g=make_owner();ready(o,t);o.request('START')
        for _ in range(7000):
            tick(o,t)
            if o.phase=='complete_hold':break
        self.assertEqual(o.phase,'complete_hold');self.assertEqual(o.probe.index,16)
        tick(o,t,10);self.assertTrue(o.enabled);self.assertEqual(d.closes,0)
        np.testing.assert_array_equal(o.command.vel,np.zeros(6))
        o.request('RELEASE');tick(o,t);self.assertTrue(o.released);self.assertEqual(d.closes,1)

    def test_stop_before_and_during_sampling_never_unloads_or_resumes(self):
        o,t,d,w,g=make_owner();ready(o,t);o.request('STOP');tick(o,t,10)
        self.assertEqual(o.phase,'fault_hold');self.assertTrue(o.enabled);self.assertEqual(d.closes,0)
        o.request('START');tick(o,t,2);self.assertIsNone(o.probe)
        np.testing.assert_array_equal(o.command.vel,np.zeros(6))

    def test_later_feedback_fault_is_visible_after_an_existing_stop(self):
        o,t,d,w,g=make_owner();ready(o,t);o.request('STOP');tick(o,t)
        d.fail_read=True;tick(o,t);d.fail_read=False;tick(o,t,2)
        self.assertEqual(o.reason,'operator_stop')
        self.assertIn('operator_stop',o.snapshot['fault_reasons'])
        self.assertTrue(any(x.startswith('feedback:') for x in o.snapshot['fault_reasons']))
        self.assertGreaterEqual(o.snapshot['fault_count'],2)
        self.assertEqual(d.closes,0)

    def test_probe_control_interval_is_recorded_separately_from_owner_clock(self):
        o,t,d,w,g=make_owner();ready(o,t);o.request('START');tick(o,t,5)
        names=csv_header().strip().split(',');last=dict(zip(names,w.rows[-1]))
        self.assertAlmostEqual(float(last['probe_control_dt']),.02)
        self.assertAlmostEqual(float(last['control_dt']),.02)

    def test_missing_feedback_keeps_last_epoch_and_support(self):
        o,t,d,w,g=make_owner();ready(o,t);last=o.frame.read_end_ns;d.fail_read=True;tick(o,t,3)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)
        self.assertEqual(o.frame.read_end_ns,last);self.assertFalse(o.snapshot['observation_current'])
        self.assertGreater(o.command.tau[1],11.9);np.testing.assert_array_equal(o.command.vel,np.zeros(6))

    def test_geometry_rejection_keeps_supported_hold_and_never_starts_probe(self):
        o,t,d,w,g=make_owner();ready(o,t);g.issues=['collision'];o.request('START');tick(o,t,3)
        self.assertIsNone(o.probe);self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)
        np.testing.assert_array_equal(o.command.vel,np.zeros(6))

    def test_recording_failure_and_long_cycle_hold_without_disable(self):
        o,t,d,w,g=make_owner();ready(o,t);w.error='injected disk full';tick(o,t)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)

    def test_real_shared_dispatch_and_partial_retry_preserve_fault_provenance(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        o,t,d,w,g=make_owner();o.dispatch=HC._dispatch_mit;ready(o,t)
        o.request('START');tick(o,t,5);self.assertIsNone(o.probe.stop_reason)
        d.fail_send=True;tick(o,t)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)
        self.assertTrue(o.history.fault);self.assertTrue(np.all(o.history.final_accepted))
        np.testing.assert_array_equal(o.command.vel,np.zeros(6))
        row=dict(zip(csv_header().strip().split(','),w.rows[-1]))
        self.assertEqual(row['sdk_fault'],1)
        o,t,d,w,g=make_owner();ready(o,t);t.ns+=120_000_000;o.tick()
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)


if __name__=='__main__':unittest.main(verbosity=2)
