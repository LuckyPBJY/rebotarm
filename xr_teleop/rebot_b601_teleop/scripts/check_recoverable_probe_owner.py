#!/usr/bin/env python3
"""Fault recovery tests on fake devices only; no real owner is changed."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_joint_probe_owner import make_owner,tick,ready
from rebot_b601_teleop.recoverable_probe_owner import RecoverableProbeOwner


def stopped():
    old,t,d,w,g=make_owner()
    owner=RecoverableProbeOwner(d,old.c,w,g,old.settings,dispatch=old.dispatch,clock_ns=t)
    ready(owner,t);owner.request('STOP');tick(owner,t,110)
    return owner,t,d,w,g


class Tests(unittest.TestCase):
    def test_checked_recovery_preserves_support_and_requires_separate_start(self):
        o,t,d,w,g=stopped();before=o.command
        state=o.history.state;gravity=o.c.gravity_support.frame.applied.copy();bias=o.c.hold_bias.copy()
        o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'awaiting_start');self.assertIsNone(o.probe)
        self.assertEqual(d.enables,1);self.assertEqual(d.closes,0);self.assertEqual(o.recovery_count,1)
        for name in ('pos','vel','tau','kp','kd'):np.testing.assert_allclose(getattr(o.command,name),getattr(before,name),atol=1e-10)
        np.testing.assert_allclose(o.c.hold_bias,bias,atol=1e-10)
        np.testing.assert_allclose(o.c.gravity_support.frame.applied,gravity,atol=1e-10)
        self.assertIsNotNone(state)
        o.request('START');tick(o,t,3);self.assertIsNotNone(o.probe);self.assertIsNone(o.probe.stop_reason)
        self.assertEqual(o.probe.legs[0].joint,2);self.assertEqual(len(o.probe.legs),16)
        self.assertEqual([leg.joint for leg in o.probe.legs],[2]*8+[1]*8)
        for k in (3,7,11,15):np.testing.assert_array_equal(o.probe.legs[k].end,o.probe.center)

    def test_no_automatic_recovery(self):
        o,t,d,w,g=stopped();tick(o,t,200)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(g.requests,0)

    def test_recent_motion_rejects_recovery(self):
        o,t,d,w,g=stopped();d.velocity[2]=.08
        o.request('RECHECK');tick(o,t)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(g.requests,0)
        self.assertEqual(o.recovery_events[-1]['kind'],'rejected')

    def test_bad_geometry_keeps_old_powered_hold(self):
        o,t,d,w,g=stopped();g.issues=['collision']
        o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)
        self.assertEqual(o.recovery_events[-1]['kind'],'rejected')

    def test_prior_communication_fault_remains_nonrecoverable_after_reads_recover(self):
        o,t,d,w,g=stopped();d.fail_read=True;tick(o,t);d.fail_read=False;tick(o,t,110)
        o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(g.requests,0)
        self.assertTrue(o.fatal_recovery_reasons);self.assertEqual(d.closes,0)

    def test_second_fault_is_not_rearmed_repeatedly(self):
        o,t,d,w,g=stopped();o.request('RECHECK');tick(o,t,2)
        o.request('STOP');tick(o,t,110);o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(o.recovery_count,1)

    def test_timed_out_geometry_cannot_be_reused_for_a_later_request(self):
        o,t,d,w,g=stopped();g.poll=lambda:None
        o.request('RECHECK');tick(o,t,260)
        self.assertIn('recovery_geometry_timeout',o.fatal_recovery_reasons)
        o.request('RECHECK');tick(o,t,2)
        self.assertEqual(g.requests,1);self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)

    def test_stop_interrupting_geometry_prevents_stale_response_recovery(self):
        o,t,d,w,g=stopped();o.request('RECHECK');tick(o,t)
        self.assertIsNotNone(o.recovery_pending)
        o.request('STOP');tick(o,t,110);o.request('RECHECK');tick(o,t,2)
        self.assertIn('recovery_geometry_interrupted',o.fatal_recovery_reasons)
        self.assertEqual(g.requests,1);self.assertEqual(o.phase,'fault_hold')

    def test_nonadvancing_decoder_sequence_is_not_forgotten(self):
        from dataclasses import replace
        o,t,d,w,g=stopped();old=d.read_state
        sequence=o.frame.sequence.copy()
        def repeat_sequence():
            result=old();d.last_feedback_frame=replace(d.last_feedback_frame,sequence=sequence.copy())
            return result
        d.read_state=repeat_sequence;tick(o,t);d.read_state=old;tick(o,t,110)
        o.request('RECHECK');tick(o,t,2)
        self.assertIn('recovery_feedback:feedback_not_advancing',o.fatal_recovery_reasons)
        self.assertEqual(g.requests,0);self.assertEqual(o.phase,'fault_hold')

    def test_post_send_scheduling_delay_resets_settle_without_fatal_input_fault(self):
        o,t,d,w,g=stopped();record=o._record
        def delayed_record(*args):record(*args);t.ns+=30_000_000
        o._record=delayed_record;tick(o,t);o._record=record
        self.assertEqual(o.settle_frames,[]);self.assertEqual(o.fatal_recovery_reasons,[])
        tick(o,t,110);o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'awaiting_start');self.assertEqual(d.closes,0)

    def test_actual_stale_input_remains_nonrecoverable(self):
        from dataclasses import replace
        o,t,d,w,g=stopped();read=d.read_state
        def stale_read():
            result=read();d.last_feedback_frame=replace(d.last_feedback_frame,read_end_ns=t.ns-30_000_000)
            return result
        d.read_state=stale_read;tick(o,t);d.read_state=read;tick(o,t,110)
        o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'fault_hold')
        self.assertTrue(any('Fresh feedback deadline' in item for item in o.fatal_recovery_reasons));self.assertEqual(d.closes,0)

    def test_complete_native_transaction_with_host_overrun_needs_explicit_healthy_recheck(self):
        from dataclasses import replace
        from rebot_b601_teleop.feedback_acquisition import FeedbackAcquisitionError
        o,t,d,w,g=stopped();o.reason=None;o.stop_latched=False;read=d.read_state
        def overrun():
            read();frame=replace(d.last_feedback_frame,complete=False,
                issues=('host_deadline_exceeded','cache_age_upper_bound_exceeded','acquisition_deadline_exceeded'),
                read_start_ns=t.ns-18_000_000,native_elapsed_ns=2_100_000)
            raise FeedbackAcquisitionError(frame)
        d.read_state=overrun;tick(o,t);d.read_state=read
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(o.fatal_recovery_reasons,[])
        self.assertEqual(o.timing_only_feedback_stops,1);self.assertFalse(o.snapshot['observation_current'])
        tick(o,t,110);self.assertEqual(o.phase,'fault_hold')
        o.request('RECHECK');tick(o,t,2)
        self.assertEqual(o.phase,'awaiting_start');self.assertEqual(d.closes,0);self.assertEqual(d.enables,1)

    def test_timeout_with_a_motor_error_is_never_requalified(self):
        from dataclasses import replace
        from rebot_b601_teleop.feedback_acquisition import FeedbackAcquisitionError
        o,t,d,w,g=stopped();read=d.read_state
        def bad_motor():
            read();status=d.last_feedback_frame.motor_status.copy();status[2]=8
            frame=replace(d.last_feedback_frame,complete=False,issues=('host_deadline_exceeded',),motor_status=status)
            raise FeedbackAcquisitionError(frame)
        d.read_state=bad_motor;tick(o,t);d.read_state=read;tick(o,t,110)
        o.request('RECHECK');tick(o,t,2)
        self.assertTrue(o.fatal_recovery_reasons);self.assertEqual(o.phase,'fault_hold');self.assertEqual(d.closes,0)

    def test_timing_stop_during_supported_warmup_does_not_cancel_gravity_ramp(self):
        from dataclasses import replace
        from rebot_b601_teleop.feedback_acquisition import FeedbackAcquisitionError
        old,t,d,w,g=make_owner();o=RecoverableProbeOwner(d,old.c,w,g,old.settings,dispatch=old.dispatch,clock_ns=t)
        o.request('ENABLE');tick(o,t);self.assertEqual(o.phase,'warming_support');read=d.read_state
        def overrun():
            read();raise FeedbackAcquisitionError(replace(d.last_feedback_frame,complete=False,
                issues=('host_deadline_exceeded',),read_start_ns=t.ns-18_000_000,native_elapsed_ns=2_100_000))
        d.read_state=overrun;tick(o,t);d.read_state=read;tick(o,t,700)
        self.assertTrue(o.c.load_support_ready);self.assertEqual(o.fatal_recovery_reasons,[])
        self.assertGreater(o.command.tau[1],11.9);self.assertAlmostEqual(o.c.hold_bias[1],0.)
        self.assertEqual(d.closes,0)


if __name__=='__main__':unittest.main(verbosity=2)
