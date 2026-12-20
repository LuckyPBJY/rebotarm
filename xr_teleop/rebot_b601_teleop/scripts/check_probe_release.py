#!/usr/bin/env python3
"""Explicit supported release priority/failure tests; fake devices only."""
import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_joint_probe_owner import make_owner,ready,tick
from check_j3_local_trial import fixture as calibration_fixture,owner as local_owner
from rebot_b601_teleop.recoverable_probe_owner import RecoverableProbeOwner


class Tests(unittest.TestCase):
    def test_release_preempts_pending_start_and_needs_no_further_feedback(self):
        o,t,d,w,g=make_owner();ready(o,t);reads=d.reads;rows=len(w.rows)
        def forbidden_read():raise AssertionError('Release must not wait on feedback')
        d.read_state=forbidden_read
        o.request('START');o.request('RELEASE');tick(o,t)
        self.assertTrue(o.released);self.assertFalse(o.enabled);self.assertEqual(d.closes,1)
        self.assertEqual(d.reads,reads);self.assertEqual(len(w.rows),rows);self.assertIsNone(o.probe)
        self.assertTrue(o.snapshot['disable_submission_complete'])

    def test_disable_failure_is_terminal_unknown_and_never_resumes_mit_writes(self):
        o,t,d,w,g=make_owner();ready(o,t);calls=[]
        def failed_close():calls.append('close');raise RuntimeError('Broken pipe')
        d.close=failed_close;reads=d.reads;rows=len(w.rows)
        o.request('RELEASE');tick(o,t)
        self.assertTrue(o.release_failed);self.assertFalse(o.released)
        self.assertEqual(o.phase,'release_failed');self.assertIsNone(o.motor_enable_status)
        self.assertIsNone(o.snapshot['motors_enabled']);self.assertFalse(o.snapshot['controls_motors'])
        self.assertFalse(o.snapshot['disable_submission_complete'])
        self.assertIn('Broken pipe',o.snapshot['release_error'])
        o.request('START');o.request('ENABLE');o.request('RELEASE');tick(o,t,100)
        self.assertEqual(calls,['close']);self.assertEqual(d.reads,reads);self.assertEqual(len(w.rows),rows)
        self.assertEqual(d.enables,1)

    def test_stop_and_feedback_fault_never_implicitly_release(self):
        o,t,d,w,g=make_owner();ready(o,t);o.request('STOP');tick(o,t)
        d.fail_read=True;tick(o,t,3)
        self.assertTrue(o.enabled);self.assertFalse(o.released);self.assertFalse(o.release_failed)
        self.assertEqual(d.closes,0)

    def test_explicit_release_still_works_after_latched_feedback_fault(self):
        o,t,d,w,g=make_owner();ready(o,t);d.fail_read=True;tick(o,t)
        reads=d.reads;o.request('RELEASE');tick(o,t)
        self.assertTrue(o.released);self.assertEqual(d.closes,1);self.assertEqual(d.reads,reads)

    def test_failed_release_cannot_run_recovery_or_geometry(self):
        old,t,d,w,g=make_owner()
        o=RecoverableProbeOwner(d,old.c,w,g,old.settings,dispatch=old.dispatch,clock_ns=t)
        ready(o,t)
        def failed_close():raise RuntimeError('disconnect during disable')
        d.close=failed_close;o.request('RECHECK');o.request('RELEASE');tick(o,t,3)
        self.assertTrue(o.release_failed);self.assertEqual(g.requests,0)
        self.assertEqual(o.recovery_events,[])

    def test_release_does_not_process_pending_experimental_profile_switch(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary);calibration_fixture(path);o,t,d,w,g=local_owner(path)
            ready(o,t);before=o.profile;o.request('PROFILE_J2_BASELINE');o.request('RELEASE');tick(o,t)
            self.assertTrue(o.released);self.assertEqual(o.profile,before);self.assertEqual(o.profile_generation,0)
            self.assertEqual(d.closes,1)


if __name__=='__main__':unittest.main(verbosity=2)
