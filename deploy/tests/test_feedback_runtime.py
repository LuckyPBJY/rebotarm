"""Replay the recorded deadline crossing and enforce unchanged data validity."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_robot_inference as setup
import numpy as np
from rebot_b601_teleop.feedback_acquisition import FeedbackFrame, NativeFeedbackReader
from robot_inference.feedback_runtime import InferenceFeedbackReader, METADATA_BUDGET_NS
from robot_inference.feedback_timing import feedback_fault_message


BASE=4_739_390_218_591_230


def frame(start, end, *, complete=True, issues=(), age_ns=1_800_000):
    q=np.arange(7,dtype=float)*.1
    return FeedbackFrame(q,q*.1,q*.2,np.zeros(7),np.zeros(7),np.ones(7,np.uint8),
        np.ones(7,bool),np.arange(1,8,dtype=np.uint64),np.full(7,age_ns,np.uint64),
        np.full(7,end-age_ns,np.int64),np.full(7,end-age_ns+1000,np.int64),
        np.ones(7,bool),np.ones(7,bool),np.zeros(7,bool),0 if complete else 1,
        start,end,end-start-15_000,end-start-20_000,complete,issues)


class ScriptedReader:
    timeout_us=8000;total_timeout_us=12000;skew_us=4000
    def __init__(self, frames, clocks):
        self.frames=iter(frames);self.clocks=iter(clocks);self.calls=[]
    def _clock_ns(self):return next(self.clocks)
    def _read_once(self, *args, **kwargs):self.calls.append(kwargs);return next(self.frames)
    def describe(self):return dict(timeout_s=.008,total_timeout_s=.012,maximum_decoder_skew_s=.004)


class RuntimeFeedbackTests(unittest.TestCase):
    def recorded_case(self, delivered=BASE+12_078_675, *, end=BASE+11_946_796, final=None):
        first=frame(BASE,BASE+9_676_229,complete=False,issues=('native_status_1',))
        second=final or frame(BASE+9_939_333,end)
        return ScriptedReader([first,second],[BASE+9_939_333,delivered]),first,second

    def test_original_code_reproduces_recorded_false_rejection(self):
        reader,first,last=self.recorded_case()
        result=NativeFeedbackReader.read(reader,None,list(range(1,8)))
        self.assertFalse(result.complete)
        self.assertEqual(result.issues,('acquisition_deadline_exceeded',))
        self.assertTrue(result.attempts[-1].complete)
        self.assertEqual(result.acquisition_end_ns-result.acquisition_start_ns,12_078_675)

    def test_recorded_complete_retry_is_accepted_without_changing_io_limits(self):
        reader,first,last=self.recorded_case();runtime=InferenceFeedbackReader(reader)
        result=runtime.read(None,list(range(1,8)))
        self.assertTrue(result.complete,result.issues)
        self.assertEqual(result.acquisition_io_end_ns-BASE,11_946_796)
        self.assertEqual(result.acquisition_end_ns-BASE,12_078_675)
        self.assertTrue(result.valid.all() and result.fresh.all())
        np.testing.assert_array_equal(result.position,last.position)
        self.assertEqual((reader.timeout_us,reader.total_timeout_us,reader.skew_us),(8000,12000,4000))
        self.assertEqual(reader.calls[1],dict(timeout_us=2060,deadline_ns=BASE+12_000_000))
        self.assertEqual(runtime.runtime_status()['metadata_after_io_deadline'],1)

    def test_shared_arrays_are_owned_readonly_and_inputs_cannot_mutate_them(self):
        reader,first,last=self.recorded_case();result=InferenceFeedbackReader(reader).read(None,[])
        self.assertIs(result.position,last.position)
        self.assertTrue(result.position.flags.owndata)
        self.assertFalse(result.position.flags.writeable)
        with self.assertRaises(ValueError):result.position[0]=10

    def test_late_io_is_rejected_even_when_every_axis_is_fresh(self):
        reader,_,_=self.recorded_case(end=BASE+12_010_000,delivered=BASE+12_100_000)
        result=InferenceFeedbackReader(reader).read(None,[])
        self.assertFalse(result.complete)
        self.assertIn('acquisition_deadline_exceeded',result.issues)

    def test_long_metadata_stall_is_not_hidden_by_a_timely_native_read(self):
        reader,_,_=self.recorded_case(delivered=BASE+11_946_796+METADATA_BUDGET_NS+1)
        result=InferenceFeedbackReader(reader).read(None,[])
        self.assertFalse(result.complete)
        self.assertIn('feedback_metadata_deadline_exceeded',result.issues)

    def test_publish_time_age_check_rejects_old_data_within_metadata_allowance(self):
        last=frame(BASE+9_939_333,BASE+11_946_796,age_ns=7_950_000)
        reader,_,_=self.recorded_case(final=last)
        result=InferenceFeedbackReader(reader).read(None,[])
        self.assertFalse(result.complete)
        self.assertIn('feedback_delivery_age_exceeded',result.issues)

    def test_partial_retry_and_invalid_data_are_never_accepted(self):
        for reason in ('not_all_axes_fresh','missing_or_invalid_samples','invalid_native_time_bounds',
                       'decoder_skew_exceeded','feedback_request_not_fully_submitted'):
            with self.subTest(reason=reason):
                last=frame(BASE+9_939_333,BASE+11_946_796,complete=False,issues=(reason,))
                reader,_,_=self.recorded_case(final=last)
                result=InferenceFeedbackReader(reader).read(None,[])
                self.assertFalse(result.complete);self.assertIn(reason,result.issues)

    def test_nonretryable_first_error_or_expired_budget_never_adds_requests(self):
        for issue,now in [('missing_or_invalid_samples',BASE+9_000_000),
                          ('native_status_1',BASE+12_100_000)]:
            reader=ScriptedReader([frame(BASE,BASE+8_000_000,complete=False,issues=(issue,))],[now,now])
            result=InferenceFeedbackReader(reader).read(None,[])
            self.assertFalse(result.complete);self.assertEqual(len(reader.calls),1)

    def test_single_success_has_no_retry_and_late_python_delivery_fails(self):
        for delay,expected in [(200_000,True),(2_000_000,False)]:
            first=frame(BASE,BASE+2_400_000)
            reader=ScriptedReader([first],[BASE+2_500_000,BASE+2_400_000+delay])
            runtime=InferenceFeedbackReader(reader);result=runtime.read(None,[])
            self.assertEqual(result.complete,expected)
            self.assertEqual(len(reader.calls),1);self.assertEqual(runtime.retries,0)

    def test_fault_diagnostics_include_whole_acquisition_and_attempts(self):
        reader,_,_=self.recorded_case(end=BASE+12_010_000,delivered=BASE+12_100_000)
        result=InferenceFeedbackReader(reader).read(None,[])
        text=feedback_fault_message(result)
        for item in ('total=12.100ms','attempts_host_ms=[9.676, 2.071]','io=12.010ms','metadata=0.090ms'):
            self.assertIn(item,text)


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    from robot_inference.preflight import implementation_fingerprint
    report=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        exact_recorded_boundary_replayed=True,hardware_accessed=False,
        scope='Recorded host timing/flags replay; native/OS delay origin is not reproduced here.',
        implementation_fingerprint=implementation_fingerprint(setup.ROOT))
    (setup.ROOT/'var/feedback_runtime_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
