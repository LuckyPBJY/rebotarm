#!/usr/bin/env python3
"""Offline whole-group retry/shared-deadline and raw attempt provenance tests."""
from pathlib import Path
import sys,unittest,json,ctypes as ct,tempfile,time
from types import SimpleNamespace as NS
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader,_Batch
from rebot_b601_teleop.feedback_record import feedback_snapshot


class Call:
    def __init__(self,fn):self.fn=fn
    def __call__(self,*args):return self.fn(*args)


def setup(kinds=('stale','good'),durations=(8_100_000,2_000_000),*,retry=True,pauses=None):
    clock=NS(now=1_000_000_000,calls=0);calls=[];pauses=pauses or {}
    def now():
        clock.calls+=1;clock.now+=pauses.get(clock.calls,0);return clock.now
    def native(ptr,ids,n,timeout,skew,states,meta,out):
        i=len(calls);calls.append(dict(timeout_us=timeout,skew_us=skew));clock.now+=durations[i]
        b=ct.cast(out,ct.POINTER(_Batch)).contents;b.count=n;b.requested_mask=(1<<n)-1
        b.fresh_mask=(1<<n)-1;b.status=0;b.elapsed_ns=durations[i]-100_000;b.capture_offset_ns=b.elapsed_ns-50_000
        for j in range(n):
            s=states[j];s.has_value=1;s.pos=100*i+j;s.vel=-.1*i;s.torq=j+.25;s.t_mos=30;s.t_rotor=31;s.status_code=1
            meta[j].update_sequence=2**60+100*i+j;meta[j].decoded_age_ns=(j+1)*50_000
        if kinds[i]=='stale':b.status=1;b.fresh_mask=(1<<(n-1))-1;meta[n-1].decoded_age_ns=19_000_000
        if kinds[i]=='request_error':b.status=2;b.request_error_mask=1
        if kinds[i]=='nan':states[0].pos=float('nan')
        return 0
    feature=dict(decoder_sequence=True,common_snapshot_cutoff=True,hardware_sample_timestamp=False,
        capture_offset_relative_to_ffi_start=True,state_size_bytes=36,provenance_size_bytes=16,batch_size_bytes=48)
    lib=NS(motor_abi_capabilities_json=Call(lambda:json.dumps({'features':{'damiao_feedback_batch_v1':feature}}).encode()),
        motor_controller_read_damiao_feedback_v1=Call(native))
    reader=NativeFeedbackReader(timeout_s=.008,maximum_skew_s=.004,total_timeout_s=.012 if retry else None,
        _lib=lib,_clock_ns=now)
    return reader,calls,NS(_require_open=lambda:123)


class Tests(unittest.TestCase):
    def test_successful_first_attempt_does_not_send_a_second_group(self):
        r,calls,ctrl=setup(('good',),(2_000_000,));frame=r.read(ctrl,list(range(1,8))).require_complete()
        self.assertEqual(len(calls),1);self.assertEqual(len(frame.attempts),1)
        self.assertEqual(frame.acquisition_end_ns-frame.acquisition_start_ns,2_000_000)

    def test_gripper_late_reply_retries_full_group_inside_remaining_budget(self):
        r,calls,ctrl=setup();frame=r.read(ctrl,list(range(1,8))).require_complete()
        self.assertEqual(len(calls),2);self.assertEqual(calls[1]['timeout_us'],3900)
        self.assertEqual(calls[1]['skew_us'],3900)
        np.testing.assert_array_equal(frame.position,np.arange(7)+100)
        self.assertEqual(len(frame.attempts),2);self.assertFalse(frame.attempts[0].complete)
        self.assertLess(frame.acquisition_end_ns-frame.acquisition_start_ns,12_000_000)
        self.assertGreater(frame.read_start_ns,frame.acquisition_start_ns)

    def test_shared_deadline_overrun_is_failure_even_if_second_native_call_succeeds(self):
        r,calls,ctrl=setup(durations=(8_100_000,4_000_000));frame=r.read(ctrl,list(range(1,8)))
        self.assertFalse(frame.complete);self.assertIn('acquisition_deadline_exceeded',frame.issues)
        self.assertEqual(len(calls),2)

    def test_scheduler_delay_before_retry_prevents_any_request_after_deadline(self):
        r,calls,ctrl=setup(pauses={4:5_000_000});frame=r.read(ctrl,list(range(1,8)))
        self.assertFalse(frame.complete);self.assertEqual(len(calls),1)
        self.assertIn('acquisition_deadline_exceeded',frame.issues)

    def test_two_incomplete_attempts_never_merge_partial_states(self):
        r,calls,ctrl=setup(('stale','stale'));frame=r.read(ctrl,list(range(1,8)))
        self.assertFalse(frame.complete);self.assertEqual(len(calls),2)
        np.testing.assert_array_equal(frame.position,np.arange(7)+100)
        self.assertFalse(frame.fresh[6]);self.assertEqual(len(frame.attempts),2)

    def test_invalid_second_packet_stays_invalid_and_does_not_trigger_a_third_attempt(self):
        r,calls,ctrl=setup(('stale','nan'));frame=r.read(ctrl,list(range(1,8)))
        self.assertFalse(frame.complete);self.assertTrue(np.isnan(frame.position[0]));self.assertEqual(len(calls),2)

    def test_request_error_does_not_retry_and_default_reader_remains_single_attempt(self):
        r,calls,ctrl=setup(('request_error',),(2_000_000,));self.assertFalse(r.read(ctrl,list(range(1,8))).complete)
        self.assertEqual(len(calls),1)
        r,calls,ctrl=setup(retry=False);frame=r.read(ctrl,list(range(1,8)))
        self.assertFalse(frame.complete);self.assertEqual(len(calls),1);self.assertEqual(frame.attempts,())

    def test_both_raw_attempts_and_uint64_provenance_survive_real_recording(self):
        from rebot_b601_teleop.recorder import EpisodeRecorder
        r,_,ctrl=setup();frame=r.read(ctrl,list(range(1,8))).require_complete();meta=feedback_snapshot(frame)
        self.assertEqual(meta['attempt_count'],2);np.testing.assert_array_equal(meta['attempt_complete'],[0,1])
        np.testing.assert_array_equal(meta['attempt_raw_position'][:7],np.arange(7))
        np.testing.assert_array_equal(meta['attempt_raw_position'][7:],np.arange(7)+100)
        with tempfile.TemporaryDirectory() as tmp:
            rec=EpisodeRecorder(tmp,simulated=False,camera_expected=False,
                                save_diagnostics=True,save_configuration=True,save_runtime_flags=True);rec.start_episode('offline bounded read retry')
            rec.add(t_mono_ns=time.monotonic_ns(),dt=.02,obs={'qpos':frame.position,'feedback_acquisition':meta},
                action={},flags={},target={});rec.end_episode(success=True)
            with h5py.File(next(rec.out_dir.glob('*.h5'))) as f:
                for prefix in ('feedback_acquisition','streams/state/feedback_acquisition'):
                    self.assertEqual(f[f'{prefix}/attempt_count'][0],2)
                    np.testing.assert_array_equal(f[f'{prefix}/attempt_status'][0],[1,0])
                    np.testing.assert_array_equal(f[f'{prefix}/attempt_raw_position'][0],np.r_[np.arange(7),np.arange(7)+100])
                    self.assertEqual(int(f[f'{prefix}/attempt_update_sequence'][0,7]),2**60+100)
                    np.testing.assert_array_equal(f[f'{prefix}/raw_position'][0],np.arange(7)+100)

    def test_retry_budget_configuration_cannot_exceed_a_control_period(self):
        r,_,_=setup()
        for value in (.008,.007,.021,float('nan')):
            with self.assertRaises(ValueError):
                NativeFeedbackReader(timeout_s=.008,maximum_skew_s=.004,total_timeout_s=value,_lib=NS())


if __name__=='__main__':unittest.main(verbosity=2)
