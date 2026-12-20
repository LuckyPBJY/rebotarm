#!/usr/bin/env python3
"""Offline feedback provenance/timeout contract; never constructs a device."""
import argparse,ctypes as ct,json,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from unittest.mock import patch
import tempfile,time,h5py
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.feedback_acquisition import (NativeFeedbackReader,FeedbackAcquisitionError,_Batch,_Provenance,UNKNOWN_AGE)
from motorbridge.abi import CState
ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--native-lib',type=Path)
args,remaining=ap.parse_known_args()


class Call:
    def __init__(self,fn):self.fn=fn;self.calls=[]
    def __call__(self,*a):self.calls.append(a);return self.fn(*a)


def fixture(*,change=None,duration=1_100_000,result=0):
    def native(ptr,ids,n,timeout,skew,states,meta,out):
        batch=ct.cast(out,ct.POINTER(_Batch)).contents
        batch.status=0;batch.count=n;batch.requested_mask=(1<<n)-1;batch.fresh_mask=(1<<n)-1
        batch.elapsed_ns=1_000_000;batch.capture_offset_ns=800_000
        for j in range(n):
            states[j].has_value=1;states[j].pos=j*.125;states[j].vel=-.6;states[j].torq=j+.25
            states[j].t_mos=30;states[j].t_rotor=31;states[j].status_code=1
            meta[j].update_sequence=8+j;meta[j].decoded_age_ns=(j+1)*100_000
        if change:change(states,meta,batch)
        return result
    feature=dict(decoder_sequence=True,common_snapshot_cutoff=True,hardware_sample_timestamp=False,
        capture_offset_relative_to_ffi_start=True,state_size_bytes=36,provenance_size_bytes=16,batch_size_bytes=48)
    lib=NS(motor_abi_capabilities_json=Call(lambda:json.dumps({'features':{'damiao_feedback_batch_v1':feature}}).encode()),
           motor_controller_read_damiao_feedback_v1=Call(native))
    times=iter([1_000_000_000,1_000_000_000+duration])
    reader=NativeFeedbackReader(_lib=lib,_clock_ns=lambda:next(times))
    return reader,lib


class Tests(unittest.TestCase):
    def test_original_values_immutable_and_decoder_time_uncertainty_retained(self):
        reader,lib=fixture();frame=reader.read(NS(_require_open=lambda:123),[1,2]).require_complete()
        np.testing.assert_array_equal(frame.position,[0.,.125])
        np.testing.assert_array_equal(frame.velocity,np.array([-.6,-.6],dtype=np.float32).astype(float))
        np.testing.assert_array_equal(frame.sequence,[8,9])
        np.testing.assert_array_equal(frame.decoded_time_lower_ns,[1_000_700_000,1_000_600_000])
        np.testing.assert_array_equal(frame.decoded_time_upper_ns-frame.decoded_time_lower_ns,[100_000,100_000])
        with self.assertRaises(ValueError):frame.position[0]=999
        self.assertEqual(len(lib.motor_controller_read_damiao_feedback_v1.calls),1)
        self.assertFalse(reader.describe()['motor_hardware_timestamp'])

    def test_missing_axis_keeps_unknown_data_and_partial_raw_packet_on_error(self):
        def missing(s,m,b):s[1].has_value=0;m[1].update_sequence=0;m[1].decoded_age_ns=UNKNOWN_AGE;b.status=1;b.fresh_mask=1
        reader,_=fixture(change=missing);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertFalse(frame.complete);self.assertTrue(np.isnan(frame.position[1]));self.assertEqual(frame.position[0],0)
        self.assertEqual(frame.decoded_time_lower_ns[1],-1)
        with self.assertRaises(FeedbackAcquisitionError) as error:frame.require_complete()
        self.assertIs(error.exception.frame,frame)

    def test_stale_but_finite_cached_state_is_not_accepted_as_fresh(self):
        def stale(s,m,b):b.fresh_mask=0;b.status=1
        reader,_=fixture(change=stale);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertTrue(np.all(frame.valid));self.assertFalse(frame.complete)
        self.assertIn('not_all_axes_fresh',frame.issues)

    def test_same_position_in_new_packet_is_valid_without_value_change_detection(self):
        def stationary(s,m,b):
            for x in s:x.pos=0.;x.vel=0.
        reader,_=fixture(change=stationary);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertTrue(frame.complete);np.testing.assert_array_equal(frame.position,[0,0])

    def test_python_return_delay_cannot_hide_behind_native_success(self):
        reader,_=fixture(duration=6_000_000);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertFalse(frame.complete);self.assertIn('host_deadline_exceeded',frame.issues)

    def test_impossible_native_clock_bounds_are_rejected(self):
        reader,_=fixture(duration=500_000);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertFalse(frame.complete);self.assertIn('invalid_native_time_bounds',frame.issues)

    def test_decoder_skew_is_checked_independently_of_native_status(self):
        def skew(s,m,b):m[1].decoded_age_ns=3_000_000
        reader,_=fixture(change=skew);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertFalse(frame.complete);self.assertIn('decoder_skew_exceeded',frame.issues)

    def test_unknown_provenance_or_invalid_payload_never_becomes_complete(self):
        def missing(s,m,b):m[1].update_sequence=0;s[0].pos=float('nan')
        reader,_=fixture(change=missing);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertFalse(frame.complete);self.assertIn('unknown_cache_provenance',frame.issues)
        self.assertFalse(frame.valid[0]);self.assertTrue(np.isnan(frame.position[0]))
        self.assertEqual(frame.velocity[0],float(np.float32(-.6)))
        self.assertEqual(frame.torque[0],.25);self.assertGreater(frame.decoded_time_lower_ns[0],0)

    def test_request_failure_and_corrupt_masks_are_explicit(self):
        def failure(s,m,b):b.request_error_mask=2;b.requested_mask=1;b.fresh_mask=7
        reader,_=fixture(change=failure);frame=reader.read(NS(_require_open=lambda:123),[1,2])
        self.assertFalse(frame.complete);self.assertIn('invalid_native_axis_mask',frame.issues)
        self.assertIn('feedback_request_not_fully_submitted',frame.issues)

    def test_native_error_wrong_count_and_closed_controller_share_typed_failure(self):
        reader,_=fixture(result=-1)
        with self.assertRaises(FeedbackAcquisitionError):reader.read(NS(_require_open=lambda:123),[1,2])
        reader,_=fixture(change=lambda s,m,b:setattr(b,'count',1))
        with self.assertRaises(FeedbackAcquisitionError):reader.read(NS(_require_open=lambda:123),[1,2])
        reader,_=fixture()
        with self.assertRaises(FeedbackAcquisitionError):reader.read(NS(_require_open=lambda:(_ for _ in ()).throw(RuntimeError('closed'))),[1,2])

    def test_invalid_ids_fail_before_native_request(self):
        reader,lib=fixture()
        for ids in ([],[1,1],[1.5],[True],[-1],[65536]):
            with self.assertRaises(ValueError):reader.read(NS(_require_open=lambda:123),ids)
        self.assertFalse(lib.motor_controller_read_damiao_feedback_v1.calls)

    def test_legacy_library_is_rejected_instead_of_silent_fallback(self):
        lib=NS(motor_abi_capabilities_json=Call(lambda:b'{"features":{"state_cache":true}}'))
        with self.assertRaisesRegex(ValueError,'lacks ordered feedback'):NativeFeedbackReader(_lib=lib)

    def test_incompatible_struct_layout_is_rejected_before_native_read(self):
        _,lib=fixture();caps=json.loads(lib.motor_abi_capabilities_json())
        caps['features']['damiao_feedback_batch_v1']['state_size_bytes']=35
        lib.motor_abi_capabilities_json=Call(lambda:json.dumps(caps).encode())
        with self.assertRaisesRegex(ValueError,'layout'):NativeFeedbackReader(_lib=lib)
        self.assertFalse(lib.motor_controller_read_damiao_feedback_v1.calls)

    @unittest.skipUnless(args.native_lib,'requires an explicitly built isolated candidate')
    def test_real_candidate_exports_compatible_additive_abi_without_device_construction(self):
        reader=NativeFeedbackReader(_lib=ct.CDLL(str(args.native_lib.resolve())))
        self.assertEqual(reader.describe()['protocol'],'damiao_feedback_batch_v1')


class IntegrationTests(unittest.TestCase):
    def frame(self,complete=True):
        def values(s,m,b):
            for x in s:x.pos=-.1
            if not complete:
                s[0].pos=2.;s[6].has_value=0;m[6].update_sequence=0;m[6].decoded_age_ns=UNKNOWN_AGE
                b.status=1;b.fresh_mask=63
        reader,_=fixture(change=values)
        return reader.read(NS(_require_open=lambda:123),list(range(1,8)))

    def test_interface_uses_one_batch_and_same_packet_temperatures_without_legacy_poll(self):
        from rebot_b601_teleop.interface import RebotB601DMInterface as Interface
        frame=self.frame();calls=[];robot=object.__new__(Interface)
        robot._feedback_reader=NS(read=lambda ctrl,ids:calls.append(ids) or frame)
        robot._arm=NS(_ctrl_map={'damiao':object()},_all_joints=[NS(motor_id=i) for i in range(1,8)],
            get_state=lambda:(_ for _ in ()).throw(AssertionError('legacy polling forbidden')))
        p,v,t=robot.read_state();mos,rot=robot.read_temperatures()
        self.assertEqual(calls,[list(range(1,8))]);np.testing.assert_array_equal(p,frame.position)
        np.testing.assert_array_equal(v,frame.velocity);np.testing.assert_array_equal(mos,frame.temperature_mos)
        p[:]=99;self.assertLess(frame.position.max(),0)
        bad=self.frame(False);robot._feedback_reader.read=lambda ctrl,ids:bad
        with self.assertRaises(FeedbackAcquisitionError):robot.read_state()
        self.assertIs(robot.last_feedback_frame,bad)

    def test_read_fault_keeps_support_stops_motion_and_does_not_consume_partial_pose(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from check_mit_delivery import dispatch_fixture
        bad=self.frame(False);good=self.frame();h,sent=dispatch_fixture([None,None])
        baseline=h._q_meas.copy();old=h._mit_history.state.command
        expected=old.kp*(old.pos-baseline)+old.tau
        reads=iter([FeedbackAcquisitionError(bad),FeedbackAcquisitionError(bad),good]);normal=[];record=[]
        def read():
            result=next(reads)
            if isinstance(result,Exception):raise result
            h.robot.last_feedback_frame=result
            return result.position,result.velocity,result.torque
        h.robot.read_state=read;h.robot.read_temperatures=lambda:(good.temperature_mos,good.temperature_rotor)
        h.robot.disable=lambda:(_ for _ in ()).throw(AssertionError('must not unload'))
        h._started=True;h._last_cmd_ns=None;h._last_q_target=None;h._feedback_last_frame=None
        h._frozen=False;h._returning=False;h._was_following=True;h._cmd_was_returning=False
        h._tracking_motion_requested=True;h.profile=False;h.dt=.02;h.camera_interfaces=[]
        h._fk_ee_pose=lambda q,g:(q[:3].copy(),np.array([0.,0.,0.,1.]))
        h._read_hardware_feedback=lambda:HC._read_hardware_feedback(h)
        h._send_command=lambda:normal.append(h._frozen)
        h._telemetry_tick=lambda *args:None
        h._record_tick=lambda *args,**kwargs:record.append((h._feedback_last_frame,h._feedback_delivery_healthy))
        with patch('rebot_b601_teleop.hardware_controller.time.sleep',return_value=None):
            HC._control_tick(h,0);HC._control_tick(h,0)
            np.testing.assert_array_equal(h._q_meas,baseline)
            self.assertEqual(h._feedback_fault_count,2);self.assertFalse(normal)
            for cmd in sent:
                np.testing.assert_array_equal(cmd.vel,np.zeros(6))
                np.testing.assert_allclose(cmd.kp*(cmd.pos-baseline)+cmd.tau,expected,atol=1e-10)
            np.testing.assert_array_equal(sent[0].tau,sent[1].tau)
            HC._control_tick(h,0)
        self.assertTrue(h._feedback_delivery_healthy);self.assertEqual(normal,[True])
        self.assertEqual(record,[(bad,False),(bad,False)])
        np.testing.assert_array_equal(h._q_meas,good.position[:6])

    def test_unfreeze_is_refused_until_complete_feedback_returns(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        h=NS(xr_client=NS(get_button_state_by_name=lambda _:True),_prev_x_button=False,
             _frozen=True,_mit_delivery_healthy=True,_feedback_delivery_healthy=False)
        HC._pre_ik_update(h);self.assertTrue(h._frozen)

    def test_unsupported_sdk_rejected_before_base_device_construction(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        lib=NS(motor_abi_capabilities_json=Call(lambda:b'{"features":{"state_cache":true}}'))
        with patch('motorbridge.abi.get_abi',return_value=NS(lib=lib)),\
             patch('rebot_b601_teleop.hardware_controller.HardwareTeleopController.__init__') as base:
            with self.assertRaisesRegex(ValueError,'lacks ordered feedback'):HC(feedback_batch=True)
            base.assert_not_called()

    def test_changed_library_hash_rejected_before_base_device_construction(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        _,lib=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            binary=Path(tmp)/'candidate.so';binary.write_bytes(b'offline fixture');lib._name=str(binary)
            with patch('motorbridge.abi.get_abi',return_value=NS(lib=lib)),\
                 patch('rebot_b601_teleop.hardware_controller.HardwareTeleopController.__init__') as base:
                with self.assertRaisesRegex(ValueError,'changed after launch'):
                    HC(feedback_batch=True,feedback_sdk_hash='wrong')
                base.assert_not_called()

    def test_feedback_fault_resubmits_cached_gripper_payload_without_new_gripper_control(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from rebot_b601_teleop.joint_controller import Command
        from check_mit_delivery import dispatch_fixture
        h,_=dispatch_fixture([None]);h._started=True;h._last_cmd_ns=None;h.profile=False
        h.robot.has_gripper=True;h.robot.engage_gripper_motor=True
        cached=Command(np.array([.35]),np.zeros(1),np.array([20.]),np.array([1.5]),np.array([.2]))
        h.robot.last_gripper_mit_command=cached;submitted=[];original=h.robot.send_mit
        def send(p,v,kp,kd,tau,gripper,**kwargs):
            submitted.append((gripper.copy(),kwargs['gripper_gains']));return original(p,v,kp,kd,tau,gripper,**kwargs)
        h.robot.send_mit=send;h._telemetry_tick=lambda *a:None;h._record_tick=lambda *a,**k:None
        h.gripper_controller=NS(step=lambda *a:(_ for _ in ()).throw(AssertionError('stale gripper integration')))
        HC._send_feedback_hold(h)
        np.testing.assert_array_equal(submitted[0][0],[.35]);self.assertEqual(submitted[0][1],(20.,1.5,.2))

    def test_real_raw_and_paired_recordings_preserve_partial_packet_and_uint64_sequence(self):
        from rebot_b601_teleop.recorder import EpisodeRecorder
        from rebot_b601_teleop.feedback_record import feedback_snapshot,FEEDBACK_SPEC
        frame=self.frame();frame=replace(frame,sequence=np.full(7,2**60+7,dtype=np.uint64))
        with tempfile.TemporaryDirectory() as tmp:
            rec=EpisodeRecorder(tmp,simulated=False,camera_expected=False,
                                save_diagnostics=True,save_configuration=True,save_runtime_flags=True);rec.start_episode('offline feedback fault')
            stamp=time.monotonic_ns();q=np.arange(7)*.01
            for i,data in enumerate((feedback_snapshot(frame),feedback_snapshot(self.frame(False),fault=True),{})):
                rec.add(t_mono_ns=stamp+i*20_000_000,dt=.02,obs={'qpos':q,'feedback_acquisition':data},
                        action={},flags={'clutch_active':i==0},target={},t_state_mono_ns=stamp,feedback_sequence=5)
            rec.end_episode(success=True)
            with h5py.File(next(rec.out_dir.glob('*.h5'))) as f:
                self.assertEqual(f.attrs['schema_version'],'1.8')
                for prefix in ('feedback_acquisition','streams/state/feedback_acquisition'):
                    for name in FEEDBACK_SPEC:self.assertEqual(len(f[f'{prefix}/{name}']),3)
                    np.testing.assert_array_equal(f[f'{prefix}/known'][:],[1,1,0])
                    np.testing.assert_array_equal(f[f'{prefix}/complete'][:],[1,0,0])
                    np.testing.assert_array_equal(f[f'{prefix}/fault'][:],[0,1,0])
                    self.assertEqual(int(f[f'{prefix}/update_sequence'][0,0]),2**60+7)
                    self.assertEqual(f[f'{prefix}/update_sequence'].dtype,np.uint64)
                    self.assertEqual(f[f'{prefix}/raw_position'][1,0],2.)
                    self.assertTrue(np.isnan(f[f'{prefix}/raw_position'][1,6]))
                    self.assertEqual(f[f'{prefix}/decoded_time_lower_ns'][2,0],-1)
                np.testing.assert_array_equal(f['streams/state/feedback_sequence'][:],[5,5,5])
                np.testing.assert_array_equal(f['streams/state/obs/qpos'][:,0],[0,0,0])

    def test_simulation_format_does_not_acquire_hardware_fields(self):
        from rebot_b601_teleop.recorder import EpisodeRecorder
        with tempfile.TemporaryDirectory() as tmp:
            rec=EpisodeRecorder(tmp,simulated=True,camera_expected=False);rec.start_episode('simulation')
            rec.add(t_mono_ns=time.monotonic_ns(),dt=.02,obs={},action={},flags={},target={});rec.end_episode(success=True)
            with h5py.File(next(rec.out_dir.glob('*.h5'))) as f:
                self.assertEqual(f.attrs['schema_version'],'1.6');self.assertNotIn('feedback_acquisition',f)
                self.assertNotIn('feedback_acquisition',f['streams/state'])


if __name__=='__main__':unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
