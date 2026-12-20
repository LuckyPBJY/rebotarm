#!/usr/bin/env python3
"""Offline failure injection: no motor, serial, camera or XR instances."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import csv,io,importlib.util,sys,tempfile,time,unittest
import numpy as np,h5py
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop.joint_controller import JointController,Command
from rebot_b601_teleop.mit_delivery import (MITTransportError,MITSubmissionHistory,
    SubmittedState,delivery_snapshot,DELIVERY_SPEC)
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
from rebot_b601_teleop.interface import RebotB601DMInterface as Interface
from rebot_b601_teleop.recorder import EpisodeRecorder
from rebot_b601_teleop import config as C

# Import driver definitions only; constructing JointGroup never opens devices.
spec=importlib.util.spec_from_file_location('offline_mit_driver',PACKAGE.parents[1]/
    'reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py')
driver=importlib.util.module_from_spec(spec);sys.modules[spec.name]=driver;spec.loader.exec_module(driver)


def command(p=0.,v=0.,tau=0.):
    return Command(np.full(6,p),np.full(6,v),np.full(6,33.),np.full(6,2.),np.full(6,tau))


def controller():
    c=JointController(6,kp=33,kd=2,ki=0,friction_comp=False,enable_hold_transfer=True)
    c.reset(np.zeros(6));return c


def dispatch_fixture(outcomes):
    c=controller();history=MITSubmissionHistory(6);old=command(.03,.1,1.)
    old.pos=np.clip(old.pos,C.ARM_LOWER,C.ARM_UPPER)
    c.hold_bias[:]=1.;c._last_command=old
    history.state=SubmittedState.capture(c,old);history.known[:]=True
    sent=[]
    def send(p,v,kp,kd,tau,g,**kwargs):
        sent.append(Command(*[x.copy() for x in (p,v,kp,kd,tau)]))
        result=outcomes.pop(0)
        if isinstance(result,Exception):raise result
        return p.copy()
    h=NS(joint_controller=c,robot=NS(send_mit=send,has_gripper=False),
         _mit_history=history,_q_meas=np.zeros(6),_vel_meas=np.zeros(6),_last_control_dt=.02)
    return h,sent


class DriverTests(unittest.TestCase):
    def make_group(self,fail=()):
        calls=[];cfg=[driver.JointCfg(f'j{i}',i,i,'fake') for i in range(3)]
        def action(i,op):
            calls.append((i,op))
            if i in fail:raise RuntimeError('injected SDK error')
        motors={f'j{i}':NS(send_mit=lambda *a,i=i:action(i,'mit'),
            enable=lambda i=i:action(i,'enable'),disable=lambda i=i:action(i,'disable')) for i in range(4)}
        return driver.JointGroup('arm',[c.name for c in cfg],cfg,motors,{}),calls

    def test_all_axes_attempted_and_partial_result_is_not_swallowed(self):
        g,calls=self.make_group((1,))
        with patch.object(driver,'CallError',RuntimeError):
            with self.assertRaises(driver.MITSendError) as caught:g.send_mit(np.zeros(3))
        self.assertEqual(caught.exception.accepted_indices,(0,2))
        self.assertEqual(caught.exception.failed_indices,(1,));self.assertEqual(len(calls),3)

    def test_invalid_group_vector_rejected_before_any_send(self):
        g,calls=self.make_group()
        for value in (np.zeros(2),np.array([0.,np.nan,0.])):
            with self.assertRaises(ValueError):g.send_mit(value)
        with self.assertRaises(ValueError):g.send_mit(np.zeros(3),kd=-np.ones(3))
        self.assertFalse(calls)

    def test_group_lifecycle_is_scoped_and_failures_are_aggregated(self):
        g,calls=self.make_group((1,))
        with patch.object(driver,'CallError',RuntimeError),patch.object(driver.time,'sleep'):
            for operation in ('enable','disable'):
                with self.assertRaises(driver.MotorLifecycleError):getattr(g,operation)()
        self.assertEqual(calls,[(i,op) for op in ('enable','disable') for i in range(3)])

    def test_disable_all_attempts_other_groups_after_error(self):
        calls=[]
        def fail():calls.append('arm');raise driver.MotorLifecycleError('disable',{'j2':'error'})
        robot=object.__new__(driver.RebotArm)
        robot._groups={'arm':NS(disable=fail),'gripper':NS(disable=lambda:calls.append('gripper'))}
        with self.assertRaises(driver.MotorLifecycleError):robot.disable_all()
        self.assertEqual(calls,['arm','gripper'])


class InterfaceTests(unittest.TestCase):
    def fake(self,arm_fail=False,gripper_fail=False):
        sent=[]
        def arm(*args):
            sent.append('arm')
            if arm_fail:raise driver.MITSendError([f'j{i}' for i in range(6)],[0,2,3,4,5],{1:RuntimeError('arm error')})
        def grip(*args):
            sent.append('gripper')
            if gripper_fail:raise driver.MITSendError(['gripper'],[],{0:RuntimeError('gripper error')})
        d=object.__new__(Interface);d._enabled=True;d._connected=True
        d.engage_gripper_motor=True;d.control_mode='mit';d.gripper_limits=(-1.,1.)
        d._last_arm_mit_command=command(.1);d._gripper_last_cmd=np.array([.25])
        d._arm=NS(arm=NS(send_mit=arm),gripper=NS(num_joints=1,send_mit=grip))
        return d,sent

    def test_invalid_gripper_does_not_partially_send_arm(self):
        d,sent=self.fake()
        c=command()
        for gains in ((-1.,1.,0.),(1.,-1.,0.),(1.,np.nan,0.)):
            with self.assertRaises(ValueError):d.send_mit(c.pos,c.vel,c.kp,c.kd,c.tau,[0.],gains)
        self.assertFalse(sent)

    def test_partial_arm_result_updates_only_accepted_payload_and_attempts_gripper(self):
        d,sent=self.fake(arm_fail=True);c=command(.2,.3,1.)
        with self.assertRaises(MITTransportError) as caught:d.send_mit(c.pos,c.vel,c.kp,c.kd,c.tau,[.5])
        self.assertEqual(sent,['arm','gripper']);self.assertTrue(caught.exception.gripper_accepted)
        expected=np.clip(np.full(6,.2),C.ARM_LOWER,C.ARM_UPPER);expected[1]=.1
        np.testing.assert_array_equal(d.last_arm_mit_command.pos,expected)
        np.testing.assert_array_equal(caught.exception.arm_accepted,[1,0,1,1,1,1])

    def test_gripper_failure_keeps_arm_acceptance_and_old_gripper(self):
        d,_=self.fake(gripper_fail=True);c=command(.2)
        with self.assertRaises(MITTransportError) as caught:d.send_mit(c.pos,c.vel,c.kp,c.kd,c.tau,[.5])
        self.assertTrue(caught.exception.arm_accepted.all());self.assertFalse(caught.exception.gripper_accepted)
        np.testing.assert_array_equal(d.last_gripper_command,[.25])

    def test_failed_disable_does_not_claim_success_or_close_channel(self):
        d,_=self.fake();calls=[]
        def fail():raise RuntimeError('disable failed')
        d._arm.disable_all=fail;d._arm.disconnect=lambda:calls.append('disconnect')
        with self.assertRaisesRegex(RuntimeError,'disable failed'):d.close()
        self.assertTrue(d._enabled);self.assertTrue(d._connected);self.assertFalse(calls)


class RecoveryTests(unittest.TestCase):
    def test_csv_status_columns_match_header_and_preserve_exact_submission_payload(self):
        h,_=dispatch_fixture([None]);exact=command(-.12345678901234567)
        HC._dispatch_mit(h,exact,None,None,False)
        out=io.StringIO();out.write(HC._TELE_HEADER)
        for key,value in dict(telemetry_path='offline_memory',profile=False,_torq_meas=None,
            _last_q_target=np.zeros(6),_last_gripper_meas=np.nan,_last_gripper_tau=np.nan,
            _frozen=False,_returning=False,_xr_grip_val=0.,_xr_stale_s=0.,_xr_a_val=0.,
            _t_mos=None,_gripper_contact=False,_tele_fh=out,_tele_n=0,
            _tele_hist_q=[],_tele_hist_tau=[],_tele_hist_t=[],_monitor_window=1.,
            _tele_last_warn_ns=0,_monitor_hz_min=4.,
            _control_stage_ms={'mit_submit_ms':.123},_last_post_submit_ms=.456,
            _target_pose_for_recording=lambda:dict(ee_pos=np.zeros(3),ee_quat=np.zeros(4)),
            _extra_telemetry_values=lambda:[],_telemetry_open=lambda:None).items():setattr(h,key,value)
        HC._telemetry_tick(h,exact,None,False)
        rows=list(csv.reader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows[0]),len(rows[1]));self.assertEqual(len(set(rows[0])),len(rows[0]))
        data=dict(zip(*rows));self.assertEqual(float(data['sdk_last_pos1']),exact.pos[0])
        self.assertEqual(data['sdk_status_known'],'1');self.assertEqual(float(data['mit_submit_ms']),.123)
        self.assertEqual(float(data['post_submit_prev_ms']),.456)

    def test_overlong_period_enters_supported_hold_without_trajectory_integration(self):
        h,sent=dispatch_fixture([None])
        noop=lambda *args,**kwargs:None
        for key,value in dict(_started=True,camera_interfaces=[],camera_interface=None,
            _hold_target=np.zeros(6),_frozen=False,_returning=False,_was_following=True,
            _cmd_was_returning=False,_last_cmd_ns=1_000_000_000,_last_control_dt=.02,
            enable_gripper=False,_gripper_meas=None,_gripper_torq=None,
            _tracking_motion_requested=True,_maybe_reload_tune=noop,
            _telemetry_tick=noop,_record_tick=noop,profile=False).items():setattr(h,key,value)
        h._command_target_input=lambda:(True,-np.ones(6)*.2)
        with patch('rebot_b601_teleop.hardware_controller.time.monotonic_ns',return_value=1_500_000_000), \
             patch.object(h.joint_controller,'step',side_effect=AssertionError('late period integrated')):
            HC._send_command(h)
        self.assertTrue(h._control_period_fault);self.assertTrue(h._frozen)
        np.testing.assert_array_equal(sent[-1].vel,np.zeros(6))
        np.testing.assert_allclose(sent[-1].tau,1.+33*np.clip(np.full(6,.03),C.ARM_LOWER,C.ARM_UPPER))
        self.assertEqual(HC._delivery_snapshot(h)['control_period_fault'],1)

    def test_shutdown_uses_supported_zero_velocity_mit_before_disabling(self):
        h,sent=dispatch_fixture([None]*15)
        h._started=True;h.dt=.02
        h.robot.close=lambda:setattr(h,'closed',True)
        h.robot.hold=lambda *args:self.fail('POS_VEL hold used for MIT shutdown')
        with patch('rebot_b601_teleop.hardware_controller.time.sleep'):
            HC._unload_hardware_motors(h)
        self.assertTrue(h.closed);self.assertFalse(h._started);self.assertEqual(len(sent),15)
        for cmd in sent:
            np.testing.assert_array_equal(cmd.vel,np.zeros(6))
            np.testing.assert_allclose(cmd.tau,1.+33*np.clip(np.full(6,.03),C.ARM_LOWER,C.ARM_UPPER))

    def test_partial_failure_preserves_the_support_of_each_last_submitted_axis(self):
        mask=np.array([1,0,1,0,1,0],bool)
        h,sent=dispatch_fixture([MITTransportError('partial',mask),None])
        h.joint_controller.hold_bias[:]=2.;c=command(.08,.2,2.)
        held,_,following=HC._dispatch_mit(h,c,None,None,True)
        expected=np.where(mask,2.+33*np.clip(np.full(6,.08),C.ARM_LOWER,C.ARM_UPPER),
                          1.+33*np.clip(np.full(6,.03),C.ARM_LOWER,C.ARM_UPPER))
        np.testing.assert_allclose(held.tau,expected)
        np.testing.assert_array_equal(held.pos,np.zeros(6));np.testing.assert_array_equal(held.vel,np.zeros(6))
        np.testing.assert_array_equal(held.kp,np.full(6,33.))
        self.assertTrue(h._frozen);self.assertFalse(following);self.assertTrue(h._mit_delivery_healthy)
        self.assertTrue(h._mit_history.fault);self.assertEqual(len(sent),2)
        self.assertTrue(h._mit_history.final_accepted.all())

    def test_persistent_failure_is_frozen_and_cache_is_mixed_per_axis(self):
        primary=np.array([1,0,1,0,1,0],bool);fallback=~primary
        h,sent=dispatch_fixture([MITTransportError('first',primary),MITTransportError('retry',fallback)])
        c=command(.08,.2,2.);h.joint_controller.hold_bias[:]=2.
        HC._dispatch_mit(h,c,None,None,True)
        self.assertFalse(h._mit_delivery_healthy);self.assertTrue(h._frozen)
        np.testing.assert_array_equal(h._mit_history.final_accepted,fallback)
        np.testing.assert_array_equal(h._mit_history.state.command.pos,np.where(fallback,0.,np.clip(np.full(6,.08),C.ARM_LOWER,C.ARM_UPPER)))
        data=HC._delivery_snapshot(h)
        self.assertEqual(data['sdk_status_known'],1);self.assertEqual(data['sdk_fault'],1)
        np.testing.assert_array_equal(data['sdk_last_pos'],np.where(fallback,0.,np.clip(np.full(6,.08),C.ARM_LOWER,C.ARM_UPPER)))
        data['sdk_last_pos'][:]=100
        self.assertLess(h._mit_history.state.command.pos.max(),1.)

    def test_rendering_retry_does_not_advance_the_shaper_or_integrator(self):
        h,_=dispatch_fixture([MITTransportError('first',np.zeros(6,bool)),None])
        h.joint_controller.integ[:]=.2
        with patch.object(h.joint_controller.shaper,'step',side_effect=AssertionError('integrated twice')):
            held,_,_=HC._dispatch_mit(h,command(.1,.2),None,None,True)
        np.testing.assert_array_equal(h.joint_controller.integ,np.zeros(6))  # restored last-submitted integral
        np.testing.assert_array_equal(held.vel,np.zeros(6))

    def test_unknown_history_cannot_be_mislabelled_success(self):
        values=delivery_snapshot(None)
        self.assertEqual(values['sdk_status_known'],0)
        self.assertFalse(values['sdk_final_accepted'].any());self.assertTrue(np.isnan(values['sdk_last_pos']).all())

    def test_real_recording_preserves_raw_and_paired_delivery_status_without_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,simulated=False,camera_expected=False,
                              save_diagnostics=True,save_configuration=True,save_runtime_flags=True)
            r.start_episode('offline injected delivery fault')
            t=time.monotonic_ns()
            h,_=dispatch_fixture([MITTransportError('first',np.zeros(6,bool)),None])
            HC._dispatch_mit(h,command(.1,.2),None,None,True)
            payload=HC._delivery_snapshot(h)
            r.add(t_mono_ns=t,dt=.02,obs={'qpos':np.arange(7)},action={},flags={},target={},cmd=payload)
            r.add(t_mono_ns=t+20_000_000,dt=.02,obs={'qpos':np.arange(7)+10},action={},flags={},target={})
            r.end_episode(success=True)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                self.assertEqual(f.attrs['schema_version'],'1.8')
                for root in ('cmd','streams/state/cmd'):
                    for name in DELIVERY_SPEC:self.assertEqual(len(f[f'{root}/{name}']),2)
                    np.testing.assert_array_equal(f[f'{root}/sdk_status_known'][:],[1,0])
                    np.testing.assert_array_equal(f[f'{root}/sdk_fault'][:],[1,0])
                    np.testing.assert_array_equal(f[f'{root}/sdk_final_accepted'][0],np.ones(6))
                    self.assertTrue(np.isnan(f[f'{root}/sdk_last_pos'][1]).all())
                    self.assertEqual(f[f'{root}/sdk_last_pos'].dtype,np.float64)
                    self.assertIn('never a motor acknowledgement',f[root].attrs['submission_definition'])
                np.testing.assert_array_equal(f['streams/state/obs/qpos'][:,0],[0,10])

    def test_simulation_schema_has_no_hardware_submission_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,simulated=True,camera_expected=False);r.start_episode('simulation unchanged')
            r.add(t_mono_ns=time.monotonic_ns(),dt=.02,obs={},action={},flags={},target={})
            r.end_episode(success=True)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                self.assertNotIn('sdk_status_known',f['cmd']);self.assertNotIn('sdk_status_known',f['streams/state/cmd'])


if __name__=='__main__':unittest.main(verbosity=2)
