#!/usr/bin/env python3
"""Offline mathematical, threshold, handoff and payload-bound regressions."""
import sys,unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.continuous_limit_guard import ContinuousLimitGuard
from rebot_b601_teleop.joint_controller import JointController


def controller(enabled,**kw):
    return JointController(1,kp=33,kd=20,ki=0,tau_max=np.array([27.]),vmax=.6,
        amax=[1.5],jmax=[100.],omega=7.5,smooth_velocity_limit=True,friction_comp=False,
        joint_lower=[-3.14],joint_upper=[0.],enable_hold_transfer=True,continuous_limit_guard=enabled,**kw)


class Tests(unittest.TestCase):
    def test_inward_reserve_is_continuous_symmetric_and_does_not_shift_references(self):
        g=ContinuousLimitGuard([-3.14],[0.],.052,.02,inward_reserve=True)
        p=np.array([0.]);v=np.array([.05]);kp=np.array([33.]);kd=np.array([5.]);ff=np.array([3.])
        for q in (-.052,-.02,0.):
            _,left=g.apply(p,v,np.array([q-1e-8]),kp,kd,ff)
            _,right=g.apply(p,v,np.array([q+1e-8]),kp,kd,ff)
            self.assertLess(abs(left['drive_after'][0]-right['drive_after'][0]),1e-4)
        _,upper=g.apply(p,v,np.array([0.]),kp,kd,ff)
        _,lower=g.apply(-3.14-p,-v,np.array([-3.14]),kp,kd,-ff)
        self.assertAlmostEqual(upper['drive_after'][0],-.66)
        np.testing.assert_allclose(lower['drive_after'],-upper['drive_after'],atol=1e-12)
        np.testing.assert_array_equal(p,[0.]);np.testing.assert_array_equal(v,[.05])

    def test_inward_reserve_is_idempotent_under_support_rebase(self):
        for q in (-.04,-.02,-.01,-.001):
            jc=controller(True);jc._continuous_guard.inward_reserve=True
            jc.reset([0.]);jc.hold_bias[:]=5.
            before=jc.step([0.],[q],.02,[0.]);force_before=33*(before.pos[0]-q)+before.tau[0]
            jc.enter_hold([q]);after=jc.step([q],[q],.02,[0.])
            self.assertAlmostEqual(force_before,33*(after.pos[0]-q)+after.tau[0],places=10)

    def test_gravity_relative_reserve_keeps_weight_support_and_blends_at_startup(self):
        g=ContinuousLimitGuard([-3.14],[0.],.052,.02,inward_reserve=True)
        p=q=np.array([-.005]);kp=np.array([33.]);kd=np.array([2.]);v=np.zeros(1)
        g.gravity_reference=np.zeros(1);g.reserve_activation=0.
        np.testing.assert_array_equal(g.apply(p,v,q,kp,kd,np.zeros(1))[0],np.zeros(1))
        previous=None
        for activation in np.linspace(0,1,1001):
            g.gravity_reference=np.array([-7.])*activation;g.reserve_activation=activation
            result,_=g.apply(p,v,q,kp,kd,g.gravity_reference)
            if previous is not None:self.assertLess(abs(result[0]-previous),.008)
            previous=result[0]
        self.assertLess(result[0],-7.)

    def test_bounded_outward_disturbance_no_longer_requires_crossing_boundary(self):
        def integrate(reserve,mass,delay,sign):
            guard=ContinuousLimitGuard([-3.14],[0.],.052,.02,inward_reserve=reserve)
            boundary=0. if sign>0 else -3.14;q=boundary-sign*.04;v=sign*.2;history=[q];maximum=-np.inf
            for _ in range(300):
                measured=history[max(0,len(history)-1-delay)]
                ff,_=guard.apply(np.array([boundary]),np.zeros(1),np.array([measured]),
                                 np.array([33.]),np.array([2.]),np.zeros(1))
                for _ in range(10):
                    # Internal motor position/damping uses its own current
                    # state; only host feedforward has the specified delay.
                    drive=33*(boundary-q)-2*v+ff[0]+sign*.3
                    v+=.002*drive/mass;q+=.002*v;maximum=max(maximum,sign*(q-boundary))
                history.append(q)
            return maximum
        self.assertGreater(integrate(False,.03,0,1),.002)
        for mass in (.02,.04,.08):
            for delay in (0,1):
                for sign in (-1,1):self.assertLess(integrate(True,mass,delay,sign),0.)

    def test_recorded_threshold_crossing(self):
        qs=np.radians([-3.18019056,-2.96162438]);results=[]
        for enabled in [False,True]:
            jc=controller(enabled);jc.reset([np.radians(-.62)]);jc.shaper.reset([np.radians(-.62)],v=[.055],a=[0.])
            previous=jc.shaper.p.copy();values=[]
            for q in qs:
                cmd=jc.step([0.],[q],.02,[.1]);values.append(cmd)
                if enabled:
                    np.testing.assert_allclose((cmd.pos-previous)/.02,cmd.vel,atol=1e-12)
                    self.assertGreaterEqual(cmd.vel[0],0.)
                previous=cmd.pos.copy()
            results.append(values)
        self.assertLess(results[0][1].pos[0]-results[0][0].pos[0],np.radians(-1.))
        self.assertGreaterEqual(results[1][1].pos[0]-results[1][0].pos[0],0.)

    def test_no_threshold_force_step_and_symmetric_protection(self):
        g=ContinuousLimitGuard([-3.14],[0.],.052,.02)
        def drive(q):
            ff,d=g.apply(np.array([0.]),np.array([.05]),np.array([q]),np.array([33.]),np.array([5.]),np.array([3.]))
            return d['drive_after'][0]
        for point in [-.104,-.052,-.02,0.]:
            self.assertLess(abs(drive(point-1e-8)-drive(point+1e-8)),1e-4)
        rng=np.random.default_rng(12)
        for _ in range(1500):
            q=np.array([rng.uniform(-.052,.01)]);p=np.array([rng.uniform(-.2,0.)]);v=np.array([rng.uniform(-.6,.6)]);f=np.array([rng.uniform(-20,20)])
            ff,d=g.apply(p,v,q,np.array([33.]),np.array([5.]),f)
            self.assertLessEqual(d['drive_after'][0],33*min(.02,max(-q[0],0.))+1e-10)
            ff2,d2=g.apply(-3.14-p,-v,-3.14-q,np.array([33.]),np.array([5.]),-f)
            np.testing.assert_allclose(d2['drive_after'],-d['drive_after'],atol=1e-10)
        ff,d=g.apply(np.array([-.4]),np.array([0.]),np.array([-1.]),np.array([33.]),np.array([5.]),np.array([2.]))
        np.testing.assert_array_equal(ff,[2.])

    def test_protocol_damping_is_not_unclipped_request(self):
        jc=controller(True);jc.reset([-.1]);jc.shaper.reset([-.1],v=[.2]);jc.hold_bias[:]=10
        q=np.array([-.04]);cmd=jc.step([0.],q,.02,[.1])
        actual_drive=33*(cmd.pos-q)+5*cmd.vel+cmd.tau
        self.assertLessEqual(actual_drive[0],33*.02+1e-10)

    def test_fast_hold_keeps_support_and_zero_velocity(self):
        jc=controller(True);jc.reset([-.8]);jc.step([-.8],[-.5],.02,[0.]);before=jc._last_command
        supporting=before.kp*(before.pos+.5)+before.tau
        jc.enter_hold([-.5]);cmd=jc.step([-.5],[-.5],.02,[0.])
        np.testing.assert_allclose(cmd.tau,supporting,atol=1e-10)
        np.testing.assert_array_equal(cmd.vel,[0.])
        jc.resume_tracking([-.5]);cmd=jc.step([-.2],[-.5],.02,[0.])
        np.testing.assert_array_equal(cmd.pos,[-.5])

    def test_limited_drive_is_idempotent_across_hold(self):
        for q in [-.09,-.078,-.06,-.04,-.01]:
            jc=controller(True);jc.reset([0.]);jc.hold_bias[:]=5.
            before=jc.step([0.],[q],.02,[0.])
            drive_before=33*(before.pos[0]-q)+before.tau[0]
            jc.enter_hold([q]);after=jc.step([q],[q],.02,[0.])
            drive_after=33*(after.pos[0]-q)+after.tau[0]
            self.assertAlmostEqual(drive_before,drive_after,places=10)

    def test_bounds_turnaround_and_reset(self):
        jc=controller(True);jc.reset([.01]);self.assertEqual(jc.shaper.p[0],0.)
        previous=jc.shaper.p.copy()
        for k in range(500):
            target=1. if k<250 else -4.
            cmd=jc.step([target],[-.01],.02,[0.])
            self.assertTrue(-3.14<=cmd.pos[0]<=0.)
            self.assertLessEqual(abs(cmd.vel[0]),.60000001)
            if not jc.limit_guard_emergency:np.testing.assert_allclose((cmd.pos-previous)/.02,cmd.vel,atol=1e-10)
            previous=cmd.pos.copy()
        jc.reset([-.5]);np.testing.assert_array_equal(jc.limit_guard_correction,[0.]);self.assertFalse(jc.limit_guard_emergency)

    def test_infeasible_payload_has_explicit_stop(self):
        jc=JointController(1,kp=33,kd=5,ki=0,tau_max=np.array([.05]),friction_comp=False,
                           joint_lower=[-3.14],joint_upper=[0.],enable_hold_transfer=True,continuous_limit_guard=True)
        jc.reset([0.]);cmd=jc.step([0.],[-.04],.02,[0.])
        self.assertTrue(jc.limit_guard_emergency)
        np.testing.assert_array_equal(cmd.pos,[-.04]);np.testing.assert_array_equal(cmd.vel,[0.])
        self.assertTrue(np.isfinite(cmd.tau).all())
        self.assertLessEqual(abs(cmd.tau[0]),.05)
        jc.resume_tracking([-.04])
        resumed=jc.step([0.],[-.04],.02,[0.])
        np.testing.assert_allclose(resumed.tau,cmd.tau,atol=1e-12)
        np.testing.assert_allclose(resumed.pos,cmd.pos,atol=1e-12)

    def test_feature_off_keeps_legacy_boundary_behavior(self):
        jc=controller(False);jc.reset([-.005]);cmd=jc.step([0.],[-.05],.02,[0.])
        self.assertAlmostEqual(cmd.pos[0],-.03)

    def test_hardware_freezes_on_infeasible_payload_without_devices(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        jc=JointController(6,kp=33,kd=5,ki=0,tau_max=np.full(6,.05),friction_comp=False,
                           joint_lower=np.full(6,-3.14),joint_upper=np.zeros(6),
                           enable_hold_transfer=True,continuous_limit_guard=True)
        jc.reset(np.zeros(6));q=np.full(6,-.04);sent=[];noop=lambda *a,**kw:None
        fake=SimpleNamespace(robot=SimpleNamespace(has_gripper=False,send_mit=lambda p,*a,**kw:sent.append((p.copy(),a[0].copy())) or p),
            _started=True,_q_meas=q.copy(),camera_interfaces=[],camera_interface=None,_hold_target=q.copy(),
            active={'right_arm':True},_returning=False,_was_following=True,_cmd_was_returning=False,_frozen=False,
            joint_controller=jc,_last_cmd_ns=None,_last_control_dt=.02,enable_gripper=False,
            _gripper_meas=None,_gripper_torq=None,_vel_meas=np.zeros(6),_tracking_motion_requested=True,
            _ik_joint_target=np.zeros(6),_maybe_reload_tune=noop,_telemetry_tick=noop,_record_tick=noop,profile=False)
        fake._command_target_input=lambda:HC._command_target_input(fake)
        HC._send_command(fake)
        self.assertTrue(fake._frozen);self.assertTrue(jc._holding)
        np.testing.assert_allclose(sent[0][0],q);np.testing.assert_array_equal(sent[0][1],np.zeros(6))


if __name__=='__main__':unittest.main(verbosity=2)
