#!/usr/bin/env python3
"""Offline only: physical gravity identities and loaded MIT handoff regressions.
No hardware/XR/camera interfaces are instantiated. Synthetic tests do not validate hardware.
"""
import hashlib,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import pinocchio as pin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_model import gravity_regressor, REGRESSOR_VERSION
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.joint_controller import JointController, Command


def controller(enabled=True, **kw):
    return JointController(1,kp=33,kd=5,ki=0,tau_max=np.array([27.]),
                           friction_comp=False,enable_hold_transfer=enabled,**kw)


class GravityTests(unittest.TestCase):
    def test_identity_immutability_and_fit_guards(self):
        m=pin.buildModelFromUrdf(C.DEFAULT_URDF_PATH);data=m.createData()
        phi=np.concatenate([I.toDynamicParameters()[:4] for I in list(m.inertias)[1:]])
        before=[I.toDynamicParameters().copy() for I in m.inertias]
        rng=np.random.default_rng(71)
        for _ in range(100):
            q=np.r_[rng.uniform(-1,1,6),0.,0.]
            Y=gravity_regressor(m,data,q)
            direct=pin.computeGeneralizedGravity(m,data,q)[:6].copy()
            np.testing.assert_allclose(Y@phi,direct,atol=1e-11)
        for a,I in zip(before,m.inertias):np.testing.assert_array_equal(a,I.toDynamicParameters())
        fit=dict(phi=phi.tolist(),regressor_version=REGRESSOR_VERSION,
                 urdf_sha256=hashlib.sha256(Path(C.DEFAULT_URDF_PATH).read_bytes()).hexdigest(),
                 validated_for_hardware=False)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'fit.json';p.write_text(json.dumps(fit))
            with self.assertRaisesRegex(ValueError,'not been validated'):GravityFF(p)
            ff=GravityFF(p,allow_unvalidated=True);q=np.array([0.,-.7,-.4,.2,.3,.1]);expected=ff.torque(q)
            for _ in range(100):np.testing.assert_array_equal(ff.torque(q),expected)
            fit.pop('regressor_version');p.write_text(json.dumps(fit))
            with self.assertRaisesRegex(ValueError,'Legacy'):GravityFF(p)


class HoldTests(unittest.TestCase):
    def test_reengage_rejects_ik_drift_without_hand_motion(self):
        # Regression for ep_0005: support bias stayed constant, yet IK moved
        # J3 by >7 degrees while tracking_motion_requested was false.
        for shaped in (True, False):
            jc = controller(use_shaper=shaped)
            jc.reset([-.7])
            jc.step([-.7], [-.5], .02, [0.])
            jc.enter_hold([-.5])
            jc.step([-.5], [-.5], .02, [0.])
            jc.resume_tracking([-.5])
            support = jc.hold_bias.copy()
            for target in np.linspace(-.5, -.2, 100):
                jc.set_tracking_motion(False)
                cmd = jc.step([target], [-.5], .02, [0.])
                np.testing.assert_allclose(cmd.pos, [-.5], atol=1e-12)
                np.testing.assert_allclose(cmd.vel, [0.], atol=1e-12)
                np.testing.assert_array_equal(jc.hold_bias, support)
            jc.set_tracking_motion(True)
            for _ in range(10):
                cmd = jc.step([-.3], [-.5], .02, [0.])
            self.assertGreater(cmd.pos[0], -.5)
            self.assertFalse(jc._awaiting_tracking_motion)
            jc.set_tracking_motion(False)
            cmd = jc.step([-.3], [-.5], .02, [0.])
            self.assertGreater(cmd.pos[0], -.5)  # no return to resume anchor

    def test_static_load_equilibrium(self):
        def run(enabled):
            jc=controller(enabled);q=-.5;v=0.;load=8.;old=q-load/33
            jc.reset([old]);jc.step([old],[q],.02,[v]);jc.enter_hold([q]);anchor=q;pos=[]
            for _ in range(100):
                cmd=jc.step([anchor],[q],.02,[v])
                for _ in range(20):
                    tau=cmd.kp[0]*(cmd.pos[0]-q)+cmd.kd[0]*(cmd.vel[0]-v)+cmd.tau[0]
                    v+=(tau+load)/.3*.001;q+=v*.001
                pos.append(q)
            return max(abs(np.array(pos)-anchor))
        baseline=run(False);candidate=run(True)
        self.assertGreater(baseline,.1);self.assertLess(candidate,1e-9)
        print(f'Constant-load fixture: baseline drift {np.degrees(baseline):.3f} deg, candidate {np.degrees(candidate):.9f} deg')

    def test_moving_handoff_fast_stop_and_support(self):
        jc=controller();jc.reset([-.7]);jc.shaper.reset([-.7],v=[.4],a=[.8])
        jc._last_command=Command(np.array([-.7]),np.array([.4]),jc.kp.copy(),jc.kd.copy(),np.zeros(1))
        before=33*(-.7+.5)+5*.4;jc.enter_hold([-.5])
        after=33*(jc.shaper.p[0]+.5)+5*jc.shaper.v[0]+jc.hold_bias[0]
        # Keep spring support, explicitly remove forward speed feedforward.
        self.assertAlmostEqual(after-before,-5*.4)
        np.testing.assert_array_equal(jc.shaper.v,[0.]);np.testing.assert_array_equal(jc.shaper.a,[0.])
        q=-.5;v=.4;anchor=q;load=6.6;max_displacement=0.
        for _ in range(100):
            cmd=jc.step([anchor],[q],.02,[v])
            np.testing.assert_array_equal(cmd.vel,[0.])
            np.testing.assert_allclose(cmd.pos,[anchor],atol=1e-12)
            for _ in range(20):
                tau=33*(cmd.pos[0]-q)+5*(cmd.vel[0]-v)+cmd.tau[0]
                v+=(tau+load)/.3*.001;q+=v*.001
                max_displacement=max(max_displacement,abs(q-anchor))
        self.assertLess(max_displacement,.025)
        self.assertLess(abs(v),.001)
        print(f'Fast-stop fixture: peak residual travel {np.degrees(max_displacement):.3f} deg')

    def test_fast_stop_both_directions_and_friction(self):
        for speed in [-.4,.4]:
            jc=JointController(1,kp=33,kd=20,ki=0,tau_max=np.array([27.]),
                               friction_comp=True,enable_hold_transfer=True)
            jc.reset([-.7]);jc.shaper.reset([-.7],v=[speed],a=[.8])
            jc._fric_static[:]=.2
            dyn=jc.friction_kv*jc.friction_fc*np.tanh(speed/jc.friction_eps_v)
            ff=jc._fric_static+dyn
            jc._last_command=Command(np.array([-.7]),np.array([speed]),jc.kp.copy(),jc.kd.copy(),ff)
            before=33*(-.7+.5)+20*speed+ff[0]
            jc.enter_hold([-.5]);after=jc.hold_bias[0]
            self.assertAlmostEqual(after-before,-20*speed-dyn[0])
            self.assertAlmostEqual(jc.hold_bias[0],33*(-.7+.5)+.2)

    def test_resume_transfers_remaining_spring_support(self):
        jc=controller();jc.reset([-.8]);jc.step([-.8],[-.5],.02,[0]);jc.enter_hold([-.5])
        old=jc.step([-.5],[-.49],.02,[0])
        before=old.kp[0]*(old.pos[0]+.49)+old.tau[0]
        jc.resume_tracking([-.49])
        for _ in range(100):
            new=jc.step([-.49],[-.49],.02,[0])
            after=new.kp[0]*(new.pos[0]+.49)+new.tau[0]
            self.assertAlmostEqual(before,after)

    def test_resume_reset_bounds_and_mechanical_limit(self):
        jc=controller(joint_lower=np.array([-2.]),joint_upper=np.array([0.]))
        jc.reset([-.8]);jc.step([-.8],[-.5],.02,[0]);jc.enter_hold([-.5])
        saved=jc.hold_bias.copy();jc.enter_hold([-.5]);np.testing.assert_array_equal(saved,jc.hold_bias)
        jc.resume_tracking()
        for _ in range(100):jc.step([-.5],[-.5],.02,[0])
        np.testing.assert_array_equal(saved,jc.hold_bias)
        jc.set_tracking_motion(True);jc.step([-.5],[-.5],.02,[0])
        self.assertGreater(abs(jc.hold_bias[0]-saved[0]),0.)
        self.assertLessEqual(abs(jc.hold_bias[0]-saved[0]),.020000001)
        jc.hold_bias[:]=3.;jc._holding=True;jc.step([-.01],[-.01],.02,[0]);self.assertEqual(jc.hold_bias[0],0.)
        jc.reset([-.5]);self.assertEqual(jc.hold_bias[0],0.)
        jc=controller();jc.reset([-2.]);jc.step([-2.],[0.],.02,[0]);jc.enter_hold([0.])
        self.assertTrue(jc.hold_bias_saturated);self.assertLessEqual(abs(jc.hold_bias[0]),jc.hold_bias_limit[0])
        jc.reset([0.])
        with self.assertRaises(ValueError):jc.enter_hold([np.nan])


class HardwarePathTests(unittest.TestCase):
    def test_measured_pose_reference_ignores_warm_start(self):
        from types import SimpleNamespace
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        actual=np.array([.2,.1,.3]);quat=np.array([0.,0.,0.,1.])
        fake=SimpleNamespace(manipulator_config={"right_arm":{"link_name":"end_link"}},
            _obs_ee_pos=actual.copy(),_obs_ee_quat=quat.copy())
        pos,rotation=HC._get_link_pose(fake,"end_link")
        np.testing.assert_array_equal(pos,actual)
        pos[2]=99.
        np.testing.assert_array_equal(fake._obs_ee_pos,actual)

    def test_release_resume_and_freeze_without_devices(self):
        from types import SimpleNamespace
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        jc=JointController(6,friction_comp=False,enable_hold_transfer=True)
        measured=np.full(6,-.5);old=measured-.1
        jc.reset(old);jc.step(old,measured,.02,np.zeros(6))
        sent=[]
        robot=SimpleNamespace(has_gripper=False,send_mit=lambda p,*a,**k:sent.append(p.copy()) or p)
        noop=lambda *a,**k:None
        shim=SimpleNamespace(robot=robot,_started=True,_q_meas=measured.copy(),
            camera_interfaces=[],camera_interface=None,_hold_target=old.copy(),
            active={"right_arm":False},_returning=False,_was_following=True,
            _cmd_was_returning=False,_frozen=False,joint_controller=jc,
            _last_cmd_ns=None,_last_control_dt=.02,enable_gripper=False,
            _gripper_meas=None,_gripper_torq=None,_vel_meas=np.zeros(6),
            _maybe_reload_tune=noop,_telemetry_tick=noop,_record_tick=noop,profile=False,
            _joint_idx=dict(zip(C.ARM_JOINT_NAMES,range(6))),
            placo_robot=SimpleNamespace(state=SimpleNamespace(q=measured.copy())))
        shim._command_target_input=lambda:HC._command_target_input(shim)
        HC._send_command(shim)
        self.assertTrue(jc._holding)
        np.testing.assert_allclose(jc.hold_bias,np.full(6,-3.3))
        np.testing.assert_array_equal(shim._hold_target,old)
        np.testing.assert_array_equal(shim._last_q_target,old)
        np.testing.assert_array_equal(sent[-1],measured)
        shim.active["right_arm"]=True;HC._send_command(shim)
        self.assertFalse(jc._holding)
        shim._frozen=True;HC._send_command(shim)
        self.assertTrue(jc._holding)
        self.assertEqual(len(sent),3)

    def test_release_without_hold_transfer_retains_action_and_legacy_stop_reference(self):
        from types import SimpleNamespace
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        measured=np.full(6,-.5);goal=measured-.1
        jc=JointController(6,friction_comp=False,enable_hold_transfer=False,use_shaper=False)
        jc.reset(goal);jc.step(goal,measured,.02,np.zeros(6))
        sent=[];actions=[];noop=lambda *args,**kw:None
        h=SimpleNamespace(robot=SimpleNamespace(has_gripper=False,
            send_mit=lambda p,*args,**kw:sent.append(p.copy()) or p),
            _started=True,_q_meas=measured.copy(),camera_interfaces=[],camera_interface=None,
            _hold_target=goal.copy(),active={'right_arm':False},_returning=False,
            _was_following=True,_cmd_was_returning=False,_frozen=False,joint_controller=jc,
            _last_cmd_ns=None,_last_control_dt=.02,enable_gripper=False,
            _gripper_meas=None,_gripper_torq=None,_vel_meas=np.zeros(6),
            _maybe_reload_tune=noop,_telemetry_tick=noop,
            _record_tick=lambda q,*args:actions.append(q.copy()),profile=False,
            _command_target_input=lambda:(False,None))
        HC._send_command(h)
        np.testing.assert_array_equal(actions[-1],goal)
        np.testing.assert_array_equal(sent[-1],measured)
        h._q_meas=measured+.001;HC._send_command(h)
        np.testing.assert_array_equal(actions[-1],goal)
        np.testing.assert_array_equal(sent[-1],measured)


if __name__=='__main__':unittest.main(verbosity=2)
