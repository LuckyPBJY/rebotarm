#!/usr/bin/env python3
"""Offline friction-budget, handoff, stop and input-contract regressions."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile,json,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.motion_friction import MotionFriction
from rebot_b601_teleop.motion_friction import load_motion_friction
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController
from rebot_b601_teleop import config as C
from check_continuous_load_support import controller,ready,Q,drive

FC=np.array([0.,2.39,1.74,0,0,0]);AMAX=np.array([1.5]*3+[1.25]*3);STATIC=np.array([.25,.4,.375,.1375,.125,.0875])


class Tests(unittest.TestCase):
    def test_load_schema_requires_known_feature_and_rejects_unidentified_axes(self):
        data=dict(schema='identified_load_friction_v2',load_feature='unknown',coulomb_nm=FC.tolist(),
            load_coefficient=[0,.18,0,0,0,0],coverage=.8,rate_nm_s=12,transfer_rate_nm_s=4,eps_v=.02,
            validated_for_hardware=False,urdf_sha256=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.json';path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'load feature'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
            data['load_feature']='abs_nominal_urdf_gravity';data['load_coefficient'][3]=.1;path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'only J2/J3'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)

    def test_load_dependent_assist_tracks_load_without_changing_sign_or_stop(self):
        f=MotionFriction([0,.36,1.74,0,0,0],load_coefficient=[0,.18,0,0,0,0],retire_static_share=True)
        velocity=np.array([0.,.3,.3,0,0,0]);low=np.array([0.,2.,0,0,0,0]);high=low*8
        f.update_load(low);lo=f.desired_dynamic(velocity,AMAX,STATIC)
        f.update_load(high);hi=f.desired_dynamic(velocity,AMAX,STATIC)
        self.assertGreater(hi[1],lo[1]);np.testing.assert_array_equal(hi[[0,2,3,4,5]],lo[[0,2,3,4,5]])
        f.update_load(-high);np.testing.assert_array_equal(hi,f.desired_dynamic(velocity,AMAX,STATIC))
        np.testing.assert_allclose(f.desired_dynamic(-velocity,AMAX,STATIC),-hi)
        np.testing.assert_array_equal(f.desired_dynamic(np.zeros(6),AMAX,STATIC),np.zeros(6))

    def test_full_friction_replacement_removes_opposing_static_floor(self):
        f=MotionFriction(FC,retire_static_share=True)
        bias=np.array([0.,-2.5,0,0,0,0]);oldv=np.array([0.,-.3,0,0,0,0]);f.capture(bias,oldv,oldv)
        origin=bias.copy();load=bias-f.carried
        for _ in range(100):bias=f.retire(bias,origin,np.ones(6),f.mask,-oldv,AMAX,STATIC,.02,1.)
        self.assertAlmostEqual(f.carried[1],0.,places=10)
        np.testing.assert_allclose(bias,load,atol=1e-10)

    def test_load_feature_is_independent_of_fitted_gravity_model(self):
        import pinocchio as pin
        model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
        controllers=[]
        for value in (np.zeros(6),np.array([0,2,1,.3,0,0])):
            c=ContinuousLoadJointController(SimpleNamespace(model=model,torque=lambda q,x=value:x.copy()),
                kp=33,kd=5,ki=0,vmax=.6,enable_hold_transfer=True,continuous_limit_guard=True,
                joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
                motion_friction=MotionFriction([0,.36,1.74,0,0,0],load_coefficient=[0,.18,0,0,0,0]))
            c.reset(Q);controllers.append(c)
        np.testing.assert_array_equal(controllers[0].motion_friction.effective_coulomb,
                                      controllers[1].motion_friction.effective_coulomb)

    def test_changing_load_at_fixed_reference_does_not_retire_hold_support(self):
        f=MotionFriction(FC,load_coefficient=[0,.18,0,0,0,0],retire_static_share=True)
        bias=np.array([0.,-2.,0,0,0,0]);f.capture(bias,np.ones(6)*-.2,np.ones(6)*-.2)
        for load in (np.zeros(6),np.ones(6)*20):
            f.update_load(load)
            after=f.retire(bias,bias,np.ones(6),np.zeros(6,dtype=bool),np.zeros(6),AMAX,STATIC,.02,1.)
            np.testing.assert_array_equal(after,bias)

    def test_loader_rejects_unvalidated_hash_and_urdf_changes(self):
        candidate=dict(schema='identified_motion_friction_v1',coulomb_nm=FC.tolist(),coverage=.8,
            rate_nm_s=12.,transfer_rate_nm_s=4.,eps_v=.02,validated_for_hardware=False,
            urdf_sha256=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'friction.json';path.write_text(json.dumps(candidate));before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'not been validated'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH)
            with self.assertRaisesRegex(ValueError,'changed after'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,expected_hash='wrong',allow_unvalidated=True)
            f,meta=load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
            self.assertFalse(meta['hardware_validated']);self.assertEqual(before,path.read_bytes())
            candidate['urdf_sha256']='wrong';path.write_text(json.dumps(candidate))
            with self.assertRaisesRegex(ValueError,'URDF'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)

    def test_last_measured_direction_survives_settling(self):
        f=MotionFriction(FC);v=np.array([0.,-.2,0,0,0,0]);f.observe_velocity(v)
        for _ in range(100):f.observe_velocity(np.zeros(6))
        f.capture(np.array([0.,-2.,0,0,0,0]),np.zeros(6),np.zeros(6))
        self.assertLess(f.carried[1],-1.5)

    def test_existing_physical_limit_buffer_tapers_new_assist(self):
        c=controller(motion_friction=MotionFriction(FC),residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        q=Q.copy();q[1]=C.ARM_UPPER[1]-.005;c.reset(q);ready(c,q)
        c.step(q-.01,q,.02,np.zeros(6))
        self.assertEqual(c.motion_friction.guard_scale[1],0.)
        self.assertEqual(c.motion_friction.dynamic[1],0.)

    def test_wrist_limit_buffer_also_tapers_coupled_proximal_assist(self):
        c=controller(motion_friction=MotionFriction(FC),residual_metric='reference_gated_joint_load')
        q=Q.copy();q[3]=C.ARM_UPPER[3]-.005;c.reset(q);ready(c,q)
        c.step(q-.01,q,.02,np.zeros(6))
        np.testing.assert_array_equal(c.motion_friction.guard_scale,np.zeros(6))
        np.testing.assert_array_equal(c.motion_friction.dynamic,np.zeros(6))

    def test_payload_guard_rebase_does_not_reintroduce_canceled_friction(self):
        q=np.full(6,-.04);v=np.full(6,-.1)
        c=ContinuousLoadJointController(SimpleNamespace(torque=lambda q:np.zeros(6)),kp=33,kd=[20]*3+[2]*3,ki=0,
            vmax=.6,tau_max=np.full(6,.05),enable_hold_transfer=True,continuous_limit_guard=True,
            joint_lower=np.full(6,-3.14),joint_upper=np.zeros(6),friction_comp=True,
            residual_metric='reference_gated_joint_load',motion_friction=MotionFriction(FC))
        c.reset(q)
        for _ in range(400):c.step(q,q,.02,np.zeros(6))
        c.shaper.reset(q+.02,v=np.ones(6)*.2);first=c.step(np.zeros(6),q,.02,v)
        self.assertTrue(c.limit_guard_emergency)
        for _ in range(10):
            after=c.step(q,q,.02,v);self.assertLessEqual(abs(after.tau).max(),.050000001)
            np.testing.assert_array_equal(after.vel,np.zeros(6))

    def test_dynamic_zero_stop_and_unselected_axes_unchanged(self):
        f=MotionFriction(FC);old=np.ones(6)*.2
        for vel in (np.ones(6)*.2,np.zeros(6)):
            correction=f.correction(vel,AMAX,STATIC,old)
            np.testing.assert_array_equal(correction[~f.mask],0.)
            if not np.any(vel):np.testing.assert_allclose((old+correction)[f.mask],0.)

    def test_velocity_curve_is_bounded_and_rate_limited(self):
        f=MotionFriction(FC);v=np.zeros(6);prior=f.desired_dynamic(v,AMAX,STATIC)
        for x in np.linspace(-.6,.6,1001):
            v[:]=x;out=f.desired_dynamic(v,AMAX,STATIC)
            self.assertLessEqual(np.max(abs(out)),max(FC)*.8)
            self.assertTrue(np.all(out*v>=-1e-12))
            if x>-.6:self.assertTrue(np.all(abs(out-prior)<=f.rate*.0012/AMAX+1e-12))
            prior=out

    def test_opposing_friction_retires_before_actual_motion(self):
        f=MotionFriction(FC);bias=np.array([0.,-2.5,0,0,0,0]);v=np.array([0.,-.3,0,0,0,0])
        f.capture(bias,v,v);origin=bias.copy();load=bias-f.carried;enabled=np.array([False,True,False,False,False,False])
        before=bias.copy()
        for _ in range(30):bias=f.retire(bias,origin,np.ones(6),enabled,-v,AMAX,STATIC,.02,1.)
        self.assertGreater(bias[1],before[1]+1.)
        np.testing.assert_allclose(bias-f.carried,load,atol=1e-12)

    def test_stationary_reference_cannot_unload_carried_support(self):
        f=MotionFriction(FC);bias=np.array([0.,2.,0,0,0,0]);v=np.array([0.,.3,0,0,0,0]);f.capture(bias,v,v)
        for _ in range(500):
            new=f.retire(bias,bias,np.ones(6),np.zeros(6,dtype=bool),np.zeros(6),AMAX,STATIC,.02,1.)
            np.testing.assert_array_equal(new,bias)

    def test_same_direction_assist_is_not_double_counted(self):
        f=MotionFriction(FC);bias=np.array([0.,2.,0,0,0,0]);v=np.array([0.,.3,0,0,0,0]);f.capture(bias,v,v)
        origin=bias.copy();enabled=f.mask.copy();load=bias-f.carried
        for _ in range(100):
            bias=f.retire(bias,origin,np.ones(6),enabled,v,AMAX,STATIC,.02,1.)
            f.correction(v,AMAX,STATIC,np.zeros(6))
            self.assertLessEqual((f.carried+f.dynamic)[1],.8*FC[1]+1e-12)
            np.testing.assert_allclose(bias-f.carried,load,atol=1e-12)

    def test_release_resume_keeps_gravity_support_without_callbacks(self):
        c=controller(motion_friction=MotionFriction(FC),residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        c.seed_residual(Q,np.array([0.,1.,-.5,.1,0,0]));before=c.step(Q,Q,.02,np.zeros(6))
        for _ in range(10):
            c.enter_hold(Q);after=c.step(Q,Q,.02,np.zeros(6))
            np.testing.assert_allclose(drive(after,Q),drive(before,Q),atol=1e-10)
            np.testing.assert_array_equal(after.vel,np.zeros(6));c.resume_tracking(Q)

    def test_policy_stream_is_independent_of_xr_motion_flags(self):
        cs=[controller(motion_friction=MotionFriction(FC),residual_metric='reference_gated_joint_load') for _ in range(2)]
        for c in cs:c.reset(Q);ready(c)
        for i in range(150):
            cs[0].set_tracking_motion(True);cs[1].set_tracking_motion(False)
            outputs=[c.step(Q+.05,Q,.02,np.zeros(6)) for c in cs]
            np.testing.assert_array_equal(outputs[0].pos,outputs[1].pos)
            np.testing.assert_array_equal(outputs[0].tau,outputs[1].tau)


class ForceSlewTests(unittest.TestCase):
    def make(self):
        return MotionFriction(FC,rate_policy='force_slew_zero_velocity_reset',retire_static_share=True)

    def test_loader_requires_explicit_policy_and_preserves_hardware_gate(self):
        data=dict(schema='identified_load_friction_v2',load_feature='abs_nominal_urdf_gravity',
            coulomb_nm=FC.tolist(),load_coefficient=[0,.18,0,0,0,0],coverage=.8,
            rate_nm_s=12.,transfer_rate_nm_s=4.,eps_v=.02,validated_for_hardware=False,
            urdf_sha256=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'friction.json';path.write_text(json.dumps(data))
            old,_=load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
            self.assertEqual(old.rate_policy,'velocity_envelope')
            data['rate_policy']='force_slew_zero_velocity_reset';path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'not been validated'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH)
            new,_=load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
            self.assertEqual(new.rate_policy,data['rate_policy'])
            data['schema']='identified_motion_friction_v1';path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Legacy'):load_motion_friction(path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)

    def test_slow_constant_motion_can_reach_identified_budget_with_bounded_buildup(self):
        f=self.make();v=np.full(6,.05);previous=np.zeros(6)
        for _ in range(30):
            f.begin_frame(.02);now=f.advance_dynamic(v,AMAX,STATIC)
            self.assertTrue(np.all(abs(now)-abs(previous)<=12*.02+1e-12));previous=now
        expected=np.maximum(.8*FC-STATIC,0)*np.tanh(v/.02)
        np.testing.assert_allclose(now,expected,atol=1e-12)
        self.assertGreater(now[1],MotionFriction(FC).desired_dynamic(v,AMAX,STATIC)[1]*3)

    def test_repeated_render_does_not_advance_force_twice(self):
        f=self.make();v=np.ones(6)*.2;f.begin_frame(.02)
        first=f.advance_dynamic(v,AMAX,STATIC)
        for _ in range(20):
            np.testing.assert_array_equal(f.advance_dynamic(v,AMAX,STATIC),first)
            f.correction(v,AMAX,STATIC,np.zeros(6))
        self.assertAlmostEqual(first[1],.24)
        f.begin_frame(.02);self.assertAlmostEqual(f.advance_dynamic(v,AMAX,STATIC)[1],.48)

    def test_zero_velocity_and_reversal_never_leave_an_old_direction_tail(self):
        f=self.make();v=np.ones(6)*.2
        for _ in range(30):f.begin_frame(.02);f.advance_dynamic(v,AMAX,STATIC)
        # Same-frame stop must clear force, even after that frame's buildup.
        np.testing.assert_array_equal(f.advance_dynamic(np.zeros(6),AMAX,STATIC),np.zeros(6))
        f.begin_frame(.02);positive=f.advance_dynamic(v,AMAX,STATIC)
        f.begin_frame(.02);negative=f.advance_dynamic(-v,AMAX,STATIC)
        self.assertTrue(np.all(negative<=0));self.assertAlmostEqual(negative[1],-.24)
        self.assertGreater(positive[1],0.)

    def test_guard_taper_and_velocity_reduction_remove_assist_immediately(self):
        f=self.make();v=np.ones(6)*.2
        for _ in range(30):f.begin_frame(.02);f.advance_dynamic(v,AMAX,STATIC)
        lower=f.advance_dynamic(v*.001,AMAX,STATIC)
        self.assertLess(lower[1],.02)
        f.guard_scale[:]=0
        np.testing.assert_array_equal(f.advance_dynamic(v,AMAX,STATIC),np.zeros(6))

    def test_motion_requires_a_valid_frame_and_reset_discards_force_history(self):
        f=self.make()
        with self.assertRaises(RuntimeError):f.advance_dynamic(np.ones(6)*.2,AMAX,STATIC)
        with self.assertRaises(ValueError):f.begin_frame(float('nan'))
        f.begin_frame(.02);f.advance_dynamic(np.ones(6)*.2,AMAX,STATIC)
        f.reset();np.testing.assert_array_equal(f.slew_budget,np.zeros(6))
        np.testing.assert_array_equal(f.advance_dynamic(np.zeros(6),AMAX,STATIC),np.zeros(6))
        with self.assertRaises(ValueError):MotionFriction(FC,rate_policy='unknown')

    def test_retirement_uses_last_assembled_budget_without_spending_current_frame(self):
        f=self.make();v=np.ones(6)*.2;bias=np.zeros(6);bias[1]=1.5
        f.capture(bias,v,v);f.begin_frame(.02)
        f.retire(bias,bias,np.ones(6),f.mask,v,AMAX,STATIC,.02,1.)
        expected=1-STATIC[1]*np.tanh(abs(v[1])/.02)/f.origin[1]
        self.assertAlmostEqual(f.weights[1],expected)
        self.assertEqual(f.slew_budget[1],0.)
        f.correction(v,AMAX,STATIC,np.zeros(6))
        self.assertAlmostEqual(f.slew_budget[1],.24)

    def test_curve_queries_are_pure_and_do_not_spend_current_reference_buildup(self):
        f=self.make();v=np.ones(6)*.2;f.begin_frame(.02)
        for _ in range(20):f.desired_dynamic(v,AMAX,STATIC)
        np.testing.assert_array_equal(f.slew_budget,np.zeros(6))
        f.correction(v,AMAX,STATIC,np.zeros(6))
        self.assertAlmostEqual(f.slew_budget[1],.24)

    def test_controller_retires_support_after_current_reference_force_is_available(self):
        f=self.make();c=controller(motion_friction=f,residual_metric='reference_gated_joint_load')
        c.reset(Q);ready(c);seen=[];original=f.retire
        def observe(*args,**kwargs):
            seen.append(f.slew_budget.copy());return original(*args,**kwargs)
        with patch.object(f,'retire',side_effect=observe):c.step(Q+.1,Q,.02,np.zeros(6))
        self.assertEqual(len(seen),1);self.assertGreater(seen[0][1],0.)
        self.assertIsNone(c._pending_friction_retirement)

    def test_stop_keeps_support_but_removes_motion_assist_and_desired_velocity(self):
        c=controller(motion_friction=self.make(),residual_metric='reference_gated_joint_load');c.reset(Q);ready(c)
        for _ in range(30):before=c.step(Q+.1,Q,.02,np.zeros(6))
        dynamic=c.motion_friction.dynamic.copy()
        expected=drive(before,Q)-np.clip(before.kd,0,5)*before.vel-dynamic
        c.enter_hold(Q);after=c.hold_command(Q,.02,np.zeros(6),refresh=False)
        np.testing.assert_array_equal(after.vel,np.zeros(6))
        np.testing.assert_array_equal(c.motion_friction.dynamic,np.zeros(6))
        np.testing.assert_allclose(drive(after,Q),expected,atol=1e-10)

    def test_continuous_policy_commands_do_not_require_follow_callbacks(self):
        cs=[controller(motion_friction=self.make(),residual_metric='reference_gated_joint_load') for _ in range(2)]
        for c in cs:c.reset(Q);ready(c)
        for _ in range(100):
            cs[0].set_tracking_motion(True);cs[1].set_tracking_motion(False)
            commands=[c.step(Q+.08,Q,.02,np.zeros(6)) for c in cs]
            np.testing.assert_array_equal(commands[0].tau,commands[1].tau)


if __name__=='__main__':unittest.main(verbosity=2)
