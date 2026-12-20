#!/usr/bin/env python3
"""Offline J3 friction integration checks; never constructs a device."""
import hashlib,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from rebot_b601_teleop.execution_friction import ExecutionFriction
from rebot_b601_teleop.motion_friction import MotionFriction,load_motion_friction
from rebot_b601_teleop import config as C
from check_motion_friction import FC,AMAX,STATIC
from check_continuous_load_support import controller,ready,Q,drive


def candidate(**kw):
    return ExecutionFriction(FC,coverage=.6,rate=12.,rate_policy='execution_mixed',**kw)


class Tests(unittest.TestCase):
    def test_j2_legacy_law_is_exact_through_captures_guards_and_reversals(self):
        rng=np.random.default_rng(774);old=MotionFriction(FC,coverage=.6);new=candidate()
        biases=[np.array([0.,1.,-1.,0,0,0]) for _ in range(2)]
        for i in range(700):
            v=rng.uniform(-.5,.5,6) if i%47 else np.zeros(6)
            measured=rng.uniform(-.3,.3,6);dt=rng.uniform(.014,.027)
            lower=rng.uniform(0.,.7,6);upper=np.zeros(6)
            outputs=[]
            for n,f in enumerate([old,new]):
                f.begin_frame(dt);f.observe_velocity(measured);f.set_guard_weights(lower,upper)
                f.set_static_friction(rng.uniform(-.3,.3,6))
                if i%59==0:f.capture(biases[n],v,measured)
                biases[n]=f.retire(biases[n],np.ones(6),np.ones(6)*.8,f.mask,v,AMAX,STATIC,dt,1.)
                outputs.append(f.correction(v,AMAX,STATIC,np.ones(6)*.2))
            for name in ['carried','origin','weights','dynamic']:
                self.assertEqual(getattr(old,name)[1],getattr(new,name)[1],name)
            self.assertEqual(outputs[0][1],outputs[1][1]);self.assertEqual(biases[0][1],biases[1][1])

    def test_actual_static_term_replaced_once_with_carried_assist(self):
        for s in [-.375,0.,.375]:
            for carried in [0.,.5,1.5]:
                f=candidate(breakaway_extra=0.);v=np.ones(6)*.3
                f.carried[2]=carried;static=np.zeros(6);static[2]=s;f.set_static_friction(static)
                for _ in range(50):f.begin_frame(.02);delta=f.correction(v,AMAX,STATIC,np.zeros(6))
                total=static[2]+f.carried[2]+delta[2]
                self.assertAlmostEqual(total,f.total_budget[2],places=6)
                self.assertLessEqual(total,.9*FC[2]+1e-9)

    def test_force_buildup_uses_one_budget_per_frame_and_zero_clears(self):
        f=candidate();v=np.ones(6)*.3;prior=0.
        for _ in range(60):
            f.begin_frame(.02);a=f.advance_dynamic(v,AMAX,STATIC)
            b=f.advance_dynamic(v,AMAX,STATIC)
            np.testing.assert_array_equal(a,b);self.assertLessEqual(a[2]-prior,.1600000001);prior=a[2]
        f.begin_frame(.02);reverse=f.advance_dynamic(-v,AMAX,STATIC)
        self.assertGreaterEqual(reverse[2],-.1600000001)
        f.set_static_friction(STATIC)
        np.testing.assert_array_equal(f.correction(np.zeros(6),AMAX,STATIC,np.zeros(6)),np.zeros(6))
        self.assertEqual(f.slew_budget[2],0.)

    def test_boost_uses_tracking_deficit_and_fades_after_motion(self):
        f=candidate();v=np.ones(6)*.3
        f.observe_velocity(np.zeros(6));f.desired_dynamic(v,AMAX,STATIC);stalled=f.breakaway[2]
        f.observe_velocity(v);f.desired_dynamic(v,AMAX,STATIC);self.assertEqual(f.breakaway[2],0.)
        f.observe_velocity(v*.5);f.desired_dynamic(v,AMAX,STATIC)
        self.assertLess(f.breakaway[2],stalled*.001);self.assertLessEqual(stalled,.4)

    def test_velocity_match_restores_legacy_force_without_permanent_overcompensation(self):
        f=candidate();old=MotionFriction(FC,coverage=.6);v=np.ones(6)*.3
        for s in [-.375,0.,.375]:
            static=np.zeros(6);static[2]=s;f.set_static_friction(static);f.observe_velocity(v)
            for _ in range(50):f.begin_frame(.02);delta=f.correction(v,AMAX,STATIC,np.zeros(6))
            self.assertAlmostEqual(delta[2],old.correction(v,AMAX,STATIC,np.zeros(6))[2],places=12)

    def test_directional_guard_preserves_outward_and_stationary_precaution(self):
        f=candidate();lower=np.zeros(6);upper=np.zeros(6);upper[1:3]=1.
        f.set_guard_weights(lower,upper)
        for v in [np.zeros(6),np.ones(6)*.2,np.array([0,0,-.2,0,0,0])]:
            f.desired_dynamic(v,AMAX,STATIC);self.assertEqual(f.guard_scale[2],0.)
        f.desired_dynamic(np.ones(6)*-.2,AMAX,STATIC)
        self.assertGreater(f.guard_scale[2],.9999);self.assertEqual(f.guard_scale[1],0.)

    def test_stationary_support_and_explicit_stop_still_hold(self):
        c=controller(motion_friction=candidate(),residual_metric='reference_gated_joint_load')
        c.reset(Q);ready(c);c.seed_residual(Q,np.array([0.,1.,-.5,.1,0,0]))
        for _ in range(60):before=c.step(Q+.08,Q,.02,np.zeros(6))
        c.enter_hold(Q);after=c.step(Q+.08,Q,.02,np.zeros(6))
        np.testing.assert_array_equal(after.vel,np.zeros(6));self.assertGreater(max(abs(after.tau)),1.)
        held=drive(after,Q)
        for _ in range(50):
            after=c.step(Q+.08,Q,.02,np.zeros(6));np.testing.assert_allclose(drive(after,Q),held,atol=1e-9)
        self.assertEqual(c.motion_friction.slew_budget[2],0.)

    def test_loader_requires_explicit_unvalidated_permission_hash_and_schema(self):
        data=dict(schema='identified_execution_friction_v3',rate_policy='execution_mixed',
            coulomb_nm=FC.tolist(),coverage=.6,rate_nm_s=12.,transfer_rate_nm_s=4.,eps_v=.02,
            execution_axes=[False,False,True,False,False,False],execution_coverage=.9,
            execution_rate_nm_s=8.,breakaway_extra_nm=.4,breakaway_velocity_rad_s=.05,
            velocity_error_scale_rad_s=.08,directional_guard=True,validated_for_hardware=False,
            urdf_sha256=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'model.json';p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'not been validated'):load_motion_friction(p,C.DEFAULT_REAL_URDF_PATH)
            f,_=load_motion_friction(p,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
            self.assertIsInstance(f,ExecutionFriction)
            with self.assertRaisesRegex(ValueError,'changed after'):load_motion_friction(p,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True,expected_hash='bad')
            data['schema']='identified_motion_friction_v1';p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'schema'):load_motion_friction(p,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)


if __name__=='__main__':unittest.main(verbosity=2)
