#!/usr/bin/env python3
"""Local-trial configuration/force-continuity/guard tests on fake devices."""
import io,itertools,json,tempfile,unittest,hashlib
from pathlib import Path
import sys
import numpy as np
import pinocchio as pin
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_joint_probe_owner import make_owner,tick,ready
from check_joint_identification import Q
from rebot_b601_teleop.j3_local_trial import configure_trial,J3LocalTrialOwner
from rebot_b601_teleop.motion_friction import MotionFriction
from rebot_b601_teleop.joint_probe_owner import csv_header
from rebot_b601_teleop import config as C


def fixture(path):
    # Synthetic metadata only; never used to qualify or configure real hardware.
    best=dict(inertia_scale=1.,static_force_nm=2.6,velocity_weakening_width_rad_s=.06)
    report=dict(baseline_reproduction_gate_passed=True,selected_on_slow_training_only=best,
        kinetic_friction_nm=1.8,effective_local_load_offset_nm=-.4)
    cases=[]
    for delay,mi,ds,dg,vw in itertools.product((0,1),(.7,1.3),(-.15,.15),(-.25,.25),(.7,1.3)):
        cases.append(dict(candidate=True,resolved_local_support=True,coverage=.85,additional_damping=0.,
            actual_peak_speed_rad_s=.1,maximum_reference_error_deg=1.,guard_rows=0,
            initial_same_pose_support_transfer_error_nm=0.,feedback_delay_ticks=delay,inertia_scale=mi,
            static_force_nm=2.6+ds,plant_load_offset_delta_nm=dg,velocity_weakening_width_rad_s=.06*vw))
    stress={**report,'uncertainty_stress':True,'candidate_within_existing_probe_guards':True,
        'maximum_initial_support_transfer_error_nm':0.,'candidate_comparisons':cases+[cases[0],cases[-1]]}
    for name,data in [('local_plant_candidate_comparison.json',report),('resolved_support_candidate_comparison.json',report),('resolved_support_stress_comparison.json',stress)]:
        (path/name).write_text(json.dumps(data))
    (path/'kinetic_support_stress_comparison.json').write_text(json.dumps({**stress,'kinetic_only_candidate':True}))
    damp_cases=[{**case,'additional_damping':gain} for gain in (2.,5.) for case in stress['candidate_comparisons']]
    (path/'damping_support_stress_comparison.json').write_text(json.dumps({**stress,'kinetic_only_candidate':True,
        'damping_gain_trial':True,'candidate_comparisons':damp_cases}))
    np.savez(path/'probe_arrays.npz',q=np.array([Q]))
    (path/'breakaway_analysis.json').write_text(json.dumps({'nominal_urdf_sha256':hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest()}))


def owner(path,profile='J3_C085'):
    old,t,d,w,g=make_owner();c=old.c;c.reset(Q)
    c.gravity_support.model.model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
    c.motion_friction=MotionFriction([0.,2.39,1.74,0.,0.,0.],coverage=.6)
    if profile.endswith(('D2','D5')):
        c.velocity_feedback=SimpleNamespace(fault=None,reset=lambda:None,prepare=lambda *args:None,
            torque=lambda v:np.zeros(6),describe=lambda:{})
    configure_trial(c,path,initial_profile=profile)
    o=J3LocalTrialOwner(d,c,w,g,old.settings,dispatch=old.dispatch,clock_ns=t)
    return o,t,d,w,g


def complete(o,t):
    o.request('START')
    for _ in range(5000):
        tick(o,t)
        if o.phase in ('complete_hold','fault_hold'):break
    if o.phase!='complete_hold':raise AssertionError((o.phase,o.reason))
    tick(o,t,110)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name);fixture(self.path)
    def tearDown(self):self.temp.cleanup()

    def test_first_J3_block_and_J2_transition_keep_one_enable_and_no_unload(self):
        o,t,d,w,g=owner(self.path);ready(o,t);complete(o,t)
        self.assertEqual(len(o.probe.legs),8);self.assertEqual({leg.joint for leg in o.probe.legs},{2})
        before=o.command;bias=o.c.hold_bias.copy()
        o.request('PROFILE_J2_BASELINE');tick(o,t)
        self.assertEqual(o.profile,'J2_BASELINE');self.assertEqual(o.phase,'complete_hold')
        tick(o,t)
        for key in ('pos','vel','tau','kp','kd'):np.testing.assert_allclose(getattr(o.command,key),getattr(before,key),atol=1e-9)
        np.testing.assert_allclose(o.c.hold_bias,bias,atol=1e-9)
        o.request('RECHECK');tick(o,t,2);self.assertEqual(o.phase,'awaiting_start')
        o.request('START');tick(o,t,3)
        self.assertEqual({leg.joint for leg in o.probe.legs},{1});self.assertEqual(d.enables,1);self.assertEqual(d.closes,0)
        names=csv_header(o.extra_csv_columns).strip().split(',')
        self.assertTrue(all(len(row)==len(names) for row in w.rows))
        self.assertEqual(dict(zip(names,w.rows[-1]))['experiment_profile'],'J2_BASELINE')

    def test_profile_change_during_motion_is_refused(self):
        o,t,d,w,g=owner(self.path);ready(o,t);o.request('START');tick(o,t,220)
        o.request('PROFILE_J2_BASELINE');tick(o,t)
        self.assertEqual(o.profile,'J3_C085');self.assertIn('rejected',o.profile_events[-1]);self.assertEqual(d.closes,0)

    def test_measured_speed_fault_cannot_be_cleared_by_profile_change(self):
        o,t,d,w,g=owner(self.path);ready(o,t);o.fault('measured_speed');tick(o,t,110)
        o.request('PROFILE_J2_BASELINE');o.request('RECHECK');tick(o,t,3)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(o.profile,'J3_C085');self.assertEqual(d.closes,0)

    def test_unexplained_support_outside_calibration_bound_stops_before_motion(self):
        o,t,d,w,g=owner(self.path);ready(o,t)
        bias=o.c.hold_bias.copy();bias[2]=2.;o.c.seed_residual(o.frame.position[:6],bias);tick(o,t,3)
        o.request('START');tick(o,t,3)
        self.assertEqual(o.phase,'fault_hold');self.assertEqual(o.reason,'local_residual_outside_calibrated_static_bound')
        np.testing.assert_array_equal(o.command.vel,np.zeros(6));self.assertEqual(d.closes,0)

    def test_uncertainty_self_report_cannot_hide_a_failed_case(self):
        path=self.path/'resolved_support_stress_comparison.json';r=json.loads(path.read_text())
        r['candidate_comparisons'][0]['actual_peak_speed_rad_s']=.3;path.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError,'stress case'):owner(self.path)

    def test_missing_uncertainty_corner_is_rejected(self):
        path=self.path/'resolved_support_stress_comparison.json';r=json.loads(path.read_text())
        r['candidate_comparisons']=[r['candidate_comparisons'][0]]*34;path.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError,'required corner'):owner(self.path)

    def test_kinetic_profile_has_no_measured_speed_static_boost_and_records_identity(self):
        o,t,d,w,g=owner(self.path,'J3_KINETIC');ready(o,t)
        self.assertIs(type(o.c.motion_friction),MotionFriction)
        self.assertEqual(o.profile,'J3_KINETIC');self.assertEqual(o.c.motion_friction.rate_policy,'force_slew_zero_velocity_reset')
        o.request('START');tick(o,t,3)
        self.assertEqual({leg.joint for leg in o.probe.legs},{2})
        self.assertEqual(o.snapshot['experiment_profile'],'J3_KINETIC');self.assertEqual(d.closes,0)

    def test_extra_damping_is_offline_only_until_physical_reproduction_passes(self):
        o,t,d,w,g=owner(self.path,'J3_KINETIC_D2')
        self.assertEqual(o.c.velocity_feedback.gain,2.)
        self.assertFalse(o.trial['metadata']['live_trial_allowed'])

    def test_reviewed_damping_change_preserves_same_pose_support(self):
        o,t,d,w,g=owner(self.path,'J3_KINETIC_D2');ready(o,t);complete(o,t)
        feedback=o.c.velocity_feedback;feedback.measured_velocity[1:3]=-.00244
        old=o.c.hold_bias+feedback.torque(np.zeros(6))
        o._select_profile('J3_KINETIC_D5')
        new=o.c.hold_bias+feedback.torque(np.zeros(6))
        np.testing.assert_allclose(old,new,atol=1e-12);self.assertEqual(feedback.gain,5.)
        self.assertEqual(d.closes,0);self.assertEqual(d.enables,1)


if __name__=='__main__':unittest.main(verbosity=2)
