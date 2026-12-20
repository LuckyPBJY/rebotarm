#!/usr/bin/env python3
"""Verify offline replay uses recorded runtime settings. Never opens devices."""
import argparse,copy,json,subprocess,sys,tempfile,unittest
from pathlib import Path
import h5py,numpy as np
ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--deps-dir',type=Path,required=True)
ap.add_argument('--episode',type=Path)
ap.add_argument('--analysis-dir',type=Path)
ap.add_argument('--event',type=float,default=54.1177)
args,remaining=ap.parse_known_args();sys.path.insert(0,str(args.deps_dir.resolve()))
PACKAGE=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from check_identified_tracking import recorded_ik_settings,recorded_joint_controller,initial_unknown_load
from audit_pose_error_ik import build
from rebot_b601_teleop import config as C
EP=args.episode or PACKAGE.parents[1]/'datasets/session_20261108_173736/ep_0001.h5'
AN=args.analysis_dir or PACKAGE/'logs/session_20261108_173736_ep0001_quality'
MODELS=PACKAGE/'logs/session_20261108_173736_ep0001_quality/load_dependent_fit'


def metadata():
    with h5py.File(EP) as f:return json.loads(f.attrs['controller_live']),json.loads(f.attrs['controller'])


class ContractTests(unittest.TestCase):
    def test_single_axis_integral_experiment_is_explicit_and_leaves_other_axes_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,str(PACKAGE/'scripts/check_identified_tracking.py'),
                '--episode',str(EP),'--analysis-dir',str(AN),'--output',tmp,
                '--deps-dir',str(args.deps_dir.resolve()),'--friction-model',
                str(MODELS/'friction_candidate.json'),
                '--events',str(args.event),'--window-s','.06','--modes','load_friction_v5',
                '--input-contract','recorded_joint_targets','--integral-gain','20','--integral-joints','2'],
                check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            report=json.loads((Path(tmp)/'closed_loop_report.json').read_text())
            self.assertFalse(report['recorded_control_settings_used'])
            self.assertEqual(report['control_overrides'],{'integral_axes':[2],'integral_gain':20.})
            for case in report['results']:
                np.testing.assert_array_equal(case['effective_integral_gain'],[0.,20.,0.,0.,0.,0.])
                np.testing.assert_array_equal(np.asarray(case['maximum_integral_nm'])[[0,2,3,4,5]],np.zeros(5))

    def test_integral_axis_selection_requires_a_gain_and_distinct_axes(self):
        for extra in (['--integral-joints','2'],['--integral-gain','20','--integral-joints','2','2']):
            with tempfile.TemporaryDirectory() as tmp:
                result=subprocess.run([sys.executable,str(PACKAGE/'scripts/check_identified_tracking.py'),
                    '--episode',str(EP),'--analysis-dir',str(AN),'--output',tmp,
                    '--deps-dir',str(args.deps_dir.resolve()),'--friction-model',
                    str(MODELS/'friction_candidate.json'),*extra],
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                self.assertNotEqual(result.returncode,0)
                self.assertIn(b'requires --integral-gain and distinct axes',result.stderr)
                self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_conditional_load_is_explicit_and_never_relabels_spring_error_as_identified_load(self):
        mismatch=np.array([.34,.18,.93,.69940579,.12,.01])
        fc=np.array([1.,.56,1.74,.25,.2,.15])
        expected=mismatch-np.clip(mismatch,-.8*fc*1.4,.8*fc*1.4)
        np.testing.assert_array_equal(initial_unknown_load(mismatch,fc,1.4,'support_equilibrium'),expected)
        self.assertAlmostEqual(expected[3],.41940579)
        np.testing.assert_array_equal(initial_unknown_load(mismatch,fc,1.4,'zero'),np.zeros(6))
        for policy in ('invalid',):
            with self.assertRaises(ValueError):initial_unknown_load(mismatch,fc,1.4,policy)
        for values in (np.full(6,np.nan),np.zeros(5)):
            with self.assertRaises(ValueError):initial_unknown_load(values,fc,1.4,'zero')

    def test_matched_joint_input_and_zero_load_contract_uses_no_ik_or_runtime_gain_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,str(PACKAGE/'scripts/check_identified_tracking.py'),
                '--episode',str(EP),'--analysis-dir',str(AN),'--output',tmp,
                '--deps-dir',str(args.deps_dir.resolve()),'--friction-model',
                str(MODELS/'friction_candidate.json'),
                '--events',str(args.event),'--window-s','.06','--modes','load_friction_v5',
                '--input-contract','recorded_joint_targets','--unknown-load','zero'],
                check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            report=json.loads((Path(tmp)/'closed_loop_report.json').read_text())
            self.assertEqual(report['input_contract'],'recorded_joint_targets')
            self.assertFalse(report['ik_solver_used']);self.assertFalse(report['recorded_ik_settings_used'])
            self.assertTrue(report['recorded_control_settings_used']);self.assertEqual(report['control_overrides'],{})
            self.assertEqual(report['initialization']['constant_unknown_load'],'zero')
            self.assertFalse(report['initialization']['load_identified_from_data'])
            for case in report['results']:
                np.testing.assert_array_equal(case['constant_unknown_load_nm'],np.zeros(6))
                self.assertEqual(case['unknown_load_policy'],'zero')
                self.assertIn('action_error_active_mm_p50_p95_max',case)

    def test_default_ik_exactly_matches_recorded_runtime_including_secondary_task(self):
        live,_=metadata();effective,overrides=recorded_ik_settings(live)
        self.assertEqual(overrides,{})
        self.assertEqual(effective,{'regularization':.001,'near_regularization':.001,'error_scale':.02,
                                   'secondary_weight':.03,'secondary_error_scale':.05})
        r,s,t,idx=build(effective['regularization'],scaled_manipulability=effective['secondary_error_scale'],
            near_regularization=effective['near_regularization'],error_scale=effective['error_scale'],
            secondary_weight=effective['secondary_weight'])
        for key,value in effective.items():self.assertEqual(getattr(s,key),value)
        self.assertEqual(len(s.secondary_tasks),1)

    def test_explicit_experiment_is_labelled_and_never_mutates_recorded_settings(self):
        live,_=metadata();before=copy.deepcopy(live)
        selected,changes=recorded_ik_settings(live,regularization=.02,secondary_weight=0.)
        self.assertEqual(changes,{'regularization':.02,'near_regularization':.02,'secondary_weight':0.})
        self.assertEqual(selected['secondary_error_scale'],.05);self.assertEqual(before,live)

    def test_missing_or_invalid_recorded_ik_is_rejected(self):
        live,_=metadata();del live['pose_error_ik']['regularization']
        with self.assertRaises(KeyError):recorded_ik_settings(live)
        live,_=metadata()
        for name,value in [('regularization',0.),('secondary_weight',-1.),('secondary_error_scale',float('nan'))]:
            broken=copy.deepcopy(live);broken['pose_error_ik'][name]=value
            with self.assertRaises(ValueError):recorded_ik_settings(broken)

    def test_joint_law_uses_recorded_gains_limits_and_static_friction_settings(self):
        live,info=metadata();c=recorded_joint_controller(live,info,C.ARM_LOWER,C.ARM_UPPER)
        for name in ('kp','kd','ki','tau_max','friction_fc'):
            np.testing.assert_array_equal(getattr(c,name),live[name])
        for name in ('vmax','amax','jmax','omega'):
            np.testing.assert_array_equal(getattr(c.shaper,name),live['shaper_'+name])
        self.assertEqual(c.friction_eps_e,info['friction_ff']['eps_e_rad'])
        self.assertEqual(c.friction_eps_v,info['friction_ff']['eps_v_rad_s'])
        self.assertEqual(c.rest_delay,info['integral_rest_gate']['delay_s'])
        self.assertEqual(c.hold_release_rate,live['hold_release_rate_nm_s'])
        live['kp']=[29.]*6;live['shaper_vmax']=[.4]*6
        c=recorded_joint_controller(live,info,C.ARM_LOWER,C.ARM_UPPER)
        np.testing.assert_array_equal(c.kp,[29.]*6);np.testing.assert_array_equal(c.shaper.vmax,[.4]*6)

    def test_cli_default_reads_actual_metadata_and_reports_its_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,str(PACKAGE/'scripts/check_identified_tracking.py'),
                '--episode',str(EP),'--analysis-dir',str(AN),'--output',tmp,
                '--deps-dir',str(args.deps_dir.resolve()),'--friction-model',
                str(MODELS/'friction_candidate.json'),
                '--events',str(args.event),'--window-s','.06','--modes','load_friction_v5'],
                check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            report=json.loads((Path(tmp)/'closed_loop_report.json').read_text())
            self.assertTrue(report['recorded_ik_settings_used']);self.assertEqual(report['ik_overrides'],{})
            self.assertTrue(report['recorded_control_settings_used'])
            self.assertEqual(report['pose_regularization'],.001)
            self.assertEqual(report['effective_ik']['secondary_weight'],.03)
            self.assertEqual(report['scaled_manipulability_error_scale'],.05)
            self.assertEqual(report['ee_frame'],'gripper_tcp')
            self.assertIn('scripts/audit_pose_error_ik.py',report['source_sha256'])
            for name in ('continuous_limit_guard.py','joint_controller.py','continuous_load_support.py'):
                relative='rebot_b601_teleop/'+name
                self.assertIn(relative,report['source_sha256'])
                self.assertEqual((Path(tmp)/'source_snapshot'/relative).read_bytes(),(PACKAGE/relative).read_bytes())
            self.assertEqual(report['initialization']['velocity'],'zero_assumed_equilibrium')
            self.assertFalse(report['initialization']['observed_velocity_used'])

    def test_supervised_dry_run_labels_force_policy_consistently_without_hardware_acceptance(self):
        result=subprocess.run([sys.executable,str(PACKAGE/'scripts/start_synchronized_test.py'),
            '--deps-dir',str(args.deps_dir.resolve()),'--dry-run','--base-camera-only',
            '--progress-candidate','--load-model',str(PACKAGE/'logs/load_support_root_audit/nominal_candidate.json'),
            '--friction-model',str(MODELS/'friction_candidate_force_slew_trial.json')],
            check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        manifest,_=json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(manifest['continuous_load_support']['progress_version'],6)
        self.assertEqual(manifest['identified_friction']['rate_policy'],'force_slew_zero_velocity_reset')
        self.assertFalse(manifest['identified_friction']['hardware_validated'])
        self.assertFalse(manifest['live_launch_allowed'])
        self.assertIn('current-frame budget',result.stdout)

    def test_ordered_feedback_dry_run_pins_isolated_library_without_claiming_hardware_acceptance(self):
        library=PACKAGE/'vendor/motorbridge_v0.5.6/candidate/libmotor_abi.so'
        if not library.exists():self.skipTest('isolated native candidate not built')
        result=subprocess.run([sys.executable,str(PACKAGE/'scripts/start_synchronized_test.py'),
            '--deps-dir',str(args.deps_dir.resolve()),'--dry-run','--base-camera-only',
            '--load-model',str(PACKAGE/'logs/load_support_root_audit/nominal_candidate.json'),
            '--feedback-batch','--feedback-sdk-library',str(library)],
            check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        manifest,_=json.JSONDecoder().raw_decode(result.stdout);info=manifest['feedback_acquisition']
        self.assertEqual(info['protocol'],'damiao_feedback_batch_v1')
        self.assertFalse(info['hardware_validated']);self.assertFalse(manifest['live_launch_allowed'])
        self.assertEqual(info['timeout_s'],.004);self.assertEqual(info['maximum_decoder_skew_s'],.002)
        self.assertIn('MOTORBRIDGE_LIB='+str(library.resolve()),result.stdout)
        self.assertIn('--feedback-sdk-hash '+info['library_sha256'],result.stdout)


if __name__=='__main__':unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
