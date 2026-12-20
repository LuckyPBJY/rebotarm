#!/usr/bin/env python3
"""Offline acceptance freeze: actual-run equivalence and default selection."""
import contextlib,hashlib,io,json,sys,tarfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import launch_current_recording as launch
import start_recording as entry

class Tests(unittest.TestCase):
    def test_default_is_accepted_run_with_identical_control_arguments(self):
        d=launch.load_verified_manifest();self.assertEqual(d['name'],'accepted_20261111_pico_formal')
        self.assertTrue(d['operator_accepted_handfeel']);self.assertFalse(d['formal_fault_repair_validated'])
        proof=d['operator_acceptance'];run=json.loads(Path(proof['reference_launch_manifest']).read_text())
        self.assertEqual(launch.sha256(Path(proof['reference_launch_manifest'])),proof['reference_launch_manifest_sha256'])
        self.assertEqual(launch.sha256(Path(run['baseline'])),run['baseline_sha256'])
        a=list(run['entry_args']);b=list(d['entry_args']);self.assertEqual(b.pop(),'--a-return-to-zero')
        for flag in ['--telemetry-path','--task-text','--record-notes']:
            a[a.index(flag)+1]=b[b.index(flag)+1]='<runtime>'
        for flag in ['--load-model','--friction-model']:
            original=Path(a[a.index(flag)+1]);frozen=Path(b[b.index(flag)+1])
            self.assertEqual(original.read_bytes(),frozen.read_bytes())
            a[a.index(flag)+1]=b[b.index(flag)+1]='<identical archived model>'
        self.assertEqual(a,b)
        for flag in ['--finish-action-on-release','--tracking-response','--coordinated-execution']:
            self.assertIn(flag,d['entry_args'])

    def test_default_and_explicit_v5_dry_run_never_import_hardware(self):
        for flags in [[],['--coordinated-execution-test']]:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(launch.main([*flags,'--dry-run']),0)
            self.assertIn('accepted_20261111_pico_formal',out.getvalue())
        self.assertNotIn('rebot_b601_teleop.hardware_controller',sys.modules)
        with patch.object(sys,'argv',['start_recording.py','--dry-run']),patch.object(launch,'main',return_value=0) as call:
            self.assertEqual(entry.main(),0)
        self.assertEqual(call.call_args.args[0],['--task-text','demonstration with current real-arm TCP settings','--dry-run'])

    def test_rollback_remains_explicit_and_survives_child_reexec(self):
        old=launch.load_verified_manifest(launch.LEGACY_CURRENT_MANIFEST)
        self.assertNotIn('--finish-action-on-release',old['entry_args'])
        class Intercept(Exception):pass
        with patch.object(launch,'controller_owners',return_value=[]),contextlib.redirect_stdout(io.StringIO()),patch.object(launch.os,'execve',side_effect=Intercept) as call:
            with self.assertRaises(Intercept):launch.main(['--legacy-current'])
        self.assertIn('--legacy-current',call.call_args.args[1]);self.assertIn('--execute',call.call_args.args[1])
        with patch.object(sys,'argv',['start_recording.py','--profile','legacy_current','--dry-run']),patch.object(launch,'main',return_value=0) as call:
            self.assertEqual(entry.main(),0)
        self.assertIn('--legacy-current',call.call_args.args[0])

    def test_effective_parameter_index_matches_profile(self):
        d=launch.load_verified_manifest();p=json.loads((launch.MANIFEST.parent/'parameters.json').read_text())
        self.assertEqual(p['arm']['kp'],[33.]*6)
        self.assertEqual(p['arm']['amax_rad_s2'],[2.,2.,2.,1.25,1.25,1.25])
        self.assertEqual(p['arm']['vmax_rad_s'],[.7,.7,.7,.6,.6,.6])
        self.assertEqual(p['reference']['target_filter_tau_s'],[.02,.2])
        self.assertEqual(p['reference']['velocity_source'],'endpoint')
        self.assertEqual(p['recording']['trigger_camera'],'412622270826')
        self.assertEqual(p['recording']['h5_datasets'],['t_mono_ns','obs/joints/qpos','obs/joints/qvel','obs/joints/qtau','obs/eef','action/joints/qpos','action/eef','obs/images/base_camera','obs/images/wrist_camera'])
        self.assertEqual(d['recording_policy']['image_timing'],'t_mono_ns is the wrist D405 frame time in host-monotonic nanoseconds.')

    def test_model_tampering_is_rejected_and_archive_is_exact(self):
        d=launch.load_verified_manifest();model=launch.MANIFEST.parent/'models/execution_friction.json'
        original=launch.sha256
        with patch.object(launch,'sha256',side_effect=lambda p:'0'*64 if Path(p)==model else original(p)):
            with self.assertRaisesRegex(ValueError,'changed or missing'):launch.load_verified_manifest()
        with tarfile.open(d['snapshot']['path']) as f:
            for name,digest in d['source_sha256'].items():
                self.assertEqual(hashlib.sha256(f.extractfile(name).read()).hexdigest(),digest,name)

if __name__=='__main__':unittest.main(verbosity=2)
