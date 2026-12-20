#!/usr/bin/env python3
"""Offline profile fingerprints, preservation and launch selection checks."""
import contextlib,hashlib,io,json,sys,tarfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import launch_current_recording as launch
import start_recording as entry


class Tests(unittest.TestCase):
    def test_all_current_manifests_pass_source_and_external_checks(self):
        for p in [launch.MANIFEST,launch.RELEASE_FINISH_MANIFEST,
                  launch.TRACKING_RESPONSE_MANIFEST,launch.EXECUTION_RESPONSE_MANIFEST]:
            with self.subTest(profile=p):self.assertTrue(launch.load_verified_manifest(p)['source_sha256'])

    def test_three_preserved_modes_keep_exact_arguments_and_models(self):
        for p in [launch.LEGACY_CURRENT_MANIFEST,launch.RELEASE_FINISH_MANIFEST,launch.TRACKING_RESPONSE_MANIFEST]:
            d=launch.load_verified_manifest(p);parent=Path(d['parent_baseline']['path'])
            self.assertEqual(launch.sha256(parent),d['parent_baseline']['sha256'])
            original=json.loads(parent.read_text());self.assertEqual(d['entry_args'],original['entry_args'])
            self.assertEqual(d['record_notes'],original['record_notes'])

    def test_sealed_archive_contains_exact_pinned_sources(self):
        d=launch.load_verified_manifest(launch.EXECUTION_RESPONSE_MANIFEST)
        snapshot=d['snapshot'];self.assertEqual(launch.sha256(Path(snapshot['path'])),snapshot['sha256'])
        with tarfile.open(snapshot['path']) as archive:
            for name,digest in d['source_sha256'].items():
                self.assertEqual(hashlib.sha256(archive.extractfile(name).read()).hexdigest(),digest,name)

    def test_new_candidate_changes_only_explicit_friction_model_selection(self):
        old=launch.load_verified_manifest(launch.TRACKING_RESPONSE_MANIFEST)
        new=launch.load_verified_manifest(launch.EXECUTION_RESPONSE_MANIFEST)
        a=old['entry_args'];b=new['entry_args'];self.assertEqual(len(a),len(b))
        differences=[i for i in range(len(a)) if a[i]!=b[i]]
        self.assertEqual(differences,sorted([a.index('--friction-model')+1,a.index('--expected-friction-model-hash')+1]))
        model=Path(b[b.index('--friction-model')+1]);self.assertEqual(launch.sha256(model),b[b.index('--expected-friction-model-hash')+1])
        self.assertFalse(new['operator_accepted_handfeel']);self.assertFalse(json.loads(model.read_text())['validated_for_hardware'])
        self.assertIn('--supervised-model-validation',b)

    def test_dry_run_selects_candidate_without_hardware_imports(self):
        text=io.StringIO()
        with contextlib.redirect_stdout(text):self.assertEqual(launch.main(['--execution-response-test','--dry-run']),0)
        self.assertIn('test_20261110_execution_response',text.getvalue())
        self.assertNotIn('rebot_b601_teleop.hardware_controller',sys.modules)

    def test_reexec_preserves_explicit_candidate_flag_and_pinned_environment(self):
        class ReexecIntercept(Exception):pass
        with patch.object(launch,'controller_owners',return_value=[]),contextlib.redirect_stdout(io.StringIO()), \
             patch.object(launch.os,'execve',side_effect=ReexecIntercept) as execute:
            with self.assertRaises(ReexecIntercept):launch.main(['--execution-response-test'])
        python,args,env=execute.call_args.args
        self.assertIn('--execution-response-test',args);self.assertIn('--execute',args)
        self.assertTrue(env['MOTORBRIDGE_LIB']);self.assertIn('ruckig_0.19.4_accepted',env['PYTHONPATH'])

    def test_entry_forwards_candidate_and_dry_run(self):
        with patch.object(sys,'argv',['start_recording.py','--profile','execution_response','--dry-run']), \
             patch.object(launch,'main',return_value=0) as call:
            self.assertEqual(entry.main(),0)
        self.assertIn('--execution-response-test',call.call_args.args[0]);self.assertIn('--dry-run',call.call_args.args[0])

    def test_historical_compatibility_retains_all_arguments(self):
        for path in entry.PROFILES.values():
            profile=json.loads(path.read_text());self.assertEqual(entry.check_profile(profile),[])
            parent=json.loads(Path(profile['runtime_source_parent']['path']).read_text())
            self.assertEqual(profile['launch_args'],parent['launch_args'])


if __name__=='__main__':unittest.main(verbosity=2)
