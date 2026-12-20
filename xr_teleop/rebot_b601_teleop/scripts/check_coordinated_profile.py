#!/usr/bin/env python3
"""Stdlib-only coordinated profile and child-selection checks; no devices."""
import contextlib,io,json,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import launch_current_recording as launch
import start_recording as entry

class Tests(unittest.TestCase):
    def test_four_previous_profiles_preserve_all_control_arguments(self):
        for path in [launch.LEGACY_CURRENT_MANIFEST,launch.RELEASE_FINISH_MANIFEST,launch.TRACKING_RESPONSE_MANIFEST,launch.EXECUTION_RESPONSE_MANIFEST]:
            new=launch.load_verified_manifest(path);parent=Path(new['parent_baseline']['path'])
            self.assertEqual(launch.sha256(parent),new['parent_baseline']['sha256'])
            old=json.loads(parent.read_text());self.assertEqual(new['entry_args'],old['entry_args'])
            self.assertEqual(new['record_notes'],old['record_notes'])

    def test_candidate_changes_only_model_and_explicit_coordination_selection(self):
        old=launch.load_verified_manifest(launch.EXECUTION_RESPONSE_MANIFEST)
        new=launch.load_verified_manifest(launch.COORDINATED_EXECUTION_MANIFEST)
        a=list(old['entry_args']);b=list(new['entry_args']);self.assertEqual(b.pop(),'--a-return-to-zero');self.assertEqual(b[-1],'--coordinated-execution')
        for flag in ['--task-text','--telemetry-path','--record-notes']:
            a[a.index(flag)+1]=b[b.index(flag)+1]='<runtime>'
        differences=[i for i in range(len(a)) if a[i]!=b[i]]
        self.assertEqual(differences,sorted([a.index('--load-model')+1,a.index('--friction-model')+1,a.index('--expected-friction-model-hash')+1]))
        model=Path(b[b.index('--friction-model')+1]);self.assertEqual(launch.sha256(model),b[b.index('--expected-friction-model-hash')+1])
        self.assertEqual(json.loads(model.read_text())['schema'],'identified_execution_friction_v5')
        self.assertEqual(new['execution_response']['model'],str(model))
        self.assertEqual(new['execution_response']['sha256'],launch.sha256(model))
        self.assertNotIn('unchanged_j2',new['execution_response'])
        self.assertTrue(new['operator_accepted_handfeel']);self.assertFalse(new['formal_fault_repair_validated'])

    def test_dry_run_and_entry_selection(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(launch.main(['--coordinated-execution-test','--dry-run']),0)
        self.assertIn('accepted_20261111_pico_formal',output.getvalue())
        with patch.object(sys,'argv',['start_recording.py','--profile','coordinated_execution','--dry-run']),patch.object(launch,'main',return_value=0) as call:
            self.assertEqual(entry.main(),0)
        self.assertIn('--coordinated-execution-test',call.call_args.args[0]);self.assertIn('--dry-run',call.call_args.args[0])

    def test_child_reexec_keeps_selection_and_never_reaches_hardware(self):
        class Intercept(Exception):pass
        with patch.object(launch,'controller_owners',return_value=[]),contextlib.redirect_stdout(io.StringIO()),patch.object(launch.os,'execve',side_effect=Intercept) as call:
            with self.assertRaises(Intercept):launch.main(['--coordinated-execution-test'])
        self.assertIn('--coordinated-execution-test',call.call_args.args[1]);self.assertIn('--execute',call.call_args.args[1])
        self.assertTrue(call.call_args.args[2]['MOTORBRIDGE_LIB'])

if __name__=='__main__':unittest.main(verbosity=2)
