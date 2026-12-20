"""Task selection and validation isolation; no model or device imports."""
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_inference.tasks import (DEFAULT_TASK, TASK_ENV, activate_task, available_tasks,
                                   load_deployment, task_fingerprint, validation_directory)
from robot_inference.mode import validate_metadata
from robot_inference.preflight import require_report, report_path

BLOCKS = 'Stack all three blocks on top of one another in the plate'


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'deploy'
        self.root.mkdir()
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop(TASK_ENV, None)
        self.create_task(DEFAULT_TASK, legacy=True)
        self.create_task(BLOCKS)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def create_task(self, name, legacy=False):
        directory = self.base / 'checkpoints' / name
        directory.mkdir(parents=True)
        data = self.root if legacy else directory
        spec = dict(name='fruit_joints' if legacy else 'blocks_joints',
                    default_prompt=name if legacy else name + '.', state_dim=7, action_dim=7)
        self.write(data / 'configs/robot.json', spec)
        (data / 'assets').mkdir(exist_ok=True)
        (data / 'assets/sample_observation.npz').write_bytes(b'sample for ' + name.encode())
        profiles = {}
        for model, step in [('baseline', 130000 if legacy else 197500),
                            ('rtc', 67500 if legacy else 197500)]:
            checkpoint = directory / f'{model}_{step}'
            norm = checkpoint / 'assets' / spec['name'] / 'norm_stats.json'
            self.write(norm, {'norm_stats': {'task': name}})
            self.write(data / f'configs/model_{model}.json', {'rtc_max_delay': 10 if model == 'rtc' else 0})
            profiles[model] = dict(step=step, checkpoint=os.path.relpath(checkpoint, data),
                                   model_config=f'configs/model_{model}.json',
                                   normalization_sha256=hashlib.sha256(norm.read_bytes()).hexdigest())
        self.write(data / 'manifest.json', dict(profiles=profiles, robot_config='configs/robot.json',
                                                prompt=name + '.'))
        return directory

    def test_default_keeps_fruit_weights_and_uses_directory_language(self):
        value = load_deployment(self.root)
        self.assertEqual(value['task_name'], DEFAULT_TASK)
        self.assertEqual(value['prompt'], DEFAULT_TASK)
        self.assertEqual(value['profiles']['baseline']['step'], 130000)
        self.assertTrue(value['profiles']['baseline']['checkpoint'].endswith('/baseline_130000'))

    def test_new_task_selects_both_197500_models_and_own_assets(self):
        value = load_deployment(self.root, BLOCKS)
        self.assertEqual(value['prompt'], BLOCKS)
        self.assertEqual(value['profiles']['rtc']['step'], 197500)
        self.assertIn(BLOCKS, value['robot_config'])
        self.assertEqual(json.loads(Path(value['robot_config']).read_text())['default_prompt'], BLOCKS + '.')
        self.assertEqual({r['task'] for r in available_tasks(self.root)}, {DEFAULT_TASK, BLOCKS})

    def test_directory_rename_changes_language_without_editing_manifest(self):
        old = self.base / 'checkpoints' / BLOCKS
        old.rename(old.with_name('another language'))
        value = load_deployment(self.root, 'another language')
        self.assertEqual(value['prompt'], 'another language')
        self.assertIn('another language', value['profiles']['rtc']['checkpoint'])

    def test_rejects_task_and_profile_path_escapes(self):
        for name in ('../other', '/absolute', '.', '..', 'nested/task', ''):
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_deployment(self.root, name)
        manifest = self.base / 'checkpoints' / BLOCKS / 'manifest.json'
        value = json.loads(manifest.read_text())
        value['profiles']['rtc']['checkpoint'] = '../../outside'
        self.write(manifest, value)
        with self.assertRaises(ValueError):
            load_deployment(self.root, BLOCKS)

    def test_task_identity_changes_with_norm_and_prompt_directory(self):
        first = task_fingerprint(self.root, BLOCKS)
        deployment = load_deployment(self.root, BLOCKS)
        spec = json.loads(Path(deployment['robot_config']).read_text())
        norm = Path(deployment['profiles']['rtc']['checkpoint']) / 'assets' / spec['name'] / 'norm_stats.json'
        norm.write_text('changed normalization')
        self.assertNotEqual(first, task_fingerprint(self.root, BLOCKS))

    def test_report_directories_are_isolated_between_tasks(self):
        fruit = validation_directory(self.root)
        activate_task(self.root, BLOCKS)
        blocks = validation_directory(self.root)
        self.assertNotEqual(fruit, blocks)
        self.assertEqual(blocks.parent, self.root / 'var/tasks')
        self.assertEqual(load_deployment(self.root)['prompt'], BLOCKS)

    def test_metadata_rejects_other_task_step_language_norm_or_fingerprint(self):
        selected = load_deployment(self.root, BLOCKS)
        os.environ[TASK_ENV] = BLOCKS
        metadata = dict(profile='rtc', checkpoint_step=197500, action_dim=7,
                        action_horizon=50, control_hz=30, action_space='absolute_joint_positions',
                        state_key='obs/joints/qpos', camera_keys=['obs/images/base_camera', 'obs/images/wrist_camera'],
                        execution=dict(rtc_enabled=True, rtc_method='trained'),
                        rtc=dict(mode='trained', max_delay=10), task_name=BLOCKS, prompt=BLOCKS,
                        task_fingerprint='correct', normalization_sha256=selected['profiles']['rtc']['normalization_sha256'])
        with patch('robot_inference.tasks.load_deployment', return_value=selected), \
             patch('robot_inference.tasks.task_fingerprint', return_value='correct'):
            validate_metadata(metadata)
            for key, bad in [('task_name', DEFAULT_TASK), ('prompt', DEFAULT_TASK),
                             ('checkpoint_step', 67500), ('normalization_sha256', 'wrong'),
                             ('task_fingerprint', 'old')]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate_metadata({**metadata, key: bad})

    def test_preflight_must_bind_rpc_and_integrated_evidence_to_selected_task(self):
        from robot_inference.native_sdk import DIRECTORY, SDK_SHA256
        shutil.copytree(ROOT/DIRECTORY,self.root/DIRECTORY)
        self.write(self.root/'var/native_sdk_validation.json',dict(passed=True,
            implementation_fingerprint='current',library_sha256=SDK_SHA256))
        activate_task(self.root, BLOCKS)
        fingerprint = task_fingerprint(self.root)
        report = dict(passed=True, implementation_fingerprint='current', executed_policy='rtc',
                      session=dict(rtc_method='trained', late_responses=0), control_deadlines_missed=0,
                      task_name=BLOCKS, task_fingerprint=fingerprint)
        self.write(report_path(self.root, 'rtc', 'trained'), report)
        self.write(self.root / 'var/robot_unit_test_results.json', dict(success=True, implementation_fingerprint='current'))
        self.write(self.root / 'var/task_workflow_tests.json', dict(passed=True, implementation_fingerprint='current'))
        self.write(self.root / 'var/task_selection_tests.json', dict(passed=True, implementation_fingerprint='current'))
        self.write(self.root / 'var/feedback_boundary_validation.json', dict(passed=True, implementation_fingerprint='current'))
        self.write(self.root / 'var/feedback_runtime_validation.json', dict(passed=True, implementation_fingerprint='current'))
        self.write(self.root / 'var/policy_runtime_validation.json', dict(passed=True, implementation_fingerprint='current'))
        integrated = dict(passed=True, implementation_fingerprint='current', task_name=BLOCKS,
                          task_fingerprint=fingerprint, native_feedback_fixture=True,
                          policy_io_isolated=True,policy_io_worker_stopped=True,gripper_homing_verified=True,
                          feedback_delivery_verified=True,
                          control_runtime_before_shutdown=dict(automatic_gc_enabled=False))
        self.write(validation_directory(self.root) / 'integrated_runtime_validation.json', integrated)
        with patch('robot_inference.preflight.implementation_fingerprint', return_value='current'):
            require_report(self.root, 'rtc', 'trained')
            self.write(self.root/'var/native_sdk_validation.json',dict(passed=True,
                implementation_fingerprint='old',library_sha256=SDK_SHA256))
            with self.assertRaisesRegex(ValueError,'SDK virtual-serial'):
                require_report(self.root,'rtc','trained')
            self.write(self.root/'var/native_sdk_validation.json',dict(passed=True,
                implementation_fingerprint='current',library_sha256=SDK_SHA256))
            self.write(self.root / 'var/feedback_boundary_validation.json', dict(passed=True, implementation_fingerprint='old'))
            with self.assertRaisesRegex(ValueError, 'feedback/GIL'):
                require_report(self.root, 'rtc', 'trained')
            self.write(self.root / 'var/feedback_boundary_validation.json', dict(passed=True, implementation_fingerprint='current'))
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json',
                       {**integrated, 'native_feedback_fixture': False})
            with self.assertRaisesRegex(ValueError, 'integrated'):
                require_report(self.root, 'rtc', 'trained')
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json', integrated)
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json',
                       {**integrated, 'gripper_homing_verified': False})
            with self.assertRaisesRegex(ValueError, 'integrated'):
                require_report(self.root, 'rtc', 'trained')
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json', integrated)
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json',
                       {**integrated, 'feedback_delivery_verified': False})
            with self.assertRaisesRegex(ValueError, 'integrated'):
                require_report(self.root, 'rtc', 'trained')
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json', integrated)
            self.write(report_path(self.root, 'rtc', 'trained'), {**report, 'task_name': DEFAULT_TASK})
            with self.assertRaisesRegex(ValueError, 'different task'):
                require_report(self.root, 'rtc', 'trained')
            self.write(report_path(self.root, 'rtc', 'trained'), report)
            self.write(validation_directory(self.root) / 'integrated_runtime_validation.json',
                       {**integrated, 'task_fingerprint': 'old data'})
            with self.assertRaisesRegex(ValueError, 'different task'):
                require_report(self.root, 'rtc', 'trained')


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    from robot_inference.preflight import implementation_fingerprint
    (ROOT / 'var/task_selection_tests.json').write_text(json.dumps(dict(
        passed=result.wasSuccessful(), tests=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), hardware_accessed=False,
        implementation_fingerprint=implementation_fingerprint(ROOT)), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
