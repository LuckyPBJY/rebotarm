"""Require matching offline end-to-end evidence before any physical device opens."""
import hashlib
import json
from pathlib import Path
from .tasks import validation_directory, task_name, task_fingerprint, recap_enabled


def implementation_fingerprint(root):
    root = Path(root)
    paths = list((root/'robot_inference').glob('*.py'))
    paths += [root/'scripts'/name for name in ('runtime_policy.py', 'inference_rtc.py',
              'serve.py', 'robot.py', 'validate_robot_inference.py', 'timed_client.py')]
    paths += [root/'manifest.json', root/'run.sh', root/'robot.sh']
    paths += [root/'native/dm_serial_immediate_v1/manifest.json',
              root/'native/dm_serial_immediate_v1/libmotor_abi.so', root/'tests/test_native_sdk.py',
              root/'tests/test_tasks.py']
    paths += [root/'scripts/query_realsense_devices.py', root/'tests/test_host_startup.py',
              root/'tests/test_recap.py', root/'tests/verify_recap_contract.py',
              root/'tests/test_feedback_runtime.py',
              root/'tests/test_feedback_boundary.py', root/'tests/fixtures/feedback_boundary.c',
              root/'tests/validate_integrated_runtime.py', root/'tests/test_policy_runtime.py']
    value = hashlib.sha256()
    for path in sorted(paths):
        value.update(str(path.relative_to(root)).encode()+b'\0'+path.read_bytes()+b'\0')
    return value.hexdigest()


def report_path(root, model, method):
    return validation_directory(root)/f'preflight_{model}_{method}.json'


def require_report(root, model, method, *, server_metadata=None):
    path = report_path(root, model, method)
    if not path.is_file():
        raise ValueError(f'No offline validation for {model}+{method}: {path}')
    report = json.loads(path.read_text())
    fingerprint = implementation_fingerprint(root)
    if (not report.get('passed') or report.get('implementation_fingerprint') != fingerprint
            or report.get('executed_policy') != model or report.get('session', {}).get('rtc_method') != method
            or report.get('control_deadlines_missed') != 0 or report.get('session', {}).get('late_responses') != 0):
        raise ValueError('Offline validation is failed or belongs to older implementation; revalidate before hardware')
    unit_path = Path(root)/'var/robot_unit_test_results.json'
    unit = json.loads(unit_path.read_text())
    if not unit.get('success') or unit.get('implementation_fingerprint') != fingerprint:
        raise ValueError('Current controller/queue unit verification is missing or failed')
    workflow = json.loads((Path(root)/'var/task_workflow_tests.json').read_text())
    if not workflow.get('passed') or workflow.get('implementation_fingerprint') != fingerprint:
        raise ValueError('Current task timing/homing/label verification is missing or failed')
    selection = json.loads((Path(root)/'var/task_selection_tests.json').read_text())
    if not selection.get('passed') or selection.get('implementation_fingerprint') != fingerprint:
        raise ValueError('Current task selection/language isolation verification is missing or failed')
    boundary = json.loads((Path(root)/'var/feedback_boundary_validation.json').read_text())
    if not boundary.get('passed') or boundary.get('implementation_fingerprint') != fingerprint:
        raise ValueError('Current native feedback/GIL boundary verification is missing or failed')
    delivery = json.loads((Path(root)/'var/feedback_runtime_validation.json').read_text())
    if not delivery.get('passed') or delivery.get('implementation_fingerprint') != fingerprint:
        raise ValueError('Current feedback acquisition/delivery verification is missing or failed')
    runtime = json.loads((Path(root)/'var/policy_runtime_validation.json').read_text())
    if not runtime.get('passed') or runtime.get('implementation_fingerprint') != fingerprint:
        raise ValueError('Current process isolation/GC lifecycle verification is missing or failed')
    if (report.get('task_name') != task_name(root)
            or report.get('task_fingerprint') != task_fingerprint(root)):
        raise ValueError('Offline validation belongs to different task/checkpoint data')
    integrated_name = f'integrated_runtime_validation_{model}_{method}.json' if recap_enabled() else 'integrated_runtime_validation.json'
    integrated = json.loads((validation_directory(root)/integrated_name).read_text())
    if (not integrated.get('passed') or integrated.get('implementation_fingerprint') != fingerprint
            or not integrated.get('native_feedback_fixture') or not integrated.get('policy_io_isolated')
            or not integrated.get('gripper_homing_verified')
            or not integrated.get('feedback_delivery_verified')
            or not integrated.get('policy_io_worker_stopped')
            or integrated.get('control_runtime_before_shutdown',{}).get('automatic_gc_enabled') is not False):
        raise ValueError('Current integrated V5 computation/policy verification is missing or failed')
    if (integrated.get('task_name') != task_name(root)
            or integrated.get('task_fingerprint') != task_fingerprint(root)):
        raise ValueError('Integrated verification belongs to different task/checkpoint data')
    if recap_enabled():
        host = json.loads((Path(root)/'var/host_startup_validation.json').read_text())
        if not host.get('passed') or host.get('implementation_fingerprint') != fingerprint:
            raise ValueError('Current camera identity/Pico host startup validation is missing or failed')
        recap_unit = json.loads((Path(root)/'var/recap_unit_validation.json').read_text())
        recap_contract = json.loads((validation_directory(root)/'recap_contract_validation.json').read_text())
        if any(not value.get('passed') or value.get('implementation_fingerprint') != fingerprint
               for value in (recap_unit, recap_contract)):
            raise ValueError('Current RECAP arbitration/recording/tokenizer validation is missing or failed')
        if (recap_contract.get('task_name') != task_name(root)
                or recap_contract.get('task_fingerprint') != task_fingerprint(root)):
            raise ValueError('RECAP tokenizer verification belongs to different task data')
        if (not integrated.get('recap_intervention_exercised') or not integrated.get('logical_cutoff_verified')
                or not integrated.get('recap_save_acknowledged') or not integrated.get('pico_early_end_verified')):
            raise ValueError('RECAP intervention, Pico early completion, task cutoff and actual save acknowledgement were not validated')
    if method == 'inference':
        guidance = json.loads((Path(root)/'var/inference_guidance_tests.json').read_text())
        if not guidance.get('passed') or guidance.get('implementation_fingerprint') != fingerprint:
            raise ValueError('Current inference-time guidance verification is missing or failed')
    if server_metadata is not None and report.get('model_metadata') != server_metadata:
        raise ValueError('Server configuration differs from the offline validated configuration')
    from .native_sdk import selected_sdk
    sdk = selected_sdk(root)
    native = json.loads((Path(root)/'var/native_sdk_validation.json').read_text())
    if (not native.get('passed') or native.get('library_sha256') != sdk['sha256']
            or native.get('implementation_fingerprint') != fingerprint):
        raise ValueError('Current inference SDK virtual-serial validation is missing or failed')
    return report
