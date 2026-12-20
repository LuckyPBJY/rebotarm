#!/usr/bin/env python3
"""Launch the pinned current configuration or release-finish test. Dry-run uses stdlib only."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
MANIFEST = PACKAGE / 'profiles/accepted_20261111_pico_formal/manifest.json'
COMPAT_DIR = PACKAGE / 'profiles/runtime_20261111_formal_compat'
LEGACY_CURRENT_MANIFEST = COMPAT_DIR / 'legacy_current/manifest.json'
RELEASE_FINISH_MANIFEST = COMPAT_DIR / 'release_finish/manifest.json'
TRACKING_RESPONSE_MANIFEST = COMPAT_DIR / 'tracking_response/manifest.json'
EXECUTION_RESPONSE_MANIFEST = COMPAT_DIR / 'execution_response/manifest.json'
# Explicit V5 selection and the default always resolve to the same accepted version.
COORDINATED_EXECUTION_MANIFEST = MANIFEST


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_manifest(manifest_path=MANIFEST):
    expected = manifest_path.with_suffix('.sha256').read_text().split()[0]
    if sha256(manifest_path) != expected:
        raise ValueError('Accepted manifest fingerprint changed; baseline review required')
    manifest = json.loads(manifest_path.read_text())
    changed = []
    for group in ('source_sha256', 'external_sha256'):
        for name, digest in manifest[group].items():
            path = ROOT / name  # Absolute external paths remain absolute.
            if not path.is_file() or sha256(path) != digest:
                changed.append(name)
    if changed:
        raise ValueError('Accepted baseline files changed or missing:\n' + '\n'.join(changed))
    return manifest


def launch_args(manifest, task_text, telemetry):
    args = list(manifest['entry_args'])
    replacements = {'--task-text': task_text, '--telemetry-path': str(telemetry),
                    '--record-notes': manifest['record_notes']}
    for flag, value in replacements.items():
        args[args.index(flag) + 1] = value
    return args


def controller_owners():
    entries = {'start_recording.py', 'launch_current_recording.py', 'teleop_real.py',
               'teleop_synchronized_test.py', 'teleop_load_support_test.py',
               'launch_preserving_parameters.py', 'start_synchronized_test.py',
               'run_joint_identification.py', 'run_recoverable_joint_identification.py',
               'run_full_capture_probe.py', 'sample_current_mit.py', 'collect_static_support.py'}
    owners = []
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        if int(proc.parent.name) == os.getpid():
            continue
        try:
            argv = [os.fsdecode(a) for a in proc.read_bytes().split(b'\0') if a]
        except OSError:
            continue
        if argv and 'python' in Path(argv[0]).name and any(Path(a).name in entries for a in argv[1:]):
            owners.append(proc.parent.name)
    return owners


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--task-text', default='demonstration with accepted 2026-11-11 Pico V5 baseline')
    ap.add_argument('--execute', action='store_true', help=argparse.SUPPRESS)
    variants=ap.add_mutually_exclusive_group()
    variants.add_argument('--legacy-current', action='store_true',
                    help='Select the preserved pre-V5 fast-stop configuration.')
    variants.add_argument('--release-finish-test', action='store_true',
                    help='Select the offline-reviewed experiment that finishes the retained action after release.')
    variants.add_argument('--tracking-response-test',action='store_true',
                    help='Select the offline-reviewed dynamic-response candidate with release completion.')
    variants.add_argument('--execution-response-test',action='store_true',
                    help='Select the offline J3 start/reversal compensation candidate; hardware unvalidated.')
    variants.add_argument('--coordinated-execution-test',action='store_true',
                    help='Alias for the operator-accepted V5 default; formal root-fault acceptance remains separate.')
    options = ap.parse_args(argv)
    manifest_path = (LEGACY_CURRENT_MANIFEST if options.legacy_current else
                     COORDINATED_EXECUTION_MANIFEST if options.coordinated_execution_test else
                     EXECUTION_RESPONSE_MANIFEST if options.execution_response_test else
                     TRACKING_RESPONSE_MANIFEST if options.tracking_response_test else
                     RELEASE_FINISH_MANIFEST if options.release_finish_test else MANIFEST)
    try:
        manifest = load_verified_manifest(manifest_path)
    except (OSError, ValueError, KeyError) as error:
        ap.error(str(error))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    telemetry = PACKAGE / 'logs' / f'accepted_{stamp}.csv'
    args = launch_args(manifest, options.task_text, telemetry)
    command = [manifest['python'], '-u', str(Path(__file__).resolve()),
               '--execute', '--task-text', options.task_text]
    if options.legacy_current:
        command.append('--legacy-current')
    if options.release_finish_test:
        command.append('--release-finish-test')
    if options.tracking_response_test:
        command.append('--tracking-response-test')
    if options.execution_response_test:
        command.append('--execution-response-test')
    if options.coordinated_execution_test:
        command.append('--coordinated-execution-test')
    if not options.execute or options.dry_run:
        print(json.dumps({'baseline': manifest['name'], 'manifest': str(manifest_path),
                          'fingerprints_verified': True, 'camera_scope': manifest['camera_scope'],
                          'operator_accepted_handfeel': manifest['operator_accepted_handfeel'],
                          'formal_fault_repair_validated': False,
                          'parameter_register_writes': False,
                          'controller_entry': manifest['controller_entry'],
                          'entry_args': args}, ensure_ascii=False, indent=2), flush=True)
        print(shlex.join(command), flush=True)
    if options.dry_run:
        return 0
    owners = controller_owners()
    if owners:
        ap.error('Another real-arm controller is running: PID ' + ', '.join(owners))
    if not options.execute:
        env = os.environ.copy()
        env['MOTORBRIDGE_LIB'] = manifest['sdk_library']
        env['PYTHONPATH'] = os.pathsep.join([manifest['deps_dir'], str(PACKAGE)])
        env['PYTHONNOUSERSITE'] = '1'
        os.execve(manifest['python'], command, env)
    if Path(sys.executable).resolve() != Path(manifest['python']).resolve():
        ap.error('Accepted baseline requires the pinned Python interpreter')
    if os.environ.get('MOTORBRIDGE_LIB') != manifest['sdk_library']:
        ap.error('Accepted baseline requires the pinned SDK library')
    if os.environ.get('PYTHONPATH') != os.pathsep.join([manifest['deps_dir'], str(PACKAGE)]):
        ap.error('Accepted baseline requires the pinned dependency paths')

    # Keep an exclusive owner lock for the complete controller lifetime.
    import fcntl
    (PACKAGE / 'logs').mkdir(exist_ok=True)
    with (PACKAGE / 'logs/accepted_controller.lock').open('a') as owner_lock:
        try:
            fcntl.flock(owner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error('Accepted baseline controller already owns the hardware')
        telemetry.with_suffix('.manifest.json').write_text(json.dumps({
            'baseline': str(manifest_path), 'baseline_sha256': sha256(manifest_path),
            'controller_entry': manifest['controller_entry'], 'entry_args': args,
            'parameter_register_writes': False}, ensure_ascii=False, indent=2) + '\n')
        os.chdir(PACKAGE)
        sys.path[:0] = [manifest['deps_dir'], str(PACKAGE), str(PACKAGE / 'scripts')]
        # Identical setup adapter to the operator-accepted recording; no register writes.
        import runpy
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HW
        from rebot_b601_teleop.parameter_preserving_trial import ParameterPreservingDevice
        setup = HW._robot_setup

        def preserving_setup(self):
            setup(self)
            if not isinstance(self.robot, ParameterPreservingDevice):
                self.robot = ParameterPreservingDevice(self.robot)

        HW._robot_setup = preserving_setup
        sys.argv = [manifest['controller_entry'], *args]
        runpy.run_path(manifest['controller_entry'], run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
