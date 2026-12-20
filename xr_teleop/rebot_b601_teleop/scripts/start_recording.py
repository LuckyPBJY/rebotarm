#!/usr/bin/env python3
"""Launch the operator-accepted baseline; --dry-run never imports hardware."""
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
PROFILE_DIR = PACKAGE / 'profiles/runtime_20261111_formal_compat'
PROFILE = PROFILE_DIR / 'tcp.json'
PROFILES = {
    'tcp': PROFILE,
    'tcp_ik_guard': PROFILE_DIR / 'tcp_ik_guard.json',
    'tcp_limit_guard': PROFILE_DIR / 'tcp_limit_guard.json',
    'stable': PROFILE_DIR / 'stable.json',
    'smooth': PROFILE_DIR / 'smooth.json',
    'soft': PROFILE_DIR / 'soft.json',
    'soft_ff': PROFILE_DIR / 'soft_ff.json',
    'slow': PROFILE_DIR / 'slow.json',
    'half_accel': PROFILE_DIR / 'half_accel.json',
    'omega75': PROFILE_DIR / 'omega75.json',
    'speed03': PROFILE_DIR / 'speed03.json',
    'kp10': PROFILE_DIR / 'kp10.json',
    'kp20': PROFILE_DIR / 'kp20.json',
    'kp25': PROFILE_DIR / 'kp25.json',
    'kp30': PROFILE_DIR / 'kp30.json',
    'quarter_accel': PROFILE_DIR / 'quarter_accel.json',
}


def check_profile(profile):
    changed = []
    for name, expected in profile['source_sha256'].items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed.append(name)
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true', help='Print and validate the command; do not start devices.')
    ap.add_argument('--task-text', default='demonstration with current real-arm TCP settings')
    ap.add_argument('--profile', choices=('current', 'legacy_current', 'release_finish', 'tracking_response', 'execution_response', 'coordinated_execution', *PROFILES), default='current',
                    help='current and coordinated_execution use the accepted 2026-11-11 V5 configuration and finish the retained action after release; legacy_current restores pre-V5 fast stop; other profiles retain their historical settings.')
    args = ap.parse_args()
    if args.profile in ('current', 'legacy_current', 'release_finish', 'tracking_response', 'execution_response', 'coordinated_execution'):
        from launch_current_recording import main as launch_current
        options = ['--task-text', args.task_text]
        if args.profile == 'legacy_current':
            options.append('--legacy-current')
        if args.profile == 'release_finish':
            options.append('--release-finish-test')
        if args.profile == 'tracking_response':
            options.append('--tracking-response-test')
        if args.profile == 'execution_response':
            options.append('--execution-response-test')
        if args.profile == 'coordinated_execution':
            options.append('--coordinated-execution-test')
        if args.dry_run:
            options.append('--dry-run')
        return launch_current(options)
    profile = json.loads(PROFILES[args.profile].read_text())
    changed = check_profile(profile)
    if changed:
        ap.error('Baseline source files changed; review the baseline before starting:\n' + '\n'.join(changed))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    command = [sys.executable, '-u', str(PACKAGE / 'scripts/teleop_real.py'),
               *profile['launch_args'], '--telemetry-path', str(PACKAGE / 'logs' / f'{args.profile}_{stamp}.csv'),
               '--task-text', args.task_text, '--record-notes', profile['record_notes']]
    print('Profile:', profile['name'], flush=True)
    print('Working directory:', PACKAGE, flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    # Refuse a second real-arm controller, including one launched outside this wrapper.
    # This host uses Linux /proc; only Python command lines with the exact entry filename match.
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = proc.read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if argv and b'python' in Path(os.fsdecode(argv[0])).name.encode() and any(
                Path(os.fsdecode(arg)).name in ('teleop_real.py','teleop_synchronized_test.py',
                                               'teleop_load_support_test.py') for arg in argv[1:] if arg):
            ap.error(f'Another real-arm controller is running (PID {proc.parent.name}); stop it first.')
    (PACKAGE / 'logs').mkdir(exist_ok=True)
    os.chdir(PACKAGE)
    os.execv(sys.executable, command)


if __name__ == '__main__':
    raise SystemExit(main())
