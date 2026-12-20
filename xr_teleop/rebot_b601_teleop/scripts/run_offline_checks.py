#!/usr/bin/env python3
"""Run an explicit offline-only regression list. Never starts a robot or camera."""
import argparse
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]
CHECKS = [
    'check_arm_velocity_cli.py',
    'check_reference_roundoff.py',
    'check_feedback_acquisition.py',
    'check_feedback_retry.py',
    'check_diagnostic_io.py',
    'check_async_telemetry.py',
    'check_joint_identification.py',
    'check_joint_probe_owner.py',
    'check_probe_release.py',
    'check_recoverable_probe_owner.py',
    'check_identification_prewarm.py',
    'check_identification_switch.py',
    'check_carried_friction_candidate.py',
    'check_low_speed_friction_candidate.py',
    'check_j3_local_trial.py',
    'check_joint_velocity_damping.py',
    'check_offline_support_projection.py',
    'check_offline_equilibrium_handoff.py',
    'check_support_projection_submission.py',
    'check_offline_dynamics.py',
    'check_offline_coupled_guard.py',
    'check_target_feasibility.py',
    'check_mit_delivery.py',
    'check_hardware_lifecycle.py',
    'check_motion_friction.py',
    'check_pose_error_ik.py',
    'check_modal_velocity_feedback.py',
    'check_continuous_load_support.py',
    'check_continuous_load_hardware.py',
    'check_supervised_sync_test.py',
    'check_ik_step_guard.py',
    'check_continuous_limit_guard.py',
    'check_hold_and_gravity.py',
    'check_joint_controller_invariants.py',
    'check_integral_recovery.py',
    'check_gripper_endpoint_guard.py',
    'check_gripper_monitor.py',
    'check_recording_commit.py',
    'check_compact_recording.py',
    'check_action_recording.py',
    'check_binary_gripper.py',
    'check_global_timeline.py',
    'check_async_recorder.py',
    'check_feedback_ownership.py',
    'check_camera_startup.py',
    'check_velocity_guard_shaper.py',
    'check_friction_transition.py',
    'check_tcp_integration.py',
    'check_shaper.py',
    'selftest_camera_pairing.py',
    'selftest_recorder.py',
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--include-ring', action='store_true', help='Also run the multiprocessing shared-memory ring test.')
    ap.add_argument('--shaper-deps-dir', type=Path, help='Also test the offline synchronized trajectory candidate with isolated optional dependencies.')
    ap.add_argument('--replay-episode', type=Path, help='Explicit existing episode for recorded-contract tests; no fabricated replacement for deleted data.')
    ap.add_argument('--replay-analysis-dir', type=Path)
    ap.add_argument('--replay-event', type=float, default=54.1177)
    args = ap.parse_args()
    names = CHECKS + (['selftest_shm_ring.py'] if args.include_ring else [])
    if args.shaper_deps_dir:
        names+=['check_synchronized_reference.py','check_task_space_reference.py',
                'check_offline_continuation_shaper.py','check_task_path_reference.py','check_replay_contract.py']
    failed = []
    for name in names:
        print(f'\nRunning {name}', flush=True)
        command = [sys.executable, str(PACKAGE / 'scripts' / name)]
        if args.shaper_deps_dir and name in ('check_synchronized_reference.py','check_continuous_load_support.py','check_task_space_reference.py','check_offline_continuation_shaper.py','check_task_path_reference.py','check_replay_contract.py'):
            command += ['--deps-dir', str(args.shaper_deps_dir.resolve())]
        if name == 'check_replay_contract.py' and args.replay_episode:
            if not args.replay_analysis_dir:
                ap.error('--replay-episode requires --replay-analysis-dir')
            command += ['--episode',str(args.replay_episode.resolve()),
                        '--analysis-dir',str(args.replay_analysis_dir.resolve()),'--event',str(args.replay_event)]
        result = subprocess.run(command, cwd=PACKAGE)
        if result.returncode:
            failed.append((name, result.returncode))
    print(f'\nOffline checks: {len(names) - len(failed)}/{len(names)} passed', flush=True)
    for name, code in failed:
        print(f'FAILED: {name} (exit {code})')
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
