#!/usr/bin/env python3
"""Full command assembly on original states, never a new physical trajectory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'xr_teleop/rebot_b601_teleop'
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--deps-dir', required=True, type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.deps_dir))
    from prepare_joint_identification import build_recorded_controller
    from rebot_b601_teleop.dissipative_braking_candidate import DissipativeBrakingCandidate
    from rebot_b601_teleop.budget_braking_candidate import BudgetBrakingCandidate
    manifest = json.loads((args.capture / 'manifest.json').read_text())
    plan_path = Path(manifest['source_plan'])
    plan = json.loads(plan_path.read_text())
    modes = ('recorded_raw_braking', 'budget_braking', 'budget_and_kinetic_rate')
    controllers = {}
    for mode in modes:
        c = build_recorded_controller(plan['controller_live'], plan['controller_info'], plan['urdf_path'])
        wrapper = DissipativeBrakingCandidate if mode == modes[0] else BudgetBrakingCandidate
        c.velocity_feedback = wrapper(c.velocity_feedback)
        if mode == modes[-1]:
            c.motion_friction.rate_policy = 'force_slew_zero_velocity_reset'
            c.motion_friction.retire_static_share = True
        controllers[mode] = c
    records = []
    initialized = False
    previous_phase, previous_ns = None, None
    with (args.capture / 'raw.csv').open() as stream:
        for row_number, row in enumerate(csv.DictReader(stream)):
            if None in row:
                continue
            def vector(name):
                return np.array([float(row[name + str(j)]) for j in range(1, 7)])
            if not np.isfinite(vector('kp')).all():
                continue
            if row['sdk_fault'] != '0' or row['feedback_complete'] != '1':
                raise ValueError('This assembly replay cannot infer an unrecorded recovery state')
            q, v, target = [vector(name) for name in ('feedback_raw_position', 'feedback_raw_velocity', 'target')]
            ns = int(row['host_mono_ns'])
            probe_dt = float(row['probe_control_dt'])
            # ENABLE resets last_ns just before publishing the first enabled
            # row. Its next tick therefore uses the explicitly recorded period,
            # not the difference between those two published row timestamps.
            owner_dt = (float(row['control_dt']) if len(records) < 2
                        else (ns - previous_ns) * 1e-9)
            dt = probe_dt if np.isfinite(probe_dt) else owner_dt
            previous_ns = ns
            if not initialized:
                for c in controllers.values():
                    c.reset(vector('reference'))
                    c.enter_hold(q)
                initialized = True
            phase = row['phase']
            entry = dict(original_row=row_number, native_observation_ns=int(row['observation_read_end_ns']),
                         phase=phase, leg=int(row['leg']), native_q=q.tolist(), native_v=v.tolist())
            for mode, c in controllers.items():
                if phase == 'sampling' and previous_phase != phase:
                    c.resume_tracking(q)
                if phase in ('fault_hold', 'complete_hold'):
                    if previous_phase != phase:
                        c.enter_hold(q)
                    cmd = c.hold_command(q, dt, v, refresh=True)
                else:
                    cmd = c.step(target, q, dt, v)
                entry[mode] = dict(position=cmd.pos.tolist(), velocity=cmd.vel.tolist(), torque_ff=cmd.tau.tolist(),
                    gravity=c.gravity_support.frame.applied.tolist(), bias=c.hold_bias.tolist(),
                    static_friction=c._fric_static.tolist(), motion_friction=c.motion_friction.dynamic.tolist(),
                    carried_friction=c.motion_friction.carried.tolist(), feedback=c.velocity_feedback.applied.tolist(),
                    fault=c.load_support_fault)
            original = entry[modes[0]]
            entry['reproduction_error'] = dict(
                position_rad=float(np.max(abs(np.array(original['position']) - vector('reference')))),
                velocity_rad_s=float(np.max(abs(np.array(original['velocity']) - vector('velocity_ff')))),
                torque_nm=float(np.max(abs(np.array(original['torque_ff']) - vector('torque_ff')))))
            records.append(entry)
            previous_phase = phase
            if phase == 'fault_hold':
                break
    errors = {key: max(row['reproduction_error'][key] for row in records)
              for key in ('position_rad', 'velocity_rad_s', 'torque_nm')}
    accepted = all(value <= 1e-8 for value in errors.values())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'comparison.json').write_text(json.dumps(records, separators=(',', ':')) + '\n')
    report = dict(hardware_commands_issued=False, observations_modified=False,
        new_closed_loop_trajectory_predicted=False, physical_solution_validated=False,
        original_command_reproduction_maximum_errors=errors, reproduction_gate=1e-8,
        reproduction_passed=accepted, rows=len(records), modes=list(modes),
        scope='Command assembly on the original measured states only; new motor responses are unknown.',
        source_sha256={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), plan_path, PACKAGE / 'rebot_b601_teleop/budget_braking_candidate.py',
            PACKAGE / 'rebot_b601_teleop/dissipative_braking_candidate.py',
            PACKAGE / 'rebot_b601_teleop/motion_friction.py')})
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    if not accepted:
        raise SystemExit('Full command reproduction failed; no candidate is approved')


if __name__ == '__main__':
    main()
