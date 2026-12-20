#!/usr/bin/env python3
"""Replay original startup and pilot feedback; never opens hardware.

This compares commands on identical *recorded* feedback, not new arm motion.
The baseline must reproduce the recording before the comparison is accepted.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1] / 'xr_teleop/rebot_b601_teleop'
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts'), '/tmp/rebotarm_shaper_eval_deps']
from prepare_joint_identification import build_recorded_controller
from rebot_b601_teleop.carried_friction_candidate import DissipativeCarriedFriction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.capture / 'manifest.json').read_text())
    plan = json.loads(Path(manifest['source_plan']).read_text())
    rows = []
    with (args.capture / 'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row or row['phase'] == 'awaiting_enable':
                continue
            if row['phase'] == 'fault_hold':
                break
            rows.append(row)
    if not rows or rows[0]['phase'] != 'warming_support':
        raise ValueError('Original startup is required')
    def vector(row, name):
        return np.array([float(row[f'{name}{j}']) for j in range(1, 7)])
    baseline = build_recorded_controller(plan['controller_live'], plan['controller_info'], plan['urdf_path'])
    candidate = build_recorded_controller(plan['controller_live'], plan['controller_info'], plan['urdf_path'])
    candidate.motion_friction = DissipativeCarriedFriction.from_baseline(candidate.motion_friction)
    for controller in (baseline, candidate):
        controller.reset(vector(rows[0], 'reference'))
        controller.enter_hold(vector(rows[0], 'feedback_raw_position'))
    baseline_errors = [];changes = [];sampling = False;records = [];phase_errors = {}
    t0 = None
    for row in rows:
        q = vector(row, 'feedback_raw_position');v = vector(row, 'feedback_raw_velocity')
        target = vector(row, 'target');dt = float(row['control_dt'])
        if row['phase'] == 'sampling' and not sampling:
            for controller in (baseline, candidate):
                controller.resume_tracking(q)
            sampling = True;t0 = int(row['host_mono_ns'])
        commands = [c.step(target, q, dt, v) for c in (baseline, candidate)]
        baseline_errors.append(dict(position=float(np.max(abs(commands[0].pos-vector(row, 'reference')))),
            velocity=float(np.max(abs(commands[0].vel-vector(row, 'velocity_ff')))),
            torque=float(np.max(abs(commands[0].tau-vector(row, 'torque_ff'))))))
        phase_errors.setdefault(row['phase'], []).append(baseline_errors[-1])
        delta = commands[1].tau - commands[0].tau
        changes.append(delta)
        if sampling:
            records.append(dict(time_s=(int(row['host_mono_ns'])-t0)/1e9,
                measured_q=q.tolist(),measured_v=v.tolist(),baseline_tau=commands[0].tau.tolist(),
                candidate_tau=commands[1].tau.tolist(),candidate_carried=candidate.motion_friction.carried.tolist(),
                candidate_release=candidate.motion_friction.released_this_frame.tolist(),
                position_delta_rad=float(np.max(abs(commands[1].pos-commands[0].pos))),
                gravity_delta_nm=float(np.max(abs(candidate.gravity_support.frame.applied-baseline.gravity_support.frame.applied))),
                labelled_release_incremental_power_w=candidate.motion_friction.incremental_power.tolist()))
    error = {key:max(r[key] for r in baseline_errors) for key in baseline_errors[0]}
    # The original owner logs its outer dt, while JointProbe advances using a
    # second monotonic-clock read. That inner dt was not logged in this capture.
    # Declare bounded approximate reproduction, never silently call it exact.
    tolerances = dict(position=1e-6, velocity=5e-5, torque=1e-3)
    accepted = all(error[key] <= tolerances[key] for key in tolerances)
    out = args.capture / 'diagnosis'
    report = dict(hardware_commands_issued=False, observed_states_replaced=False,
        physical_motion_prediction=False, hardware_validated=False, baseline_reproduction_accepted=accepted,
        baseline_reproduction_exact=False,baseline_maximum_error=error,
        baseline_declared_tolerances=tolerances,
        baseline_error_by_phase={phase:{key:max(r[key] for r in errors) for key in tolerances}
            for phase,errors in phase_errors.items()}, rows=len(rows),sampling_rows=len(records),
        maximum_command_change_nm=np.max(abs(np.asarray(changes)),axis=0).tolist(),
        maximum_reference_position_change_rad=max(r['position_delta_rad'] for r in records),
        maximum_gravity_change_nm=max(r['gravity_delta_nm'] for r in records),
        final_J3_carried_nm=records[-1]['candidate_carried'][2],
        maximum_labelled_release_incremental_power_w=float(np.max([r['labelled_release_incremental_power_w'] for r in records])),
        limitations=['Fixed recorded feedback cannot predict physical improvement or stability.',
            'Original probe inner control dt was not logged; baseline reproduction is bounded approximate, not exact.',
            'Only an already-labelled friction share is retired; its physical attribution remains uncertain.',
            'No release at an unwanted joint is possible until measured movement exceeds the threshold.',
            'A controller update cannot be deployed into the current fault-latched process without a reviewed lifecycle transition.'])
    (out/'friction_candidate_replay.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'friction_candidate_frames.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not accepted:
        raise SystemExit('Baseline reproduction failed; candidate comparison is not accepted')


if __name__ == '__main__':
    main()
