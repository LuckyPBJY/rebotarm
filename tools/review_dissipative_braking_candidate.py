#!/usr/bin/env python3
"""Original-state command-law comparison; no new physical trajectory inferred."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'xr_teleop/rebot_b601_teleop'
sys.path.insert(0, str(PACKAGE))
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback
from rebot_b601_teleop.dissipative_braking_candidate import DissipativeBrakingCandidate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.capture / 'manifest.json').read_text())
    plan_path = Path(manifest['source_plan'])
    plan = json.loads(plan_path.read_text())
    parameters = plan['controller_live']['continuous_load_support']['velocity_feedback']
    model = pin.buildModelFromUrdf(plan['urdf_path'])
    baseline = ModalVelocityFeedback(model, ratio=parameters['ratio'], gain_cap=parameters['gain_cap'],
        step_fraction=parameters['step_fraction'], torque_limit=parameters['torque_limit_nm'],
        velocity_tau=parameters['velocity_tau_s'])
    candidate = DissipativeBrakingCandidate(baseline)
    records = []
    errors = []
    previous_host_ns = None
    prefix = hashlib.sha256()
    with (args.capture / 'raw.csv').open() as stream:
        for original_row, row in enumerate(csv.DictReader(stream)):
            if None in row:
                continue
            def vector(name):
                return np.array([float(row[name + str(j)]) for j in range(1, 7)])
            kp = vector('kp')
            if not np.isfinite(kp).all():
                continue
            q, v, kd, ref = [vector(name) for name in (
                'feedback_raw_position', 'feedback_raw_velocity', 'kd', 'velocity_ff')]
            # The probe supplies its own real tick interval; the owner interval
            # differs slightly because its timestamp precedes command handling.
            probe_dt = float(row['probe_control_dt'])
            host_ns = int(row['host_mono_ns'])
            # The legacy owner control_dt CSV field has six significant
            # digits. Its original integer host epochs retain the exact
            # successive owner interval; no state or clock is interpolated.
            owner_dt = (float(row['control_dt']) if previous_host_ns is None
                        else (host_ns - previous_host_ns) * 1e-9)
            previous_host_ns = host_ns
            dt = probe_dt if np.isfinite(probe_dt) else owner_dt
            prefix.update(json.dumps(row, sort_keys=True, separators=(',', ':')).encode())
            candidate.prepare(q, v, kp, kd, dt)
            original = baseline.torque(ref).copy()
            updated = candidate.torque(ref)
            error = float(np.max(abs(original - vector('modal_tau'))))
            errors.append(error)
            difference = updated - original
            if candidate.full_brake_selected:
                assert candidate.power_upper_bound_w < 0.
                assert float(updated[:3] @ v[:3]) <= 1e-12
                assert np.max(abs(updated[:3])) <= baseline.torque_limit + 1e-12
            records.append(dict(original_row=original_row,
                native_observation_ns=int(row['observation_read_end_ns']),
                phase=row['phase'], leg=int(row['leg']),
                raw_velocity=v.tolist(), reference_velocity=ref.tolist(),
                original_modal_torque_nm=original.tolist(), candidate_modal_torque_nm=updated.tolist(),
                changed=bool(np.max(abs(difference)) > 1e-12),
                full_brake_selected=candidate.full_brake_selected,
                code_box_power_upper_bound_w=candidate.power_upper_bound_w,
                reconstruction_error_nm=error))
            if records and row['phase'] == 'fault_hold':
                break
    sampling = [r for r in records if r['phase'] == 'sampling']
    stop = records[-1]['native_observation_ns']
    near = [r for r in records if stop - r['native_observation_ns'] <= 100_000_000]
    maximum_error = max(errors)
    report = dict(
        hardware_commands_issued=False, observations_modified=False,
        actual_closed_loop_trajectory_predicted=False, physical_solution_validated=False,
        original_modal_reconstruction_maximum_error_nm=maximum_error,
        original_modal_reconstruction_gate_nm=1e-8,
        original_modal_reconstruction_passed=maximum_error <= 1e-8,
        original_enabled_rows=len(records), sampling_rows=len(sampling),
        sampling_rows_with_changed_torque=sum(r['changed'] for r in sampling),
        maximum_torque_change_nm=np.max(abs(np.array([r['candidate_modal_torque_nm'] for r in sampling])
            - np.array([r['original_modal_torque_nm'] for r in sampling])), axis=0).tolist(),
        last_0p1s_original_state_comparison=near,
        retained=['Kp33', 'native Kd request and protocol cap', 'modal matrix and step budget',
                  'modal torque cap', 'friction/gravity parameters', 'reference trajectory and workspace',
                  'native feedback and SDK fault handling'],
        limitations=['This is command-law evaluation on original recorded states, not the new controller acting on its own physical feedback.',
                     'The one-code velocity box is a declared gate; it does not certify motor estimator error or timing.',
                     'Sampled dissipative torque alone does not prove delayed-loop stability or elimination of stick-slip.'],
        selected_original_rows_sha256=prefix.hexdigest(),
        source_sha256={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), plan_path, Path(plan['urdf_path']),
            PACKAGE / 'rebot_b601_teleop/modal_velocity_feedback.py',
            PACKAGE / 'rebot_b601_teleop/dissipative_braking_candidate.py')})
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'original_state_comparison.json').write_text(json.dumps(records, separators=(',', ':')) + '\n')
    print(json.dumps({key: report[key] for key in (
        'original_modal_reconstruction_maximum_error_nm', 'original_modal_reconstruction_passed',
        'sampling_rows', 'sampling_rows_with_changed_torque', 'maximum_torque_change_nm')}))
    print(json.dumps(near, indent=2))
    if not report['original_modal_reconstruction_passed']:
        raise SystemExit('Original command-law reproduction failed; review is not accepted')


if __name__ == '__main__':
    main()
