#!/usr/bin/env python3
"""Read-only native H5 holding coverage audit; never imports a device driver.

Raw rows are retained. Position ranges and model predictions are diagnostics,
not interpolated observations or a certified physical holding envelope.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'xr_teleop/rebot_b601_teleop'
sys.path.insert(0, str(PACKAGE))
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.offline_equilibrium_handoff import (
    StationaryNativeEvidence, ZERO_CODE_TOLERANCE,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(episode, directory, output):
    calibration_path = directory / 'j2_paired_load_inputs.npz'
    center_path = directory / 'j2_equilibrium_center/review.json'
    calibration = np.load(calibration_path, allow_pickle=False)
    parameters = json.loads(center_path.read_text())['parameters']
    with h5py.File(episode, 'r') as f:
        s = f['streams/state']
        native = s['feedback_acquisition']
        q, v, torque = [native['raw_' + name][:, :6].astype(float)
                        for name in ('position', 'velocity', 'torque')]
        read_ns = native['read_end_ns'][:]
        t = (read_ns - int(f.attrs['start_mono_ns'])) * 1e-9
        dt = np.r_[np.nan, np.diff(read_ns) * 1e-9]
        reference, ref_v = [s['cmd/' + name][:, :6].astype(float)
                            for name in ('qpos', 'vel_ff')]
        sdk = {name: s['cmd/sdk_last_' + name][:].astype(float)
               for name in ('pos', 'vel', 'tau', 'kp', 'kd')}
        seq = native['update_sequence'][:, :6]
        sequence_advances = np.r_[False, np.all(np.diff(seq, axis=0) > 0, axis=1)]
        feedback_good = (native['known'][:].astype(bool)
                         & native['complete'][:].astype(bool)
                         & ~native['fault'][:].astype(bool)
                         & np.all(native['fresh'][:, :6].astype(bool), axis=1)
                         & np.all(native['valid'][:, :6].astype(bool), axis=1)
                         & sequence_advances)
        sdk_good = (s['cmd/sdk_status_known'][:].astype(bool)
                    & np.all(s['cmd/sdk_last_known'][:].astype(bool), axis=1)
                    & np.all(s['cmd/sdk_final_accepted'][:].astype(bool), axis=1)
                    & ~s['cmd/sdk_fault'][:].astype(bool))
        # Feedback is read before this row's command. Previous submitted payload
        # is the last locally known payload; SDK acceptance is not motor ACK.
        previous = np.maximum(0, np.arange(len(t)) - 1)
        healthy = (feedback_good & sdk_good & sdk_good[previous]
                   & ~s['cmd/control_period_fault'][:].astype(bool)
                   & np.isfinite(np.c_[q, v, torque, reference, ref_v]).all(axis=1))
        healthy[0] = False
        for values in sdk.values():
            healthy &= np.isfinite(values).all(axis=1)
        period_good = (dt > 0) & (dt <= .04)
        live = json.loads(f.attrs['controller_live'])
        model_record = live['continuous_load_support']['model']
        model_path = Path(model_record['path'])
        urdf = Path(f.attrs['urdf_path'])
        if digest(urdf) != f.attrs['urdf_sha256']:
            raise ValueError('Recorded URDF fingerprint mismatch')
        if digest(model_path) != model_record['sha256']:
            raise ValueError('Recorded gravity model fingerprint mismatch')
        model = GravityFF(model_path, str(urdf), allow_unvalidated=True)
        gravity = np.array([model.torque(row) for row in q])
        contact_status = 'not_independently_verified'
        duration = float(f.attrs['duration_s'])
        temperature_available = any('temperature' in name for name in native)

    observer = StationaryNativeEvidence()
    evidence = np.array([observer.observe(q[i], reference[i], v[i], ref_v[i], dt[i],
                                         fresh=bool(healthy[i]))
                         for i in range(len(t))])
    spring = sdk['kp'][previous] * (sdk['pos'][previous] - q)
    damping = np.clip(sdk['kd'][previous], 0, 5) * (sdk['vel'][previous] - v)
    command_equivalent = spring + damping + sdk['tau'][previous]
    residual = command_equivalent[:, 1] - gravity[:, 1]
    predicted_center = parameters[0] * gravity[:, 1] + parameters[1]
    tree = cKDTree(np.unique(calibration['q'], axis=0))
    distance, _ = tree.query(q, p=np.inf)
    near_calibration = distance <= np.radians(.15)
    eligible = (healthy & period_good & np.all(abs(v) <= ZERO_CODE_TOLERANCE, axis=1)
                & np.all(abs(ref_v) <= 1e-6, axis=1))
    span_limit = 25. / 65535. + 3e-6
    plateaus = []
    indices = []
    last_direction = np.zeros(6, dtype=int)
    last_movement = np.full(6, -np.inf)
    direction = np.zeros(6, dtype=int)
    qlow = qhigh = rlow = rhigh = None

    def finish():
        if not indices:
            return
        a, b = indices[0], indices[-1]
        if t[b] - t[a] < .4:
            return
        selected = np.asarray(indices)
        interior = selected[(t[selected] >= t[a] + .1) & (t[selected] <= t[b] - .1)]
        middle = indices[len(indices) // 2]
        low, high = float(residual[interior].min()), float(residual[interior].max())
        prediction = float(predicted_center[middle])
        plateaus.append(dict(
            first_original_row=a, last_original_row=b, representative_original_row=middle,
            start_s=float(t[a]), end_s=float(t[b]), duration_s=float(t[b] - t[a]),
            representative_q_rad=q[middle].tolist(),
            prior_native_velocity_direction=direction.tolist(),
            maximum_position_span_deg=float(np.degrees(np.ptp(q[selected], axis=0)).max()),
            maximum_reference_span_rad=float(np.ptp(reference[selected], axis=0).max()),
            nearest_J2_calibration_pose_distance_deg=float(np.degrees(distance[middle])),
            geometrically_near_J2_calibration=bool(near_calibration[middle]),
            j2_command_equivalent_minus_nominal_gravity_range_nm=[low, high],
            j2_predicted_center_nm=prediction,
            predicted_center_inside_observed_range=bool(low <= prediction <= high),
            j2_position_spring_nm_range=[float(spring[interior, 1].min()), float(spring[interior, 1].max())],
            certified_holding_interval=False))

    for i in range(len(t)):
        moving = abs(v[i]) > .015
        if healthy[i]:
            last_direction[moving] = np.sign(v[i, moving]).astype(int)
            last_movement[moving] = t[i]
        span_ok = not indices or (
            np.all(np.maximum(qhigh, q[i]) - np.minimum(qlow, q[i]) <= span_limit)
            and np.all(np.maximum(rhigh, reference[i]) - np.minimum(rlow, reference[i]) <= 1e-6))
        if not eligible[i] or not span_ok:
            finish()
            indices = []
        if eligible[i]:
            if not indices:
                direction = np.where(t[i] - last_movement <= 3., last_direction, 0)
                qlow = qhigh = q[i].copy()
                rlow = rhigh = reference[i].copy()
            else:
                qlow, qhigh = np.minimum(qlow, q[i]), np.maximum(qhigh, q[i])
                rlow, rhigh = np.minimum(rlow, reference[i]), np.maximum(rhigh, reference[i])
            indices.append(i)
    finish()
    pairs = []
    for i, first in enumerate(plateaus):
        for j in range(i + 1, len(plateaus)):
            second = plateaus[j]
            difference = np.max(abs(np.array(first['representative_q_rad']) - second['representative_q_rad']))
            opposite = [axis + 1 for axis in (1, 2)
                        if first['prior_native_velocity_direction'][axis]
                        * second['prior_native_velocity_direction'][axis] == -1]
            if difference <= np.radians(.15) and opposite:
                pairs.append(dict(first_plateau=i, second_plateau=j,
                                  maximum_pose_difference_deg=float(np.degrees(difference)),
                                  opposite_approach_joints=opposite,
                                  temperature_matched=None, physical_interval_qualified=False))
    report = dict(
        episode=str(episode.resolve()), raw_native_rows=len(t), duration_s=duration,
        hardware_commands_issued=False, observations_modified=False,
        native_feedback_healthy_rows=int(feedback_good.sum()),
        locally_submitted_command_healthy_rows=int(sdk_good.sum()),
        native_read_gaps_over_40ms=int(np.sum(dt > .04)),
        stationary_evidence_rows=int(evidence.sum()), plateau_count=len(plateaus),
        plateau_total_duration_s=sum(p['duration_s'] for p in plateaus), plateaus=plateaus,
        opposite_approach_same_pose_pairs=pairs,
        temperature_available=temperature_available, contact_status=contact_status,
        J2_calibration_near_rows=int(near_calibration.sum()),
        J2_calibration_near_plateaus=sum(p['geometrically_near_J2_calibration'] for p in plateaus),
        nearest_calibration_distance_deg_p0_p50_p95=np.percentile(np.degrees(distance), [0, 50, 95]).tolist(),
        recorded_q_range_deg=np.degrees(np.array([q.min(axis=0), q.max(axis=0)])).tolist(),
        J2_calibration_q_range_deg=np.degrees(np.array([calibration['q'].min(axis=0), calibration['q'].max(axis=0)])).tolist(),
        evidence_policy=dict(minimum_plateau_duration_s=.4, maximum_native_read_gap_s=.04,
                             maximum_position_span_rad=span_limit, maximum_reference_span_rad=1e-6,
                             same_pose_tolerance_deg=.15, prior_direction_lookback_s=3.,
                             joint_velocity_zero_code_tolerance_rad_s=ZERO_CODE_TOLERANCE.tolist()),
        physical_holding_interval_qualified=False, solution_validated_for_hardware=False,
        limitations=[
            'Previous SDK payload is only a locally accepted submission, not a motor acknowledgment.',
            'Command-equivalent torque uses floating payloads; actual encoding/current-loop uncertainty remains.',
            'A visited torque range is not a certified static-friction floor or safe torque interval.',
            'The J2 fit is local; predictions outside its geometric coverage are extrapolations.',
            'Even near recorded poses, temperature/contact/history and long-term hold remain unqualified.',
            'Raw native zero-speed codes plus unchanged position do not prove exact continuous-time rest.',
            'This audit measures coverage, not a counterfactual closed-loop outcome of the new controller.',
        ],
        source_sha256={str(p.resolve()): digest(p) for p in (
            Path(__file__), calibration_path, center_path, model_path, urdf,
            PACKAGE / 'rebot_b601_teleop/offline_equilibrium_handoff.py',
            PACKAGE / 'rebot_b601_teleop/gravity_ff.py',
            PACKAGE / 'rebot_b601_teleop/gravity_model.py')},
    )
    np.savez_compressed(output / 'native_arrays.npz', read_ns=read_ns, q=q, v=v,
                        torque=torque, reference=reference, reference_velocity=ref_v,
                        native_sequence=seq, healthy=healthy, evidence=evidence,
                        gravity=gravity, command_equivalent=command_equivalent,
                        nearest_calibration_distance_rad=distance,
                        **{'sdk_last_' + key: value for key, value in sdk.items()})
    report['source_sha256'][str((output / 'native_arrays.npz').resolve())] = digest(output / 'native_arrays.npz')
    (output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode', required=True, type=Path)
    ap.add_argument('--directory', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = audit(args.episode, args.directory, args.output)
    print(json.dumps({key: report[key] for key in (
        'raw_native_rows', 'native_feedback_healthy_rows', 'native_read_gaps_over_40ms',
        'stationary_evidence_rows', 'plateau_count', 'plateau_total_duration_s',
        'J2_calibration_near_rows', 'J2_calibration_near_plateaus',
        'nearest_calibration_distance_deg_p0_p50_p95', 'temperature_available')}))
    print('Opposite-approach pairs:', len(report['opposite_approach_same_pose_pairs']))


if __name__ == '__main__':
    main()
