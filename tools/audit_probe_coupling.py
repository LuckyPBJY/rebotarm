#!/usr/bin/env python3
"""Nominal-model coupling audit of an aborted probe; no device imports.

Original measured q/v/torque are preserved. Acceleration is a derived central
difference at several spans, never an interpolated or replaced observation.
The unvalidated URDF dynamics are diagnostic, never a physical identification.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pinocchio as pin

PACKAGE = Path(__file__).resolve().parents[1] / 'xr_teleop/rebot_b601_teleop'
sys.path.insert(0, str(PACKAGE))
from rebot_b601_teleop.gravity_ff import GravityFF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.capture / 'manifest.json').read_text())
    plan = json.loads(Path(manifest['source_plan']).read_text())
    urdf = Path(plan['urdf_path'])
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != plan['urdf_sha256']:
        raise ValueError('Recorded URDF changed')
    rows = []
    with (args.capture / 'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:
                continue
            if row['phase'] == 'sampling':
                rows.append(row)
            elif rows:
                break
    if len(rows) < 30:
        raise ValueError('Insufficient original sampling frames')
    def array(prefix):
        return np.array([[float(r[f'{prefix}{j}']) for j in range(1, 7)] for r in rows])
    q, v, tau = [array('feedback_raw_' + name) for name in ('position', 'velocity', 'torque')]
    ns = np.array([int(r['host_mono_ns']) for r in rows], dtype=np.int64)
    t = (ns - ns[0]) / 1e9
    read_ns = np.array([int(r['observation_read_end_ns']) for r in rows], dtype=np.int64)
    sample_t = (read_ns - read_ns[0]) / 1e9
    if np.any(np.diff(sample_t) <= 0):
        raise ValueError('Original feedback epochs must advance')
    reference_v = array('velocity_ff')
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    masses, gravity, coriolis = [], [], []
    for qq, vv in zip(q, v):
        extended_q, extended_v = np.r_[qq, 0., 0.], np.r_[vv, 0., 0.]
        mass = pin.crba(model, data, extended_q)[:6, :6].copy()
        masses.append(.5 * (mass + mass.T))
        gg = pin.computeGeneralizedGravity(model, data, extended_q)[:6].copy()
        gravity.append(gg)
        coriolis.append(pin.nonLinearEffects(model, data, extended_q, extended_v)[:6].copy() - gg)
    masses, gravity, coriolis = map(np.asarray, (masses, gravity, coriolis))
    moving2 = np.flatnonzero(abs(np.degrees(q[:, 1] - q[0, 1])) > .05)
    moving3 = np.flatnonzero(abs(np.degrees(q[:, 2] - q[0, 2])) > .05)
    onset2, onset3 = int(moving2[0]), int(moving3[0])
    # Onset-aligned windows; no artificial dense resampling.
    window = (t >= t[onset3] - .25) & (t <= t[onset3] + .15)
    spans = []
    for half_span in (1, 2, 4):
        ids = np.arange(half_span, len(rows) - half_span)
        acceleration = (v[ids + half_span] - v[ids - half_span]) / (
            sample_t[ids + half_span] - sample_t[ids - half_span])[:, None]
        selected = window[ids]
        j2_into_j3 = masses[ids, 2, 1] * acceleration[:, 1]
        inertial = np.einsum('nij,nj->ni', masses[ids], acceleration)
        resistance = tau[ids] - gravity[ids] - coriolis[ids] - inertial
        spans.append(dict(derivative_half_span_frames=half_span,
            derivative_total_span_s_p50=float(np.median(sample_t[ids + half_span] - sample_t[ids - half_span])),
            J3_inertial_term_from_J2_near_onset_nm_range=[float(j2_into_j3[selected].min()), float(j2_into_j3[selected].max())],
            J3_total_nominal_inertial_near_onset_nm_range=[float(inertial[selected, 2].min()), float(inertial[selected, 2].max())],
            J3_inferred_resistance_while_moving_nm_p10_p50_p90=np.percentile(
                resistance[abs(v[ids, 2]) > .03, 2], [10, 50, 90]).tolist()))
    friction = manifest['controller_live']['identified_friction']['model']
    fm = json.loads(Path(friction['path']).read_text())
    if hashlib.sha256(Path(friction['path']).read_bytes()).hexdigest() != friction['sha256']:
        raise ValueError('Recorded friction model changed')
    # Same frozen baseline equation used by MotionFriction.desired_dynamic.
    peak_reference_speed = np.max(abs(reference_v), axis=0)
    envelope = float(fm['rate_nm_s']) * peak_reference_speed / np.array(manifest['controller_live']['shaper_amax'])
    candidates = {}
    for label, path in [('nominal', PACKAGE / 'logs/load_support_root_audit/nominal_candidate.json'),
                        ('existing_offline_fit', PACKAGE / 'logs/session_20261109_031549_ep0000_quality/offline_fix/support_identification/gravity_candidate.json')]:
        ff = GravityFF(path, urdf_path=str(urdf), allow_unvalidated=True)
        candidates[label] = dict(gravity_at_initial_pose_nm=ff.torque(q[0]).tolist(),
            model_path=str(path),model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report = dict(hardware_commands_issued=False, observed_states_replaced=False,
        qualified_identification_complete=False, physical_cause_uniquely_identified=False,
        urdf_sha256=plan['urdf_sha256'], rows=len(rows),
        J2_onset_s=float(t[onset2]), J3_onset_s=float(t[onset3]),
        J2_to_J3_onset_delay_s=float(t[onset3] - t[onset2]),
        nominal_mass_J3_J2_at_start_kg_m2=float(masses[0, 2, 1]),
        nominal_mass_J3_J3_at_start_kg_m2=float(masses[0, 2, 2]),
        gravity_candidates_at_current_probe_pose=candidates,
        current_J2_J3_friction_coulomb_nm=np.array(fm['coulomb_nm'])[1:3].tolist(),
        actual_reference_speed_peak_rad_s=peak_reference_speed.tolist(),
        baseline_dynamic_friction_envelope_at_actual_reference_peak_nm=envelope.tolist(),
        derivative_sensitivity=spans,
        limitations=['The URDF inertia is nominal and has not been physically identified.',
            'Feedback velocities and torques are quantized; derivative estimates are noise sensitive.',
            'Torque reports are not independent shaft torque measurements.',
            'The pre-existing fitted gravity model extrapolates to this pose; it is not hardware accepted.',
            'This audit cannot certify a new compensation magnitude or safe powered-process takeover.'])
    output = args.capture / 'diagnosis/coupling_audit.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
