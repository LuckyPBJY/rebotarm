#!/usr/bin/env python3
"""Original dense J3 observations and host-timed MIT force decomposition.

Preceding SDK calls are host ordering evidence, not motor acknowledgement or
physical sample timestamps. Wire values are reconstructed using reviewed4340P
encoding. Original recorded q/v/torque are never replaced or interpolated.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pinocchio as pin

from audit_native_actuator_response import wire_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    args = parser.parse_args(); folder = args.capture
    raw, fault, previous = [], None, None
    with (folder / 'raw.csv').open() as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if None in row:
                continue
            row['_original_index'] = index
            if row['phase'] == 'sampling':
                if not raw and previous is not None:
                    raw.append(previous)
                raw.append(row)
            elif raw:
                if row['phase'] != 'fault_hold':
                    raise ValueError('Expected first terminal fault row')
                fault = row
                break
            previous = row
    if fault is None:
        raise ValueError('An aborted dense capture with its first fault row is required')
    start = int(next(row for row in raw if row['phase'] == 'sampling')['feedback_read_end_ns'])
    stop = int(fault['feedback_read_end_ns'])
    rows = []
    with (folder / 'native_observations.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:
                continue
            epoch = int(row['feedback_read_end_ns'])
            if epoch < start:
                continue
            if epoch > stop:
                break
            if row['observation_current'] != '1' or row['feedback_complete'] != '1':
                raise ValueError('Do not reconstruct unknown/incomplete observations')
            rows.append(row)
    calls = []
    with (folder / 'sdk_submissions.csv').open() as stream:
        for call in csv.DictReader(stream):
            if int(call['host_call_start_ns']) > stop:
                break
            if call['group'] == 'arm' and call['joint'] == '3':
                if (call['sdk_returned_success'], call['arguments_known'], call['host_call_time_known']) != ('1', '1', '1'):
                    raise ValueError('Unknown/failed MIT submission in preceding history')
                if call['motor_model'] != '4340P':
                    raise ValueError('Unexpected motor encoding')
                calls.append(call)
    def native(name):
        return np.array([[float(row[f'feedback_raw_{name}{j}']) for j in range(1, 7)] for row in rows])
    q, v, measured_tau = map(native, ('position', 'velocity', 'torque'))
    ns = np.array([int(row['feedback_read_end_ns']) for row in rows], np.int64)
    epoch = np.array([int(row['feedback_decoded_time_lower_ns3']) for row in rows], np.int64)
    ends = np.array([int(call['host_call_end_ns']) for call in calls], np.int64)
    selected = np.searchsorted(ends, epoch, side='right') - 1
    if np.any(selected < 0) or np.any(np.diff(ns) <= 0):
        raise ValueError('Missing command provenance or non-advancing native epochs')
    def command(field, lo, hi, bits):
        return wire_value([float(call[field]) for call in calls], lo, hi, bits)[selected]
    p, vr, kp, kd, ff = [command(*spec) for spec in (
        ('position', -12.5, 12.5, 16), ('velocity', -10., 10., 12),
        ('kp', 0., 500., 12), ('kd', 0., 5., 12), ('torque', -28., 28., 12))]
    spring = kp * (p - q[:, 2]); damping = kd * (vr - v[:, 2])
    predicted_tau = spring + damping + ff
    error = measured_tau[:, 2] - predicted_tau
    manifest = json.loads((folder / 'manifest.json').read_text())
    plan = json.loads(Path(manifest['source_plan']).read_text())
    urdf = Path(plan['urdf_path'])
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != plan['urdf_sha256']:
        raise ValueError('Original URDF changed')
    model = pin.buildModelFromUrdf(str(urdf)); data = model.createData()
    gravity, inertia = [], []
    for position in q:
        qq = np.r_[position, 0., 0.]
        gravity.append(pin.computeGeneralizedGravity(model, data, qq).copy()[:6])
        inertia.append(pin.crba(model, data, qq).copy()[2, 2])
    gravity, inertia = np.array(gravity), np.array(inertia)
    # The last healthy SDK-accepted command source, not the command logged
    # AFTER a control_snapshot's native acquisition.
    raw_event = np.array([int(row['sdk_trace_events_observed']) for row in raw])
    event = np.array([int(calls[i]['event_id']) for i in selected])
    source = np.searchsorted(raw_event, event, side='left')
    if np.any(source >= len(raw)):
        raise ValueError('Missing command-component row')
    modal = np.array([float(raw[i]['modal_tau3']) for i in source])
    hold_bias = np.array([float(raw[i]['hold_bias3']) for i in source])
    motion = np.array([float(raw[i]['friction_dynamic3']) for i in source])
    native_t = (ns - ns[0]) * 1e-9
    peak = int(np.argmax(abs(p - q[:, 2])))
    role = np.array([row['role'] for row in rows])
    def point(i):
        return dict(original_native_observation_id=int(rows[i]['observation_id']),
            relative_s=float(native_t[i]), role=str(role[i]),
            q3_rad=float(q[i, 2]), native_velocity3_rad_s=float(v[i, 2]),
            encoded_velocity_ff3_rad_s=float(vr[i]),
            position_error_deg=float(np.degrees(p[i] - q[i, 2])),
            position_spring_nm=float(spring[i]), native_damping_nm=float(damping[i]),
            encoded_ff_nm=float(ff[i]), reported_motor_tau_nm=float(measured_tau[i, 2]),
            nominal_gravity_nm=float(gravity[i, 2]), host_modal_brake_nm=float(modal[i]),
            motion_friction_nm=float(motion[i]), carried_support_bias_nm=float(hold_bias[i]),
            virtual_spring_energy_j=float(.5 * kp[i] * (p[i] - q[i, 2]) ** 2),
            nominal_joint_kinetic_energy_j=float(.5 * inertia[i] * v[i, 2] ** 2))
    report = dict(hardware_commands_issued=False, observed_states_modified=False,
        physical_model_validated=False, new_controller_approved=False,
        native_rows=len(rows), completed_reference_legs=int(fault['leg']),
        stop_reason=fault['reason'], reference_speed_peak_before_wire_rad_s=max(abs(float(row['velocity_ff3'])) for row in raw),
        encoded_velocity_ff_peak_rad_s=float(max(abs(vr))),
        force_reconstruction_residual_nm_p50_p95_max=np.percentile(abs(error), [50, 95, 100]).tolist(),
        per_role_force_residual_nm_p95={str(k): float(np.percentile(abs(error[role == k]), 95)) for k in set(role)},
        largest_reference_lag=point(peak), stop=point(len(rows) - 1),
        final_200ms=[point(i) for i in np.flatnonzero(native_t >= native_t[-1] - .2)],
        original_prefix_sha256=hashlib.sha256(json.dumps(dict(native=rows, commands=calls, component_rows=raw), sort_keys=True).encode()).hexdigest(),
        source_sha256={str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        limitations=['The host-timed preceding SDK command is not a motor acknowledgement or a physical delay identification.',
            'Nominal URDF gravity/inertia and virtual spring energy do not establish the physical friction or compliance model.',
            'Command/state energies are derived diagnostics, not replacements for original native states.'])
    output = folder / 'diagnosis'; output.mkdir(exist_ok=True)
    (output / 'dense_force_review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(output / 'dense_force_arrays.npz', ns=ns, t=native_t, q=q, v=v,
        tau=measured_tau, gravity=gravity, inertia3=inertia, command_p3=p,
        command_v3=vr, spring3=spring, damping3=damping, ff3=ff, modal3=modal,
        reconstructed_tau3=predicted_tau, role=role)
    print(json.dumps({key: value for key, value in report.items() if key != 'final_200ms'}, indent=2))


if __name__ == '__main__':
    main()
