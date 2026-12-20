#!/usr/bin/env python3
"""Offline interpretation of a completed disabled-only register snapshot.

No device APIs. Driver estimates are not independently measured mechanical
parameters, and a stationary encoder offset is not a compliance calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_timed_friction_model import load, POSITION_CODE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--query', type=Path, required=True)
    ap.add_argument('--vendor-default', type=Path, required=True)
    ap.add_argument('--captures', type=Path, nargs='+', default=[])
    a = ap.parse_args(); query = json.loads((a.query / 'query_result.json').read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:
        raise ValueError('A complete successful original query is required')
    events = [json.loads(line) for line in (a.query / 'native_query_events.jsonl').read_text().splitlines()]
    frames = [e['frame'] for e in events if e['kind'] == 'native_state']
    rows = [e for e in events if e['kind'] == 'register_read']
    if rows != query['values'] or len(rows) != query['expected_queries']:
        raise ValueError('Query summary does not match the original event stream')
    if any(not f['complete'] or not all(f['fresh']) or not all(f['valid'])
           or any(f['motor_status']) or f['status'] != 0 for f in frames):
        raise ValueError('Every original snapshot must be complete/fresh/disabled')
    q = np.array([f['raw_position'] for f in frames]); v = np.array([f['raw_velocity'] for f in frames])
    stationary = bool(np.all(np.ptp(q, axis=0) == 0.))
    if not stationary:
        raise ValueError('This interpretation requires an unchanged original position snapshot')
    text = a.vendor_default.read_text(encoding='utf-8-sig').replace('\\r\\n', '\n')
    default = {k.strip(): float(value) for line in text.splitlines() if ':' in line for k, value in [line.split(':', 1)]}
    motors = []; reflected = []
    expected_fields = ('KT_Value', 'NPP', 'Gr', 'PMAX', 'VMAX', 'TMAX', 'I_BW', 'GREF', 'V_BW', 'IQ_c1', 'sw_ver', 'sub_ver')
    default_alias = {'NPP': 'POLE', 'IQ_c1': 'IQ_cl'}
    for joint in (1, 2, 3):
        values = {r['name']: r['value'] for r in rows if r['joint'] == joint}
        mismatches = {k: dict(actual=values[k], vendor_example=default[default_alias.get(k, k)])
            for k in expected_fields if values[k] != default[default_alias.get(k, k)]}
        position = float(q[0, joint - 1])
        def compatible(value):
            return position - 2e-6 <= value <= position + POSITION_CODE + 2e-6
        rotor = values['Inertia'] * values['Gr'] ** 2; reflected.append(rotor)
        motors.append(dict(joint=joint, values=values,
            fixed_configuration_mismatches_to_vendor_example=mismatches,
            native_can_position_rad=position,
            native_position_bin_rad=[position, position + POSITION_CODE],
            p_m_compatible_with_native_position_bin=bool(compatible(values['p_m'])),
            xout_compatible_with_native_position_bin=bool(compatible(values['xout'])),
            p_m_minus_xout_deg=float(np.degrees(values['p_m'] - values['xout'])),
            drive_estimated_rotor_inertia_reflected_kg_m2=rotor,
            inertia_difference_from_vendor_example_percent=100 * (values['Inertia'] / default['Inertia'] - 1.),
            current_pose_only=True,
            mechanical_compliance_identified=False))
    cases = []
    for path in a.captures:
        c = load(path)
        points = []
        for label, index in (('first_J3_sample', 0), ('first_speed_stop', len(c['t']) - 1)):
            inertia = float(c['mass'][index, 2, 2]); rotor = reflected[2]
            points.append(dict(point=label, nominal_URDF_J3_load_inertia_kg_m2=inertia,
                illustrative_total_inertia_with_reflected_rotor_kg_m2=inertia + rotor,
                illustrative_rotor_fraction_of_total=rotor / (inertia + rotor),
                illustrative_total_to_nominal_ratio=(inertia + rotor) / inertia))
        cases.append(dict(capture=c['folder'], original_prefix_sha256=c['source_sha256'], points=points))
    report = dict(hardware_commands_issued_by_this_analysis=False,
        query_complete=True, register_reads=len(rows), original_native_snapshots=len(frames),
        all_original_motor_statuses_disabled=True, all_original_positions_unchanged=stationary,
        original_position_peak_to_peak_deg=np.degrees(np.ptp(q, axis=0)).tolist(),
        native_velocity_abs_max_rad_s=np.max(abs(v), axis=0).tolist(),
        motors=motors, original_captures_nominal_inertia_review=cases,
        supported_findings=[
            'The queried mapping ranges, gear ratio, firmware identifiers, current-loop settings and selected configuration fields match the B601 vendor example.',
            'At this unchanged pose, all three CAN position bins contain p_m and exclude xout.',
            'A mechanical model should explicitly distinguish the native motor-coordinate observation from a directly measured output-shaft coordinate.'],
        not_established=[
            'All motor parameters or hardware are healthy.',
            'The J3 identified rotor-inertia difference is erroneous or causes the fault.',
            'p_m-minus-xout at one disabled pose measures stiffness, backlash or load-dependent displacement.',
            'The readback calibrates physical output torque.',
            'A repaired controller or an accurate physical fault reproduction exists.'],
        cause_identified=False, controller_repair_validated=False, hardware_motion_allowed=False,
        limitations=[
            'Vendor defaults are an example, not per-unit calibrated truth.',
            'Inertia and damping registers are drive estimates, not independent mechanical measurements.',
            'The reflected-inertia calculation assumes rigid gearing and the register describes rotor inertia; no real URDF/model/controller parameter is changed.',
            'p_m and xout were queried sequentially during unchanged native positions; their absolute-zero conventions and loaded dynamics remain unqualified.',
            'No enable, disable, motion, mode change or register write was part of this query.'],
        source_sha256={str(path.resolve()): digest(path) for path in (
            Path(__file__), a.query / 'query_result.json', a.query / 'native_query_events.jsonl', a.vendor_default)})
    (a.query / 'analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(query_complete=True, register_reads=len(rows), native_snapshots=len(frames),
        positions_unchanged=stationary, motors=[{k: v for k, v in m.items() if k != 'values'} for m in motors],
        cause_identified=False, hardware_motion_allowed=False), indent=2))


if __name__ == '__main__':
    main()
