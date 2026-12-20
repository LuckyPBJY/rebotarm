#!/usr/bin/env python3
"""Review frozen no-contact powered-hold drift using original native data.

No hardware modules or live control; this is a force-balance diagnosis, not a
claim that a fitted plant or a proposed physical fix has passed validation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--j2-load-friction-model',type=Path,required=True)
    args=ap.parse_args();directory=args.directory
    native=np.load(directory/'j2_paired_load_inputs.npz',allow_pickle=False)
    q,v,tau,g,dynamic=[native[k] for k in ('q','v','tau','nominal_gravity','nominal_dynamic')]
    residual=tau-g-dynamic;good=(abs(v[:,1])>.015)&(abs(dynamic)<.3)
    positive=np.flatnonzero(good&(v[:,1]>0));negative=np.flatnonzero(good&(v[:,1]<0))
    pairs=[];used=set()
    for i in positive:
        options=[j for j in negative if j not in used and np.max(abs(q[i]-q[j]))<=np.radians(.15)
            and abs(abs(v[i,1])-abs(v[j,1]))<=.015]
        if not options:continue
        j=min(options,key=lambda j:np.max(abs(q[i]-q[j])));used.add(j)
        pairs.append(dict(positive_row=int(i),negative_row=int(j),
            even_residual_nm=float(.5*(residual[i]+residual[j])),
            odd_residual_nm=float(.5*(residual[i]-residual[j])),
            nominal_load_nm=float(.5*(abs(g[i])+abs(g[j])))))
    even=np.array([p['even_residual_nm'] for p in pairs]);odd=np.array([p['odd_residual_nm'] for p in pairs])
    loads=np.array([p['nominal_load_nm'] for p in pairs])
    model=json.loads(args.j2_load_friction_model.read_text())
    prediction=model['coulomb_nm'][1]+model['load_coefficient'][1]*loads
    held=json.loads((directory/'powered_hold_native_events.json').read_text())
    start,end=held['start'],held['end'];kp=float(start['kp2'])
    q_start,q_end=float(start['raw_position2']),float(end['raw_position2'])
    bias=float(start['hold_bias2']);load_median=float(np.median(even));friction_median=float(np.median(odd))
    payload_change=float(end['torque_ff2'])-float(start['torque_ff2'])
    spring_change=-kp*(q_end-q_start)
    current_change=float(end['raw_torque2'])-float(start['raw_torque2'])
    events=held['events'];movement=[r for r in events if r['feedback_complete']=='1' and abs(float(r['raw_position2'])-q_start)>.0002]
    t0=int(start['host_mono_ns']);first_motion_ns=int(movement[0]['host_mono_ns']) if movement else None
    failed=[int(row['host_mono_ns']) for row in events if row['feedback_complete']=='0']
    after=[ns for ns in failed if first_motion_ns is not None and ns>first_motion_ns]
    output=dict(hardware_commands_issued=False,physical_parameters_changed=False,
        observed_states_modified=False,user_reported_external_contact=False,
        user_statement='mei you peng dao',
        powered_hold=dict(j2_position_start_end_deg=np.degrees([q_start,q_end]).tolist(),
            j2_drift_deg=float(np.degrees(q_end-q_start)),
            reference_start_end_deg=np.degrees([float(start['reference2']),float(end['reference2'])]).tolist(),
            holding_bias_start_end_nm=[bias,float(end['hold_bias2'])],
            carried_friction_start_end_nm=[float(start['friction_carried2']),float(end['friction_carried2'])],
            reference_velocity_start_end_rad_s=[float(start['velocity_ff2']),float(end['velocity_ff2'])],
            first_motion_s_after_hold=(first_motion_ns-t0)/1e9 if first_motion_ns else None,
            movement_events_feedback_complete=all(r['feedback_complete']=='1' for r in movement),
            first_later_incomplete_feedback_s_after_motion=(min(after)-first_motion_ns)/1e9 if after else None,
            ff_torque_change_nm=payload_change,spring_torque_change_nm=spring_change,
            predicted_motor_torque_change_nm=payload_change+spring_change,
            reported_motor_torque_change_nm=current_change),
        conditional_J2_even_odd_force_audit=dict(pair_count=len(pairs),
            nominal_load_correction_nm_p10_p50_p90=np.percentile(even,[10,50,90]).tolist(),
            kinetic_friction_nm_p10_p50_p90=np.percentile(odd,[10,50,90]).tolist(),
            retained_bias_minus_median_even_force_nm=bias-load_median,
            effective_stopping_friction_from_force_balance_nm=bias-load_median+spring_change,
            paired_samples_are_correlated=True,pairs=pairs),
        preexisting_J2_load_model_held_out_force_check=dict(
            model_path=str(args.j2_load_friction_model.resolve()),
            original_constant_friction_nm=2.39,
            constant_model_absolute_error_nm_p50_p95=np.percentile(abs(2.39-odd),[50,95]).tolist(),
            load_model_absolute_error_nm_p50_p95=np.percentile(abs(prediction-odd),[50,95]).tolist()),
        diagnosis='A known directional carried-friction component is retained indefinitely as holding bias; this leaves a persistent force imbalance when friction state changes. The no-contact drift is consistent with this mechanism.',
        what_is_proven=['The recorded hold reference did not jump; desired velocity stayed zero at both ends.',
            'J2 moved away from its fixed reference during powered hold.',
            'The held bias and labelled carried-friction values were unchanged at both ends.',
            'The selected movement frames had complete feedback; a subsequent incomplete batch occurred later.',
            'The user reported no contact.'],
        what_remains_unproven=['Exact microscopic release trigger, including thermal effects or unmodeled drive dynamics.',
            'Gravity correction independently of directional friction asymmetry.',
            'A complete stable physical fix across the robot workspace.'],
        solution_validated_for_hardware=False,
        next_design_requirements=['Separate conservative load support from directional friction assistance.',
            'Do not preserve directional carried friction forever merely to maintain torque continuity.',
            'Qualify support correction against a load-uncertainty bound before retiring any torque; naive removal may cause sag.',
            'Use reference/feedback state rather than a follow-button signal.',
            'Verify immediate stopping, sustained hold, resumed tracking and independent motion inputs together.'],
        source_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__),directory/'j2_paired_load_inputs.npz',directory/'powered_hold_native_events.json',args.j2_load_friction_model)})
    (directory/'hold_drift_force_balance_review.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:output[k] for k in ('powered_hold','preexisting_J2_load_model_held_out_force_check')},indent=2))


if __name__=='__main__':main()
