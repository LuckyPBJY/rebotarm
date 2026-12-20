#!/usr/bin/env python3
"""Offline momentum-balance audit using original reported motor torque.

Window integration is a derived diagnostic, not resampled or replaced robot
state. Training is restricted to captures 1/2 and unidirectional movement;
stationary friction is not incorrectly treated as kinetic friction.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', type=Path, required=True)
    args = ap.parse_args()
    directory = args.directory
    report = json.loads((directory/'validation.json').read_text())
    arrays = np.load(directory/'validation_arrays.npz', allow_pickle=False)
    native = np.load(directory/'native_force_audit_inputs.npz', allow_pickle=False)
    windows, summaries, packed = [], [], {}
    for capture_index, result in enumerate(report['results']):
        key = result['frozen_inputs_prefix']
        t, q, v = [arrays[key+'_'+name] for name in ('t','measured_q','measured_v')]
        tau = native[key+'_feedback_raw_torque'][:,2]
        mass, gcos, gsin = arrays[key+'_plant_parameters'][:3]
        angle = q - arrays[key+'_q0'][2]
        gravity = gcos*np.cos(angle)+gsin*np.sin(angle)
        dt = np.diff(t)
        def integral(values):
            return np.r_[0.,np.cumsum(.5*(values[:-1]+values[1:])*dt)]
        impulses = integral(tau-gravity)
        ig, iv, sign = integral(gravity), integral(v), integral(np.sign(v))
        for width in (2,4):
            for start in range(len(t)-width):
                end = start+width
                segment = v[start:end+1]
                if not (np.all(segment>.015) or np.all(segment<-.015)):
                    continue
                duration = t[end]-t[start]
                # ∫(tau-g_nom)=M*Δv + offset*T + (gscale-1)*∫g_nom
                #                 + Fc*∫sign(v) + B*∫v
                x = np.array([mass*(v[end]-v[start]),duration,
                    ig[end]-ig[start],sign[end]-sign[start],iv[end]-iv[start]])/duration
                y = (impulses[end]-impulses[start])/duration
                windows.append(dict(capture=key,train=capture_index<2,width=width,
                    x=x,y=y,start=start,end=end))
        breaks = []
        for i in range(1,len(v)):
            if abs(v[i-1])<=.004 and abs(v[i])>.015:
                breaks.append(dict(t_s=float(t[i]),direction=int(np.sign(v[i])),
                    preceding_torque_minus_nominal_gravity_nm=float(tau[i-1]-gravity[i-1]),
                    new_velocity_rad_s=float(v[i])))
        summaries.append(dict(capture=key,profile=result['profile'],run=result['run'],
            q3_range_deg=np.degrees([min(q),max(q)]).tolist(),breakaways=breaks,
            breakaway_count=len(breaks)))
        packed.update({key+'_native_tau':tau,key+'_nominal_gravity':gravity})
    training = [w for w in windows if w['train']]
    if len(training)<12:
        raise ValueError('Insufficient independent movement excitation')
    x=np.array([w['x'] for w in training]);y=np.array([w['y'] for w in training])
    bounds=([.1,-3.,-.4,.1,0.],[4.,3.,.4,5.,15.])
    fit=least_squares(lambda p:x@p-y,[1.,-.444,0.,1.83,0.],bounds=bounds,
        loss='soft_l1',f_scale=.15,x_scale='jac')
    labels=('inertia_scale','load_offset_nm','gravity_scale_delta','kinetic_friction_nm','viscous_nm_s_rad')
    fitted=dict(zip(labels,map(float,fit.x)))
    for summary in summaries:
        rows=[w for w in windows if w['capture']==summary['capture']]
        error=np.array([w['x']@fit.x-w['y'] for w in rows])
        # Force unexplained by inertia/load/viscosity, projected in travel direction.
        dry=np.array([(w['y']-w['x'][[0,1,2,4]]@fit.x[[0,1,2,4]])*np.sign(w['x'][3]) for w in rows])
        summary.update(momentum_windows=len(rows),
            equivalent_force_error_nm_p50_p95_max=np.percentile(abs(error),[50,95,100]).tolist() if len(error) else None,
            equivalent_dry_friction_nm_p10_p50_p90=np.percentile(dry,[10,50,90]).tolist() if len(dry) else None)
    # The condition number warns against relabelling a correlated regression as
    # physical gravity calibration. It is not itself a pass/fail workaround.
    singular=np.linalg.svd(x,compute_uv=False)
    output=dict(hardware_commands_issued=False,observed_states_modified=False,
        train_captures=['capture1','capture2'],held_out_captures=['capture3','capture4'],
        fitted_effective_parameters=fitted,training_design_condition_number=float(singular[0]/singular[-1]),
        training_windows=len(training),overlapping_windows_are_not_independent=True,
        parameters_at_bounds=[labels[i] for i,value in enumerate(fit.x)
            if min(abs(value-bounds[0][i]),abs(value-bounds[1][i]))<.001],
        capture_results=summaries,physical_solution_validated=False,
        limitations=['Reported torque is motor current-derived feedback, not an external torque sensor.',
            'The local single-axis inertia/gravity assumptions remain conditional.',
            'No actual state is interpolated; integrals are derived diagnostics only.',
            'Correlated load offset, gravity scaling and friction terms can be non-unique.',
            'Training and validation window counts are not independent sample counts.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),directory/'validation.json',directory/'validation_arrays.npz',directory/'native_force_audit_inputs.npz')})
    (directory/'native_force_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(directory/'native_force_audit_derived.npz',**packed)
    print(json.dumps({k:output[k] for k in ('fitted_effective_parameters','parameters_at_bounds','training_design_condition_number')},indent=2))
    for summary in summaries:
        print(json.dumps({k:v for k,v in summary.items() if k!='breakaways'}))


if __name__=='__main__':
    main()
