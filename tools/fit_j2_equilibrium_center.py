#!/usr/bin/env python3
"""Separate an effective equilibrium center and odd load-friction, offline.

Fit only slow J2 legs 0..3; assess faster legs 4..7 afterward. An equilibrium
center includes motor torque bias and friction asymmetry; it is not claimed
to uniquely identify physical gravity or inertia. No recorded state changes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def pair_rows(q,v,g,dynamic,residual,mask):
    pos=np.flatnonzero(mask&(v[:,1]>.015));neg=np.flatnonzero(mask&(v[:,1]<-.015));used=set();result=[]
    for i in pos:
        choices=[j for j in neg if j not in used and np.max(abs(q[i]-q[j]))<=np.radians(.15)
            and abs(abs(v[i,1])-abs(v[j,1]))<=.015]
        if not choices:continue
        j=min(choices,key=lambda j:np.max(abs(q[i]-q[j])));used.add(j)
        result.append(dict(positive_row=int(i),negative_row=int(j),
            nominal_gravity_nm=float(.5*(g[i]+g[j])),
            even_residual_nm=float(.5*(residual[i]+residual[j])),
            odd_residual_nm=float(.5*(residual[i]-residual[j]))))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--directory',type=Path,required=True)
    args=ap.parse_args();root=args.directory
    a=np.load(root/'j2_paired_load_inputs.npz',allow_pickle=False)
    partition=np.load(root/'j2_probe_partition.npz',allow_pickle=False)
    q,v,g,dynamic,tau=[a[k] for k in ('q','v','nominal_gravity','nominal_dynamic','tau')]
    legs=partition['leg'];native_time=partition['observation_read_end_ns'];t=(native_time-native_time[0])/1e9
    np.testing.assert_allclose(t,a['t'],atol=1e-12,rtol=0)
    residual=tau-dynamic-g
    good=(abs(v[:,1])>.015)&(abs(dynamic)<.3)
    training=good&(legs<4);validation=good&(legs>=4)
    x=np.c_[g,np.ones(len(g)),np.sign(v[:,1]),abs(g)*np.sign(v[:,1])]
    for mask in (training,validation):
        if min(sum(mask&(v[:,1]>0)),sum(mask&(v[:,1]<0)))<10:
            raise ValueError('Insufficient independent opposite-direction coverage')
    weights=np.where(v[training,1]>0,np.sqrt(sum(training)/(2*sum(training&(v[:,1]>0)))),
        np.sqrt(sum(training)/(2*sum(training&(v[:,1]<0)))))
    fit=least_squares(lambda p:weights*(x[training]@p-residual[training]),[0.,-.326,.36,.18],
        bounds=([-.3,-2.,0.,0.],[.3,2.,3.,1.]),loss='soft_l1',f_scale=.15)
    selected=fit.x;predicted=x@selected
    cases=[]
    for name,mask in (('training_slow',training),('held_out_fast',validation)):
        pairs=pair_rows(q,v,g,dynamic,residual,mask)
        observed=np.array([p['even_residual_nm'] for p in pairs])
        center=np.array([selected[0]*p['nominal_gravity_nm']+selected[1] for p in pairs])
        error=predicted[mask]-residual[mask]
        baseline=2.39*np.sign(v[mask,1])-residual[mask]
        cases.append(dict(partition=name,samples=int(sum(mask)),matched_pairs=len(pairs),
            force_error_nm_p50_p95=np.percentile(abs(error),[50,95]).tolist(),
            old_constant_model_force_error_nm_p50_p95=np.percentile(abs(baseline),[50,95]).tolist(),
            center_error_nm_p50_p95=np.percentile(abs(center-observed),[50,95]).tolist() if pairs else None,
            nominal_center_error_nm_p50_p95=np.percentile(abs(observed),[50,95]).tolist() if pairs else None,
            pairs=pairs))
    hold=json.loads((root/'powered_hold_native_events.json').read_text())['start']
    hold_g=float(hold['gravity2'])
    correction=float(selected[0]*hold_g+selected[1])
    output=dict(hardware_commands_issued=False,physical_parameters_changed=False,observed_states_modified=False,
        parameter_order=['nominal_gravity_scale_delta','effective_offset_nm','kinetic_intercept_nm','kinetic_load_coefficient'],
        parameters=selected.tolist(),selection_legs=[0,1,2,3],held_out_legs=[4,5,6,7],
        held_out_used_for_selection=False,training_design_rank=int(np.linalg.matrix_rank(x[training])),
        training_design_condition_number=float(np.linalg.cond(x[training])),results=cases,
        predicted_J2_hold_center_correction_nm=correction,
        current_held_bias_nm=float(hold['hold_bias2']),
        excess_held_bias_over_predicted_center_nm=float(hold['hold_bias2'])-correction,
        physical_support_interval_qualified=False,solution_validated_for_hardware=False,
        limitations=['Nominal dynamic torque and symmetric/odd friction assumptions remain conditional.',
            'The effective even torque center can absorb friction asymmetry; it is not a unique mass or gravity estimate.',
            'Slow/fast legs differ in speed but share one pose region and session; this is not whole-workspace qualification.',
            'Force fit and center errors do not prove closed-loop transient or sustained hold performance.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__),root/'j2_paired_load_inputs.npz',root/'j2_probe_partition.npz',root/'powered_hold_native_events.json')})
    folder=root/'j2_equilibrium_center';folder.mkdir(exist_ok=True)
    (folder/'review.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(folder/'arrays.npz',t=t,training=training,validation=validation,
        even_center_correction=selected[0]*g+selected[1],kinetic_friction=selected[2]+selected[3]*abs(g),predicted_residual=predicted)
    print(json.dumps({k:output[k] for k in ('parameters','training_design_condition_number','predicted_J2_hold_center_correction_nm','excess_held_bias_over_predicted_center_nm')}))
    for case in cases:print(json.dumps({k:v for k,v in case.items() if k!='pairs'}))


if __name__=='__main__':main()
