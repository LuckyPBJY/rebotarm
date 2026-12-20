#!/usr/bin/env python3
"""Fit full recorded-command rollouts without resetting to observed state.

All fits and delay selection use captures 1/2 only. Captures 3/4 are assessed
once after selection. This numerical experiment never imports robot code.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from fit_recorded_probe_velocity import load_cases
from probe_rollout_kernel import OfflineRollout


def assessment(case, q, v, mask=None):
    actual_q, actual_v = case['measured_q'], case['measured_v']
    mask = np.ones(len(q),dtype=bool) if mask is None else mask
    moving = mask & ((abs(actual_v)>.015)|(abs(v)>.015))
    pos95 = float(np.percentile(abs(np.degrees(q[mask]-actual_q[mask])),95))
    rms = float(np.sqrt(np.mean((v[moving]-actual_v[moving])**2)))
    peak, actual_peak = float(abs(v[mask]).max()), float(abs(actual_v[mask]).max())
    missed = case['result']['actual_speed_guard_stop'] and peak<.2 and np.all(mask)
    return dict(position_error_deg_p95=pos95,moving_velocity_rms_rad_s=rms,
        measured_peak_speed_rad_s=actual_peak,predicted_peak_speed_rad_s=peak,
        model_missed_actual_speed_stop=bool(missed),
        strict_reproduction_passed=bool(pos95<=.75 and rms<=.03 and abs(peak/actual_peak-1.)<=.2 and not missed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--friction-history',action='store_true')
    group.add_argument('--load-friction-history',action='store_true')
    args=parser.parse_args()
    cases=load_cases(args.directory)
    force=np.load(args.directory/'native_force_audit_inputs.npz',allow_pickle=False)
    masks=[force['capture1_leg']<4,np.ones(len(cases[1]['t']),dtype=bool)]
    # Five effective parameters; leave nominal gravity shape and added viscosity
    # unchanged to avoid the degeneracy seen in the one-step fit.
    load_fit=None
    if args.load_friction_history:
        load_fit=json.loads((args.directory/'paired_load_friction_fit.json').read_text())
        if load_fit['train_captures']!=['capture1','capture2']:
            raise ValueError('Load/friction fit does not use the declared training partition')
        # This upstream force fit uses all legs of capture1, so none of them
        # may be labelled held out in the downstream trajectory assessment.
        masks[0]=np.ones(len(cases[0]['t']),dtype=bool)
    bounds=([(.1,2.),(.05,2.),(.02,4.),(-2.,2.),(.0001,.02)] if args.load_friction_history else
        [(.1,2.),(.5,3.),(.05,2.5),(.02,4.),(-2.,2.),(.0001,.02)]
        if args.friction_history else [(.1,2.),(.5,3.),(.05,2.5),(.005,.15),(-2.,2.)])
    kernel=OfflineRollout(friction_history=args.friction_history,load_friction_history=args.load_friction_history)
    def expand(p):
        if args.load_friction_history:
            return np.array([p[0],load_fit['load_coefficient'],p[1],p[2],p[3],load_fit['intercept_nm'],p[4]])
        return np.r_[p[:5],1.,p[5] if args.friction_history else 0.]
    def cost(p,delay):
        total=0.
        for case,mask in zip(cases[:2],masks):
            q,v=kernel.run(expand(p),case,delay_s=delay)
            actual_v=case['measured_v']
            moving=mask&(abs(actual_v)>.015)
            total+=np.mean(((q[mask]-case['measured_q'][mask])/np.radians(.75))**2)
            total+=np.mean(((v[moving]-actual_v[moving])/.03)**2)
            total+=((abs(v[mask]).max()/abs(actual_v[mask]).max()-1.)/.2)**2
        return float(total/2.)
    fits=[]
    for delay in (0.,.005,.01):
        result=differential_evolution(lambda p:cost(p,delay),bounds,seed=7083,
            popsize=10,maxiter=100,tol=.001,polish=False,workers=1)
        fit=dict(delay_s=delay,parameters=result.x.tolist(),training_cost=float(result.fun),nfev=int(result.nfev))
        fits.append(fit);print(json.dumps(fit),flush=True)
    selected=min(fits,key=lambda x:x['training_cost'])
    parameters=expand(selected['parameters'])
    results=[];packed={}
    for index,case in enumerate(cases):
        key=case['result']['frozen_inputs_prefix']
        q,v=kernel.run(parameters,case,delay_s=selected['delay_s'])
        item=dict(capture=key,profile=case['result']['profile'],run=case['result']['run'],
            partition='training' if index<2 else 'held_out',**assessment(case,q,v))
        if index==0 and not args.load_friction_history:
            item['held_out_faster_legs']=assessment(case,q,v,~masks[0])
        results.append(item);packed.update({key+'_q':q,key+'_v':v});print(json.dumps(item),flush=True)
    output=dict(hardware_commands_issued=False,observed_states_modified=False,
        model_states_reset_to_observations_after_start=False,
        model_kind='load_scaled_friction_history' if args.load_friction_history else 'friction_history' if args.friction_history else 'memoryless_velocity_weakening',
        parameter_names=(['inertia_scale','static_excess_ratio','recovery_s','load_offset_nm','slip_distance_rad'] if args.load_friction_history else
            ['inertia_scale','kinetic_nm','static_excess_nm','recovery_s','load_offset_nm','slip_distance_rad']
            if args.friction_history else ['inertia_scale','kinetic_nm','static_excess_nm','weakening_width_rad_s','load_offset_nm']),
        parameter_bounds=bounds,training_cases=['capture1','capture2'] if args.load_friction_history else ['capture1_legs_0_to_3','capture2'],
        held_out_cases=['capture3','capture4'] if args.load_friction_history else ['capture1_legs_4_to_6','capture3','capture4'],
        held_out_results_used_for_selection=False,selected=selected,fits=fits,results=results,
        all_held_out_reproduction_passed=all(r['strict_reproduction_passed'] for r in results[2:]) and
            (args.load_friction_history or results[0]['held_out_faster_legs']['strict_reproduction_passed']),
        physical_damping_solution_validated=False,
        numerical_kernel_source_sha256=kernel.source_sha256,
        numerical_kernel_library_sha256=kernel.library_sha256,
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),Path(__file__).with_name('probe_rollout_kernel.py'),
                Path(__file__).with_name('fit_recorded_probe_velocity.py'),args.directory/'validation.json',args.directory/'validation_arrays.npz',args.directory/'native_force_audit_inputs.npz')},
        limitations=['Conditional memoryless single-axis friction model; parameters are not uniquely physical.',
            'Different poses and friction histories may require additional identified structure.',
            'Held-out means excluded from this parameter selection; no new blinded physical trial was run.',
            'No physical parameter or motion was applied.'])
    if args.friction_history or args.load_friction_history:
        output['limitations'][0]='Conditional single-axis friction-history model; parameters are not uniquely physical.'
        output['limitations'].append('Initial friction strength is assumed fully aged after stationary warm-up; it is not independently measured.')
        history_source=Path(__file__).with_name('probe_load_friction_history_kernel.cpp' if args.load_friction_history else 'probe_friction_history_kernel.cpp')
        output['source_sha256'][str(history_source.resolve())]=hashlib.sha256(history_source.read_bytes()).hexdigest()
    if args.load_friction_history:
        output['fixed_load_friction_fit']=load_fit
        load_path=args.directory/'paired_load_friction_fit.json'
        output['source_sha256'][str(load_path.resolve())]=hashlib.sha256(load_path.read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'full_rollout_fit.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(args.output/'full_rollout_fit_arrays.npz',**packed)


if __name__=='__main__':main()
