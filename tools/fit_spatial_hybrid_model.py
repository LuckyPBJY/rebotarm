#!/usr/bin/env python3
"""Causal angle-potential hypothesis with an explicit partial-capture split.

Train on the first historical capture and ONLY the first four new legs. The
other historical captures and new legs5-8 never select parameters. New legs
5-8 continue the model state from legs1-4, without an observed-state reset.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import differential_evolution,minimize

from fit_timed_friction_model import load,POSITION_CODE,VELOCITY_CODE
from hybrid_friction_integration import solver,trajectory,aging_trajectory,PARAMETER_ORDER,AGING_PARAMETER_ORDER
from breakaway_event_metrics import observed_events,compare_events,constraint_loss
from audit_native_actuator_response import wire_value
from forward_fit_bristle_model import first_speed_event


def training_prefix(capture,split_ns):
    keep=capture['ns']<split_ns;result=dict(capture)
    for key in ('ns','t','q','v','tau','mass','nonlinear'):result[key]=capture[key][keep]
    result['original_first_stop_s']=min(capture['original_first_stop_s'],float(result['t'][-1]))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures',type=Path,nargs='+',required=True)
    ap.add_argument('--query',type=Path,required=True);ap.add_argument('--seed-review',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--generations',type=int,default=250)
    ap.add_argument('--static-aging',action='store_true')
    ap.add_argument('--no-spatial',action='store_true')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'review.json').exists():raise ValueError('Do not overwrite a model review')
    captures=[load(p,post_stop_s=2.) for p in a.captures]
    with (a.captures[-1]/'raw.csv').open() as f:
        split=next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(f) if r['phase']=='sampling' and r['leg']=='4')
    training=[captures[0],training_prefix(captures[-1],split)]
    query=json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:raise ValueError('Complete actual readback required')
    values={r['name']:r['value'] for r in query['values'] if r['joint']==3 and not r['error']}
    rotor=values['Inertia']*values['Gr']**2;frequencies=[values['Gr'],values['Gr']*values['NPP']]
    lib,sha=solver(a.output/'solver');events=[observed_events(c) for c in training]
    base_count=10 if a.static_aging else 8
    def spatial(p):
        if a.no_spatial:return None
        coeff=p[base_count:]
        return [frequencies[0],coeff[0],coeff[1],frequencies[1],coeff[2],coeff[3]]
    def evolve(c,p,step=.0005):
        fun=aging_trajectory if a.static_aging else trajectory
        return fun(lib,c,p[:base_count],rotor,step,spatial(p))
    calls=0;start=time.monotonic()
    def objective(p):
        nonlocal calls
        calls+=1;loss=0.
        for c,event in zip(training,events):
            try:states=evolve(c,p)
            except ValueError:return 1e20
            q,v=c['q'][:,2],c['v'][:,2];moving=abs(v)>.015
            qr=np.maximum(np.maximum(q-states[:,0],states[:,0]-q-POSITION_CODE),0.)/np.radians(.25)
            vr=np.maximum(np.maximum(v-states[:,1],states[:,1]-v-VELOCITY_CODE),0.)/.03
            residual=qr**2+.4*vr**2
            loss+=float(np.mean(residual)+np.mean(residual[moving]))+100*constraint_loss(c,states[:,0],states[:,1],event)
        # This weak shrinkage cannot turn a failed trajectory gate into a pass.
        return loss/len(training)+.01*np.sum(np.asarray(p[base_count:])**2)
    def progress(p,convergence):
        (a.output/'progress.json').write_text(json.dumps(dict(phase='two_declared_training_partitions_only',
            elapsed_s=time.monotonic()-start,evaluations=calls,cost=objective(p),parameters=p.tolist()))+'\n')
    seed_review=json.loads(a.seed_review.read_text())
    seed_review_sha256=hashlib.sha256(a.seed_review.read_bytes()).hexdigest()
    (a.output/'initial_seed_review.json').write_text(json.dumps(seed_review,indent=2)+'\n')
    if a.static_aging:
        bounds=[(.1,3),(-3,3),(.1,4),(.01,4),(.01,4),(0,20),(-.002,.015),(0,3),(0,3),(.03,10)]
        if 'static_recovery_s' in seed_review['parameter_order']:
            initial=np.array(seed_review['parameters'][:10])
        else:
            scale,bias,fp,fn,ep,en,viscous,delay=seed_review['parameters'][:8]
            # Remove the exact bias/asymmetric-kinetic gauge: only b+Fp and
            # b-Fn are observable in this single-axis force equation.
            initial=np.array([scale,bias+(fp-fn)/2,(fp+fn)/2,max(.01,ep/2),max(.01,en/2),
                viscous,delay,max(.6,ep/2),max(.4,en/2),.7])
    else:
        bounds=[(.1,3),(-3,3),(.1,4),(.1,4),(.01,4),(.01,4),(0,20),(-.002,.015)]
        initial=np.array(seed_review['parameters'][:8])
    if not a.no_spatial:
        bounds += [(-1.5,1.5)]*4
        seed_spatial=seed_review['parameters'][base_count:] if 'rotor_cos_nm' in seed_review['parameter_order'] else [0.,0.,0.,0.]
        initial=np.r_[initial,seed_spatial]
    global_fit=differential_evolution(objective,bounds,x0=initial,maxiter=a.generations,popsize=7,
        seed=1711,polish=False,callback=progress)
    local=minimize(objective,global_fit.x,method='Powell',bounds=bounds,options=dict(maxiter=50,ftol=1e-7))
    p=local.x if local.fun<global_fit.fun else global_fit.x;cases=[];arrays={}
    for index,c in enumerate(captures):
        states=evolve(c,p);fine=evolve(c,p,.0001)
        pq=wire_value(states[:,0],-12.5,12.5,16);pv=wire_value(states[:,1],-10,10,12)
        oq,ov=c['q'][:,2],c['v'][:,2]
        moving=(abs(ov)>.015)|(abs(pv)>.015)
        q95=float(np.percentile(abs(np.degrees(pq-oq)),95));vrms=float(np.sqrt(np.mean((pv[moving]-ov[moving])**2)))
        peakerror=abs(float(max(abs(pv)))/float(max(abs(ov)))-1.)
        actual,predicted=first_speed_event(c['t'],ov),first_speed_event(c['t'],pv)
        timing=bool(actual and predicted and actual['direction']==predicted['direction'] and abs(actual['time_s']-predicted['time_s'])<=.1)
        repeats=compare_events(c['t'],pv,observed_events(c));repeat_match=bool(repeats) and all(e['direction_time_and_peak_matched'] for e in repeats)
        dq=float(max(abs(np.degrees(states[:,0]-fine[:,0]))));dv=float(max(abs(states[:,1]-fine[:,1])));numeric=dq<.05 and dv<.005
        entry=dict(capture=c['folder'],entire_capture_held_out=0<index<len(captures)-1,
            first_four_legs_training_last_four_legs_held_out=index==len(captures)-1,
            original_source_prefix_sha256=c['source_sha256'],position_error_deg_p95=q95,
            moving_velocity_rms_rad_s=vrms,relative_peak_speed_error=peakerror,
            actual_first_speed_event=actual,predicted_first_speed_event=predicted,fault_direction_and_time_matched=timing,
            repeated_events=repeats,all_repeated_breakaways_matched=repeat_match,
            step_refinement_position_difference_deg=dq,step_refinement_velocity_difference_rad_s=dv,
            numerical_refinement_passed=numeric,
            accurate_fault_reproduction_passed=bool(q95<=.75 and vrms<=.03 and peakerror<=.2 and timing and repeat_match and numeric))
        if index==len(captures)-1:
            heldout=c['ns']>=split;hm=moving&heldout
            entry['held_out_continuation']=dict(no_measured_state_reset_at_split=True,
                position_error_deg_p95=float(np.percentile(abs(np.degrees(pq[heldout]-oq[heldout])),95)),
                moving_velocity_rms_rad_s=float(np.sqrt(np.mean((pv[hm]-ov[hm])**2))))
        cases.append(entry);arrays.update({f'case{index}_'+k:v for k,v in dict(t=c['t'],original_q3=oq,original_v3=ov,predicted_q3=pq,predicted_v3=pv).items()})
        print(json.dumps({k:v for k,v in entry.items() if k!='repeated_events'}),flush=True)
    sources={}
    for name in ('fit_spatial_hybrid_model.py','hybrid_friction_integration.py','offline_hybrid_friction_solver.cpp',
                 'check_hybrid_friction.py','fit_timed_friction_model.py','breakaway_event_metrics.py'):
        source=Path(__file__).with_name(name);dest=a.output/'source'/name;dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,dest);sources[str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    report=dict(model='Hybrid stiction'+(' with static-capacity recovery and instantaneous kinetic release' if a.static_aging else '')
            +(' plus conservative angle potential' if not a.no_spatial else ''),
        potential_gradient_equation=None if a.no_spatial else 'A*cos(Gr*q)+B*sin(Gr*q)+C*cos(Gr*NPP*q)+D*sin(Gr*NPP*q)',
        static_capacity_recovery_enabled=a.static_aging,
        kinetic_force_does_not_inherit_aged_static_strength=a.static_aging,
        initial_static_strength_assumed_fully_aged=a.static_aging,
        frequencies_rad_inverse=frequencies,frequencies_from_actual_drive_query=True,
        frequencies_do_not_identify_physical_torque_ripple_origin=True,parameters=p.tolist(),
        parameter_order=(AGING_PARAMETER_ORDER if a.static_aging else PARAMETER_ORDER)
            +(['rotor_cos_nm','rotor_sin_nm','electrical_cos_nm','electrical_sin_nm'] if not a.no_spatial else []),
        training_captures_and_partitions=[dict(capture=captures[0]['folder'],partition='whole'),
            dict(capture=captures[-1]['folder'],partition='first_four_legs_only',exclusive_end_decoder_epoch_ns=split)],
        recorded_state_resets_after_initialization=False,observed_states_modified=False,hardware_commands_issued=False,
        reflected_rotor_inertia_assumption_kg_m2=rotor,cases=cases,
        initial_seed_review=dict(path=str(a.seed_review.resolve()),sha256=seed_review_sha256),
        all_accurate_fault_reproduction_passed=all(e['accurate_fault_reproduction_passed'] for e in cases),
        cause_identified=False,repair_validated=False,hardware_trial_allowed=False,
        global_optimizer_success=bool(global_fit.success),local_optimizer_success=bool(local.success),
        elapsed_s=time.monotonic()-start,objective_evaluations=calls,solver_sha256=sha,source_sha256=sources,
        limitations=['Angle-repeatable stalls do not uniquely establish magnetic cogging or a mechanical defect.',
            'A conservative spatial potential can exchange stored energy; it is not static-friction identification.',
            'Other axes are approximated as fixed; nominal gravity and driver-identified rotor inertia remain conditional.',
            'Held-out continuation uses the model state reached at the end of training, never an observed-state handoff.',
            'The captures have already been inspected for diagnosis; they are held out from parameter optimization, not a blinded future experiment.'])
    if a.static_aging:
        report['limitations']+=['The initial fully-aged static strength is an assumption requiring a prehistory/sensitivity check before qualification.',
            'Rest history, angle dependence, temperature and run order are correlated in these recordings; this model does not uniquely distinguish physical origins.']
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.output/'rollout_arrays.npz',**arrays)


if __name__=='__main__':main()
