#!/usr/bin/env python3
"""Forward two-contact identification; no recorded q/v reset after init.

Training is historical capture1 plus new legs1-4. Other historical captures
and new legs5-8 never select model/sensor-map parameters. Native and register
model states are evaluated at their original distinct observation epochs.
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

from two_contact_integration import solver
from two_contact_probe_model import Prepared,decode,PARAMETER_ORDER,fit_observation_operator,observation_prediction
from fit_timed_friction_model import load,POSITION_CODE,VELOCITY_CODE
from fit_spatial_hybrid_model import training_prefix
from breakaway_event_metrics import observed_events,compare_events,constraint_loss
from audit_native_actuator_response import wire_value
from forward_fit_bristle_model import first_speed_event


def prefix_at_time(c,seconds):
    stop=min(len(c['t'])-1,int(np.searchsorted(c['t'],seconds)))
    return training_prefix(c,int(c['ns'][stop])+1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures',type=Path,nargs='+',required=True);ap.add_argument('--query',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--early-generations',type=int,default=50)
    ap.add_argument('--full-generations',type=int,default=100);a=ap.parse_args()
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('Use a fresh output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    sources={}
    for name in ('fit_two_contact_probe.py','two_contact_probe_model.py','two_contact_integration.py',
                 'offline_two_contact_solver.cpp','check_two_contact_integration.py','fit_timed_friction_model.py',
                 'fit_spatial_hybrid_model.py','breakaway_event_metrics.py'):
        source=Path(__file__).with_name(name);dest=a.output/'source'/name;dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,dest);sources[str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    cs=[load(p,post_stop_s=2.) for p in a.captures]
    with (a.captures[-1]/'raw.csv').open() as f:
        split=next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(f) if r['phase']=='sampling' and r['leg']=='4')
    training=[cs[0],training_prefix(cs[-1],split)]
    early=[prefix_at_time(c,12.) for c in training]
    query=json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:raise ValueError('Complete actual drive readback required')
    values={r['name']:r['value'] for r in query['values'] if r['joint']==3 and not r['error']}
    rotor=values['Inertia']*values['Gr']**2;viscous=values['Damp']*values['Gr']**2
    lib,sha=solver(a.output/'solver');calls=0;start=time.monotonic();phase='initializing'
    def make_objective(captures):
        prepared=[Prepared(c) for c in captures];events=[observed_events(c) for c in captures]
        def objective(p):
            nonlocal calls
            calls+=1;loss=0.;results=[]
            try:
                for pc in prepared:results.append(pc.evolve(lib,p,rotor,viscous))
            except ValueError:return 1e20
            for c,result,event in zip(captures,results,events):
                qm,vm=result['native'][:,:2].T;q,v=c['q'][:,2],c['v'][:,2]
                qr=np.maximum(np.maximum(q-qm,qm-q-POSITION_CODE),0.)/np.radians(.25)
                vr=np.maximum(np.maximum(v-vm,vm-v-VELOCITY_CODE),0.)/.03
                moving=abs(v)>.015;residual=qr**2+.4*vr**2
                loss+=float(np.mean(residual)+np.mean(residual[moving]))+100*constraint_loss(c,qm,vm,event)
            operator=fit_observation_operator(prepared[-1],results[-1])
            output_error=observation_prediction(results[-1]['xout'],operator)-prepared[-1].registers[81]['value']
            pm_error=results[-1]['pm']-prepared[-1].registers[80]['value']
            loss/=len(captures)
            return float(loss+.3*np.mean((output_error/np.radians(.05))**2)+.1*np.mean((pm_error/np.radians(.02))**2))
        return objective,prepared
    bounds=[(.1,3),(-2,2),(np.log(50),np.log(20000)),(np.log(.001),np.log(20)),
        (.01,2.5),(0,4),(.01,2.5),(0,4),(-.002,.015),(0,1)]
    initial=np.array([1.,-.3,np.log(1500),np.log(.1),.55,.8,1.05,1.3,.004,.5])
    def checkpoint(p,convergence):
        (a.output/'progress.json').write_text(json.dumps(dict(phase=phase,elapsed_s=time.monotonic()-start,
            evaluations=calls,parameters=decode(p).tolist()))+'\n')
    objective,_=make_objective(early);phase='first12seconds_declared_training_only'
    first=differential_evolution(objective,bounds,x0=initial,maxiter=a.early_generations,popsize=5,
        seed=1721,polish=False,callback=checkpoint)
    objective,prepared_training=make_objective(training);phase='full_declared_training_partitions_only'
    second=differential_evolution(objective,bounds,x0=first.x,maxiter=a.full_generations,popsize=6,
        seed=1722,polish=False,callback=checkpoint)
    phase='local_training_refinement'
    local=minimize(objective,second.x,method='Powell',bounds=bounds,options=dict(maxiter=12,ftol=1e-6))
    p=local.x if local.fun<second.fun else second.x
    training_result=prepared_training[-1].evolve(lib,p,rotor,viscous)
    operator=fit_observation_operator(prepared_training[-1],training_result)
    phase='frozen_validation';checkpoint(p,0.);cases=[];arrays={}
    for index,c in enumerate(cs):
        pc=Prepared(c);result=pc.evolve(lib,p,rotor,viscous);fine=pc.evolve(lib,p,rotor,viscous,step=.0001)
        state=result['native'];fine_state=fine['native'];pq=wire_value(state[:,0],-12.5,12.5,16);pv=wire_value(state[:,1],-10,10,12)
        oq,ov=c['q'][:,2],c['v'][:,2];moving=(abs(ov)>.015)|(abs(pv)>.015)
        q95=float(np.percentile(abs(np.degrees(pq-oq)),95));vrms=float(np.sqrt(np.mean((pv[moving]-ov[moving])**2)))
        peak=abs(float(max(abs(pv)))/float(max(abs(ov)))-1.)
        actual,predicted=first_speed_event(c['t'],ov),first_speed_event(c['t'],pv)
        timing=bool(actual and predicted and actual['direction']==predicted['direction'] and abs(actual['time_s']-predicted['time_s'])<=.1)
        repeats=compare_events(c['t'],pv,observed_events(c));repeat_match=bool(repeats) and all(e['direction_time_and_peak_matched'] for e in repeats)
        dq=float(max(abs(np.degrees(state[:,0]-fine_state[:,0]))));dv=float(max(abs(state[:,1]-fine_state[:,1])));numeric=dq<.05 and dv<.005
        entry=dict(capture=c['folder'],whole_capture_held_out=0<index<len(cs)-1,
            new_first_four_training_last_four_held_out=index==len(cs)-1,source_prefix_sha256=c['source_sha256'],
            position_error_deg_p95=q95,moving_velocity_rms_rad_s=vrms,relative_peak_speed_error=peak,
            actual_first_speed_event=actual,predicted_first_speed_event=predicted,fault_direction_and_time_matched=timing,
            repeated_events=repeats,all_repeated_breakaways_matched=repeat_match,
            step_refinement_position_difference_deg=dq,step_refinement_velocity_difference_rad_s=dv,numerical_refinement_passed=numeric,
            accurate_fault_reproduction_passed=bool(q95<=.75 and vrms<=.03 and peak<=.2 and timing and repeat_match and numeric))
        if len(pc.registers[81]['value']):
            output_error=np.degrees(observation_prediction(result['xout'],operator)-pc.registers[81]['value'])
            late=pc.registers[81]['t']>=(split-c['ns'][0])*1e-9
            entry['output_position_observation']=dict(frozen_operator=True,
                rms_deg=float(np.sqrt(np.mean(output_error**2))),held_out_continuation_rms_deg=float(np.sqrt(np.mean(output_error[late]**2))),
                observed_reply_epochs_not_interpolated=True)
        cases.append(entry);arrays.update({f'case{index}_'+k:v for k,v in dict(t=c['t'],original_q3=oq,original_v3=ov,
            predicted_qm=pq,predicted_vm=pv,predicted_ql=state[:,2],predicted_vl=state[:,3]).items()})
        print(json.dumps({k:v for k,v in entry.items() if k!='repeated_events'}),flush=True)
    for path,expected in sources.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise RuntimeError('Source changed during run: '+path)
    report=dict(model='Two inertias, elastic/damped transmission, independent motor/load static and kinetic contacts',
        parameters=decode(p).tolist(),parameter_order=PARAMETER_ORDER,source_sha256=sources,solver_sha256=sha,
        hardware_commands_issued=False,original_states_modified=False,recorded_state_resets_after_initialization=False,
        training_captures=[dict(capture=cs[0]['folder'],partition='whole'),dict(capture=cs[-1]['folder'],partition='first_four_legs',exclusive_end_ns=split)],
        sensor_operator_fitted_to_training_only=operator,reflected_rotor_inertia_assumption_kg_m2=rotor,
        reflected_rotor_damping_assumption_nm_s_rad=viscous,
        initial_load_friction_rule='Common fitted share of initial reported torque minus nominal gravity; one initialization per capture.',
        original_register_query_epochs_are_host_interval_midpoints=True,motor_hardware_sample_timestamp_known=False,
        objective_evaluations=calls,elapsed_s=time.monotonic()-start,cases=cases,
        all_accurate_fault_reproduction_passed=all(c['accurate_fault_reproduction_passed'] for c in cases),
        cause_identified=False,repair_validated=False,hardware_trial_allowed=False,
        limitations=['Both contact laws and a linear output observation operator are hypotheses, not independent mechanical calibration.',
            'Driver-identified rotor inertia/damping and nominal link dynamics are conditional.',
            'Other joints are approximated as fixed and physical current/torque calibration remains unverified.',
            'Original host SDK/query epochs are not physical motor application/acquisition timestamps.',
            'A failed search does not disprove every distributed-friction model; passing arithmetic tests is not physical validation.'])
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.output/'rollout_arrays.npz',**arrays)


if __name__=='__main__':main()
