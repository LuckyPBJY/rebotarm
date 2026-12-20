#!/usr/bin/env python3
"""Forward-fit hard stiction release on capture1; freeze before held-out use."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import differential_evolution,minimize

from hybrid_friction_integration import solver,trajectory,PARAMETER_ORDER
from fit_timed_friction_model import load,POSITION_CODE,VELOCITY_CODE
from audit_native_actuator_response import wire_value
from forward_fit_bristle_model import first_speed_event
from breakaway_event_metrics import observed_events,compare_events,constraint_loss


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures',type=Path,nargs='+',required=True)
    ap.add_argument('--query',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--generations',type=int,default=200);ap.add_argument('--seed',type=int,default=1709)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'review.json').exists():raise ValueError('Do not overwrite a model review')
    captures=[load(p,post_stop_s=2.) for p in a.captures]
    query=json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:raise ValueError('Complete actual drive snapshot required')
    values={r['name']:r['value'] for r in query['values'] if r['joint']==3 and not r['error']}
    rotor=values['Inertia']*values['Gr']**2;lib,sha=solver(a.output/'solver')
    train=captures[0];q,v=train['q'][:,2],train['v'][:,2];events=observed_events(train)
    moving=abs(v)>.015;critical=first_speed_event(train['t'],v)
    tail=abs(train['t']-critical['time_s'])<=.5 if critical else np.zeros(len(q),bool)
    calls=0;start=time.monotonic()
    def objective(p):
        nonlocal calls
        calls+=1
        try:states=trajectory(lib,train,p,rotor)
        except ValueError:return 1e20
        qr=np.maximum(np.maximum(q-states[:,0],states[:,0]-q-POSITION_CODE),0.)/np.radians(.25)
        vr=np.maximum(np.maximum(v-states[:,1],states[:,1]-v-VELOCITY_CODE),0.)/.03
        residual=qr**2+.4*vr**2
        loss=float(np.mean(residual)+np.mean(residual[moving]))
        if np.any(tail):loss+=2*np.mean(residual[tail])
        return loss+100*constraint_loss(train,states[:,0],states[:,1],events)
    def progress(p,convergence):
        (a.output/'progress.json').write_text(json.dumps(dict(phase='first_capture_training',elapsed_s=time.monotonic()-start,
            objective_evaluations=calls,cost=objective(p),parameters=p.tolist()))+'\n')
    bounds=[(.1,3),(-3,3),(.1,4),(.1,4),(.01,4),(.01,4),(0,20),(-.002,.015)]
    initial=[1.,-.3,1.2,1.5,.8,1.8,.5,0.]
    global_fit=differential_evolution(objective,bounds,x0=initial,maxiter=a.generations,popsize=8,
        seed=a.seed,polish=False,callback=progress)
    local=minimize(objective,global_fit.x,method='Powell',bounds=bounds,options=dict(maxiter=60,ftol=1e-8))
    p=local.x if local.fun<global_fit.fun else global_fit.x
    cases=[];arrays={}
    for index,c in enumerate(captures):
        states=trajectory(lib,c,p,rotor);fine=trajectory(lib,c,p,rotor,step=.0001)
        pq=wire_value(states[:,0],-12.5,12.5,16);pv=wire_value(states[:,1],-10,10,12)
        oq,ov=c['q'][:,2],c['v'][:,2];moving=(abs(ov)>.015)|(abs(pv)>.015)
        q95=float(np.percentile(abs(np.degrees(pq-oq)),95));vrms=float(np.sqrt(np.mean((pv[moving]-ov[moving])**2)))
        peak=abs(float(max(abs(pv)))/float(max(abs(ov)))-1.)
        actual,predicted=first_speed_event(c['t'],ov),first_speed_event(c['t'],pv)
        timing=bool(actual and predicted and actual['direction']==predicted['direction'] and abs(actual['time_s']-predicted['time_s'])<=.1)
        repeated=compare_events(c['t'],pv,observed_events(c));allrepeated=bool(repeated) and all(e['direction_time_and_peak_matched'] for e in repeated)
        dq=float(max(abs(np.degrees(states[:,0]-fine[:,0]))));dv=float(max(abs(states[:,1]-fine[:,1])));numeric=dq<.05 and dv<.005
        entry=dict(capture=c['folder'],held_out=index>0,source_prefix_sha256=c['source_sha256'],
            position_error_deg_p95=q95,moving_velocity_rms_rad_s=vrms,relative_peak_speed_error=peak,
            actual_first_speed_event=actual,predicted_first_speed_event=predicted,fault_direction_and_time_matched=timing,
            repeated_events=repeated,all_repeated_breakaways_matched=allrepeated,
            step_refinement_position_difference_deg=dq,step_refinement_velocity_difference_rad_s=dv,
            numerical_refinement_passed=numeric,
            accurate_fault_reproduction_passed=bool(q95<=.75 and vrms<=.03 and peak<=.2 and timing and allrepeated and numeric))
        cases.append(entry);arrays.update({f'case{index}_'+k:v for k,v in dict(t=c['t'],original_q3=oq,original_v3=ov,predicted_q3=pq,predicted_v3=pv).items()})
        print(json.dumps({k:v for k,v in entry.items() if k!='repeated_events'}),flush=True)
    sources={}
    for name in ('fit_hybrid_friction_model.py','hybrid_friction_integration.py','offline_hybrid_friction_solver.cpp',
                 'check_hybrid_friction.py','fit_timed_friction_model.py','breakaway_event_metrics.py'):
        source=Path(__file__).with_name(name);dest=a.output/'source'/name;dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,dest);sources[str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    report=dict(model='Set-valued hard stiction; instantaneous drop to kinetic resistance; separate direction thresholds',
        hardware_commands_issued=False,original_observations_modified=False,observed_state_forcing_after_initialization=False,
        training_capture=train['folder'],held_out_cases_are_not_used_for_selection=True,parameters=p.tolist(),parameter_order=PARAMETER_ORDER,
        reflected_rotor_inertia_assumption_kg_m2=rotor,global_optimizer_success=bool(global_fit.success),
        local_optimizer_success=bool(local.success),elapsed_s=time.monotonic()-start,objective_evaluations=calls,
        cases=cases,all_accurate_fault_reproduction_passed=all(e['accurate_fault_reproduction_passed'] for e in cases),
        cause_identified=False,repair_validated=False,hardware_trial_allowed=False,source_sha256=sources,
        solver_sha256=sha,limitations=['A failed optimizer run does not disprove every parameterization of this physical hypothesis.',
            'Other axes are approximated as fixed; nominal gravity and identified rotor inertia are conditional.',
            'Host command completion is not motor application time.',
            'Instantaneous kinetic weakening is a hypothesis, not a measured internal drive state.',
            'This fits the actuator under original commands; it is not yet a closed-loop repaired-controller validation.'])
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.output/'rollout_arrays.npz',**arrays)


if __name__=='__main__':main()
