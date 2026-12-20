#!/usr/bin/env python3
"""Revisit slip weakening/rest recovery with exact original SDK epochs.

Initialize the one latent strength state from original PRECEDING observations,
then evolve only model q/v/strength. No measured-state resets during validation.
This hypothesis is not an approved physical plant or a controller repair.
"""
import argparse
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

from fit_timed_friction_model import load, POSITION_CODE, VELOCITY_CODE
from forward_fit_bristle_model import first_speed_event
from audit_native_actuator_response import wire_value


def preceding_history(capture):
    folder=Path(capture['folder']); path=folder/'native_observations.csv'
    if not path.exists(): path=folder/'raw.csv'
    ns=[];q=[];initial=int(capture['ns'][0])
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if None in r: continue
            epoch=int(r['feedback_decoded_time_lower_ns3'])
            if epoch>initial: break
            if r['feedback_complete']!='1' or r['observation_current']!='1' or epoch<=0:
                ns=[];q=[];continue
            if ns and (epoch<=ns[-1] or epoch-ns[-1]>100000000): ns=[];q=[]
            ns.append(epoch);q.append(float(r['feedback_raw_position3']))
    ns=np.array(ns,dtype=np.int64);q=np.array(q)
    if len(ns)<2 or ns[-1]!=initial: raise ValueError('A continuous original pre-sampling history is required')
    keep=ns>=initial-60000000000
    return dict(ns=ns[keep],q=q[keep],source_path=str(path.resolve()))


def initial_strength(history,recovery,slip):
    dt=np.diff(history['ns'])*1e-9;dq=abs(np.diff(history['q']))
    lam=dt/recovery+dq/slip
    # Exact composition of the affine interval updates, using a backward
    # cumulative sum to avoid subtracting nearly equal large exponents.
    suffix=np.r_[np.cumsum(lam[::-1])[::-1][1:],0.]
    low=float(np.sum((dt/recovery)/lam*(-np.expm1(-lam))*np.exp(-suffix)))
    width=float(np.exp(-np.sum(lam)))
    return low+.5*width,width


def solver(folder):
    source=Path(__file__).with_name('offline_strength_history_solver.cpp');sha=hashlib.sha256(source.read_bytes()).hexdigest()
    folder.mkdir(parents=True,exist_ok=True);path=folder/(sha+'.so')
    if not path.exists(): subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(path)],check=True)
    lib=ctypes.CDLL(str(path.resolve()));ptr=ctypes.POINTER(ctypes.c_double)
    lib.strength_history_rollout.argtypes=[ctypes.c_int,ptr,ctypes.c_int,ptr,ptr,ptr,ctypes.c_double,ptr]
    lib.strength_history_rollout.restype=ctypes.c_int
    return lib,sha


def trajectory(lib,capture,history,parameters,rotor,step=.0002,freeze_strength=False):
    scale,bias,fc,ep,en,viscous,recovery,slip,delay=parameters
    strength,uncertainty=initial_strength(history,recovery,slip)
    if freeze_strength: strength=1.;slip=1e30
    q0=capture['q'][0,2]+POSITION_CODE/2;v0=capture['v'][0,2]+VELOCITY_CODE/2
    if abs(v0)<2e-6:v0=0.
    constants=np.ascontiguousarray([capture['mass'][0,2,2]*scale+rotor,q0,v0,capture['q'][0,2],
        *capture['gravity_coefficients'],bias,fc,ep,en,viscous,recovery,slip,strength])
    epochs=np.ascontiguousarray(capture['t']);ct=np.ascontiguousarray(capture['command_t']+delay)
    commands=np.ascontiguousarray(capture['command']);out=np.empty((len(epochs),3));ptr=ctypes.POINTER(ctypes.c_double)
    def address(v):return v.ctypes.data_as(ptr)
    result=lib.strength_history_rollout(len(epochs),address(epochs),len(ct),address(ct),address(commands),address(constants),step,address(out))
    if result:raise ValueError('Offline strength-history numerical failure '+str(result))
    return out,strength,uncertainty


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures',type=Path,nargs='+',required=True);ap.add_argument('--query',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--generations',type=int,default=100)
    ap.add_argument('--event-constraints',action='store_true')
    ap.add_argument('--seed-review',type=Path)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);captures=[load(p,post_stop_s=2.) for p in a.captures]
    histories=[preceding_history(c) for c in captures];lib,sha=solver(a.output/'solver')
    query=json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:raise ValueError('Complete driver snapshot required')
    values={r['name']:r['value'] for r in query['values'] if r['joint']==3 and not r['error']}
    rotor=values['Inertia']*values['Gr']**2;train=captures[0];t=train['t'];q=train['q'][:,2];v=train['v'][:,2]
    fault=abs(t-train['original_first_stop_s'])<=.5;moving=abs(v)>.015;calls=0;start=time.monotonic()
    from breakaway_event_metrics import observed_events,compare_events,constraint_loss
    events=observed_events(train)
    def objective(p):
        nonlocal calls
        calls+=1
        try: states,_,_=trajectory(lib,train,histories[0],p,rotor)
        except ValueError:return 1e20
        qr=np.maximum(np.maximum(q-states[:,0],states[:,0]-q-POSITION_CODE),0.)/np.radians(.25)
        vr=np.maximum(np.maximum(v-states[:,1],states[:,1]-v-VELOCITY_CODE),0.)/.03
        residual=qr**2+.4*vr**2
        loss=float(np.mean(residual)+np.mean(residual[moving])+2*np.mean(residual[fault]))
        if a.event_constraints:loss+=100*constraint_loss(train,states[:,0],states[:,1],events)
        return loss
    bounds=[(.1,3.),(-3.,3.),(.2,3.),(.01,4.),(.01,4.),(0.,20.),(.02,10.),(.00005,.02),(-.002,.015)]
    def progress(p,convergence):
        (a.output/'progress.json').write_text(json.dumps(dict(phase='fit_first_capture_only',cost=objective(p),evaluations=calls,elapsed_s=time.monotonic()-start,parameters=p.tolist()))+'\n')
        return False
    initial=(json.loads(a.seed_review.read_text())['parameters'] if a.seed_review else [.7,-.3,1.5,1.,1.5,0.,.5,.001,0.])
    result=differential_evolution(objective,bounds,x0=initial,maxiter=a.generations,popsize=7,seed=1709,polish=False,callback=progress)
    local=minimize(objective,result.x,method='Powell',bounds=bounds,options=dict(maxiter=40,ftol=1e-7))
    parameters=local.x if local.fun<result.fun else result.x;cases=[];arrays={}
    for i,(c,h) in enumerate(zip(captures,histories)):
        states,s0,uncertainty=trajectory(lib,c,h,parameters,rotor);fine,_,_=trajectory(lib,c,h,parameters,rotor,step=.0001)
        pq=wire_value(states[:,0],-12.5,12.5,16);pv=wire_value(states[:,1],-10.,10.,12);rawq,rawv=c['q'][:,2],c['v'][:,2]
        moving=(abs(pv)>.015)|(abs(rawv)>.015);q95=float(np.percentile(abs(np.degrees(pq-rawq)),95));vrms=float(np.sqrt(np.mean((pv[moving]-rawv[moving])**2)))
        peakerror=abs(float(max(abs(pv)))/float(max(abs(rawv)))-1.);actual=first_speed_event(c['t'],rawv);predicted=first_speed_event(c['t'],pv)
        match=bool(actual and predicted and actual['direction']==predicted['direction'] and abs(actual['time_s']-predicted['time_s'])<=.1)
        repeated=compare_events(c['t'],pv,observed_events(c));repeat_match=bool(repeated) and all(e['direction_time_and_peak_matched'] for e in repeated)
        dq=float(max(abs(np.degrees(states[:,0]-fine[:,0]))));dv=float(max(abs(states[:,1]-fine[:,1])));numeric=dq<.05 and dv<.005
        cases.append(dict(capture=c['folder'],held_out=i>0,original_prefix_sha256=c['source_sha256'],
            position_error_deg_p95=q95,moving_velocity_rms_rad_s=vrms,relative_peak_speed_error=peakerror,
            actual_first_speed_event=actual,predicted_first_speed_event=predicted,fault_direction_and_time_matched=match,
            initial_latent_strength_from_preceding_original_history=s0,initial_strength_uncertainty_from_unknown_history_start=uncertainty,
            step_refinement_position_difference_deg=dq,step_refinement_velocity_difference_rad_s=dv,numerical_refinement_passed=numeric,
            repeated_breakaway_events=repeated,all_repeated_breakaways_matched=repeat_match,
            accurate_fault_reproduction_passed=bool(q95<=.75 and vrms<=.03 and peakerror<=.2 and match and numeric and repeat_match)))
        arrays.update({f'case{i}_'+k:value for k,value in dict(t=c['t'],original_q3=rawq,original_v3=rawv,predicted_q3=pq,predicted_v3=pv,latent_strength=states[:,2]).items()})
        print(json.dumps(cases[-1]),flush=True)
    report=dict(hardware_commands_issued=False,observations_modified=False,measured_state_forcing_after_initialization=False,
        parameters=parameters.tolist(),parameter_order=['link_inertia_scale','load_bias_nm','kinetic_nm','positive_strength_excess_nm','negative_strength_excess_nm','viscous_nm_s_rad','strength_recovery_s','strength_slip_distance_rad','host_alignment_offset_s'],
        training_capture=train['folder'],cases=cases,all_accurate_fault_reproduction_passed=all(c['accurate_fault_reproduction_passed'] for c in cases),
        cause_identified=False,repair_validated=False,hardware_trial_allowed=False,event_constraints_used=a.event_constraints,
        training_repeated_breakaway_events=events,global_fit_success=bool(result.success),local_fit_success=bool(local.success),
        elapsed_s=time.monotonic()-start,objective_evaluations=calls,solver_source_sha256=sha,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Prehistory initializes a latent hypothesis from original displacement; it is not an observed friction state.',
            'The initial-strength interval covers an unknown starting strength, not encoder quantization or unknown micro-slip.',
            'Drive-estimated rotor inertia and nominal link load are conditional assumptions.',
            'The fitted strength state weakens with slip and recovers at rest; its physical origin is not independently measured.',
            'All observations are unchanged; no fitted state replaces a recording.',
            'The captures are reused for development; no fresh blinded physical validation exists.',
            'Even an accepted plant replay requires closed-loop controller and repair ablation before hardware.'])
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.output/'rollout_arrays.npz',**arrays)


if __name__=='__main__':main()
