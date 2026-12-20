#!/usr/bin/env python3
"""Local adequacy diagnostic, explicitly NOT whole-capture reproduction.

Fit three short windows with one shared inertia and local effective friction
levels. This distinguishes failure of a local transition shape from failure
to predict its state/threshold along a complete trajectory. All three windows
are fitted; none is a held-out physical validation. No hardware is accessed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution,minimize
from fit_timed_friction_model import load,POSITION_CODE,VELOCITY_CODE
from hybrid_friction_integration import solver,trajectory


def window(capture,begin_s,end_s):
    begin=int(np.searchsorted(capture['t'],begin_s));end=int(np.searchsorted(capture['t'],end_s))
    local=dict(capture)
    for key in ('q','v','tau','mass','nonlinear','ns'):local[key]=capture[key][begin:end].copy()
    offset=capture['t'][begin];local['t']=capture['t'][begin:end]-offset
    local['command_t']=capture['command_t']-offset
    delta=local['q'][0,2]-capture['q'][0,2];gc,gs=capture['gravity_coefficients']
    local['gravity_coefficients']=[gc*np.cos(delta)+gs*np.sin(delta),-gc*np.sin(delta)+gs*np.cos(delta)]
    if abs(local['v'][0,2]+VELOCITY_CODE/2)>.01:raise ValueError('Declared local start must be near stationary')
    return local,begin,end


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    c=load(a.capture,post_stop_s=2.);lib,sha=solver(a.output/'solver')
    definitions=[(8.60,1,2.387457943402457),(23.93025,-1,3.32530491259509),(49.42025,-1,2.9759158384187985)]
    locals=[]
    for peak,direction,force in definitions:
        local,begin,end=window(c,peak-.35,peak+.4);locals.append((local,begin,end))
    def run(index,p,step=.0003):
        local,_,_=locals[index];direction=definitions[index][1]
        fc,fs=p[1+2*index:3+2*index]
        params=[p[0],0,fc,fc,fs-fc if direction>0 else 0,fs-fc if direction<0 else 0,0,p[-1]]
        return trajectory(lib,local,params,.04171579203102738,step)
    def objective(p):
        loss=0.
        for index,(local,_,_) in enumerate(locals):
            fc,fs=p[1+2*index:3+2*index]
            if fc>fs:return 1e10+(fc-fs)*1e6
            try:states=run(index,p)
            except ValueError:return 1e20
            q,v=local['q'][:,2],local['v'][:,2]
            qr=np.maximum(np.maximum(q-states[:,0],states[:,0]-q-POSITION_CODE),0)/np.radians(.1)
            vr=np.maximum(np.maximum(v-states[:,1],states[:,1]-v-VELOCITY_CODE),0)/.02
            moving=abs(v)>.015
            loss+=np.mean(qr**2+vr**2)+np.mean(vr[moving]**2)
        return float(loss/len(locals))
    bounds=[(.1,2.5)];initial=[.86]
    for peak,direction,force in definitions:
        bounds.extend([(.1,3),(force-.3,force+.3)]);initial.extend([1.34 if direction>0 else 1.90,force])
    bounds.append((-.005,.015));initial.append(0)
    fit=differential_evolution(objective,bounds,x0=initial,maxiter=120,popsize=7,seed=1811,polish=False)
    localfit=minimize(objective,fit.x,method='Powell',bounds=bounds,options=dict(maxiter=30,ftol=1e-8))
    p=localfit.x if localfit.fun<fit.fun else fit.x;cases=[];arrays={}
    for index,(local,begin,end) in enumerate(locals):
        states=run(index,p);fine=run(index,p,.0001);v=local['v'][:,2];q=local['q'][:,2];moving=abs(v)>.015
        dq=float(np.percentile(abs(np.degrees(states[:,0]-q)),95));dv=float(np.sqrt(np.mean((states[moving,1]-v[moving])**2)))
        peakerror=abs(float(max(abs(states[:,1])))/float(max(abs(v)))-1)
        cases.append(dict(original_begin_index=begin,original_end_index=end-1,initial_global_s=float(c['t'][begin]),
            peak_global_s=definitions[index][0],effective_kinetic_effort_nm=float(p[1+2*index]),
            effective_static_effort_nm=float(p[2+2*index]),position_error_deg_p95=dq,moving_velocity_rms_rad_s=dv,
            relative_peak_speed_error=peakerror,predicted_peak_rad_s=float(max(abs(states[:,1]))),
            observed_peak_rad_s=float(max(abs(v))),local_shape_matched=bool(dq<=.25 and dv<=.03 and peakerror<=.2),
            refinement_max_position_deg=float(max(abs(np.degrees(states[:,0]-fine[:,0])))),
            refinement_max_velocity_rad_s=float(max(abs(states[:,1]-fine[:,1])))))
        arrays.update({f'case{index}_'+k:value for k,value in dict(t=local['t']+c['t'][begin],original_q=q,original_v=v,predicted_q=states[:,0],predicted_v=states[:,1]).items()})
    report=dict(local_adequacy_diagnostic_only=True,whole_capture_reproduction=False,
        physical_qualification_allowed=False,cause_identified=False,repair_validated=False,hardware_commands_issued=False,
        original_states_modified=False,local_initializations=3,local_effective_friction_levels_fitted_to_each_window=True,
        parameters=p.tolist(),shared_link_inertia_scale=float(p[0]),shared_host_alignment_offset_s=float(p[-1]),
        all_three_local_shapes_matched=all(c['local_shape_matched'] for c in cases),cases=cases,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),solver_sha256=sha,
        limitations=['All windows and their force priors are selected using known events; this cannot qualify prediction of the whole sequence.',
            'Local effective friction absorbs load bias and unmodeled effects; it is not a physical friction measurement.',
            'One local reinitialization per window must never be used as evidence of whole-capture reproduction.'])
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.output/'arrays.npz',**arrays)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
