#!/usr/bin/env python3
"""Test moving resistance weakening on original force intervals, offline only.

Select the velocity width using historical capture1 and new legs1-4. Freeze
all coefficients before checking historical captures2-4 and new legs5-8.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from fit_timed_friction_model import load,POSITION_CODE,VELOCITY_CODE
from fit_spatial_hybrid_model import training_prefix


def features(c,rotor,width):
    t,q,v=c['t'],c['q'][:,2],c['v'][:,2];x=[];y=[];windows=[];last=-1
    for begin in range(len(t)):
        if begin<last:continue
        end=int(np.searchsorted(t,t[begin]+.08))
        if end>=len(t):break
        d=np.sign(q[end]-q[begin]);vv=v[begin:end+1]+VELOCITY_CODE/2;dt=np.diff(t[begin:end+1]);duration=t[end]-t[begin]
        if (abs(q[end]-q[begin])<4*POSITION_CODE or np.mean(d*vv>.007)<.75 or np.any(d*vv<-.007)
                or max(dt)>.04 or np.max(abs(c['v'][begin:end+1][:,[0,1,3,4,5]]))>.04):continue
        def mean(values):return np.sum(.5*(values[:-1]+values[1:])*dt)/duration
        mass=.5*(c['mass'][begin]+c['mass'][end]);dv=(c['v'][end]-c['v'][begin])/duration
        weak=d*mean(np.exp(-(vv/width)**2))
        x.append([mass[2]@dv,1.,d,mean(vv),weak])
        y.append(mean(c['tau'][begin:end+1,2]-c['nonlinear'][begin:end+1,2])-rotor*dv[2])
        windows.append([begin,end]);last=end
    return np.array(x),np.array(y),windows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures',type=Path,nargs='+',required=True);ap.add_argument('--query',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cs=[load(p,post_stop_s=2.) for p in a.captures]
    with (a.captures[-1]/'raw.csv').open() as f:split=next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(f) if r['phase']=='sampling' and r['leg']=='4')
    train=[cs[0],training_prefix(cs[-1],split)]
    query=json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:raise ValueError('Complete actual drive readback required')
    values={r['name']:r['value'] for r in query['values'] if r['joint']==3 and not r['error']};rotor=values['Inertia']*values['Gr']**2
    fits=[]
    for width in (0,.005,.01,.02,.04,.08,.16):
        chunks=[features(c,rotor,width or .02) for c in train];columns=5 if width else 4
        x=np.concatenate([xx[:,:columns]/np.sqrt(len(y)) for xx,y,_ in chunks]);y=np.concatenate([yy/np.sqrt(len(yy)) for _,yy,_ in chunks])
        scale=np.maximum(np.linalg.norm(x,axis=0),1e-12);lo=np.array([.1,-3,.1,0,0])[:columns];hi=np.array([3,3,4,20,4])[:columns]
        fit=lsq_linear(x/scale,y,bounds=(lo*scale,hi*scale),tol=1e-12);p=fit.x/scale
        fits.append(dict(width_rad_s=width,coefficients=p.tolist(),success=bool(fit.success),training_cost=float(np.mean((x@p-y)**2))))
    baseline=fits[0];selected=min(fits[1:],key=lambda f:f['training_cost']);cases=[]
    for i,c in enumerate(cs):
        partitions=[('training_first_four_legs',training_prefix(c,split)),('held_out_last_four_legs',c)] if i==len(cs)-1 else [('training' if i==0 else 'held_out',c)]
        for partition,view in partitions:
            x,y,windows=features(view,rotor,selected['width_rad_s'])
            if partition=='held_out_last_four_legs':
                keep=np.array([view['ns'][b]>=split for b,e in windows]);x,y=x[keep],y[keep];windows=[w for w,k in zip(windows,keep) if k]
            base=y-x[:,:4]@baseline['coefficients'];residual=y-x@selected['coefficients']
            brms=float(np.sqrt(np.mean(base**2)));rms=float(np.sqrt(np.mean(residual**2)))
            cases.append(dict(capture=c['folder'],partition=partition,windows=windows,window_count=len(y),
                baseline_rms_nm=brms,weakening_rms_nm=rms,fractional_rms_improvement=1-rms/brms,
                minimum20percent_improvement=rms<=.8*brms))
    held=[c for c in cases if c['partition'].startswith('held_out')]
    report=dict(hardware_commands_issued=False,observations_modified=False,original_values_interpolated=False,
        force_feature_screen_only=True,physical_cause_identified=False,repair_validated=False,
        moving_weakening_supported=all(c['minimum20percent_improvement'] for c in held),
        equation='tau-NLE=scale*M*delta_v/T+rotor*delta_v3/T+bias+Fc*sign(v)+B*v+E*sign(v)*exp(-(v/width)^2)',
        coefficient_order=['link_inertia_scale','effective_load_bias_nm','kinetic_nm','viscous_nm_s_rad','kinetic_weakening_excess_nm'],
        selected=selected,baseline=baseline,training_grid=fits,cases=cases,
        limitations=['Inverse-force improvement is not independently evolving fault reproduction.',
            'Nominal mass/NLE and current-derived torque are conditional; no physical torque sensor is asserted.',
            'Velocity code centres are latent feature estimates, not edits to original observations.',
            'The captures have been inspected during diagnosis and are not statistically blinded validation.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(selected=selected,supported=report['moving_weakening_supported'],cases=[{k:v for k,v in c.items() if k!='windows'} for c in cases]),indent=2))


if __name__=='__main__':main()
