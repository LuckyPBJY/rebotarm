#!/usr/bin/env python3
"""Identify a conditional force seed from DECLARED training partitions only.

This inverse calculation is not fault reproduction. It initializes a forward
model that must then pass separate untouched trajectory/event validation.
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
from breakaway_event_metrics import observed_events
from hybrid_friction_integration import AGING_PARAMETER_ORDER


def features(c,rotor,frequencies,recovery):
    t,q,v=c['t'],c['q'][:,2],c['v'][:,2]
    angular=np.c_[np.cos(frequencies[0]*q),np.sin(frequencies[0]*q),
        np.cos(frequencies[1]*q),np.sin(frequencies[1]*q)]
    moving=[];static=[];last=-1
    for begin in range(len(t)):
        if begin<last:continue
        end=int(np.searchsorted(t,t[begin]+.08))
        if end>=len(t):break
        direction=np.sign(q[end]-q[begin]);vv=v[begin:end+1];dt=np.diff(t[begin:end+1]);elapsed=t[end]-t[begin]
        if (abs(q[end]-q[begin])<4*POSITION_CODE or np.mean(direction*vv>.007)<.75
                or np.any(direction*vv<-.007) or max(dt)>.04
                or np.max(abs(c['v'][begin:end+1][:,[0,1,3,4,5]]))>.04):continue
        def mean(values):return np.sum(.5*(values[:-1]+values[1:])*dt.reshape((-1,)+(1,)*(values.ndim-1)),axis=0)/elapsed
        mass=.5*(c['mass'][begin]+c['mass'][end]);dv=(c['v'][end]-c['v'][begin])/elapsed
        target=float(mean(c['tau'][begin:end+1,2]-c['nonlinear'][begin:end+1,2])-rotor*dv[2])
        row=np.r_[mass[2]@dv,1.,direction,float(mean(vv+VELOCITY_CODE/2)),mean(angular[begin:end+1]),0.,0.,0.,0.]
        moving.append(dict(original_begin=begin,original_end=end,x=row.tolist(),y=target));last=end
    for event in observed_events(c):
        end=event['preceding_quiet_row']
        while end>=0 and abs(v[end])>.0075:end-=1
        if end<0 or t[event['preceding_quiet_row']]-t[end]>.2:continue
        begin=end
        while (begin>0 and abs(v[begin-1])<=.0075 and abs(q[begin-1]-q[end])<=2*POSITION_CODE+2e-6
                and t[begin]-t[begin-1]<.03):begin-=1
        d=event['direction'];force=c['tau'][:,2]-c['nonlinear'][:,2]
        index=max(range(begin,end+1),key=lambda j:d*force[j]);duration=float(t[index]-t[begin])
        aged=1.-np.exp(-duration/recovery)
        row=np.r_[0.,1.,d,0.,angular[index],d if d>0 else 0.,d if d<0 else 0.,d*aged if d>0 else 0.,d*aged if d<0 else 0.]
        static.append(dict(original_begin=begin,original_end=end,original_effort_index=index,quiet_duration_s=duration,x=row.tolist(),y=float(force[index])))
    return moving,static


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--historical-training',type=Path,required=True);ap.add_argument('--complete-capture',type=Path,required=True)
    ap.add_argument('--query',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    first=load(a.historical_training,post_stop_s=2.);complete=load(a.complete_capture,post_stop_s=2.)
    with (a.complete_capture/'raw.csv').open() as f:
        split=next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(f) if r['phase']=='sampling' and r['leg']=='4')
    training=[first,training_prefix(complete,split)]
    query=json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:raise ValueError('Actual complete driver snapshot required')
    values={r['name']:r['value'] for r in query['values'] if r['joint']==3 and not r['error']}
    rotor=values['Inertia']*values['Gr']**2;frequencies=[values['Gr'],values['Gr']*values['NPP']]
    # Inverse coefficients: Mscale,bias,Fc,B,cos0,sin0,cos1,sin1,Ebase+,Ebase-,Eage+,Eage-.
    low=np.array([.1,-3,.1,0,-1.5,-1.5,-1.5,-1.5,.01,.01,0,0])
    high=np.array([3,3,4,20,1.5,1.5,1.5,1.5,4,4,3,3]);fits=[]
    for recovery in (.03,.06,.12,.25,.5,1.,2.,4.,8.):
        blocks=[features(c,rotor,frequencies,recovery) for c in training]
        x=[];y=[]
        for moving,static in blocks:
            for rows,width in ((moving,.2),(static,.15)):
                weight=1./(width*np.sqrt(len(rows)))
                x.extend(np.array(r['x'])*weight for r in rows);y.extend(r['y']*weight for r in rows)
        x,y=np.array(x),np.array(y);scale=np.maximum(np.linalg.norm(x,axis=0),1e-12)
        result=lsq_linear(x/scale,y,bounds=(low*scale,high*scale),tol=1e-12,max_iter=1000)
        coefficients=result.x/scale
        scores=[]
        for moving,static in blocks:
            def rms(rows):return float(np.sqrt(np.mean([(np.array(r['x'])@coefficients-r['y'])**2 for r in rows])))
            scores.append(dict(moving_windows=len(moving),breakaway_points=len(static),moving_force_rms_nm=rms(moving),static_point_force_rms_nm=rms(static)))
        fits.append(dict(recovery_s=recovery,coefficients=coefficients.tolist(),success=bool(result.success),
            weighted_training_cost=float(np.mean((x@coefficients-y)**2)),condition_number=float(np.linalg.cond(x/scale)),scores=scores,
            original_training_features=blocks))
    selected=min((f for f in fits if f['success']),key=lambda f:f['weighted_training_cost']);b=np.array(selected['coefficients'])
    p=[b[0],b[1],b[2],b[8],b[9],b[3],.008,b[10],b[11],selected['recovery_s'],*b[4:8]]
    report=dict(model='Conditional inverse-force initializer for aging/spatial hybrid rollout',
        parameters=p,parameter_order=AGING_PARAMETER_ORDER+['rotor_cos_nm','rotor_sin_nm','electrical_cos_nm','electrical_sin_nm'],
        selected=selected,training_grid=fits,static_event_points_are_approximate=True,
        historical_training=str(a.historical_training.resolve()),complete_capture_first_four_legs_only=str(a.complete_capture.resolve()),
        complete_capture_exclusive_training_end_decoder_ns=split,frequencies_rad_inverse=frequencies,
        held_out_trajectory_results_used=False,hardware_commands_issued=False,observations_modified=False,
        fault_reproduction_passed=False,cause_identified=False,repair_validated=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Inverse-force regression does not demonstrate independently evolving trajectory reproduction.',
            'Quiet effort points approximate breakaway force and retain sampling/quantization uncertainty.',
            'The observed rest classification is a feature for initialization; forward validation must evolve its own rest state.',
            'Nominal mass/coupling/NLE and current-derived reported torque remain conditional.'])
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(parameters=p,scores=selected['scores'],recovery=selected['recovery_s']),indent=2))


if __name__=='__main__':main()
