#!/usr/bin/env python3
"""Conditional autonomous J3 rollout on held-out real start events.

J3 q/v evolve freely after one initial measured state. Other joints, nominal
coupling, gravity and support remain exogenous recorded inputs. This tests a
local effective friction model, not full-arm control or contact identification.
The baseline must reproduce withheld starts before candidate effects are useful.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts'),str(PACKAGE.parents[1]/'tools')]
from audit_native_actuator_response import wire_value
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_limit_guard import ContinuousLimitGuard
from check_continuous_load_hardware import old_controller


def rollout(x,parameters,kinetic,candidate=False):
    mass_scale,fs=parameters
    q=x['q'][:,0].copy();v=x['v'][:,0].copy();budget=np.zeros(len(q));positions=[q.copy()];speeds=[v.copy()]
    for k in range(x['p'].shape[1]-1):
        h=x['dt'][:,k]/20
        ff=x['ff'][:,k].copy()
        if candidate:
            vr=x['refv'][:,k];sgn=np.sign(vr);blend=np.tanh(abs(vr)/.02)
            gate=np.tanh(np.maximum(sgn*(vr-v),0.)/.08)
            boost=.4*np.exp(-(v/.05)**2)
            peak=x['inward_guard'][:,k]*sgn*blend*(.9*1.74+boost)
            envelope=12.*abs(vr)/2.
            legacy_dynamic=x['legacy_guard'][:,k]*np.clip((.6*1.74-.375)*np.tanh(vr/.02),-envelope,envelope)
            legacy=legacy_dynamic+blend*x['static'][:,k]
            target=legacy+gate*(peak-legacy)
            budget=np.sign(target)*np.minimum(abs(target),np.maximum(0.,budget*np.sign(target))+8*x['dt'][:,k])
            inherited=np.maximum(0.,x['carried'][:,k]*np.sign(budget))
            added=np.sign(budget)*np.maximum(abs(budget)-inherited,0.)-blend*x['static'][:,k]
            ff=wire_value(x['ff_raw'][:,k]+added-x['assist'][:,k],-28,28,12)
        m=x['mass'][:,k]*mass_scale;kp=x['kp'][:,k];kd=x['kd'][:,k]
        load=x['load'][:,k];coupling=x['coupling'][:,k]
        for _ in range(20):
            force=kp*(x['p'][:,k]-q)+kd*x['vr'][:,k]+ff-load-coupling
            rhs=m*v+h*force;den=m+h*kd+h*h*kp
            stuck=(abs(v)<.01)&(abs(force)<=fs)
            nextv=np.sign(rhs)*np.maximum(abs(rhs)-h*kinetic,0.)/den
            v=np.where(stuck,0.,nextv);q=q+h*v
        positions.append(q.copy());speeds.append(v.copy())
    return np.array(positions).T,np.array(speeds).T


def metrics(q,v,x):
    onset=[]
    for i in range(len(q)):
        moving=x['direction'][i]*v[i]>.04
        persistent=np.flatnonzero(np.convolve(moving.astype(int),np.ones(3,dtype=int),'valid')==3)
        onset.append(float(x['time'][i,persistent[0]]) if len(persistent) else None)
    actual=x['onset'];valid=np.array([a is not None and b is not None for a,b in zip(onset,actual)])
    errors=[abs(a-b) for a,b in zip(onset,actual) if a is not None and b is not None]
    return dict(events=len(q),q_rmse_deg=float(np.degrees(np.sqrt(np.mean((q-x['q'])**2)))),
        velocity_rmse_rad_s=float(np.sqrt(np.mean((v-x['v'])**2))),
        reproduced_onsets=int(sum(valid)),onset_abs_error_p50_s=float(np.median(errors)) if errors else None,
        onset_delay_p50_s=float(np.median([a for a in onset if a is not None])) if any(a is not None for a in onset) else None,
        reference_error_p95_deg=float(np.degrees(np.percentile(abs(q-x['refp']),95))),
        peak_speed_rad_s=float(abs(v).max()),
        acceleration_abs_p95_peak_rad_s2=np.percentile(abs(np.diff(v,axis=1)/x['dt']),[95,100]).tolist(),
        predicted_onsets=onset,observed_onsets=actual.tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--identification',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    ident=json.loads((args.identification/'identification.json').read_text());d=np.load(args.identification/'trace.npz')
    joint=ident['joints']['J3'];w=np.array(joint['kinetic_fit_parameters']);events=[]
    for e in joint['stalls']:
        a=e['index'];n=41;b=a+n
        if (e['near_static'] and e['onset_delay_s'] is not None and e['onset_delay_s']<.7
            and b<len(d['t']) and np.all(d['healthy'][a:b]) and d['episode'][a]==d['episode'][b-1]
            and np.all(e['direction']*d['reference_v'][a:b,2]>0)):
            events.append(e)
    # Feedback at i precedes command i. The command therefore drives the
    # forward interval [feedback i, feedback i+1], never the interval before i.
    starts=np.array([e['index'] for e in events]);ix=starts[:,None]+np.arange(41);src=ix
    guard=old_controller()._continuous_guard
    lower,upper=guard.weights(d['q'][src]);vref=d['reference_v'][src]
    weight=np.maximum(lower*(1-np.tanh(np.maximum(vref,0.)/.02)),upper*(1-np.tanh(np.maximum(-vref,0.)/.02)))
    x=dict(q=d['q'][ix,2],v=d['v'][ix,2],refp=d['reference_p'][ix,2],refv=vref[:,:,2],
        p=wire_value(d['p'][src,2],-12.5,12.5,16),vr=wire_value(d['vr'][src,2],-10,10,12),
        kp=wire_value(d['kp'][src,2],0,500,12),kd=wire_value(np.clip(d['kd'][src,2],0,5),0,5,12),
        ff=wire_value(d['ff'][src,2],-28,28,12),ff_raw=d['ff'][src,2],mass=d['mass'][ix,2,2],
        coupling=d['dynamic'][ix,2]-d['mass'][ix,2,2]*d['acc'][ix,2],
        load=w[0]*d['gravity'][ix,2]+w[1],dt=np.diff(d['t'][ix],axis=1),
        inward_guard=np.min(1.-weight,axis=2),legacy_guard=d['guard_scale'][src,2],
        assist=d['assist'][src,2],static=d['static'][src,2],
        carried=d['carried'][src,2],direction=np.array([e['direction'] for e in events]),
        time=d['t'][ix]-d['t'][starts,None],onset=np.array([e['onset_delay_s'] for e in events]))
    episodes=d['episode'][starts];train=episodes==0
    subset=lambda mask:{k:v[mask] for k,v in x.items()}
    grid=[]
    for m in [.5,1.,2.,4.,8.]:
        for fs in [w[2],2.,2.25,2.5,2.75,3.]:
            q,v=rollout(subset(train),(m,fs),w[2]);truth=subset(train)
            loss=float(np.mean((q-truth['q'])**2)+.0025*np.mean((v-truth['v'])**2))
            grid.append(dict(mass_scale=m,static_nm=float(fs),loss=loss))
    best=min(grid,key=lambda z:z['loss']);params=(best['mass_scale'],best['static_nm']);results=[]
    for ep in range(3):
        local=subset(episodes==ep)
        baseline=metrics(*rollout(local,params,w[2]),local)
        candidate=metrics(*rollout(local,params,w[2],True),local)
        results.append(dict(episode=f'ep_{ep:04d}.h5',held_out=ep>0,baseline=baseline,candidate=candidate))
    reproduced=all(r['baseline']['q_rmse_deg']<1. and r['baseline']['onset_abs_error_p50_s'] is not None
        and r['baseline']['onset_abs_error_p50_s']<.08
        and r['baseline']['reproduced_onsets']>=.8*r['baseline']['events'] for r in results[1:])
    stress=[];local=subset(episodes>0)
    for mass_scale in [.5,1.,2.]:
        for friction_scale in [.8,1.,1.2]:
            for load_error in [-.3,0.,.3]:
                case={**local,'load':local['load']+load_error};r={}
                for mode in ['baseline','candidate']:
                    q,v=rollout(case,(mass_scale,params[1]*friction_scale),w[2]*friction_scale,mode=='candidate')
                    r[mode]=metrics(q,v,case)
                stress.append(dict(mass_scale=mass_scale,friction_scale=friction_scale,load_error_nm=load_error,**r))
    report=dict(offline_only=True,robot_accessed=False,baseline_reproduced_on_held_out=reproduced,
        physical_fix_validated=False,selected_parameters=best,training_grid=grid,results=results,
        events=events,stress=stress,limitations=[
            'One autonomous J3 degree of freedom; measured other joints and nominal coupling/load are exogenous.',
            'No per-event or held-out parameter fitting. Initial state is measured once; J3 q/v are never reset.',
            'Candidate force change is conditional on recorded support/static/carried terms, not full controller rollout.',
            'Candidate metrics cannot prove improvement when the baseline onset reproduction gate fails.',
            'Effective static resistance, load error, unobserved contact and actuator filtering are not uniquely separated.'])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ['baseline_reproduced_on_held_out','selected_parameters','results']},indent=2))


if __name__=='__main__':main()
