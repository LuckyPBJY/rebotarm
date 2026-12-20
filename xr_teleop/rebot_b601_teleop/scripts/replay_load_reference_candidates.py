#!/usr/bin/env python3
"""Offline reference experiments using fixed recorded motor feedback.

This does not predict the arm's new motion or torque. All variants see the same
targets, measured states, control periods and explicit stop/resume sequence.
No model/XR/device interfaces are constructed and no source data is modified.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import pinocchio as pin

PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))


def runs(mask):
    z=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(z==1),np.flatnonzero(z==-1)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode',required=True,type=Path);ap.add_argument('--telemetry',required=True,type=Path)
    ap.add_argument('--deps-dir',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--variants',nargs='+')
    args=ap.parse_args();sys.path.insert(0,str(args.deps_dir.resolve()));args.output.mkdir(parents=True,exist_ok=True)
    from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
    from rebot_b601_teleop import config as C
    with h5py.File(args.episode) as f:
        s=f['streams/state'];meta=json.loads(f.attrs['controller_live']);ns=s['t_mono_ns'][:]
        t=(ns-int(f.attrs['start_mono_ns']))/1e9;q=s['obs/qpos'][:,:6];sequence=s['feedback_sequence'][:]
        target=s['action/qpos'][:,:6];recorded=s['cmd/qpos'][:,:6];recorded_v=s['cmd/vel_ff'][:]
        goal=s['target/ee_pos'][:];valid=s['target/valid'][:].astype(bool)
        urdf=Path(f.attrs['urdf_path']);frame=str(f.attrs['ee_frame'])
    with args.telemetry.open() as f:rows=list(csv.DictReader(line for line in f if not line.startswith('#')))
    csv_ns=np.array([int(r['t_mono_ns']) for r in rows]);first=int(np.searchsorted(csv_ns,ns[0]));choices=[]
    csv_q=np.array([[float(r[f'qm{i}']) for i in range(1,7)] for r in rows])
    for shift in range(-4,5):
        ix=(sequence-sequence[0]+first+shift).astype(int)
        if ix[0]>=0 and ix[-1]<len(rows):choices.append((float(np.max(abs(csv_q[ix]-q))),ix))
    error,ix=min(choices,key=lambda x:x[0])
    if error>1e-4:raise ValueError('Telemetry sequence/pose alignment failed')
    dt=np.array([float(rows[i]['dt']) for i in ix]);following=np.array([bool(int(rows[i]['following'])) for i in ix])
    started_holding=not following[0] and any(bool(int(r['following'])) for r in rows[:ix[0]])
    model=pin.buildModelFromUrdf(str(urdf));data=model.createData();fid=model.getFrameId(frame)
    def fk(values):
        result=[]
        for row in values:
            pin.framesForwardKinematics(model,data,np.r_[row,0.,0.]);result.append(data.oMf[fid].translation.copy())
        return np.array(result)
    common=following&valid;continuous=common[1:]&common[:-1]
    end=np.minimum(np.searchsorted(t,t+.2),len(t)-1)
    bad=np.r_[0,np.cumsum(~common)];window=(bad[end+1]-bad[np.arange(len(t))]==0)&(t[end]-t>=.19)
    gd=goal[end]-goal;up=window&(gd[:,2]>.005)
    arrays=dict(t=t,q=q,target=target,goal=goal,active=common,recorded=recorded,recorded_tcp=fk(recorded))
    definitions={
        'time_adaptive':dict(synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2),
        'phase_adaptive':dict(synchronization='phase',target_filter_tau=.04,target_filter_tau_max=.2),
        'time_unfiltered':dict(synchronization='time'),
        'phase_unfiltered':dict(synchronization='phase'),
        'time_tau02':dict(synchronization='time',target_filter_tau=.02),
        'feedback_time':dict(synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2),
        'feedback_phase':dict(synchronization='phase',target_filter_tau=.04,target_filter_tau_max=.2),
        'cartesian_time':dict(synchronization='time'),
        'cartesian_phase':dict(synchronization='phase'),
        'task_acceleration':dict(synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2),
        'task_progress':dict(synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2),
        'task_translation':dict(synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2),
    }
    result={}
    if args.variants:
        unknown=set(args.variants)-definitions.keys()
        if unknown:raise ValueError(f'Unknown variants: {unknown}')
        definitions={n:v for n,v in definitions.items() if n in args.variants}
        if (args.output/'comparison.json').is_file():
            result=json.loads((args.output/'comparison.json').read_text())['comparisons']
            old=np.load(args.output/'comparison_arrays.npz')
            arrays.update({k:old[k] for k in old.files})
    for name,options in definitions.items():
        if name.startswith('task_'):
            from rebot_b601_teleop.task_space_reference_shaper import TaskSpaceReferenceShaper
            shaper=TaskSpaceReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],
                omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,model=model,frame_name=frame,
                direction_guard=name=='task_progress',characteristic_length=.03 if name=='task_translation' else .3,**options)
        else:
            shaper=SynchronizedReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],
                omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,**options)
        shaper.reset(recorded[0]);p=[recorded[0].copy()];v=[recorded_v[0].copy()];acc=[np.zeros(6)];ev=[np.zeros(6)]
        cost=[];factors=[1.];previous_factor=1.;holding=started_holding
        for i in range(1,len(t)):
            if following[i-1] and not following[i]:
                shaper.reset(np.clip(q[i],C.ARM_LOWER,C.ARM_UPPER));holding=True
            elif following[i] and not following[i-1]:
                if holding:shaper.reset(np.clip(q[i],C.ARM_LOWER,C.ARM_UPPER))
                holding=False
            request=target[i].astype(float).copy()
            factor=1.
            if name.startswith('feedback') and following[i]:
                # Exploratory common target progression, not a joint amplitude
                # restriction. Never resets/interpolates measured state.
                tracking=float(np.max(abs(shaper.p-q[i])))/np.radians(2.)
                wanted=.15+.85/(1.+tracking*tracking)
                previous_factor+=-np.expm1(-dt[i]/.1)*(wanted-previous_factor)
                factor=previous_factor
                request=shaper.p+factor*(request-shaper.p)
            elif not following[i]:previous_factor=1.
            if name.startswith('cartesian') and following[i]:
                pin.framesForwardKinematics(model,data,np.r_[request,0.,0.]);desired=data.oMf[fid].copy()
                pin.framesForwardKinematics(model,data,np.r_[shaper.p,0.,0.]);current=data.oMf[fid].copy()
                error=pin.log6(current.actInv(desired)).vector
                jac=pin.computeFrameJacobian(model,data,np.r_[shaper.p,0.,0.],fid,pin.ReferenceFrame.LOCAL)[:,:6].copy()
                # Dimensionless task coordinates,0.3m characteristic length.
                jac[:3]/=.3;error[:3]/=.3
                delta=jac.T@np.linalg.solve(jac@jac.T+1e-6*np.eye(6),error)
                request=np.clip(shaper.p+delta,C.ARM_LOWER,C.ARM_UPPER)
            before=shaper.p.copy();begin=time.perf_counter_ns()
            shaper.step(request,float(dt[i]))
            cost.append((time.perf_counter_ns()-begin)/1e6)
            p.append(shaper.p.copy());v.append((shaper.p-before)/dt[i]);acc.append(shaper.a.copy());ev.append(shaper.v.copy());factors.append(factor)
        p,v,acc,ev=map(np.array,(p,v,acc,ev));xyz=fk(p)
        dz=xyz[end,2]-xyz[:,2];down=up&(dz<-.003)
        gdv=goal[end]-goal;rd=xyz[end]-xyz
        direction=window&(np.linalg.norm(gdv,axis=1)>.005)&(np.linalg.norm(rd,axis=1)>.005)
        opposite=direction&(np.einsum('ij,ij->i',gdv,rd)<0)
        checks=dict(finite=bool(np.isfinite(np.c_[p,v,acc]).all()),
            bounds=bool(np.all((p>=C.ARM_LOWER-1e-9)&(p<=C.ARM_UPPER+1e-9))),
            velocity=bool(np.all(abs(v)<=np.array(meta['shaper_vmax'])+1e-7)),
            acceleration=bool(np.all(abs(acc)<=np.array(meta['shaper_amax'])+1e-7)),
            jerk=bool(np.all(abs(np.diff(acc,axis=0)[continuous]/dt[1:][continuous,None])<=np.array(meta['shaper_jmax'])+1e-5)))
        summary=dict(tcp_target_error_mm_p50_p95_max=np.percentile(np.linalg.norm(xyz[common]-goal[common],axis=1)*1000,[50,95,100]).tolist(),
            fixed_actual_reference_error_mm_p50_p95_max=np.percentile(np.linalg.norm(xyz[common]-fk(q[common]),axis=1)*1000,[50,95,100]).tolist(),
            target_up_reference_down_windows=int(sum(down)),valid_up_windows=int(sum(up)),
            opposite_xyz_windows=int(sum(opposite)),max_reverse_z_mm=float(max(0.,np.max(-dz[up]))*1000),
            runtime_ms_p50_p95_max=np.percentile(cost,[50,95,100]).tolist(),fallback_count=shaper.fallback_count,
            recorded_reference_disagreement_deg_max=float(np.max(abs(np.degrees(p-recorded)))),checks=checks,
            selected_windows=[],feedback_factor_p05_p50_p95=np.percentile(factors,[5,50,95]).tolist())
        for sec in (5.196980945,49.216981351):
            i=int(np.argmin(abs(t-sec)));k=int(np.searchsorted(t,t[i]+.48));
            summary['selected_windows'].append(dict(t_s=float(t[i]),z_delta_mm=float((xyz[k,2]-xyz[i,2])*1000)))
        result[name]=summary;arrays[name]=p;arrays[name+'_tcp']=xyz
        print(name,json.dumps(summary),flush=True)
    report=dict(episode=str(args.episode),comparisons=result,hardware_validated=False,
        limitations=['Recorded feedback fixed: new physical following is not predicted.',
                     'Common feedback target factor is exploratory; not a certified error or torque guarantee.',
                     'Window counts overlap and do not represent independent physical failures.'])
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(args.output/'comparison_arrays.npz',**arrays)


if __name__=='__main__':main()
