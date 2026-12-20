#!/usr/bin/env python3
"""Offline audit of existing episodes and pose-held-out support fits.
No hardware imports, no robot commands, no runtime parameter writes.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import h5py,numpy as np,pinocchio as pin
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_model import gravity_regressor,REGRESSOR_VERSION


def extract(path,urdf_hash):
    info={'source':str(path),'segments':0}
    with h5py.File(path,'r') as f:
        if f.attrs.get('urdf_sha256')!=urdf_hash:
            return {**info,'excluded':'URDF fingerprint mismatch'},[]
        if 'streams/state' in f:s=f['streams/state'];time_key='t_mono_ns';info['layout']='raw'
        else:s=f;time_key='t_state_mono_ns' if 't_state_mono_ns' in f else 't_mono_ns';info['layout']='paired'
        if 'obs/qpos' not in s:return {**info,'excluded':'state fields unavailable'},[]
        q=s['obs/qpos'][:,:6];v=s['obs/qvel'][:,:6];tau=s['obs/qtau'][:,:6];t=s[time_key][:]/1e9
        info['rows']=len(t)
        if not len(t):return info,[]
        ret=s['flags/returning'][:].astype(bool)
        good=(np.isfinite(q).all(axis=1)&np.isfinite(v).all(axis=1)&np.isfinite(tau).all(axis=1)&
              (abs(v).max(axis=1)<.04)&~ret&np.all((q>C.ARM_LOWER+.0873)&(q<C.ARM_UPPER-.0873),axis=1))
        result=[];i=0
        while i<len(good):
            if not good[i]:i+=1;continue
            j=i+1
            while j<len(good) and good[j] and 0<=t[j]-t[j-1]<.1:j+=1
            duration=t[j-1]-t[i]
            if duration>=.3:
                ix=np.where((t>=t[i]+.1)&(t<=t[j-1]-.1))[0]
                if len(ix)>=4 and np.degrees(np.ptp(q[ix],axis=0)).max()<.4 and tau[ix].std(axis=0).max()<.4:
                    prev=np.where((t>=t[i]-2)&(t<t[i]))[0];direction=np.zeros(6)
                    for axis in range(6):
                        moving=prev[abs(v[prev,axis])>.08]
                        if len(moving):direction[axis]=np.sign(v[moving[-1],axis])
                    result.append(dict(source=str(path),session=path.parent.name,start_read_ns=int(round(t[i]*1e9)),
                         duration_s=float(duration),q=np.median(q[ix],axis=0).tolist(),
                         tau=np.median(tau[ix],axis=0).tolist(),tau_std=tau[ix].std(axis=0).tolist(),
                         previous_motion_sign=direction.tolist()))
            i=j
        info['segments']=len(result);info['static_s']=sum(x['duration_s'] for x in result)
        return info,result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[3];datasets=root/'datasets'
    uh=hashlib.sha256(Path(C.DEFAULT_URDF_PATH).read_bytes()).hexdigest();inventory=[];poses=[]
    for path in sorted(datasets.glob('session_20261106_*/*.h5')):
        try:info,p=extract(path,uh);inventory.append(info);poses.extend(p)
        except Exception as e:inventory.append(dict(source=str(path),error=str(e)))
    if len(poses)<10:raise RuntimeError('Insufficient compatible static segments')
    # Pose clusters avoid validation leakage from almost identical configurations.
    centers=[]
    for p in poses:
        q=np.array(p['q']);matches=[i for i,c in enumerate(centers) if np.degrees(abs(q-c)).max()<=3]
        if matches:p['cluster']=matches[0]
        else:p['cluster']=len(centers);centers.append(q)
    pairs=[]
    for i,p in enumerate(poses):
        for j in range(i):
            other=poses[j]
            if p['cluster']!=other['cluster']:continue
            delta=np.degrees(abs(np.array(p['q'])-np.array(other['q']))).max()
            opposite=[k+1 for k,(x,y) in enumerate(zip(p['previous_motion_sign'],other['previous_motion_sign'])) if x*y<0]
            if opposite:pairs.append(dict(first=j,second=i,max_pose_delta_deg=float(delta),opposite_axes=opposite,tau_difference_nm=(np.array(p['tau'])-np.array(other['tau'])).tolist()))
    model=pin.buildModelFromUrdf(C.DEFAULT_URDF_PATH);data=model.createData()
    phi0=np.concatenate([I.toDynamicParameters()[:4] for I in list(model.inertias)[1:]])
    Y=np.array([gravity_regressor(model,data,np.r_[p['q'],0.,0.]) for p in poses]);y=np.array([p['tau'] for p in poses]);direction=np.array([p['previous_motion_sign'] for p in poses])
    # Compare gravity-only with a direction-dependent offset diagnostic. The
    # latter is not a validated static-friction law and is not deployable.
    results={}
    for friction in [False,True]:
        X=Y.reshape(-1,len(phi0))
        if friction:
            F=np.zeros((len(poses),6,6))
            for j in range(6):F[:,j,j]=direction[:,j]
            X=np.c_[X,F.reshape(-1,6)]
        prior=np.r_[phi0,np.zeros(6)] if friction else phi0
        cv=[]
        for fold in range(5):
            test=np.array([p['cluster']%5==fold for p in poses]);train=~test
            if not test.any() or not train.any():continue
            tr=np.repeat(train,6);te=np.repeat(test,6)
            fit=least_squares(lambda b:np.r_[X[tr]@b-y.reshape(-1)[tr],.05*(b-prior)],prior,loss='soft_l1',f_scale=.3)
            err=(X[te]@fit.x-y.reshape(-1)[te]).reshape(-1,6)
            cv.append(dict(fold=fold,heldout_pose_clusters=sorted(set(p['cluster'] for p,m in zip(poses,test) if m)),
                           heldout_segments=int(sum(test)),rmse_nm=np.sqrt(np.mean(err**2,axis=0)).tolist(),p95_abs_nm=np.percentile(abs(err),95,axis=0).tolist()))
        results['gravity_plus_direction_offset' if friction else 'gravity_only']=cv
    report=dict(files=len(inventory),compatible_files=sum('excluded' not in p and 'error' not in p for p in inventory),
                static_segments=len(poses),static_seconds=sum(p['duration_s'] for p in poses),distinct_pose_clusters=len(centers),
                confirmed_repeat_pairs=len(pairs),inventory=inventory,cross_validation=results,
                validated_for_hardware=False,regressor_version=REGRESSOR_VERSION,urdf_sha256=uh,
                notes=['No random-row split: whole pose clusters held out.','Previous motion sign is a friction proxy, not direct force measurement.','No new sampling requested before this audit; no runtime files modified.','Unconstrained first-moment fits are diagnostic only, not physically validated parameters.'])
    (a.output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (a.output/'static_segments.json').write_text(json.dumps(poses,ensure_ascii=False,indent=2)+'\n')
    (a.output/'bidirectional_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['inventory','cross_validation']},ensure_ascii=False,indent=2))
    for name,cv in results.items():print(name,'J2 fold RMSE',[round(c['rmse_nm'][1],3) for c in cv])


if __name__=='__main__':main()
