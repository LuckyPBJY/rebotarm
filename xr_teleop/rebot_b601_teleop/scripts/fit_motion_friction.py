#!/usr/bin/env python3
"""Offline conservative kinetic-friction candidate; no device construction.

Use actual timestamps and local velocity slopes only for derived acceleration.
Do not rewrite/interpolate recorded observations. Fit gravity scale/offset as
nuisance variables; they are not exported as a new physical gravity model.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import h5py,numpy as np,pinocchio as pin
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C


def fit(X,y):
    return least_squares(lambda w:X@w-y,[1,0,2,0],
        bounds=([.5,-3,0,0],[1.5,3,10,5]),loss='soft_l1',f_scale=.3).x


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','analysis-dir','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--coverage',type=float,default=.6,help='Fraction of kinetic estimate used for the offline assist budget; never grants hardware acceptance.')
    a=ap.parse_args();b=np.load(a.analysis_dir/'analysis_arrays.npz');tele=np.load(a.analysis_dir/'telemetry_arrays.npz')
    if not 0<a.coverage<=1:ap.error('--coverage must be in (0,1]')
    t=b['t'];q=b['q'];v=np.array([tele[f'qvel{j}'] for j in range(1,7)]).T
    acc=np.empty_like(v)
    for i in range(len(t)):
        lo=np.searchsorted(t,t[i]-.06);hi=np.searchsorted(t,t[i]+.06);x=t[lo:hi]-np.mean(t[lo:hi])
        acc[i]=x@v[lo:hi]/(x@x)
    model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);data=model.createData();G=[];H=[]
    for i in range(len(t)):
        q8=np.r_[q[i],0,0];g=pin.computeGeneralizedGravity(model,data,q8)[:6].copy()
        h=pin.rnea(model,data,q8,np.r_[v[i],0,0],np.r_[acc[i],0,0])[:6].copy()-g;G.append(g);H.append(h)
    G=np.array(G);H=np.array(H);usable=b['following'].copy()
    for i in np.flatnonzero(np.diff(b['following'].astype(int))!=0)+1:usable[abs(t-t[i])<.15]=False
    usable &= np.max(abs(acc),axis=1)<3.
    results={};chosen=np.zeros(6)
    for j in (1,2):
        masks={cap:usable&(abs(v[:,j])>.05)&(abs(v[:,j])<.7)&(abs(H[:,j])<cap) for cap in (.15,.3,.6)}
        sweep=[]
        for cap,mask in masks.items():
            X=np.c_[G[mask,j],np.ones(mask.sum()),np.sign(v[mask,j]),v[mask,j]];y=b['torque'][mask,j]-H[mask,j];w=fit(X,y)
            sweep.append(dict(dynamic_cap_nm=cap,samples=int(mask.sum()),parameters=w.tolist()))
        mask=masks[.3];ix=np.flatnonzero(mask);X=np.c_[G[ix,j],np.ones(len(ix)),np.sign(v[ix,j]),v[ix,j]]
        y=b['torque'][ix,j]-H[ix,j];w=fit(X,y);folds=[]
        for fold in range(4):
            val=(t[ix]>=fold*(t[-1]+.1)/4)&(t[ix]<(fold+1)*(t[-1]+.1)/4);tr=~val
            wf=fit(X[tr],y[tr]);folds.append(dict(fold=fold,validation_samples=int(val.sum()),
                parameters=wf.tolist(),median_abs_error_nm=float(np.median(abs(X[val]@wf-y[val]))),
                nominal_median_abs_error_nm=float(np.median(abs(G[ix[val],j]+H[ix[val],j]-b['torque'][ix[val],j])))))
        chosen[j]=float(np.round(w[2],2))
        results[f'J{j+1}']=dict(parameters=w.tolist(),parameter_order=['nominal_gravity_scale','offset','coulomb','viscous'],
            samples=len(ix),positive_samples=int(np.sum(v[ix,j]>0)),negative_samples=int(np.sum(v[ix,j]<0)),
            folds=folds,dynamic_sensitivity=sweep)
    with h5py.File(a.episode) as f:urdf_hash=str(f.attrs['urdf_sha256'])
    report=dict(schema='identified_motion_friction_v1',source_episode=str(a.episode.resolve()),
        urdf_sha256=urdf_hash,coulomb_nm=chosen.tolist(),coverage=a.coverage,rate_nm_s=12.,transfer_rate_nm_s=4.,eps_v=.02,
        validated_for_hardware=False,fit=results,
        limitations=['One episode with operator-reported negligible external contact; unobserved contact is not impossible.',
            'Motor-reported torque units and derivative estimates are used; these are effective kinetic coefficients, not a static breakaway or gearbox-fault identification.',
            'Gravity scale/offset and viscous estimates are diagnostics only, not installed.',
            'Time-block cross validation is within one session, not an independent hardware trial.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
