#!/usr/bin/env python3
"""Fit bounded physical gravity and load-dependent friction from immutable runs.

Only timestamped motor observations are used. Local slopes of measured velocity
are derived accelerations, never replacements for observations. Low dynamic
samples and both motion signs identify conservative versus odd torque terms.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.gravity_model import gravity_regressor
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop import config as C


def fit_physical(X,y,link_count):
    # Columns: physical per-link mass scales, J2 Fc/Fload, J3 Fc, J4 Fc.
    start=np.r_[np.ones(link_count),.3,.18,1.74,.15]
    low=np.r_[np.ones(link_count)*.8,0.,0.,0.,0.]
    high=np.r_[np.ones(link_count)*1.2,3.,.5,5.,1.]
    def residual(w):
        # Unobservable mass directions remain at the URDF prior; the penalty
        # has only eight pseudo-observations versus thousands of real rows.
        return np.r_[X@w-y,(w[:link_count]-1.)/0.1*.3]
    return least_squares(residual,start,bounds=(low,high),loss='soft_l1',f_scale=.3).x


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dir',type=Path,nargs='+',required=True)
    ap.add_argument('--nominal-model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    model=GravityFF(a.nominal_model,allow_unvalidated=True);n=len(model.phi)//4
    packs=[];info=[]
    for folder in a.analysis_dir:
        b=dict(np.load(folder/'analysis_arrays.npz'));tele=dict(np.load(folder/'telemetry_arrays.npz'));dyn=dict(np.load(folder/'derived_dynamics.npz'))
        t=b['t'];v=np.array([tele[f'qvel{j}'] for j in range(1,7)]).T
        acc=dyn['acc' if 'acc' in dyn else 'acceleration'];G=dyn['G' if 'G' in dyn else 'gravity'];H=dyn['H' if 'H' in dyn else 'dynamic']
        usable=b['following'].copy()
        for i in np.flatnonzero(np.diff(b['following'].astype(int))):usable[abs(t-t[i+1])<.15]=False
        usable&=np.max(abs(acc),axis=1)<3.
        matrices=[];values=[];joints=[];times=[];poses=[]
        for i in np.flatnonzero(usable):
            selected=[j for j in (1,2,3) if .05<abs(v[i,j])<.7 and abs(H[i,j])<.3]
            if not selected:continue
            reg=gravity_regressor(model.model,model._data,np.r_[b['q'][i],0,0])
            components=np.array([reg[:,4*k:4*k+4]@model.phi[4*k:4*k+4] for k in range(n)]).T
            for j in selected:
                friction=np.zeros(4);s=np.sign(v[i,j])
                if j==1:friction[:2]=s,s*abs(G[i,j])
                elif j==2:friction[2]=s
                else:friction[3]=s
                matrices.append(np.r_[components[j],friction]);values.append(b['torque'][i,j]-H[i,j]);joints.append(j);times.append(t[i]);poses.append(b['q'][i])
        X=np.array(matrices);y=np.array(values);packs.append((X,y,np.array(joints),np.array(times)))
        info.append(dict(directory=str(folder.resolve()),samples=len(y),unique_poses=len(np.unique(np.asarray(poses),axis=0)),
                         per_joint={f'J{j+1}':int(sum(np.array(joints)==j)) for j in (1,2,3)}))
    allX=np.vstack([x[0] for x in packs]);ally=np.concatenate([x[1] for x in packs]);w=fit_physical(allX,ally,n)
    # Identify the load feature independently of the nonunique physical mass
    # fit. Gravity scale/offset are nuisance terms, never runtime corrections.
    direct=[]
    for X,y,joints,t in packs:
        selected=joints==1
        direct.append((np.c_[X[selected,:n].sum(axis=1),np.ones(sum(selected)),X[selected,n:n+2]],y[selected],t[selected]))
    def fit_direct(X,y):
        return least_squares(lambda z:X@z-y,[1,0,.3,.18],
            bounds=([.5,-3,0,0],[1.5,3,10,1]),loss='soft_l1',f_scale=.3).x
    dx=np.vstack([x[0] for x in direct]);dy=np.concatenate([x[1] for x in direct]);dw=fit_direct(dx,dy)
    direct_validation=[]
    for k,(X,y,t) in enumerate(direct):
        wk=fit_direct(X,y)
        old=least_squares(lambda z:X[:,:3]@z-y,[1,0,2],bounds=([.5,-3,0],[1.5,3,10]),loss='soft_l1',f_scale=.3).x
        for z,(xx,yy,tt) in enumerate(direct):
            direct_validation.append(dict(train_session=k,test_session=z,independent_session=k!=z,
                parameters=wk.tolist(),load_model_error_nm_p50_p95=np.percentile(abs(xx@wk-yy),[50,95]).tolist(),
                constant_model_error_nm_p50_p95=np.percentile(abs(xx[:,:3]@old-yy),[50,95]).tolist()))
        for fold in range(4):
            val=(t>=fold*(max(t)+.1)/4)&(t<(fold+1)*(max(t)+.1)/4);wf=fit_direct(X[~val],y[~val])
            direct_validation.append(dict(train_session=k,time_fold=fold,parameters=wf.tolist(),
                load_model_error_nm_p50_p95=np.percentile(abs(X[val]@wf-y[val]),[50,95]).tolist()))
    validation=[]
    for k,(X,y,joints,t) in enumerate(packs):
        wk=fit_physical(X,y,n)
        for z,(xx,yy,jj,tt) in enumerate(packs):
            metrics={f'J{j+1}':dict(samples=int(sum(jj==j)),absolute_error_nm_p50_p95=np.percentile(abs(xx[jj==j]@wk-yy[jj==j]),[50,95]).tolist()) for j in (1,2,3)}
            validation.append(dict(train_session=k,test_session=z,independent_session=k!=z,parameters=wk.tolist(),metrics=metrics))
    for k,(X,y,joints,t) in enumerate(packs):
        for fold in range(4):
            val=(t>=fold*(max(t)+.1)/4)&(t<(fold+1)*(max(t)+.1)/4);wf=fit_physical(X[~val],y[~val],n)
            validation.append(dict(train_session=k,time_fold=fold,parameters=wf.tolist(),metrics={f'J{j+1}':dict(samples=int(sum(val&(joints==j))),absolute_error_nm_p50_p95=np.percentile(abs(X[val&(joints==j)]@wf-y[val&(joints==j)]),[50,95]).tolist()) for j in (1,2,3) if np.any(val&(joints==j))}))
    a.output.mkdir(parents=True,exist_ok=True)
    nominal=json.loads(a.nominal_model.read_text());gravity={**nominal,'phi':(model.phi*np.repeat(w[:n],4)).tolist(),
        'source':'Bounded fixed-COM mass-scale fit from two low-dynamic teleop sessions, with load-dependent J2 friction separated.',
        'validated_for_hardware':False,'fitted_mass_kg':(np.array(nominal['fitted_mass_kg'])*w[:n]).tolist(),
        'pose_count':sum(x['unique_poses'] for x in info),'session_count':len(packs),'fit_rows':len(ally),
        'source_analysis':[str(x.resolve()) for x in a.analysis_dir],
        'source_nominal_model_sha256':hashlib.sha256(a.nominal_model.read_bytes()).hexdigest(),
        'mass_scales':w[:n].tolist(),'fit_report':'support_fit_report.json'}
    friction=dict(schema='identified_load_friction_v2',urdf_sha256=nominal['urdf_sha256'],
        load_feature='abs_nominal_urdf_gravity',
        coulomb_nm=[0.,float(dw[2]),float(w[n+2]),0.,0.,0.],
        load_coefficient=[0.,float(dw[3]),0.,0.,0.,0.],coverage=.8,rate_nm_s=12.,transfer_rate_nm_s=4.,eps_v=.02,
        validated_for_hardware=False,source_analysis=[str(x.resolve()) for x in a.analysis_dir],
        load_definition='Absolute nominal URDF J2 gravity torque; model load feature must remain independent of the fitted gravity correction.')
    report=dict(parameter_order=[*[f'link_mass_scale_{i+1}' for i in range(n)],'J2_fc0','J2_fc_load','J3_fc','J4_fc_diagnostic_only'],
        parameters=w.tolist(),samples=info,validation=validation,hardware_started=False,hardware_validated=False,
        physical_mass_fit_selected_for_runtime=False,
        joint2_effective_load_fit=dict(parameter_order=['gravity_scale_nuisance','offset_nuisance','Fc0','Fc_load'],
            parameters=dw.tolist(),validation=direct_validation,gravity_nuisance_installed=False),
        limitations=['Motor-reported torque and low-dynamic assumptions; unobserved contact is not excluded.',
         'These are minimum-prior-change effective parameters, not unique physical mass identification.',
         'No inertia tensor or URDF is modified; full dynamic compensation is not identified by this fit.',
         'J4 friction is diagnostic only; runtime assist remains J2/J3.',
         'Physical trials and strict coupled boundary invariance are not established by force regression.'])
    for name,data in [('gravity_candidate.json',gravity),('friction_candidate.json',friction),('support_fit_report.json',report)]:
        (a.output/name).write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
