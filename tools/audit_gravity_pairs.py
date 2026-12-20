#!/usr/bin/env python3
"""Opposite-direction, nearby-pose gravity check on held-out sessions.

Pairs use original samples, never interpolated states. Averaging opposite
motion torques approximately removes odd friction; velocity and posture
matching tolerances and residual limitations remain explicit.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'))
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.gravity_model import gravity_regressor


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dirs',nargs='+',type=Path,required=True)
    ap.add_argument('--fit-dir',type=Path,required=True);ap.add_argument('--nominal-model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    nominal=GravityFF(a.nominal_model,allow_unvalidated=True);fit=json.loads((a.fit_dir/'support_fit_report.json').read_text())
    n=len(nominal.phi)//4;result=[]
    for session,p in enumerate(a.analysis_dirs):
        b=np.load(p/'analysis_arrays.npz');tele=np.load(p/'telemetry_arrays.npz');dyn=np.load(p/'derived_dynamics.npz')
        q=b['q'];t=b['t'];v=np.stack([tele[f'qvel{j}'] for j in range(1,7)],axis=1)
        acc=dyn['acc' if 'acc' in dyn else 'acceleration'];H=dyn['H' if 'H' in dyn else 'dynamic']
        valid=b['following'].copy()&(np.max(abs(acc),axis=1)<3.)
        for e in np.flatnonzero(b['following'][1:]!=b['following'][:-1])+1:valid[abs(t-t[e])<.15]=False
        training=[x for x in fit['validation'] if x.get('test_session')==session and x.get('independent_session')]
        if len(training)!=1:raise ValueError('Expected one separate-session gravity fit')
        weights=np.asarray(training[0]['parameters'][:n]);phi_fitted=nominal.phi*np.repeat(weights,4)
        rows=[]
        for j in (1,2,3):
            allowed=valid&(abs(v[:,j])>.05)&(abs(v[:,j])<.7)&(abs(H[:,j])<.3)
            pos=np.flatnonzero(allowed&(v[:,j]>0));neg=np.flatnonzero(allowed&(v[:,j]<0))
            # Base yaw does not affect gravity; retain all other arm angles.
            features=np.c_[q[:,1:]/.08,abs(v[:,j])/.10]
            if not len(pos) or not len(neg):continue
            left=cKDTree(features[pos]);right=cKDTree(features[neg])
            distance,forward=right.query(features[pos]);_,backward=left.query(features[neg])
            matched=(backward[forward]==np.arange(len(pos)))&(distance<=1.)
            pairs=list(zip(pos[matched],neg[forward[matched]]));observed=[];pred_nominal=[];pred_fitted=[];centers=[]
            for i,k in pairs:
                expected=[]
                for index in (i,k):
                    Y=gravity_regressor(nominal.model,nominal._data,np.r_[q[index],0.,0.])
                    expected.append((Y[j]@nominal.phi,Y[j]@phi_fitted))
                observed.append(.5*(b['torque'][i,j]-H[i,j]+b['torque'][k,j]-H[k,j]))
                pred_nominal.append(.5*(expected[0][0]+expected[1][0]));pred_fitted.append(.5*(expected[0][1]+expected[1][1]))
                centers.append(.5*(t[i]+t[k]))
            observed=np.asarray(observed);pred_nominal=np.asarray(pred_nominal);pred_fitted=np.asarray(pred_fitted)
            def metrics(pred):
                e=observed-pred
                return dict(signed_median_nm=float(np.median(e)),absolute_error_nm_p50_p95=np.percentile(abs(e),[50,95]).tolist(),
                    centered_absolute_error_nm_p50_p95=np.percentile(abs(e-np.median(e)),[50,95]).tolist()) if len(e) else None
            rows.append(dict(joint=j+1,unique_mutual_pairs=len(pairs),nominal=metrics(pred_nominal),fitted=metrics(pred_fitted),
                pairs=[dict(positive_time_s=float(t[i]),negative_time_s=float(t[k]),
                    observed_even_torque_nm=float(y),nominal_gravity_nm=float(g),fitted_gravity_nm=float(gg))
                    for (i,k),y,g,gg in zip(pairs,observed,pred_nominal,pred_fitted)]))
        result.append(dict(analysis_dir=str(p.resolve()),test_session=session,train_session=training[0]['train_session'],joints=rows))
    report=dict(hardware_actions=False,recorded_states_interpolated=False,sessions=result,
        method='Mutual one-to-one nearest neighbours of opposite velocity signs. Normalized Euclidean match uses0.08rad for each non-yaw joint and0.10rad/s for speed; total distance<=1.',
        limitations=['Opposite-direction averaging only approximately cancels odd friction; hysteresis, motor torque bias and unseen contact remain.',
                     'Few unique pairs cannot prove global gravity-model accuracy.','Mass-scale nonuniqueness is different from uncertainty in predicted gravity torque.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    for x in result:
        print(Path(x['analysis_dir']).name,'trained on',x['train_session'])
        for r in x['joints']:print(r['joint'],r['unique_mutual_pairs'],'nominal',r['nominal'],'fitted',r['fitted'])


if __name__=='__main__':main()
