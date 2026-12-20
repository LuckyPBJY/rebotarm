#!/usr/bin/env python3
"""Offline observational MIT law check. No devices or simulated state repair.

Motor-report torque and velocity need not be independent calibrated sensors.
Integer-lag fits cannot establish CAN sample age or prove physical gain values.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dirs',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();reports=[]
    for p in args.analysis_dirs:
        b=np.load(p/'analysis_arrays.npz');a=np.load(p/'telemetry_arrays.npz');t=b['t'];n=len(t)
        def vector(name,fallback):
            return np.stack([a[f'{name}{i}'] for i in range(1,7)],axis=1) if name+'1' in a else b[fallback]
        pos=vector('reference_p_exact','p');vr=vector('reference_v_exact','v')
        vm=np.stack([a[f'qvel{i}'] for i in range(1,7)],axis=1)
        q=b['q'];tau=b['torque'];ff=b['ff'];rows=[]
        for j in range(6):
            alternatives=[];peak=27 if j<3 else 7;kd=5 if j<3 else 2
            for lag in range(5):
                index=np.arange(max(4,lag),n);command=index-lag
                X=np.c_[pos[command,j]-q[index,j],vr[command,j]-vm[index,j],ff[command,j],np.ones(len(index))]
                y=tau[index,j];mask=np.isfinite(X).all(axis=1)&np.isfinite(y)&(abs(y)<.95*peak)
                # Alternating2s blocks expose both training and validation to
                # the varied postures, without choosing delay on held-out rows.
                block=((t[index]-t[0])//2).astype(int);train=mask&(block%3!=2);test=mask&(block%3==2)
                scale=np.maximum(np.std(X[train],axis=0),1e-6);scale[-1]=1.
                expected=np.array([33.,kd,1.,0.]);nominal=X@expected
                result=least_squares(lambda w:(X[train]/scale)@w-y[train],expected*scale,
                    loss='soft_l1',f_scale=.08 if j<3 else .03,max_nfev=100)
                coefficient=result.x/scale;residual=y-X@coefficient
                alternatives.append(dict(lag_ticks=lag,coefficients_kp_kd_ff_bias=coefficient.tolist(),
                    train_median_abs_nm=float(np.median(abs(residual[train]))),
                    validation_abs_nm_p50_p95=np.percentile(abs(residual[test]),[50,95]).tolist(),
                    nominal_validation_abs_nm_p50_p95=np.percentile(abs(y[test]-nominal[test]),[50,95]).tolist(),
                    scaled_design_condition=float(np.linalg.cond(X[train]/scale)),
                    training_rows=int(train.sum()),validation_rows=int(test.sum())))
            selected=min(alternatives,key=lambda x:x['train_median_abs_nm'])
            rows.append(dict(joint=j+1,expected=[33.,kd,1.,0.],selected=selected,lag_candidates=alternatives))
        i=int(np.argmin(abs(t-54.4)));k=int(np.argmin(abs(t-54.84)))
        triples=np.c_[q[i:k+1,1],vm[i:k+1,1],tau[i:k+1,1]]
        reports.append(dict(analysis_dir=str(p.resolve()),joint_fits=rows,
            diagnostic_j2_54s=dict(window_s=[float(t[i]),float(t[k])],samples=len(triples),
                distinct_feedback_triples=len(np.unique(triples,axis=0)),
                torque_range_nm=[float(triples[:,2].min()),float(triples[:,2].max())],
                position_range_deg=float(np.degrees(np.ptp(triples[:,0]))))))
    report=dict(hardware_actions=False,coefficient_order=['position_gain','effective_velocity_gain','feedforward_scale','torque_bias'],
        expected_contract='tau=kp*(p_previous-q_current)+clip(kd,0,5)*(v_previous-v_current)+ff_previous; delay tested0..4 host ticks',
        sessions=reports,limitations=[
            'Observational fit under encoder/current estimates, not independent motor calibration.',
            'Host tick delay is not a motor/CAN timestamp; cannot prove per-motor synchronization.',
            'A matching torque law cannot uniquely distinguish gearbox friction, stiction, external contact or load-model error.',
            '54s diagnostic only corresponds to the named54s event in the173736 recording.'])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    for session in reports:
        print(Path(session['analysis_dir']).name)
        for row in session['joint_fits']:
            x=row['selected'];print(row['joint'],x['lag_ticks'],np.round(x['coefficients_kp_kd_ff_bias'],4),np.round(x['validation_abs_nm_p50_p95'],4))


if __name__=='__main__':main()
