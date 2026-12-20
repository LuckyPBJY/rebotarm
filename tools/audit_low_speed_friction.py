#!/usr/bin/env python3
"""Cross-session low-speed friction audit; does not install a control model.

Fit only original timestamped observations. Derived acceleration/inverse
dynamics screen low-dynamic rows; no resampled or interpolated robot state.
Gravity scale/offset remain nuisance parameters, not a gravity calibration.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


def design(data, width=None):
    g,v=data['g'],data['v'];s=np.sign(v)
    x=np.c_[g,np.ones(len(g)),s,s*abs(g),v]
    if width is not None:
        low=s*np.exp(-(v/width)**2)
        x=np.c_[x,low,low*abs(g)]
    return x


def fit(data, width=None, selected=None):
    x=design(data,width);y=data['y']
    if selected is not None:x=x[selected];y=y[selected]
    start=[1,0,.4,.18,0.];lower=[.5,-3,0,0,0];upper=[1.5,3,10,1,5]
    if width is not None:start += [.2,.02];lower += [0,0];upper += [10,1]
    result=least_squares(lambda z:x@z-y,start,bounds=(lower,upper),
                         loss='soft_l1',f_scale=.3,max_nfev=500)
    if not result.success:raise RuntimeError(result.message)
    return result.x


def metrics(data, coefficients, width=None):
    error=abs(design(data,width)@coefficients-data['y']);speed=abs(data['v'])
    bins=[]
    for low,high in ((.015,.03),(.03,.06),(.06,.12),(.12,.3),(.3,.7)):
        take=(speed>=low)&(speed<high)
        bins.append(dict(speed_bin_rad_s=[low,high],rows=int(sum(take)),
                         absolute_error_nm_p50_p95=np.percentile(error[take],[50,95]).tolist() if np.any(take) else None))
    return dict(rows=len(error),absolute_error_nm_p50_p95=np.percentile(error,[50,95]).tolist(),speed_bins=bins)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dirs',type=Path,nargs=2,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    packs=[];sources=[]
    for folder in args.analysis_dirs:
        b=dict(np.load(folder/'analysis_arrays.npz'));d=dict(np.load(folder/'derived_dynamics.npz'))
        tele=dict(np.load(folder/'telemetry_arrays.npz'));t=b['t'];usable=b['following'].copy()
        acc=d['acc' if 'acc' in d else 'acceleration'];g=d['G' if 'G' in d else 'gravity'];h=d['H' if 'H' in d else 'dynamic']
        usable &= np.max(abs(acc),axis=1)<3
        events=t[np.flatnonzero(np.diff(b['following'].astype(int)))+1]
        events=np.r_[events,t[np.flatnonzero(np.diff(t)>.03)+1]]
        for event in events:usable &= abs(t-event)>.15
        pack={}
        for j in (1,2):
            v=tele[f'qvel{j+1}'];take=usable&(abs(v)>.015)&(abs(v)<.7)&(abs(h[:,j])<.3)
            pack[j]=dict(g=g[take,j],v=v[take],y=b['torque'][take,j]-h[take,j],t=t[take])
        packs.append(pack)
        sources.append(dict(directory=str(folder.resolve()),sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
            for name in ('analysis_arrays.npz','derived_dynamics.npz','telemetry_arrays.npz')}))
    rows=[]
    for j in (1,2):
        for train in range(2):
            data=packs[train][j];blocks=(data['t']//2).astype(int)%4
            candidates=[]
            for width in (None,.015,.03,.06,.12,.24,.48):
                residual=[]
                for fold in range(4):
                    held=blocks==fold;coef=fit(data,width,~held)
                    residual.extend((design(data,width)[held]@coef-data['y'][held]).tolist())
                residual=np.asarray(residual)
                # Held-out smooth L1 loss agrees with the training objective.
                score=float(np.mean(2*.3**2*(np.sqrt(1+(residual/.3)**2)-1)))
                candidates.append(dict(width_rad_s=width,blocked_cv_loss_nm2=score,
                    blocked_cv_absolute_error_nm_p50_p95=np.percentile(abs(residual),[50,95]).tolist()))
            selected=min(candidates[1:],key=lambda x:x['blocked_cv_loss_nm2'])['width_rad_s']
            for width in (None,selected):
                coef=fit(data,width)
                rows.append(dict(joint=j+1,train_session=train,test_session=1-train,
                    model='coulomb_load_plus_viscous' if width is None else 'coulomb_load_viscous_plus_low_speed',
                    selected_width_rad_s=width,parameters=coef.tolist(),width_candidates=candidates,
                    train=metrics(data,coef,width),independent_test=metrics(packs[1-train][j],coef,width)))
    report=dict(hardware_actions=False,observations_interpolated=False,control_model_installed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sources=sources,
        parameter_order=['gravity_scale_nuisance','gravity_offset_nuisance','Fc0','Fc_load','viscous',
                         'low_speed_extra0_if_enabled','low_speed_extra_load_if_enabled'],results=rows,
        limitations=['Low-speed motor velocity quantization, hysteresis, unobserved contacts and torque/model errors can bias this fit.',
            'Finite-speed excess resistance is not a unique identification of zero-speed static friction.',
            'Width is chosen only on training-session interleaved 2s blocks; the other session is untouched validation.',
            'Residual reduction does not prove feedback stability or appropriate compensation magnitude.'])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    for row in rows:
        print('J',row['joint'],'train',row['train_session'],row['model'],'width',row['selected_width_rad_s'],
              'held',row['independent_test']['absolute_error_nm_p50_p95'],'params',row['parameters'],flush=True)


if __name__=='__main__':main()
