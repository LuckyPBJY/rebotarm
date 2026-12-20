#!/usr/bin/env python3
"""Original-interval diagnostic of a first-order velocity-filter hypothesis.

If dv_report/dt=(v_true-v_report)/T, displacement equals the integral of
v_report plus T*delta_v_report. This identity is tested on actual endpoints,
without constructing interpolated observations or replacing recorded states.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from fit_timed_friction_model import POSITION_CODE,VELOCITY_CODE


def fit_identity(data):
    # Columns: original begin/end, group, duration, delta_v, delta_q-integral_v.
    training=data[:,2]==0;validation=data[:,2]==1
    x=data[:,3:5];y=data[:,5]
    selected=lsq_linear(x[training],y[training],bounds=([0,-.1],[VELOCITY_CODE,.1]),tol=1e-14)
    baseline=lsq_linear(x[training,:1],y[training],bounds=([0],[VELOCITY_CODE]),tol=1e-14)
    def errors(predicted):
        residual=y-predicted
        return dict(training_displacement_rms_deg=float(np.degrees(np.sqrt(np.mean(residual[training]**2)))),
            held_out_displacement_rms_deg=float(np.degrees(np.sqrt(np.mean(residual[validation]**2)))))
    baseline_errors=errors(x[:,:1]@baseline.x);selected_errors=errors(x@selected.x)
    grid=[]
    for lag in (0,.003,.005,.01,.02,.04,.06):
        bias=float(np.clip(np.dot(x[training,0],y[training]-lag*x[training,1])/
            np.dot(x[training,0],x[training,0]),0,VELOCITY_CODE))
        grid.append(dict(assumed_lag_s=lag,training_selected_velocity_bin_bias_rad_s=bias,
            **errors(x[:,0]*bias+x[:,1]*lag)))
    return dict(training_windows=int(sum(training)),held_out_windows=int(sum(validation)),
        selected_effective_lag_s=float(selected.x[1]),selected_velocity_bin_bias_rad_s=float(selected.x[0]),
        baseline_without_lag=baseline_errors,first_order_lag=selected_errors,fixed_lag_grid=grid,
        held_out20percent_improvement=selected_errors['held_out_displacement_rms_deg']<=.8*baseline_errors['held_out_displacement_rms_deg'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with (a.capture/'native_observations.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['phase']=='sampling']
    with (a.capture/'raw.csv').open() as f:split=next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(f) if r['phase']=='sampling' and r['leg']=='4')
    ns=np.array([int(r['feedback_decoded_time_lower_ns3']) for r in rows],np.int64);t=(ns-ns[0])*1e-9
    q=np.array([float(r['feedback_raw_position3']) for r in rows]);v=np.array([float(r['feedback_raw_velocity3']) for r in rows])
    if np.any(np.diff(t)<=0):raise ValueError('Original epochs must advance')
    integral=np.r_[0,np.cumsum(.5*(v[1:]+v[:-1])*np.diff(t))];cases=[]
    for width in (.04,.08,.16):
        windows=[];last=-1
        for begin in range(len(t)):
            if begin<last:continue
            end=int(np.searchsorted(t,t[begin]+width))
            if end>=len(t):break
            if abs(q[end]-q[begin])<3*POSITION_CODE or max(np.diff(t[begin:end+1]))>.022:continue
            if ns[begin]<split<=ns[end]:continue
            windows.append([begin,end,int(ns[begin]>=split),t[end]-t[begin],v[end]-v[begin],q[end]-q[begin]-(integral[end]-integral[begin])]);last=end
        result=fit_identity(np.array(windows));result.update(minimum_original_window_s=width,original_windows=windows);cases.append(result)
    report=dict(schema='native_velocity_lag_identity_audit_v1',capture=str(a.capture.resolve()),
        hardware_commands_issued=False,observations_modified=False,states_interpolated=False,
        first_four_legs_training=True,last_four_legs_held_out=True,split_decoder_epoch_ns=split,
        substantial_velocity_lag_supported_as_primary_explanation=all(c['held_out20percent_improvement'] for c in cases),
        cases=cases,cause_identified=False,repair_verified=False,
        limitations=['The first-order lag is a tested hypothesis, not identified drive firmware.',
            'Velocity code-bin bias is fitted in its admissible quantization range; raw velocity is not rewritten.',
            'Trapezoidal integration is a derived diagnostic and has quadrature error around sharp transients.',
            'Host decode times are not physical sample timestamps; a fitted coefficient is not an exact hardware delay.',
            'Small filtering delays, current dynamics and other hidden states are not excluded by a failed held-out test.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256((a.capture/name).read_bytes()).hexdigest() for name in ('native_observations.csv','raw.csv')})
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in c.items() if k not in ('original_windows','fixed_lag_grid')} for c in cases],indent=2))


if __name__=='__main__':main()
