#!/usr/bin/env python3
"""Original-frame MIT-law/latency consistency audit; no hardware access.

Compares several preceding command rows against each unmodified feedback row.
This cannot identify a motor-hardware sampling time from decoder timestamps.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    args=ap.parse_args();rows=[]
    with (args.capture/'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['phase']=='sampling':rows.append(row)
            elif rows:break
    def field(name):return np.array([float(row[name+'3']) for row in rows])
    q,v,tau=[field('feedback_raw_'+name) for name in ('position','velocity','torque')]
    p,vr,ff,kp,kd=[field(name) for name in ('reference','velocity_ff','torque_ff','kp','kd')]
    t=np.array([int(row['host_mono_ns']) for row in rows],dtype=np.int64);t=(t-t[0])/1e9
    results=[]
    for lag in range(5):
        ids=np.arange(5,len(rows));source=ids-lag
        e=p[source]-q[ids];ev=vr[source]-v[ids]
        fixed=kp[source]*e+np.minimum(kd[source],5.)*ev+ff[source]
        residual=fixed-tau[ids];moving=abs(v[ids])>.03
        design=np.c_[e,ev,ff[source],np.ones(len(ids))]
        fit=least_squares(lambda x:design@x-tau[ids],[33.,5.,1.,0.],
            bounds=([0.,0.,.5,-2.],[100.,30.,1.5,2.]),loss='soft_l1',f_scale=.04)
        fitted=design@fit.x-tau[ids]
        def metrics(values):return np.percentile(abs(values),[50,95,100]).tolist()
        results.append(dict(command_lag_rows=lag,lag_s_p50=float(np.median(t[ids]-t[source])),
            fixed_protocol_Kp33_Kd5_absolute_error_nm_p50_p95_max=metrics(residual),
            fixed_protocol_moving_absolute_error_nm_p50_p95_max=metrics(residual[moving]),
            fitted_effective_parameters=fit.x.tolist(),parameter_order=['Kp','Kd','FF_gain','offset_nm'],
            fitted_absolute_error_nm_p50_p95_max=metrics(fitted),
            fitted_moving_absolute_error_nm_p50_p95_max=metrics(fitted[moving]),
            feature_condition_number=float(np.linalg.cond(design))))
    report=dict(hardware_commands_issued=False,observations_interpolated=False,
        rows=len(rows),comparisons=results,
        best_fixed_protocol_command_lag_rows=min(results,key=lambda r:r['fixed_protocol_moving_absolute_error_nm_p50_p95_max'][1])['command_lag_rows'],
        limitations=['The actual encoded command is quantized and only SDK acceptance, not a motor ACK, is recorded.',
            'Mixed encoder/current processing and unobserved motor-loop dynamics can bias effective-gain regressions.',
            'A command-row lag does not uniquely identify motor, transport, feedback or torque-report latency.',
            'Stationary-row dominance and correlated command terms limit fitted gain identifiability.'])
    out=args.capture/'diagnosis';out.mkdir(exist_ok=True)
    (out/'drive_law_consistency.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
