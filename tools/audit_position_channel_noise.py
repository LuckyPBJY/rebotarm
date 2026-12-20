#!/usr/bin/env python3
"""Compare original register replies during disabled/enabled quiet periods.

No robot imports, I/O, resampling or inferred state replacement. Frequency
fits describe host-observed samples and cannot identify a mechanical mode or
its aliases without a calibrated sensor/noise model.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import lombscargle

POSITION_CODE=25/65535


def characterize(rows):
    ns=np.array([(int(r['host_start_ns'])+int(r['host_end_ns']))//2 for r in rows],np.int64)
    t=(ns-ns[0])*1e-9;values=np.array([float(r['value']) for r in rows])
    if np.any(np.diff(t)<=0):raise ValueError('Original query timestamps must advance')
    x=np.c_[np.ones(len(t)),t-t.mean()];residual=values-x@np.linalg.lstsq(x,values,rcond=None)[0]
    max_frequency=min(11.,.45/np.median(np.diff(t)))
    frequencies=np.linspace(max(.5,2/(t[-1]-t[0])),max_frequency,600)
    peak=None
    if len(rows)>=40 and t[-1]>=1.5 and np.std(residual)>1e-12 and frequencies[0]<frequencies[-1]:
        power=lombscargle(t,residual,2*np.pi*frequencies,normalize=True)
        i=int(np.argmax(power));frequency=float(frequencies[i])
        fit=np.c_[x,np.cos(2*np.pi*frequency*t),np.sin(2*np.pi*frequency*t)]
        coefficients=np.linalg.lstsq(fit,values,rcond=None)[0]
        error=values-fit@coefficients
        peak=dict(host_observed_peak_hz=frequency,
            fitted_sinusoid_amplitude_deg=float(np.degrees(np.linalg.norm(coefficients[-2:]))),
            fraction_linear_detrended_variance_explained=float(1-np.sum(error**2)/np.sum(residual**2)),
            physical_frequency_or_mechanical_origin_identified=False)
    return dict(phase=rows[0]['phase'],rid=int(rows[0]['rid']),queries=len(rows),duration_s=float(t[-1]),
        original_query_ids=[int(r['query_id']) for r in rows],
        mean_position_deg=float(np.degrees(np.mean(values))),
        native_velocity_abs_peak_rad_s=max(abs(float(r['nearest_native_v'])) for r in rows),
        position_peak_to_peak_deg=float(np.degrees(np.ptp(values))),
        linear_detrended_standard_deviation_deg=float(np.degrees(np.std(residual))),
        host_interval_ms_p50_p95_max=(np.percentile(np.diff(t),[50,95,100])*1000).tolist(),
        frequency_diagnostic=peak)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);a=ap.parse_args()
    path=a.capture/'output_positions.csv'
    with path.open() as f:all_rows=list(csv.DictReader(f))
    reports=[];selected=[]
    for rid in (80,81):
        rows=[r for r in all_rows if r['rid']==str(rid)]
        runs=[];current=[];low=high=None
        for row in rows:
            q=float(row['nearest_native_q']);eligible=not row['error'] and abs(float(row['nearest_native_v']))<=.0075
            continuous=bool(current and row['phase']==current[-1]['phase']
                and int(row['host_start_ns'])-int(current[-1]['host_end_ns'])<120_000_000
                and max(high,q)-min(low,q)<=2*POSITION_CODE+2e-6)
            if not eligible or (current and not continuous):
                if len(current)>=12:runs.append(current)
                current=[];low=high=None
            if eligible:
                if not current:low=high=q
                current.append(row);low=min(low,q);high=max(high,q)
        if len(current)>=12:runs.append(current)
        for phase in ('awaiting_enable','awaiting_start','sampling','complete_hold'):
            candidates=[r for r in runs if r[0]['phase']==phase]
            for run in sorted(candidates,key=len,reverse=True)[:4]:
                # A fixed10-second original prefix avoids different durations
                # dominating the peak search. It never fabricates endpoints.
                begin=int(run[0]['host_start_ns']);run=[r for r in run if int(r['host_end_ns'])-begin<=10_000_000_000]
                reports.append(characterize(run));selected.append(run)
    report=dict(schema='position_channel_quiet_noise_v1',capture=str(a.capture.resolve()),
        hardware_commands_issued=False,original_states_modified=False,states_interpolated=False,
        selected_original_quiet_segments=reports,
        manufacturer_encoder_bit_count_is_not_a_noise_calibration=True,
        mechanical_resonance_identified=False,physical_cause_identified=False,repair_validated=False,
        limitations=['Quiet means bounded native motion, not independently verified zero physical velocity.',
            'Disabled and enabled segments can have different poses, loads and human support.',
            'Linear detrending and frequency fits are diagnostic features, not replacement recorded states.',
            'Sequential register samples have no motor hardware sample timestamps; spectral peaks may alias.',
            'A fitted sinusoid is not a significance test or proof of a mechanical oscillation.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_register_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    output=a.capture/'diagnosis';output.mkdir(exist_ok=True)
    (output/'position_channel_noise_review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('original_query_ids','frequency_diagnostic','host_interval_ms_p50_p95_max')}
        |{'frequency_diagnostic':r['frequency_diagnostic']} for r in reports],indent=2))


if __name__=='__main__':main()
