#!/usr/bin/env python3
"""Raw-time sinusoid/trend fits; no observed-state interpolation or motor I/O.

Moving transients can resemble narrowband vibration in short windows. These
are candidate windows for review, not confirmed motor oscillations.
"""
import argparse,json
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dir',type=Path,required=True)
    args=ap.parse_args();p=args.analysis_dir;b=np.load(p/'analysis_arrays.npz');t=b['t'];following=b['following']
    q=b['q'];ref=b['p'];torque=b['torque'];n=len(t);window=1.;hop=.2;freq=np.arange(4.,20.01,.25)
    events=t[np.flatnonzero(following[1:]!=following[:-1])+1];windows=[];excluded=dict(transitions=0,interval_gap=0)
    start=float(t[0])
    while start+window<t[-1]:
        lo=int(np.searchsorted(t,start));hi=int(np.searchsorted(t,start+window));indices=np.arange(lo,hi);start+=hop
        if len(indices)<40:continue
        tt=t[indices]
        if np.max(np.diff(tt))>.03:excluded['interval_gap']+=1;continue
        if np.any((events>tt[0]-.2)&(events<tt[-1]+.2)):
            excluded['transitions']+=1;continue
        u=tt-np.mean(tt);Y=np.c_[q[indices],ref[indices],torque[indices]]
        polynomial=np.c_[np.ones(len(u)),u,u*u,u*u*u]
        base=Y-polynomial@np.linalg.lstsq(polynomial,Y,rcond=None)[0]
        amplitudes=[];phase=[]
        for f in freq:
            X=np.c_[polynomial,np.sin(2*np.pi*f*u),np.cos(2*np.pi*f*u)]
            coef=np.linalg.lstsq(X,Y,rcond=None)[0]
            amplitudes.append(2*np.linalg.norm(coef[-2:],axis=0));phase.append(np.arctan2(coef[-1],coef[-2]))
        amplitudes=np.asarray(amplitudes);phase=np.asarray(phase);rows=[]
        for j in range(6):
            peak=int(np.argmax(amplitudes[:,j]));band=amplitudes[:,j];amp=band[peak]
            rows.append(dict(joint=j+1,frequency_hz=float(freq[peak]),
                actual_peak_to_peak_deg=float(np.degrees(amp)),
                reference_same_frequency_peak_to_peak_deg=float(np.degrees(amplitudes[peak,j+6])),
                reported_torque_same_frequency_peak_to_peak_nm=float(amplitudes[peak,j+12]),
                peak_to_band_median=float(amp/max(float(np.median(band)),1e-12)),
                residual_q_p95_deg=float(np.degrees(np.percentile(abs(base[:,j]),95)))))
        windows.append(dict(start_s=float(tt[0]),end_s=float(tt[-1]),following=bool(following[lo]),
            reference_speed_abs_mean_rad_s=float(np.mean(abs(b['v'][indices]))),joints=rows))
    tops={}
    for j in range(6):
        candidates=[dict(start_s=w['start_s'],end_s=w['end_s'],following=w['following'],
                         reference_speed_abs_mean_rad_s=w['reference_speed_abs_mean_rad_s'],**w['joints'][j]) for w in windows]
        tops[f'J{j+1}']=sorted(candidates,key=lambda x:x['actual_peak_to_peak_deg'],reverse=True)[:12]
    report=dict(hardware_actions=False,raw_state_interpolation=False,eligible_overlapping_windows=len(windows),
        excluded=excluded,window_s=window,hop_s=hop,frequency_grid_hz=freq.tolist(),top_windows=tops,
        method='Fit cubic trend plus sine/cosine directly at original irregular timestamps; use the same frequency for reference and motor-report torque.',
        limitations=['Overlapping windows are not independent events.','Cubic detrending does not prove separation of transient trajectory curvature from motor oscillation.',
                     'Motor encoder/current estimates are not independent vibration sensors; camera30fps cannot validate high-frequency micromotion.'])
    (p/'joint_microvibration_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('eligible windows',len(windows),'excluded',excluded)
    for joint,rows in tops.items():
        if rows:
            r=rows[0];print(joint,round(r['start_s'],3),round(r['frequency_hz'],2),'q/ref p-p deg',round(r['actual_peak_to_peak_deg'],5),round(r['reference_same_frequency_peak_to_peak_deg'],5),'torque p-p',round(r['reported_torque_same_frequency_peak_to_peak_nm'],4),'prominence',round(r['peak_to_band_median'],1))


if __name__=='__main__':main()
