#!/usr/bin/env python3
"""Audit raw position/velocity timing consistency without replacing observations.

The trapezoidal velocity integral is a diagnostic, never an interpolated state
for control or training. Motor velocity bandwidth/sample time is unknown, so
paired residuals do not establish a particular transport or mechanical cause.
"""
import argparse,hashlib,json
from pathlib import Path
import h5py,numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('episode',type=Path)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with h5py.File(a.episode) as f:
        s=f['streams/state'];ns=s['t_mono_ns'][:];t=(ns-f.attrs['start_mono_ns'])/1e9
        q=s['obs/qpos'][:,:6].astype(float);v=s['obs/qvel'][:,:6].astype(float)
        start=s['t_read_start_mono_ns'][:];seq=s['feedback_sequence'][:]
    dt=np.diff(ns)/1e9;dq=np.diff(q,axis=0);average=.5*(v[1:]+v[:-1])
    residual=dq-average*dt[:,None];rows=[]
    for j in range(6):
        regular=(dt>.015)&(dt<.025)
        moving=(abs(v[1:,j])>.15)&(abs(v[:-1,j])>.15)&(v[1:,j]*v[:-1,j]>0)
        slowly_changing=abs(np.diff(v[:,j]))<.08;eligible=regular&moving&slowly_changing
        # Nearly one extra host period of travel, followed by nearly one less,
        # despite same-signed reported velocity. This is a review candidate.
        expected=average[:,j]*dt;ratio=np.divide(dq[:,j],expected,out=np.zeros(len(dt)),where=abs(expected)>1e-12)
        candidate=eligible[:-1]&eligible[1:]&(ratio[:-1]>1.6)&(ratio[1:]<.4)
        candidate &= abs(residual[:-1,j]+residual[1:,j])<.003
        indices=np.flatnonzero(candidate)+1
        details=[]
        for i in indices:
            details.append(dict(t_s=float(t[i]),host_intervals_ms=(dt[i-1:i+1]*1000).tolist(),
                read_duration_ms=((ns[i-1:i+2]-start[i-1:i+2])/1e6).tolist(),
                raw_positions_rad=q[i-1:i+2,j].tolist(),raw_velocities_rad_s=v[i-1:i+2,j].tolist(),
                displacement_to_reported_velocity_ratio=ratio[i-1:i+1].tolist(),
                residual_mrad=(residual[i-1:i+1,j]*1000).tolist()))
        rows.append(dict(joint=j+1,eligible_intervals=int(sum(eligible)),
            residual_abs_mrad_p50_p95_max=np.percentile(abs(residual[eligible,j])*1000,[50,95,100]).tolist() if np.any(eligible) else None,
            position_step_opposes_both_reported_velocities=int(sum(eligible&(dq[:,j]*average[:,j]<0))),
            paired_advance_then_pause_candidates=len(details),candidates=details))
    report=dict(episode=str(a.episode.resolve()),hardware_actions=False,observations_replaced=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),state_rows=len(ns),
        host_sequence_gaps=int(sum(np.diff(seq)!=1)),joints=rows,
        method='Original host timestamps and positions minus trapezoidal integral of reported velocities; screening thresholds only select review windows.',
        conclusions=['Host sequence continuity does not establish equal per-motor sampling time or CAN completeness.',
            'An approximately double-step/near-zero-step pair can distort short-window spectra and derived accelerations.',
            'These records have no per-motor receive timestamp/sequence. SDK cache age, motor velocity filtering and actual fast motion cannot be uniquely separated.',
            'No state smoothing, interpolation, data deletion, motor gain change or compensation installation is performed.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    for r in rows:print('J',r['joint'],'pairs',r['paired_advance_then_pause_candidates'],'p50/p95/max mrad',r['residual_abs_mrad_p50_p95_max'])


if __name__=='__main__':main()
