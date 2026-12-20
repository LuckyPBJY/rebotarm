#!/usr/bin/env python3
"""Offline single-axis response and MIT command/feedback consistency audit.
Motor reported torque is not an external calibrated torque measurement. Near-limit
probe dwells cannot identify a free-space gravity model or human-push stiffness.
"""
import argparse,csv,json,re,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);a=ap.parse_args();p=a.directory
    with (p/'raw.csv').open() as f:
        reader=csv.DictReader(f);rows=[r for r in reader if all(r.get(k) is not None for k in reader.fieldnames)]
    phase=np.array([r['phase'] for r in rows]);active=(phase!='confirming_enabled')&(phase!='awaiting_hands_off')&(phase!='aborted_hold')&(phase!='completed_hold')
    selected=np.flatnonzero(active)
    if not len(selected):raise RuntimeError('No motion/baseline rows')
    final=selected[-1]+1;rows=rows[:final];phase=phase[:final];active=active[:final]
    t=np.array([int(r['t_mono_ns']) for r in rows],dtype=np.int64);seconds=(t-t[selected[0]])/1e9
    def vector(prefix):return np.array([[float(r[f'{prefix}{j}']) for j in range(1,7)] for r in rows])
    q,v,tau,ref,vref,ff,target=[vector(s) for s in ['q','v','tau','ref','vref','ff','target']]
    integ,bias=vector('integral'),vector('hold_bias');dt=np.array([float(r['dt']) for r in rows])
    base=phase=='current_position_baseline';q0=np.median(q[base],axis=0)
    dwell=json.loads((p/'dwells.json').read_text()) if (p/'dwells.json').exists() else []
    movements=[]
    for label in dict.fromkeys(phase):
        match=re.fullmatch(r'J([1-6])_([+-]\d+)deg_diagnostic',label)
        if match is None:continue
        idx=np.flatnonzero(phase==label);tail=idx[t[idx]>=t[idx[-1]]-1_000_000_000];axis=int(match[1])-1
        commanded=float(np.degrees(np.median(target[tail,axis])-q0[axis]));actual=float(np.degrees(np.median(q[tail,axis])-q0[axis]))
        movements.append(dict(phase=label,joint=axis+1,requested_offset_deg=commanded,actual_offset_deg=actual,
            final_error_deg=float(np.degrees(np.median(target[tail,axis]-q[tail,axis]))),
            median_torque_nm=float(np.median(tau[tail,axis])),tail_span_deg=float(np.degrees(np.ptp(q[tail,axis]))),
            completed_dwell=bool(len(idx)>=140 and (t[idx[-1]]-t[idx[0]])/1e9>=2.8)))
    consistency=[];kd=np.array([5.,5.,5.,2.,2.,2.])
    for axis in range(6):
        mask=active & np.array([str(s).startswith(f'J{axis+1}_') for s in phase]);indices=np.flatnonzero(mask);fits=[]
        for lag in (0,1,2):
            indices2=indices[indices>=lag]
            if len(indices2)<20:continue
            j=indices2-lag;x=ref[j,axis]-q[indices2,axis]
            y=tau[indices2,axis]-kd[axis]*(vref[j,axis]-v[indices2,axis])-ff[j,axis]
            if np.dot(x,x)<1e-8:continue
            slope=float(x@y/(x@x));error=y-33.*x
            fits.append(dict(command_lag_ticks=lag,apparent_slope_nm_per_rad=slope,
                residual_rmse_at_kp33_nm=float(np.sqrt(np.mean(error**2))),rows=len(x)))
        consistency.append(dict(joint=axis+1,best=min(fits,key=lambda x:x['residual_rmse_at_kp33_nm']) if fits else None,
            interpretation='Reported motor torque versus known command terms, diagnostic only; not measured physical compliance.'))
    valid_q=q[active];away=np.all((valid_q>C.ARM_LOWER+np.radians(5))&(valid_q<C.ARM_UPPER-np.radians(5)),axis=1)
    summary=dict(active_duration_s=float((t[selected[-1]]-t[selected[0]])/1e9),active_rows=int(active.sum()),
        diagnostic_dwells_saved=len(dwell),qualified_gravity_dwells=0,
        all_joints_five_degrees_away_from_limits_fraction=float(away.mean()),
        control_dt_p50_p95_max_ms=np.percentile(dt[active]*1000,[50,95,100]).tolist(),
        actual_speed_peak_rad_s=abs(v[active]).max(axis=0).tolist(),
        actual_position_span_deg=np.degrees(np.ptp(q[active],axis=0)).tolist(),
        tracking_error_p95_deg=np.percentile(np.degrees(abs(ref[active]-q[active])),95,axis=0).tolist(),
        integral_peak_nm=abs(integ[active]).max(axis=0).tolist(),hold_bias_peak_nm=abs(bias[active]).max(axis=0).tolist(),
        mode='mit',kp=[33]*6,kd_effective=kd.tolist(),ki=[0]*6,gravity_ff_scale=0,
        motor_status_all_enabled=bool(np.all(vector('status')[active]==1)),
        movements=movements,command_feedback_consistency=consistency,
        operator_conditions=json.loads((p/'operator_conditions.json').read_text()) if (p/'operator_conditions.json').exists() else None,
        last_status=json.loads((p/'status.json').read_text()),
        conclusions=['This is a small-range baseline response test with unchanged controller parameters.',
                     'Near joint limits/contact, lack of motion is not an isolated friction or gravity measurement.',
                     'Do not fit or enable a gravity model from these diagnostic dwells.',
                     'Human push stiffness cannot be measured without known external force/contact geometry.',
                     'Host feedback reads do not provide per-motor hardware sample timestamps.'])
    (p/'analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
    for j,ax in enumerate(axes.flat):
        ax.plot(seconds[active],np.degrees(target[active,j]-q0[j]),label='Input target',lw=.9,color='.6')
        ax.plot(seconds[active],np.degrees(ref[active,j]-q0[j]),label='MIT reference',lw=1.)
        ax.plot(seconds[active],np.degrees(q[active,j]-q0[j]),label='Measured',lw=1.)
        ax.set_title(f'J{j+1}');ax.set_ylabel('Offset (deg)');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8);axes[-1,0].set_xlabel('Time since hands-off baseline (s)');axes[-1,1].set_xlabel('Time since hands-off baseline (s)')
    fig.suptitle('Unchanged MIT controller: small single-axis probes');fig.tight_layout();fig.savefig(p/'joint_response.png',dpi=160);plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['active_duration_s','diagnostic_dwells_saved','qualified_gravity_dwells','actual_speed_peak_rad_s','tracking_error_p95_deg']},indent=2))
    print('Command/feedback apparent slopes:',[None if x['best'] is None else round(x['best']['apparent_slope_nm_per_rad'],2) for x in consistency])


if __name__=='__main__':main()
