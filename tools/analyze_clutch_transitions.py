#!/usr/bin/env python3
"""Offline analysis of clutch transitions and retained HDF5 episode quality.

No robot/XR/camera interfaces are imported. FK displacement is an estimate from
joint feedback, not an external measurement. Cross-run statistics are descriptive,
not a controlled A/B experiment. Motor torques in the report are feedback values;
calculated control-law steps are labelled separately.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import numpy as np
import h5py
import pinocchio as pin
os.environ.setdefault('MPLCONFIGDIR','/tmp/rebotarm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT/'xr_teleop/assets/reBot_Arm_DM/urdf/ReBot_Arm_DM.urdf'
KD_REQUESTED = np.array([20.,20.,20.,2.,2.,2.])
KD_WIRE = np.minimum(KD_REQUESTED,5.)


def quantiles(values):
    a=np.asarray([v for v in values if v is not None],dtype=float)
    if not a.size:return dict(n=0)
    return dict(n=int(a.size),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()))


def load(path):
    d=np.genfromtxt(path,delimiter=',',names=True,skip_header=1)
    t=d['t_mono_ns']/1e9
    t=t-t[0]
    arrays={p:np.column_stack([d[f'{p}{j}'] for j in range(1,7)])
            for p in ['qm','qik','qcmd','vcmd','qvel','tauff','taum']}
    model=pin.buildModelFromUrdf(str(URDF));data=model.createData();fid=model.getFrameId('end_link')
    xyz=[]
    for q in arrays['qm']:
        pin.framesForwardKinematics(model,data,np.r_[q,0.,0.])
        xyz.append(data.oMf[fid].translation.copy())
    arrays['xyz']=np.array(xyz)
    return d,t,arrays


def edges(d,sign):
    return [int(i) for i in np.flatnonzero(np.diff(d['following'])==sign)+1
            if not np.any(d['returning'][max(0,i-2):i+2])
            and not np.any(d['frozen'][i-1:i+1])]


def analyze(path):
    d,t,a=load(path);presses=edges(d,1);releases=edges(d,-1);events=[]
    for i in releases:
        end=i+1
        while end<len(d) and not d['following'][end] and not d['returning'][end] and t[end]-t[i]<2:
            end+=1
        if t[end-1]-t[i]<.3:continue
        delta=a['xyz'][i:end]-a['xyz'][i]
        speed=np.abs(a['qvel'][i:end,:4]).max(axis=1)
        stop=None
        for k in range(len(speed)):
            until=int(np.searchsorted(t,t[i+k]+.1,side='left'))
            if until>=end:break
            if np.all(np.abs(a['qvel'][i+k:until+1,:4])<.05):
                stop=float(t[i+k]-t[i]);break
        events.append(dict(index=i,time_s=float(t[i]),hold_window_s=float(t[end-1]-t[i]),
            max_drop_mm=float(max(0.,-delta[:,2].min()*1000)),
            end_height_change_mm=float(delta[-1,2]*1000),
            max_residual_travel_mm=float(np.linalg.norm(delta,axis=1).max()*1000),
            stop_time_s=stop,
            max_joint_drift_deg=float(np.rad2deg(np.abs(a['qm'][end-1]-a['qm'][i])).max()),
            speed_before_release_rad_s=float(np.abs(a['qvel'][i-1,:4]).max()),
            end_index=int(end)))
    def transitions(indices):
        ix=np.array(indices)
        dq=a['qcmd'][ix]-a['qcmd'][ix-1]
        dv=a['vcmd'][ix]-a['vcmd'][ix-1]
        dtau=a['tauff'][ix]-a['tauff'][ix-1]
        return dict(count=len(indices),command_position_step_deg=quantiles(np.rad2deg(np.abs(dq).max(axis=1))),
            ik_target_step_deg=quantiles(np.rad2deg(np.abs(a['qik'][ix]-a['qik'][ix-1])).max(axis=1)),
            measured_torque_same_tick_change_nm=quantiles(np.abs(a['taum'][ix]-a['taum'][ix-1]).max(axis=1)),
            calculated_command_step_requested_kd_nm=quantiles(np.abs(33*dq+KD_REQUESTED*dv+dtau).max(axis=1)),
            calculated_command_step_clipped_kd_nm=quantiles(np.abs(33*dq+KD_WIRE*dv+dtau).max(axis=1)))
    result=dict(source=str(path),rows=len(d),duration_s=float(t[-1]),
        dt_ms=quantiles(d['dt']*1000),press=transitions(presses),release=transitions(releases),
        sufficiently_long_holds=len(events),
        max_drop_mm=quantiles(e['max_drop_mm'] for e in events),
        max_residual_travel_mm=quantiles(e['max_residual_travel_mm'] for e in events),
        stop_time_s=quantiles(e['stop_time_s'] for e in events),
        stops_not_observed_in_window=sum(e['stop_time_s'] is None for e in events),
        events=events,
        release_zero_velocity_frames=int(sum(np.all(a['vcmd'][i]==0) for i in releases)),
        feedback_peak_abs_torque_nm=np.abs(a['taum']).max(axis=0).tolist(),
        peak_torque_rows=[dict(joint=j+1,index=int(k),time_s=float(t[k]),
            feedback_torque_nm=float(a['taum'][k,j]),following=bool(d['following'][k]),
            returning=bool(d['returning'][k])) for j,k in enumerate(np.abs(a['taum']).argmax(axis=0))],
        grip_stale_over_600ms_while_following=int(np.sum((d['xr_stale_s']>.6)&(d['following']>0))),
        hold_bias_saturated_rows=int(d['hold_bias_saturated'].sum()) if 'hold_bias_saturated' in d.dtype.names else None,
        gripper_feedback_minmax_rad=[float(d['g_meas'].min()),float(d['g_meas'].max())])
    return result,(d,t,a)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('telemetry',type=Path)
    ap.add_argument('--baseline',type=Path)
    ap.add_argument('--session',type=Path)
    ap.add_argument('--output-prefix',type=Path,required=True)
    args=ap.parse_args()
    current,raw=analyze(args.telemetry)
    report=dict(current=current,notes=[
        'Stop: first time J1-J4 feedback speed stays below 0.05 rad/s for at least 0.1s; holds >=0.3s, window <=2s.',
        'Calculated command steps use same feedback state to compare command fields; not measured torque.',
        'FK estimates use end_link and the current URDF; no external motion capture.',
        'Baseline and candidate are different motions; no causal improvement factor is claimed.'],
        gain_mismatch=dict(requested_kd=KD_REQUESTED.tolist(),protocol_clipped_kd=KD_WIRE.tolist(),
            installed_motorbridge_version='0.5.6',
            source='https://github.com/motorbridge/motorbridge/blob/v0.5.6/motor_vendors/damiao/src/protocol.rs',
            consequence='Earlier tests assuming kd=20 overestimate actual damping.'))
    base=None
    if args.baseline:
        base,_=analyze(args.baseline);report['baseline']=base
    quality=[]
    if args.session:
        for p in sorted(args.session.glob('*.h5')):
            with h5py.File(p) as f:
                sync=json.loads(f.attrs.get('sync_stats','{}'))
                quality.append(dict(episode=p.stem,rows=len(f['flags/clutch_active']),
                    active_rows=int(f['flags/clutch_active'][:].sum()),
                    return_rows=int(f['flags/returning'][:].sum()),
                    duration_s=float(f.attrs['duration_s']),aborted=bool(f.attrs['aborted']),
                    camera_pair_rate=sync.get('pair_rate')))
    report['retained_episodes']=quality
    args.output_prefix.parent.mkdir(parents=True,exist_ok=True)
    out=args.output_prefix.with_suffix('.json');out.write_text(json.dumps(report,indent=2)+'\n')
    csv_path=args.output_prefix.with_suffix('.csv')
    with csv_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(current['events'][0]));w.writeheader();w.writerows(current['events'])
    d,t,a=raw
    fig,axes=plt.subplots(3,2,figsize=(12,11),constrained_layout=True)
    for group,label in [(base,'Old baseline'),(current,'Fast-stop candidate')]:
        if group is None:continue
        for ax,key,xlabel in [(axes[0,0],'max_residual_travel_mm','Residual travel (mm)'),
                              (axes[0,1],'stop_time_s','Stop time (s)')]:
            vals=np.sort([e[key] for e in group['events'] if e[key] is not None])
            ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),label=label)
            ax.set(xlabel=xlabel,ylabel='Cumulative fraction');ax.legend()
    axes[0,0].set_xscale('log');axes[0,0].set_title('Descriptive comparison; motions differ')
    for event in current['events']:
        i=event['index'];end=event['end_index']
        axes[1,0].plot(t[i:end]-t[i],(a['xyz'][i:end,2]-a['xyz'][i,2])*1000,alpha=.35)
    axes[1,0].set(title='Height after release: all retained hold windows',xlabel='Seconds after release',ylabel='Height change (mm)')
    steps=np.rad2deg(np.abs(np.diff(a['qcmd'],axis=0)).max(axis=1))
    ix=np.array(edges(d,1));axes[1,1].scatter(t[ix],steps[ix-1],s=13)
    axes[1,1].set(title='Press: first-tick position command changes',xlabel='Telemetry time (s)',ylabel='Max joint step (deg)')
    worst=max(current['events'],key=lambda e:e['max_residual_travel_mm']);i=worst['index']
    sel=np.arange(max(0,i-20),worst['end_index']);x=t[sel]-t[i]
    axes[2,0].plot(x,np.rad2deg(a['qm'][sel,1]),label='J2 measured')
    axes[2,0].plot(x,np.rad2deg(a['qcmd'][sel,1]),label='J2 sent position')
    axes[2,0].set(title=f'Largest residual: telemetry t={t[i]:.2f}s',xlabel='Seconds from release',ylabel='Motor angle (deg)');axes[2,0].legend()
    axes[2,1].plot(x,a['taum'][sel,1],label='J2 measured torque')
    axes[2,1].plot(x,a['tauff'][sel,1],label='J2 sent feedforward')
    axes[2,1].set(title='Same event: support retained, residual motion remains',xlabel='Seconds from release',ylabel='Torque (N m)');axes[2,1].legend()
    for ax in axes.flat:ax.grid(alpha=.2)
    for ax in axes[2]:ax.axvline(0,color='black',ls='--',lw=.7)
    png=args.output_prefix.with_suffix('.png');fig.savefig(png,dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in current.items() if k not in ['events','peak_torque_rows']},indent=2))
    print('WORST',json.dumps(worst));print('FILES',out,csv_path,png)


if __name__=='__main__':main()
