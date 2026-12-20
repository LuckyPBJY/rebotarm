#!/usr/bin/env python3
"""Read-only raw-stream/telemetry audit; FK and spectral diagnostics are derived.

Never imports a hardware controller or changes recorded observations. Spectra
use original timestamps (Lomb-Scargle), without state resampling/interpolation.
Event windows are bounded by the next mode change; overlapping direction
windows are not counted as independent physical failures.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import pinocchio as pin
from scipy.signal import lombscargle

os.environ.setdefault('MPLCONFIGDIR', '/tmp/rebotarm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xr_teleop/rebot_b601_teleop/scripts'))
from inspect_global_timeline import inspect


def stats(x):
    x=np.asarray(x,float)
    return dict(p50=np.percentile(x,50,axis=0).tolist(),p95=np.percentile(x,95,axis=0).tolist(),
                maximum=np.max(x,axis=0).tolist()) if len(x) else None


def segments(mask):
    changes=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))


def telemetry_number(value):
    # Early V3 logs emitted the new rejected flag as a Python boolean.
    # Keep those immutable source files readable; subsequent logs use0/1.
    return {'True':1.,'False':0.}[value] if value in ('True','False') else float(value)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('episode',type=Path);ap.add_argument('--telemetry',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path);ap.add_argument('--decode-all-images',action='store_true')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    report=dict(episode=str(a.episode.resolve()),telemetry=str(a.telemetry.resolve()),
                timeline=inspect(a.episode),limitations=[
        'TCP displacement is URDF FK of motor feedback, not an external pose measurement.',
        'No state interpolation; spectra use actual timestamps. Input quantization and other-axis motion can affect spectra.',
        'Direction windows can reflect tracking lag; they do not establish an IK coordinate/sign bug.',
        'Camera coverage is audited from the actual raw streams; paired rows alone do not measure raw capture coverage.',
        'No controlled physical A/B comparison against the previous controller.'])
    with h5py.File(a.episode,'r') as f:
        s=f['streams/state'];ns=s['t_mono_ns'][:];start=int(f.attrs['start_mono_ns']);end=int(f.attrs['end_mono_ns'])
        t=(ns-start)/1e9;dt=np.diff(ns)/1e9;sequence=s['feedback_sequence'][:]
        q=s['obs/qpos'][:,:6].astype(float);qvel=s['obs/qvel'][:,:6].astype(float)
        target=s['action/qpos'][:,:6].astype(float);p=s['cmd/qpos'][:,:6].astype(float)
        v=s['cmd/vel_ff'][:].astype(float);ff=s['cmd/tau_ff'][:].astype(float);torque=s['obs/qtau'][:,:6].astype(float)
        ee=s['obs/ee_pos'][:].astype(float);goal=s['target/ee_pos'][:].astype(float)
        target_valid=s['target/valid'][:].astype(bool)
        live=json.loads(f.attrs['controller_live']);kp=np.array(live['kp']);kd=np.minimum(live['kd'],5.)
        report['metadata']=dict(duration_s=float(f.attrs['duration_s']),saved=bool(f.attrs['saved']),
            camera_scope=('dual_camera' if len(f['streams/cameras']) == 2 else 'single_camera'),
            camera_serials=list(f['streams/cameras']),live_support=live['continuous_load_support'],
            target_input_contract=live.get('target_input_contract'),
            stale_inherited_fields={k:live.get(k) for k in ('hold_resume_policy','xr_motion_threshold_m','xr_motion_threshold_rad')})
        finite={}
        for key in ('obs/qpos','obs/qvel','obs/qtau','cmd/qpos','cmd/vel_ff','cmd/tau_ff','action/qpos','obs/ee_pos'):
            finite[key]=int(np.sum(~np.isfinite(s[key][:])))
        cams={}
        for serial,c in f['streams/cameras'].items():
            numbers=c['frame_number'][:];caps=c['t_capture_mono_ns'][:]
            offset=c['state_minus_exposure_ns'][:]/1e6
            failures=[];empty=[]
            for i in range(len(numbers)):
                if a.decode_all_images or i%100==0 or i==len(numbers)-1:
                    jpeg=c['jpeg'][i]
                    if not len(jpeg):empty.append(i)
                    elif cv2.imdecode(jpeg,cv2.IMREAD_COLOR) is None:failures.append(i)
            cams[serial]=dict(frames=len(numbers),fps=(len(caps)-1)*1e9/(caps[-1]-caps[0]),
                missing_frame_numbers=int(np.maximum(np.diff(numbers)-1,0).sum()),
                exposure_gap_ms=stats(np.diff(caps)/1e6),state_exposure_abs_ms=stats(abs(offset)),
                decoded='all' if a.decode_all_images else 'every100th_and_last',decode_failures=failures,empty=empty,
                first_exposure_delay_ms=(int(caps[0])-start)/1e6,last_to_stop_ms=(end-int(caps[-1]))/1e6)
        report['integrity']=dict(states=len(ns),paired_rows=len(f['t_mono_ns']),cameras=cams,
            control_interval_ms=stats(dt*1000),gaps_over30ms=int(sum(dt>.03)),gaps_over40ms=int(sum(dt>.04)),
            finite_errors=finite,async_writer=json.loads(f.attrs['async_writer_stats']))
        urdf=Path(f.attrs['urdf_path']);actual_hash=hashlib.sha256(urdf.read_bytes()).hexdigest()
        if actual_hash!=f.attrs['urdf_sha256']:raise ValueError('URDF changed since recording')
        model=pin.buildModelFromUrdf(str(urdf));data=model.createData();fid=model.getFrameId(str(f.attrs['ee_frame']))
        def fk(values):
            result=[]
            for row in values:
                pin.framesForwardKinematics(model,data,np.r_[row,0.,0.])
                result.append(data.oMf[fid].translation.copy())
            return np.array(result)
        actual=fk(q);reference=fk(p);requested=fk(target)
        report['fk_vs_recorded_position_mm_max']=float(np.max(np.linalg.norm(actual-ee,axis=1))*1000)

    with a.telemetry.open() as f:
        records=list(csv.DictReader(line for line in f if not line.startswith('#')))
    csv_ns=np.array([int(r['t_mono_ns']) for r in records],np.int64)
    # CSV timestamps are emitted after send; a long control tick can make the
    # next state's read timestamp closer than its own CSV timestamp. Match the
    # consecutive feedback sequence and validate every measured pose instead.
    all_q=np.array([[float(r[f'qm{i}']) for i in range(1,7)] for r in records])
    first=int(np.searchsorted(csv_ns,ns[0]));candidates=[]
    for shift in range(-4,5):
        indices=(sequence-sequence[0]+first+shift).astype(int)
        if indices[0]>=0 and indices[-1]<len(records):
            candidates.append((float(np.max(abs(all_q[indices]-q))),indices))
    _,ix=min(candidates,key=lambda item:item[0])
    tele={key:np.array([telemetry_number(records[i][key]) for i in ix]) for key in records[0]}
    teleq=np.array([tele[f'qm{i}'] for i in range(1,7)]).T
    report['telemetry_alignment']=dict(method='feedback_sequence_and_all_pose_validation',
        abs_offset_ms=stats(abs(csv_ns[ix]-ns)/1e6),
        repeated_matches=int(sum(np.diff(ix)==0)),q_disagreement_rad_max=float(np.max(abs(teleq-q))))
    if np.max(abs(teleq-q))>1e-4:raise ValueError('Telemetry/state alignment failed')
    following=tele['following'].astype(bool);frozen=tele['frozen'].astype(bool)
    gravity=np.array([tele[f'gapplied{i}'] for i in range(1,7)]).T
    bias=np.array([tele[f'hold_bias{i}'] for i in range(1,7)]).T
    correction=np.array([tele[f'limit_guard_correction{i}'] for i in range(1,7)]).T
    extra=np.array([tele.get(f'velocity_feedback_tau{i}',np.zeros(len(t))) for i in range(1,7)]).T
    report['runtime_flags']={key:dict(nonzero_rows=int(sum(tele[key]!=0)),unique=np.unique(tele[key]).tolist())
        for key in ('load_fault','load_ready','load_activation','limit_guard_emergency','hold_bias_saturated','awaiting_tracking_motion','tracking_motion_requested','writer_error')}
    if 'velocity_feedback_fault' in tele:
        report['runtime_flags']['velocity_feedback_fault']=dict(
            nonzero_rows=int(np.count_nonzero(tele['velocity_feedback_fault'])),
            unique=np.unique(tele['velocity_feedback_fault']).tolist())
    report['tracking']=dict(following_seconds=float(np.sum(np.r_[dt,np.median(dt)][following])),
        reference_minus_actual_deg=stats(abs(np.degrees(p[following]-q[following]))),
        target_minus_actual_deg=stats(abs(np.degrees(target[following]-q[following]))),
        target_minus_reference_deg=stats(abs(np.degrees(target[following]-p[following]))),
        actual_reference_tcp_mm=stats(np.linalg.norm(reference[following]-actual[following],axis=1)*1000),
        actual_requested_tcp_mm=stats(np.linalg.norm(requested[following]-actual[following],axis=1)*1000),
        torque_abs_nm=stats(abs(torque)),gravity_abs_nm=stats(abs(gravity)),bias_abs_nm=stats(abs(bias)))
    interior=following[1:]&following[:-1]&~frozen[1:]
    changes={}
    for name,array in [('measured',q),('command',p),('action',target)]:
        delta=abs(np.degrees(np.diff(array,axis=0)));normal=delta[interior]
        inds=np.unravel_index(np.argmax(delta),delta.shape)
        changes[name]=dict(all_step_deg=stats(delta),continuous_follow_step_deg=stats(normal),
                           global_max_event=dict(t_s=float(t[inds[0]+1]),joint=int(inds[1]+1),step_deg=float(delta[inds])))
    changes['command_velocity_abs_rad_s']=stats(abs(v))
    consistency=np.diff(p,axis=0)/dt[:,None]-v[1:]
    changes['normal_position_discrete_velocity_disagreement_rad_s']=stats(abs(consistency[interior]))
    report['changes']=changes
    # Largest original-target steps in continuous following, rather than mode
    # rebases. Label these candidates; a single step does not prove branch flip.
    step=np.max(abs(np.degrees(np.diff(target,axis=0))),axis=1)
    candidate_ix=np.flatnonzero(interior&(step>3.))+1
    candidates=[]
    for i in candidate_ix[np.argsort(step[candidate_ix-1])[::-1]][:20]:
        candidates.append(dict(t_s=float(t[i]),max_step_deg=float(step[i-1]),
            per_joint_deg=np.degrees(target[i]-target[i-1]).tolist(),
            task_position_step_mm=float(np.linalg.norm(goal[i]-goal[i-1])*1000),
            command_step_deg=np.degrees(p[i]-p[i-1]).tolist(),
            actual_step_deg=np.degrees(q[i]-q[i-1]).tolist()))
    report['ik_step_candidates']=dict(rows_over3deg=len(candidate_ix),largest=candidates)

    press=np.flatnonzero(np.diff(following.astype(int))==1)+1
    release=np.flatnonzero(np.diff(following.astype(int))==-1)+1
    edges=np.sort(np.r_[press,release]);events=[]
    for kind,indices in [('press',press),('release',release)]:
        for i in indices:
            next_edge=edges[edges>i];stop=int(next_edge[0]) if len(next_edge) else len(t)
            tail=np.arange(i,stop);tail=tail[t[tail]-t[i]<=.5]
            if not len(tail):continue
            e=dict(kind=kind,index=int(i),t_s=float(t[i]),available_window_s=float(t[tail[-1]]-t[i]),
                actual_step_deg=np.degrees(q[i]-q[i-1]).tolist(),
                command_step_deg=np.degrees(p[i]-p[i-1]).tolist(),
                ff_step_nm=(ff[i]-ff[i-1]).tolist(),
                same_pose_drive_step_nm=(kp*(p[i]-p[i-1])+kd*(v[i]-v[i-1])+ff[i]-ff[i-1]).tolist(),
                desired_velocity_before=v[i-1].tolist(),desired_velocity_after=v[i].tolist(),
                tcp_max_down_mm=float(max(0.,np.max(actual[i,2]-actual[tail,2]))*1000),
                tcp_max_travel_mm=float(np.max(np.linalg.norm(actual[tail]-actual[i],axis=1))*1000),
                target_max_down_mm=float(max(0.,np.max(goal[i,2]-goal[tail,2]))*1000),
                max_actual_velocity_rad_s=float(np.max(abs(qvel[tail]))))
            if kind=='release':
                # Separate disappearing motion-assist terms from unexpected
                # support discontinuity; actual q is held equal in this law.
                cfg=live;amax=np.array(cfg['shaper_amax']);fc=np.array(cfg['friction_fc'])
                raw=cfg['friction_kv']*fc*np.tanh(v[i-1]/.02)
                # Read the source default eps_v explicitly in report below;
                # current config FRICTION_EPS_V is validated against the model.
                sys.path.insert(0,str(ROOT/'xr_teleop/rebot_b601_teleop'))
                from rebot_b601_teleop import config as C
                raw=cfg['friction_kv']*fc*np.tanh(v[i-1]/C.FRICTION_EPS_V)
                envelope=cfg['dynamic_friction_rate_nm_s']*abs(v[i-1])/amax
                dynamic=np.clip(raw,-envelope,envelope)
                # V4 replaces legacy dynamic friction on its selected axes.
                # Use the actual logged term, including carried-budget and
                # physical-limit taper, rather than calling it a support loss.
                motion=live['continuous_load_support'].get('motion_friction')
                if motion is not None and tele.get('identified_friction_enabled',np.zeros(len(t)))[i-1]:
                    mask=np.asarray(motion['coulomb_nm'])>0
                    logged=np.array([tele[f'identified_friction_dynamic{j}'][i-1] for j in range(1,7)])
                    dynamic=np.where(mask,logged,dynamic)
                expected=-kd*v[i-1]-dynamic+(gravity[i]-gravity[i-1])+(extra[i]-extra[i-1])
                e['expected_velocity_assist_removal_nm']=expected.tolist()
                e['unexplained_same_pose_drive_step_nm']=(np.array(e['same_pose_drive_step_nm'])-expected).tolist()
                stopped=np.max(abs(qvel[tail]),axis=1)<.03
                e['first_sustained150ms_below0p03rad_s']=None
                for lo,hi in segments(stopped):
                    if t[tail[hi-1]]-t[tail[lo]]>=.15:
                        e['first_sustained150ms_below0p03rad_s']=float(t[tail[lo]]-t[i]);break
            events.append(e)
    report['events']=events
    report['event_summary']={kind:dict(count=sum(e['kind']==kind for e in events),
        down_mm=stats([e['tcp_max_down_mm'] for e in events if e['kind']==kind]),
        travel_mm=stats([e['tcp_max_travel_mm'] for e in events if e['kind']==kind])) for kind in ('press','release')}

    # All still-reference segments are contiguous and exclude the first0.4s
    # after each mode change, without censoring measured vibration itself.
    steady=np.max(abs(v),axis=1)<.01
    for i in edges:steady[(t>=t[i])&(t<t[i]+.4)]=False
    spectra=[]
    for lo,hi in segments(steady):
        if t[hi-1]-t[lo]<1.:continue
        tt=t[lo:hi]-t[lo]
        for j in range(6):
            y=np.degrees(q[lo:hi,j]);y=y-np.polyval(np.polyfit(tt,y,1),tt)
            if np.ptp(y)<1e-10:continue
            freq=np.linspace(4.,20.,321);power=lombscargle(tt,y,2*np.pi*freq,normalize=True)
            peak=float(freq[np.argmax(power)]);angle=2*np.pi*peak*tt
            design=np.c_[np.sin(angle),np.cos(angle),np.ones(len(tt))]
            coefficients=np.linalg.lstsq(design,y,rcond=None)[0]
            spectra.append(dict(start_s=float(t[lo]),end_s=float(t[hi-1]),joint=j+1,following=bool(following[lo]),
                samples=len(tt),detrended_position_ptp_deg=float(np.ptp(y)),
                fitted4to20hz_ptp_deg=float(2*np.linalg.norm(coefficients[:2])),frequency_hz=peak,
                torque_ptp_nm=float(np.ptp(torque[lo:hi,j]))))
    report['stationary_vibration_windows']=sorted(spectra,key=lambda x:x['fitted4to20hz_ptp_deg'],reverse=True)
    # Direct task-up/actual-down windows, not smoothed/resampled states.
    direction=[]
    for i in range(len(t)):
        k=int(np.searchsorted(t,t[i]+.2))
        if k>=len(t) or not np.all(following[i:k+1]&target_valid[i:k+1]):continue
        dz=goal[k,2]-goal[i,2];actual_dz=actual[k,2]-actual[i,2]
        if dz>.005 and actual_dz<-.003:
            direction.append(dict(start_s=float(t[i]),end_s=float(t[k]),
                target_up_mm=float(dz*1000),actual_down_mm=float(-actual_dz*1000),
                reference_delta_z_mm=float((reference[k,2]-reference[i,2])*1000)))
    report['task_up_actual_down_200ms_windows']=direction
    with (a.output/'events.csv').open('w',newline='') as f:
        fields=['kind','t_s','available_window_s','tcp_max_down_mm','tcp_max_travel_mm','target_max_down_mm','max_actual_velocity_rad_s']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(events)
    (a.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    np.savez_compressed(a.output/'analysis_arrays.npz',t=t,actual=actual,reference=reference,goal=goal,
                        q=q,target=target,p=p,v=v,ff=ff,torque=torque,gravity=gravity,bias=bias,following=following)
    np.savez_compressed(a.output/'telemetry_arrays.npz',**tele)
    fig,axes=plt.subplots(3,2,figsize=(15,11),sharex=True,constrained_layout=True)
    axes[0,0].plot(t,goal[:,2]*1000,label='Task target',alpha=.7)
    axes[0,0].plot(t,reference[:,2]*1000,label='Command FK')
    axes[0,0].plot(t,actual[:,2]*1000,label='Measured FK');axes[0,0].set_ylabel('TCP Z (mm)')
    axes[0,1].plot(t,np.linalg.norm(reference-actual,axis=1)*1000,label='Command vs measured')
    axes[0,1].plot(t,np.linalg.norm(requested-reference,axis=1)*1000,label='Target vs command',alpha=.7)
    axes[0,1].set_ylabel('TCP distance (mm)')
    for ax,j in zip(axes[1],(1,2)):
        ax.plot(t,np.degrees(target[:,j]),label='Target',alpha=.65)
        ax.plot(t,np.degrees(p[:,j]),label='Command');ax.plot(t,np.degrees(q[:,j]),label='Measured')
        ax.set_ylabel(f'J{j+1} (deg)')
    axes[2,0].plot(t,torque[:,1],label='J2 measured torque',alpha=.65)
    axes[2,0].plot(t,gravity[:,1],label='J2 gravity')
    axes[2,0].plot(t,bias[:,1],label='J2 residual');axes[2,0].set_ylabel('Torque (Nm)')
    axes[2,1].plot(t,np.max(abs(v),axis=1),label='Max reference speed')
    axes[2,1].step(t,following.astype(int)*.7,label='Following x0.7',alpha=.6)
    axes[2,1].set_ylabel('Reference speed (rad/s) / mode')
    for ax in axes.flat:ax.legend(fontsize=8);ax.grid(alpha=.25);ax.set_xlabel('Episode seconds')
    fig.suptitle('Raw states and derived FK; no state interpolation; base camera only')
    fig.savefig(a.output/'overview.png',dpi=150);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('integrity','runtime_flags','tracking','event_summary','ik_step_candidates')},indent=2))
    print('Report:',a.output/'report.json')


if __name__=='__main__':main()
