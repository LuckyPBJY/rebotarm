#!/usr/bin/env python3
"""Replay recorded targets/feedback through legacy and candidate command laws.
This tests command generation only: recorded physical feedback is fixed, and
must never be presented as the new controller's predicted robot motion.
"""
import argparse,csv,json,sys,time
from pathlib import Path
import h5py,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import JointController,Command


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode',type=Path,required=True);ap.add_argument('--telemetry',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with h5py.File(a.episode,'r') as f:
        start=int(f.attrs['start_mono_ns']);end=int(f.attrs['end_mono_ns']);meta=json.loads(f.attrs['controller_live']);s=f['streams/state']
        ns=s['t_mono_ns'][:];t=(ns-start)/1e9;q=s['obs/qpos'][:,:6];vel=s['obs/qvel'][:,:6];target=s['action/qpos'][:,:6]
        recorded=s['cmd/qpos'][:,:6];recorded_v=s['cmd/vel_ff'][:];recorded_ff=s['cmd/tau_ff'][:]
        following=s['flags/clutch_active'][:].astype(bool);ret=s['flags/returning'][:].astype(bool);frozen=s['flags/frozen'][:].astype(bool)
    with a.telemetry.open() as source:
        next(source);rows=[r for r in csv.DictReader(source) if start-50_000_000<=int(r['t_mono_ns'])<=end+50_000_000]
    stamps=np.array([int(r['t_mono_ns']) for r in rows],dtype=np.int64)
    nearest=np.searchsorted(stamps,ns).clip(0,len(stamps)-1);left=np.maximum(nearest-1,0)
    nearest=np.where(abs(stamps[left]-ns)<abs(stamps[nearest]-ns),left,nearest)
    if np.max(abs(stamps[nearest]-ns))>15_000_000:raise RuntimeError('Telemetry/control rows cannot be aligned within15ms')
    dt=np.array([float(rows[i]['dt']) for i in nearest]);motion=np.array([bool(int(rows[i]['tracking_motion_requested'])) for i in nearest])
    outputs={};summary={}
    for enabled in [False,True]:
        jc=JointController(6,kp=meta['kp'],kd=meta['kd'],ki=meta['ki'],vmax=meta['shaper_vmax'][0],
            omega=meta['shaper_omega'],amax=meta['shaper_amax'],jmax=meta['shaper_jmax'],
            smooth_velocity_limit=meta['smooth_velocity_limit'],dynamic_friction_rate=meta['dynamic_friction_rate_nm_s'],
            enable_hold_transfer=meta['hold_transfer'],joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
            continuous_limit_guard=enabled)
        jc.reset(recorded[0]);jc.hold_bias=np.array(meta['hold_bias_nm'],dtype=float)
        jc._fric_static=recorded_ff[0]-jc.hold_bias
        jc._last_command=Command(recorded[0].copy(),recorded_v[0].copy(),jc.kp.copy(),jc.kd.copy(),recorded_ff[0].copy())
        positions=[recorded[0].copy()];velocities=[recorded_v[0].copy()];ff=[recorded_ff[0].copy()];corrections=[np.zeros(6)];emergency=[False];cost=[]
        for i in range(1,len(q)):
            before=bool(following[i-1] and not frozen[i-1] or ret[i-1]);now=bool(following[i] and not frozen[i] or ret[i])
            if before and not now:jc.enter_hold(q[i])
            elif now and not before:jc.resume_tracking(q[i])
            jc.set_tracking_motion(bool(ret[i] or (now and motion[i])))
            begin=time.perf_counter_ns();cmd=jc.step(target[i],q[i],float(dt[i]),vel[i]);cost.append((time.perf_counter_ns()-begin)/1e6)
            positions.append(cmd.pos.copy());velocities.append(cmd.vel.copy());ff.append(cmd.tau.copy());corrections.append(jc.limit_guard_correction.copy());emergency.append(jc.limit_guard_emergency)
        name='candidate' if enabled else 'legacy';positions=np.array(positions);velocities=np.array(velocities);ff=np.array(ff);emergency=np.array(emergency)
        active=following[1:]&following[:-1]&~frozen[1:]&~ret[1:]&~emergency[1:]
        discrete=np.diff(positions,axis=0)/dt[1:,None];mismatch=abs(discrete-velocities[1:])
        consistent=(abs(discrete)>1e-5)&(abs(velocities[1:])>1e-5)
        sign_mismatch=(np.sign(discrete)!=np.sign(velocities[1:]))&consistent
        summary[name]=dict(nonfinite_commands=int(np.sum(~np.isfinite(np.c_[positions,velocities,ff]))),
            max_reference_step_deg=np.degrees(abs(np.diff(positions,axis=0))[active]).max(axis=0).tolist(),
            max_velocity_rad_s=abs(velocities).max(axis=0).tolist(),
            max_discrete_velocity_disagreement_rad_s=mismatch[active].max(axis=0).tolist(),
            position_velocity_sign_mismatch_rows=int(np.any(sign_mismatch[active],axis=1).sum()),
            hard_bound_violations=int(np.sum(np.any((positions<C.ARM_LOWER-1e-9)|(positions>C.ARM_UPPER+1e-9),axis=1))),
            emergency_rows=int(emergency.sum()),step_runtime_ms_p50_p95_max=np.percentile(cost,[50,95,100]).tolist())
        if not enabled:
            summary[name]['recorded_position_disagreement_deg_p50_p95_max']=np.percentile(np.degrees(abs(positions-recorded)),[50,95,100],axis=0).tolist()
            summary[name]['recorded_ff_disagreement_nm_p50_p95_max']=np.percentile(abs(ff-recorded_ff),[50,95,100],axis=0).tolist()
        outputs[name]=dict(p=positions,v=velocities,ff=ff,correction=np.array(corrections))
    i=int(np.argmin(abs(t-96.577022614)));event={}
    for name,o in outputs.items():
        event[name]=dict(reference_prev_deg=float(np.degrees(o['p'][i-1,2])),reference_deg=float(np.degrees(o['p'][i,2])),
                        delta_deg=float(np.degrees(o['p'][i,2]-o['p'][i-1,2])),velocity_ff_rad_s=float(o['v'][i,2]),
                        force_correction_nm=float(o['correction'][i,2]))
    baseline_reproduction=np.max(np.degrees(abs(outputs['legacy']['p']-recorded)))<.02
    checks=dict(legacy_reproduces_recorded_commands_within_0p02deg=bool(baseline_reproduction),
        candidate_finite=summary['candidate']['nonfinite_commands']==0,
        candidate_within_joint_bounds=summary['candidate']['hard_bound_violations']==0,
        candidate_no_emergency_on_episode=summary['candidate']['emergency_rows']==0,
        candidate_velocity_consistent=max(summary['candidate']['max_discrete_velocity_disagreement_rad_s'])<1e-7,
        candidate_no_sign_mismatch=summary['candidate']['position_velocity_sign_mismatch_rows']==0,
        candidate_velocity_within_0p6=max(summary['candidate']['max_velocity_rad_s'])<=.600001)
    report=dict(source=str(a.episode),states=len(q),telemetry_alignment_ms_p50_p95_max=(np.percentile(abs(stamps[nearest]-ns),[50,95,100])/1e6).tolist(),
        controller_comparison=summary,threshold_event_96p577s=event,checks=checks,offline_passed=all(checks.values()),
        hardware_validated=False,limitations=['Recorded feedback is fixed. This validates command generation, not corrected real-arm tracking, direction or sag.',
        'Continuous load compensation and coordinated tracking remain separate work; this feature addresses near-limit command discontinuity.'])
    (a.output/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'replay_arrays.npz',t=t,q=q,recorded=recorded,legacy=outputs['legacy']['p'],candidate=outputs['candidate']['p'],
                        legacy_v=outputs['legacy']['v'],candidate_v=outputs['candidate']['v'],candidate_ff=outputs['candidate']['ff'])
    print(json.dumps(report,indent=2))
    return int(not report['offline_passed'])


if __name__=='__main__':raise SystemExit(main())
