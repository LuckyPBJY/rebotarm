#!/usr/bin/env python3
"""Offline lower bounds on tracking error for untouched recorded IK targets.

The Lipschitz bound is optimistic: it permits arbitrary initial state, advance
knowledge of the entire segment and unlimited acceleration/jerk. It diagnoses
impossible perfect tracking, not a permissible actual tracking error or proof
that reverse TCP motion is unavoidable. Never substitutes recorded states.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def velocity_tracking_bound(times, targets, vmax):
    """Exact minimum uniform position error for sampled vmax-Lipschitz fitting.

    For any two samples a feasible reference satisfies |p_i-p_j|<=v*dt.
    Hence2*epsilon >= |y_i-y_j|-v*dt. The maximum over all pairs is
    sufficient as well as necessary for a Lipschitz selection of the sample
    intervals [y_i-epsilon,y_i+epsilon]. Return its extremal witness.
    This is not a continuous-time interpolation of observed or target data.
    """
    times=np.asarray(times,float);targets=np.asarray(targets,float);vmax=float(vmax)
    if (times.ndim!=1 or targets.shape!=times.shape or len(times)==0 or
            not np.isfinite(np.r_[times,targets,vmax]).all() or vmax<=0 or
            np.any(np.diff(times)<=0)):
        raise ValueError('Expected finite increasing times, one target per sample and positive vmax')
    # Relative times reduce cancellation for large monotonic clock values.
    times=times-times[0]
    minimum=maximum=0;witness=(0,0);violation=0.
    rising=targets-vmax*times;falling=targets+vmax*times
    for i in range(1,len(times)):
        up=rising[i]-rising[minimum];down=falling[maximum]-falling[i]
        if up>violation:violation=float(up);witness=(minimum,i)
        if down>violation:violation=float(down);witness=(maximum,i)
        if rising[i]<rising[minimum]:minimum=i
        if falling[i]>falling[maximum]:maximum=i
    return dict(minimum_uniform_error_rad=violation/2,
                witness_indices=list(witness),pair_excess_travel_rad=violation)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dirs',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();sessions=[]
    for folder in args.analysis_dirs:
        b=dict(np.load(folder/'analysis_arrays.npz'));tele=dict(np.load(folder/'telemetry_arrays.npz'))
        quality=json.loads((folder/'report.json').read_text())
        episode=Path(quality['episode'])
        import h5py
        import pinocchio as pin
        with h5py.File(episode) as f:
            live=json.loads(f.attrs['controller_live'])
            goal=f['streams/state/target/ee_pos'][:].astype(float)
            quat=f['streams/state/target/ee_quat'][:].astype(float)
            urdf=Path(f.attrs['urdf_path']);urdf_hash=str(f.attrs['urdf_sha256']);frame_name=str(f.attrs['ee_frame'])
        if hashlib.sha256(urdf.read_bytes()).hexdigest()!=urdf_hash:
            raise ValueError('Recorded URDF changed; refusing a silently different FK audit')
        model=pin.buildModelFromUrdf(str(urdf));data=model.createData();frame=model.getFrameId(frame_name)
        vmax=np.asarray(live['shaper_vmax'],float)
        target=np.array([tele[f'target_exact{j}'] for j in range(1,7)]).T
        t=b['t'];following=b['following'];starts=np.flatnonzero(following&~np.r_[False,following[:-1]])
        rows=[]
        for lo in starts:
            off=np.flatnonzero(~following[lo:]);hi=int(lo+off[0]) if len(off) else len(t)
            if hi-lo<2:continue
            bounds=[]
            for j in range(6):
                result=velocity_tracking_bound(t[lo:hi],target[lo:hi,j],vmax[j])
                ids=np.array(result['witness_indices'])+lo
                bounds.append(dict(joint=j+1,minimum_uniform_error_deg=float(np.degrees(result['minimum_uniform_error_rad'])),
                    witness_t_s=t[ids].tolist(),witness_target_rad=target[ids,j].tolist(),
                    maximum_reachable_travel_rad=float(vmax[j]*(t[ids[1]]-t[ids[0]])),
                    reference_max_abs_target_error_deg=float(np.degrees(np.max(abs(b['p'][lo:hi,j]-target[lo:hi,j])))),
                    actual_max_abs_target_error_deg=float(np.degrees(np.max(abs(b['q'][lo:hi,j]-target[lo:hi,j]))))))
            rows.append(dict(start_s=float(t[lo]),end_s=float(t[hi-1]),samples=int(hi-lo),joint_bounds=bounds))
        mask=following[1:]&following[:-1];step_speed=abs(np.diff(target,axis=0))/np.diff(t)[:,None]
        summaries=[]
        for j in range(6):
            minima=np.array([r['joint_bounds'][j]['minimum_uniform_error_deg'] for r in rows])
            worst=int(np.argmax(minima))
            bound=rows[worst]['joint_bounds'][j]
            ids=[int(np.argmin(abs(t-value))) for value in bound['witness_t_s']]
            poses=[]
            for i in ids:
                pin.framesForwardKinematics(model,data,np.r_[target[i],0.,0.]);poses.append(data.oMf[frame].copy())
            qa,qb=[quat[i]/np.linalg.norm(quat[i]) for i in ids]
            geometry=dict(requested_translation_mm=float(np.linalg.norm(goal[ids[1]]-goal[ids[0]])*1000),
                requested_rotation_deg=float(np.degrees(2*np.arccos(np.clip(abs(qa@qb),0.,1.)))),
                ik_fk_translation_mm=float(np.linalg.norm(poses[1].translation-poses[0].translation)*1000),
                ik_fk_rotation_deg=float(np.degrees(np.linalg.norm(pin.log3(poses[0].rotation.T@poses[1].rotation)))))
            summaries.append(dict(joint=j+1,vmax_rad_s=float(vmax[j]),continuous_active_intervals=int(sum(mask)),
                target_interval_speed_exceeds_vmax=int(sum(mask&(step_speed[:,j]>vmax[j]+1e-10))),
                segment_minimum_uniform_error_deg_p50_p95_max=np.percentile(minima,[50,95,100]).tolist(),
                worst_witness_geometry=geometry,
                worst_segment=rows[worst]))
        sessions.append(dict(episode=str(episode),analysis_dir=str(folder.resolve()),
            urdf_sha256=urdf_hash,ee_frame=frame_name,
            input='unfiltered_completed_ik_joint_targets_from_exact_telemetry',
            segments=len(rows),joints=summaries,segment_bounds=rows))
    result=dict(hardware_actions=False,original_data_modified=False,observations_interpolated=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sessions=sessions,
        mathematical_scope='Exact sampled-target minimax lower bound with velocity constraint alone; each continuous-follow segment independent.',
        limitations=['It permits optimal arbitrary initial state and future knowledge, ignoring acceleration/jerk, feedback delay, load and friction.',
            'Raw IK targets are sampled solver outputs; interval slopes are not measured Pico hand speed.',
            'The result concerns the recorded IK joint path, not every possible IK branch for the Cartesian task.',
            'Stored Cartesian goals are auxiliary control-cadence observations; the unrecorded exact XR/IK schedule remains unknown.',
            'Overspeed does not authorize changing gains/scale/limits or hiding errors; the configured limits are preserved.',
            'A large lower bound does not justify all observed lag or prove reverse Cartesian motion unavoidable.',
            'This bound uses the same recorded target for every potential controller; no feedback reanchoring is involved.'])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    for session in sessions:
        print(Path(session['analysis_dir']).name)
        for joint in session['joints']:
            print('J',joint['joint'],'overspeed',joint['target_interval_speed_exceeds_vmax'],
                  'minimum uniform error deg',joint['segment_minimum_uniform_error_deg_p50_p95_max'])


if __name__=='__main__':main()
