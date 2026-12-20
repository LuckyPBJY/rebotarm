#!/usr/bin/env python3
"""Original-state slow-reference/stalled-joint force decomposition; offline only.

Selects diagnostic rows without changing, smoothing or interpolating them.
Reference and actual tracking errors are separate from raw IK-path feasibility.
Motor current torque, unknown contact and model errors limit causal inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'))
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop import config as C


def groups(t, mask):
    ids=np.flatnonzero(mask)
    if not len(ids):return []
    split=np.flatnonzero((np.diff(ids)!=1)|(np.diff(t[ids])>.03))+1
    return np.split(ids,split)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dirs',type=Path,nargs='+',required=True)
    ap.add_argument('--gravity-model',type=Path,required=True)
    ap.add_argument('--friction-model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();gm=GravityFF(a.gravity_model,allow_unvalidated=True)
    fm=json.loads(a.friction_model.read_text());sessions=[]
    for folder in a.analysis_dirs:
        b=dict(np.load(folder/'analysis_arrays.npz'));tele=dict(np.load(folder/'telemetry_arrays.npz'))
        d=dict(np.load(folder/'derived_dynamics.npz'));t=b['t'];q=b['q'];follow=b['following']
        episode=Path(json.loads((folder/'report.json').read_text())['episode'])
        with h5py.File(episode) as f:live=json.loads(f.attrs['controller_live'])
        kp=np.asarray(live['kp']);v=np.array([tele[f'qvel{j}'] for j in range(1,7)]).T
        G=d['G' if 'G' in d else 'gravity'];H=d['H' if 'H' in d else 'dynamic']
        fitG=np.array([gm.torque(pose) for pose in q])
        p=np.array([tele[f'reference_p_exact{j}'] for j in range(1,7)]).T
        vr=np.array([tele[f'reference_v_exact{j}'] for j in range(1,7)]).T
        modal=np.array([tele[f'velocity_feedback_tau{j}'] for j in range(1,7)]).T
        identified_active=live.get('identified_friction') is not None
        dynamic=(np.array([tele[f'identified_friction_dynamic{j}'] for j in range(1,7)]).T
                 if identified_active else np.zeros_like(q))
        applied=np.array([tele[f'gapplied{j}'] for j in range(1,7)]).T
        residual=b['torque']-G-H;fitted_residual=b['torque']-fitG-H
        remaining_ff=b['ff']-applied-b['bias']-modal-dynamic
        err=p-q;direction=np.sign(vr);kinetic=np.asarray(fm['coulomb_nm'])+np.asarray(fm['load_coefficient'])*abs(G)
        transition=np.r_[False,np.diff(follow.astype(int))!=0];boundary=np.zeros(len(t),bool)
        for event in t[transition]:boundary|=abs(t-event)<=.15
        joint_rows=[]
        for j in (1,2):
            interior=(q[:,j]>C.ARM_LOWER[j]+.105)&(q[:,j]<C.ARM_UPPER[j]-.105)
            stalled=follow&interior&(abs(v[:,j])<.03)&(direction[:,j]*err[:,j]>np.radians(1.))&(abs(H[:,j])<.5)
            masks={'slow_reference':stalled&(abs(vr[:,j])>=.03)&(abs(vr[:,j])<=.15),
                   'all_moving_reference':stalled&(abs(vr[:,j])>=.03)}
            subsets=[]
            for name,mask in masks.items():
                ids=np.flatnonzero(mask);detail=[]
                for group in groups(t,mask):
                    if len(group)<5 or t[group[-1]]-t[group[0]]<.08:continue
                    lo,hi=int(group[0]),int(group[-1]);s=np.sign(vr[group,j]);other=2 if j==1 else 1
                    detail.append(dict(start_s=float(t[lo]),end_s=float(t[hi]),rows=len(group),
                        near_follow_transition_rows=int(sum(boundary[group])),
                        actual_joint_travel_deg=float(np.degrees(q[hi,j]-q[lo,j])),
                        reference_joint_travel_deg=float(np.degrees(p[hi,j]-p[lo,j])),
                        other_joint=other+1,other_actual_travel_deg=float(np.degrees(q[hi,other]-q[lo,other])),
                        error_abs_deg_p50_max=np.percentile(abs(np.degrees(err[group,j])),[50,100]).tolist(),
                        reference_speed_abs_rad_s_p50_max=np.percentile(abs(vr[group,j]),[50,100]).tolist(),
                        observed_resistance_in_motion_direction_nm_p50_max=np.percentile(s*residual[group,j],[50,100]).tolist(),
                        fitted_resistance_in_motion_direction_nm_p50_max=np.percentile(s*fitted_residual[group,j],[50,100]).tolist(),
                        kinetic_model_nm_p50_max=np.percentile(kinetic[group,j],[50,100]).tolist(),
                        recorded_dynamic_assist_in_motion_direction_nm_p50=float(np.median(s*dynamic[group,j])),
                        recorded_static_assist_in_motion_direction_nm_p50=float(np.median(s*remaining_ff[group,j])),
                        recorded_carried_bias_in_motion_direction_nm_p50=float(np.median(s*b['bias'][group,j])),
                        recorded_modal_assist_in_motion_direction_nm_p50=float(np.median(s*modal[group,j])),
                        recorded_spring_torque_in_motion_direction_nm_p50=float(np.median(s*kp[j]*err[group,j])),
                        actual_tcp_z_change_mm=float((b['actual'][hi,2]-b['actual'][lo,2])*1000),
                        reference_tcp_z_change_mm=float((b['reference'][hi,2]-b['reference'][lo,2])*1000)))
                def percentile(value):return np.percentile(value,[50,95,100]).tolist() if len(ids) else None
                subsets.append(dict(name=name,rows=len(ids),interior_nontransition_rows=int(sum(mask&~boundary)),
                    error_abs_deg_p50_p95_max=percentile(abs(np.degrees(err[ids,j]))),
                    observed_signed_resistance_nm_p50_p95_max=percentile(direction[ids,j]*residual[ids,j]),
                    fitted_signed_resistance_nm_p50_p95_max=percentile(direction[ids,j]*fitted_residual[ids,j]),
                    runs=sorted(detail,key=lambda r:r['end_s']-r['start_s'],reverse=True)))
            joint_rows.append(dict(joint=j+1,subsets=subsets))
        sessions.append(dict(episode=str(episode),analysis_dir=str(folder.resolve()),
            identified_dynamic_friction_recorded=identified_active,joint_results=joint_rows))
    report=dict(hardware_actions=False,original_data_modified=False,observations_interpolated=False,sessions=sessions,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gravity_model_sha256=hashlib.sha256(a.gravity_model.read_bytes()).hexdigest(),
        friction_model_sha256=hashlib.sha256(a.friction_model.read_bytes()).hexdigest(),
        selection=dict(joints=[2,3],measured_speed_abs_below_rad_s=.03,reference_error_along_motion_above_deg=1.,
            physical_interior_margin_rad=.105,dynamic_term_abs_below_nm=.5,slow_reference_speed_rad_s=[.03,.15]),
        limitations=['Motor torque is a current estimate, not an independent load cell; gravity and dynamic correction are conditional.',
            'Unnoticed contact or actuator effects cannot be uniquely separated from load-dependent stiction.',
            'Force components use same-cadence diagnostics; per-motor transport delay remains unresolved in old recordings.',
            'Static assist is the non-gravity/non-bias/non-modal/non-identified-dynamic remainder; Ki0 in these recordings.',
            'A velocity bin near zero is not proof of exact zero motion; raw position travel is reported for every sustained run.',
            'Run screening is diagnostic only and neither deletes observations nor installs a controller.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    for session in sessions:
        print(Path(session['analysis_dir']).name)
        for joint in session['joint_results']:
            for subset in joint['subsets']:
                print('J',joint['joint'],subset['name'],'rows',subset['rows'],'nontransition',subset['interior_nontransition_rows'],
                      'sustained',len(subset['runs']),'max',subset['runs'][:1])


if __name__=='__main__':main()
