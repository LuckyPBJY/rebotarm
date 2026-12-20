#!/usr/bin/env python3
"""Original-frame J3 probe diagnosis and local force fit; no hardware APIs.

Finite differences derive acceleration without replacing measured q or v.
All dynamics/friction estimates remain conditional on nominal URDF inertia
and motor-reported torque. A local fit is not a hardware-accepted model.
"""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

os.environ.setdefault('MPLCONFIGDIR','/tmp/rebotarm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    args=ap.parse_args();rows=[];fault=None
    with (args.capture/'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:continue
            if row['phase']=='sampling':rows.append(row)
            elif rows and row['phase']=='fault_hold':fault=row;break
    if len(rows)<100 or fault is None:raise ValueError('An aborted measured probe is required')
    def arr(name):return np.array([[float(r[f'{name}{j}']) for j in range(1,7)] for r in rows])
    q,v,tau=[arr('feedback_raw_'+name) for name in ('position','velocity','torque')]
    ref,vr,ff=map(arr,('reference','velocity_ff','torque_ff'))
    target=arr('target');leg=np.array([int(r['leg']) for r in rows])
    ns=np.array([int(r['observation_read_end_ns']) for r in rows],dtype=np.int64);t=(ns-ns[0])/1e9
    if np.any(np.diff(t)<=0):raise ValueError('Feedback epochs do not advance')
    manifest=json.loads((args.capture/'manifest.json').read_text());plan=json.loads(Path(manifest['source_plan']).read_text())
    urdf=Path(plan['urdf_path'])
    if hashlib.sha256(urdf.read_bytes()).hexdigest()!=plan['urdf_sha256']:raise ValueError('URDF changed')
    model=pin.buildModelFromUrdf(str(urdf));data=model.createData();mass=[];gravity=[];coriolis=[]
    for qq,vv in zip(q,v):
        qq8=np.r_[qq,0.,0.];vv8=np.r_[vv,0.,0.]
        mm=pin.crba(model,data,qq8)[:6,:6].copy();mass.append(.5*(mm+mm.T))
        gg=pin.computeGeneralizedGravity(model,data,qq8)[:6].copy();gravity.append(gg)
        coriolis.append(pin.nonLinearEffects(model,data,qq8,vv8)[:6].copy()-gg)
    mass,gravity,coriolis=map(np.asarray,(mass,gravity,coriolis))
    fits=[];dynamics={}
    for half in (1,2,4):
        ids=np.arange(half,len(rows)-half)
        acceleration=(v[ids+half]-v[ids-half])/(t[ids+half]-t[ids-half])[:,None]
        dynamic=np.einsum('nij,nj->ni',mass[ids],acceleration)+coriolis[ids]
        values=np.full_like(q,np.nan);values[ids]=dynamic;dynamics[half]=values
        good=(abs(v[ids,2])>.015)&(abs(v[ids,2])<.25)&(abs(dynamic[:,2])<.3)
        good&=np.max(abs(v[ids][:,[0,1,3,4,5]]),axis=1)<.03
        selected=ids[good];response=tau[selected,2]-gravity[selected,2]-dynamic[good,2]
        design=np.c_[np.ones(len(selected)),np.sign(v[selected,2]),v[selected,2]]
        positive=int(sum(v[selected,2]>0));negative=len(selected)-positive
        result=dict(derivative_half_span_frames=half,rows=len(selected),positive_rows=positive,negative_rows=negative,
            original_row_indices=selected.tolist(),hardware_validated=False)
        if min(positive,negative)>=6:
            fit=least_squares(lambda b:design@b-response,[0.,2.,0.],bounds=([-3.,0.,0.],[3.,8.,20.]),loss='soft_l1',f_scale=.15)
            result.update(parameter_order=['local_gravity_and_torque_bias_offset_nm','symmetric_kinetic_coulomb_nm','viscous_nm_s_rad'],
                parameters=fit.x.tolist(),absolute_residual_nm_p50_p95=np.percentile(abs(design@fit.x-response),[50,95]).tolist(),
                design_condition_number=float(np.linalg.cond(design)),
                speed_abs_rad_s_range=[float(abs(v[selected,2]).min()),float(abs(v[selected,2]).max())])
        fits.append(result)
    # Original-frame nearby-pose/opposite-speed matching, not synthetic states.
    dyn=dynamics[2];good=np.isfinite(dyn[:,2])&(abs(dyn[:,2])<.3)&(abs(v[:,2])>.015)&(abs(v[:,2])<.25)
    good&=np.max(abs(v[:,[0,1,3,4,5]]),axis=1)<.03
    pos=np.flatnonzero(good&(v[:,2]>0));neg=np.flatnonzero(good&(v[:,2]<0));pairs=[]
    if len(pos) and len(neg):
        features=np.c_[q[:,1:]/.025,abs(v[:,2])/.025]
        distances,forward=cKDTree(features[neg]).query(features[pos]);_,backward=cKDTree(features[pos]).query(features[neg])
        mutual=(backward[forward]==np.arange(len(pos)))&(distances<=1.)
        for i,k in zip(pos[mutual],neg[forward[mutual]]):
            rp=tau[i,2]-gravity[i,2]-dyn[i,2];rn=tau[k,2]-gravity[k,2]-dyn[k,2]
            pairs.append(dict(positive_row=int(i),negative_row=int(k),positive_time_s=float(t[i]),negative_time_s=float(t[k]),
                maximum_non_yaw_pose_difference_deg=float(np.degrees(abs(q[i,1:]-q[k,1:])).max()),
                speed_difference_rad_s=float(abs(abs(v[i,2])-abs(v[k,2]))),
                even_residual_nm=float((rp+rn)/2),odd_friction_nm=float((rp-rn)/2)))
    events=[];last=-1.
    for i in range(10,len(rows)-3):
        if abs(v[i,2])<=.04 or abs(v[i-1,2])>.04 or t[i]-last<.3:continue
        direction=np.sign(v[i,2])
        if not np.all(v[i:i+3,2]*direction>.025):continue
        before=(t>=t[i]-.16)&(t<t[i])
        if np.mean(abs(v[before,2]))>.015 or direction*vr[i,2]<=.003:continue
        eligible=np.flatnonzero((t>=t[i]-.2)&(t<=t[i])&(abs(v[:,2])<.03))
        if not len(eligible):continue
        net=direction*(tau[eligible,2]-gravity[eligible,2]);peak=int(eligible[np.argmax(net)])
        events.append(dict(onset_s=float(t[i]),leg=int(leg[i]),direction=int(direction),
            pre_motion_torque_minus_nominal_gravity_nm=float(tau[peak,2]-gravity[peak,2]),
            preceding_reference_error_deg=float(np.degrees(ref[peak,2]-q[peak,2])),
            observed_peak_row=int(peak),onset_row=int(i)))
        last=t[i]
    segments=[]
    for index in sorted(set(leg)):
        select=leg==index;other=np.array([0,1,3,4,5])
        segments.append(dict(leg=int(index),first_s=float(t[select][0]),last_s=float(t[select][-1]),rows=int(sum(select)),
            J3_actual_range_deg=np.degrees([q[select,2].min(),q[select,2].max()]).tolist(),
            J3_actual_peak_speed_rad_s=float(abs(v[select,2]).max()),J3_reference_peak_speed_rad_s=float(abs(vr[select,2]).max()),
            J3_maximum_reference_error_deg=float(np.degrees(abs(ref[select,2]-q[select,2])).max()),
            other_joint_actual_peak_to_peak_deg=np.degrees(np.ptp(q[select][:,other],axis=0)).tolist()))
    report=dict(hardware_commands_issued=False,observations_interpolated=False,hardware_validated=False,
        sampling_rows=len(rows),completed_legs=int(fault['leg']),planned_legs=16,stop_reason=fault['reason'],
        nominal_urdf_sha256=plan['urdf_sha256'],
        fault_observed_velocity_rad_s=[float(fault[f'feedback_raw_velocity{j}']) for j in range(1,7)],
        fault_reference_is_already_rebased_hold=True,
        J3_sampling_peak_speed_rad_s=float(abs(v[:,2]).max()),J3_reference_peak_speed_rad_s=float(abs(vr[:,2]).max()),
        reference_other_joint_peak_to_peak_deg=np.degrees(np.ptp(ref[:,[0,1,3,4,5]],axis=0)).tolist(),
        sdk_fault_rows=sum(int(r['sdk_fault']) for r in rows),incomplete_feedback_rows=sum(not int(r['feedback_complete']) for r in rows),
        segments=segments,breakaway_events=events,local_moving_force_fits=fits,mutual_opposite_direction_pairs=pairs,
        pair_local_even_residual_nm_p10_p50_p90=np.percentile([p['even_residual_nm'] for p in pairs],[10,50,90]).tolist() if pairs else None,
        pair_local_odd_friction_nm_p10_p50_p90=np.percentile([p['odd_friction_nm'] for p in pairs],[10,50,90]).tolist() if pairs else None,
        limitations=['Local moving fits combine gravity-model error and motor torque bias; no physical mass is identified.',
            'Static breakaway, kinetic friction, transmission compliance and drive dynamics are not uniquely separated.',
            'Differenced quantized velocity and nominal inertia introduce uncertainty; multiple spans are reported.',
            'The protocol completed six legs, not all sixteen or a globally accepted identification.',
            'A stationary actual joint can satisfy the protocol dwell test while several degrees from its reference.'])
    out=args.capture/'diagnosis';out.mkdir(exist_ok=True)
    (out/'breakaway_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(out/'probe_arrays.npz',t=t,q=q,v=v,tau=tau,reference=ref,reference_v=vr,target=target,ff=ff,leg=leg,gravity=gravity,dynamic=dyn)
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True,constrained_layout=True)
    axes[0].plot(t,np.degrees(q[:,2]),label='J3 measured');axes[0].plot(t,np.degrees(ref[:,2]),'--',label='J3 reference');axes[0].set_ylabel('Position (deg)')
    axes[1].plot(t,v[:,2],label='J3 measured velocity');axes[1].plot(t,vr[:,2],'--',label='J3 reference velocity');axes[1].axhline(.2,color='red',alpha=.4);axes[1].axhline(-.2,color='red',alpha=.4);axes[1].set_ylabel('Velocity (rad/s)')
    axes[2].plot(t,tau[:,2]-gravity[:,2],label='Motor torque minus nominal gravity');axes[2].plot(t,dyn[:,2],alpha=.6,label='Nominal dynamic term (derived)');axes[2].set_ylabel('Torque (Nm)');axes[2].set_xlabel('Time since probe start (s)')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'breakaway_analysis.png',dpi=150);plt.close(fig)
    print(json.dumps({k:value for k,value in report.items() if k not in ('local_moving_force_fits','mutual_opposite_direction_pairs')},indent=2))
    print('fits',json.dumps([{k:v for k,v in fit.items() if k!='original_row_indices'} for fit in fits],indent=2))


if __name__=='__main__':main()
