#!/usr/bin/env python3
"""Read-only diagnosis of a live CSV; never opens a motor interface."""
import argparse,csv,json,hashlib,os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/rebotarm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    a=ap.parse_args();rows=[];before=None;previous=None;fault=None;latest=None
    with (a.capture/'raw.csv').open() as stream:
        for r in csv.DictReader(stream):
            if None in r:continue
            if r['phase']=='sampling':
                if not rows:before=previous
                rows.append(r)
            elif rows and fault is None and r['phase']=='fault_hold':fault=r
            previous=r;latest=r
    if not rows or before is None or fault is None:raise ValueError('No complete aborted probe window')
    def vector(r,name):return np.array([float(r[name+str(j)]) for j in range(1,7)])
    def q(r):return vector(r,'feedback_raw_position')
    def velocity(r):return vector(r,'feedback_raw_velocity')
    def terms(r):
        kp=vector(r,'kp');kd=np.minimum(vector(r,'kd'),5.)
        spring=kp*(vector(r,'reference')-q(r))
        damping=kd*(vector(r,'velocity_ff')-velocity(r))
        ff=vector(r,'torque_ff')
        remainder=ff-vector(r,'gravity')-vector(r,'hold_bias')-vector(r,'friction_dynamic')-vector(r,'modal_tau')
        return dict(spring=spring,damping=damping,ff=ff,estimated=spring+damping+ff,remainder=remainder)
    first=rows[0];last=rows[-1];t0=int(first['host_mono_ns']);tt=np.array([(int(r['host_mono_ns'])-t0)/1e9 for r in rows])
    qq=np.array([q(r) for r in rows]);reference=np.array([vector(r,'reference') for r in rows]);targets=np.array([vector(r,'target') for r in rows])
    def onset(j):
        found=np.flatnonzero(abs(np.degrees(qq[:,j]-qq[0,j]))>.05)
        return None if not len(found) else float(tt[found[0]])
    old,new=terms(before),terms(first)
    legacy_static=old['remainder'][2]
    expected_bias=float(before['hold_bias3'])+old['spring'][2]+legacy_static
    error=np.array([terms(r)['estimated'][2]-float(r['feedback_raw_torque3']) for r in rows])
    raw_v=np.array([velocity(r) for r in rows])
    ref_v=np.array([vector(r,'velocity_ff') for r in rows])
    snapshots=[]
    for requested in (0.,3.,4.,4.7,4.9,5.1,5.2,5.3,float(tt[-1])):
        i=int(np.argmin(abs(tt-requested)));r=rows[i];contribution=terms(r)
        snapshots.append(dict(time_s=float(tt[i]),
            J2_actual_change_deg=float(np.degrees(qq[i,1]-qq[0,1])),
            J3_actual_change_deg=float(np.degrees(qq[i,2]-qq[0,2])),
            J2_actual_speed_rad_s=float(raw_v[i,1]),J2_reference_speed_rad_s=float(ref_v[i,1]),
            J3_actual_speed_rad_s=float(raw_v[i,2]),J3_reference_speed_rad_s=float(ref_v[i,2]),
            J3_spring_nm=float(contribution['spring'][2]),J3_damping_nm=float(contribution['damping'][2]),
            J3_gravity_nm=float(r['gravity3']),J3_residual_nm=float(r['hold_bias3']),
            J3_ff_nm=float(r['torque_ff3']),J3_motor_reported_nm=float(r['feedback_raw_torque3'])))
    j3_onset=onset(2)
    pre_onset_index=0 if j3_onset is None else max(0,int(np.searchsorted(tt,j3_onset))-1)
    pre_onset=rows[pre_onset_index]
    report=dict(hardware_commands_issued=False,observation_interpolation=False,capture=str(a.capture.resolve()),
        sampling_rows=len(rows),completed_bidirectional_cycles=0,qualified_identification_complete=False,
        stopped_reason=fault['reason'],sampling_duration_s=(int(fault['host_mono_ns'])-t0)/1e9,
        actual_delta_before_fault_deg=np.degrees(q(last)-q(first)).tolist(),
        reference_delta_before_fault_deg=np.degrees(vector(last,'reference')-vector(first,'reference')).tolist(),
        target_delta_before_fault_deg=np.degrees(vector(last,'target')-vector(first,'target')).tolist(),
        actual_motion_onset_over0p05deg_s={'J2':onset(1),'J3':onset(2)},
        maximum_actual_speed_rad_s=np.max(abs(raw_v),axis=0).tolist(),
        maximum_reference_speed_rad_s=np.max(abs(ref_v),axis=0).tolist(),
        J3_change_before_motion_onset_nm={name:float(pre_onset[name+'3'])-float(first[name+'3'])
            for name in ('gravity','hold_bias','friction_dynamic','modal_tau','torque_ff')},
        selected_original_frame_snapshots=snapshots,
        J3_handoff=dict(previous_reference_error_deg=float(np.degrees(vector(before,'reference')[2]-q(before)[2])),
            previous_spring_nm=float(old['spring'][2]),previous_other_ff_nm=float(legacy_static),
            transferred_bias_nm=float(first['hold_bias3']),algebraic_expected_bias_nm=float(expected_bias),
            reconstruction_error_nm=float(first['hold_bias3'])-float(expected_bias),
            gravity_at_start_nm=float(first['gravity3']),identified_carried_subset_of_bias_nm=float(first['friction_carried3']),
            same_pose_non_damping_drive_change_nm=float((new['spring']+new['ff']-old['spring']-old['ff'])[2])),
        J3_estimated_minus_motor_reported_torque_abs_p50_p95_max_nm=np.percentile(abs(error),[50,95,100]).tolist(),
        feedback_incomplete_rows=sum(float(r['feedback_complete'])!=1 for r in rows),
        sdk_fault_rows=sum(float(r['sdk_fault'])!=0 for r in rows),maximum_control_dt_ms=max(float(r['control_dt']) for r in rows)*1000,
        latest_phase=latest['phase'],physical_cause_uniquely_identified=False,
        conclusions=['J3 requested and reference positions are constant during this probe; its motion is at the execution layer.',
            'The measured-pose handoff preserves commanded drive; it does not create an instantaneous drive jump.',
            'J3 starts with inherited spring/static-friction drive folded into a residual bias. Carried friction is a subset of that bias, not another additive torque.',
            'This evidence does not uniquely separate true gravity error, static friction, mechanical coupling and previous operator support.',
            'The delayed J2 breakaway and fast following J3 excursion are consistent with coupled stick-slip, but do not uniquely prove that mechanism.',
            'Before J3 motion onset the residual changes only slightly, so its retirement is not a large initial torque step.',
            'A completed opposite-direction J3 motion at matching poses is still needed for gravity/friction separation.'],
        limitations=['Reported torque and decoder timestamps are motor/SDK telemetry, not independent shaft torque or hardware sampling timestamps.',
            'Nominal MIT-law reconstruction assumes the protocol Kd ceiling of 5 and does not include quantization, packet delay or current-loop dynamics.',
            'No physical friction/load model is fitted from this one aborted motion, and no control candidate is deployed.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out=a.capture/'diagnosis';out.mkdir(exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True,constrained_layout=True)
    for j in (1,2):
        axes[0].plot(tt,np.degrees(qq[:,j]-qq[0,j]),label=f'J{j+1} measured')
        axes[0].plot(tt,np.degrees(reference[:,j]-reference[0,j]),'--',label=f'J{j+1} reference')
    axes[0].set_ylabel('Change (deg)')
    for name,prefix in [('Gravity','gravity'),('Residual (includes carried friction)','hold_bias'),('Modal velocity feedback','modal_tau')]:
        axes[1].plot(tt,[float(r[prefix+'3']) for r in rows],label=name)
    axes[1].set_ylabel('J3 contribution (Nm)')
    axes[2].plot(tt,[float(r['feedback_raw_torque3']) for r in rows],label='Motor reported torque')
    axes[2].plot(tt,[terms(r)['estimated'][2] for r in rows],label='Nominal MIT-law estimate',alpha=.8)
    axes[2].set_ylabel('J3 torque (Nm)');axes[2].set_xlabel('Time since probe activation (s)')
    for ax in axes:ax.axvline(3.,color='gray',linestyle=':',label='J2 target starts');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'probe_diagnosis.png',dpi=150);plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
