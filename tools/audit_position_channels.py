#!/usr/bin/env python3
"""Audit p_m/xout observation boundaries; no encoder correction is applied.

Pairs contain two actual sequential replies and their time separation. Fits
are diagnostics, never interpolated robot states or a shaft calibration.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from fit_timed_friction_model import POSITION_CODE
from analyze_full_capture_trial import nearest_indices


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);a=ap.parse_args()
    folder=a.capture.resolve();native=[r for r in read(folder/'native_observations.csv') if r['phase']=='sampling']
    ns=np.array([int(r['feedback_decoded_time_lower_ns3']) for r in native],np.int64)
    q=np.array([float(r['feedback_raw_position3']) for r in native]);v=np.array([float(r['feedback_raw_velocity3']) for r in native])
    positions=[r for r in read(folder/'output_positions.csv') if r['phase']=='sampling' and not r['error']]
    pm=[r for r in positions if r['rid']=='80'];xo=[r for r in positions if r['rid']=='81']
    def epochs(rows):return np.array([(int(r['host_start_ns'])+int(r['host_end_ns']))//2 for r in rows],np.int64)
    pt,xt=epochs(pm),epochs(xo);paired=nearest_indices(pt,xt);ni=nearest_indices(ns,xt)
    last=np.zeros(len(v));direction=0
    for i,value in enumerate(v):
        if abs(value)>.03:direction=int(np.sign(value))
        last[i]=direction
    data=[];records=[]
    for index,(pr,nr) in enumerate(zip(paired,ni)):
        before=np.searchsorted(ns,xt[index]-80_000_000);after=np.searchsorted(ns,xt[index]+80_000_000)
        if after-before<8 or abs(pt[pr]-xt[index])>25_000_000:continue
        if max(abs(v[before:after]))>.015 or np.ptp(q[before:after])>2*POSITION_CODE+2e-6:continue
        qm=float(pm[pr]['value']);ql=float(xo[index]['value']);tau=float(native[nr]['feedback_raw_torque3'])
        late=int(xo[index]['leg'])>=4
        data.append([qm,ql,tau,last[nr],late])
        records.append(dict(pm_query_id=int(pm[pr]['query_id']),xout_query_id=int(xo[index]['query_id']),
            pm_host_mid_ns=int(pt[pr]),xout_host_mid_ns=int(xt[index]),reply_midpoint_separation_ms=float(abs(pt[pr]-xt[index])*1e-6),
            original_native_observation_id=int(native[nr]['observation_id'])))
    data=np.array(data);qm,ql,tau,history,late=data.T;train=late==0;valid=late==1
    centre=float(np.mean(qm[train]));tc=float(np.mean(tau[train]));angle=qm-centre
    y=qm-ql;x=np.c_[np.ones(len(qm)),angle,angle**2,tau-tc,history]
    assessments=[]
    for name,columns in [('constant_zero_difference',1),('angle_linear',2),('angle_quadratic',3),
                         ('angle_quadratic_and_reported_torque',4),('angle_torque_and_last_motion_direction',5)]:
        p=np.linalg.lstsq(x[train,:columns],y[train],rcond=None)[0];error=y-x[:,:columns]@p
        assessments.append(dict(model=name,coefficients=p.tolist(),training_rms_deg=float(np.degrees(np.sqrt(np.mean(error[train]**2)))),
            held_out_rms_deg=float(np.degrees(np.sqrt(np.mean(error[valid]**2)))),
            held_out_abs_error_deg_p95=float(np.percentile(abs(np.degrees(error[valid])),95))))
    report=dict(schema='position_channel_boundary_review_v1',capture=str(folder),hardware_commands_issued=False,
        observations_rewritten=False,observations_interpolated=False,encoder_correction_applied=False,
        quiet_original_pairs=len(data),first_four_legs_training_pairs=int(sum(train)),last_four_legs_held_out_pairs=int(sum(valid)),
        observed_quiet_pm_minus_xout_deg_p0_p5_p50_p95_p100=np.degrees(np.percentile(y,[0,5,50,95,100])).tolist(),
        maximum_pair_midpoint_separation_ms=max(r['reply_midpoint_separation_ms'] for r in records),
        angle_centre_rad=centre,torque_centre_nm=tc,diagnostic_fits=assessments,original_pair_provenance=records,
        actual_output_shaft_stiffness_identified=False,actual_encoder_error_calibrated=False,physical_fault_cause_identified=False,
        manufacturer_manual=dict(author='DAMIAO',version='V1.0 2025-01-10',
            url='https://doc.switch-science.com/media/files/5e033168-99f1-4d2d-b758-e03192a1f071.pdf',
            facts=['Two 14-bit magnetic encoders are specified.','Register80 is motor position; register81 is output shaft position.'],
            not_established=['Firmware-specific selection/filtering of feedback encoders.','Output encoder absolute accuracy or loaded torsional calibration.']),
        nominal_14bit_single_turn_resolution_deg=360/2**14,
        resolution_is_not_accuracy=True,
        limitations=['Sequential register replies do not share a motor hardware sample clock.',
            'The quiet classification is limited by native position/velocity resolution and cannot exclude micro-slip.',
            'Angle/torque/history regressions cannot distinguish encoder calibration from actual transmission deformation.',
            'Reported torque includes motor-side friction and is not independently measured transmitted shaft torque.',
            'A constant encoder zero offset must not be assumed to equal a measured elastic deformation.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('native_observations.csv','output_positions.csv')})
    out=folder/'diagnosis';(out/'position_channel_boundary_review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('quiet_original_pairs','observed_quiet_pm_minus_xout_deg_p0_p5_p50_p95_p100','diagnostic_fits')},indent=2))


if __name__=='__main__':main()
