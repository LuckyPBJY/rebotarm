#!/usr/bin/env python3
"""Offline review of complete original J3 trials and separate position replies.

No bus operations, state interpolation or recording edits. Preceding host SDK
calls are pairing evidence, never motor acknowledgments. The output is a data
audit, not a physical model or a verified repair.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_native_actuator_response import wire_value
from fit_timed_friction_model import load, POSITION_CODE
from breakaway_event_metrics import observed_events


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('Complete original CSV rows required: ' + str(path))
    return rows


def nearest_indices(epochs, query):
    if len(epochs) < 2 or np.any(np.diff(epochs) <= 0):
        raise ValueError('Strictly advancing original observations required')
    right = np.clip(np.searchsorted(epochs, query), 1, len(epochs)-1)
    return np.where(abs(epochs[right]-query) < abs(epochs[right-1]-query), right, right-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    args = ap.parse_args(); folder = args.capture.resolve()
    status = json.loads((folder/'status.json').read_text())
    if not status.get('released') or status.get('motors_enabled') is not False:
        raise ValueError('Finalize the capture with supported RELEASE before analysis')
    all_raw = read(folder/'raw.csv')
    raw = [r for r in all_raw if r['phase']=='sampling']
    native = [r for r in read(folder/'native_observations.csv') if r['phase']=='sampling']
    registers = [r for r in read(folder/'output_positions.csv') if r['phase']=='sampling']
    c = load(folder, post_stop_s=2.)
    ns = np.array([int(r['feedback_decoded_time_lower_ns3']) for r in native], np.int64)
    t = (ns-ns[0])*1e-9
    q = np.array([float(r['feedback_raw_position3']) for r in native])
    v = np.array([float(r['feedback_raw_velocity3']) for r in native])
    tau = np.array([float(r['feedback_raw_torque3']) for r in native])
    commands = c['command'][np.searchsorted(c['command_t'],t,side='right')-1]
    spring = commands[:,2]*(commands[:,0]-q)
    damping = commands[:,3]*(commands[:,1]-v)
    rt = np.array([int(r['feedback_decoded_time_lower_ns3']) for r in raw],np.int64)
    rindex = np.clip(np.searchsorted(rt,ns,side='right')-1,0,len(raw)-1)
    legs = np.array([int(r['leg']) for r in raw])
    groups = []
    for index in np.flatnonzero(abs(v)>.2):
        if not groups or t[index]-t[groups[-1][-1]]>.15:
            groups.append([])
        groups[-1].append(int(index))
    # Direct original register replies; one request interval per observation.
    regdata = {}
    for rid in (80,81):
        rows = [r for r in registers if int(r['rid'])==rid and not r['error']]
        times = np.array([(int(r['host_start_ns'])+int(r['host_end_ns']))//2 for r in rows], np.int64)
        values = np.array([float(r['value']) for r in rows])
        chosen = nearest_indices(ns,times)
        regdata[rid] = dict(rows=rows,times=times,values=values,chosen=chosen)
    events = []
    for group in groups:
        i = max(group,key=lambda j:abs(v[j])); control = raw[rindex[i]]; leg=int(control['leg'])
        quiet = []
        for end in np.flatnonzero((t>=t[i]-2)&(t<t[i])):
            begin = np.searchsorted(t,t[end]-.12)
            if end-begin>=5 and max(abs(v[begin:end+1]))<=.025 and np.ptp(q[begin:end+1])<=2*POSITION_CODE+2e-6:
                quiet.append(int(end))
        last = quiet[-1] if quiet else None
        leg_begin = (rt[np.flatnonzero(legs==leg)[0]]-ns[0])*1e-9
        evidence = {}
        for rid,data in regdata.items():
            ii = nearest_indices(data['times'],np.array([ns[i]-120_000_000,ns[i]+120_000_000],np.int64))
            a,b = map(int,ii); span=(data['times'][b]-data['times'][a])*1e-9
            evidence[str(rid)] = dict(original_query_ids=[int(data['rows'][j]['query_id']) for j in (a,b)],
                original_interval_s=float(span), original_displacement_deg=float(np.degrees(data['values'][b]-data['values'][a])),
                interval_average_velocity_rad_s=float((data['values'][b]-data['values'][a])/span))
        events.append(dict(peak_s=float(t[i]),native_observation_ids=[int(native[j]['observation_id']) for j in group],
            leg=leg+1,seconds_since_leg_label_begin=float(t[i]-leg_begin),
            first_leg_includes_three_second_baseline=leg==0,nominal_target_speed_rad_s=.02 if leg<4 else .04,
            native_peak_velocity_rad_s=float(v[i]),encoded_velocity_ff_rad_s=float(commands[i,1]),
            reference_minus_actual_deg=float(np.degrees(commands[i,0]-q[i])),position_spring_nm=float(spring[i]),
            damping_nm=float(damping[i]),encoded_torque_ff_nm=float(commands[i,4]),reported_torque_nm=float(tau[i]),
            preceding_quiet_end_s=float(t[last]) if last is not None else None,
            quiet_to_peak_s=float(t[i]-t[last]) if last is not None else None,
            quiet_to_peak_displacement_deg=float(np.degrees(q[i]-q[last])) if last is not None else None,
            direct_register_interval_evidence=evidence))
    leg_reports = []
    for leg in range(8):
        indices=np.flatnonzero(legs==leg); rr=[raw[j] for j in indices]
        obs=np.array([float(r['feedback_raw_position3']) for r in rr]);ref=np.array([float(r['reference3']) for r in rr])
        leg_reports.append(dict(leg=leg+1,control_rows=len(rr),target_speed_rad_s=.02 if leg<4 else .04,
            initial_measured_q_deg=float(np.degrees(obs[0])),last_measured_q_deg=float(np.degrees(obs[-1])),
            final_reference_q_deg=float(np.degrees(ref[-1])),final_measured_minus_reference_deg=float(np.degrees(obs[-1]-ref[-1])),
            maximum_abs_tracking_error_deg=float(max(abs(np.degrees(obs-ref))))))
    dt=np.diff(np.array([int(r['feedback_read_end_ns']) for r in native],np.int64))*1e-6
    control_dt=np.diff(np.array([int(r['host_mono_ns']) for r in raw],np.int64))*1e-6
    matches={}
    for rid,d in regdata.items():
        difference=np.degrees(q[d['chosen']]-d['values'])
        matches[str(rid)] = dict(successful_queries=len(d['rows']),
            nearest_original_native_time_distance_ms_p95_max=np.percentile(abs(ns[d['chosen']]-d['times'])*1e-6,[95,100]).tolist(),
            native_q_minus_register_deg_p0_p5_p50_p95_p100=np.percentile(difference,[0,5,50,95,100]).tolist())
    report = dict(schema='complete_J3_trial_observation_review_v1',capture=str(folder),hardware_commands_issued=False,
        recording_states_modified=False,states_interpolated=False,cause_identified=False,repair_validated=False,
        eight_reference_legs_completed=status.get('completed_legs')==8,
        physical_tracking_success=False,reference_completion_does_not_verify_tracking=True,
        sampling_duration_s=float(t[-1]),control_rows=len(raw),native_rows=len(native),register_rows=len(registers),
        all_native_complete_fresh_and_enabled=all(r['feedback_complete']=='1' and r['observation_current']=='1'
            and all(r['feedback_motor_status'+str(j)]=='1' for j in range(1,8)) for r in native),
        all_native_sequences_advance=all(np.all(np.diff([int(r['feedback_update_sequence'+str(j)]) for r in native])>0) for j in range(1,8)),
        native_intervals_ms_p50_p95_p99_max=np.percentile(dt,[50,95,99,100]).tolist(),
        control_intervals_ms_p50_p95_p99_max=np.percentile(control_dt,[50,95,99,100]).tolist(),
        register_reply_errors_during_sampling=sum(bool(r['error']) for r in registers),
        original_control_rows_match_final_status=len(all_raw)==status['rows_submitted'],
        actual_J3_peak_speed_rad_s=float(max(abs(v))),overspeed_rows=int(sum(abs(v)>.2)),
        overspeed_bursts_150ms_merge=len(groups),overspeed_events=events,legs=leg_reports,
        force_law_pairing_residual_nm_p50_p95_max=np.percentile(abs(tau-spring-damping-commands[:,4]),[50,95,100]).tolist(),
        position_register_matches=matches,
        repeated_breakaway_events=observed_events(c),
        limitations=['Host decoder times and register request intervals are not physical sample clocks.',
            'Nearest observations are paired without changing values; the nonzero time difference is retained.',
            'p_m/xout absolute zeros, angle calibration, firmware semantics and loaded compliance are not independently calibrated.',
            'Reported motor torque is not a calibrated mechanical output torque measurement.',
            'The status peak includes pre-enable manual placement; this review computes sampling-only peaks.',
            'This audit cannot substitute for an independently evolving plant that reproduces all fault timings and peaks.'],
        source_sha256={str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        input_file_sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in
            ('raw.csv','native_observations.csv','sdk_submissions.csv','output_positions.csv','manifest.json','status.json')})
    out=folder/'diagnosis';out.mkdir(exist_ok=True)
    (out/'full_capture_review.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(out/'full_capture_review_arrays.npz',t=t,q3=q,v3=v,tau3=tau,commands=commands,
        xout_t=(regdata[81]['times']-ns[0])*1e-9,xout=regdata[81]['values'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(13,11),sharex=True,layout='constrained')
    axes[0].plot(t,np.degrees(commands[:,0]),label='Encoded reference',linewidth=1)
    axes[0].plot(t,np.degrees(q),label='Native motor coordinate',linewidth=1)
    axes[0].plot((regdata[81]['times']-ns[0])*1e-9,np.degrees(regdata[81]['values']),'.',label='xout original replies',markersize=2)
    axes[0].set_ylabel('J3 angle (deg)');axes[0].legend(loc='upper right')
    axes[1].plot(t,v,label='Native velocity',linewidth=.8);axes[1].plot(t,commands[:,1],label='Encoded velocity feedforward',linewidth=1)
    axes[1].axhline(.2,color='r',alpha=.3);axes[1].axhline(-.2,color='r',alpha=.3)
    axes[1].set_ylabel('Velocity (rad/s)');axes[1].legend(loc='upper right')
    axes[2].plot(t,tau,label='Reported torque',linewidth=.8);axes[2].plot(t,commands[:,4],label='Encoded feedforward',linewidth=1)
    axes[2].plot(t,spring,label='Position spring component',linewidth=1)
    axes[2].set_ylabel('Torque (Nm)');axes[2].legend(loc='upper right')
    d=regdata[81];axes[3].plot((d['times']-ns[0])*1e-9,np.degrees(q[d['chosen']]-d['values']),'.',markersize=2)
    axes[3].set_ylabel('Paired native - xout (deg)');axes[3].set_xlabel('Actual elapsed time since sampling began (s)')
    for ax in axes:
        ax.grid(alpha=.2)
        for event in events:ax.axvline(event['peak_s'],color='r',alpha=.3,linewidth=.7)
    fig.suptitle('Complete J3 trial: original observations; no state interpolation')
    fig.savefig(out/'full_capture_review.png',dpi=150);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('sampling_duration_s','control_rows','native_rows','register_reply_errors_during_sampling','actual_J3_peak_speed_rad_s','overspeed_bursts_150ms_merge','force_law_pairing_residual_nm_p50_p95_max')},indent=2))


if __name__=='__main__':main()
