#!/usr/bin/env python3
"""Compare original stationary plateaus before repeated breakaways.

Reported effort minus nominal NLE is a conditional diagnostic. It is never
relabeled as a measured static-friction coefficient or mechanical torque.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from fit_timed_friction_model import load,POSITION_CODE
from breakaway_event_metrics import observed_events


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture',type=Path,required=True);a=ap.parse_args();folder=a.capture.resolve()
    c=load(folder,post_stop_s=2.);t=c['t'];q=c['q'][:,2];v=c['v'][:,2]
    force=c['tau'][:,2]-c['nonlinear'][:,2]
    with (folder/'native_observations.csv').open() as f:
        native={int(r['feedback_decoded_time_lower_ns3']):r for r in csv.DictReader(f) if r['phase']=='sampling'}
    with (folder/'output_positions.csv').open() as f:
        registers=[r for r in csv.DictReader(f) if r['phase']=='sampling' and not r['error']]
    with (folder/'raw.csv').open() as f:
        split=next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(f) if r['phase']=='sampling' and r['leg']=='4')
    events=[]
    for event in observed_events(c):
        i=event['preceding_quiet_row'];end=i
        while end>=0 and abs(v[end])>.0075:end-=1
        if end<0 or t[i]-t[end]>.2:continue
        begin=end
        while (begin>0 and abs(v[begin-1])<=.0075
               and abs(q[begin-1]-q[end])<=2*POSITION_CODE+2e-6
               and t[begin]-t[begin-1]<.03):begin-=1
        maximum=max(range(begin,end+1),key=lambda j:event['direction']*force[j])
        on=event['original_onset_row'];u=c['command'][np.searchsorted(c['command_t'],t[on],side='right')-1]
        counter=u[2]*(u[0]-q[end])+u[3]*u[1]+u[4]-c['nonlinear'][end,2]
        original=native[int(c['ns'][end])];registration={}
        for rid in (80,81):
            rows=[r for r in registers if int(r['rid'])==rid and
                max(c['ns'][begin],c['ns'][end]-120_000_000)<=int(r['host_end_ns'])<=c['ns'][end]]
            values=np.array([float(r['value']) for r in rows])
            registration[str(rid)]=dict(query_ids=[int(r['query_id']) for r in rows],
                raw_values_rad=values.tolist(),position_deg_min_median_max=np.degrees(np.percentile(values,[0,50,100])).tolist() if len(values) else None)
        events.append(dict(onset_s=event['onset_s'],direction=event['direction'],
            original_native_observation_id=int(original['observation_id']),
            original_rest_begin_decoder_ns=int(c['ns'][begin]),original_rest_end_decoder_ns=int(c['ns'][end]),
            second_cycle=bool(c['ns'][end]>=split),quiet_q_deg=float(np.degrees(q[end])),
            strict_quiet_duration_s=float(t[end]-t[begin]),
            signed_maximum_quiet_effort_minus_nominal_nle_nm=float(event['direction']*force[maximum]),
            signed_counterfactual_rest_effort_at_onset_nm=float(event['direction']*counter),
            temperature_mos_C=float(original['temperature_mos3']),temperature_rotor_C=float(original['temperature_rotor3']),
            preceding_position_registers=registration))
    pairs=[]
    for first in events:
        if first['second_cycle']:continue
        for repeat in events:
            if (not repeat['second_cycle'] or first['direction']!=repeat['direction']
                    or abs(first['quiet_q_deg']-repeat['quiet_q_deg'])>1.5*np.degrees(POSITION_CODE)):continue
            pairs.append(dict(first=first,repeat=repeat,
                quiet_effort_difference_nm=repeat['signed_maximum_quiet_effort_minus_nominal_nle_nm']-first['signed_maximum_quiet_effort_minus_nominal_nle_nm'],
                quiet_duration_difference_s=repeat['strict_quiet_duration_s']-first['strict_quiet_duration_s']))
    report=dict(schema='repeated_rest_history_diagnostic_v1',capture=str(folder),hardware_commands_issued=False,
        original_states_modified=False,observations_interpolated=False,static_friction_independently_measured=False,
        rest_history_causally_identified=False,cause_identified=False,repair_validated=False,
        strict_rest_criteria=dict(max_abs_raw_velocity_rad_s=.0075,max_displacement_position_codes=2,
            maximum_native_interval_s=.03),events=events,same_direction_nearly_same_angle_pairs=pairs,
        limitations=['Rest classification is limited by original position/velocity resolution; micro-slip is unobserved.',
            'p_m and xout queries are sequential, with their original individual request times.',
            'Nominal NLE and current-derived torque do not independently measure mechanical resistance.',
            'The counterfactual zero-velocity force at a logged onset is a diagnostic point estimate, not a physical threshold bound.',
            'Target speed, cycle order, prior contact state and rest duration are correlated; lower repeat effort is not proof of aging alone.'],
        original_prefix_sha256=c['source_sha256'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out=folder/'diagnosis';out.mkdir(exist_ok=True)
    (out/'rest_history_review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([dict(angle_deg=p['first']['quiet_q_deg'],direction=p['first']['direction'],
        first_rest_s=p['first']['strict_quiet_duration_s'],repeat_rest_s=p['repeat']['strict_quiet_duration_s'],
        first_effort_nm=p['first']['signed_maximum_quiet_effort_minus_nominal_nle_nm'],
        repeat_effort_nm=p['repeat']['signed_maximum_quiet_effort_minus_nominal_nle_nm'],
        first_mos_C=p['first']['temperature_mos_C'],repeat_mos_C=p['repeat']['temperature_mos_C']) for p in pairs],indent=2))


if __name__=='__main__':main()
