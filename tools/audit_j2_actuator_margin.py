#!/usr/bin/env python3
"""Offline recorded-command audit including the pinned MIT encoder arithmetic.

Only derived command predictions are quantized; native observations remain
unchanged. Encoding reconstruction is not a motor ACK or firmware model.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def quantize(values,lower,upper,bits):
    lower,upper=np.float32(lower),np.float32(upper)
    scale=np.float32((1<<bits)-1);span=np.float32(upper-lower)
    x=np.clip(np.asarray(values,np.float32),lower,upper)
    integer=np.trunc(((x-lower)*scale)/span).astype(np.uint32)
    return (integer.astype(np.float32)*span/scale+lower).astype(float)


def metrics(error,mask):
    return dict(samples=int(sum(mask)),absolute_error_nm_p50_p95_max=np.percentile(abs(error[mask]),[50,95,100]).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True);ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--protocol-source',type=Path,required=True)
    args=ap.parse_args();root=args.directory
    native=np.load(root/'j2_paired_load_inputs.npz',allow_pickle=False)
    partition=np.load(root/'j2_probe_partition.npz',allow_pickle=False)
    rows=[];started=False
    with (args.capture/'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:continue
            if row['phase']=='sampling' and row.get('experiment_profile')=='J2_BASELINE':
                rows.append(row);started=True
            elif started:break
    q=np.array([float(r['feedback_raw_position2']) for r in rows]);v=np.array([float(r['feedback_raw_velocity2']) for r in rows])
    np.testing.assert_array_equal(q,native['q'][:,1]);np.testing.assert_array_equal(v,native['v'][:,1])
    fields=('reference','velocity_ff','kp','kd','torque_ff')
    command={name:np.array([float(r[name+'2']) for r in rows]) for name in fields}
    accepted=np.array([r['sdk_fault']=='0' and r['sdk_final_accepted2']=='1' and r['feedback_complete']=='1' for r in rows])
    n=len(rows);indices=np.arange(1,n);previous=indices-1
    tau=native['tau'][indices];position=q[indices];velocity=v[indices]
    def predict(c):
        return c['kp'][previous]*(c['reference'][previous]-position)+np.minimum(c['kd'][previous],5.)*(c['velocity_ff'][previous]-velocity)+c['torque_ff'][previous]
    floating=predict(command)
    encoded={name:quantize(command[name],*bounds,bits) for name,bounds,bits in (
        ('reference',(-12.5,12.5),16),('velocity_ff',(-10.,10.),12),
        ('kp',(0.,500.),12),('kd',(0.,5.),12),('torque_ff',(-28.,28.),12))}
    encoded_prediction=predict(encoded)
    leg=partition['leg'][indices]
    # The adaptive reference filter approaches zero asymptotically. A1e-6
    # rad/s reference contributes at most5e-6Nm at effective Kd5, far below
    # the protocol's0.0137Nm torque quantum; this is quasi-stationary only.
    steady=(abs(velocity)<.005)&(abs(command['velocity_ff'][previous])<1e-6)
    good=accepted[indices]&accepted[previous]
    training=good&(leg<4);held=good&(leg>=4)
    if sum(training&steady)<10 or sum(held&steady)<10:raise ValueError('Insufficient stationary train/held-out rows')
    offset=float(np.median(tau[training&steady]-encoded_prediction[training&steady]))
    result=[]
    for name,pred in (('floating_commands',floating),('encoded_commands',encoded_prediction),('encoded_plus_training_offset',encoded_prediction+offset)):
        result.append(dict(method=name,training=metrics(tau-pred,training),held_out=metrics(tau-pred,held),
            training_stationary=metrics(tau-pred,training&steady),held_out_stationary=metrics(tau-pred,held&steady)))
    certificate=json.loads((root/'equilibrium_handoff_stress/review.json').read_text())
    residual_bound=result[-1]['held_out_stationary']['absolute_error_nm_p50_p95_max'][2]
    uncorrected_bound=result[0]['held_out_stationary']['absolute_error_nm_p50_p95_max'][2]
    remaining=certificate['remaining_static_margin_nm']
    output=dict(hardware_commands_issued=False,raw_observations_modified=False,
        command_encoding_limits=dict(position=12.5,velocity=10.,torque=28.,kp=500.,kd=5.),
        command_lag_rows=1,lag_interpretation='Previous recorded SDK submission was active before the current observation; this is not independently identified motor latency.',
        quasi_stationary_reference_threshold_rad_s=1e-6,
        trained_encoder_point_offset_nm=offset,results=result,
        candidate_remaining_static_margin_nm=remaining,
        held_out_stationary_point_residual_max_nm=residual_bound,
        handoff_has_encoder_offset_compensation_installed=False,
        uncompensated_point_residual_max_nm=uncorrected_bound,
        required_static_floor_from_observed_uncorrected_error_nm=certificate['force_uncertainty_radius_nm']+.02+uncorrected_bound,
        point_residual_alone_exceeds_remaining_margin=bool(residual_bound>remaining),
        observed_error_budget_qualifies_current_certificate=bool(uncorrected_bound<remaining),
        physical_certificate_validated=False,
        limitations=['Host encoding is reconstructed from the pinned SDK source, not confirmed by on-wire capture or individual motor ACK.',
            'Motor internal position/velocity can differ within feedback quantization intervals; the residual is not a pure actuator gain error.',
            'Stationary train/held-out rows share one pose region/session; no whole-workspace or temperature bound is certified.',
            'A smaller point residual is not proof of an uncertainty bound or of physical holding safety.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__),args.protocol_source,root/'j2_paired_load_inputs.npz',root/'j2_probe_partition.npz',root/'equilibrium_handoff_stress/review.json')})
    folder=root/'j2_actuator_margin';folder.mkdir(exist_ok=True)
    (folder/'review.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(folder/'arrays.npz',**command,**{'encoded_'+k:x for k,x in encoded.items()},native_q=q,native_v=v,native_tau=native['tau'],accepted=accepted)
    print(json.dumps({k:output[k] for k in ('trained_encoder_point_offset_nm','candidate_remaining_static_margin_nm','held_out_stationary_point_residual_max_nm','point_residual_alone_exceeds_remaining_margin')}))
    for row in result:print(json.dumps(dict(method=row['method'],held_out_stationary=row['held_out_stationary'])))


if __name__=='__main__':main()
