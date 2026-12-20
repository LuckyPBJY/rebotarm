#!/usr/bin/env python3
"""Replay only the dynamic friction curve on recorded command velocities.
No robot simulation: this does not predict physical acceleration, torque or sag.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('telemetry',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    raw=args.telemetry.read_bytes();raw=raw[:raw.rfind(b'\n')+1]
    d=np.genfromtxt(io.StringIO(raw.decode()),delimiter=',',names=True,skip_header=1)
    v=np.column_stack([d[f'vcmd{k}'] for k in range(1,7)])
    amax=np.array([5,5,5,3,3,3.]);rate=4.
    original=config.FRICTION_KV*np.array(config.FRICTION_FC)*np.tanh(v/config.FRICTION_EPS_V)
    envelope=rate*abs(v)/amax
    candidate=np.clip(original,-envelope,envelope)
    active=(d['following']>0)&(d['returning']==0)&(d['frozen']==0)
    valid=active[1:]&active[:-1]&(d['dt'][1:]>0)&(d['dt'][1:]<.1)
    delta_old=np.diff(original,axis=0)[valid];delta_new=np.diff(candidate,axis=0)[valid]
    dt=d['dt'][1:][valid]
    report=dict(source=str(args.telemetry.resolve()),complete_prefix_bytes=len(raw),
                complete_prefix_sha256=hashlib.sha256(raw).hexdigest(),continuous_pairs=int(valid.sum()),
                assumed_amax=amax.tolist(),candidate_motion_dynamic_friction_rate_nm_s=rate,
                legacy_dynamic_step_max_nm=abs(delta_old).max(axis=0).tolist(),
                candidate_dynamic_step_max_nm=abs(delta_new).max(axis=0).tolist(),
                candidate_dynamic_rate_max_nm_s=(abs(delta_new)/dt[:,None]).max(axis=0).tolist(),
                replay_rate_tolerance_nm_s=.001,
                zero_speed_force_zero=bool(np.all(candidate[v==0]==0)),
                wrong_direction_samples=int(np.sum(candidate*v<0)),
                assumptions='Recorded soft profile: amax[5,5,5,3,3,3]; kv0.3 and current config Fc/eps. Dynamic term only; static support and total MIT torque are excluded.',
                limitations='Open-loop curve replay only. No claimed physical motion/torque improvement. Hold/reset edges excluded. CSV velocities/dt use six significant digits; rate check allows 0.001 Nm/s for roundoff.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    assert max(report['candidate_dynamic_rate_max_nm_s'])<=rate+report['replay_rate_tolerance_nm_s']
    assert report['wrong_direction_samples']==0


if __name__=='__main__':main()
