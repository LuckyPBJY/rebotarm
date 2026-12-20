#!/usr/bin/env python3
"""A constant-motion counterexample for mixed cached feedback sampling.

Synthetic packet schedule only. No recorded position is interpolated, corrected
or replaced. This demonstrates sufficiency, not the occurrence of a particular
USB timing or thread interleaving in the recording.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();host=np.arange(20)*.02+.0011;fresh=np.arange(20)%2==1
    # A late request reply misses this read; the previous MIT-command reply is
    # still the most recent cached sample. An early request reply is current.
    sample=np.where(fresh,host-.0001,host-.0181)
    velocity=-.6;position=velocity*sample
    ratio=np.diff(position)/(velocity*np.diff(host))
    corrected_sample_intervals=np.diff(sample)
    assert np.allclose(ratio[::2],1.9) and np.allclose(ratio[1::2],.1)
    assert np.allclose(np.diff(position)/corrected_sample_intervals,velocity)
    report=dict(hardware_actions=False,recorded_state_interpolation=False,synthetic_schedule_only=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        architecture=dict(application='RebotArm.get_state requests all motors, manually polls, then reads each cached MotorState without a completion barrier.',
            native_sdk='v0.5.6 Damiao latest_state discards stored Instant when returning state through the C ABI.',
            source_commit='c652ce420e7da1008fa1864cc7f47d7d7c57fdb6'),
        constant_physical_velocity_rad_s=velocity,host_read_times_s=host.tolist(),
        assumed_packet_sample_times_s=sample.tolist(),request_reply_won_read_race=fresh.tolist(),
        cached_positions_rad=position.tolist(),position_step_to_host_velocity_ratio=ratio.tolist(),
        conclusion='A truly constant physical velocity can produce1.9x/0.1x host-interval position steps solely from two feedback response phases and immediate cached reads.',
        limitations=['Reply times, motor sample time and USB transport latency were not recorded, so these assumed timing constants are not identified.',
            'This counterexample does not prove the230 observed J3 pairs share this exact mechanism.',
            'Native cache timestamps would be decode timestamps, not independent motor hardware acquisition timestamps.',
            'Smoothing positions or changing motor gains cannot repair missing feedback time provenance.'],
        next_implementation='Expose atomic per-motor cache update sequence and age, preserve receive-to-update ordering, then define bounded group freshness acquisition. Retain original samples and mark any unavailable freshness explicitly.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print('Constant-motion counterexample ratios:',ratio[:6].tolist())


if __name__=='__main__':main()
