#!/usr/bin/env python3
"""Offline CSV submission benchmark; no devices, no claim of full control timing."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xr_teleop/rebot_b601_teleop'))
from rebot_b601_teleop.async_telemetry import AsyncTelemetry


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--telemetry',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=500)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    with args.telemetry.open() as stream:
        reader=csv.DictReader(line for line in stream if not line.startswith('#'))
        names=reader.fieldnames
        for record in reader:
            # The production producer already pins provenance/exact fields
            # to decimal strings; retain those instead of rounding timestamps.
            row=[]
            for name in names:
                value=record[name]
                if name.startswith(('sdk_', 'feedback_', 'reference_', 'target_exact', 'identified_friction_')):
                    row.append(value)
                else:
                    try:row.append(int(value))
                    except ValueError:row.append(float(value))
            rows.append(row)
            if len(rows)>=args.samples:break
    sync=[]
    with (args.output/'synchronous.csv').open('w',buffering=1) as stream:
        stream.write(','.join(names)+'\n')
        for row in rows:
            start=time.perf_counter_ns()
            stream.write(','.join(f'{v:.6g}' if isinstance(v,float) else str(v) for v in row)+'\n')
            sync.append((time.perf_counter_ns()-start)/1e6)
    writer=AsyncTelemetry(args.output/'asynchronous.csv',','.join(names)+'\n',capacity=len(rows)+1)
    asynchronous=[]
    try:
        for row in rows:
            start=time.perf_counter_ns()
            if not writer.submit(row):raise AssertionError(writer.error)
            asynchronous.append((time.perf_counter_ns()-start)/1e6)
    finally:writer.close()
    if writer.error or writer.written!=len(rows):raise AssertionError((writer.error,writer.written,len(rows)))
    if (args.output/'synchronous.csv').read_bytes()!=(args.output/'asynchronous.csv').read_bytes():
        raise AssertionError('Transport changed diagnostic CSV contents')
    report=dict(hardware_started=False,samples=len(rows),columns=len(names),
        csv_bytes_equal=True,accepted=writer.accepted,written=writer.written,
        synchronous_parent_ms_p50_p95_max=np.percentile(sync,[50,95,100]).tolist(),
        asynchronous_parent_ms_p50_p95_max=np.percentile(asynchronous,[50,95,100]).tolist(),
        limitations=['Submission/format/write only; producer row construction, record snapshots and total control-cycle jitter are not measured.',
                     'Host-load and disk conditions are those of this offline test, not a physical acceptance trial.',
                     'The bounded queue is sized to this finite burst. Production keeps capacity512 and latches an explicit fault on overload.'])
    (args.output/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
