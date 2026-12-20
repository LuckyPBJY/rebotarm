#!/usr/bin/env python3
"""Read metadata-only camera pairing JSONL. No camera or robot access."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics


def describe(values):
    if not values:return None
    return dict(min=min(values),median=statistics.median(values),max=max(values))


def analyze(path):
    cameras=defaultdict(list);reasons=Counter();deltas=defaultdict(list);pairs=0
    with Path(path).open() as source:
        for line in source:
            event=json.loads(line)
            if event['kind']=='frame':cameras[event['camera']].append(event)
            elif event['kind'] in ('pair','row'):pairs+=1
            elif event['kind']=='reject':
                reasons[event['reason']]+=1
                for camera,nearest in event.get('nearest',{}).items():
                    deltas[camera].append(nearest['delta_ns']/1e6)
    summaries={}
    for camera,frames in cameras.items():
        stamps=[f.get('frame_time_ns',f.get('exposure_ns',0)) for f in frames if f.get('frame_time_ns',f.get('exposure_ns',0))>0]
        intervals=[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])]
        transport=[(f['host_rx_ns']-f['exposure_ns'])/1e6 for f in frames
                   if f['host_rx_ns']>0 and f['exposure_ns']>0]
        numbers=[f['frame_number'] for f in frames if isinstance(f['frame_number'],int)]
        summaries[camera]=dict(received=len(frames),interval_ms=describe(intervals),
                               transport_ms=describe(transport),
                               non_increasing_exposures=sum(d<=0 for d in intervals),
                               frame_number_gaps=sum(max(0,b-a-1) for a,b in zip(numbers,numbers[1:])),
                               rejected_nearest_signed_offset_ms=describe(deltas[camera]))
    return dict(log=str(path),paired_rows=pairs,cameras=summaries,rejection_reasons=dict(reasons),
                interpretation='Exposure offsets are timestamp evidence, not proof of physical synchronization. '
                    'Frame-number gaps identify missing delivery but do not isolate USB, SDK or reader causes.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=json.dumps(analyze(args.log),ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(report+'\n')
    print(report)


if __name__=='__main__':main()
