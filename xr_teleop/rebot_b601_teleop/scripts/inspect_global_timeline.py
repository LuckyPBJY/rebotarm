#!/usr/bin/env python3
"""Read-only schema 1.6 raw-stream/index audit; never accesses devices."""
import argparse,json
from pathlib import Path
import h5py,numpy as np


def inspect(path):
    with h5py.File(path,'r') as f:
        if 'timeline' not in f:return dict(file=str(path),available=False)
        state=f['streams/state'];ns=len(state['t_mono_ns']);timeline=f['timeline']
        sequence_info = None
        if 'feedback_sequence' in state:
            seq=state['feedback_sequence'][:];seq=seq[seq>=0]
            if len(seq)>1:
                step=np.diff(seq)
                sequence_info=dict(valid_rows=len(seq),repeated=int(sum(step==0)),
                                   reversals=int(sum(step<0)),skipped=int(np.maximum(step-1,0).sum()))
        errors=[];cameras={}
        def lengths(group,n):
            def visit(name,obj):
                if isinstance(obj,h5py.Dataset) and len(obj)!=n:errors.append(f'{obj.name}: row count {len(obj)} != {n}')
            group.visititems(visit)
        lengths(state,ns)
        named_images = 'streams/images' in f
        image_streams = f['streams/images'] if named_images else f['streams/cameras']
        for serial,images in image_streams.items():
            c = f['timeline/images/'+serial] if named_images else images
            n=len(images) if named_images else len(c['jpeg'])
            lengths(c,n);t=c['t_capture_mono_ns'][:]
            ix=c['nearest_state_index'][:];valid=ix>=0
            if np.any(ix[valid]>=ns):errors.append(f'{serial}: bad state index')
            elif ns:
                delta=state['t_mono_ns'][:][ix[valid]]-t[valid]
                if not np.array_equal(delta,c['state_minus_exposure_ns'][:][valid]):errors.append(f'{serial}: state delta mismatch')
            steps=np.diff(c['frame_number'][:]) if not named_images else None
            gaps=np.diff(t)/1e6
            cameras[serial]=dict(frames=n,missing_frame_numbers=None if steps is None else int(np.maximum(steps-1,0).sum()),
                                  frame_counter_resets=None if steps is None else int(sum(steps<0)),max_exposure_gap_ms=float(max(gaps)) if len(gaps) else None,
                                  invalid_state_associations=int(sum(~valid)))
        times=timeline['t_mono_ns'][:];indices=timeline['stream_index'][:];kinds=timeline['kind'][:]
        serials=timeline['camera_name' if named_images else 'camera_serial'].asstr()[:]
        if np.any(np.diff(times)<0):errors.append('global timeline not sorted')
        for kind in np.unique(kinds):
            if kind==0:
                m=kinds==0
                if not np.array_equal(np.sort(indices[m]),np.arange(ns)):errors.append('state events missing or duplicated')
            elif kind!=1:errors.append('unknown event kind')
        for serial,info in cameras.items():
            m=(kinds==1)&(serials==serial)
            if not np.array_equal(np.sort(indices[m]),np.arange(info['frames'])):errors.append(f'{serial}: camera events missing or duplicated')
        return dict(file=str(path),available=True,states=ns,cameras=cameras,
                    events=len(times),paired_rows=len(f['t_mono_ns']),feedback_sequence=sequence_info,errors=errors)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('path');args=ap.parse_args()
    p=Path(args.path);paths=sorted(p.glob('*.h5')) if p.is_dir() else [p]
    results=[inspect(p) for p in paths];print(json.dumps(results,ensure_ascii=False,indent=2))
    return int(any(r.get('errors') for r in results))


if __name__=='__main__':raise SystemExit(main())
