#!/usr/bin/env python3
"""Read-only HDF5 timing audit. No camera/robot imports or data filtering."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'n': 0}
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                abs_p95=float(np.percentile(abs(a), 95)), abs_max=float(abs(a).max()))


def analyze(path):
    with h5py.File(path, 'r') as f:
        result = dict(path=str(path.resolve()), rows=int(f.attrs.get('n_frames', 0)),
                      simulated=bool(f.attrs.get('simulated', False)), cameras={})
        if 't_state_mono_ns' not in f or 'obs/frames' not in f:
            result['unavailable'] = 'missing state/camera timestamps'
            return result
        state = f['t_state_mono_ns'][:]
        sample = f['t_mono_ns'][:]
        result['rows'] = len(state)
        result['row_interval_ms'] = stats(np.diff(sample) / 1e6)
        result['state_time_reversals'] = int(np.sum(np.diff(state) < 0))
        result['repeated_state_rows'] = int(np.sum(np.diff(state) == 0))
        result['all_camera_row_counts_match'] = True
        captures = {}
        for serial, cam in f['obs/frames'].items():
            counts = {key: len(ds) for key, ds in cam.items() if isinstance(ds, h5py.Dataset)}
            same_length = all(n == len(state) for n in counts.values())
            result['all_camera_row_counts_match'] &= same_length
            info = dict(dataset_rows=counts)
            result['cameras'][serial] = info
            if not same_length or 't_capture_mono_ns' not in cam:
                continue
            cap = cam['t_capture_mono_ns'][:]
            valid = (cap > 0) & (state > 0)
            captures[serial] = cap
            offset = (state[valid] - cap[valid]) / 1e6
            info['state_minus_exposure_ms'] = stats(offset)
            info['abs_offset_over_10ms_rows'] = int(np.sum(abs(offset) > 10))
            source = cam['image_time_source'].asstr()[:] if 'image_time_source' in cam else []
            info['timestamp_sources'] = {str(s): int(np.sum(source == s)) for s in np.unique(source)}
            if 'host_rx_mono_ns' in cam:
                host = cam['host_rx_mono_ns'][:]
                info['host_arrival_minus_exposure_ms'] = stats((host[valid] - cap[valid]) / 1e6)
            if 'state_time_source' in f:
                sources = f['state_time_source'].asstr()[:]
                result['state_time_sources'] = {str(s): int(np.sum(sources == s)) for s in np.unique(sources)}
            if 't_record_mono_ns' in f:
                result['record_snapshot_minus_state_read_ms'] = stats((f['t_record_mono_ns'][:] - state) / 1e6)
            if 't_state_read_start_mono_ns' in f:
                read_start = f['t_state_read_start_mono_ns'][:]
                good = read_start > 0
                result['host_state_read_duration_ms'] = stats((state[good] - read_start[good]) / 1e6)
            if len(sample):
                steady = valid & (sample >= sample[0] + 1_000_000_000)
                info['after_first_second_state_minus_exposure_ms'] = stats((state[steady] - cap[steady]) / 1e6)
            if len(offset):
                ix = np.flatnonzero(valid)[np.argsort(abs(offset))[-5:][::-1]]
                info['largest_offsets'] = [dict(row=int(i), since_first_sample_s=float((sample[i]-sample[0])/1e9),
                                               state_minus_exposure_ms=float((state[i]-cap[i])/1e6)) for i in ix]
        serials = sorted(captures)
        if len(serials) == 2:
            a, b = serials
            valid = (captures[a] > 0) & (captures[b] > 0)
            result['second_minus_first_camera_ms'] = stats((captures[b][valid] - captures[a][valid]) / 1e6)
        return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('inputs', nargs='+', type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    files = sorted({p for src in args.inputs for p in (src.glob('ep_*.h5') if src.is_dir() else [src])})
    report = dict(semantics='All saved rows, without following-button filtering. Positive offset: state snapshot timestamp later than exposure.',
                  limitations=['Read state_time_source: schema 1.5 can use host feedback-read completion; older data uses recording snapshot time. Neither is a motor hardware sample timestamp.',
                               'Old episodes predate the new camera pairing pipeline; omitted frames cannot be recovered.',
                               'An offline nearest-state audit cannot measure actual camera-to-motor physical latency.'],
                  episodes=[analyze(p) for p in files])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for ep in report['episodes']:
        print(Path(ep['path']).parent.name, Path(ep['path']).name, ep['rows'], 'rows')
        for serial, info in ep.get('cameras', {}).items():
            print(' ', serial, info.get('state_minus_exposure_ms'))
    print('Report:', args.output)


if __name__ == '__main__':
    main()
