#!/usr/bin/env python3
"""Deterministic production pairer regression; no camera or robot access."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.recorder import EpisodeRecorder


def recorder(tol=18_000_000):
    r = EpisodeRecorder.__new__(EpisodeRecorder)
    r._trigger_camera = 'a'
    r._expected_serials = {'a', 'b'}
    r._recent_frames = {}
    r._last_frame_no = {}
    r._pair_hist = 32
    r._pair_tol_ns = tol
    r._capture_latency_s = .055
    r._sync_stat = dict(paired=0, unpaired=0, off_sum=0., off_sqsum=0., off_n=0, off_max=0.)
    r._note_time_source = lambda *args: None
    r._pick_nearest = lambda t: t
    r.rows = []
    def commit(state, frames, *, t_sample_ns):
        assert set(frames) == {'a', 'b'}
        r.rows.append(frames)
        return True
    r._commit = commit
    return r


def frame(n, t):
    return dict(frame_number=n, t_image_mono_ns=t, jpeg=b'jpeg')


def run(phase, tol=18_000_000, missing=False):
    r = recorder(tol)
    events = []
    base = 1_000_000_000
    for n in range(300):
        for cam, offset, latency in [('a', 0, 33_000_000), ('b', phase, 8_000_000)]:
            if missing and cam == 'b':
                continue
            t = base + round(n * 1e9 / 30) + offset
            events.append((t + latency, cam, frame(n, t)))
    for now, cam, fr in sorted(events, key=lambda e: e[0]):
        sample = dict(t_mono_ns=now, frames={cam: fr})
        r._add_paired(sample)
        r._add_paired(sample)  # repeated latest must be ignored, including frame 0
    r._add_paired(dict(t_mono_ns=base + 12_000_000_000, frames={}), flush=True)
    for cam in ['a', 'b']:
        numbers = [row[cam]['frame_number'] for row in r.rows]
        assert len(numbers) == len(set(numbers))
        assert numbers == sorted(numbers)
    for row in r.rows:
        assert abs(row['a']['t_image_mono_ns'] - row['b']['t_image_mono_ns']) <= tol
    return r


def test_hdf5():
    import tempfile
    import time
    import h5py
    import numpy as np
    from rebot_b601_teleop import config
    with tempfile.TemporaryDirectory() as tmp:
        r = EpisodeRecorder(tmp, robot='pairing-test', urdf_path=config.DEFAULT_URDF_PATH,
                            control_rate_hz=50, simulated=True, camera_trigger='a',
                            camera_expected=True, camera_info=[{'serial': 'a'}, {'serial': 'b'}])
        r.start_episode('dual camera integration')
        base = time.monotonic_ns()
        for k in range(100):
            t = base + k * 20_000_000
            frames = {}
            for serial, delay in [('a', 33_000_000), ('b', 8_000_000)]:
                n = (k * 20_000_000 - delay) // 33_333_333
                if n >= 0:
                    frames[serial] = frame(n, base + n * 33_333_333)
            r.add(t_mono_ns=t, dt=.02, obs={'qpos': np.full(7, k, dtype=float)},
                  action={}, flags={'clutch_active': k % 20 < 10}, target={}, frames=frames,
                  t_state_mono_ns=t - 7_000_000,
                  t_state_read_start_mono_ns=t - 8_000_000)
        r.end_episode(success=True)
        path = next(Path(tmp).rglob('*.h5'))
        with h5py.File(path) as f:
            a = f['obs/frames/a/frame_number'][:]
            b = f['obs/frames/b/frame_number'][:]
            assert len(a) == len(b) == int(f.attrs['n_frames'])
            assert len(a) >= 57, len(a)
            assert len(set(a)) == len(a) and len(set(b)) == len(b)
            # Following toggles never gate image or measured-state recording.
            following = f['flags/clutch_active'][:].astype(bool)
            assert following.sum() >= 20 and (~following).sum() >= 20
            q = f['obs/qpos'][:]
            state_tick = (f['t_state_mono_ns'][:] + 7_000_000 - base) // 20_000_000
            assert np.all(f['t_record_mono_ns'][:] - f['t_state_mono_ns'][:] == 7_000_000)
            assert np.all(f['t_state_mono_ns'][:] - f['t_state_read_start_mono_ns'][:] == 1_000_000)
            assert set(f['state_time_source'].asstr()[:]) == {'host_feedback_read_end'}
            assert q.shape == (len(a), 7)
            assert np.all(q == state_tick[:, None])
            for serial in ['a', 'b']:
                images = f[f'obs/frames/{serial}/jpeg']
                assert all(len(images[i]) > 0 for i in np.flatnonzero(~following))


def test_phase_drift_and_missing_camera():
    """Cross the old blind phase band with 100 ppm drift and timestamp jitter."""
    import numpy as np
    rng = np.random.default_rng(61106)
    events = []
    count = 5400  # Three minutes: phase drifts from 6 to 24 ms.
    for n in range(count):
        for cam, phase, delay in [('a', 0, 33_000_000), ('b', 6_000_000+n*3333, 8_000_000)]:
            capture = 1_000_000_000+round(n*1e9/30)+phase+int(rng.normal(0, 100_000))
            events.append((capture+delay+int(rng.uniform(0, 3_000_000)),cam,frame(n,capture)))
    results = {}
    for tolerance in (8_000_000, 18_000_000):
        r = recorder(tolerance)
        for now, cam, fr in sorted(events):
            r._add_paired(dict(t_mono_ns=now,frames={cam:fr}))
        r._add_paired(dict(t_mono_ns=200_000_000_000,frames={}),flush=True)
        times = np.array([row['a']['t_image_mono_ns'] for row in r.rows])
        last_trigger = max(fr['t_image_mono_ns'] for _, cam, fr in events if cam == 'a')
        results[tolerance] = (len(times),float(max(np.diff(times).max(),last_trigger-times[-1])/1e6))
        for cam in ('a','b'):
            ids = [row[cam]['frame_number'] for row in r.rows]
            assert len(ids) == len(set(ids))
        assert all(abs(row['a']['t_image_mono_ns']-row['b']['t_image_mono_ns'])<=tolerance
                   for row in r.rows)
    assert results[18_000_000][0] >= count-3, results
    assert results[18_000_000][1] < 70, results
    assert results[8_000_000][1] > 10_000, results
    # No stale secondary image is reused during a real camera dropout.
    r = recorder()
    for now, cam, fr in sorted(events):
        if cam == 'b' and 100 <= fr['frame_number'] < 160:
            continue
        r._add_paired(dict(t_mono_ns=now,frames={cam:fr}))
    assert all(not 100 <= row['b']['frame_number'] < 160 for row in r.rows)
    print('Phase drift regression:', results)


def test_state_reference_midpoint():
    r = recorder()
    picked = []
    r._pick_nearest = lambda t: picked.append(t) or t
    r._add_paired(dict(t_mono_ns=2_000_000_000,frames={
        'a':frame(0,1_000_000_000),'b':frame(0,1_016_000_000)}))
    assert picked == [1_008_000_000], picked


if __name__ == '__main__':
    test_phase_drift_and_missing_camera()
    test_state_reference_midpoint()
    test_hdf5()
    r = recorder()
    r._hist = [dict(t_mono_ns=100, t_state_mono_ns=70),
               dict(t_mono_ns=200, t_state_mono_ns=170)]
    r._last_state_ns = None
    assert EpisodeRecorder._pick_nearest(r, 130) is r._hist[1]  # state read time, not recording time
    r._last_state_ns = 170
    assert EpisodeRecorder._pick_nearest(r, 70) is r._hist[1]  # preserve monotonic state time
    for phase in range(0, 33_000_000, 1_000_000):
        r = run(phase)
        assert len(r.rows) >= 298, (phase, len(r.rows))
        assert r._sync_summary()['received_frames'] == {'a': 300, 'b': 300}
    for phase in [0, 2_000_000, 7_000_000]:
        assert len(run(phase, tol=8_000_000).rows) >= 298
    assert not run(16_000_000, tol=8_000_000).rows
    r = recorder()
    for serial in ['a', 'b']:
        r._add_paired(dict(t_mono_ns=2_000_000_000, frames={serial: dict(frame_number=0, host_rx_mono_ns=1_000_000_000)}))
    assert not r.rows and r._sync_stat['invalid_timestamp'] == 2
    assert not run(0, missing=True).rows
    r = recorder()
    for cam in ['a', 'b']:
        batch = [frame(n, 1_000_000_000 + n * 33_333_333) for n in range(10)]
        r._add_paired(dict(t_mono_ns=2_000_000_000, frames={cam: {**batch[-1], '_batch': batch}}))
    assert len(r.rows) == 10
    assert r.rows[0]['a']['frame_number'] == 0
    print('PASS: 33 phase offsets, asymmetric arrival, duplicates, frame zero, strict tolerance, missing camera, FIFO batch')
