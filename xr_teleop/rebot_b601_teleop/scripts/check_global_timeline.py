#!/usr/bin/env python3
"""Production recorder regressions: raw coverage independent of pairing."""
from pathlib import Path
import sys,time,tempfile,unittest,json
import numpy as np,h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.recorder import EpisodeRecorder
from rebot_b601_teleop import config as C


class TimelineTests(unittest.TestCase):
    def test_invalid_camera_time_and_interrupted_recording_remain_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,simulated=True,camera_expected=True,
                              camera_info=[{'serial':'a'},{'serial':'b'}])
            r.start_episode('interruption')
            t=time.monotonic_ns()
            r.add(t_mono_ns=t,dt=.02,obs={},action={},flags={},target={},frames={
                'a':dict(frame_number=0,host_rx_mono_ns=t,jpeg=b'no-camera-clock')})
            pending=Path(r.current_path);r.close()
            self.assertTrue(pending.exists());self.assertEqual(list(r.out_dir.glob('*.h5')),[])
            with h5py.File(pending) as f:
                self.assertTrue(f.attrs['aborted'])
                self.assertEqual(len(f['streams/state/t_mono_ns']),1)
                g=f['streams/cameras/a']
                self.assertEqual(bytes(g['jpeg'][0]),b'no-camera-clock')
                self.assertEqual(g['nearest_state_index'][0],-1)

    def test_blind_phase_preserves_both_streams_and_all_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,urdf_path=C.DEFAULT_URDF_PATH,simulated=True,
                              camera_expected=True,camera_trigger='a',camera_info=[{'serial':'a'},{'serial':'b'}])
            r.start_episode('16 ms phase; strict 8 ms paired view')
            base=time.monotonic_ns();received={'a':set(),'b':set()}
            before=time.perf_counter()
            for k in range(250):
                now=base+k*20_000_000;frames={}
                for serial,phase,delay in [('a',0,33_000_000),('b',16_000_000,8_000_000)]:
                    idx=(now-base-phase-delay)//33_333_333
                    if idx<0:continue
                    # One camera truly loses ten images; the other and state continue.
                    if serial=='b' and 50<=idx<60:continue
                    received[serial].add(idx)
                    frames[serial]=dict(frame_number=idx,t_image_mono_ns=base+idx*33_333_333+phase,
                                        host_rx_mono_ns=base+idx*33_333_333+phase+delay,jpeg=b'raw-frame')
                r.add(t_mono_ns=now,dt=.02,obs={'qpos':np.full(7,k)},action={},
                      flags={'clutch_active':k%40<20},target={},frames=frames,
                      feedback_sequence=k,
                      t_state_mono_ns=now-1_000_000,t_state_read_start_mono_ns=now-2_000_000)
            print('Archive update mean ms:',(time.perf_counter()-before)/250*1000)
            r.end_episode(success=True)
            from inspect_global_timeline import inspect
            audited=inspect(next(r.out_dir.glob('*.h5')))
            self.assertEqual(audited['errors'],[])
            self.assertEqual(audited['states'],250)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                self.assertEqual(f.attrs['schema_version'],'1.6')
                self.assertEqual(len(f['t_mono_ns']),0)  # No fake synchronized rows.
                self.assertEqual(len(f['streams/state/t_mono_ns']),250)
                np.testing.assert_array_equal(f['streams/state/feedback_sequence'][:],np.arange(250))
                np.testing.assert_array_equal(f['streams/state/obs/qpos'][:,0],np.arange(250))
                for serial in ('a','b'):
                    g=f[f'streams/cameras/{serial}'];ids=g['frame_number'][:]
                    self.assertEqual(set(ids),received[serial]);self.assertEqual(len(ids),len(set(ids)))
                    nearest=g['nearest_state_index'][:]
                    states=f['streams/state/t_mono_ns'][:];cap=g['t_capture_mono_ns'][:]
                    brute=abs(states[:,None]-cap).argmin(axis=0)
                    np.testing.assert_array_equal(nearest,brute)
                    np.testing.assert_array_equal(g['state_minus_exposure_ns'][:],states[nearest]-cap)
                    self.assertTrue(all(bytes(x)==b'raw-frame' for x in g['jpeg']))
                timeline=f['timeline'];t=timeline['t_mono_ns'][:]
                self.assertTrue(np.all(np.diff(t)>=0))
                self.assertEqual(len(t),250+sum(len(v) for v in received.values()))
                summary=json.loads(f['streams'].attrs['summary'])
                self.assertEqual(summary['derived_paired_rows'],0)

    def test_accepted_pairs_link_to_original_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,simulated=True,camera_expected=True,camera_trigger='a',
                              camera_info=[{'serial':'a'},{'serial':'b'}])
            r.start_episode('matched')
            base=time.monotonic_ns()
            for k in range(5):
                t=base+k*40_000_000
                frames={s:dict(frame_number=k,t_image_mono_ns=t,jpeg=b'j') for s in ('a','b')}
                r.add(t_mono_ns=t+5_000_000,dt=.04,obs={},action={},flags={},target={},frames=frames)
            r.end_episode(success=True)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                for serial in ('a','b'):
                    ix=f[f'timeline/paired_view/{serial}'][:]
                    np.testing.assert_array_equal(ix,np.arange(5))
                    self.assertEqual(len(ix),len(f['t_mono_ns']))
                self.assertEqual(len(f['streams/state/t_mono_ns']),5)


if __name__=='__main__':unittest.main(verbosity=2)
