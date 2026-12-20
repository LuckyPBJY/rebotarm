#!/usr/bin/env python3
"""Offline wrist-clock capture regressions; no devices or control imports."""
from pathlib import Path
import sys,tempfile,unittest
import h5py
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
from rebot_b601_teleop.wrist_recording import WristFrameQueue,CameraStreamHealth
from rebot_b601_teleop.recorder import EpisodeRecorder
from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder
from check_pairing_quality import timing_events,BASE
from check_compact_recording import sample,assert_compact


def replay(events,start=0,end=None):
    q=WristFrameQueue('base','wrist',start_ns=start);rows=[]
    def commit(stamp,frames):rows.append((stamp,frames));return True
    for now,cam,frame in events:
        q.ingest({cam:frame},now);q.drain(now,commit)
    q.drain(events[-1][0]+200_000_000,commit,flush=True,end_ns=end)
    return q,rows


class WristTests(unittest.TestCase):
    def test_all_phases_keep_every_wrist_and_choose_actual_nearest_base(self):
        for phase in range(0,34_000_000,1_000_000):
            events=timing_events(3,phase=phase)
            q,rows=replay(events)
            base=[f for _,cam,f in events if cam=='base']
            wrist=[f for _,cam,f in events if cam=='wrist']
            self.assertEqual([t for t,_ in rows],[f['t_image_mono_ns'] for f in wrist])
            for stamp,frames in rows:
                chosen=min(base,key=lambda f:abs(f['t_image_mono_ns']-stamp))
                self.assertEqual(frames['base']['frame_number'],chosen['frame_number'])
            self.assertFalse(q.faults)

    def test_slower_base_is_reused_without_dropping_wrist(self):
        events=[]
        for cam,fps,latency in [('base',20,33_000_000),('wrist',30,8_000_000)]:
            for n in range(fps*3):
                t=BASE+round(n*1e9/fps)
                events.append((t+latency,cam,dict(frame_number=n,t_image_mono_ns=t,jpeg=b'j')))
        q,rows=replay(sorted(events,key=lambda e:e[0]))
        self.assertEqual(len(rows),90);self.assertGreater(q.reused,20)
        self.assertGreater(q.max_offset_ns,15_000_000)

    def test_empty_drained_batch_can_seed_base_cache(self):
        q=WristFrameQueue('base','wrist',start_ns=BASE);rows=[]
        q.ingest({'base':dict(frame_number=0,t_image_mono_ns=BASE-10_000_000,jpeg=b'b',_batch=[]),
                  'wrist':dict(frame_number=0,t_image_mono_ns=BASE+1,jpeg=b'w')},BASE+10)
        q.drain(BASE+200_000_000,lambda t,f:rows.append((t,f)) or True,flush=True)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][1]['base']['jpeg'],b'b')

    def test_duplicates_and_pre_b_frames_do_not_create_extra_rows(self):
        events=timing_events(3,phase=16_000_000)
        repeated=[item for event in events for item in (event,event)]
        q,rows=replay(repeated,start=BASE+1_000_000_000)
        self.assertEqual(len(rows),60);self.assertEqual(q.skipped_before_start,30)
        self.assertTrue(all(t>=BASE+1_000_000_000 for t,_ in rows))

    def test_actual_disconnect_does_not_reuse_one_base_image_forever(self):
        events=timing_events(3)
        events=[e for e in events if e[1]=='wrist' or e[2]['frame_number']<3]
        q,rows=replay(events)
        self.assertIn('base_stopped',q.faults)
        self.assertLess(len(rows),30)

    def test_host_time_fallback_does_not_require_exposure_metadata(self):
        events=timing_events(2,phase=16_000_000)
        fallback=[]
        for now,cam,f in events:
            f=dict(f,t_image_mono_ns=0)
            fallback.append((now,cam,f))
        q,rows=replay(fallback)
        expected=[f['host_rx_mono_ns'] for _,cam,f in fallback if cam=='wrist']
        self.assertEqual([t for t,_ in rows],expected);self.assertFalse(q.faults)

    def test_nearest_base_and_state_successors_are_waited_for(self):
        q=WristFrameQueue('base','wrist');rows=[]
        commit=lambda t,f:rows.append((t,f)) or True
        q.ingest({'base':dict(frame_number=0,t_image_mono_ns=BASE-30,jpeg=b'b'),
                  'wrist':dict(frame_number=0,t_image_mono_ns=BASE,jpeg=b'w')},BASE+10)
        self.assertFalse(q.drain(BASE+10,commit))
        q.ingest({'base':dict(frame_number=1,t_image_mono_ns=BASE+10,jpeg=b'new')},BASE+50)
        self.assertFalse(q.drain(BASE+50,commit,lambda t:False))
        self.assertTrue(q.drain(BASE+60,commit,lambda t:True))
        self.assertEqual(rows[0][1]['base']['jpeg'],b'new')

    def test_missing_both_time_sources_is_reported_without_inventing_timestamp(self):
        q=WristFrameQueue('base','wrist')
        q.ingest({'wrist':dict(frame_number=1,jpeg=b'w')},BASE)
        self.assertIn('no_frame_time',q.faults)
        self.assertFalse(q.frames['wrist'])

    def test_real_writer_uses_wrist_times_and_one_whole_state_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=EpisodeRecorder(tmp,simulated=False,camera_expected=True,camera_trigger='base',
                              camera_info=[{'serial':'wrist'},{'serial':'base'}])
            r.start_episode('wrist',start_mono_ns=BASE)
            samples=[sample(i,BASE,phase=16_000_000) for i in range(100)]
            for s in samples:r.add(**s)
            r.end_episode(success=True,end_mono_ns=BASE+2_000_000_000)
            self.assertTrue(r.last_result['success'])
            with h5py.File(next(r.out_dir.glob('*.h5')),'r') as f:
                assert_compact(self,f)
                expected=BASE+np.arange(60,dtype=np.int64)*33_333_333+16_000_000
                np.testing.assert_array_equal(f['t_mono_ns'][:],expected)
                state_times=np.array([s['t_state_mono_ns'] for s in samples],dtype=np.int64)
                chosen=np.array([np.argmin(abs(state_times-t)) for t in expected])
                np.testing.assert_array_equal(f['obs/joints/qpos'][:,0],chosen.astype('float32'))
                np.testing.assert_array_equal(f['action/joints/qpos'][:,0],(chosen+.1).astype('float32'))
                self.assertEqual(len(f['obs/eef']),60)

    def test_stream_readiness_ignores_phase_but_expires_after_disconnect(self):
        health=CameraStreamHealth(['base','wrist'])
        for now,cam,frame in timing_events(1,phase=16_000_000):health.update({cam:frame},now)
        self.assertTrue(health.status(now)['ready'])
        self.assertFalse(health.status(now+300_000_000)['ready'])

    def test_async_save_uses_same_policy_and_schema(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            r=AsyncEpisodeRecorder(tmp,simulated=False,camera_expected=True,camera_trigger='base',
                                   camera_info=[{'serial':'base'},{'serial':'wrist'}])
            r.start_episode('async wrist');base=time.monotonic_ns()
            for i in range(100):r.add(**sample(i,base,phase=16_000_000))
            r.end_episode(success=True,end_mono_ns=base+2_000_000_000);r.close()
            self.assertIsNone(r.error);self.assertTrue(r.last_result['success'])
            with h5py.File(next(r.out_dir.glob('*.h5')),'r') as f:
                assert_compact(self,f);self.assertEqual(len(f['t_mono_ns']),60)


if __name__=='__main__':unittest.main(verbosity=2)
