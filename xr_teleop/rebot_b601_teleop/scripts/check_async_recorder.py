#!/usr/bin/env python3
"""Offline process-isolation/failure tests. Never imports hardware interfaces."""
import json,os,signal,sys,tempfile,time,unittest
from pathlib import Path
import h5py,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder


def sample(i,base):
    t=base+i*20_000_000
    return dict(t_mono_ns=t,dt=.02,obs={'qpos':np.full(7,float(i))},action={},flags={},target={},
                frames={s:dict(frame_number=i,t_image_mono_ns=t,host_rx_mono_ns=t+5_000_000,
                               jpeg=b'jpeg'+bytes(100_000)) for s in ('a','b')},
                t_state_mono_ns=t,t_state_read_start_mono_ns=t-1_000_000)


class WriterTests(unittest.TestCase):
    def test_shutdown_boundary_is_enqueued_without_joining_writer(self):
        r=AsyncEpisodeRecorder.__new__(AsyncEpisodeRecorder);sent=[]
        r._recording=True;r.max_observed_samples=1;r.max_observed_bytes=2;r.current_path='temporary';r.episode_index=0
        r._send=lambda op,payload:sent.append((op,payload))
        r.seal_submission(123456789)
        self.assertFalse(r._recording);self.assertEqual(sent[0][0],'end')
        self.assertEqual(sent[0][1]['end_mono_ns'],123456789)
        self.assertTrue(sent[0][1]['aborted']);self.assertFalse(sent[0][1]['success'])

    def create(self,tmp,**kwargs):
        return AsyncEpisodeRecorder(tmp,simulated=True,camera_expected=True,
                                    camera_trigger='a',camera_info=[{'serial':'a'},{'serial':'b'}],**kwargs)

    def test_stalled_writer_never_blocks_submit_and_save_waits_for_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.create(tmp);os.kill(r._process.pid,signal.SIGSTOP)
            try:
                before=time.monotonic_ns();r.start_episode('snapshot test');base=time.monotonic_ns();times=[]
                for i in range(20):
                    x=sample(i,base);begun=time.perf_counter();self.assertTrue(r.add(**x));times.append(time.perf_counter()-begun)
                    x['obs']['qpos'][:]=-999
                r.end_episode(success=True);after=time.monotonic_ns()
                self.assertFalse(r.recording);self.assertEqual(list(r.out_dir.glob('*.h5')),[])
                self.assertLess(max(times),.05)  # 100 KB per camera; worker deliberately stopped.
                print('Submit ms p50/p95/max:',np.percentile(times,[50,95,100])*1000)
            finally:
                os.kill(r._process.pid,signal.SIGCONT);r.close()
            self.assertIsNone(r.error)
            self.assertFalse(r.recording)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                self.assertEqual(len(f['streams/state/t_mono_ns']),20)
                np.testing.assert_array_equal(f['streams/state/obs/qpos'][:,0],np.arange(20))
                for s in ('a','b'):self.assertEqual(len(f[f'streams/cameras/{s}/jpeg']),20)
                self.assertGreaterEqual(f.attrs['start_mono_ns'],before)
                self.assertLessEqual(f.attrs['end_mono_ns'],after)
                self.assertEqual(f.attrs['recording_backend'],'dedicated_writer_process')
                self.assertTrue(f.attrs['saved'])

    def test_overload_is_explicit_and_never_publishes_h5(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.create(tmp,max_pending_samples=2);os.kill(r._process.pid,signal.SIGSTOP)
            try:
                r.start_episode('overload');base=time.monotonic_ns()
                self.assertTrue(r.add(**sample(0,base)));self.assertTrue(r.add(**sample(1,base)))
                self.assertFalse(r.add(**sample(2,base)));self.assertFalse(r.recording)
                self.assertIsNotNone(r.error)
            finally:
                os.kill(r._process.pid,signal.SIGCONT);r.close()
            self.assertEqual(list(r.out_dir.glob('*.h5')),[])
            with h5py.File(next(r.out_dir.glob('*.tmp'))) as f:
                self.assertTrue(f.attrs['capture_incomplete']);self.assertTrue(f.attrs['aborted'])
                self.assertEqual(len(f['streams/state/t_mono_ns']),2)

    def test_writer_failure_does_not_raise_into_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.create(tmp)
            try:
                r.start_episode('bad data');x=sample(0,time.monotonic_ns());x['obs']['qpos']=np.ones(3)
                r.add(**x)
                deadline=time.monotonic()+10
                while time.monotonic()<deadline and not r.error:
                    _=r.recording;time.sleep(.01)
                self.assertIsNotNone(r.error);self.assertFalse(r.recording)
            finally:r.close()
            self.assertEqual(list(r.out_dir.glob('*.h5')),[])

    def test_back_to_back_save_discard_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.create(tmp);base=time.monotonic_ns()
            try:
                for i in range(2):
                    r.start_episode(str(i));r.add(**sample(i,base));r.end_episode(success=True)
                r.start_episode('discard');r.add(**sample(2,base));r.discard_episode()
                r.start_episode('unfinished');r.add(**sample(3,base))
            finally:r.close()
            self.assertIsNone(r.error)
            self.assertEqual(len(list(r.out_dir.glob('*.h5'))),2)
            self.assertEqual(len(list(r.out_dir.glob('*.tmp'))),1)
            self.assertFalse((r.out_dir/'ep_0002.tmp').exists())


if __name__=='__main__':unittest.main(verbosity=2)
