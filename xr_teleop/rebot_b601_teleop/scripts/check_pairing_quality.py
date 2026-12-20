#!/usr/bin/env python3
"""Legacy strict-matcher regressions and current stream-readiness tests. No devices."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from rebot_b601_teleop.camera_pairing import PairingHealth, episode_quality
from rebot_b601_teleop.camera_startup import verify_camera_streams
from rebot_b601_teleop.recorder import EpisodeRecorder
from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder
from check_compact_recording import sample, assert_compact


BASE = 10_000_000_000


def timing_events(seconds=6, phase=2_000_000, transition=None):
    events = []
    for n in range(round(seconds*30)):
        offset = transition(n) if transition else phase
        for camera, delay, latency in [('base', 0, 33_000_000), ('wrist', offset, 8_000_000)]:
            t = BASE+round(n*1e9/30)+delay
            events.append((t+latency, camera, dict(frame_number=n, t_image_mono_ns=t,
                                                   host_rx_mono_ns=t+latency, jpeg=b'jpeg')))
    return sorted(events, key=lambda row: row[0])


class Clock:
    def __init__(self): self.now=BASE
    def monotonic(self): return self.now/1e9
    def monotonic_ns(self): return self.now
    def sleep(self, seconds): self.now+=round(seconds*1e9)


class FakeCamera:
    def __init__(self, serial, clock, phase):
        self.serial=serial; self.status={}; self.clock=clock; self.events=[]
        for now, camera, frame in timing_events(8, phase=phase):
            if camera==serial: self.events.append((now, frame))
    def tick(self): pass
    def get_compressed_frames(self):
        batch=[]
        while self.events and self.events[0][0]<=self.clock.now:
            batch.append(self.events.pop(0)[1])
        return {self.serial:dict(batch[-1], _batch=batch)} if batch else {}


class PairingQualityTests(unittest.TestCase):
    def create(self, root, cls=EpisodeRecorder):
        return cls(root, simulated=False, camera_expected=True, camera_trigger='base',
                   camera_info=[dict(serial='base',fps=30),dict(serial='wrist',fps=30)],wrist_driven=False)

    def test_startup_accepts_continuous_streams_at_every_phase(self):
        for phase in (2_000_000,8_000_000,12_000_000,16_000_000):
            clock=Clock();cams=[FakeCamera(s,clock,phase) for s in ('base','wrist')]
            with patch('rebot_b601_teleop.camera_startup.time',clock):
                report=verify_camera_streams(cams,timeout_s=2)
                self.assertTrue(report['streams']['ready'])
                self.assertFalse(report['streams']['exposure_difference_gate'])

    def test_15ms_defaults_are_identical_at_admission_and_writer(self):
        from rebot_b601_teleop import config
        self.assertEqual(config.CAMERA_SYNC_TOL_S,.015)
        self.assertEqual(PairingHealth(['base','wrist'])._pair_tol_ns,15_000_000)
        with tempfile.TemporaryDirectory() as root:
            r=self.create(root)
            self.assertEqual(r._pair_tol_ns,15_000_000)
            r.close()
            simulation=EpisodeRecorder(root,simulated=True)
            self.assertEqual(simulation._pair_tol_ns,8_000_000)
            simulation.close()

    def test_live_readiness_is_revoked_when_phase_drifts(self):
        probe=PairingHealth(['base','wrist'], trigger='base')
        good=None
        for now,camera,frame in timing_events(8,transition=lambda n: 2_000_000 if n<150 else 16_000_000):
            probe.update({camera:frame},now)
            if BASE+4_000_000_000<now<BASE+4_100_000_000: good=probe.status(now)
        self.assertTrue(good['ready']);self.assertFalse(probe.status(now)['ready'])
        # Empty polling must expire previously good readiness.
        probe.update({},now+4_000_000_000)
        self.assertIn('no_recent_pair',probe.status(now+4_000_000_000)['reasons'])

    def test_queue_overflow_invalid_clock_and_regression_are_rejected(self):
        probe=PairingHealth(['base','wrist'],trigger='base')
        probe.update({'base':dict(frame_number=0,t_image_mono_ns=0)},BASE)
        probe.update({'base':dict(frame_number=1,t_image_mono_ns=BASE)},BASE+1)
        probe.update({'base':dict(frame_number=2,t_image_mono_ns=BASE-1)},BASE+2)
        self.assertEqual(probe._sync_stat['invalid_timestamp'],1)
        self.assertEqual(probe._sync_stat['timestamp_regressions'],1)
        for n in range(3,50):
            probe.update({'base':dict(frame_number=n,t_image_mono_ns=BASE+n)},BASE+3)
        self.assertGreater(probe._sync_stat['overflow'],0)
        self.assertLessEqual(len(probe._recent_frames['base']),32)
        self.assertFalse(probe.status(BASE+4)['ready'])

    def test_whole_episode_check_catches_the_recorded_36_second_hole(self):
        coverage=dict(record_duration_s=50.239794797,retained_rows_per_wall_second=424/50.239794797,
                      first_frame_delay_s=.002076265,last_frame_to_end_s=.067181316,
                      max_row_gap_ms=36093.47584)
        sync=dict(pair_rate=.282,pair_tol_ms=8,invalid_timestamp_frames=0,queue_overflows=0)
        result=episode_quality(coverage,sync,424,30)
        self.assertFalse(result['complete'])
        self.assertEqual(set(result['reasons']),{'low_pair_rate','internal_gap','low_retained_rate'})

    def test_save_rejects_initial_and_final_holes_even_if_every_received_frame_paired(self):
        for start_late,end_late in [(50,0),(0,50)]:
            with tempfile.TemporaryDirectory() as root:
                r=self.create(root);r.start_episode('boundary',start_mono_ns=BASE)
                for i in range(start_late,100):r.add(**sample(i,BASE))
                r.end_episode(success=True,end_mono_ns=BASE+(100+end_late)*20_000_000)
                self.assertFalse(r.last_result['success']);self.assertFalse(list(r.out_dir.glob('*.h5')))
                field='first_frame_delay_s' if start_late else 'last_frame_to_end_s'
                self.assertIn(field,r.last_result['quality']['reasons'])

    def test_good_episode_after_failed_one_is_publishable_and_schema_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.create(root)
            for phase in (16_000_000,2_000_000):
                r.start_episode('phase',start_mono_ns=BASE)
                for i in range(100):r.add(**sample(i,BASE,phase=phase))
                r.end_episode(success=True,end_mono_ns=BASE+2_000_000_000)
            self.assertTrue((r.out_dir/'ep_0000.tmp').exists())
            self.assertTrue((r.out_dir/'ep_0001.h5').exists())
            with h5py.File(r.out_dir/'ep_0001.h5') as file: assert_compact(self,file)
            reports=Path(root)/'_capture_diagnostics'/r.out_dir.name
            bad=json.loads((reports/'ep_0000.json').read_text())
            good=json.loads((reports/'ep_0001.json').read_text())
            self.assertTrue(bad['requested_save']);self.assertFalse(bad['success']);self.assertTrue(good['success'])
            events=[json.loads(line) for line in (reports/'ep_0000.jsonl').read_text().splitlines()]
            self.assertEqual(sum(row['kind']=='frame' for row in events),120)
            rejected=[row for row in events if row['kind']=='reject' and row['reason']=='outside_tolerance']
            self.assertTrue(rejected);self.assertTrue(any(row['nearest'] for row in rejected))
            self.assertNotIn('jpeg',(reports/'ep_0000.jsonl').read_text())

    def test_async_parent_reports_actual_failed_publication(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.create(root,AsyncEpisodeRecorder)
            r.start_episode('unpairable')
            import time
            base=time.monotonic_ns()
            for i in range(100):self.assertTrue(r.add(**sample(i,base,phase=16_000_000)))
            r.end_episode(success=True,end_mono_ns=base+2_000_000_000);r.close()
            self.assertIsNone(r.error);self.assertFalse(r.last_result['success'])
            self.assertIn('no_paired_rows',r.last_result['quality']['reasons'])
            self.assertTrue(list(r.out_dir.glob('*.tmp')));self.assertFalse(list(r.out_dir.glob('*.h5')))


if __name__=='__main__':unittest.main(verbosity=2)
