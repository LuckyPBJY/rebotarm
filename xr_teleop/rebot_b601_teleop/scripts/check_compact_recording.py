#!/usr/bin/env python3
"""Real-format writer regression with synthetic data only; no device imports."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from rebot_b601_teleop.recorder import EpisodeRecorder
from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder


def sample(i, base, phase=2_000_000):
    now = base + i * 20_000_000
    q = np.arange(7, dtype=float) + i
    travel = .05 if (i//20)%2 == 0 else 0.
    q[6] = travel
    action_q = q + .1
    command_q = q + .05
    action_q[6] = command_q[6] = travel
    number = i * 3 // 5
    frames = {}
    for serial, offset in [('base', 0), ('wrist', phase)]:
        exposure = base + number * 33_333_333 + offset
        frames[serial] = dict(frame_number=number, t_image_mono_ns=exposure,
                              host_rx_mono_ns=exposure+40_000_000,
                              jpeg=b'jpeg'+serial.encode()+str(number).encode())
    return dict(t_mono_ns=now, dt=.02, t_state_mono_ns=now-1_000_000,
                t_state_read_start_mono_ns=now-2_000_000, feedback_sequence=i,
                obs=dict(qpos=q, qvel=q*.01, qtau=q*.02, ee_pos=q[:3], ee_quat=[1.,0,0,0], gripper=[travel],
                         feedback_acquisition={'known':1, 'complete':1}),
                action={'qpos':action_q, 'gripper':[travel], 'ee_pos':q[:3]+.1, 'ee_quat':[1.,0,0,0]}, cmd={'qpos':command_q, 'gripper':[travel], 'vel_ff':q[:6]*.01,
                'tau_ff':q[:6]*.02, 'sdk_status_known':1, 'sdk_fault':1},
                target={'ee_pos':q[:3]+.2, 'ee_quat':[1.,0,0,0], 'valid':True},
                flags={'clutch_active':bool((i//20)%2)}, frames=frames)


def assert_compact(test, f):
    test.assertEqual(set(f), {'obs','action','t_mono_ns'})
    test.assertEqual(list(f.attrs), [])
    test.assertEqual(set(f['obs']), {'joints','eef','images'})
    test.assertEqual(set(f['action']), {'joints','eef'})
    test.assertEqual(set(f['obs/joints']), {'qpos','qvel','qtau'})
    test.assertEqual(set(f['action/joints']), {'qpos'})
    test.assertEqual(set(f['obs/images']), {'base_camera','wrist_camera'})
    n = len(f['obs/joints/qpos'])
    paths = []
    def visit(name, obj):
        test.assertEqual(list(obj.attrs), [], name)
        if isinstance(obj, h5py.Dataset):
            paths.append(name)
            test.assertEqual(len(obj), n, name)
    f.visititems(visit)
    test.assertEqual(len(paths), 9)
    test.assertEqual(f['t_mono_ns'].dtype, np.dtype('int64'))
    test.assertEqual(f['t_mono_ns'].shape, (n,))
    for group in ('obs', 'action'):
        test.assertIsInstance(f[group+'/eef'], h5py.Dataset)
        test.assertEqual(f[group+'/eef'].shape, (n,8))
        test.assertEqual(f[group+'/joints/qpos'].shape, (n,7))
        g=f[group+'/joints/qpos'][:,-1]
        test.assertLessEqual(set(g), {0,1})
        np.testing.assert_array_equal(f[group+'/eef'][:,-1],g)
    for field in ('qvel','qtau'):
        test.assertEqual(f['obs/joints/'+field].shape, (n,7))
        np.testing.assert_array_equal(f['obs/joints/'+field][:,-1],0.)


class CompactRecordingTests(unittest.TestCase):
    def create(self, directory, cls=EpisodeRecorder, **kwargs):
        return cls(directory, simulated=False, camera_expected=True, camera_trigger='base',
                   camera_info=[{'serial':'base'}, {'serial':'wrist'}],
                   controller_info={'kp':33}, shaper_info={'vmax':.6}, notes='omit session notes',
                   **kwargs)

    def test_default_format_drops_diagnostics_and_all_configuration_on_start_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.create(tmp)
            r._meta['late_configuration'] = 'must not leak'
            r.start_episode('omit task text', notes='omit episode notes',
                            extra_attrs={'controller_live':'omit live snapshot'})
            r._f.flush()
            assert_compact(self, r._f)
            base = time.monotonic_ns()
            for i in range(100):
                r.add(**sample(i, base))
            r.end_episode(success=True, end_mono_ns=base+2_000_000_000, extra_attrs={'writer_error':'omit diagnostic text',
                                                    'async_writer_stats':'omit statistics'})
            path = next(r.out_dir.glob('*.h5'))
            with h5py.File(path) as f:
                assert_compact(self, f)
                self.assertEqual(len(f['obs/joints/qpos']), 60)

    def test_all_retained_arrays_and_jpegs_match_the_previous_format_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            compact = self.create(root/'compact', wrist_driven=False)
            legacy = self.create(root/'legacy', save_diagnostics=True, save_configuration=True,
                                 save_runtime_flags=True)
            base = time.monotonic_ns()
            for r in (compact, legacy):
                r.start_episode('comparison', start_mono_ns=base)
                for i in range(100):
                    r.add(**sample(i, base))
                r.end_episode(success=True, end_mono_ns=base+2_000_000_000)
            with h5py.File(next(compact.out_dir.glob('*.h5'))) as new, \
                 h5py.File(next(legacy.out_dir.glob('*.h5'))) as old:
                def compare(name, obj):
                    if not isinstance(obj, h5py.Dataset):
                        return
                    mapped=name.replace('obs/joints/', 'obs/').replace('obs/eef/pos','obs/ee_pos').replace('obs/eef/quat','obs/ee_quat')
                    aliases={'base_camera':'base','wrist_camera':'wrist'}
                    if name.startswith('obs/images/'):
                        mapped='obs/frames/'+aliases[name.rsplit('/',1)[1]]+'/jpeg'
                    if name.endswith('obs/eef'):
                        prefix=name[:-len('obs/eef')]
                        expected=np.c_[old[prefix+'obs/ee_pos'][:],old[prefix+'obs/ee_quat'][:],
                                       (old[prefix+'obs/gripper'][:] <= .025).astype(np.float32)]
                        np.testing.assert_equal(obj[:],expected)
                        return
                    if name.endswith('action/eef'):
                        prefix=name[:-len('action/eef')]
                        expected=np.c_[old[prefix+'action/ee_pos'][:],old[prefix+'action/ee_quat'][:],
                                       (old[prefix+'action/gripper'][:] <= .025).astype(np.float32)]
                        np.testing.assert_equal(obj[:],expected)
                        return
                    if name.endswith('action/joints/qpos'):
                        prefix=name[:-len('action/joints/qpos')]
                        expected=np.c_[old[prefix+'action/qpos'][:,:6],
                                       (old[prefix+'action/gripper'][:] <= .025).astype(np.float32)]
                        np.testing.assert_equal(obj[:],expected)
                        return
                    if '/obs/joints/' in '/'+name:
                        np.testing.assert_equal(obj[:,:6],old[mapped][:,:6])
                        if name.endswith('/qpos'):
                            expected=(old[name.split('obs/joints/')[0]+'obs/gripper'][:].ravel() <= .025).astype(np.float32)
                        else:
                            expected=np.zeros(len(obj))
                        np.testing.assert_equal(obj[:,-1],expected)
                        return
                    other = old[mapped]
                    if name.endswith('/qpos') or name.endswith('/qvel') or name.endswith('/qtau'):
                        np.testing.assert_equal(obj[:], other[:,:6], err_msg=name)
                        return
                    self.assertEqual(obj.shape, other.shape, name)
                    self.assertEqual(obj.dtype, other.dtype, name)
                    if obj.dtype.kind == 'O':
                        for a, b in zip(obj[:], other[:]):
                            np.testing.assert_equal(a, b)
                    else:
                        np.testing.assert_equal(obj[:], other[:], err_msg=name)
                new.visititems(compare)
                self.assertIn('feedback_acquisition', old)
                self.assertIn('controller', old.attrs)

    def test_async_writer_does_not_reintroduce_configuration_or_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.create(tmp, AsyncEpisodeRecorder)
            base = time.monotonic_ns()
            try:
                r.start_episode('omit task', extra_attrs={'controller_live':'omit'})
                for i in range(100):
                    self.assertTrue(r.add(**sample(i, base)))
                self.assertEqual(list(r.out_dir.glob('*.h5')), [])
                r.end_episode(success=True,end_mono_ns=base+2_000_000_000)
            finally:
                r.close()
            self.assertIsNone(r.error)
            path = next(r.out_dir.glob('*.h5'))
            with h5py.File(path) as f:
                assert_compact(self, f)
                # Follow/release changes do not gate any accepted pair.
                self.assertEqual(len(f['obs/joints/qpos']),60)
                for serial in ('base','wrist'):
                    self.assertEqual(len(f[f'obs/images/{serial}_camera']),60)

    def test_unpairable_phase_saves_no_data_and_interruption_stays_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.create(tmp)
            r.start_episode('strict pairing')
            base = time.monotonic_ns()
            for i in range(100):
                r.add(**sample(i, base, phase=16_000_000))
            path = Path(r.current_path)
            r.close()
            self.assertEqual(list(r.out_dir.glob('*.h5')), [])
            with h5py.File(path) as f:
                assert_compact(self, f)
                for group in ('obs','action'):
                    self.assertGreaterEqual(len(f[group+'/joints/qpos']),58)
                for serial in ('base','wrist'):
                    self.assertGreaterEqual(len(f[f'obs/images/{serial}_camera']),58)

    def test_camera_payloads_follow_device_identity_with_reversed_configuration_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids={'base':'233722070853','wrist':'412622270826'}
            r=EpisodeRecorder(tmp,simulated=False,camera_expected=True,camera_trigger=ids['base'],
                camera_info=[{'serial':ids['wrist'],'mount':'wrist'},
                             {'serial':ids['base'],'mount':'base'}])
            r.start_episode('names only')
            base=time.monotonic_ns()
            for i in range(10):
                s=sample(i,base)
                s['frames']={ids[name]:frame for name,frame in s['frames'].items()}
                r.add(**s)
            r.end_episode(success=True,end_mono_ns=base+200_000_000)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                assert_compact(self,f)
                for role in ('base','wrist'):
                    self.assertTrue(bytes(f['obs/images/'+role+'_camera'][0]).startswith(b'jpeg'+role.encode()))

    def test_camera_gap_keeps_real_exposure_timestamps_and_is_detected_by_reader(self):
        from check_dataset import check_episode
        with tempfile.TemporaryDirectory() as tmp:
            r = self.create(tmp)
            base = time.monotonic_ns()
            r.start_episode('gap', start_mono_ns=base)
            for i in range(100):
                s = sample(i,base)
                if 30 <= i < 80:
                    s['frames'] = {}
                r.add(**s)
            r.end_episode(success=True,end_mono_ns=base+2_000_000_000)
            self.assertIsNotNone(r.capture_warning)
            with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
                assert_compact(self,f)
                t = f['t_mono_ns'][:]
                self.assertTrue(np.all(np.diff(t) > 0))
                self.assertGreater(np.diff(t).max(),1_000_000_000)
                # Exact trigger exposures, rather than writer times or a fabricated30Hz sequence.
                self.assertTrue(all(value in {base+k*33_333_333+2_000_000 for k in range(60)} for value in t))
                issues,info = check_episode('camera gap',f)
                self.assertTrue(info['timing_available'])
                self.assertGreater(info['long_gap_count'],0)
                self.assertTrue(any('长间隔' in issue for issue in issues))


if __name__ == '__main__':
    unittest.main(verbosity=2)
