#!/usr/bin/env python3
"""Offline episode file lifecycle regression; no devices."""
from pathlib import Path
import sys,tempfile,unittest
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.recorder import EpisodeRecorder
from rebot_b601_teleop import config as C


class CommitTests(unittest.TestCase):
    def test_save_abort_failure_discard_and_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec=EpisodeRecorder(tmp,robot='test',urdf_path=C.DEFAULT_URDF_PATH,
                                control_rate_hz=50,simulated=True)
            rec.start_episode('save')
            pending=Path(rec.current_path)
            self.assertEqual(pending.suffix,'.tmp')
            self.assertTrue(pending.exists())
            self.assertEqual(list(rec.out_dir.glob('*.h5')),[])
            rec.end_episode(success=True)
            saved=pending.with_suffix('.h5')
            self.assertTrue(saved.exists());self.assertFalse(pending.exists())
            with h5py.File(saved) as f:self.assertTrue(f.attrs['saved'])
            rec.start_episode('interrupted');pending=Path(rec.current_path);rec.close()
            self.assertTrue(pending.exists());self.assertFalse(pending.with_suffix('.h5').exists())
            with h5py.File(pending) as f:
                self.assertTrue(f.attrs['aborted']);self.assertFalse(f.attrs['saved'])
            rec.start_episode('failure');pending=Path(rec.current_path);rec.end_episode(success=False)
            self.assertTrue(pending.exists());self.assertFalse(pending.with_suffix('.h5').exists())
            rec.start_episode('discard');pending=Path(rec.current_path);rec.discard_episode()
            self.assertFalse(pending.exists());self.assertFalse(pending.with_suffix('.h5').exists())
            # A reused counter must skip both saved and unfinished episodes.
            before=saved.read_bytes();rec.episode_index=0
            rec.start_episode('new');self.assertEqual(rec.episode_index,3)
            rec.end_episode(success=True)
            self.assertEqual(saved.read_bytes(),before)


if __name__=='__main__':unittest.main(verbosity=2)
