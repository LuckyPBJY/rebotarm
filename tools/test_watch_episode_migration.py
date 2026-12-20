"""Data-loss and batch admission checks, using isolated temporary files only."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from watch_episode_migration import Watcher


class TestGuard:
    def __init__(self):
        self.available = True

    def check(self, fd=None):
        if not self.available:
            raise RuntimeError('test volume disconnected')


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.dest = self.root / 'destination'
        self.state = self.root / 'state'
        self.source.mkdir()
        self.dest.mkdir()
        self.guard = TestGuard()
        self.busy = set()
        self.watcher = self.new_watcher()

    def new_watcher(self, **kwargs):
        return Watcher(self.source, self.dest, self.state, self.guard,
                       stable_seconds=0, writers=lambda _: self.busy, **kwargs)

    def episode(self, n):
        p = self.source / f'ep_{n:04d}.h5'
        p.write_bytes(b'\x89HDF\r\n\x1a\n' + bytes([n]) * (1024 + n))
        return p

    def five(self):
        return [self.episode(i) for i in range(5)]

    def test_six_file_threshold_ignores_tmp_and_active_writer_and_keeps_seventh(self):
        w=self.new_watcher(batch_size=6)
        episodes=self.five()
        temporary=self.source/'ep_0005.tmp';temporary.write_bytes(b'active recording')
        self.assertFalse(w.step())
        episodes.append(self.episode(5));self.busy.add(str(episodes[-1]))
        self.assertFalse(w.step());self.assertFalse(list(self.dest.iterdir()))
        self.busy.clear();extra=self.episode(6)
        expected={p.name:p.read_bytes() for p in episodes}
        self.assertTrue(w.step())
        self.assertEqual(temporary.read_bytes(),b'active recording')
        self.assertTrue(extra.exists());self.assertEqual(len(list(self.dest.glob('*.h5'))),6)
        for name,data in expected.items():self.assertEqual((self.dest/name).read_bytes(),data)

    def test_repeated_six_file_batches_continue_destination_numbering(self):
        old=self.dest/'ep_0009.h5';old.write_bytes(b'previous')
        expected=[self.episode(i).read_bytes() for i in range(12)]
        w=self.new_watcher(batch_size=6,continue_numbering=True)
        self.assertTrue(w.step());self.assertEqual(len(list(self.source.glob('*.h5'))),6)
        self.assertTrue(w.step());self.assertFalse(w.step())
        self.assertEqual(old.read_bytes(),b'previous')
        for i,data in enumerate(expected):self.assertEqual((self.dest/f'ep_{10+i:04d}.h5').read_bytes(),data)
        batches=list((self.state/'batches').glob('*.json'));self.assertEqual(len(batches),2)
        self.assertTrue(all(len(json.loads(p.read_text())['files'])==6 for p in batches))

    def test_waits_for_five_closed_h5_and_preserves_tmp(self):
        episodes = [self.episode(i) for i in range(4)]
        temporary = self.source / 'ep_0004.tmp'
        temporary.write_bytes(b'recording')
        self.assertFalse(self.watcher.step())
        self.assertEqual(len(list(self.dest.iterdir())), 0)
        episodes.append(self.episode(4))
        self.busy.add(str(episodes[-1]))
        self.assertFalse(self.watcher.step())
        expected = {p.name: p.read_bytes() for p in episodes}
        self.busy.clear()
        self.assertTrue(self.watcher.step())
        self.assertEqual(temporary.read_bytes(), b'recording')
        self.assertEqual(list(self.source.glob('*.h5')), [])
        for name, content in expected.items():
            self.assertEqual((self.dest / name).read_bytes(), content)
        batch = json.loads(next((self.state / 'batches').glob('*.json')).read_text())
        self.assertEqual(len(batch['files']), 5)
        for item in batch['files']:
            self.assertEqual(item['sha256'], hashlib.sha256(expected[item['name']]).hexdigest())

    def test_mount_failure_keeps_all_sources(self):
        episodes = self.five()
        self.guard.available = False
        with self.assertRaisesRegex(RuntimeError, 'disconnected'):
            self.watcher.step()
        self.assertTrue(all(p.exists() for p in episodes))
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_conflicting_destination_never_overwritten(self):
        episodes = self.five()
        other = self.dest / episodes[0].name
        other.write_bytes(b'other episode')
        with self.assertRaisesRegex(RuntimeError, 'checksum conflict'):
            self.watcher.step()
        self.assertEqual(other.read_bytes(), b'other episode')
        self.assertTrue(all(p.exists() for p in episodes))

    def test_existing_identical_destination_is_verified_before_removal(self):
        episodes = self.five()
        for p in episodes:
            (self.dest / p.name).write_bytes(p.read_bytes())
        self.assertTrue(self.watcher.step())
        self.assertEqual(len(list(self.dest.glob('*.h5'))), 5)
        self.assertFalse(any(p.exists() for p in episodes))

    def test_partial_batch_resumes_without_waiting_for_five_more(self):
        episodes = self.five()
        original = self.watcher.move_one

        def interrupted(item):
            if item['name'] == 'ep_0002.h5':
                raise OSError('simulated USB disconnect')
            original(item)

        self.watcher.move_one = interrupted
        with self.assertRaisesRegex(OSError, 'USB disconnect'):
            self.watcher.step()
        self.assertEqual(len(list(self.source.glob('*.h5'))), 3)
        restarted = self.new_watcher()
        self.assertTrue(restarted.step())
        self.assertFalse(any(p.exists() for p in episodes))
        self.assertEqual(len(list(self.dest.glob('*.h5'))), 5)

    def test_changed_source_is_not_deleted_after_destination_verification(self):
        episodes = self.five()
        original = self.watcher.save_plan

        def change_after_verified():
            original()
            first = self.watcher.plan['files'][0]
            if first['phase'] == 'verified_destination':
                episodes[0].write_bytes(b'new source data')

        self.watcher.save_plan = change_after_verified
        with self.assertRaisesRegex(RuntimeError, 'Source changed before removal'):
            self.watcher.step()
        self.assertEqual(episodes[0].read_bytes(), b'new source data')
        self.assertTrue(all(p.exists() for p in episodes))

    def test_second_owner_is_rejected(self):
        self.watcher.acquire()
        self.addCleanup(self.watcher.release)
        second = self.new_watcher()
        self.addCleanup(second.release)
        with self.assertRaises(BlockingIOError):
            second.acquire()

    def test_different_sessions_cannot_allocate_in_one_destination_concurrently(self):
        self.watcher.acquire()
        self.addCleanup(self.watcher.release)
        other = Watcher(self.source, self.dest, self.root / 'other_state', self.guard)
        self.addCleanup(other.release)
        with self.assertRaises(BlockingIOError):
            other.acquire()

    def test_numbering_uses_maximum_not_count_and_keeps_existing_data(self):
        previous = {'ep_0002.h5': b'old two', 'ep_0057.h5': b'old fifty seven'}
        for name, content in previous.items():
            (self.dest / name).write_bytes(content)
        episodes = self.five()
        expected = {p.name: p.read_bytes() for p in episodes}
        w = self.new_watcher(continue_numbering=True)
        self.assertTrue(w.step())
        for name, content in previous.items():
            self.assertEqual((self.dest / name).read_bytes(), content)
        for i in range(5):
            self.assertEqual((self.dest / f'ep_{58+i:04d}.h5').read_bytes(),
                             expected[f'ep_{i:04d}.h5'])
        batch = json.loads(next((self.state / 'batches').glob('*.json')).read_text())
        self.assertEqual(batch['files'][0]['name'], 'ep_0000.h5')
        self.assertEqual(batch['files'][0]['destination_name'], 'ep_0058.h5')
        # Each next batch rechecks the current destination maximum.
        (self.dest / 'ep_0070.h5').write_bytes(b'added independently')
        for i in range(5, 10):
            self.episode(i)
        self.assertTrue(w.step())
        self.assertTrue(all((self.dest / f'ep_{i:04d}.h5').exists()
                            for i in range(71, 76)))

    def test_numbered_partial_batch_keeps_mapping_on_restart(self):
        (self.dest / 'ep_0057.h5').write_bytes(b'old data')
        self.five()
        w = self.new_watcher(continue_numbering=True)
        original = w.move_one

        def interrupted(item):
            if item['name'] == 'ep_0002.h5':
                raise OSError('simulated disconnect')
            original(item)

        w.move_one = interrupted
        with self.assertRaises(OSError):
            w.step()
        restarted = self.new_watcher(continue_numbering=True)
        self.assertTrue(restarted.step())
        self.assertEqual((self.dest / 'ep_0057.h5').read_bytes(), b'old data')
        self.assertTrue(all((self.dest / f'ep_{i:04d}.h5').exists()
                            for i in range(58, 63)))
        self.assertEqual(len(list(self.dest.glob('*.h5'))), 6)
        self.assertFalse(list(self.source.glob('*.h5')))

    def test_numbered_late_conflict_keeps_source_and_existing_target(self):
        (self.dest / 'ep_0057.h5').write_bytes(b'old data')
        episodes = self.five()
        w = self.new_watcher(continue_numbering=True)
        w.make_plan(w.ready())
        conflict = self.dest / 'ep_0058.h5'
        conflict.write_bytes(b'concurrently added data')
        with self.assertRaisesRegex(RuntimeError, 'Reserved destination already exists'):
            w.step()
        self.assertEqual(conflict.read_bytes(), b'concurrently added data')
        self.assertTrue(all(p.exists() for p in episodes))

    def test_pending_naming_policy_cannot_change(self):
        self.five()
        self.watcher.make_plan(self.watcher.ready())
        with self.assertRaisesRegex(RuntimeError, 'different destination naming policy'):
            self.new_watcher(continue_numbering=True)


if __name__ == '__main__':
    unittest.main()
