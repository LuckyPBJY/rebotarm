#!/usr/bin/env python3
"""Move closed, published episodes in verified batches; never imports robot code."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import time
import uuid


def now():
    return dt.datetime.now().astimezone().isoformat()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.new')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def signature(path):
    s = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(s.st_mode):
        raise RuntimeError(f'Not a regular file: {path}')
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def digest(stream):
    result = hashlib.sha256()
    while data := stream.read(8 * 1024 * 1024):
        result.update(data)
    return result.hexdigest()


def writing_paths(source):
    """Inspect only descriptor metadata, never attach to the recording process."""
    result = set()
    for entry in Path('/proc').glob('[0-9]*/fd/*'):
        try:
            target = os.readlink(entry)
        except (OSError, ProcessLookupError):
            continue
        if not target.startswith(str(source) + '/'):
            continue
        try:
            info = (entry.parent.parent / 'fdinfo' / entry.name).read_text()
            flags = int(next(line.split()[1] for line in info.splitlines()
                             if line.startswith('flags:')), 8)
            if flags & os.O_ACCMODE:
                result.add(target)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            # An uninspectable writer must not silently count as a closed file.
            raise RuntimeError(f'Cannot inspect source descriptor: {entry}') from error
    return result


class VolumeGuard:
    def __init__(self, destination, expected_uuid):
        self.destination = destination
        self.expected_uuid = expected_uuid.upper()

    def check(self, fd=None):
        result = subprocess.run(
            ['findmnt', '-J', '-T', str(self.destination),
             '-o', 'TARGET,UUID,OPTIONS'], check=True, capture_output=True,
            text=True, timeout=5)
        mount = json.loads(result.stdout)['filesystems'][0]
        if (mount.get('uuid') or '').upper() != self.expected_uuid:
            raise RuntimeError('Expected destination volume is not mounted')
        if 'rw' not in mount['options'].split(','):
            raise RuntimeError('Destination volume is read-only')
        if not self.destination.is_dir() or self.destination.is_symlink():
            raise RuntimeError('Destination directory is missing or a symlink')
        if fd is not None and os.fstat(fd).st_dev != self.destination.stat().st_dev:
            raise RuntimeError('Destination mount changed during migration')


class Watcher:
    def __init__(self, source, destination, state, guard, batch_size=5,
                 stable_seconds=1.0, writers=writing_paths, continue_numbering=False):
        self.source = Path(source).resolve()
        self.destination = Path(destination).absolute()
        self.state = Path(state).resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / 'batches').mkdir(exist_ok=True)
        self.guard = guard
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('Batch size must be a positive integer')
        self.batch_size = batch_size
        self.stable_seconds = stable_seconds
        self.writers = writers
        self.continue_numbering = bool(continue_numbering)
        self.observed = {}
        self.pending_path = self.state / 'pending.json'
        self.plan = (json.loads(self.pending_path.read_text())
                     if self.pending_path.exists() else None)
        if self.plan and (self.plan['source'] != str(self.source)
                          or self.plan['destination'] != str(self.destination)):
            raise RuntimeError('Pending batch belongs to different directories')
        if self.plan and self.plan.get('continue_numbering', False) != self.continue_numbering:
            raise RuntimeError('Pending batch uses a different destination naming policy')
        self.lock = None
        self.destination_lock = None
        self.stop = False

    def acquire(self):
        self.lock = (self.state / 'watcher.lock').open('a+')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock.seek(0)
        self.lock.truncate()
        self.lock.write(str(os.getpid()) + '\n')
        self.lock.flush()
        # One allocator/transfer owner per destination, across session state dirs.
        # A local lock survives USB disconnects without falling onto the root fs.
        lock_root = Path('/tmp') / f'episode-migration-locks-{os.getuid()}'
        lock_root.mkdir(mode=0o700, exist_ok=True)
        key = hashlib.sha256(os.fsencode(self.destination.resolve())).hexdigest()
        self.destination_lock = (lock_root / (key + '.lock')).open('a+')
        try:
            fcntl.flock(self.destination_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            self.release()
            raise

    def release(self):
        for attribute in ('destination_lock', 'lock'):
            stream = getattr(self, attribute, None)
            if stream is not None:
                stream.close()
                setattr(self, attribute, None)

    def next_destination_index(self):
        indices = [int(match.group(1)) for p in self.destination.iterdir()
                   if (match := re.fullmatch(r'ep_(\d+)\.h5', p.name))]
        return max(indices, default=-1) + 1

    def event(self, kind, **fields):
        value = dict(time=now(), event=kind, **fields)
        try:
            with (self.state / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(value, ensure_ascii=False) + '\n')
        except OSError:
            # Batch checkpoints, unlike this redundant log, remain mandatory.
            pass
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def published(self):
        if not self.source.is_dir():
            raise RuntimeError('Source directory is missing')
        return sorted((p for p in self.source.iterdir()
                       if re.fullmatch(r'ep_\d+\.h5', p.name)
                       and p.is_file() and not p.is_symlink()),
                      key=lambda p: int(p.stem.split('_')[1]))

    def ready(self):
        moment = time.monotonic()
        ready = []
        observed = {}
        for path in self.published():
            sig = signature(path)
            old = self.observed.get(path.name)
            first = old[1] if old and old[0] == sig else moment
            observed[path.name] = (sig, first)
            if moment - first >= self.stable_seconds:
                ready.append(path)
        self.observed = observed
        if len(ready) >= self.batch_size:
            busy = self.writers(self.source)
            ready = [p for p in ready if str(p) not in busy]
        return ready

    def save_plan(self):
        atomic_json(self.pending_path, self.plan)

    def make_plan(self, paths):
        self.guard.check()
        next_index = self.next_destination_index() if self.continue_numbering else None
        self.plan = dict(batch_id=uuid.uuid4().hex, started_at=now(),
                         source=str(self.source), destination=str(self.destination),
                         continue_numbering=self.continue_numbering,
                         files=[dict(name=p.name,
                                     destination_name=(f'ep_{next_index + i:04d}.h5'
                                                       if next_index is not None else p.name),
                                     signature=signature(p), phase='pending')
                                for i, p in enumerate(paths[:self.batch_size])])
        needed = sum(item['signature'][2] for item in self.plan['files'])
        if shutil.disk_usage(self.destination).free < needed + 256 * 1024**2:
            self.plan = None
            raise RuntimeError('Insufficient destination free space for a batch')
        self.save_plan()
        self.event('batch_started', batch_id=self.plan['batch_id'],
                   files=[i['name'] for i in self.plan['files']],
                   mapping=[dict(source=i['name'], destination=i['destination_name'])
                            for i in self.plan['files']])

    def move_one(self, item):
        source = self.source / item['name']
        self.guard.check()
        directory = os.open(self.destination, os.O_RDONLY | os.O_DIRECTORY)
        try:
            self.guard.check(directory)
            target = item.get('destination_name', item['name'])
            staging = f'.{target}.offload-{self.plan["batch_id"]}.part'
            nofollow = getattr(os, 'O_NOFOLLOW', 0)
            try:
                target_stat = os.stat(target, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                target_stat = None
            if target_stat is not None and not stat.S_ISREG(target_stat.st_mode):
                raise RuntimeError('Destination conflict is not a regular file')
            if target_stat is not None and self.continue_numbering and not item.get('sha256'):
                raise RuntimeError(f'Reserved destination already exists: {target}')
            if not source.exists():
                # A crash after unlink but before checkpointing is recoverable.
                if not item.get('sha256') or target_stat is None:
                    raise RuntimeError('Source missing without verified destination evidence')
                fd = os.open(target, os.O_RDONLY | nofollow, dir_fd=directory)
                with os.fdopen(fd, 'rb') as stream:
                    if digest(stream) != item['sha256']:
                        raise RuntimeError('Recovered destination checksum mismatch')
                self.guard.check(directory)
                item['phase'] = 'moved'
                self.save_plan()
                return
            if signature(source) != item['signature']:
                raise RuntimeError(f'Source changed since batch started: {source.name}')
            if str(source) in self.writers(self.source):
                raise RuntimeError(f'Source has an active writer: {source.name}')
            source_fd = os.open(source, os.O_RDONLY | nofollow)
            with os.fdopen(source_fd, 'rb') as incoming:
                opened = os.fstat(incoming.fileno())
                if [opened.st_dev, opened.st_ino, opened.st_size,
                        opened.st_mtime_ns] != item['signature']:
                    raise RuntimeError('Source replaced before opening')
                if target_stat is None:
                    # This exact staging name is owned by the persisted batch.
                    try:
                        os.unlink(staging, dir_fd=directory)
                    except FileNotFoundError:
                        pass
                    output = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                     | nofollow, 0o644, dir_fd=directory)
                    hasher = hashlib.sha256()
                    with os.fdopen(output, 'wb') as outgoing:
                        while chunk := incoming.read(8 * 1024 * 1024):
                            outgoing.write(chunk)
                            hasher.update(chunk)
                        outgoing.flush()
                        os.fsync(outgoing.fileno())
                    checksum = hasher.hexdigest()
                    verification_name = staging
                else:
                    checksum = digest(incoming)
                    verification_name = target
            if signature(source) != item['signature']:
                raise RuntimeError('Source changed during copy')
            fd = os.open(verification_name, os.O_RDONLY | nofollow, dir_fd=directory)
            with os.fdopen(fd, 'rb') as stream:
                if (os.fstat(stream.fileno()).st_size != item['signature'][2]
                        or digest(stream) != checksum):
                    raise RuntimeError(f'Destination checksum conflict: {target}')
            self.guard.check(directory)
            if target_stat is None:
                # Durable mapping/checksum also permits recovery after rename
                # succeeds but before the next local checkpoint is committed.
                item.update(sha256=checksum, phase='verified_staging')
                self.save_plan()
                # Linux renameat2 refuses concurrent destination creation.
                import ctypes
                libc = ctypes.CDLL(None, use_errno=True)
                rename = libc.renameat2
                rename.argtypes = [ctypes.c_int, ctypes.c_char_p,
                                   ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                rename.restype = ctypes.c_int
                if rename(directory, os.fsencode(staging), directory,
                          os.fsencode(target), 1) != 0:
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error), target)
                os.fsync(directory)
            # Evidence is durable before source removal, including on restart.
            item.update(sha256=checksum, phase='verified_destination', verified_at=now())
            self.save_plan()
            self.guard.check(directory)
            if signature(source) != item['signature']:
                raise RuntimeError('Source changed before removal')
            source.unlink()
            sync_directory(self.source)
            item.update(phase='moved', moved_at=now())
            self.save_plan()
            self.event('file_moved', name=target, bytes=item['signature'][2],
                       source_name=item['name'], sha256=checksum,
                       batch_id=self.plan['batch_id'])
        finally:
            os.close(directory)

    def step(self):
        ready = self.ready()
        if self.plan is None:
            if len(ready) < self.batch_size:
                return False
            self.make_plan(ready)
        for item in self.plan['files']:
            if self.stop:
                return False
            if item['phase'] != 'moved':
                self.publish_status('moving')
                self.move_one(item)
        self.plan['finished_at'] = now()
        self.save_plan()
        batch = self.plan
        self.pending_path.replace(self.state / 'batches' / (batch['batch_id'] + '.json'))
        sync_directory(self.state)
        self.plan = None
        self.event('batch_completed', batch_id=batch['batch_id'],
                   files=len(batch['files']), bytes=sum(i['signature'][2] for i in batch['files']))
        return True

    def status(self, phase, error=None):
        history = [json.loads(p.read_text()) for p in (self.state / 'batches').glob('*.json')]
        atomic_json(self.state / 'status.json', dict(
            updated_at=now(), pid=os.getpid(), phase=phase, error=error,
            source=str(self.source), destination=str(self.destination),
            batch_size=self.batch_size, poll_seconds=1,
            naming=('continue_after_destination_max' if self.continue_numbering
                    else 'keep_source_filename'),
            pending_h5=[p.name for p in self.published()],
            retained_tmp=[p.name for p in self.source.glob('*.tmp')],
            completed_batches=len(history),
            migrated_files=sum(len(b['files']) for b in history),
            freed_bytes=sum(i['signature'][2] for b in history for i in b['files']),
            active_batch=self.plan['batch_id'] if self.plan else None))

    def publish_status(self, phase, error=None):
        try:
            self.status(phase, error)
        except OSError as status_error:
            # A full local disk must not kill the watcher; mandatory plan
            # writes still stop migration before any unrecorded removal.
            print(f'Status unavailable: {status_error}', flush=True)

    def run(self):
        self.acquire()
        self.event('watcher_started', source=str(self.source), destination=str(self.destination),
                   pid=os.getpid(), batch_size=self.batch_size)
        previous_error = None
        while not self.stop:
            try:
                changed = self.step()
                self.publish_status('waiting_for_batch' if self.plan is None else 'moving')
                previous_error = None
                if changed:
                    continue
            except Exception as error:
                message = f'{type(error).__name__}: {error}'
                if message != previous_error:
                    self.event('migration_waiting_on_error', error=message)
                    previous_error = message
                self.publish_status('waiting_on_error', message)
                for _ in range(5):
                    if self.stop:
                        break
                    time.sleep(1)
                continue
            time.sleep(1)
        self.publish_status('stopped')
        self.event('watcher_stopped')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--volume-uuid', required=True)
    parser.add_argument('--state-dir', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=5,
                        help='Number of closed published H5 files required for each batch.')
    parser.add_argument('--continue-numbering', action='store_true',
                        help='Allocate immutable target names after the destination maximum.')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    watcher = Watcher(args.source, args.destination, args.state_dir,
                      VolumeGuard(args.destination, args.volume_uuid),
                      batch_size=args.batch_size,
                      continue_numbering=args.continue_numbering)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(watcher, 'stop', True))
    os.nice(10)
    try:
        watcher.run()
    finally:
        watcher.release()


if __name__ == '__main__':
    main()
