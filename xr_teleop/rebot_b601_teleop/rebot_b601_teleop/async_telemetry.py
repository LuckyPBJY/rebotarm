"""Bounded diagnostic CSV transport. File I/O and formatting belong to a process.

The producer owns immutable scalar snapshots, never motor objects. Queue-full,
disk failure and worker death latch an explicit diagnostic fault; they cannot
wait for disk or terminate control. Closing/flushing is for after motor unload.
"""
import multiprocessing as mp
import queue
import time
from collections import deque

import numpy as np

from .diagnostic_io import safe_print as print


def _writer(path, header, comment, inbox, status, monitor):
    count = 0
    try:
        with open(path, 'w', buffering=64 * 1024) as stream:
            stream.write(comment)
            stream.write(header)
            stream.flush()
            status.send(('ready', 0))
            history = deque()
            previous_check = 0.
            names = header.strip().split(',')
            qi = [names.index(f'qm{j}') for j in range(1, 7)] if monitor else []
            ti = [names.index(f'taum{j}') for j in range(1, 7)] if monitor else []
            while True:
                row = inbox.get()
                if row is None:
                    break
                stream.write(','.join(f'{v:.6g}' if isinstance(v, float) else str(v)
                                      for v in row) + '\n')
                count += 1
                if monitor:
                    now = int(row[0]) / 1e9
                    history.append((now, [row[i] for i in qi], [row[i] for i in ti]))
                    while history and now - history[0][0] > 1.:
                        history.popleft()
                    if len(history) >= 20 and now - previous_check >= 1.:
                        previous_check = now
                        times = np.array([item[0] for item in history])
                        poses = np.array([item[1] for item in history])
                        torques = np.array([item[2] for item in history])
                        # Diagnostic only: use actual uneven times. No recorded
                        # observation is filtered, replaced or interpolated.
                        if np.all(np.diff(times) > 0):
                            velocity = np.gradient(poses, times, axis=0)
                            velocity -= velocity.mean(axis=0)
                            crossings = np.sum(np.diff(np.sign(velocity), axis=0) != 0, axis=0)
                            width = times[-1] - times[0]
                            for j in range(6):
                                if (width > .3 and crossings[j] >= 8 * width
                                        and np.ptp(velocity[:, j]) > .03
                                        and np.ptp(torques[:, j]) > .15):
                                    print(f'[监控] J{j+1} 疑似抖动，诊断进程检测；未改变控制。')
            stream.flush()
        status.send(('closed', count))
    except Exception as error:
        status.send(('error', f'{type(error).__name__}: {error}'))
    finally:
        status.close()


class AsyncTelemetry:
    def __init__(self, path, header, *, comment='', capacity=512,
                 monitor=False, startup_timeout=5.):
        if capacity <= 0:
            raise ValueError('Telemetry capacity must be positive')
        context = mp.get_context('spawn')
        self._queue = context.Queue(maxsize=capacity)
        self._queue.cancel_join_thread()
        self._status, child = context.Pipe(duplex=False)
        self.error = None
        self.accepted = 0
        self.written = None
        self.closed = False
        self._process = context.Process(target=_writer,
            args=(str(path), header, comment, self._queue, child, monitor), daemon=True)
        self._process.start()
        child.close()
        if not self._status.poll(startup_timeout):
            self.close(timeout=.1)
            raise OSError('Telemetry writer startup timed out')
        kind, value = self._status.recv()
        if kind != 'ready':
            self.error = str(value)
            self.close(timeout=.1)
            raise OSError(self.error)

    def _poll(self):
        while self._status.poll():
            try:
                kind, value = self._status.recv()
            except EOFError:
                break
            if kind == 'error':
                self.error = str(value)
            elif kind == 'closed':
                self.written = int(value)
        if not self._process.is_alive() and not self.closed and self.written is None:
            self.error = self.error or 'Telemetry writer exited without completion'

    def submit(self, row):
        if self.closed:
            return False
        self._poll()
        if self.error:
            return False
        try:
            self._queue.put_nowait(tuple(row))
        except queue.Full:
            self.error = 'Telemetry queue full; diagnostic logging stopped without blocking control'
            return False
        self.accepted += 1
        return True

    def close(self, timeout=2.):
        if self.closed:
            return
        deadline = time.monotonic() + timeout
        try:
            self._queue.put(None, timeout=max(0., deadline-time.monotonic()))
        except queue.Full:
            self.error = self.error or 'Telemetry close queue deadline exceeded'
        self._process.join(max(0., deadline-time.monotonic()))
        if self._process.is_alive():
            self.error = self.error or 'Telemetry writer close deadline exceeded'
            self._process.terminate()
            self._process.join(.2)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(.2)
        self._poll()
        self.closed = True
        self._queue.close()
        self._status.close()
