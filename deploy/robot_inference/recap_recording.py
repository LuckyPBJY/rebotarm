"""RECAP-only extension of the existing wrist-paired recorder.

The motor owner publishes immutable action/source snapshots. All H5 work runs
in an owned spawn worker. Task cutoff and later human outcome are separate ops.
"""
import copy
import json
import multiprocessing as mp
from multiprocessing.connection import wait as wait_handles
import os
from pathlib import Path
import signal
import time
import traceback
from datetime import datetime

import h5py
import numpy as np
from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder
from rebot_b601_teleop.recorder import EpisodeRecorder, _ArrayWriter
from rebot_b601_teleop.diagnostic_io import WriterDiskReserve, protect_standard_streams


class RecapEpisodeRecorder(EpisodeRecorder):
    def start_episode(self, *args, **kwargs):
        self.cutoff_ns = None
        idx = super().start_episode(*args, **kwargs)
        self._w['recap_source'] = _ArrayWriter(self._f['action'], 'source', (), np.uint8)
        self._f.create_dataset('success', data=np.int8(-1))
        self._f.attrs.update(schema_version='recap_1', recap=True,
                            task_text=args[0] if args else kwargs['task_text'],
                            start_mono_ns=self._t0_ns, saved=False, aborted=False)
        self._f['action/source'].attrs['values'] = '0=model,1=pico_button_input,2=system_hold_startup_or_protection,3=handoff_or_manual_support'
        return idx

    def _commit(self, state, frames, t_sample_ns):
        stamp = int(t_sample_ns or state.get('t_state_mono_ns', state['t_mono_ns']))
        if self.cutoff_ns is not None and stamp > self.cutoff_ns:
            return False
        source = state['action'].get('source')
        if source not in (0, 1, 2, 3):
            raise ValueError('RECAP snapshot is missing its actual action source')
        wrote = super()._commit(state, frames, t_sample_ns)
        if wrote:
            self._w['recap_source'].append(source)
        return wrote

    def stop_data(self, end_mono_ns, reason, *, aborted=False):
        self.cutoff_ns = int(end_mono_ns)
        super().end_episode(success=False, aborted=aborted, end_mono_ns=self.cutoff_ns)
        result = dict(self.last_result)
        # Rows can have been queued before a stop message reached the writer.
        # Trim them against the logical task cutoff, never against label time.
        with h5py.File(result['path'], 'r+') as f:
            stamps = f['t_mono_ns'][:]
            count = int(np.searchsorted(stamps, self.cutoff_ns, side='right'))
            def trim(name, value):
                if isinstance(value, h5py.Dataset) and name != 'success':
                    if value.shape[0] != len(stamps):
                        raise RuntimeError('RECAP columns have inconsistent lengths')
                    value.resize(count, axis=0)
            f.visititems(trim)
            f.attrs.update(end_mono_ns=self.cutoff_ns, termination_reason=reason,
                           duration_s=max(0., (self.cutoff_ns-int(f.attrs['start_mono_ns']))/1e9),
                           n_frames=count, aborted=bool(aborted), saved=False)
            f.flush()
        result.update(pending_label=True, success=False, termination_reason=reason,
                      end_mono_ns=self.cutoff_ns, aborted=bool(aborted))
        self.last_result = result
        return result


def publish_labeled(result, task_success):
    if type(task_success) is not bool:
        raise ValueError('A human boolean outcome is required')
    if result.get('aborted') or not result.get('pending_label'):
        raise ValueError('Interrupted/unsealed captures cannot be published as labelled tasks')
    if result.get('quality') and not result['quality']['complete']:
        raise ValueError('Capture quality failed; keeping the original tmp')
    path = Path(result['path'])
    final = path.with_suffix('.h5')
    if final.exists(): raise FileExistsError(final)
    with h5py.File(path, 'r+') as f:
        if f.attrs.get('schema_version') != 'recap_1' or len(f['t_mono_ns']) == 0:
            raise ValueError('Empty or non-RECAP capture')
        if len(f['action/source']) != len(f['t_mono_ns']):
            raise ValueError('Source/action alignment failed')
        f['success'][()] = np.int8(task_success)
        f.attrs['saved'] = True
        f.flush()
    # Same close-before-publish and no-overwrite contract as the standard writer.
    os.link(path, final)
    path.unlink()
    return dict(result, path=str(final), success=True, task_success=task_success, pending_label=False)


def _worker(commands, events, out_dir, kwargs, reserve, interval):
    protect_standard_streams()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    recorder = None
    pending = None
    try:
        recorder = RecapEpisodeRecorder(out_dir, **kwargs)
        capacity = WriterDiskReserve(recorder.out_dir, reserve, interval)
        while True:
            op, payload, byte_count, _ = commands.get()
            if op == 'start':
                if pending is not None: raise RuntimeError('Previous task still needs a label')
                capacity.check(force=True)
                recorder.start_episode(**payload)
            elif op == 'add':
                capacity.check(byte_count)
                recorder.add(**payload)
                events.put(('ack', byte_count))
            elif op == 'stop':
                pending = recorder.stop_data(**payload)
                events.put(('saved', pending))
            elif op == 'label':
                if pending is None: raise RuntimeError('No sealed task to label')
                try:
                    result = publish_labeled(pending, payload['task_success'])
                except Exception as error:
                    # A rejected/failed publication belongs to this episode.
                    # Preserve its tmp and release the sealed slot so the same
                    # writer can accept the next task; never lower quality gates.
                    result = dict(pending, success=False, pending_label=False, skipped=True,
                        task_success=payload['task_success'], error=f'{type(error).__name__}: {error}')
                recorder.last_result = result
                events.put(('saved', result));pending = None
            elif op == 'skip':
                if recorder.recording:
                    pending = recorder.stop_data(payload['end_mono_ns'], 'recording_skipped', aborted=True)
                result = pending or recorder.last_result
                if result and not result.get('success'):
                    result = dict(result, pending_label=False, skipped=True, error=payload['reason'])
                    recorder.last_result = result
                if result:events.put(('saved', result))
                pending = None
            elif op == 'end':
                # Backlog/interrupt path from the inherited asynchronous owner.
                if recorder.recording:
                    pending = recorder.stop_data(payload['end_mono_ns'], 'interrupted', aborted=True)
                    events.put(('saved', pending))
            elif op == 'discard':
                recorder.discard_episode();pending = None
            elif op == 'close':
                if recorder.recording:
                    recorder.stop_data(time.monotonic_ns(), 'shutdown', aborted=True)
                recorder.close();events.put(('closed', None));break
            else:
                raise ValueError('Unknown RECAP writer command')
    except BaseException:
        events.put(('error', traceback.format_exc()))
        if recorder is not None:
            try:
                if recorder.recording:
                    recorder.stop_data(time.monotonic_ns(), 'writer_error', aborted=True)
            except BaseException: pass


class RecapAsyncRecorder(AsyncEpisodeRecorder):
    def __init__(self, out_dir, *, max_pending_bytes=64*1024*1024,
                 max_pending_samples=250, disk_reserve_bytes=512*1024*1024,
                 disk_check_interval_s=1., **kwargs):
        kwargs = dict(kwargs)
        kwargs.setdefault('session_id', datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.out_dir = Path(out_dir)/f"session_{kwargs['session_id']}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._pair_diagnostic_root = Path(out_dir)/'_capture_diagnostics'/f"session_{kwargs['session_id']}"
        self._meta = dict(control_rate_hz=kwargs.get('control_rate_hz', 50.))
        self.episode_index = 0; self.current_path = None
        self._recording = False; self._closed = False; self.error = None
        self.last_result = None; self._worker_closed = False
        self._pending_bytes = 0; self._pending_samples = 0
        self.max_pending_bytes = max_pending_bytes; self.max_pending_samples = max_pending_samples
        self.max_observed_bytes = 0; self.max_observed_samples = 0
        self._sealed = False
        ctx = mp.get_context('spawn')
        self._commands = ctx.Queue(); self._events = ctx.Queue()
        self._process = ctx.Process(target=_worker, name='recap_record_writer',
            args=(self._commands, self._events, str(out_dir), kwargs, disk_reserve_bytes, disk_check_interval_s), daemon=True)
        self._process.start()

    def start_episode(self, *args, **kwargs):
        self._poll()
        if self._sealed and not (self.last_result and
                (self.last_result.get('success') or self.last_result.get('skipped'))):
            raise RuntimeError('Previous RECAP capture still needs a label')
        self._sealed = False
        self.last_result = None
        index = super().start_episode(*args, **kwargs)
        self._open_episode_index = index
        return index

    def stop_data(self, end_mono_ns, reason, *, aborted=False):
        if not self._recording: return
        self._recording = False; self._sealed = True
        self._send('stop', dict(end_mono_ns=int(end_mono_ns), reason=str(reason), aborted=bool(aborted)))

    def label(self, success):
        if type(success) is not bool or not self._sealed:
            raise ValueError('Seal the task before providing a boolean label')
        self._send('label', dict(task_success=success))
        self.current_path = None; self.episode_index += 1

    def skip_episode(self, reason):
        """Retire this recording without deleting a tmp or restarting control."""
        self._poll()
        if self.error or self._closed:return
        if not self._recording and (not self._sealed or (self.last_result and
                (self.last_result.get('success') or self.last_result.get('skipped')))):
            return  # Admission failed before a file opened; there is no sealed slot.
        self._recording = False;self._sealed = True
        index = getattr(self, '_open_episode_index', None)
        if index is not None:self.episode_index = max(self.episode_index, index+1)
        self.current_path = None
        self._send('skip', dict(reason=str(reason), end_mono_ns=time.monotonic_ns()))

    def _poll(self):
        super()._poll()
        if (not self._closed and not self._worker_closed and not self.error
                and wait_handles([self._process.sentinel], timeout=0)):
            self.error = 'RECAP writer exited without confirming close'
            self._recording = False

    def close(self):
        if self._closed: return
        if self._recording:
            self.stop_data(time.monotonic_ns(), 'shutdown', aborted=True)
        self._send('close')
        self._process.join(timeout=30)
        self._poll()
        stopped = bool(wait_handles([self._process.sentinel], timeout=0))
        self._closed = True
        if not stopped:
            raise RuntimeError('RECAP writer has not stopped; tmp remains unconfirmed')
        from multiprocessing.process import _children
        _children.discard(self._process)
        self._commands.cancel_join_thread(); self._commands.close(); self._events.close()
