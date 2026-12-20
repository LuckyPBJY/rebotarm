"""Dedicated HDF5 writer process; control loop only snapshots and enqueues.
Data backlog is bounded. Overload invalidates the episode as .tmp rather than
blocking control, silently dropping rows, or unloading the robot.
"""
import copy
import json
import multiprocessing as mp
import queue
import signal
import time
import traceback
from datetime import datetime
from pathlib import Path
from .diagnostic_io import safe_print as print,protect_standard_streams,WriterDiskReserve


def _writer_main(commands, events, out_dir, kwargs, clock_origin,disk_reserve_bytes,disk_check_interval_s):
    protect_standard_streams()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from .recorder import EpisodeRecorder
    recorder = None
    try:
        recorder = EpisodeRecorder(out_dir, **kwargs)
        recorder._meta.update(recording_backend='dedicated_writer_process',
                              clock_epoch_minus_monotonic_ns=clock_origin[0],
                              clock_origin_uncertainty_ns=clock_origin[1],
                              recording_disk_reserve_bytes=int(disk_reserve_bytes),
                              recording_disk_check_interval_s=float(disk_check_interval_s))
        written = 0; max_lag_ms = 0.
        capacity=WriterDiskReserve(recorder.out_dir,disk_reserve_bytes,disk_check_interval_s)
        while True:
            op, payload, byte_count, enqueued_ns = commands.get()
            lag_ms = (time.monotonic_ns()-enqueued_ns)/1e6
            if op == 'start':
                capacity.check(force=True)
                written = 0;max_lag_ms = 0.
                recorder.start_episode(**payload)
            elif op == 'add':
                capacity.check(byte_count)
                max_lag_ms = max(max_lag_ms, lag_ms)
                recorder.add(**payload); written += 1
                events.put(('ack', byte_count))
                if getattr(recorder, 'capture_warning', None):
                    if not getattr(recorder, '_warning_sent', False):
                        events.put(('capture_warning', recorder.capture_warning))
                        recorder._warning_sent = True
            elif op == 'end':
                extra = payload.setdefault('extra_attrs', {})
                extra['async_writer_stats'] = json.dumps(dict(written_control_snapshots=written,
                                                               max_queue_age_ms=max_lag_ms))
                recorder.end_episode(**payload)
                events.put(('saved', recorder.last_result))
            elif op == 'discard':
                recorder.discard_episode()
            elif op == 'close':
                recorder.close();events.put(('closed', None));break
    except BaseException:
        error = traceback.format_exc()
        events.put(('error', error))
        if recorder is not None:
            try:
                recorder.end_episode(success=False, aborted=True,
                                     extra_attrs={'writer_error':error})
            except BaseException:
                pass  # Disk failure leaves .tmp; never claim a saved .h5.


def _snapshot_bytes(value, seen=None):
    # Count shared JPEG references once (latest and _batch can share bytes).
    seen = set() if seen is None else seen
    if id(value) in seen:return 0
    seen.add(id(value))
    if isinstance(value, (bytes, bytearray, memoryview)):return len(value)
    if hasattr(value, 'nbytes'):return int(value.nbytes)
    if isinstance(value, dict):return sum(_snapshot_bytes(v,seen) for v in value.values())
    if isinstance(value, (tuple,list)):return sum(_snapshot_bytes(v,seen) for v in value)
    return 64


class AsyncEpisodeRecorder:
    def __init__(self, out_dir, *, max_pending_bytes=64*1024*1024, max_pending_samples=250,
                 disk_reserve_bytes=512*1024*1024,disk_check_interval_s=1.,
                 **kwargs):
        from .timebase import EPOCH_MINUS_MONOTONIC_NS, CLOCK_ORIGIN_UNCERTAINTY_NS
        kwargs = dict(kwargs)
        kwargs.setdefault('session_id',datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.out_dir = Path(out_dir)/f"session_{kwargs['session_id']}"
        self.out_dir.mkdir(parents=True,exist_ok=True)
        self._pair_diagnostic_root = (Path(kwargs.get('pairing_diagnostics_dir') or
                                           Path(out_dir)/'_capture_diagnostics')/f"session_{kwargs['session_id']}")
        self._meta = dict(control_rate_hz=kwargs.get('control_rate_hz',50.))
        self.episode_index = 0;self.current_path = None
        self._recording = False;self._closed = False;self.error = None
        self.last_result = None
        self._worker_closed = False
        self._pending_bytes = 0;self._pending_samples = 0
        self.max_pending_bytes = max_pending_bytes;self.max_pending_samples = max_pending_samples
        self.max_observed_bytes = 0;self.max_observed_samples = 0
        if disk_reserve_bytes<0 or disk_check_interval_s<=0:raise ValueError('Invalid recording disk reserve')
        self._meta['disk_reserve_bytes']=int(disk_reserve_bytes)
        ctx = mp.get_context('spawn')
        self._commands = ctx.Queue();self._events = ctx.Queue()
        self._process = ctx.Process(target=_writer_main,name='rbm_record_writer',
            args=(self._commands,self._events,str(out_dir),kwargs,
                  (EPOCH_MINUS_MONOTONIC_NS,CLOCK_ORIGIN_UNCERTAINTY_NS),disk_reserve_bytes,disk_check_interval_s),daemon=True)
        self._process.start()

    def _send(self, op, payload=None, size=0):
        self._commands.put_nowait((op,payload or {},size,time.monotonic_ns()))

    def _poll(self):
        if self._closed:return
        while True:
            try:kind,value = self._events.get_nowait()
            except queue.Empty:break
            if kind == 'ack':
                self._pending_bytes -= value;self._pending_samples -= 1
            elif kind == 'error':
                self.error = value;self._recording = False
                print(f'[录制] ❌ 写盘进程异常；本段未确认数据保留 .tmp，控制继续：{value}')
            elif kind == 'saved':
                self.last_result = value
                print(f"[录制] 写盘完成 ep_{value['episode_index']:04d}，"
                      f"{'已发布 .h5' if value['success'] else '保留 .tmp'}")
                if value.get('quality') and not value['quality']['complete']:
                    print(f"[录制] ❌ 采集质量不合格：{value['quality']['reasons']}；请勿用于连续动作训练")
            elif kind == 'capture_warning':
                print(f'[录制] ⚠️ {value}；控制继续，按B结束后执行完整性检查')
            elif kind == 'closed':
                self._worker_closed = True
        if not self._closed and not self._worker_closed and not self._process.is_alive() and not self.error:
            self.error = f'writer process exited ({self._process.exitcode})'
            self._recording = False
            print(f'[录制] ❌ {self.error}；停止录制，控制继续，未完成文件保留 .tmp')

    @property
    def recording(self):
        self._poll()
        return self._recording

    def start_episode(self, task_text, notes='', extra_attrs=None):
        self._poll()
        if self._closed or self.error:
            print('[录制] ❌ 写盘不可用，不能开始新片段；请在停止后重启录制程序')
            return None
        if self._recording:raise RuntimeError('已有 episode 正在录制')
        # Protect prior completed/pending files even when a session is reused.
        while any((self.out_dir/f'ep_{self.episode_index:04d}{suffix}').exists()
                  for suffix in ('.tmp','.h5')) or (
                self._pair_diagnostic_root/f'ep_{self.episode_index:04d}.jsonl').exists():self.episode_index += 1
        idx = self.episode_index
        self._send('start',dict(task_text=task_text,notes=notes,extra_attrs=copy.deepcopy(extra_attrs or {}),
                                start_mono_ns=time.monotonic_ns()))
        self._recording = True;self.current_path = str(self.out_dir/f'ep_{idx:04d}.tmp')
        print(f'[录制] 已开始 ep_{idx:04d}.tmp（独立写盘进程）')
        return idx

    def add(self, **sample):
        if not self.recording:return False
        size = _snapshot_bytes(sample)
        if self._pending_samples >= self.max_pending_samples or self._pending_bytes+size > self.max_pending_bytes:
            self.error = 'recording backlog limit exceeded'
            self.end_episode(success=False,aborted=True,
                             extra_attrs={'capture_incomplete':True,'writer_error':self.error,
                                          'first_rejected_record_ns':int(sample['t_mono_ns'])})
            print('[录制] ❌ 写盘积压超限，本段终止并保留 .tmp；不会阻塞控制或失能机械臂')
            return False
        # Queue's feeder serializes later: copy mutable arrays now. JPEG bytes
        # remain immutable shared references until the feeder transmits them.
        owned = copy.deepcopy(sample)
        self._pending_samples += 1;self._pending_bytes += size
        self.max_observed_samples = max(self.max_observed_samples,self._pending_samples)
        self.max_observed_bytes = max(self.max_observed_bytes,self._pending_bytes)
        self._send('add',owned,size)
        return True  # Accepted for writing, not a paired-row acknowledgement.

    def end_episode(self, success=False, aborted=False, extra_attrs=None, end_mono_ns=None):
        if not self._recording:return
        self._recording = False
        extra = copy.deepcopy(extra_attrs or {})
        extra['async_producer_stats'] = json.dumps(dict(max_pending_samples=self.max_observed_samples,
                                                        max_pending_bytes=self.max_observed_bytes))
        self._send('end',dict(success=success,aborted=aborted,extra_attrs=extra,
                              end_mono_ns=time.monotonic_ns() if end_mono_ns is None else int(end_mono_ns)))
        print('[录制] 已停止接收本段，后台完成写入后才发布 .h5' if success and not aborted
              else '[录制] 本段保留临时文件')
        self.current_path = None;self.episode_index += 1

    def seal_submission(self,end_mono_ns):
        """Latch an interrupted capture boundary without waiting for disk I/O."""
        self.end_episode(success=False,aborted=True,end_mono_ns=end_mono_ns)

    def discard_episode(self):
        if not self._recording:return
        self._recording = False;self._send('discard')
        self.current_path = None;self.episode_index += 1

    def close(self):
        if self._closed:return
        if self._recording:self.end_episode(success=False,aborted=True)
        self._send('close');self._process.join(timeout=30)
        self._poll();self._closed = True
        if self._process.is_alive():
            raise RuntimeError('写盘仍未完成；未确认的 .tmp 不能作为已保存数据')
        self._commands.cancel_join_thread();self._commands.close()
        self._events.close()
        if self.error:print(f'[录制] 写盘错误：{self.error}')
