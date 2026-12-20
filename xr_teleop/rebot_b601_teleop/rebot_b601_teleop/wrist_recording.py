"""Wrist-clock nearest-neighbour recording. No camera, SDK or control imports."""
from collections import deque
from .camera_pairing import _frame_key


def frame_time(frame, now_ns):
    capture = int(frame.get('t_image_mono_ns') or 0)
    if capture > 0:
        return capture, 'camera_stamp'
    host = int(frame.get('host_rx_mono_ns') or 0)
    return host, 'host_receive' if host > 0 else 'none'


class WristFrameQueue:
    """Each new wrist frame selects a nearby base frame; base frames may be reused.

    Briefly wait for the base successor and a state successor so nearest-neighbour
    selection can see both sides. The120ms timeout bounds buffering, not skew.
    A500ms stale-image limit detects stopped cameras, not normal phase drift.
    """
    def __init__(self, base, wrist, start_ns=0, max_frames=64, event=None):
        self.base = base; self.wrist = wrist; self.start_ns = int(start_ns)
        self.frames = {base: deque(), wrist: deque()}
        self.last_key = {}; self.last_time = {}; self.last_written_ns = None
        self.last_base_key = None; self.max_frames = max_frames
        self.max_wait_ns = 120_000_000; self.stale_ns = 500_000_000
        self.event = event or (lambda *args, **kwargs: None)
        self.received = {base: 0, wrist: 0}
        self.saved = 0; self.reused = 0; self.faults = {}; self.skipped_before_start = 0
        self.max_offset_ns = 0

    def fault(self, reason, **values):
        self.faults[reason] = self.faults.get(reason, 0)+1
        self.event('reject', reason=reason, **values)

    def ingest(self, frames, now_ns):
        for serial in (self.base, self.wrist):
            latest = frames.get(serial)
            if not latest: continue
            batch = latest.get('_batch')
            # Seed the initial cache from the latest real image even if the
            # producer already drained its batch before B-start.
            if batch is None: batch = [latest]
            elif not batch and serial not in self.last_key: batch = [latest]
            for original in batch:
                key = _frame_key(original)
                if key is None or key == self.last_key.get(serial): continue
                self.last_key[serial] = key
                stamp, source = frame_time(original, now_ns)
                self.event('frame', camera=serial, frame_number=original.get('frame_number'),
                           exposure_ns=int(original.get('t_image_mono_ns') or 0),
                           frame_time_ns=stamp, time_source=source,
                           host_rx_ns=int(original.get('host_rx_mono_ns') or 0),
                           processed_ns=now_ns)
                if not original.get('jpeg'):
                    self.fault('missing_image', camera=serial, processed_ns=now_ns); continue
                if stamp <= 0:
                    self.fault('no_frame_time', camera=serial, processed_ns=now_ns); continue
                if stamp <= self.last_time.get(serial, -1):
                    self.fault('non_increasing_frame_time', camera=serial, processed_ns=now_ns); continue
                self.last_time[serial] = stamp
                if serial == self.wrist and stamp < self.start_ns:
                    self.skipped_before_start += 1
                    continue
                self.received[serial] += 1
                q = self.frames[serial]
                if len(q) >= self.max_frames:
                    old = q.popleft()
                    # Retiring old base history is normal; losing an unwritten
                    # wrist frame indicates a genuine acquisition backlog.
                    if serial == self.wrist:
                        self.fault('wrist_queue_overflow', frame_number=old[1].get('frame_number'),
                                   processed_ns=now_ns)
                q.append((stamp, original, now_ns, source))

    def drain(self, now_ns, commit, state_ready=lambda stamp: True, *, flush=False, end_ns=None):
        wrote = False; baseq = self.frames[self.base]; wristq = self.frames[self.wrist]
        while wristq:
            stamp, wrist, arrival, source = wristq[0]
            if end_ns is not None and stamp > end_ns:
                wristq.popleft(); continue
            expired = flush or now_ns-arrival >= self.max_wait_ns
            if not expired and (not baseq or baseq[-1][0] < stamp or not state_ready(stamp)):
                break
            wristq.popleft()
            if not baseq:
                self.fault('base_unavailable', processed_ns=now_ns, frame_time_ns=stamp); continue
            best = min(baseq, key=lambda entry: abs(entry[0]-stamp))
            offset = best[0]-stamp
            if abs(offset) > self.stale_ns:
                self.fault('base_stopped', processed_ns=now_ns, frame_time_ns=stamp, offset_ns=offset); continue
            if self.last_written_ns is not None and stamp <= self.last_written_ns:
                self.fault('non_increasing_row_time', processed_ns=now_ns); continue
            if not commit(stamp, {self.base: best[1], self.wrist: wrist}):
                self.fault('state_unavailable', processed_ns=now_ns, frame_time_ns=stamp); continue
            key = _frame_key(best[1]); reused = key == self.last_base_key
            self.reused += int(reused); self.last_base_key = key
            self.last_written_ns = stamp; self.saved += 1; wrote = True
            self.max_offset_ns = max(self.max_offset_ns, abs(offset))
            self.event('row', frame_time_ns=stamp, processed_ns=now_ns, time_source=source,
                       base_offset_ns=offset, base_reused=reused,
                       frames={s: dict(frame_number=f.get('frame_number'),
                                       frame_time_ns=frame_time(f, now_ns)[0])
                               for s, f in ((self.base,best[1]),(self.wrist,wrist))})
        return wrote

    def summary(self):
        return dict(policy='wrist_nearest', trigger_camera=self.wrist, rows=self.saved,
                    received_frames=dict(self.received), base_reused_rows=self.reused,
                    before_B_wrist_frames_ignored=self.skipped_before_start,
                    max_camera_offset_ms=self.max_offset_ns/1e6, faults=dict(self.faults),
                    pending_wrist_frames=len(self.frames[self.wrist]),
                    exposure_difference_gate=False)


class CameraStreamHealth:
    """Admission tests freshness and fresh-frame progress, independent of phase."""
    def __init__(self, serials, minimum_frames=5):
        self.serials = tuple(serials); self.minimum_frames = minimum_frames
        self.seen = {s: deque(maxlen=120) for s in self.serials}
        self.last_key = {}; self.last_received = {}

    def update(self, frames, now_ns):
        for serial, latest in (frames or {}).items():
            if serial not in self.seen: continue
            for frame in latest.get('_batch', [latest]):
                key = _frame_key(frame)
                if key is None or key == self.last_key.get(serial) or not frame.get('jpeg'): continue
                self.last_key[serial] = key
                stamp, _ = frame_time(frame, now_ns)
                if not -20_000_000 <= now_ns-stamp <= 500_000_000: continue
                self.seen[serial].append(now_ns); self.last_received[serial] = now_ns

    def status(self, now_ns):
        counts = {s: sum(now_ns-t <= 1_000_000_000 for t in times) for s,times in self.seen.items()}
        missing = [s for s in self.serials if counts[s] < self.minimum_frames or
                   now_ns-self.last_received.get(s, 0) > 250_000_000]
        return dict(ready=not missing, reasons=missing, recent_frames=counts,
                    policy='continuous_streams', exposure_difference_gate=False)
