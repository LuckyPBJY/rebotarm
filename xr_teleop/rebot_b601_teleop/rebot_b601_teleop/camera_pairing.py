"""Shared exposure matcher for startup, live monitoring and HDF5 writing. No device I/O."""
from collections import deque
import json
from pathlib import Path
from .diagnostic_io import safe_print as print


def _fno(frame: dict) -> int:
    """读相机帧号，读不到返回 -1。

    ★ 别写成 `int(frame.get("frame_number", -1) or -1)`：帧号 0 是**假值**，
    会被 `or` 吃掉变成 -1 —— 2026-10-07 在自测里踩到，后果是第一帧的 key
    退化成"到达时刻"（1e15 量级），后续所有真帧号都比它小，整场数据被静默丢光。
    """
    try:
        return int(frame.get("frame_number", -1))
    except (TypeError, ValueError):
        return -1


def _frame_key(frame: dict) -> tuple[str, int] | None:
    """去重用的帧标识：优先用相机自己的 frame_number（单调递增、掉帧会跳号）。

    返回 `(种类, 值)`——**两种 key 绝不能混着比大小**（帧号是 0,1,2…，
    到达时刻是 1e15 量级）。拿不到 frame_number（老固件/元数据不可用）时退回
    "帧到达主机时刻"，它同样单调，只是重复帧检测不到（同一帧被连续两拍看到
    时仍会写入两行）。
    """
    fn = _fno(frame)
    if fn >= 0:
        return ("fno", fn)
    host = int(frame.get("host_rx_mono_ns") or 0)
    return ("host", host) if host else None


class ExposurePairingMixin:
    def _pair_event(self, kind, **values):
        audit = getattr(self, '_pair_audit', None)
        if audit is not None:
            audit.emit(kind, **values)

    def _add_paired(self, sample: dict, *, flush: bool = False) -> bool:
        """FIFO exposure pairing; wait for the other stream's future neighbour.

        Frames are consumed once. A missing camera never creates a partial row.
        Arrival timeout bounds latency independently of the exposure tolerance.
        """
        trig = self._trigger_camera or self._pick_trigger(sample["frames"])
        if trig is None:
            return False
        self._trigger_camera = trig
        expected = self._expected_serials or set(sample["frames"])
        expected = expected | set(self._recent_frames) | {trig}
        self._expected_serials = expected
        now = sample["t_mono_ns"]
        for serial, current in sample["frames"].items():
            for fr in current.get("_batch", [current]):
                key = _frame_key(fr)
                if key is None or self._last_frame_no.get(serial) == key:
                    continue
                self._last_frame_no[serial] = key
                self._pair_event('frame', camera=serial, frame_number=fr.get('frame_number'),
                                 exposure_ns=int(fr.get('t_image_mono_ns') or 0),
                                 host_rx_ns=int(fr.get('host_rx_mono_ns') or 0),
                                 processed_ns=now, timestamp_domain=fr.get('timestamp_domain', 'unknown'),
                                 camera_stamp_ms=fr.get('t_stamp_ms'))
                # Strict dual-camera alignment requires an actual camera timestamp.
                # Host arrival minus a latency constant cannot establish exposure sync.
                if self._image_time_ns(fr)[1] != "camera_stamp":
                    self._sync_stat["invalid_timestamp"] = self._sync_stat.get("invalid_timestamp", 0) + 1
                    self._pair_event('reject', reason='invalid_timestamp', camera=serial,
                                     frame_number=fr.get('frame_number'), processed_ns=now)
                    continue
                prior = getattr(self, '_last_pair_exposure', {}).get(serial)
                exposure = self._image_time_ns(fr)[0]
                if getattr(self, '_capture_quality_enabled', False) and prior is not None and exposure <= prior:
                    self._sync_stat['timestamp_regressions'] = self._sync_stat.get('timestamp_regressions', 0) + 1
                    self._pair_event('reject', reason='non_increasing_exposure', camera=serial,
                                     frame_number=fr.get('frame_number'), exposure_ns=exposure,
                                     previous_exposure_ns=prior, processed_ns=now)
                    continue
                if not hasattr(self, '_last_pair_exposure'): self._last_pair_exposure = {}
                self._last_pair_exposure[serial] = exposure
                self._sync_stat.setdefault("received", {}).setdefault(serial, 0)
                self._sync_stat["received"][serial] += 1
                q = self._recent_frames.setdefault(serial, deque())
                if len(q) >= self._pair_hist:
                    lost, _ = q.popleft()
                    self._pair_event('reject', reason='queue_overflow', camera=serial,
                                     frame_number=lost.get('frame_number'), processed_ns=now)
                    self._sync_stat["unpaired"] += 1
                    self._sync_stat["overflow"] = self._sync_stat.get("overflow", 0) + 1
                q.append((fr, now))
        tq = self._recent_frames.get(trig, deque())
        wrote = False
        while tq:
            ref, arrival = tq[0]
            t_ref, kind = self._image_time_ns(ref)
            expired = flush or now - arrival >= 120_000_000
            choices = {}
            nearest = {}
            ready = True
            for serial in sorted(expected - {trig}):
                q = self._recent_frames.get(serial, ())
                # Past exposures outside tolerance can never match this or a later trigger.
                while q and self._image_time_ns(q[0][0])[0] < t_ref - self._pair_tol_ns:
                    old, _ = q.popleft()
                    delta = self._image_time_ns(old)[0]-t_ref
                    nearest[serial] = dict(frame_number=old.get('frame_number'), delta_ns=delta)
                    self._pair_event('reject', reason='secondary_too_early', camera=serial,
                                     frame_number=old.get('frame_number'), delta_ns=delta,
                                     trigger_exposure_ns=t_ref, processed_ns=now)
                    self._sync_stat["unpaired"] += 1
                    self._sync_stat["expired_secondary"] = self._sync_stat.get("expired_secondary", 0) + 1
                valid = [(fr, self._image_time_ns(fr)[0] - t_ref)
                         for fr, _ in q if self._image_time_ns(fr)[0] > 0]
                # Wait until both sides of t_ref are observable, or timeout.
                if not expired and (not valid or max(d for _, d in valid) < 0):
                    ready = False
                    break
                if valid:
                    best, delta = min(valid, key=lambda pair: abs(pair[1]))
                    if serial not in nearest or abs(delta) < abs(nearest[serial]['delta_ns']):
                        nearest[serial] = dict(frame_number=best.get('frame_number'), delta_ns=delta)
                    if abs(delta) <= self._pair_tol_ns:
                        choices[serial] = (best, delta)
            if not ready:
                break
            if t_ref <= 0 or len(choices) != len(expected) - 1:
                if not expired and all(not self._recent_frames.get(s) for s in expected - {trig}):
                    break
                tq.popleft()
                self._pair_event('reject', reason='outside_tolerance' if nearest else 'missing_camera',
                                 camera=trig, frame_number=ref.get('frame_number'),
                                 exposure_ns=t_ref, processed_ns=now, nearest=nearest,
                                 wait_expired=expired)
                self._sync_stat["unpaired"] += 1
                self._sync_stat["trigger_dropped"] = self._sync_stat.get("trigger_dropped", 0) + 1
                continue
            tq.popleft()
            paired = {trig: ref}
            for serial, (best, delta) in choices.items():
                q = self._recent_frames[serial]
                while q and q[0][0] is not best:
                    q.popleft()
                    self._sync_stat["unpaired"] += 1
                q.popleft()
                paired[serial] = best
                self._note_time_source(serial, self._image_time_ns(best)[1])
            self._note_time_source(trig, kind)
            # Pick one real feedback snapshot nearest the middle of the
            # exposures, minimizing worst camera/state skew. No interpolation.
            exposure_times = [self._image_time_ns(fr)[0] for fr in paired.values()]
            state_ref = (min(exposure_times) + max(exposure_times)) // 2
            if self._commit(self._pick_nearest(state_ref), paired, t_sample_ns=t_ref):
                self._pair_event('pair', exposure_ns=t_ref, processed_ns=now,
                                 frames={s: dict(frame_number=f.get('frame_number'),
                                                 exposure_ns=self._image_time_ns(f)[0])
                                         for s, f in paired.items()})
                wrote = True
                self._sync_stat["paired"] += 1
                for _, delta in choices.values():
                    dd = abs(delta) / 1e6
                    self._sync_stat["off_sum"] += dd
                    self._sync_stat["off_sqsum"] += dd * dd
                    self._sync_stat["off_n"] += 1
                    self._sync_stat["off_max"] = max(self._sync_stat["off_max"], dd)
        first_rx = self._sync_stat.setdefault("first_rx_ns", now)
        last_pair = self._prev_sample_ns if getattr(self, "_prev_sample_ns", None) is not None else first_rx
        if not flush and not wrote and now - last_pair > 2_000_000_000 and not getattr(self, "_stall_warned", False):
            self._stall_warned = True
            if not getattr(self, '_quiet_pairing', False):
                print(f"[录制] ⚠️ 超过 2 s 没有满足曝光差 ≤ {self._pair_tol_ns / 1e6:.1f} ms 的双相机帧对；"
                      "配对记录暂停；精简格式不保存未配对图像和状态，不补帧")
        return wrote

    def _sync_summary(self) -> dict:
        st = self._sync_stat
        n = max(st["off_n"], 1)
        mean = st["off_sum"] / n
        var = max(st["off_sqsum"] / n - mean * mean, 0.0)
        total = st.get("received", {}).get(self._trigger_camera, 0)
        result = {"pair_tol_ms": self._pair_tol_ns / 1e6,
                "paired_rows": st["paired"], "unpaired_frames": st["unpaired"],
                "received_frames": st.get("received", {}),
                "trigger_dropped": st.get("trigger_dropped", 0),
                "queue_overflows": st.get("overflow", 0),
                "invalid_timestamp_frames": st.get("invalid_timestamp", 0),
                "expired_secondary_frames": st.get("expired_secondary", 0),
                "pending_frames": {serial: len(q) for serial, q in self._recent_frames.items()},
                "pair_rate": st["paired"] / total if total else 0.0,
                "offset_ms_mean": mean, "offset_ms_std": var ** 0.5,
                "offset_ms_max": st["off_max"]}
        if getattr(self, '_capture_quality_enabled', False):
            result['timestamp_regressions'] = st.get('timestamp_regressions', 0)
        return result


PAIR_WINDOW_S = 3.0
PAIR_MIN_RATE = .95
PAIR_MAX_GAP_S = .100
PAIR_BOUNDARY_S = .150


def episode_quality(coverage, sync, rows, requested_fps=0.):
    """Whole-episode check, including gaps at B-start and B-save."""
    reasons = []
    if not rows: reasons.append('no_paired_rows')
    if sync['pair_rate'] < PAIR_MIN_RATE: reasons.append('low_pair_rate')
    if coverage['max_row_gap_ms'] > PAIR_MAX_GAP_S * 1000:
        reasons.append('internal_gap')
    for field in ('first_frame_delay_s', 'last_frame_to_end_s'):
        if coverage[field] is None or coverage[field] > PAIR_BOUNDARY_S:
            reasons.append(field)
    if (requested_fps > 0 and coverage['record_duration_s'] >= .5 and
            coverage['retained_rows_per_wall_second'] < requested_fps * .9):
        reasons.append('low_retained_rate')
    if sync['invalid_timestamp_frames']: reasons.append('invalid_timestamp')
    if sync.get('timestamp_regressions'): reasons.append('non_increasing_exposure')
    if sync['queue_overflows']: reasons.append('queue_overflow')
    return dict(complete=not reasons, reasons=reasons, rows=rows,
                coverage=coverage, pairing=sync,
                limits=dict(pair_tolerance_ms=sync['pair_tol_ms'], min_pair_rate=PAIR_MIN_RATE,
                            max_gap_ms=PAIR_MAX_GAP_S*1000, max_boundary_ms=PAIR_BOUNDARY_S*1000,
                            requested_fps=requested_fps))


class PairAudit:
    """Buffered metadata-only log. Used before enable or inside the writer process."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('x', buffering=32768)
        self.last_flush_ns = 0

    def emit(self, kind, **values):
        self.file.write(json.dumps(dict(kind=kind, **values), ensure_ascii=False)+'\n')
        now = values.get('processed_ns', 0)
        if now-self.last_flush_ns >= 1_000_000_000:
            self.file.flush(); self.last_flush_ns = now

    def finish(self, summary):
        self.file.flush(); self.file.close()
        path = self.path.with_suffix('.json')
        pending = path.with_suffix('.json.tmp')
        pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
        pending.replace(path)


class PairingHealth(ExposurePairingMixin):
    """Bounded rolling probe of the exact production matcher; no device or disk I/O."""
    def __init__(self, serials, trigger=None, tolerance_ns=15_000_000, fps=30., audit=None):
        self._expected_serials = set(serials)
        self._capture_quality_enabled = True
        self._trigger_camera = trigger or sorted(self._expected_serials)[0]
        self._recent_frames = {}; self._last_frame_no = {}; self._last_pair_exposure = {}
        self._pair_hist = 32; self._pair_tol_ns = int(tolerance_ns)
        self._sync_stat = dict(paired=0, unpaired=0, off_sum=0., off_sqsum=0., off_n=0, off_max=0.)
        self._prev_sample_ns = None; self._quiet_pairing = True
        self._pair_audit = audit
        self.received = {serial: deque() for serial in serials}
        self.paired = deque(); self.faults = deque(); self.started_ns = None; self.fps = float(fps)

    def _image_time_ns(self, frame):
        capture = int(frame.get('t_image_mono_ns') or 0)
        return capture, 'camera_stamp' if capture > 0 else 'none'

    def _note_time_source(self, *args): pass

    def _pick_nearest(self, t): return t

    def _commit(self, state, frames, *, t_sample_ns):
        self._prev_sample_ns = t_sample_ns
        self.paired.append(t_sample_ns)
        return True

    def _pair_event(self, kind, **values):
        super()._pair_event(kind, **values)
        if kind == 'frame' and values['camera'] in self.received:
            self.received[values['camera']].append(values['exposure_ns'])
        elif kind == 'reject' and values['reason'] in (
                'invalid_timestamp', 'non_increasing_exposure', 'queue_overflow'):
            self.faults.append((values['processed_ns'], values['reason']))

    def update(self, frames, now_ns):
        if self.started_ns is None: self.started_ns = now_ns
        # Retain only metadata: monitoring never holds image payloads or state arrays.
        light = {}
        for serial, latest in (frames or {}).items():
            batch = [{k: v for k, v in f.items() if k not in ('jpeg', '_batch')}
                     for f in latest.get('_batch', [latest])]
            if batch: light[serial] = dict(batch[-1], _batch=batch)
        self._add_paired(dict(t_mono_ns=now_ns, frames=light))
        oldest = now_ns-int((PAIR_WINDOW_S+1)*1e9)
        for entries in [self.paired, *self.received.values()]:
            while entries and entries[0] < oldest: entries.popleft()
        while self.faults and self.faults[0][0] < oldest: self.faults.popleft()

    def status(self, now_ns):
        # Allow the matching FIFO's 120ms wait and transport to settle before scoring.
        end = now_ns-int(PAIR_BOUNDARY_S*1e9)
        start = end-int(PAIR_WINDOW_S*1e9)
        rows = [t for t in self.paired if start <= t <= end]
        counts = {s: sum(start <= t <= end for t in times) for s, times in self.received.items()}
        gaps = [b-a for a,b in zip([start]+rows, rows+[end])]
        pair_rate = len(rows)/max(1, counts[self._trigger_camera])
        reasons = []
        if self.started_ns is None or start < self.started_ns: reasons.append('warming_up')
        if any(n < self.fps*PAIR_WINDOW_S*.9 for n in counts.values()): reasons.append('low_camera_rate')
        if pair_rate < PAIR_MIN_RATE: reasons.append('low_pair_rate')
        if max(gaps, default=end-start) > PAIR_MAX_GAP_S*1e9: reasons.append('pairing_gap')
        if any(start <= t <= now_ns for t, _ in self.faults): reasons.append('timestamp_or_queue_fault')
        if self._prev_sample_ns is None or now_ns-self._prev_sample_ns > PAIR_BOUNDARY_S*1e9:
            reasons.append('no_recent_pair')
        return dict(ready=not reasons, reasons=reasons, window_s=PAIR_WINDOW_S,
                    rows=len(rows), received=counts, pair_rate=pair_rate,
                    max_gap_ms=max(gaps, default=end-start)/1e6,
                    pair_tolerance_ms=self._pair_tol_ns/1e6)

