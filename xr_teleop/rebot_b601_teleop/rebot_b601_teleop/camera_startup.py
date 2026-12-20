"""Startup acceptance based on actual received frames, without robot access."""
import time


def verify_camera_streams(cameras, timeout_s=10., minimum_frames=5, stable_s=.5,
                          diagnostic_path=None):
    if not cameras:
        raise RuntimeError('没有配置成功的相机，禁止进入采集就绪状态')
    from .camera_pairing import PairAudit
    from .wrist_recording import CameraStreamHealth
    audit = PairAudit(diagnostic_path) if diagnostic_path and len(cameras)>1 else None
    probe = CameraStreamHealth([c.serial for c in cameras], minimum_frames=minimum_frames)
    seen={c.serial:set() for c in cameras};last={};started=time.monotonic()
    try:
        return _verify(cameras, timeout_s, minimum_frames, stable_s, seen, last, started, probe, audit)
    finally:
        if audit is not None:
            audit.finish(probe.status(time.monotonic_ns()))


def _verify(cameras, timeout_s, minimum_frames, stable_s, seen, last, started, probe, audit):
    from .wrist_recording import frame_time
    while time.monotonic()-started < timeout_s:
        incoming = {}
        for cam in cameras:
            tick=getattr(cam,'tick',None)
            if tick:tick()
            if getattr(cam,'status',{}).get('child_state')=='failed':
                raise RuntimeError(f'相机 {cam.serial} 已失败')
            drain=getattr(cam,'drain_compressed_frames',cam.get_compressed_frames)
            frames=drain() or {}
            incoming.update(frames)
            for serial,current in frames.items():
                if serial not in seen:continue
                for fr in current.get('_batch',[current]):
                    capture,source=frame_time(fr,time.monotonic_ns())
                    age=time.monotonic_ns()-capture
                    if not fr.get('jpeg') or capture<=0 or not -20_000_000<=age<=250_000_000:
                        continue
                    key=(int(fr.get('frame_number',-1)),capture)
                    if audit is not None and key not in seen[serial]:
                        audit.emit('frame', camera=serial, frame_number=key[0],
                                   frame_time_ns=capture,time_source=source,
                                   processed_ns=time.monotonic_ns())
                    seen[serial].add(key)
                    last[serial]=capture
        now=time.monotonic_ns()
        if probe is not None: probe.update(incoming, now)
        if (time.monotonic()-started>=stable_s and
                all(len(seen[c.serial])>=minimum_frames and
                    now-last.get(c.serial,0)<=250_000_000 for c in cameras) and
                (probe is None or probe.status(now)['ready'])):
            result = {s:{'verified_frames':len(keys),'latest_exposure_ns':last[s]}
                      for s,keys in seen.items()}
            result['streams'] = probe.status(now)
            return result
        time.sleep(.01)
    missing={s:len(keys) for s,keys in seen.items()}
    quality = probe.status(time.monotonic_ns()) if probe is not None else None
    raise RuntimeError(f'相机连续出帧验收失败：{missing}；状态={quality}；禁止开始采集')
