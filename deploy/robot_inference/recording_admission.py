"""RECAP camera admission uses host reception, independently of H5 pairing."""
from rebot_b601_teleop.wrist_recording import CameraStreamHealth


ADMISSION_WAIT_NS = 2_000_000_000


class ReceiveCameraHealth(CameraStreamHealth):
    def update(self, frames, now_ns):
        def received(frame):
            # Never mutate the cached frame used by the recorder/policy, nor
            # copy JPEG bytes. Camera exposure clocks may adjust independently.
            return dict(frame, t_image_mono_ns=int(frame.get('host_rx_mono_ns') or 0))
        projected = {}
        for serial, latest in (frames or {}).items():
            frame = received(latest)
            if '_batch' in latest:
                frame['_batch'] = [received(item) for item in latest['_batch']]
            projected[serial] = frame
        super().update(projected, now_ns)


def camera_admission(cameras, specs, health, now_ns):
    expected = [spec for spec in specs if spec]
    reasons = []
    details = {}
    if len(cameras) != len(expected) or not cameras:
        reasons.append('camera_count_mismatch')
    for camera in cameras:
        serial = camera.serial
        process = getattr(camera, '_proc', None)
        faults = []
        try:frame = (camera.get_compressed_frames() or {}).get(serial, {})
        except Exception as error:
            frame = {};faults.append(f'frame_read_failed:{type(error).__name__}')
        received = int(frame.get('host_rx_mono_ns') or 0)
        exposure = int(frame.get('t_image_mono_ns') or 0)
        age = now_ns-received if received > 0 else None
        if process is not None and not process.is_alive():faults.append('camera_process_stopped')
        if not frame.get('jpeg'):faults.append('missing_jpeg')
        if age is None:faults.append('missing_host_receive_time')
        elif not -20_000_000 <= age <= 500_000_000:faults.append('host_receive_not_fresh')
        details[serial] = dict(ready=not faults, reasons=faults,
            receive_age_ms=None if age is None else age/1e6,
            capture_age_ms=None if exposure <= 0 else (now_ns-exposure)/1e6,
            frame_number=frame.get('frame_number'))
        reasons.extend(f'{serial}:{fault}' for fault in faults)
    if len(cameras)>1:
        progress = health.status(now_ns) if health is not None else dict(ready=False, reasons=['no_health_tracker'])
        if not progress['ready']:reasons.append('camera_stream_progress_not_ready')
    else:
        progress = None
    return dict(ready=not reasons, reasons=reasons, cameras=details, progress=progress,
                freshness_clock='host_receive', h5_pairing_changed=False)
