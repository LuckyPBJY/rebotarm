#!/usr/bin/env python3
"""Camera-only production acquisition/pairing check. Never imports robot control."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config
from rebot_b601_teleop.camera_process import CameraProcess
from selftest_camera_pairing import recorder


def main():
    cams = []
    r = recorder(round(config.CAMERA_SYNC_TOL_S * 1e9))
    r._trigger_camera = '233722070853'
    r._expected_serials = {'233722070853', '412622270826'}
    rows = []
    def commit(state, frames, *, t_sample_ns):
        rows.append({s: (f['frame_number'], f['t_image_mono_ns']) for s, f in frames.items()})
        return True
    r._commit = commit
    try:
        for serial, w, h, rotate in [('233722070853', 1280, 720, 0), ('412622270826', 848, 480, 180)]:
            c = CameraProcess(serial=serial, width=w, height=h, fps=30, rotate=rotate)
            cams.append(c)
            c.start()
        assert len({c.shm_name for c in cams}) == 2
        start = time.monotonic()
        stalled = False
        while time.monotonic() - start < 15:
            frames = {}
            for c in cams:
                c.tick()
                frames.update(c.drain_compressed_frames())
            r._add_paired(dict(t_mono_ns=time.monotonic_ns(), frames=frames))
            if not stalled and time.monotonic() - start > 5:
                time.sleep(.2)  # recover a real six-frame backlog
                stalled = True
            time.sleep(.01)
        r._add_paired(dict(t_mono_ns=time.monotonic_ns(), frames={}), flush=True)
        result = r._sync_summary()
        result['camera_status'] = {c.serial: dict(c.status) for c in cams}
        result['paired_fps_over_exposure_span'] = (len(rows)-1) / ((rows[-1][r._trigger_camera][1]-rows[0][r._trigger_camera][1])/1e9) if len(rows)>1 else 0
        result['measurement_duration_s'] = time.monotonic() - start
        result['paired_rows_per_wall_second'] = len(rows) / result['measurement_duration_s']
        for serial in r._expected_serials:
            fn = [row[serial][0] for row in rows]
            assert len(fn) == len(set(fn)), 'duplicate frame'
        result['robot_enabled'] = False
        target = Path(__file__).resolve().parents[1] / 'logs/camera_pipeline_validation.json'
        target.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        if not result['paired_rows']:
            print('WARNING: no exposure pair meets strict tolerance; recording would contain zero paired rows.')
        assert result['offset_ms_max'] <= config.CAMERA_SYNC_TOL_S * 1000
        assert not result['queue_overflows']
    finally:
        for c in reversed(cams):
            c.stop()


if __name__ == '__main__':
    main()
