#!/usr/bin/env python3
"""Camera-only timing diagnosis; never imports or enables robot control."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration',type=float,default=60.)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'logs')
    args=parser.parse_args()
    if args.duration<=0:parser.error('duration must be positive')
    # Imports occur after argument parsing; --help does not load a camera SDK.
    from rebot_b601_teleop import config
    from rebot_b601_teleop.camera_process import CameraProcess
    from rebot_b601_teleop.camera_pairing import PairAudit
    from rebot_b601_teleop.wrist_recording import WristFrameQueue,CameraStreamHealth
    from rebot_b601_teleop.image_layout import camera_names
    from analyze_pairing_diagnostics import analyze
    specs=[c for c in config.CAMERAS if c]
    if len(specs)!=2:parser.error('requires two configured cameras')
    path=args.output_dir/f"camera_pairing_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    cameras=[];audit=PairAudit(path)
    roles={role:serial for serial,role in camera_names(specs).items()}
    probe=CameraStreamHealth([c['serial'] for c in specs])
    sampler=WristFrameQueue(roles['base_camera'],roles['wrist_camera'],event=audit.emit)
    try:
        for spec in specs:
            cam=CameraProcess(serial=spec['serial'],width=spec['width'],height=spec['height'],
                              fps=spec['fps'],rotate=int(spec.get('rotate',0)))
            cameras.append(cam);cam.start()
        started=time.monotonic();last_report=started
        while time.monotonic()-started<args.duration:
            frames={}
            for cam in cameras:
                cam.tick();frames.update(cam.drain_compressed_frames())
            now=time.monotonic_ns()
            probe.update(frames,now)
            sampler.ingest(frames,now);sampler.drain(now,lambda stamp,images:True)
            if time.monotonic()-last_report>=2:
                print(json.dumps(probe.status(time.monotonic_ns()),ensure_ascii=False),flush=True)
                last_report=time.monotonic()
            time.sleep(.01)
    finally:
        sampler.drain(time.monotonic_ns(),lambda stamp,images:True,flush=True)
        audit.finish(dict(health=probe.status(time.monotonic_ns()),sampling=sampler.summary(),robot_accessed=False,
                          note='A diagnostic run, not a saved training episode.'))
        for cam in reversed(cameras):cam.stop()
    report=analyze(path);report['robot_accessed']=False
    path.with_suffix('.analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
