#!/usr/bin/env python3
"""Independent RGB observer; no motor imports or motor commands."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,pyrealsense2 as rs
ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
p=rs.pipeline();c=rs.config();c.enable_device('233722070853');c.enable_stream(rs.stream.color,1280,720,rs.format.bgr8,30)
try:
 p.start(c);last=0.
 while not (a.output/'STOP_CAMERA').exists():
  f=p.wait_for_frames(1500).get_color_frame()
  if time.monotonic()-last<.2:continue
  img=np.asanyarray(f.get_data());ok,b=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])
  if not ok:raise RuntimeError('JPEG failure')
  tmp=a.output/'latest.writing';tmp.write_bytes(b.tobytes());tmp.replace(a.output/'latest.jpg')
  tmp=a.output/'camera.writing';tmp.write_text(json.dumps({'host_mono_ns':time.monotonic_ns(),'frame_number':f.get_frame_number(),'serial':'233722070853'}));tmp.replace(a.output/'camera.json');last=time.monotonic()
finally:
 try:p.stop()
 except Exception:pass
