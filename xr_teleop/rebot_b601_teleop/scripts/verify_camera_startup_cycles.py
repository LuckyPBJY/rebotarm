#!/usr/bin/env python3
"""Camera-only repeated startup acceptance. Never imports robot interfaces."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.camera_process import CameraProcess
from rebot_b601_teleop.camera_startup import verify_camera_streams


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cycles',type=int,default=3)
    ap.add_argument('--seconds',type=float,default=3);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    results=[]
    try:
      for cycle in range(a.cycles):
        cams=[];item={'cycle':cycle+1,'robot_api_used':False};begun=time.monotonic()
        try:
          for spec in C.CAMERAS:
            cam=CameraProcess(serial=spec['serial'],width=spec['width'],height=spec['height'],
                              fps=spec['fps'],rotate=spec.get('rotate',0));cams.append(cam);cam.start()
          item['startup']=verify_camera_streams(cams)
          # Startup frames are outside the measurement interval; reset reader
          # diagnostics after draining them, preserving startup report separately.
          for c in cams:
            c.tick();c.drain_compressed_frames();c._reader.lost=0;c._reader.torn=0
          frames={c.serial:[] for c in cams};started=time.monotonic()
          while time.monotonic()-started<a.seconds:
            for cam in cams:
              cam.tick()
              for serial,current in cam.drain_compressed_frames().items():
                frames[serial].extend((f['frame_number'],f['t_image_mono_ns']) for f in current.get('_batch',[current]))
            time.sleep(.01)
          item['duration_s']=time.monotonic()-started
          item['cameras']={}
          for cam in cams:
            seq=frames[cam.serial];ids=[x[0] for x in seq];times=[x[1] for x in seq]
            assert len(seq)>=a.seconds*cam.fps*.8,(cam.serial,len(seq))
            assert len(set(ids))==len(ids),(cam.serial,'duplicates')
            assert all(b>a for a,b in zip(times,times[1:])),(cam.serial,'nonmonotonic timestamps')
            assert cam._reader.lost==0,(cam.serial,'reader overflow')
            item['cameras'][cam.serial]={'frames':len(seq),'startup_attempts':cam.status.get('startup_attempts'),
                'max_gap_ms':max((b-a)/1e6 for a,b in zip(times,times[1:])),
                'lost':cam._reader.lost,'torn':cam._reader.torn}
          item['passed']=True
        except Exception as e:
          item['passed']=False;item['error']=repr(e);raise
        finally:
          for cam in reversed(cams):cam.stop()
          item['cycle_total_s']=time.monotonic()-begun;results.append(item)
          a.output.write_text(json.dumps(results,indent=2)+'\n')
        print('Cycle accepted:',cycle+1,item['cameras'],flush=True)
        time.sleep(.5)
    finally:print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
