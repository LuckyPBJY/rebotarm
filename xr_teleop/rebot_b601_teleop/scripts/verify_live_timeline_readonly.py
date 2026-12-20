#!/usr/bin/env python3
"""Observe existing SHM and telemetry via read-only mappings. No motor/camera API.
Writes a disposable diagnostic archive, validates counts, emits a JSON report.
Never changes the running recorder or its hardware state.
"""
import argparse,csv,io,json,mmap,struct,sys,tempfile,time
from pathlib import Path
import h5py,numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.global_timeline import GlobalTimeline
from rebot_b601_teleop.recorder import _ArrayWriter,_frame_key,EpisodeRecorder
from rebot_b601_teleop.shm_frames import RingReader,HDR_FMT,MAGIC,VERSION
from rebot_b601_teleop import config as C


def attach(path):
    with open(path,'rb') as f:m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    h=struct.unpack_from(HDR_FMT,m)
    if h[0]!=MAGIC or h[1]!=VERSION:raise ValueError('SHM header mismatch')
    r=RingReader.__new__(RingReader);r.buf=m;r.serial=path.name;r.n_slots=int(h[2]);r.slot_size=int(h[3]);r.payload=r.slot_size-64
    r.consumed=int(h[5]);r.lost=r.torn=r.resets=0;r._view=np.frombuffer(m,dtype=np.uint8)
    return r,m


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pid',type=int,required=True)
    ap.add_argument('--telemetry',type=Path,required=True);ap.add_argument('--seconds',type=float,default=30)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    paths=sorted(Path('/dev/shm').glob(f'rbm_cam_{args.pid}_*'))
    if len(paths)!=2:raise RuntimeError(f'Expected two live SHM segments, found {paths}')
    readers=[attach(p) for p in paths];names={};received={};updates=[];states=0;latest=None
    helper=EpisodeRecorder.__new__(EpisodeRecorder);helper._capture_latency_s=C.CAMERA_CAPTURE_LATENCY_S
    try:
      with tempfile.TemporaryDirectory(prefix='timeline_readonly_') as tmp, args.telemetry.open() as source:
        source.readline();cols=source.readline().strip().split(',');source.seek(0,2)
        path=Path(tmp)/'diagnostic.tmp'
        with h5py.File(path,'w') as f:
          f.attrs['start_mono_ns']=time.monotonic_ns();f.attrs['diagnostic_only']=True
          arc=GlobalTimeline(f,_ArrayWriter,_frame_key,helper._image_time_ns)
          start=time.monotonic();last_update=start
          while time.monotonic()-start<args.seconds:
            frames={}
            for r,_ in readers:
              batch=[]
              while True:
                fr=r.poll()
                if fr is None:break
                if r.serial not in names:
                  with Image.open(io.BytesIO(fr['jpeg'])) as im:size=im.size
                  names[r.serial]={ (1280,720):'233722070853',(848,480):'412622270826'}[size]
                serial=names[r.serial];received[serial]=received.get(serial,0)+1;batch.append(fr)
              if batch:frames[serial]={**batch[-1],'_batch':batch}
            samples=[]
            while True:
              at=source.tell();line=source.readline()
              if not line.endswith('\n'):source.seek(at);break
              row=dict(zip(cols,line.strip().split(',')))
              if len(row)!=len(cols):continue
              x={k:float(v) for k,v in row.items()};t=int(row['t_mono_ns'])
              sample=dict(t_mono_ns=t,t_state_mono_ns=t,state_read_start_ns=0,
                          state_time_source='existing_control_telemetry_tick_not_hardware_sample',dt_ctrl=x['dt'],
                          obs=dict(qpos=np.r_[[x[f'qm{i}'] for i in range(1,7)],C.gripper_motor_rad_to_travel(x['g_meas'])],
                                   qvel=np.r_[[x[f'qvel{i}'] for i in range(1,7)],np.nan],
                                   qtau=np.r_[[x[f'taum{i}'] for i in range(1,7)],x['g_tau']]),
                          action={},cmd={},target={},flags={'clutch_active':bool(x['following'])},frames={})
              samples.append(sample)
            if samples:
              for sample in samples:
                begun=time.perf_counter();arc.add(sample);updates.append(time.perf_counter()-begun);states+=1
              latest=samples[-1]
            if frames and latest is not None:
              begun=time.perf_counter();arc.add({**latest,'frames':frames});updates.append(time.perf_counter()-begun)
            elif frames:raise RuntimeError('Camera frames arrived before any telemetry; rerun after recorder is active')
            if time.monotonic()-last_update>10:
              print('Read-only timeline audit:',states,received,flush=True);last_update=time.monotonic()
            time.sleep(.005)
          result=arc.finalize();f.flush()
          assert result['state_snapshots']==states
          assert result['camera_frames']==received
          assert len(f['timeline/t_mono_ns'])==states+sum(received.values())
          assert np.all(np.diff(f['timeline/t_mono_ns'][:])>=0)
          result.update(duration_s=time.monotonic()-start,reader_stats=[r.stats() for r,_ in readers],
                        update_ms_p50_p95_max=np.percentile(updates,[50,95,100]).__mul__(1000).tolist(),
                        motor_api_used=False,camera_device_api_used=False,running_program_modified=False,
                        archive_disposed_after_validation=True,
                        provenance='Camera SHM read-only + existing telemetry. State timestamps are control telemetry ticks; not original hardware feedback boundaries.')
          assert all(r.lost==0 for r,_ in readers),result
          args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    finally:
      for r,m in readers:r._view=None;m.close()


if __name__=='__main__':main()
