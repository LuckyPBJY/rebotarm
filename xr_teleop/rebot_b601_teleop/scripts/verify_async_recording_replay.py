#!/usr/bin/env python3
"""Paced replay of captured raw streams into the writer; no device imports."""
import argparse,json,tempfile,time
from pathlib import Path
import h5py,numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.async_recorder import AsyncEpisodeRecorder


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path)
    ap.add_argument('--seconds',type=float,default=10);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    samples=[];expected={}
    with h5py.File(a.source,'r') as f:
        st=f['streams/state'];origin=int(st['t_record_mono_ns'][0]);n=int(np.searchsorted(st['t_record_mono_ns'][:],origin+a.seconds*1e9))
        groups={name:{k:v[:] for k,v in st[name].items()} for name in ('obs','action','cmd','flags','target')}
        cameras={}
        for serial,g in f['streams/cameras'].items():
            times=g['host_rx_mono_ns'][:];limit=int(np.searchsorted(times,origin+a.seconds*1e9))
            cameras[serial]=[dict(jpeg=bytes(g['jpeg'][i]),frame_number=int(g['frame_number'][i]),
                t_image_mono_ns=int(g['t_capture_mono_ns'][i]),host_rx_mono_ns=int(times[i]),
                t_stamp_ms=float(g['t_stamp_ms'][i]),timestamp_domain=str(g['timestamp_domain'].asstr()[i])) for i in range(limit)]
            expected[serial]=limit
        cursors={s:0 for s in cameras}
        for i in range(n):
            record=int(st['t_record_mono_ns'][i]);frames={}
            for serial,seq in cameras.items():
                batch=[]
                while cursors[serial]<len(seq) and seq[cursors[serial]]['host_rx_mono_ns']<=record:
                    batch.append(seq[cursors[serial]]);cursors[serial]+=1
                if batch:frames[serial]={**batch[-1],'_batch':batch}
            sample=dict(t_mono_ns=record,dt=float(st['dt'][i]),
                        t_state_mono_ns=int(st['t_mono_ns'][i]),t_state_read_start_mono_ns=int(st['t_read_start_mono_ns'][i]),frames=frames)
            for name,fields in groups.items():sample[name]={k:v[i] for k,v in fields.items()}
            samples.append(sample)
        expected=cursors  # Frames arriving after the final replayed tick are not submitted.
    with tempfile.TemporaryDirectory(prefix='async_recording_replay_') as tmp:
        r=AsyncEpisodeRecorder(tmp,simulated=True,camera_expected=True,camera_trigger=next(iter(cameras)),camera_info=[{'serial':s} for s in cameras])
        r.start_episode('offline replay only');started=time.monotonic();durations=[];accepted=0
        try:
            for sample in samples:
                target=started+(sample['t_mono_ns']-origin)/1e9
                remaining=target-time.monotonic()
                if remaining>0:time.sleep(remaining)
                begun=time.perf_counter();ok=r.add(**sample);durations.append(time.perf_counter()-begun)
                if not ok:raise RuntimeError(r.error)
                accepted+=1
            r.end_episode(success=True)
        finally:r.close()
        if r.error:raise RuntimeError(r.error)
        with h5py.File(next(r.out_dir.glob('*.h5'))) as f:
            actual={s:len(g['jpeg']) for s,g in f['streams/cameras'].items()}
            assert actual==expected,(actual,expected)
            assert len(f['streams/state/t_mono_ns'])==accepted
            result=dict(source=str(a.source),replayed_states=accepted,expected_camera_frames=expected,
                        actual_camera_frames=actual,submit_ms_p50_p95_max=(np.percentile(durations,[50,95,100])*1000).tolist(),
                        max_pending_samples=r.max_observed_samples,max_pending_bytes=r.max_observed_bytes,
                        writer_stats=json.loads(f.attrs['async_writer_stats']),real_devices_used=False,
                        note='Paced replay with original captured payloads; temporary diagnostic archive removed. Not full live teleop validation.')
        a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
