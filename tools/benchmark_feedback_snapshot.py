#!/usr/bin/env python3
"""Measure added wrapper/record snapshot work with fake native replies, no I/O.

Includes a real recorded JPEG payload as immutable bytes; excludes native
request waiting, cameras, physical transport, IK, MIT sends and disk writing.
It cannot identify the six long intervals in the original recording.
"""
import argparse,copy,ctypes as ct,json,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
import h5py,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'))
from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader,_Batch
from rebot_b601_teleop.feedback_record import feedback_snapshot
from rebot_b601_teleop.async_recorder import _snapshot_bytes


class Function:
    def __init__(self,fn):self.fn=fn
    def __call__(self,*a):return self.fn(*a)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('episode',type=Path)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--samples',type=int,default=2000)
    a=ap.parse_args();counter=0
    feature=dict(decoder_sequence=True,common_snapshot_cutoff=True,hardware_sample_timestamp=False,
        capture_offset_relative_to_ffi_start=True,state_size_bytes=36,provenance_size_bytes=16,batch_size_bytes=48)
    def native(ptr,ids,n,timeout,skew,s,m,out):
        nonlocal counter
        start=time.monotonic_ns();counter+=1;b=ct.cast(out,ct.POINTER(_Batch)).contents
        for j in range(n):
            s[j].has_value=1;s[j].pos=-.1;s[j].vel=0;s[j].torq=1.;s[j].t_mos=30;s[j].t_rotor=31
            m[j].update_sequence=counter;m[j].decoded_age_ns=0
        b.status=0;b.count=n;b.requested_mask=(1<<n)-1;b.fresh_mask=(1<<n)-1
        b.capture_offset_ns=time.monotonic_ns()-start;b.elapsed_ns=time.monotonic_ns()-start
        return 0
    lib=NS(motor_abi_capabilities_json=Function(lambda:json.dumps({'features':{'damiao_feedback_batch_v1':feature}}).encode()),
        motor_controller_read_damiao_feedback_v1=Function(native))
    reader=NativeFeedbackReader(_lib=lib);controller=NS(_require_open=lambda:123)
    with h5py.File(a.episode) as f:
        serial=next(iter(f['streams/cameras']));jpeg=f['streams/cameras'][serial]['jpeg'][0].tobytes()
    timings=[];reader_timings=[];complete=0;size=0
    for i in range(a.samples+100):
        start=time.perf_counter_ns();frame=reader.read(controller,list(range(1,8)))
        read_done=time.perf_counter_ns();data=feedback_snapshot(frame)
        sample=dict(obs={'qpos':frame.position,'qvel':frame.velocity,'qtau':frame.torque,'feedback_acquisition':data},
            frames={serial:{'jpeg':jpeg,'frame_number':i}},t_mono_ns=frame.read_end_ns)
        frozen=copy.deepcopy(sample);size=_snapshot_bytes(frozen);end=time.perf_counter_ns()
        if i>=100:timings.append((end-start)/1e6);reader_timings.append((read_done-start)/1e6);complete+=frame.complete
    report=dict(hardware_actions=False,observations_interpolated=False,native_replies='mock, no device or wait',
        samples=a.samples,jpeg_bytes=len(jpeg),snapshot_accounted_bytes=size,
        wrapper_and_metadata_snapshot_ms_p50_p95_p99_max=np.percentile(timings,[50,95,99,100]).tolist(),
        reader_only_ms_p50_p95_p99_max=np.percentile(reader_timings,[50,95,99,100]).tolist(),
        mock_reply_complete_rows=complete,
        scope='Native wrapper + real recorder metadata snapshot/deepcopy/byte accounting; immutable recorded JPEG reused.',
        limitations=['No transport, native waiting, IK, MIT sends, camera acquisition or disk writing is measured.',
            'This does not predict total control timing or explain original long intervals.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
