#!/usr/bin/env python3
"""Offline paired scheduling stress: recorded IK in a thread versus a process.

No robot, camera or XR client is constructed. IK is deliberately unpaced to
expose shared-interpreter scheduling interference, not reproduce live cadence.
"""
import argparse,json,multiprocessing as mp,threading,time,sys
from pathlib import Path
import h5py,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def worker(folder,duration,ready,start,done,result):
    from audit_pose_error_ik import build
    import meshcat.transformations as tf
    r,solver,task,idx=build(.001,scaled_manipulability=.05)
    b=np.load(folder/'analysis_arrays.npz');report=json.loads((folder/'report.json').read_text())
    with h5py.File(report['episode']) as f:quat=f['streams/state/target/ee_quat'][:]
    samples=np.flatnonzero(b['following']);samples=samples[::3];cost=[];failures=0;count=0
    ready.set();start.wait();end=time.monotonic()+duration
    try:
        while time.monotonic()<end:
            i=int(samples[count%len(samples)]);r.state.q[idx]=b['target'][max(0,i-1)];r.state.qd[:]=0.;r.state.qdd[:]=0.;r.update_kinematics()
            target=tf.quaternion_matrix(quat[i]);target[:3,3]=b['goal'][i];task.T_world_frame=target
            t0=time.perf_counter_ns()
            try:solver.solve(True)
            except RuntimeError:failures+=1
            cost.append((time.perf_counter_ns()-t0)/1e6);count+=1
        result.put(dict(ik_samples=count,ik_failure_count=failures,ik_runtime_ms_p50_p95_p99_max=np.percentile(cost,[50,95,99,100]).tolist()))
    finally:done.set()


def trial(folder,duration,mode):
    ctx=mp.get_context('spawn');ready=ctx.Event();start=ctx.Event();done=ctx.Event();result=ctx.Queue();job=None
    if mode!='idle':
        ctor=threading.Thread if mode=='thread' else ctx.Process
        job=ctor(target=worker,args=(folder,duration,ready,start,done,result),daemon=True);job.start()
        if not ready.wait(30.):raise RuntimeError('Offline IK worker failed to initialize')
    else:ready.set()
    period=.02;deadline=time.monotonic();end=deadline+duration;intervals=[];lateness=[];last=None;start.set()
    while time.monotonic()<end:
        now=time.monotonic()
        if deadline>now:time.sleep(deadline-now)
        now=time.monotonic()
        if last is not None:intervals.append((now-last)*1000)
        lateness.append(max(0.,now-deadline)*1000);last=now;deadline+=period
        if now-deadline>2*period:deadline=now
    detail={}
    if job is not None:
        job.join(5.)
        if job.is_alive():raise RuntimeError('Offline IK worker did not stop')
        detail=result.get(timeout=2.)
    return dict(mode=mode,control_intervals=len(intervals),control_interval_ms_p50_p95_p99_max=np.percentile(intervals,[50,95,99,100]).tolist(),
        control_intervals_over30ms=sum(x>30 for x in intervals),control_intervals_over40ms=sum(x>40 for x in intervals),
        deadline_lateness_ms_max=max(lateness),**detail)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dir',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--duration-s',type=float,default=4.);ap.add_argument('--repeats',type=int,default=2)
    a=ap.parse_args();rows=[]
    for repeat in range(a.repeats):
        for mode in ('idle','thread','process'):
            row=dict(repeat=repeat,**trial(a.analysis_dir,a.duration_s,mode));rows.append(row);print(json.dumps(row),flush=True)
    report=dict(hardware_started=False,results=rows,limitations=['Deliberately unpaced recorded IK CPU stress, not live50Hz IK or a hard-real-time proof.',
        'Same machine background load; repeated paired modes help distinguish interpreter interference, not all OS scheduling causes.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
