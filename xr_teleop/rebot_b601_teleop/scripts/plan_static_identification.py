#!/usr/bin/env python3
"""Offline auto-identification path preview. No robot/camera interfaces.
Checks joint limits and nonadjacent self collisions; external obstacles are NOT
represented. A successful report alone is not authorization to move hardware.
"""
import argparse,csv,hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
from collections import deque
import numpy as np,pinocchio as pin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C


def build_geometry():
    p=Path(C.DEFAULT_URDF_PATH).resolve();root=ET.parse(p).getroot()
    for mesh in root.iter('mesh'):
        path=Path(mesh.get('filename'))
        if not path.is_absolute():mesh.set('filename',str((p.parent/path).resolve()))
    m=pin.buildModelFromUrdf(str(p));g=pin.buildGeomFromUrdfString(m,ET.tostring(root,encoding='unicode'),pin.GeometryType.COLLISION)
    g.addAllCollisionPairs()
    for pair in list(g.collisionPairs):
        a=g.geometryObjects[pair.first].parentJoint;b=g.geometryObjects[pair.second].parentJoint
        if a==b or m.parents[a]==b or m.parents[b]==a:g.removeCollisionPair(pair)
    return m,g


def inspect_path(points,model,geometry,gripper=.05):
    data=model.createData();gd=geometry.createData();issues=[];checked=0;minimum_z=float('inf');fid=model.getFrameId('gripper_tcp')
    for segment,(a,b) in enumerate(zip(points[:-1],points[1:])):
        n=max(2,int(np.ceil(np.max(abs(b-a))/np.radians(.5)))+1)
        for k in range(n):
            q=a+(b-a)*k/(n-1);checked+=1
            if np.any(q<C.ARM_LOWER) or np.any(q>C.ARM_UPPER):issues.append(dict(segment=segment,sample=k,kind='joint_limit'))
            full=np.r_[q,gripper,-gripper];pin.computeCollisions(model,data,geometry,gd,full,False)
            for pair,result in zip(geometry.collisionPairs,gd.collisionResults):
                if result.isCollision():issues.append(dict(segment=segment,sample=k,kind='self_collision',pair=[geometry.geometryObjects[pair.first].name,geometry.geometryObjects[pair.second].name]))
            pin.framesForwardKinematics(model,data,full);minimum_z=min(minimum_z,float(data.oMf[fid].translation[2]))
    return dict(checked_samples=checked,issues=issues,minimum_tcp_z_m=minimum_z,
                scope='joint limits and nonadjacent self collisions only; no table/human/external obstacle verification')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--proposal',type=Path,required=True)
    ap.add_argument('--telemetry',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    plan=json.loads(a.proposal.read_text());poses=[np.array(p['q_rad']) for p in plan['candidate_poses']]
    # Preview both arrival directions as a small local shoulder perturbation.
    route=[]
    for q in poses:
        for direction in [-1,1]:
            approach=q.copy();approach[1]+=direction*np.radians(3)
            route.extend([approach,q.copy()])
    with a.telemetry.open() as f:
        next(f);last=deque(csv.DictReader(f),maxlen=1)[0]
    actual=np.array([float(last[f'qm{i}']) for i in range(1,7)])
    m,g=build_geometry();core=inspect_path(route,m,g);entry=inspect_path([actual,route[0]],m,g)
    report=dict(hardware_accessed=False,urdf_sha256=hashlib.sha256(Path(C.DEFAULT_URDF_PATH).read_bytes()).hexdigest(),
                route_q_rad=[q.tolist() for q in route],route_q_deg=[np.degrees(q).tolist() for q in route],
                sample_points=12,core_path=core,entry_path=entry,
                telemetry_start_pose_rad=actual.tolist(),telemetry_host_time_ns=int(last['t_mono_ns']),
                minimum_nominal_duration_s=sum(float(np.max(abs(b-a)))/.05*1.875 for a,b in zip(route[:-1],route[1:]))+12*5,
                ready_for_automatic_motion=False,
                remaining_requirements=['Fresh live start pose and external clearance verification','Validated hold-preserving abort and exclusive-control sampler','Previously visited endpoint poses alone do not certify intervening path'])
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['core_path','entry_path','route_q_rad','route_q_deg']},indent=2))
    print('Core issues:',len(core['issues']),'Entry issues:',len(entry['issues']))


if __name__=='__main__':main()
