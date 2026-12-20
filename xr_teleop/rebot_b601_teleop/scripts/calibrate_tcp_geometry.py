#!/usr/bin/env python3
"""Calibrate a TCP from existing undeformed jaw mesh geometry.
This is model geometry, not a measured physical pivot/contact calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config
from render_stl import load_stl
from render_urdf import link_visuals,rpy_to_mat


def measure(urdf: Path, band_mm=1.):
    if not np.isfinite(band_mm) or band_mm<=0:
        raise ValueError('band_mm must be positive')
    root=ET.parse(urdf).getroot();sides={};fingerprints={}
    for side in ['left','right']:
        link=f'finger_{side}_link'
        joint=next(j for j in root.findall('joint') if j.find('child').get('link')==link)
        if joint.find('parent').get('link')!='end_link':
            raise ValueError('Expected direct jaw joints under end_link')
        o=joint.find('origin');jxyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ');jrpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ')
        body=[v for v in link_visuals(urdf,link) if v[0]==f'finger_{side}_body']
        if len(body)!=1:raise ValueError('Expected one named finger body mesh per jaw')
        _,fn,xyz,rpy,scale=body[0];path=(urdf.parent/fn).resolve()
        pts=(load_stl(path)*scale)@rpy_to_mat(rpy).T+xyz
        pts=pts.reshape(-1,3)@rpy_to_mat(jrpy).T+jxyz
        tip=pts[pts[:,0]>=pts[:,0].max()-band_mm*1e-3]
        lo,hi=tip.min(axis=0),tip.max(axis=0)
        sides[side]=dict(tip_band_min_m=lo.tolist(),tip_band_max_m=hi.tolist(),
                         tip_center_m=[float(pts[:,0].max()),float((lo[1]+hi[1])/2),float((lo[2]+hi[2])/2)])
        fingerprints[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    center=np.mean([v['tip_center_m'] for v in sides.values()],axis=0)
    return center,sides,fingerprints


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path(config.DEFAULT_URDF_PATH))
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--in-place',action='store_true',help='Explicitly permit updating the source URDF itself.')
    args=ap.parse_args()
    if args.source.resolve()==args.output.resolve() and not args.in_place:
        raise ValueError('Use --in-place to update the source URDF')
    source_sha=hashlib.sha256(args.source.read_bytes()).hexdigest()
    center,sides,meshes=measure(args.source)
    tcp=np.round(center,6)
    text=args.source.read_text(encoding='utf-8-sig')
    old=ET.fromstring(text).find("joint[@name='gripper_tcp_joint']/origin")
    prior=np.fromstring(old.get('xyz'),sep=' ')
    pattern=r'(<joint name="gripper_tcp_joint" type="fixed">\s*<origin xyz=")[^"]+(" rpy=")[^"]+("\s*/>)'
    text,n=re.subn(pattern,lambda m:m[1]+' '.join(f'{v:.6f}' for v in tcp)+m[2]+'0 0 0'+m[3],text)
    if n!=1:raise ValueError('TCP joint must occur once')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text)
    report=dict(kind='undeformed URDF mesh geometry calibration',physical_measurement_validated=False,
                source=str(args.source.resolve()),source_sha256=source_sha,
                output=str(args.output.resolve()),output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                frame='gripper_tcp',parent_frame='end_link',jaw_coordinate=0.,tip_band_mm=1.,
                definition='Mean of left/right distal tip centers along end_link +X; mid-height of each 1mm tip band; orientation inherited from end_link.',
                previous_tcp_m=prior.tolist(),measured_tcp_m=center.tolist(),written_tcp_m=tcp.tolist(),
                correction_m=(tcp-prior).tolist(),jaws=sides,mesh_sha256=meshes,
                limits='Geometry and frame consistency only; physical assembly tolerance and TPU deformation need real measurement.')
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('TCP in end_link (mm):',(tcp*1000).tolist())
    print('Correction (mm):',((tcp-prior)*1000).tolist())
    print('URDF:',args.output)


if __name__=='__main__':main()
