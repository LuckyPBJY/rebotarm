#!/usr/bin/env python3
"""Derive a source-reviewed probe plan without touching devices or parameters."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-plan',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    package=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
    old=json.loads(args.source_plan.read_text());plan=json.loads(json.dumps(old));changed={}
    allowed={'rebot_b601_teleop/mit_delivery.py'}
    for name,expected in old['source_sha256'].items():
        source=package/name;actual=hashlib.sha256(source.read_bytes()).hexdigest()
        if actual!=expected:
            if name not in allowed:raise ValueError('Unreviewed source change: '+name)
            changed[name]=dict(before=expected,after=actual)
            plan['source_sha256'][name]=actual
    plan['submission_provenance_review']=dict(parent_plan=str(args.source_plan.resolve()),
        parent_plan_sha256=hashlib.sha256(args.source_plan.read_bytes()).hexdigest(),
        changed_sources=changed,physical_parameters_changed=False,projection_enabled=False,
        source_review_scope='Optional carried-friction submission snapshot and conservative recovery; baseline has no projection callback.')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise ValueError('Output must be empty; old reviews are immutable')
    for name in plan['source_sha256']:
        destination=args.output/'source_snapshot'/name;destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes((package/name).read_bytes())
    (args.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(changed_sources=changed,physical_parameters_changed=False,projection_enabled=False)))


if __name__=='__main__':main()
