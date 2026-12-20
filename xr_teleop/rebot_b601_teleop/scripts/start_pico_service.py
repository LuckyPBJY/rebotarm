#!/usr/bin/env python3
"""Start the local Pico PC Service without inherited proxy interference.
Does not open the robot serial port or issue any motor commands.
"""
import argparse,os
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--service-dir',type=Path,default=Path('/opt/apps/roboticsservice'))
    ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    directory=a.service_dir.resolve();binary=directory/'RoboticsServiceProcess'
    if not binary.is_file():ap.error(f'Service binary missing: {binary}')
    running=[]
    for p in Path('/proc').glob('[0-9]*/exe'):
        try:
            if p.resolve()==binary:running.append(p.parent.name)
        except (OSError,RuntimeError):continue
    if running:
        print('PC Service already running:',','.join(running),'— not starting a duplicate.')
        return 0
    environment={k:v for k,v in os.environ.items() if 'proxy' not in k.lower()}
    environment['LD_LIBRARY_PATH']=':'.join(str(directory/x) for x in ('','lib','SDK/x64'))
    print(f'PC Service: {binary}; inherited proxy variables removed for this process.',flush=True)
    if a.dry_run:return 0
    os.chdir(directory);os.execve(str(binary),[str(binary)],environment)


if __name__=='__main__':raise SystemExit(main())
