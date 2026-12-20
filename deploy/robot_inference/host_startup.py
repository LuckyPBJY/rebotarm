"""Host-only startup checks and Pico service management; no motor SDK imports."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

PICO_DIRECTORY=Path('/opt/apps/roboticsservice')
PICO_PORTS=(60061,63901)


def camera_contract(root):
    package=Path(root).parent/'xr_teleop/rebot_b601_teleop'
    sys.path.insert(0,str(package/'scripts'))
    from launch_current_recording import load_verified_manifest
    manifest=load_verified_manifest()
    return manifest['python'], manifest['cameras']


def validate_camera_identities(configured, devices):
    selected=[]
    for camera in configured:
        serial=camera['serial']
        matches=[d for d in devices if d['serial']==serial]
        if not matches:
            asic=[d for d in devices if d.get('asic_serial')==serial]
            if asic:
                raise ValueError(f"Camera {serial} is an ASIC/USB identity; use RealSense SDK serial {asic[0]['serial']}")
            raise ValueError(f"Camera SDK serial {serial} is unavailable; available: "+','.join(d['serial'] for d in devices))
        dev=matches[0]
        role=camera['mount']
        expected={'base':'D435','wrist':'D405'}.get(role)
        if expected is None or expected not in dev['name'].upper():
            raise ValueError(f"Camera role {role} does not match SDK model {dev['name']}")
        if not any(p['width']==camera['width'] and p['height']==camera['height']
                   and p['fps']==camera['fps'] and p['format']=='format.bgr8'
                   for p in dev['color_profiles']):
            raise ValueError(f"Camera {serial} does not support the configured BGR color stream")
        selected.append(dict(camera,name=dev['name'],asic_serial=dev.get('asic_serial'),usb_type=dev.get('usb_type')))
    if {c['mount'] for c in selected}!={'base','wrist'} or len({c['serial'] for c in selected})!=2:
        raise ValueError('Two distinct base/wrist cameras are required')
    return dict(passed=True,cameras=selected,streams_started=False,motors_accessed=False)


def check_camera_devices(root):
    python,cameras=camera_contract(root)
    result=subprocess.run([python,str(Path(root)/'scripts/query_realsense_devices.py')],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=15)
    if result.returncode:
        raise RuntimeError('RealSense SDK enumeration failed: '+result.stderr[-1500:])
    return validate_camera_identities(cameras,json.loads(result.stdout))


def service_environment(directory, original=None):
    env={k:v for k,v in (os.environ if original is None else original).items() if 'proxy' not in k.lower()}
    env['LD_LIBRARY_PATH']=':'.join(str(directory/p) for p in ('','lib','SDK/x64'))
    env['QT_PLUGIN_PATH']=str(directory/'plugins')
    env['QT_QML_PATH']=str(directory/'qml')
    return env


def service_pids(binary):
    pids=[]
    for p in Path('/proc').glob('[0-9]*/exe'):
        try:
            if p.resolve()==binary.resolve():pids.append(int(p.parent.name))
        except (OSError,RuntimeError):pass
    return pids


def ports_ready(ports=PICO_PORTS):
    result={}
    for port in ports:
        with socket.socket() as s:
            s.settimeout(.2)
            result[str(port)]=s.connect_ex(('127.0.0.1',port))==0
    return result


def lan_address():
    try:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            s.connect(('192.0.2.1',9))  # Route selection only; no packet sent.
            return s.getsockname()[0]
    except OSError:return None


def ensure_pico_service(root, *, directory=PICO_DIRECTORY, timeout=15.):
    import fcntl
    root=Path(root);(root/'var').mkdir(parents=True,exist_ok=True)
    with (root/'var/pico_pc_service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _ensure_pico_service(root,directory=directory,timeout=timeout)


def _ensure_pico_service(root, *, directory, timeout):
    root=Path(root);directory=Path(directory)
    binary=directory/'RoboticsServiceProcess'
    if not binary.is_file():raise RuntimeError('Pico PC Service binary missing: '+str(binary))
    pids=service_pids(binary);ports=ports_ready()
    child=None
    log_path=root/'var/pico_pc_service.log';log_path.parent.mkdir(parents=True,exist_ok=True)
    if not pids:
        if any(ports.values()):
            raise RuntimeError('Pico service ports are occupied by a different process; no process was replaced')
        with log_path.open('ab') as log:
            child=subprocess.Popen([str(binary)],cwd=directory,env=service_environment(directory),
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        pids=[child.pid]
    deadline=time.monotonic()+timeout
    while not all(ports.values()):
        if child is not None and child.poll() is not None:
            raise RuntimeError(f'Pico PC Service exited ({child.returncode}); log: {log_path}')
        if time.monotonic()>deadline:
            if child is not None:
                child.terminate()
                try:child.wait(timeout=3)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=3)
            raise RuntimeError('Pico PC Service ports did not become ready; log: '+str(log_path))
        time.sleep(.1);ports=ports_ready()
    result=dict(ready=True,pids=pids,reused=child is None,ports=ports,pc_ipv4=lan_address(),
                headset_port=63901,sdk_port=60061,log=str(log_path),motors_accessed=False,
                lifecycle='Persistent host service; reused by later launches, not stopped with inference')
    target=root/'var/pico_pc_service.json';temporary=target.with_suffix('.writing')
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temporary.replace(target)
    return result
