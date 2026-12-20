#!/usr/bin/env python3
"""Serial GPU-only validation. Every child is an owned model server or fake controller."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_inference.preflight import implementation_fingerprint, report_path
from robot_inference.tasks import activate_task, validation_directory, recap_enabled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8014)
    parser.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--task')
    parser.add_argument('--seconds', type=float, default=12.)
    parser.add_argument('--trained-seconds', type=float, help='Optional longer rtc+trained playback without extending other cases')
    parser.add_argument('--trained-repeat', type=int, help='Optional larger rtc+trained latency sample')
    parser.add_argument('--integrated-seconds', type=float, default=0., help='Also exercise actual V5 computation with fake SDK on rtc+trained')
    parser.add_argument('--trained-first', action='store_true')
    parser.add_argument('--repeat', type=int, default=15)
    parser.add_argument('--lifecycle-rounds',type=int,default=3,
        help='Offline stop/home/restart rounds for baseline ordinary and trained RTC;0 skips this extra check')
    parser.add_argument('--lifecycle-seconds',type=float,default=5.)
    args = parser.parse_args()
    if args.lifecycle_rounds not in (0,) and args.lifecycle_rounds<2:
        parser.error('Lifecycle check needs at least two rounds')
    if args.lifecycle_seconds<2:parser.error('Lifecycle rounds need at least two seconds')
    deployment = activate_task(ROOT, args.task, recap=args.recap)
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1', args.port)) == 0:
            raise RuntimeError('Validation port is already in use; no process was replaced')
    fingerprint = implementation_fingerprint(ROOT)
    combinations = [('baseline', False, 'auto', 'none'), ('baseline', True, 'auto', 'inference'),
                    ('rtc', False, 'auto', 'none'), ('rtc', True, 'auto', 'trained'),
                    ('rtc', True, 'inference', 'inference')]
    combinations = [c for c in combinations if c[0] in deployment['profiles']]
    if args.trained_first:combinations.sort(key=lambda c:c[3]!='trained')
    results = []
    for model, enabled, requested, method in combinations:
        print(f'BEGIN {model}+{method}', flush=True)
        flags = ['--model', model, '--rtc' if enabled else '--no-rtc', '--rtc-method', requested]
        if args.task:flags += ['--task', args.task]
        log_path = validation_directory(ROOT)/f'matrix_{model}_{method}_server.log'
        process = None
        case_seconds = args.trained_seconds if model == 'rtc' and method == 'trained' and args.trained_seconds is not None else args.seconds
        case_repeats = args.trained_repeat if model == 'rtc' and method == 'trained' and args.trained_repeat is not None else args.repeat
        row = dict(model=model, rtc_method=method, passed=False, hardware_accessed=False, playback_seconds=case_seconds, latency_samples=case_repeats)
        try:
            with log_path.open('wb') as log:
                process = subprocess.Popen([str(ROOT/'run.sh'), 'serve', *flags, '--host', '127.0.0.1',
                    '--port', str(args.port)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True)
                row['owned_server_pid'] = process.pid
                deadline = time.monotonic()+180
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                while True:
                    if process.poll() is not None:
                        raise RuntimeError('Model server failed: '+log_path.read_text(errors='replace')[-2500:])
                    try:
                        with opener.open(f'http://127.0.0.1:{args.port}/healthz', timeout=1) as response:
                            if response.status == 200:break
                    except Exception:
                        pass
                    if time.monotonic() > deadline:raise RuntimeError('Server warmup timed out')
                    time.sleep(.5)
                print(f'WARM {model}+{method}', flush=True)
                result = subprocess.run([sys.executable, str(ROOT/'scripts/validate_robot_inference.py'),
                    *flags, '--port', str(args.port), '--repeat', str(case_repeats), '--seconds', str(case_seconds)],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=max(90,case_seconds+60))
                path = report_path(ROOT, model, method)
                row['report'] = str(path)
                if result.returncode:
                    raise RuntimeError(result.stdout[-2500:])
                report = json.loads(path.read_text())
                row.update(passed=report['passed'], roundtrip_ms=report['actual_roundtrip_ms'],
                    delay=report['recommended_delay'], policy_steps=report['session']['policy_step'])
                if args.integrated_seconds>0 and (recap_enabled() or (model=='rtc' and method=='trained')):
                    print('INTEGRATING actual V5 computation with fake SDK',flush=True)
                    combined=subprocess.run([sys.executable,str(ROOT/'tests/validate_integrated_runtime.py'),
                        '--port',str(args.port),'--seconds',str(args.integrated_seconds),'--status-delay-ms','150' if recap_enabled() else '60',
                        *flags],cwd=ROOT,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=args.integrated_seconds+120)
                    (validation_directory(ROOT)/f'integrated_runtime_validation_{model}_{method}.log').write_text(combined.stdout)
                    if combined.returncode:
                        report['passed']=False;report['integrated_error']=combined.stdout[-2200:]
                        path.write_text(json.dumps(report,indent=2)+'\n')
                        row['passed']=False
                        raise RuntimeError(combined.stdout[-2200:])
                    row['integrated_seconds']=args.integrated_seconds
                if args.lifecycle_rounds and (model,method) in [('baseline','none'),('rtc','trained')]:
                    print('CHECKING stop/home/restart lifecycle',flush=True)
                    lifecycle=subprocess.run([sys.executable,str(ROOT.parent/'tools/check_inference_round_lifecycle.py'),
                        '--task',deployment['task_name'],'--model',model,'--port',str(args.port),
                        '--rounds',str(args.lifecycle_rounds),'--seconds',str(args.lifecycle_seconds)],cwd=ROOT,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                        timeout=60+args.lifecycle_rounds*(args.lifecycle_seconds+50))
                    (validation_directory(ROOT)/f'round_lifecycle_{model}_{method}.log').write_text(lifecycle.stdout)
                    if lifecycle.returncode:
                        report['passed']=False;report['lifecycle_error']=lifecycle.stdout[-2500:]
                        path.write_text(json.dumps(report,indent=2)+'\n');row['passed']=False
                        raise RuntimeError(lifecycle.stdout[-2500:])
                    row['lifecycle_rounds']=args.lifecycle_rounds
        except Exception as error:
            row['error'] = str(error)
        finally:
            if process is not None and process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=10)
            row['server_stopped'] = process is None or process.poll() is not None
            results.append(row)
            print('RESULT '+json.dumps(row), flush=True)
    unchanged = fingerprint == implementation_fingerprint(ROOT)
    summary = dict(passed=unchanged and all(row['passed'] and row['server_stopped'] for row in results),
        implementation_fingerprint=fingerprint, implementation_unchanged_during_test=unchanged,
        hardware_accessed=False, combinations=results)
    summary['task_name'] = deployment['task_name']
    (validation_directory(ROOT)/'rtc_mode_matrix.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('MATRIX '+json.dumps(summary), flush=True)
    raise SystemExit(0 if summary['passed'] else 1)


if __name__ == '__main__':
    main()
