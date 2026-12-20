#!/usr/bin/env python3
"""Local ReBot inference launcher. Default run is a device-free plan."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO = ROOT.parent
PACKAGE = REPO/'xr_teleop/rebot_b601_teleop'


def verified_baseline():
    sys.path.insert(0, str(PACKAGE/'scripts'))
    from launch_current_recording import load_verified_manifest
    from robot_inference.native_sdk import inference_baseline
    return inference_baseline(load_verified_manifest(), ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    run = sub.add_parser('run')
    run.add_argument('--execute-hardware', action='store_true', help='Open cameras/serial and enable CURRENT-POSE HOLD; model remains frozen')
    run.add_argument('--host', default='127.0.0.1')
    run.add_argument('--port', type=int, default=8000)
    run.add_argument('--delay', type=int, help='Default: measured value in the matching offline validation')
    run.add_argument('--request-threshold', type=int)
    run.add_argument('--timeout', type=float, default=2.)
    run.add_argument('--rtc', action=argparse.BooleanOptionalAction, default=True,
                     help='Enable/disable runtime RTC without changing the selected checkpoint')
    run.add_argument('--model', choices=('baseline', 'rtc'), default='rtc')
    run.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None, help='Use RECAP checkpoint/input and Pico intervention workflow')
    run.add_argument('--task', help='Task language / checkpoint directory name')
    run.add_argument('--rtc-method', choices=('auto', 'trained', 'inference'), default='auto')
    run.add_argument('--prepare-mit-mode', action='store_true', help='Restore MIT only while all motors are disabled; never store parameters')
    launch = sub.add_parser('launch', help='One terminal: own server/controller and run labelled tasks with Enter homing')
    launch.add_argument('--model', choices=('baseline', 'rtc'), default='rtc')
    launch.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
    launch.add_argument('--task', help='Task language / checkpoint directory name')
    launch.add_argument('--rtc', action=argparse.BooleanOptionalAction, default=True)
    launch.add_argument('--rtc-method', choices=('auto', 'trained', 'inference'), default='auto')
    launch.add_argument('--tasks', '--rounds', dest='tasks', type=int, required=True)
    launch.add_argument('--task-seconds', '--round-seconds', dest='task_seconds', type=float, required=True)
    launch.add_argument('--port', type=int, default=0, help='0 automatically selects a free localhost port')
    launch.add_argument('--record', action='store_true', help='Save one normal nine-field H5 per task; results stay in tasks.json')
    launch.add_argument('--execute-hardware', action='store_true')
    control = sub.add_parser('control')
    control.add_argument('command', choices=('start', 'hold', 'home', 'record', 'save', 'discard', 'exit'))
    sub.add_parser('status')
    listing = sub.add_parser('tasks', help='List configured task directories and models without devices')
    listing.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
    pico = sub.add_parser('pico', help='Start/reuse Pico PC Service only; never opens the arm')
    pico.add_argument('--status', action='store_true', help='Only inspect service ports/processes')
    args = parser.parse_args()
    if args.operation == 'pico':
        from robot_inference.host_startup import ensure_pico_service, ports_ready, service_pids, PICO_DIRECTORY
        result = (dict(ports=ports_ready(), pids=service_pids(PICO_DIRECTORY/'RoboticsServiceProcess'))
                  if args.status else ensure_pico_service(ROOT))
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return
    from robot_inference.tasks import activate_task, available_tasks, RECAP_ENV, recap_enabled
    if args.operation == 'tasks':
        if args.recap is not None: os.environ[RECAP_ENV] = '1' if args.recap else '0'
        print(json.dumps(available_tasks(ROOT), ensure_ascii=False, indent=2))
        return
    if args.operation in ('run', 'launch'):
        try:
            deployment = activate_task(ROOT, args.task, recap=args.recap)
            args.task = deployment['task_name']
            args.recap = recap_enabled()
            if args.model not in deployment['profiles']:
                raise ValueError(f'Model {args.model} is unavailable for this task; available: '+','.join(deployment['profiles']))
        except (ValueError, OSError, KeyError) as error:
            parser.error(str(error))
    if args.operation == 'launch':
        from robot_inference.supervisor import launch_tasks
        try:launch_tasks(ROOT, args)
        except (ValueError, RuntimeError) as error:parser.error(str(error))
        return
    status_path = ROOT/'var/robot_status.json'
    if args.operation in ('control', 'status'):
        if not status_path.is_file():
            if args.operation == 'status':
                print(json.dumps(dict(running=False, phase='not_started')))
                return
            parser.error('Inference controller has not been started')
        status = json.loads(status_path.read_text())
        if args.operation == 'status':
            print(json.dumps(status, ensure_ascii=False, indent=2))
            return
        import time
        if (not status.get('running') or not Path('/proc', str(status['pid'])).exists()
                or time.monotonic_ns()-status['updated_mono_ns'] > 3_000_000_000):
            parser.error('No fresh active inference controller')
        command = dict(session_id=status['session_id'], id=uuid.uuid4().hex, command=args.command)
        from_path = Path(status['control_path'])/f'{time.monotonic_ns():020d}_{command["id"]}.json'
        temporary = from_path.with_suffix('.writing')
        temporary.write_text(json.dumps(command)+'\n');temporary.replace(from_path)
        print(json.dumps(command))
        return
    from robot_inference.mode import resolve_method, max_delay
    from robot_inference.preflight import require_report, report_path
    try:
        method = resolve_method(args.model, args.rtc, args.rtc_method)
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error('Invalid port or timeout')
    baseline = verified_baseline()
    selected = args.model
    profile = deployment['profiles'][selected]
    try:
        report = require_report(ROOT, selected, method)
        preflight_error = ''
    except (ValueError, OSError) as error:
        report, preflight_error = None, str(error)
    delay = args.delay if args.delay is not None else (report['recommended_delay'] if report else min(10, max_delay(method)))
    threshold = args.request_threshold if args.request_threshold is not None else (report['recommended_request_threshold'] if report else max(20, 2*delay))
    if method == 'none':delay = None
    if not 1 <= threshold < 50 or args.rtc and not 1 <= delay <= min(max_delay(method), threshold):
        parser.error('Invalid threshold or delay for the selected RTC method')
    plan = dict(baseline=baseline['name'], baseline_verified=True,
        feedback_sdk=baseline.get('inference_sdk'),
        task=args.task, language=deployment['prompt'],
        server=f'ws://{args.host}:{args.port}', required_policy=f'{selected}_{profile["step"]}',
        checkpoint=profile['checkpoint'], rtc_enabled=args.rtc, recap_enabled=args.recap, policy_hz=30,
        rtc_method=method, preflight_passed=report is not None, preflight_error=preflight_error,
        preflight_report=str(report_path(ROOT, selected, method)),
        controller_hz=50, delay=delay, request_threshold=threshold,
        action_entry='pre-shaper six joint targets plus binary gripper intent',
        command_source=('model/Pico arbitration; Pico IK only during human intervention' if args.recap
                        else 'model; no Pico client and no IK solve'),
        observation='recording_layout.state_values obs/joints/qpos + named RGB cameras',
        stopped_on_start=True, parameter_register_writes=bool(args.prepare_mit_mode),
        parameter_write_scope='disabled CTRL_MODE 2->1 only; no parameter store' if args.prepare_mit_mode else None,
        controls=['start', 'hold', 'home', 'record', 'save', 'discard', 'exit'],
        hardware_execution_requested=args.execute_hardware)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute_hardware:
        return
    if report is None:
        parser.error(preflight_error+'; physical devices remain unopened')
    if (args.rtc and delay < report['recommended_delay']
            or threshold < report['minimum_request_threshold']):
        parser.error('Delay/queue coverage is smaller than the measured offline requirement')
    # The model stays in its Python3.11 server. Use the exact SDK interpreter,
    # dependencies and library pinned for the accepted real recording path.
    paths = [baseline['deps_dir'], str(PACKAGE), str(ROOT), str(ROOT/'scripts'),
             str(ROOT/'code/openpi/packages/openpi-client/src'), str(ROOT/'var/client_deps')]
    pythonpath = os.pathsep.join(paths)
    if (Path(sys.executable).resolve() != Path(baseline['python']).resolve()
            or os.environ.get('MOTORBRIDGE_LIB') != baseline['sdk_library']
            or os.environ.get('PYTHONPATH') != pythonpath):
        env = os.environ.copy()
        env.update(MOTORBRIDGE_LIB=baseline['sdk_library'], PYTHONPATH=pythonpath,
                   PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        os.execve(baseline['python'], [baseline['python'], '-u', str(Path(__file__).resolve()), *sys.argv[1:]], env)
    # Resolve all transport dependencies and server metadata BEFORE any device.
    from timed_client import TimedPolicyClient
    from robot_inference.mode import validate_metadata
    with TimedPolicyClient(args.host, args.port, args.timeout) as probe:
        try:
            validate_metadata(probe.metadata, args.rtc, args.model, args.rtc_method)
            require_report(ROOT, selected, method, server_metadata=probe.metadata)
        except ValueError as error:
            parser.error(str(error))
    from launch_current_recording import controller_owners
    owners = controller_owners()
    if owners:
        parser.error('Existing real-arm controller: '+','.join(owners))
    import fcntl
    import functools
    import tyro
    sys.path.insert(0, str(PACKAGE/'scripts'))
    import teleop_real
    from robot_inference.controller import InferenceController
    if args.recap:
        from robot_inference.recap_controller import RecapInferenceController
        InferenceController = RecapInferenceController
    from robot_inference.baseline import controller_arguments
    from_path = ROOT/'var/robot_commands'
    from_path.mkdir(parents=True, exist_ok=True)
    session_id = uuid.uuid4().hex
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # Keep the original CLI conversion, dual-camera rotation and model flags.
    load_kwargs, values = controller_arguments(baseline, deployment['prompt'],
                                               ROOT/f'var/inference_{stamp}.csv')
    teleop_real.RebotB601DMHardwareController = functools.partial(InferenceController,
        **load_kwargs, transport_factory=functools.partial(TimedPolicyClient, args.host, args.port, args.timeout),
        control_path=from_path, status_path=status_path, session_id=session_id,
        rtc_delay=delay, request_threshold=threshold, rtc_enabled=args.rtc,
        model_name=args.model, rtc_method=args.rtc_method)
    with (PACKAGE/'logs/accepted_controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another controller owns the robot')
        if args.recap:
            from robot_inference.host_startup import check_camera_devices, ensure_pico_service
            check_camera_devices(ROOT)
            ensure_pico_service(ROOT)
        if args.prepare_mit_mode:
            from robot_inference.startup import prepare_mit
            prepared = prepare_mit()
            (ROOT/f'var/mit_prepare_{stamp}.json').write_text(json.dumps(prepared, indent=2)+'\n')
            print('Disabled MIT initialization:', json.dumps(prepared), flush=True)
        tyro.cli(teleop_real.main, args=values)


if __name__ == '__main__':
    main()
