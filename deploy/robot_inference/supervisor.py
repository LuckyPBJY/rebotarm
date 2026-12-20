"""One-terminal task workflow. Model/SDK processes remain separate and owned."""
from datetime import datetime
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

from .mode import resolve_method
from .preflight import require_report


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


class Console:
    def line(self, prompt):
        result = input(prompt).strip().lower()
        if result == 'q':raise KeyboardInterrupt()
        return result

    def enter(self, prompt):
        while self.line(prompt):
            print('请直接按 Enter；q 可停止本次流程。', flush=True)

    def end_requested(self, timeout=.1):
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:return False
        line = sys.stdin.readline()
        if not line:raise EOFError('Terminal input closed')
        if line.strip().lower() == 'q':raise KeyboardInterrupt()
        return not line.strip()

    def label(self):
        while True:
            value = self.line('任务结果：y=成功，n=失败：')
            if value in ('y', 'n'):return value == 'y'
            print('请输入 y 或 n。', flush=True)


class ControllerWaitTimeout(RuntimeError):
    """A healthy status writer did not satisfy a command-specific condition."""


class RecordingError(RuntimeError):
    """Capture/file failure; never used for control, homing or hardware faults."""


class Backend:
    def __init__(self, root, controller, controller_log):
        self.root, self.controller, self.controller_log = Path(root), controller, Path(controller_log)

    def state(self):
        if self.controller.poll() is not None:
            raise RuntimeError(self.failure_message('控制器已退出'))
        try:state = json.loads((self.root/'var/robot_status.json').read_text())
        except FileNotFoundError:return {}
        if state.get('pid') != self.controller.pid:return {}
        if not state.get('running'):raise RuntimeError(self.failure_message('控制器已停止'))
        if time.monotonic_ns()-state['updated_mono_ns'] > 3_000_000_000:
            raise RuntimeError('控制器状态超过3秒未更新')
        return state

    def failure_message(self, prefix):
        try:
            lines=self.controller_log.read_text(errors='replace').splitlines()
            causes=[line.strip() for line in lines if 'Error:' in line and not line.lstrip().startswith('raise ')]
            cause=('：'+causes[-1]) if causes else ''
        except OSError:cause=''
        return prefix+cause+'。日志：'+str(self.controller_log)

    def wait(self, predicate, timeout=30.):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            state = self.state()
            if state and predicate(state):return state
            time.sleep(.05)
        raise ControllerWaitTimeout('等待控制器状态超时；请检查 '+str(self.controller_log))

    def _enqueue(self, state, command, **values):
        message = dict(session_id=state['session_id'], id=uuid.uuid4().hex, command=command, **values)
        path = Path(state['control_path'])/f'{time.monotonic_ns():020d}_{message["id"]}.json'
        atomic_json(path, message)
        return message

    def command(self, command, **values):
        state = self.state()
        if not state:raise RuntimeError('控制器尚未就绪')
        message = self._enqueue(state, command, **values)
        self.wait(lambda s: s.get('last_command_id') == message['id'], timeout=8.)
        return message

    def request_exit(self):
        # An exit intentionally stops the acknowledgement writer. Do not
        # mistake running=False for failure and inject SIGINT during SDK close.
        if self.controller.poll() is not None:return
        state = json.loads((self.root/'var/robot_status.json').read_text())
        if state.get('pid') != self.controller.pid:
            raise RuntimeError('无法确认退出命令的控制器会话')
        if state.get('running'):
            self._enqueue(state, 'exit')

    def hold(self):
        self.command('hold')
        return self.wait(lambda s: s['frozen'] and s.get('stationary'), timeout=15.)

    def home(self):
        self.command('home')
        state = self.wait(lambda s: s.get('home', {}).get('phase') in ('complete', 'near_zero', 'failed', 'cancelled'), timeout=120.)
        if state['home']['phase'] not in ('complete', 'near_zero'):
            raise RuntimeError('回零未完成，保持冻结：'+state['home'].get('error', ''))
        return state['home']

    def confirm_home(self):
        self.command('confirm_home')
        state = self.wait(lambda s: s.get('home', {}).get('phase') in ('confirmed', 'failed', 'cancelled'), timeout=8.)
        if state['home']['phase'] != 'confirmed':
            raise RuntimeError('回零确认未通过，保持冻结：'+state['home'].get('error', ''))
        return state['home']

    def record(self):
        request = self.command('record') or {}
        state = self._recording_wait(lambda s:
            ('recording_request_id' not in s or s.get('recording_request_id') == request.get('id')) and
            (s.get('recording') or s.get('recording_error') or s.get('recording_request_error')), timeout=8.)
        error = state.get('recording_error') or state.get('recording_request_error')
        if error:raise RecordingError(error)
        return state['recording_current_path']

    def _recording_wait(self, predicate, timeout):
        def check(state):
            if state.get('phase') == 'fault' or state.get('control_health'):
                raise RuntimeError(state.get('error') or state.get('control_health') or '控制器故障')
            return predicate(state)
        try:return self.wait(check, timeout=timeout)
        except ControllerWaitTimeout as error:
            raise RecordingError('录制等待超时，临时文件保留：'+str(error)) from error

    def seal(self, temporary):
        state = self._recording_wait(lambda s: s.get('recording_error') or
            ((s.get('recording_last_result') or {}).get('path') == temporary and
             ((s.get('recording_last_result') or {}).get('pending_label') or
              (s.get('recording_last_result') or {}).get('skipped'))), timeout=30.)
        if state.get('recording_error'): raise RecordingError(state['recording_error'])
        result = state['recording_last_result']
        if result.get('aborted') or result.get('skipped'):
            raise RecordingError(result.get('error') or 'Interrupted RECAP capture kept as tmp')
        return state

    def save(self, temporary, task_success=None):
        self.command('save', **({'task_success': task_success} if task_success is not None else {}))
        expected = str(Path(temporary).with_suffix('.h5'))
        state = self._recording_wait(lambda s: s.get('recording_error') or
            (s.get('recording_last_result') or {}).get('path') == expected or
            ((s.get('recording_last_result') or {}).get('path') == temporary and
             (s.get('recording_last_result') or {}).get('skipped')), timeout=30.)
        result = state.get('recording_last_result') or {}
        if state.get('recording_error') or not result.get('success'):
            raise RecordingError(state.get('recording_error') or result.get('error') or
                '本轮未成功发布H5，临时文件保留')
        # The owned writer confirms only after close + no-overwrite publication.
        # A verified offload may have moved this H5 before the supervisor polls;
        # source-path existence cannot invalidate that publication acknowledgement.
        return expected

    def skip_recording(self):
        self.command('skip_recording')


def home_with_confirmation(backend, console):
    result = backend.home()
    if result['phase'] == 'near_zero':
        errors = ', '.join(f'J{i}={value:+.2f}°' for i, value in enumerate(result['joint_error_deg'], 1))
        print(f'回零已停稳，但未严格到零：{errors}；最大残差 {result["max_error_deg"]:.2f}°。', flush=True)
        console.enter('请确认当前姿态可作为任务起点；按 Enter 接受该残差，q 中止：')
        return backend.confirm_home()
    return result


class TaskRunner:
    """Controller time limit with Enter or RECAP Pico X early completion."""
    def __init__(self, backend, console, *, count, seconds, record, output, model, method, recap=False):
        self.backend, self.console = backend, console
        self.count, self.seconds, self.record = count, seconds, record
        self.output = Path(output)
        self.model, self.method = model, method
        self.recap = recap
        self.tasks = []

    def persist(self):
        atomic_json(self.output, dict(model=self.model, rtc_method=self.method,
            requested_tasks=self.count, maximum_task_seconds=self.seconds, tasks=self.tasks))

    def skip_capture(self, task, error, temporary=None):
        task.update(recording_status='skipped', recording_error=str(error))
        if temporary:task['episode_tmp'] = str(temporary)
        self.persist()
        retained = f'；临时文件保留：{temporary}' if temporary else ''
        print(f'第 {task["index"]} 轮录制跳过：{error}{retained}；继续后续任务。', flush=True)
        self.backend.skip_recording()

    def run(self):
        for index in range(1, self.count+1):
            self.console.enter(f'第 {index}/{self.count} 轮：确认已松手且能稳定保持，按 Enter 开始：')
            task = dict(index=index, id=uuid.uuid4().hex, success=None, status='starting',
                        maximum_seconds=self.seconds, started_local=datetime.now().isoformat())
            self.tasks.append(task);self.persist()
            try:
                temporary = None
                if self.record:
                    try:temporary = self.backend.record()
                    except RecordingError as error:self.skip_capture(task, error)
                self.backend.command('start', task_id=task['id'], duration_s=self.seconds)
                self.backend.wait(lambda s: s.get('phase') in ('running', 'fault') or
                    (s.get('task', {}).get('id') == task['id'] and s['task'].get('ended')), timeout=30.)
                end_keys = 'Pico X 或终端 Enter' if self.recap else 'Enter'
                print(f'第 {index} 轮运行中，最长 {self.seconds:g} 秒；{end_keys} 可提前结束本轮。', flush=True)
                last_remaining = None
                while True:
                    state = self.backend.state()
                    if state.get('phase') == 'fault' or state.get('control_health'):
                        task['fault'] = state.get('last_fault')
                        raise RuntimeError(state.get('error') or state.get('control_health'))
                    task_state = state.get('task', {})
                    if task_state.get('ended') or state.get('phase') == 'held':break
                    remaining = max(0, math.ceil(self.seconds-task_state.get('elapsed_s', 0)))
                    if remaining != last_remaining and (remaining % 5 == 0 or remaining < 5):
                        print(f'剩余 {remaining} 秒', flush=True);last_remaining = remaining
                    if self.console.end_requested():
                        self.backend.hold();break
                state = self.backend.hold()
                task.update(elapsed_s=state.get('task', {}).get('elapsed_s'),
                            end_reason=state.get('task', {}).get('reason'), status='awaiting_label')
                self.persist()
                elapsed = task['elapsed_s']
                duration = f'，实际运行 {elapsed:.2f} 秒' if isinstance(elapsed, (int, float)) else ''
                reason = {'pico_x': 'Pico X', 'operator_hold': '终端/保持请求',
                          'time_limit': '达到最长时间'}.get(task['end_reason'], task['end_reason'])
                print(f'本轮已结束并保持{duration}；结束原因：{reason}。请标注本轮结果。', flush=True)
                recording_failed = task.get('recording_status') == 'skipped'
                if temporary and self.recap:
                    try:self.backend.seal(temporary)
                    except RecordingError as error:
                        self.skip_capture(task, error, temporary);recording_failed = True
                success = self.console.label()
                task.update(success=success, label='y' if success else 'n', status='labelled',
                            ended_local=datetime.now().isoformat())
                self.persist()
                # Success of the TASK is independent of confirmation of the FILE.
                # Both y and n are confirmed captures; neither is an aborted.tmp.
                if temporary and not recording_failed:
                    try:
                        task['episode_file'] = (self.backend.save(temporary, task_success=success) if self.recap
                                                else self.backend.save(temporary))
                        task['recording_status'] = 'saved'
                    except RecordingError as error:self.skip_capture(task, error, temporary)
                self.persist()
                self.console.enter('已保持。按 Enter 平滑回零并张开夹爪：')
                task['home'] = home_with_confirmation(self.backend, self.console);task['status'] = 'complete';self.persist()
                print('回零检查通过，保持冻结。', flush=True)
            except BaseException as error:
                try:self.backend.hold()
                except Exception:pass
                task.update(status='interrupted', error=str(error) or type(error).__name__)
                self.persist()
                raise
        return self.tasks


def stop_owned(process):
    if process is None or process.poll() is not None:return
    process.send_signal(signal.SIGINT)
    try:process.wait(timeout=20.)
    except subprocess.TimeoutExpired:
        process.terminate();process.wait(timeout=10.)


def launch_tasks(root, args):
    root = Path(root)
    if args.tasks < 1 or not math.isfinite(args.task_seconds) or args.task_seconds <= 0:
        raise ValueError('任务数必须为正整数，每轮秒数必须为有限正数')
    if not 0 <= args.port <= 65535:raise ValueError('端口范围必须是0..65535')
    method = resolve_method(args.model, args.rtc, args.rtc_method)
    from .tasks import load_deployment, recap_enabled
    deployment = load_deployment(root)
    if args.model not in deployment['profiles']: raise ValueError('Selected model is unavailable for this task')
    try:report = require_report(root, args.model, method);error = ''
    except (OSError, ValueError) as failure:report, error = None, str(failure)
    plan = dict(operation='launch', model=args.model, rtc_method=method, tasks=args.tasks,
        task=getattr(args, 'task', None), language=getattr(args, 'task', None),
        recap_enabled=bool(getattr(args, 'recap', False)),
        task_seconds=args.task_seconds, record_h5=args.record, labels='y=success,n=failure',
        workflow=('Enter initial home -> Enter start -> time limit/Pico X/Enter stop -> y/n -> Enter home -> Enter next task'
                  if getattr(args, 'recap', False) else
                  'Enter initial home -> Enter start -> timed task/Enter stop -> y/n -> Enter home -> Enter next task'),
        initial_state='enabled supported hold, waiting for Enter to home before first task',
        final_state='hold until operator confirms supported exit',
        preflight_passed=report is not None, preflight_error=error,
        hardware_execution_requested=args.execute_hardware)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute_hardware:return
    if report is None:raise RuntimeError(error+'；未打开设备')
    if not sys.stdin.isatty():raise RuntimeError('此交互任务入口需要终端；未打开设备')
    import fcntl
    with (root/'var/inference_launcher.lock').open('a') as lock:
        try:fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('已有一键推理进程运行')
        _launch_owned(root, args, method, Console())


def _launch_owned(root, args, method, console):
    # Refuse existing controls/servers rather than killing unrelated owners.
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:argv = [os.fsdecode(x) for x in proc.read_bytes().split(b'\0') if x]
        except OSError:continue
        if argv and 'python' in Path(argv[0]).name and any(str(root/'scripts'/n) in argv for n in ('serve.py',)):
            raise RuntimeError('已有模型服务 PID '+proc.parent.name+'，请先关闭')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port));port = probe.getsockname()[1]
    directory = root/'var'/('tasks_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    directory.mkdir(parents=True)
    metadata = dict(model=args.model, rtc_method=method, rtc_enabled=args.rtc, tasks=args.tasks,
        task=getattr(args, 'task', None), language=getattr(args, 'task', None),
        recap_enabled=bool(getattr(args, 'recap', False)),
        task_seconds=args.task_seconds, port=port, run_directory=str(directory),
        tasks_file=str(directory/'tasks.json'), server_log=str(directory/'server.log'),
        controller_log=str(directory/'controller.log'), supervisor_pid=os.getpid(), phase='starting')
    def publish():
        atomic_json(directory/'run.json', metadata)
        atomic_json(root/'var/live_inference_current.json', metadata)
    flags = ['--model', args.model, '--rtc' if args.rtc else '--no-rtc', '--rtc-method', args.rtc_method]
    if getattr(args, 'recap', False): flags += ['--recap']
    if getattr(args, 'task', None):
        flags += ['--task', args.task]
    server = controller = backend = None
    supported_exit = False
    failure = None
    try:
        if getattr(args, 'recap', False):
            from .host_startup import check_camera_devices, ensure_pico_service
            metadata['camera_preflight']=check_camera_devices(root)
            metadata['pico_service']=ensure_pico_service(root)
            publish()
            print(f"双相机 SDK 身份检查通过。Pico PC Service 已就绪，头显连接 {metadata['pico_service']['pc_ipv4']}:63901。",flush=True)
        with Path(metadata['server_log']).open('wb') as log:
            server = subprocess.Popen([str(root/'run.sh'), 'serve', *flags, '--port', str(port)],
                cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        metadata.update(server_pid=server.pid, server_port=port);publish()
        print('正在加载和预热模型，尚未连接机械臂。', flush=True)
        deadline = time.monotonic()+180
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            if server.poll() is not None:raise RuntimeError('模型服务退出，日志：'+metadata['server_log'])
            try:
                with opener.open(f'http://127.0.0.1:{port}/healthz', timeout=1) as response:
                    if response.status == 200:break
            except Exception:pass
            if time.monotonic() > deadline:raise RuntimeError('模型预热超时')
            time.sleep(.5)
        console.enter('模型已就绪。请摆好并托稳机械臂，按 Enter 使能当前位置保持：')
        env = os.environ.copy();env['REBOT_MANAGED_OWNER_PID'] = str(os.getpid())
        with Path(metadata['controller_log']).open('wb') as log:
            controller = subprocess.Popen([str(root/'robot.sh'), 'run', *flags, '--port', str(port),
                '--execute-hardware', '--prepare-mit-mode'], cwd=root, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        metadata.update(controller_pid=controller.pid, phase='enabling');publish()
        backend = Backend(root, controller, metadata['controller_log'])
        backend.wait(lambda s: s.get('gravity_ready') and s.get('frozen') and not s.get('control_health'), timeout=90.)
        metadata.update(phase='awaiting_initial_home', controller_running=True);publish()
        print('已使能并冻结，重力补偿就绪。先完成初始回零，再开始第一轮推理。', flush=True)
        console.enter('请松手确认能稳定保持，按 Enter 平滑回零并张开夹爪：')
        metadata.update(phase='initial_homing');publish()
        metadata['initial_home'] = home_with_confirmation(backend, console)
        metadata['phase'] = 'tasks';publish()
        print('初始回零检查通过，保持冻结。按下一条提示开始第一轮推理。', flush=True)
        TaskRunner(backend, console, count=args.tasks, seconds=args.task_seconds, record=args.record,
                   output=metadata['tasks_file'], model=args.model, method=method, recap=bool(getattr(args, 'recap', False))).run()
        metadata['phase'] = 'complete_hold';publish()
    except (Exception, KeyboardInterrupt) as error:
        failure = error
        metadata.update(phase='interrupted', error=str(error) or type(error).__name__);publish()
        print('流程停止：'+metadata['error'], flush=True)
        if backend is not None and controller.poll() is None:
            try:backend.hold()
            except Exception:pass
    finally:
        if controller is not None and controller.poll() is None:
            # EOF/Ctrl+C must not silently unload an unsupported arm.
            while controller.poll() is None and not supported_exit:
                try:
                    console.enter('请先托稳机械臂，再按 Enter 关闭控制器并卸力：')
                    supported_exit = True
                except EOFError:
                    print('终端输入已断开，继续保持。托稳后可从另一终端执行 robot.sh control exit。', flush=True)
                    while controller.poll() is None:time.sleep(.2)
                except KeyboardInterrupt:
                    print('保持冻结；托稳后按 Enter 才卸力。', flush=True)
            if controller.poll() is None:
                backend.request_exit()
                try:controller.wait(timeout=30.)
                except subprocess.TimeoutExpired:
                    # Never SIGKILL a motor owner: the operator can use the
                    # physical switch; keep the supervisor alive for visibility.
                    print('控制器尚未退出，未强杀；请检查现场与日志。', flush=True)
                    controller.wait()
        stop_owned(server)
        metadata.update(phase='closed', controller_running=False, server_running=False,
                        stopped_local=datetime.now().isoformat())
        if controller is not None:
            text = Path(metadata['controller_log']).read_text(errors='replace')
            metadata['disable_command_submitted'] = '全部电机失能指令已由 SDK 提交' in text
            metadata['serial_closed'] = '已断开串口' in text
        publish()
        print('控制器和模型服务已关闭；任务结果：'+metadata['tasks_file'], flush=True)
    if failure is not None:
        if isinstance(failure, KeyboardInterrupt):raise SystemExit(130)
        raise RuntimeError(str(failure))
