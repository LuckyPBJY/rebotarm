"""第二阶段：真机遥操作控制器（XRoboToolkit 硬件基类 + B601-DM 接口）。

安全机制（按重要性排序）：
  1. 只有 *捏住右手侧键* 时机械臂才跟随手柄；松开即保持不动
  2. 每帧目标先做关节限位裁剪，再经「参考整形」限速/限加速度/限加加速度
     （默认 vmax 1 rad/s、amax 5~8 rad/s²、jmax 100~200 rad/s³）
  3. POS_VEL 的 vlim 默认 1 rad/s，远低于出厂 5 rad/s（作为第二道保险）
  4. 手柄 A 键 = 平滑回到零位；手柄 X 键 = 冻结（立即停止跟随）
     物理断电 = 真正的急停
  5. 退出时先保持 0.3 s，再失能（失能后手臂靠重力下垂，务必先扶住）
"""

from __future__ import annotations

import json
import os
import time
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import meshcat.transformations as tf
import numpy as np
import placo
import xrobotoolkit_sdk as xrt

from xrobotoolkit_teleop.common.base_hardware_teleop_controller import (
    HardwareTeleopController,
)
from xrobotoolkit_teleop.utils.geometry import R_HEADSET_TO_WORLD

from . import config
from .camera import RealSenseCamera
from .camera_process import CameraProcess
from .interface import RebotB601DMInterface
from .joint_controller import JointController
from .mit_delivery import (MITTransportError, MITSubmissionHistory, SubmittedState,
                           DELIVERY_SPEC, delivery_snapshot, copy_command)
from .gripper_monitor import GripperMonitor
from .feedback_acquisition import FeedbackAcquisitionError
from .feedback_record import FEEDBACK_SPEC,feedback_snapshot
from .diagnostic_io import safe_print as print,protect_standard_streams,remember_io_failure,require_recording_capacity
from .recorder import RecordingMixin
from .safety import JointShapingMixin, ReturnToZeroMixin

_CONTROL_TIMING_NAMES = (
    'camera_drain_ms', 'command_prepare_ms', 'joint_control_ms', 'mit_submit_ms',
    'post_submit_prev_ms', 'control_tick_prev_ms', 'deadline_late_prev_ms',
)
_POST_TIMING_NAMES = ('tune_prev_ms', 'telemetry_prev_ms', 'profile_prev_ms', 'record_prev_ms')


class _XrLockProxy:
    """把 XR 客户端的每次方法调用串行化。

    为什么需要（2026-10-06 真机查了大半夜的结论）
    ---------------------------------------------
    现象：遥操作跑一会儿后，**本进程内**的手柄数据整体冻结 —— 位姿逐位不变、
    grip 恒 0，于是"捏侧键没反应"；而同一时刻 PC 服务在正常收数据（日志 `NoPadding`
    帧流水没断）、头显和手柄都正常、旁路另起一个进程读 SDK 也正常。
    **重启遥操作进程立刻恢复** —— 这一条直接证明是本进程的 SDK 客户端被搞坏了，
    而不是头显侧停止发送。

    差异在于：遥操作里 **IK 线程和控制线程都会调 SDK**（控制线程在 `_apply_record_buttons`
    里读 B / 右摇杆 / Y），而旁路探测是单线程的 —— 单线程探测几十次、累计几百秒
    **一次都没冻结过**。`XrClient` 底下是 C++ SDK，不是线程安全的。

    修法：①所有调用串行化（这个代理）；②更彻底一点，把录制按键也挪到 IK 线程读、
    以快照形式发布给控制线程（见 `_sample_xr_health`），让实际只有一条线在碰 SDK。
    """

    def __init__(self, inner: Any, lock: "threading.RLock") -> None:
        self._inner = inner
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def _locked(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return _locked


class RebotB601DMHardwareController(
    ReturnToZeroMixin, JointShapingMixin, RecordingMixin, HardwareTeleopController
):
    def __init__(
        self,
        robot_urdf_path: str = config.DEFAULT_REAL_URDF_PATH,
        ee_frame: str = config.TCP_FRAME_NAME,
        manipulator_config: Optional[Dict[str, Dict[str, Any]]] = None,
        hw_yaml: Optional[str] = None,
        port: str = config.DEFAULT_ARM_PORT,
        scale_factor: float = config.DEFAULT_REAL_SCALE_FACTOR,
        arm_vlim: float | None = config.DEFAULT_VLIM,
        max_joint_step_deg: float = np.degrees(config.DEFAULT_MAX_JOINT_STEP_RAD),
        enable_gripper: bool = False,
        engage_gripper_motor: bool = True,
        R_headset_world: np.ndarray = R_HEADSET_TO_WORLD,
        visualize_placo: bool = False,
        control_rate_hz: int = config.DEFAULT_CONTROL_RATE_HZ,
        enable_log_data: bool = False,
        log_dir: str = config.DEFAULT_LOG_DIR,
        log_freq: float = 50,
        enable_camera: bool = False,
        camera_mode: str = "process",
        cameras: list | None = None,
        camera_serial: str = config.DEFAULT_CAMERA_SERIAL,
        camera_width: int = config.DEFAULT_CAMERA_WIDTH,
        camera_height: int = config.DEFAULT_CAMERA_HEIGHT,
        camera_fps: int = config.DEFAULT_CAMERA_FPS,
        enable_camera_depth: bool = False,
        enable_camera_compression: bool = True,
        camera_jpg_quality: int = 85,
        camera_global_time: bool = True,
        camera_lock_exposure: bool = False,
        return_duration: float = 2.0,
        enable_shaping: bool = True,
        enable_hold_transfer: bool = False,
        smooth_velocity_limit: bool = False,
        continuous_limit_guard: bool = False,
        ik_step_guard: bool = False,
        arm_vmax: list[float] | None = None,
        arm_amax: list[float] | None = None,
        arm_jmax: list[float] | None = None,
        arm_dynamic_friction_rate: float | None = None,
        arm_omega: float = config.SHAPER_OMEGA,
        shaper_vmax: float | None = config.DEFAULT_SHAPER_VMAX,
        mit_kp: float | list[float] = config.MIT_KP_DEFAULT,
        mit_kd: float = config.MIT_KD_DEFAULT,
        mit_ki: float = config.MIT_KI_DEFAULT,
        profile: bool = False,
        telemetry_path: str | None = None,
        tune_file: str | None = None,
        enable_record: bool = False,
        record_dir: str = config.DEFAULT_RECORD_DIR,
        task_text: str = "unspecified task",
        record_notes: str = "",
        feedback_batch: bool = False,
        feedback_timeout_ms: float = 4.,
        feedback_skew_ms: float = 2.,
        feedback_total_timeout_ms: float | None = None,
        feedback_sdk_hash: str | None = None,
    ):
        # Capability rejection precedes every camera/XR/serial constructor.
        protect_standard_streams()
        self.arm_vmax = None
        if arm_vmax is not None:
            limits = np.asarray(arm_vmax, dtype=float)
            if limits.shape != (6,) or not np.all(np.isfinite(limits) & (limits > 0)):
                raise ValueError('arm_vmax must contain six finite positive limits')
            self.arm_vmax = limits.tolist()
        if enable_record:require_recording_capacity(record_dir)
        from .feedback_acquisition import NativeFeedbackReader
        self._feedback_reader=(NativeFeedbackReader(timeout_s=feedback_timeout_ms/1000,
            maximum_skew_s=feedback_skew_ms/1000,expected_library_hash=feedback_sdk_hash,
            total_timeout_s=None if feedback_total_timeout_ms is None else feedback_total_timeout_ms/1000) if feedback_batch else None)
        if feedback_total_timeout_ms is not None and not feedback_batch:raise ValueError('Feedback retry requires ordered batch mode')
        if feedback_sdk_hash is not None and not feedback_batch:raise ValueError('Feedback SDK hash requires ordered batch mode')
        self._feedback_delivery_healthy=True
        self._feedback_last_frame=None
        self._feedback_fault_count=0
        self.hw_yaml = hw_yaml
        self.port = port
        self.arm_vlim = arm_vlim
        self.max_joint_step_rad = float(np.radians(max_joint_step_deg))
        self._ik_step_guard_enabled = bool(ik_step_guard)
        self._ik_guard_diagnostic = {}
        if self._ik_step_guard_enabled:
            if not np.isfinite(self.max_joint_step_rad) or self.max_joint_step_rad <= 0:
                raise ValueError('IK guard step must be finite and positive')
            if config.IK_VELOCITY_LIMIT is not None:
                raise ValueError('Adaptive IK guard requires global IK velocity limits disabled')
        self.enable_gripper = enable_gripper
        # ★ 夹爪电机是否参与使能（2026-10-07 加）。
        #   夹爪损伤 / 拆装 / 待修期间用 --no-gripper-motor：夹爪根本不让能，
        #   零力矩、可手推，避免它顶着卡死的机构憋着发热
        #   （历史上出过 MOS 过温锁存 status_code=12）。
        #   注意：关掉它必须同时关掉夹爪遥操作，否则会往"没使能的电机"下发。
        self.engage_gripper_motor = bool(engage_gripper_motor)
        if not self.engage_gripper_motor and enable_gripper:
            print("[B601-DM] ⚠️ --no-gripper-motor 与 --enable-gripper 冲突："
                  "已强制关闭夹爪遥操作")
            self.enable_gripper = False
        self.return_duration = float(return_duration)
        self.enable_shaping = bool(enable_shaping)
        # 遥操作**固定 MIT**（2026-11-03）：不再提供 POS_VEL 切换。
        # --arm-vlim 在 MIT 下就是整形器的速度上限；显式给了就覆盖 --shaper-vmax。
        # 否则默认用 --shaper-vmax（config.DEFAULT_SHAPER_VMAX = 0.9）。
        # 以前 arm_vlim 只传给 POS_VEL 分支、对整形器无效，--arm-vlim 0.3 实际不减速。
        self.shaper_vmax = float(arm_vlim) if arm_vlim is not None else shaper_vmax
        # ⚠️ 必须在 super().__init__() 之前赋值：基类构造里会调用 _robot_setup()，
        # 那里要用到它。（这个坑踩过一次：AttributeError 导致 MIT 启动直接崩）
        self.robot_control_mode = "mit"
        self.profile = bool(profile)
        self._prof_n = 0
        self._prof_sum = 0.0
        self._prof_max = 0.0
        self._prof_t0 = 0.0
        self._prof_err_sum = np.zeros(6)
        self._prof_err_max = np.zeros(6)
        self._prof_tau_max = np.zeros(6)
        # ---- 真机诊断遥测（逐拍落盘 + 实时抽动检测）----
        # 目的是"能发现问题"：`--profile` 每 5 s 才汇总一次，抓不到"到一个新位置抽 3 下"
        # 和"慢速拖动时嗡嗡响"这类高频小幅值现象，所以这里 50 Hz 全量记录。
        self.telemetry_path = telemetry_path
        self.tune_file = tune_file
        self._tele_fh = None
        self._tele_n = 0
        self._post_stage_ms = {}
        self._tele_hist_q: list[np.ndarray] = []
        self._tele_hist_tau: list[np.ndarray] = []
        self._tele_hist_t = []
        self._tele_last_warn_ns = 0
        self._tune_mtime = 0.0
        self._tune_last_check = 0.0
        self._last_q_target: Optional[np.ndarray] = None
        self._last_gripper_meas: float = float("nan")
        self._last_gripper_tau: float = float("nan")
        self._monitor_window = 1.0     # s，抽动检测滑窗
        self._monitor_hz_min = 4.0     # Hz，低于此频率不算"嗡鸣/抽动"
        self.enable_record = bool(enable_record)
        self.record_dir = record_dir
        self.task_text = task_text
        self.record_notes = record_notes

        self.camera_serial = camera_serial
        self.camera_width = camera_width
        self.camera_height = camera_height
        # "process"=采集在独立进程（根治 GIL 争用，默认）；"inproc"=老路径
        self.camera_mode = camera_mode
        # ★ 多相机（2026-10-10）：cameras=[{serial,width,height,fps,mount,rotate}, ...]
        #   每台相机一个**独立子进程**（各自 GIL）——实测两台同时跑仍为零丢帧，
        #   而同进程双线程会因 GIL 争用丢帧（见 scripts/measure_dual_camera.py）。
        #   不传 cameras 时，用上面的单相机参数合成一条（完全向后兼容）。
        self.camera_specs = list(cameras) if cameras else [
            {"serial": camera_serial, "width": camera_width, "height": camera_height,
             "fps": camera_fps, "mount": "base", "rotate": 0}
            if enable_camera else {}
        ]
        self.camera_interfaces: list = []
        self.camera_fps = camera_fps
        self.enable_camera_depth = enable_camera_depth
        self.enable_camera_compression = enable_camera_compression
        self.camera_jpg_quality = camera_jpg_quality
        self.camera_global_time = camera_global_time
        self.camera_lock_exposure = camera_lock_exposure

        self.robot: Optional[RebotB601DMInterface] = None
        self._q_meas: Optional[np.ndarray] = None
        self._vel_meas: Optional[np.ndarray] = None
        self._torq_meas: Optional[np.ndarray] = None
        self._gripper_meas: Optional[np.ndarray] = None
        self._gripper_vel: Optional[np.ndarray] = None
        self._gripper_torq: Optional[np.ndarray] = None
        # 夹持力限制器的"持续无进展"计时（见 _limit_gripper_force）
        self._gripper_stall_t: float = 0.0
        self._gripper_stall_ref: Optional[float] = None
        self._gripper_stall_sign: float = 0.0
        # 力矩阈值接触检测（2026-11-04）
        self._gripper_contact_t: float = 0.0
        self._gripper_contact: bool = False
        self._gripper_monitor = GripperMonitor(config.GRIPPER_OPEN_RAD, config.GRIPPER_CLOSED_RAD)
        self._obs_ee_pos: Optional[np.ndarray] = None
        self._obs_ee_quat: Optional[np.ndarray] = None
        # IK 本拍正在追的目标末端位姿（由 IK 线程写，控制线程只读）
        self._ik_target_pos: Optional[np.ndarray] = None
        self._ik_target_quat: Optional[np.ndarray] = None
        # 「保持」用的固定目标：接合时持续更新，松开侧键后**冻结**。
        # 不能用实时实测位置当目标——那样位置误差恒为 0、电机不出力，
        # 手臂会被重力拉着掉回零位（实测发生过，还撞到限位嗡嗡响）。
        self._hold_target: Optional[np.ndarray] = None
        self._stop_reference: Optional[np.ndarray] = None
        self._was_following = False
        self._tracking_motion_requested = False
        self._last_control_dt: float = 1.0 / max(control_rate_hz, 1)
        self._last_cmd_ns: Optional[int] = None
        self._joint_idx: Dict[str, int] = {}
        # 独立的 FK 模型：只给控制线程算「动作侧末端位姿」用。
        # 不能复用 self.placo_robot —— IK 线程在并发读写它，会有竞争。
        self._fk_robot: Optional[placo.RobotWrapper] = None
        self._fk_idx: Dict[str, int] = {}
        self._ik_joint_target = None
        self._frozen = False
        self._prev_a_button = False
        self._prev_x_button = False
        self._started = False
        # --- XR 心跳看门狗（2026-10-06 真机踩到"假连接"后补）--------------
        # 现象：PC 服务与头显都正常（旁路 SDK 能读到 grip=1.0），但**本进程内的
        # SDK 客户端**数据不再更新 —— 手柄怎么捏都是 0，程序却毫无反应，
        # 看起来就像"A 键回零之后再也无法遥操作"。
        # 对策：跟住手柄位姿，只要它长时间**逐位不变**就说明流断了，报警；
        # 同时把 grip 和"位姿静止时长"写进遥测 CSV，事后能一眼定性。
        self._xr_grip_val: float = float("nan")
        self._xr_a_val: float = 0.0
        # 录制按键（B / 右摇杆按下 / Y）的快照：由 IK 线程每拍更新，
        # 控制线程只读这里 —— 见 _XrLockProxy 的说明。
        self._xr_buttons: Dict[str, bool] = {
            "B": False, "right_axis_click": False, "Y": False,
        }
        self._xr_pose_prev: Optional[np.ndarray] = None
        self._xr_last_change_t: float = time.monotonic()
        self._xr_stale_s: float = 0.0
        self._xr_warn_t: float = 0.0
        self._xr_reinit_t: float = 0.0
        self.enable_xr_reinit: bool = bool(os.environ.get("REBOT_XR_REINIT", ""))
        # 电机温度（IK 线程写、控制线程读）；出厂过温保护 100°C
        self._t_mos: Optional[np.ndarray] = None
        self._t_rotor: Optional[np.ndarray] = None
        self._temp_warn_t: float = 0.0

        super().__init__(
            robot_urdf_path=robot_urdf_path,
            # TCP 写在 URDF 里（gripper_tcp），这里按**实际的** urdf 解析：
            # 换 URDF（柔性夹爪 / 硬指片 / 以后别的末端）就自动换末端控制点。
            manipulator_config=manipulator_config or config.ee_manipulator_config(robot_urdf_path, ee_frame=ee_frame),
            R_headset_world=R_headset_world,
            floating_base=False,
            scale_factor=scale_factor,
            visualize_placo=visualize_placo,
            control_rate_hz=control_rate_hz,
            enable_log_data=enable_log_data,
            log_dir=log_dir,
            log_freq=log_freq,
            enable_camera=enable_camera,
            camera_fps=camera_fps,
            q_init=config.Q_INIT,
        )

        # SDK 客户端串行化：IK 线程和控制线程都会调它（详情见 _XrLockProxy）
        self.xr_client = _XrLockProxy(self.xr_client, threading.RLock())
        self.solver.enable_joint_limits(True)
        # QP 数值阻尼：奇异位形附近让 IK 解更连续（代价见 config 里的离线数据）
        if config.IK_QP_REGULARIZATION > 0.0:
            self.solver.problem.regularization = float(config.IK_QP_REGULARIZATION)
            print(f"[B601-DM] QP 数值阻尼 = {config.IK_QP_REGULARIZATION}")
        # IK 正则化：抑制伸展姿态下"IK 解逐拍跳变 ±10~18°"（见 config 里的说明）。
        # 上游示例里这行是被注释掉的，这里按需打开；权重 0 时完全保持上游行为。
        if config.IK_REGULARIZATION_WEIGHT > 0.0:
            self.solver.add_kinetic_energy_regularization_task(
                float(config.IK_REGULARIZATION_WEIGHT)
            )
            print(f"[B601-DM] IK 正则化已开启：weight={config.IK_REGULARIZATION_WEIGHT}")
        if self._ik_step_guard_enabled:
            from .ik_step_guard import IKStepGuard
            self.solver = IKStepGuard(self.solver, self.placo_robot,
                                      config.ARM_JOINT_NAMES, config.ARM_LOWER,
                                      config.ARM_UPPER, self.max_joint_step_rad)
        self._init_return_to_zero(duration=return_duration)
        self._init_shaper(self.arm_vlim, enabled=self.enable_shaping, shaper_vmax=self.shaper_vmax)
        # ★ 共享低层控制器：采集与推理都走它，保证两侧完全一致
        self.joint_controller = JointController(
            len(config.ARM_JOINT_NAMES),
            vmax=self.arm_vmax if self.arm_vmax is not None else (self.shaper_vmax or config.DEFAULT_SHAPER_VMAX),
            kp=mit_kp, kd=mit_kd, ki=mit_ki,
            use_shaper=self.enable_shaping,
            enable_hold_transfer=enable_hold_transfer,
            smooth_velocity_limit=smooth_velocity_limit,
            continuous_limit_guard=continuous_limit_guard,
            amax=arm_amax, jmax=arm_jmax,
            dynamic_friction_rate=arm_dynamic_friction_rate,
            omega=arm_omega,
            joint_lower=config.ARM_LOWER, joint_upper=config.ARM_UPPER,
        )
        # ★ 夹爪专用控制器：vmax/amax 比手臂高得多（要"极短时间"完成开合），
        #   但仍然限加速度——MIT 没有 vlim，不限就会高速撞限位/物体。
        self.gripper_controller = JointController(
            1,
            vmax=config.GRIPPER_VMAX, amax=config.GRIPPER_AMAX, jmax=config.GRIPPER_JMAX,
            omega=config.GRIPPER_OMEGA,
            substeps=config.GRIPPER_SUBSTEPS,
            kp=config.GRIPPER_MIT_KP, kd=config.GRIPPER_MIT_KD, ki=config.GRIPPER_MIT_KI,
            tau_max=np.array([config.GRIPPER_TMAX]),
            # Arm friction identification is not a gripper calibration. Its
            # residual opening torque can push beyond the taught endpoint.
            friction_comp=False,
            use_shaper=True,
        )
        if self._q_meas is not None:
            self._sync_shaper(self._q_meas)

    # ------------------------------------------------------------------ 硬件初始化
    def _robot_setup(self):
        """连接机械臂（不使能、不运动）。基类 run() 会二次调用，这里幂等。"""
        if self.robot is not None and self.robot._connected:
            return
        self.robot = RebotB601DMInterface(
            hw_yaml=self.hw_yaml,
            port=self.port,
            arm_vlim=self.arm_vlim,
            max_joint_step_rad=self.max_joint_step_rad,
            control_mode="mit",
            engage_gripper_motor=self.engage_gripper_motor,
            feedback_reader=getattr(self,'_feedback_reader',None),
        )
        self.robot.connect()
        pos, vel, torq = self.robot.read_state()
        self._feedback_last_frame=getattr(self.robot,'last_feedback_frame',None)
        self._feedback_delivery_healthy=True
        self._q_meas = np.asarray(pos[:6], dtype=np.float64)
        self._vel_meas = np.asarray(vel[:6], dtype=np.float64)
        self._torq_meas = np.asarray(torq[:6], dtype=np.float64)
        self._gripper_meas = np.asarray(pos[6:], dtype=np.float64)
        self._gripper_vel = np.asarray(vel[6:], dtype=np.float64)
        self._gripper_torq = np.asarray(torq[6:], dtype=np.float64)
        # 电机温度（只读）。2026-10-06 操作者反馈"J2 烫手"，从此有数字可查。
        # DM 出厂过温保护 OT_Value = 100°C；这里 70°C 就先提醒。
        try:
            self._t_mos, self._t_rotor = self.robot.read_temperatures()
        except Exception:  # noqa: BLE001
            self._t_mos, self._t_rotor = None, None

    def _placo_setup(self):
        # 为什么要绕一下抓 manipulability 任务：上游 `_placo_setup` 把它建成了
        # **局部变量**（`manipulability = self.solver.add_manipulability_task(...)`），
        # 外部拿不到引用，而 `KinematicsSolver` 也没有"按名字取任务"的接口。
        # 这里在调用上游期间临时挂钩子接收返回值，**finally 里一定还原**；
        # 钩子只在 __init__ 期间、线程还没起来时生效。
        captured: list = []
        original = placo.KinematicsSolver.add_manipulability_task

        def _spy(solver_self, *args, **kwargs):
            task = original(solver_self, *args, **kwargs)
            captured.append(task)
            return task

        placo.KinematicsSolver.add_manipulability_task = _spy
        try:
            super()._placo_setup()
        finally:
            placo.KinematicsSolver.add_manipulability_task = original

        # Dedicated real-arm candidates may replace the secondary objective;
        # ordinary hardware and simulation behavior is unchanged here.
        self._manipulability_tasks = tuple(captured)

        want = float(config.IK_MANIPULABILITY_WEIGHT)
        for task in captured:
            try:
                task.configure(task.name, "soft", want)
            except Exception:  # noqa: BLE001
                pass
        if captured:
            print(f"[B601-DM] manipulability 权重 = {want}（上游默认 1e-2）")

        # IK 速度限位（placo 原生约束）：抑制"分支翻转"造成的目标瞬移。
        # URDF 自带的限速是 50/200 rad/s（等于没有），这里按 config 覆盖手臂 6 个关节。
        if config.IK_VELOCITY_LIMIT is not None:
            self.solver.enable_velocity_limits(True)
            model = self.placo_robot.model
            for name in config.ARM_JOINT_NAMES:
                j = model.joints[model.getJointId(name)]
                model.velocityLimit[j.idx_v] = float(config.IK_VELOCITY_LIMIT)
            print(f"[B601-DM] IK 速度限位 = {config.IK_VELOCITY_LIMIT} rad/s")

        self._joint_idx = config.joint_offsets(self.placo_robot)

        # 独立 FK 模型（基座固定为原点，身份四元数）
        self._fk_robot = placo.RobotWrapper(self.robot_urdf_path)
        self._fk_idx = config.joint_offsets(self._fk_robot)
        # 自由基座的 q 顺序是 [x,y,z, qx,qy,qz,qw]，身份四元数 w 在最后一位
        self._fk_robot.state.q[:] = 0.0
        self._fk_robot.state.q[:7] = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64)

        # 用实测关节角初始化模型，并把 IK 目标对齐到当前末端位姿，
        # 这样上电/启动瞬间不会产生跳变。
        if self._q_meas is not None:
            for i, name in enumerate(config.ARM_JOINT_NAMES):
                self.placo_robot.state.q[self._joint_idx[name]] = float(self._q_meas[i])
            self.placo_robot.update_kinematics()
            self.sync_end_effector_poses_to_placo_tasks()
            print(f"[B601-DM] IK 目标已对齐当前位姿，关节角(deg): {np.degrees(self._q_meas).round(2).tolist()}")

    def _camera_info_list(self) -> list:
        """每台相机的元数据，写进该集 attrs（事后能知道数据是哪几路、什么配置、
        以及**每台相机**的实测健康状态，比如实际 fps / 丢帧 / 环溢出）。
        多相机时两路都要有，否则训练时不知道第二路是什么、装在哪。
        """
        specs = [c for c in self.camera_specs if c]
        cams = getattr(self, "camera_interfaces", None) or ([self.camera_interface] if self.camera_interface else [])
        out = []
        for i, c in enumerate(specs):
            cam = cams[i] if i < len(cams) else None
            st = dict(getattr(cam, "status", {}) or {})
            out.append({
                "name": c.get("mount") or c.get("serial"),
                "serial": c.get("serial"),
                "width": c.get("width"), "height": c.get("height"), "fps": c.get("fps"),
                "mount": c.get("mount", "?"), "rotate": c.get("rotate", 0),
                "capture": self.camera_mode,
                "camera_health": st,
                "global_time_requested": self.camera_global_time,
                "global_time_applied": st.get("global_time_applied", None),
                "global_time_error": st.get("global_time_error", ""),
                "exposure_locked": st.get("exposure_locked", False),
                "extrinsics_note": "待标定：相机相对机器人底座/末端的外参",
            })
        return out

    def _initialize_camera(self):
        if self.camera_interface is not None:
            return
        if not self.enable_camera:
            self.camera_interface = None
            return
        # ---- 多相机（>=2 台）：每台一个独立子进程 ----
        specs = [c for c in self.camera_specs if c]
        if len(specs) > 1 and self.camera_mode == "process":
            print(f"[B601-DM] 初始化 {len(specs)} 台相机（每台一个独立进程）...")
            for c in specs:
                try:
                    cam = CameraProcess(serial=c["serial"], width=c.get("width", 1280),
                                        height=c.get("height", 720), fps=c.get("fps", 30),
                                        jpg_quality=self.camera_jpg_quality,
                                        rotate=int(c.get("rotate", 0)))
                    cam.start()
                    self.camera_interfaces.append(cam)
                    if self.camera_interface is None:
                        self.camera_interface = cam      # 兼容旧的单相机引用
                    print(f"  ✅ {c['serial']} {c.get('width')}x{c.get('height')}@"
                          f"{c.get('fps')}（{c.get('mount','?')}）")
                except Exception as e:  # noqa: BLE001
                    print(f"  ❌ {c['serial']} 启动失败：{type(e).__name__}: {e}")
                    for started_cam in self.camera_interfaces:
                        started_cam.stop()
                    self.camera_interfaces = []
                    self.camera_interface = None
                    raise RuntimeError("配置的相机未全部就绪，禁止启动遥操采集") from e
            from .camera_startup import verify_camera_streams
            try:
                for started_cam in self.camera_interfaces:
                    started_cam.prepare_stream()
                self._camera_startup_report = verify_camera_streams(
                    self.camera_interfaces,
                    diagnostic_path=Path(__file__).resolve().parents[1] / 'logs' /
                        f'camera_startup_{time.monotonic_ns()}.jsonl')
            except Exception:
                for started_cam in self.camera_interfaces:
                    started_cam.stop()
                self.camera_interfaces = []
                self.camera_interface = None
                raise
            print(f"[相机验收] 持续出帧通过（无曝光配对门槛）：{self._camera_startup_report}")
            return
        if self.camera_mode == "process":
            # ★ 采集跑在**独立单线程进程**里：主进程有多少线程都抢不到它的 GIL，
            #   单帧占用稳定在 ~4.6 ms（隔离实测），不再随主进程负载漂移。
            print("[B601-DM] 初始化 RealSense（独立进程模式）...")
            try:
                self.camera_interface = CameraProcess(
                    serial=self.camera_serial,
                    width=self.camera_width,
                    height=self.camera_height,
                    fps=self.camera_fps,
                    jpg_quality=self.camera_jpg_quality,
                    rotate=(int(self.camera_specs[0].get("rotate", 0))
                            if self.camera_specs else 0),
                )
                self.camera_interface.start()
                print("[B601-DM] 相机进程已就绪。")
            except Exception as e:  # noqa: BLE001
                print(f"[B601-DM] ❌ 相机进程启动失败：{e}")
                self.camera_interface = None
                raise RuntimeError("相机未就绪，禁止启动遥操采集") from e
            return
        if self.enable_record and not self.enable_camera_compression:
            # 采样节拍是"相机新帧驱动"，而一行的图像列存的是 JPEG 字节。
            # 压缩关掉 -> _grab_camera_frames() 返回空 -> 一行都写不出来（静默空数据集）。
            print("[录制] 采样按相机新帧走，需要 JPEG 压缩；已忽略 enable_camera_compression=False")
            self.enable_camera_compression = True
        print("[B601-DM] 初始化 RealSense ...")
        try:
            self.camera_interface = RealSenseCamera(
                serial=self.camera_serial,
                width=self.camera_width,
                height=self.camera_height,
                fps=self.camera_fps,
                rotate=(int(self.camera_specs[0].get("rotate", 0))
                        if self.camera_specs else 0),
                enable_depth=self.enable_camera_depth,
                enable_compression=self.enable_camera_compression,
                jpg_quality=self.camera_jpg_quality,
                enable_global_time=self.camera_global_time,
                lock_exposure=self.camera_lock_exposure,
            )
            self.camera_interface.start()
            print("[B601-DM] RealSense 初始化成功。")
        except Exception as e:  # noqa: BLE001
            print(f"[B601-DM] RealSense 初始化失败：{e}")
            self.camera_interface = None

    def _start_hardware(self):
        """使能电机（在 XR 已就绪之后调用）。"""
        jc = self.joint_controller
        print(
            f"\n[B601-DM] 控制模式 = **MIT**（位置 + 速度 + kp/kd + 力矩前馈）\n"
            f"  增益：kp={jc.kp.tolist()}  kd={jc.kd.tolist()}  ki={jc.ki[0]:g}\n"
            f"  承重保持交接={'候选开启（待实机验证）' if jc.enable_hold_transfer else '关闭（基线）'}\n"
            f"  速度边界整形={'提前收加速度（候选）' if jc.smooth_velocity_limit else '原版'}\n"
            f"  手臂实际 amax={jc.shaper.amax.tolist()} jmax={jc.shaper.jmax.tolist()} omega={jc.shaper.omega.tolist()}\n"
            f"  动摩擦前馈变化率={jc.dynamic_friction_rate if jc.dynamic_friction_rate is not None else '原版无斜率限制'} N·m/s\n"
            f"  摩擦前馈={'开' if jc.friction_comp else '关'}"
            f"（ke={jc.friction_ke:g} kv={jc.friction_kv:g}），"
            f"重力前馈={jc.gravity_ff_scale:g}\n"
            f"  J1–J6速度上限（整形器）={jc.shaper.vmax.tolist()} rad/s，"
            f"单步限幅={np.degrees(self.max_joint_step_rad):.1f} deg/帧\n"
            f"  参考整形={'开' if self.enable_shaping else '关'}："
            f"amax={jc.shaper.amax.tolist()} rad/s²，"
            f"jmax={jc.shaper.jmax.tolist()} rad/s³，"
            f"ω={jc.shaper.omega.tolist()} rad/s\n"
            "  请保持 1 米安全距离，手放在电源开关上。\n"
            "  捏住右手侧键才会跟随手柄；A = 平滑回零位，X = 冻结。\n"
        )
        # MIT 下必须把真实增益传进去——零增益会让手臂在使能瞬间掉下去
        self.robot.enable(
            mit_gains=(self.joint_controller.kp.copy(), float(self.joint_controller.kd[0])),
        )
        pos, vel, torq = self.robot.read_state()
        self._q_meas = np.asarray(pos[:6], dtype=np.float64)
        self._vel_meas = np.asarray(vel[:6], dtype=np.float64)
        self._torq_meas = np.asarray(torq[:6], dtype=np.float64)
        self._gripper_meas = np.asarray(pos[6:], dtype=np.float64)
        self._gripper_vel = np.asarray(vel[6:], dtype=np.float64)
        self._gripper_torq = np.asarray(torq[6:], dtype=np.float64)
        self._sync_shaper(self._q_meas)
        # ★ 初始化共享控制器与「保持目标」：使能后目标 = 当前位置，
        #   之后不接合侧键就一直发这个固定目标（原地撑住），不跟着实测跑。
        self.joint_controller.reset(self._q_meas)
        # 与手臂一样，从实测位置起步。未 reset 的整形器会把第一条目标
        # 直接当作初始位置，绕过速度/加速度限制（重启时尤其危险）。
        if self._gripper_meas.size:
            self.gripper_controller.reset(self._gripper_meas.copy())
        self._hold_target = self._q_meas.copy()
        self._reset_gripper_stall()
        self._started = True

    def _return_actual_max(self) -> float:
        """回零完成判据用：实测关节角偏离零位的最大值 (rad)。"""
        if self._q_meas is None:
            return 0.0
        return float(np.max(np.abs(self._q_meas)))

    def _read_hardware_feedback(self):
        """Control-thread owner: acquire one feedback snapshot per command tick."""
        if self.robot is None or not self._started:
            return
        read_start_ns = time.monotonic_ns()
        self._feedback_attempt_start_ns=read_start_ns
        try:pos, vel, torq = self.robot.read_state()
        finally:self._feedback_attempt_end_ns=time.monotonic_ns()
        read_end_ns = self._feedback_attempt_end_ns
        self._feedback_last_frame=getattr(self.robot,'last_feedback_frame',None)
        self._feedback_delivery_healthy=True
        # These are decoded motor-cache fields, not extra serial requests.
        # Refresh them here; keeping only the constructor reading made every
        # later temperature warning and CSV sample use a stale startup value.
        try:
            self._t_mos, self._t_rotor = self.robot.read_temperatures()
        except Exception:  # noqa: BLE001
            self._t_mos, self._t_rotor = None, None
        self._q_meas = np.asarray(pos[:6], dtype=np.float64)
        self._vel_meas = np.asarray(vel[:6], dtype=np.float64)
        self._torq_meas = np.asarray(torq[:6], dtype=np.float64)
        self._gripper_meas = np.asarray(pos[6:], dtype=np.float64)
        self._gripper_vel = np.asarray(vel[6:], dtype=np.float64)
        self._gripper_torq = np.asarray(torq[6:], dtype=np.float64)

        # The dedicated FK model belongs to control, while Placo's solver model
        # belongs to IK. Never overwrite solver state from the feedback reader.
        grip = float(config.gripper_motor_rad_to_travel(float(self._gripper_meas[0]))) if len(self._gripper_meas) else float("nan")
        ee_pos, ee_quat = self._fk_ee_pose(self._q_meas, grip)
        if ee_pos is None:
            raise RuntimeError("实测 FK 模型未初始化，拒绝发布无效反馈快照")
        self._obs_ee_pos = ee_pos.copy()
        self._obs_ee_quat = ee_quat.copy()
        # Publish one immutable-by-convention snapshot to the recording thread.
        # These are host read boundaries, not motor/CAN hardware sample times.
        self._feedback_record_snapshot = {
            "sequence": getattr(self, "_feedback_sequence", 0) + 1,
            "read_start_ns": read_start_ns, "read_end_ns": read_end_ns,
            "obs": {
                "qpos": np.r_[self._q_meas, grip].copy(),
                "qvel": np.r_[self._vel_meas, self._gripper_vel[:1]].copy(),
                "qtau": np.r_[self._torq_meas, self._gripper_torq[:1]].copy(),
                "ee_pos": self._obs_ee_pos.copy(), "ee_quat": self._obs_ee_quat.copy(),
                "gripper": [grip],
                "gripper_motor_rad": self._gripper_meas[:1].copy(),
                "gripper_motor_vel": self._gripper_vel[:1].copy(),
                "gripper_motor_tau": self._gripper_torq[:1].copy(),
            },
        }
        self._feedback_sequence = self._feedback_record_snapshot["sequence"]

    def _update_robot_state(self):
        """IK consumes a published snapshot; it never polls the motor bus."""
        feedback = getattr(self, "_feedback_record_snapshot", None)
        if feedback is None:
            return
        measured = feedback["obs"]["qpos"][:6]
        for i, name in enumerate(config.ARM_JOINT_NAMES):
            self.placo_robot.state.q[self._joint_idx[name]] = float(measured[i])
        self.placo_robot.update_kinematics()

        # ---- IK 初值改用「上一拍的 IK 目标」(warm start) ----------------------
        # 为什么：原来每拍把 placo 置为**实测关节角**再求解，而伸展姿态下实测会
        # 落后目标 20~40°，于是每拍的初值都不同 → 求解器收敛到不同的局部解
        # （肘上/肘下）→ `qik` 逐拍跳 ±10~18°，表现为"夹爪往前伸并下探时突然抖一下"。
        #
        # 离线实测（`/tmp/ik_jump_test.py`，前伸 0.42m + 下探 0.30m + 手抖 4mm +
        # 实测滞后 tau=0.18s，400 拍）：
        #   实测做初值： 最大单拍跳变 8.88°， >3° 的拍 1 次
        #   上一拍解做初值： 最大 2.74°， >3° 的拍 0 次
        # 顺带试过并否决：placo 动能正则化（连 1e-7 都直接 QPError NaN）；
        #   去掉 manipulability 任务（跳变反而从 1 次涨到 19 次，说明它有用）。
        #
        # Actual observation FK was already computed on control's independent
        # model. Warm-starting this solver cannot contaminate recorded obs/*.
        # 回零期间不改（那段时间 placo 由回零轨迹接管），回零结束后由
        # `_finish_return_to_zero` 把 `_last_q_target` 置空，避免拿回零前的旧解当初值。
        if self._last_q_target is not None and not self._returning:
            for i, name in enumerate(config.ARM_JOINT_NAMES):
                self.placo_robot.state.q[self._joint_idx[name]] = float(self._last_q_target[i])
            self.placo_robot.update_kinematics()

    def _finish_return_to_zero(self) -> None:
        super()._finish_return_to_zero()
        # 回零后机械臂停在零位附近，与回零前的 IK 解可能差很远；
        # 置空让下一拍的求解从实测值重新起步，而不是从旧解 warm start。
        self._last_q_target = None

    def _get_link_pose(self, link_name: str):
        """XR reference uses measured FK, independently of the IK warm start."""
        ee = self.manipulator_config["right_arm"]["link_name"]
        feedback = getattr(self, "_feedback_record_snapshot", None)
        if link_name == ee and feedback is not None:
            return feedback["obs"]["ee_pos"].copy(), feedback["obs"]["ee_quat"].copy()
        if (link_name == ee and self._obs_ee_pos is not None
                and self._obs_ee_quat is not None):
            return self._obs_ee_pos.copy(), self._obs_ee_quat.copy()
        return super()._get_link_pose(link_name)

    def _process_xr_pose(self, xr_pose, src_name):
        delta_xyz, delta_rot = super()._process_xr_pose(xr_pose, src_name)
        if src_name == "right_arm":
            # Small tracking noise or pressing the clutch alone must not unload
            # the held arm. No gains or motor limits are changed here.
            self._tracking_motion_requested = (
                np.linalg.norm(delta_xyz) > 0.002
                or np.linalg.norm(delta_rot) > np.radians(1.0)
            )
        return delta_xyz, delta_rot

    def _pre_ik_update(self):
        # A 键由 ReturnToZeroMixin._update_ik 处理；这里用 X 键做冻结
        x_button = self.xr_client.get_button_state_by_name("X")
        if x_button and not self._prev_x_button:
            if self._frozen and (not getattr(self,'_mit_delivery_healthy',True)
                                 or not getattr(self,'_feedback_delivery_healthy',True)):
                print('[反馈/发送故障] 完整反馈或指令提交尚未恢复，继续带支撑冻结。',flush=True)
                self._prev_x_button=x_button
                return
            self._frozen = not self._frozen
            print(f"[B601-DM] {'已冻结（保持当前姿态）' if self._frozen else '已解除冻结'}")
        self._prev_x_button = x_button

    def _sample_xr_health(self) -> None:
        """每拍采一次 XR 健康度：grip 数值 + 手柄位姿"多久没变过"。

        为什么需要：手柄数据流会**半死**（见 README「Pico 数据流会半死」）。
        半死时 PC 服务和头显连接看起来都正常，只有**本进程内的 SDK 客户端**
        不再更新，于是 `grip` 恒为 0、手臂永远不跟随，而程序一声不吭。
        2026-10-06 真机上就是这么表现成"按 A 回零后再也无法遥操作"的。
        """
        try:
            pose = np.asarray(self.xr_client.get_pose_by_name("right_controller"),
                              dtype=np.float64).reshape(-1)
            self._xr_grip_val = float(
                self.xr_client.get_key_value_by_name(
                    self.manipulator_config["right_arm"]["control_trigger"]
                )
            )
            self._xr_a_val = float(bool(self.xr_client.get_button_state_by_name("A")))
            # 录制按键也在这个线程读，发布成快照给控制线程 —— 见 _XrLockProxy
            self._xr_buttons = {
                "B": bool(self.xr_client.get_button_state_by_name("B")),
                "right_axis_click": bool(self.xr_client.get_button_state_by_name("right_axis_click")),
                "Y": bool(self.xr_client.get_button_state_by_name("Y")),
            }
        except Exception:  # noqa: BLE001
            self._xr_grip_val = float("nan")
            return

        now = time.monotonic()
        if (self._xr_pose_prev is None
                or pose.shape != self._xr_pose_prev.shape
                or not np.all(np.isfinite(pose))
                or float(np.max(np.abs(pose - self._xr_pose_prev))) > 1e-6):
            self._xr_pose_prev = pose
            self._xr_last_change_t = now
        self._xr_stale_s = now - self._xr_last_change_t

        # ★ 2026-10-08 修正判据：**"位姿不变"不等于"流断了"**。
        #   用户实测：手柄静止放在桌上时，Pico 本来就不回传数据，位姿当然不变。
        #   所以旧判据（只看位姿是否逐位变化）会把"正常静止"误报成冻结 ——
        #   当天十几次告警里相当一部分是误报。
        #   新判据：**以数据/连接是否真的在推进为准**，三个信号任一在动就算活着：
        #     ① 位姿发生变化   ② SDK 的数据时间戳推进   ③ PC 服务上还有到设备的连接
        #   只有三个都不动，才认为真的断了。
        alive = self._xr_stale_s <= 0.6
        if not alive:
            alive = self._xr_probe_liveness()
            if alive:
                self._xr_last_change_t = now      # 数据在流，只是值没变 -> 重置计时
                self._xr_stale_s = 0.0

        # 两级判据（2026-10-08）：
        #   ① 连"连接"都没了  -> 真掉线，5 s 一次强告警
        #   ② 还有连接但位姿不变 -> 很可能是**手柄静止**（Pico 静止时不回传），
        #      降级成 30 s 一次的提示，不再冒充故障。
        #   （注意：PC 服务会留着几小时前的僵尸连接，所以"有连接"不能反证数据在流。）
        if not alive:
            if not self._pc_service_has_peer():
                if now - self._xr_warn_t > 5.0:
                    self._xr_warn_t = now
                    print(f"[XR] ❌ 已 {self._xr_stale_s:.1f}s 收不到 XR 数据，"
                          f"且 PC 服务(63901) 上**没有到设备的连接** —— 头显掉线了。"
                          f"检查头显是否开机/应用是否在前台，必要时重启 PC 服务后重连。")
            elif now - self._xr_warn_t > 30.0:
                self._xr_warn_t = now
                print(f"[XR] 提示：位姿已 {self._xr_stale_s:.0f}s 未更新"
                      f"（手柄静止时 Pico 本来就不回传，属正常；"
                      f"若机械臂不跟手，先拿起来晃一下再说）")
        # 就地重初始化默认**关闭**：它只是"把问题藏起来"，不能当修法。
        # 等真因定位清楚再决定要不要开（见 _maybe_reinit_xr 的 docstring）。
        if self.enable_xr_reinit:
            self._maybe_reinit_xr()

    _XR_SVC_PORT_HEX = "F99D"  # 63901，XRoboToolkit PC Service

    def _xr_probe_liveness(self) -> bool:
        """位姿不变时，判断"是不是数据其实还在流"。三个信号任一成立即为活着。

        背景（2026-10-08 用户实测）：手柄静止放在桌上时 Pico **本来就不回传**，
        位姿当然逐位不变 —— 所以"位姿不变"不能当作"流断了"。
        判据改为：
          ① SDK 的数据时间戳在推进（若该接口可用）
          ② PC 服务(63901) 上还存在到设备的 ESTABLISHED 连接
        """
        try:
            ts = int(self.xr_client.get_timestamp_ns())
        except Exception:  # noqa: BLE001
            ts = 0
        prev = getattr(self, "_xr_ts_prev", None)
        self._xr_ts_prev = ts
        if ts and prev is not None and ts != prev:
            return True
        return self._pc_service_has_peer()

    def _pc_service_has_peer(self) -> bool:
        """PC Service 端口上是否还有 ESTABLISHED 连接（直接读 /proc/net/tcp*）。"""
        for path in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                with open(path) as fh:
                    next(fh, None)
                    for line in fh:
                        parts = line.split()
                        if len(parts) < 4:
                            continue
                        local, state = parts[1], parts[3]
                        if state == "01" and local.endswith(":" + self._XR_SVC_PORT_HEX):
                            return True
            except OSError:
                continue
        return False

    def _maybe_reinit_xr(self) -> None:
        """数据长时间冻结时，**在本进程内**重新初始化 SDK 客户端。

        依据（2026-10-06 真机）：出现"手柄数据整体冻结、捏侧键没反应"之后，
        **重启遥操作进程立刻恢复** —— 说明坏掉的是本进程里的 SDK 客户端状态，
        而不是头显侧停止发送（否则重启我们这边不可能修好）。
        既然如此，就地 `close()` + `init()` 应该也能救回来，比让操作者
        停一次遥操作划算得多。

        限速：每 20 s 最多尝试一次；只在冻结超过 3 s 时动手，避免反复折腾。
        期间机械臂由控制线程继续保持在原位，不会乱动。
        """
        now = time.monotonic()
        if self._xr_stale_s < 3.0 or now - self._xr_reinit_t < 20.0:
            return
        inner = getattr(self.xr_client, "_inner", None)
        lock = getattr(self.xr_client, "_lock", None)
        if inner is None or lock is None:
            return
        self._xr_reinit_t = now
        print(f"[XR] ♻️ 手柄数据已冻结 {self._xr_stale_s:.1f}s，就地重新初始化 SDK 客户端…")
        try:
            with lock:  # 与其它线程的 SDK 调用互斥
                inner.close()
                time.sleep(0.3)
                xrt.init()
            self._xr_pose_prev = None
            self._xr_last_change_t = time.monotonic()
            print("[XR] ♻️ 重初始化完成（若数据仍不动，请重启遥操作）")
        except Exception as e:  # noqa: BLE001
            print(f"[XR] ♻️ 重初始化失败：{type(e).__name__}: {e}")

    def _update_ik(self):
        """包一层：IK 跑完后把「本拍正在追的目标末端位姿」发布出来给记录器。

        为什么不用手柄位姿代替：目标位姿是机器人空间的量（无隐私问题）、
        更小，而且**可以直接用它离线重跑 IK**（换 IK 参数 / 换 URDF），
        不需要重放 R_headset_world + scale_factor 那一整段。
        """
        self._tracking_motion_requested = False
        self._pre_ik_update()
        self._sample_xr_health()
        super()._update_ik()
        if getattr(self, '_ik_step_guard_enabled', False):
            old_rejections = getattr(self, '_ik_guard_diagnostic', {}).get('reject_total', 0)
            self._ik_guard_diagnostic = {
                **self.solver.last,
                'retry_total': self.solver.counts['retried'],
                'reject_total': self.solver.counts['rejected'],
            }
            count = self.solver.counts['rejected']
            if count > old_rejections and (count == 1 or count % 50 == 0):
                print(f"[IK候选] 拒绝无效解并恢复本拍求解初值，累计{count}次："
                      f"{self.solver.last.get('error', '')}")
        # Publish only a completed solver result. Control must not observe the
        # intermediate measured-pose/warm-start writes to the solver model.
        self._ik_joint_target = np.array(
            [self.placo_robot.state.q[self._joint_idx[n]] for n in config.ARM_JOINT_NAMES],
            dtype=np.float64,
        )
        try:
            name = "right_arm"
            if self.effector_control_mode.get(name) == "position":
                pos = np.asarray(self.effector_task[name].target_world, dtype=np.float64).reshape(3)
                self._ik_target_pos = pos.copy()
                self._ik_target_quat = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                T = np.asarray(self.effector_task[name].T_world_frame, dtype=np.float64).reshape(4, 4)
                self._ik_target_pos = T[:3, 3].copy()
                self._ik_target_quat = tf.quaternion_from_matrix(T)
        except Exception:  # noqa: BLE001
            pass

    def _live_controller_json(self) -> str:
        info = json.loads(super()._live_controller_json())
        info['continuous_limit_guard'] = bool(getattr(
            getattr(self, 'joint_controller', None), 'continuous_limit_guard', False))
        info['ik_step_guard'] = {
            'enabled': bool(getattr(self, '_ik_step_guard_enabled', False)),
            'max_step_rad': float(getattr(self, 'max_joint_step_rad', config.DEFAULT_MAX_JOINT_STEP_RAD)),
            'policy': 'unconstrained_normal_solve_then_bounded_qp_retry_v1',
            'diagnostic': dict(getattr(self, '_ik_guard_diagnostic', {})),
        }
        reader=getattr(self,'_feedback_reader',None)
        info['feedback_acquisition']=(reader.describe() if reader is not None else
            dict(protocol='legacy_cached_read',cache_provenance_known=False,motor_hardware_timestamp=False))
        return json.dumps(info)

    # ---------------------------------------------------------------------- 发送
    def _current_gripper_travel(self) -> float:
        from .binary_gripper import closed_from_travel, travel_from_closed
        travel = float(self.gripper_pos_target["right_arm"].get(config.GRIPPER_JOINT_NAME, 0.0))
        return travel_from_closed(closed_from_travel(travel, config.GRIPPER_TRAVEL_M),
                                  config.GRIPPER_TRAVEL_M)

    def set_gripper_binary(self, command):
        """Map0=open/1=close into the existing shaper/contact-force path."""
        from .binary_gripper import travel_from_closed
        travel = travel_from_closed(command, config.GRIPPER_TRAVEL_M)
        self.gripper_pos_target['right_arm'][config.GRIPPER_JOINT_NAME] = travel

    def _gripper_lead_max(self) -> float:
        """命令允许的超前量：MIT 下 τ = kp·(p_cmd − p_meas)，
        所以把超前量钉在 `夹持力矩上限 / kp`，力矩就永远不超过夹持力上限。"""
        kp = max(float(self.gripper_controller.kp[0]), 1e-6)
        return config.GRIPPER_MAX_CLAMP_TORQUE / kp

    def _limit_gripper_force(self, g_target: np.ndarray) -> np.ndarray:
        """夹持力限制器：**抓到物体后就不再强行闭合**。

        MIT 下夹持力矩 = kp·(p_cmd − p_meas)。若命令一直往闭合方向跑而爪子被物体顶住，
        误差会持续增大 -> 力矩顶到 TMAX -> 硬夹、可能夹坏物体。

        判据（2026-11-03 改）：**持续没有进展**才算被顶住。
        旧判据只看瞬时速度——夹爪从全开起步时速度≈0、误差≈6 rad，第一拍就被
        误判成"顶住"，命令被钉在 `g_meas + 小超前量` 上，只能贴着滑轨摩擦爬行，
        2 秒都走不到物体，表现为"没夹住就返回"。
        处理：把命令拉回到 `p_meas + sign(误差)·(夹持力矩上限 / kp)`——
        命令从此**跟着实测位置走**，物体不动它也不动，绝不会"硬要回到全闭位置"。

        2026-10-06 补充（两次改动都试过，最终选这个）
        ------------------------------------------
        曾改成"无条件把命令夹在 p_meas ± lead_max 内"（想彻底消除撞击瞬间的力矩尖峰），
        实测**不可用**：命令超前量被限到 0.05 rad 后，电机端实际只有约 0.4 N·m，
        夹爪爬行（0.09 rad/s）、闭不到位。原因是 **DM 电机 MIT 实际生效的 kp 约为
        发送值的 1/4**（发 40，实测等效约 10）——所以"kp·超前量"这个换算不能直接用。
        按 1/4 反推，本判据生效前的撞击瞬态也只有约 4 N·m（不是估算的 10 N·m），
        可以接受。故保留"先撞上、再拉回"的原设计。
        """
        if self._gripper_meas is None:
            return g_target
        g_meas = float(self._gripper_meas[0])
        g_vel = float(self._gripper_vel[0]) if self._gripper_vel is not None else 0.0
        err = float(g_target[0] - g_meas)
        sign = 1.0 if err > 0 else -1.0
        dt = max(float(getattr(self, "_last_control_dt", 0.02)), 1e-4)
        g_tau = float(self._gripper_torq[0]) if self._gripper_torq is not None else 0.0

        # 误差已经很小：正常收敛，不需要限幅
        if abs(err) <= config.GRIPPER_STALL_ERR:
            self._reset_gripper_stall()
            return g_target

        # 目标方向变了（开<->闭）：重新计时，别拿上一段的进度当本段
        if self._gripper_stall_sign != sign:
            self._gripper_stall_sign = sign
            self._gripper_stall_ref = g_meas
            self._gripper_stall_t = 0.0
            self._gripper_contact_t = 0.0
            self._gripper_contact = False
            # 退出力矩模式/换方向：把整形器对齐到当前实测，避免旧状态跳变
            if getattr(self, "gripper_controller", None) is not None:
                self.gripper_controller.reset(np.asarray(self._gripper_meas, dtype=np.float64))
            return g_target

        # ★ 力矩阈值接触检测（2026-11-04）：比"0.08s 无进展"快得多。
        # ⚠️ 只在**闭合方向**（sign > 0）生效。张开方向没有"夹持"语义：
        #    释放物体/撞到张开限位时也会出现 >0.6 N·m 的瞬态，若在这里切到
        #    kp=0 的力矩模式，会失去位置阻尼，手指在张开限位处弹一下
        #    （2026-11-04 硬物实测：位置回弹 0.8 rad、力矩 ±1.3 N·m）。
        if sign > 0 and abs(g_tau) >= config.GRIPPER_CONTACT_TAU:
            self._gripper_contact_t += dt
            if self._gripper_contact_t >= config.GRIPPER_CONTACT_DEBOUNCE_S:
                self._gripper_contact = True
        else:
            self._gripper_contact_t = 0.0
        if self._gripper_contact:
            # 接触已确认：调用方会切到力矩模式（kp=0 + 固定 tau），
            # 这里返回一个保守位置只是为了保持接口一致。
            lead_max = self._gripper_lead_max()
            return np.array([g_meas + sign * lead_max])

        if self._gripper_stall_ref is None:
            self._gripper_stall_ref = g_meas
            return g_target

        progress = (g_meas - self._gripper_stall_ref) * sign
        if progress >= config.GRIPPER_STALL_PROGRESS_RAD or abs(g_vel) >= config.GRIPPER_STALL_VEL:
            # 还在朝目标方向走（自由行程）-> 放行
            self._gripper_stall_ref = g_meas
            self._gripper_stall_t = 0.0
            return g_target

        # 连续 DELAY_S 没有进展 -> 认为被物体顶住，把命令拉回到
        # `p_meas + sign(err)·(上限/kp)`，之后命令跟着实测走，不再硬夹。
        self._gripper_stall_t += dt
        if self._gripper_stall_t >= config.GRIPPER_STALL_DELAY_S:
            lead_max = self._gripper_lead_max()
            return np.array([g_meas + sign * lead_max])
        return g_target

    def _reset_gripper_stall(self) -> None:
        """清空"持续无进展"计时与接触锁存（使能/冻结/方向切换时调用）。"""
        self._gripper_stall_t = 0.0
        self._gripper_stall_ref = None
        self._gripper_stall_sign = 0.0
        self._gripper_contact_t = 0.0
        self._gripper_contact = False

    def _command_target_input(self):
        """Legacy input selection; dedicated adapters may publish an atomic pair."""
        return bool(self.active.get("right_arm", False)), getattr(self, "_ik_joint_target", None)

    def _submission_history(self):
        history=getattr(self,'_mit_history',None)
        if history is None:
            history=MITSubmissionHistory(6)
            history.seed(getattr(self.robot,'last_arm_mit_command',None))
            self._mit_history=history
        return history

    def _freeze_transport_motion(self,reference):
        self._frozen=True;self._returning=False;self._was_following=False;self._cmd_was_returning=False
        self._tracking_motion_requested=False;self._hold_target=np.asarray(reference,float).copy()
        self.joint_controller.set_tracking_motion(False)

    def _dispatch_mit(self,cmd,gripper_cmd,gripper_gains,following):
        """Submit one frame, recovering a partial SDK failure without unloading.

        Failed calls can have uncertain physical effects. Keep their earlier
        accepted per-axis payload only as a supported-stop hypothesis; record
        the uncertainty instead of labelling the attempted frame delivered.
        """
        history=RebotB601DMHardwareController._submission_history(self);history.begin_tick()
        self._mit_tick_fault=False
        self._mit_gripper_requested=bool(gripper_cmd is not None and self.robot.has_gripper
                                       and getattr(self.robot,'engage_gripper_motor',True))
        self._mit_gripper_accepted=False
        cmd=copy_command(cmd)
        cmd.pos=np.clip(cmd.pos,config.ARM_LOWER,config.ARM_UPPER)
        self.joint_controller._last_command=cmd
        attempted=SubmittedState.capture(self.joint_controller,cmd)
        try:
            sent=self.robot.send_mit(cmd.pos,cmd.vel,cmd.kp,cmd.kd,cmd.tau,gripper_cmd,gripper_gains=gripper_gains)
            history.commit(attempted,np.ones(6,bool));self._mit_delivery_healthy=True
            self._mit_gripper_accepted=self._mit_gripper_requested
            return cmd,sent,following
        except MITTransportError as error:
            history.commit(attempted,error.arm_accepted);history.fault=True
            self._mit_tick_fault=True
            RebotB601DMHardwareController._freeze_transport_motion(self,self._q_meas)
            hold=history.powered_hold(self.joint_controller,self._q_meas,self._last_control_dt,self._vel_meas,refresh=False)
            hold.pos=np.clip(hold.pos,config.ARM_LOWER,config.ARM_UPPER)
            self._hold_target=hold.pos.copy()
            fallback=SubmittedState.capture(self.joint_controller,hold)
            try:
                sent=self.robot.send_mit(hold.pos,hold.vel,hold.kp,hold.kd,hold.tau,gripper_cmd,gripper_gains=gripper_gains)
                history.commit(fallback,np.ones(6,bool));self._mit_delivery_healthy=True
                self._mit_gripper_accepted=self._mit_gripper_requested
            except MITTransportError as retry_error:
                history.commit(fallback,retry_error.arm_accepted);history.fault=True
                self._mit_gripper_accepted=retry_error.gripper_accepted
                self._mit_delivery_healthy=False;sent=hold.pos.copy()
            self._mit_fault_count=getattr(self,'_mit_fault_count',0)+1
            now=time.monotonic_ns()
            if now-getattr(self,'_last_mit_warning_ns',0)>1_000_000_000:
                self._last_mit_warning_ns=now
                print(f'[发送故障] {error}；已请求零速度带支撑保持，SDK完整提交={self._mit_delivery_healthy}。',flush=True)
            return hold,sent,False

    def _send_feedback_hold(self):
        """Keep the last submitted support; never integrate stale feedback."""
        if self._q_meas is None or not self._started:
            raise RuntimeError('Feedback failed before a supported state was established')
        prepare_start_ns=time.perf_counter_ns()
        now=time.monotonic_ns()
        if self._last_cmd_ns is not None:self._last_control_dt=(now-self._last_cmd_ns)/1e9
        self._last_cmd_ns=now
        history=RebotB601DMHardwareController._submission_history(self)
        if history.state is None:
            previous=self.joint_controller._last_command
            if previous is not None:history.state=SubmittedState.capture(self.joint_controller,previous)
        if history.state is None:raise RuntimeError('No primed MIT payload for feedback-fault hold')
        RebotB601DMHardwareController._freeze_transport_motion(self,self._q_meas)
        cmd=history.powered_hold(self.joint_controller,self._q_meas,self._last_control_dt,self._vel_meas,refresh=False)
        gripper=getattr(self.robot,'last_gripper_mit_command',None)
        grip_pos=None if gripper is None else gripper.pos.copy()
        grip_gains=None if gripper is None else (float(gripper.kp[0]),float(gripper.kd[0]),float(gripper.tau[0]))
        self._control_period_fault=self._last_control_dt>self.joint_controller.shaper.max_dt
        prepared_ns=time.perf_counter_ns()
        cmd,sent,_=RebotB601DMHardwareController._dispatch_mit(self,cmd,grip_pos,grip_gains,False)
        submitted_ns=time.perf_counter_ns()
        self._last_q_target=cmd.pos.copy();self._hold_target=cmd.pos.copy()
        for cam in (getattr(self,'camera_interfaces',None) or [getattr(self,'camera_interface',None)]):
            if hasattr(cam,'tick'):cam.tick()
        drained_ns=time.perf_counter_ns()
        self._control_stage_ms=dict(command_prepare_ms=0.,joint_control_ms=(prepared_ns-prepare_start_ns)/1e6,
            mit_submit_ms=(submitted_ns-prepared_ns)/1e6,camera_drain_ms=(drained_ns-submitted_ns)/1e6)
        self._telemetry_tick(cmd,grip_pos,False)
        telemetry_done_ns=time.perf_counter_ns()
        self._record_tick(cmd.pos,sent,grip_pos,ctrl_cmd=cmd)
        record_done_ns=time.perf_counter_ns()
        self._last_post_submit_ms=(record_done_ns-submitted_ns)/1e6
        self._post_stage_ms=dict(zip(_POST_TIMING_NAMES,(0.,
            (telemetry_done_ns-drained_ns)/1e6,0.,(record_done_ns-telemetry_done_ns)/1e6)))

    def _send_command(self):
        if self.robot is None or not self._started or self._q_meas is None:
            return
        send_start_ns=time.perf_counter_ns()
        # ★ 相机进程：**每一拍都要把环里的帧取走**（即使没在录制）。
        #   取最旧的一帧而不是最新：主进程偶尔停顿时按顺序取完，不丢中间帧。
        #   不取的话环会一直满，真开始录时反而拿不到连续帧。
        for cam in (getattr(self, "camera_interfaces", None) or ([self.camera_interface] if self.camera_interface else [])):
            if hasattr(cam, "tick"):
                cam.tick()
        camera_done_ns=time.perf_counter_ns()

        if self._hold_target is None:
            self._hold_target = self._q_meas.copy()

        # A reference rebase must transfer its supporting spring torque too.
        # Candidate mode is opt-in until a separately authorized real-arm test.
        arm_active, published = self._command_target_input()
        following = arm_active or self._returning
        if self.joint_controller.enable_hold_transfer:
            following = (arm_active and not self._frozen) or self._returning
        # Explicitly selected release-finish experiment: only stop accepting
        # new XR goals on release, while the last consumed action keeps running.
        # Frozen/fault stops still use the existing supported-hold path.
        if (getattr(self, '_finish_action_on_release', False)
                and self._was_following and not self._frozen):
            following = True
        was_returning = getattr(self, "_cmd_was_returning", False)
        if self._was_following and not following:
            # _hold_target already contains the last consumed pre-shaper
            # action. Keep that upper-level goal across release/freeze.
            # The motor stop reference is latched independently below.
            self._stop_reference = self._q_meas.copy()
            if not was_returning:
                self.joint_controller.enter_hold(self._q_meas)
                if self.joint_controller.hold_bias_saturated:
                    print("[保持] 承重交接达到力矩上限，不能保证原位保持")
        elif following and not self._was_following:
            self._stop_reference = None
            self.joint_controller.resume_tracking(self._q_meas)
        self._was_following = following
        self._cmd_was_returning = bool(self._returning)
        self.joint_controller.set_tracking_motion(
            bool(self._returning) or (following and getattr(self, "_tracking_motion_requested", False))
        )

        if self._frozen and not self._returning:
            # 冻结与松键使用相同的保持切换，不清掉承重状态。
            q_target = self._hold_target
        elif arm_active or self._returning:
            q_ik = self._q_meas.copy() if published is None else published.copy()
            # ★ 这就是 action 的口径：策略/IK 给的目标关节角（整形之前）
            q_target = np.clip(q_ik, config.ARM_LOWER, config.ARM_UPPER)
            # 接合期间持续刷新"保持目标"，松开侧键时用的就是最后这一个
            self._hold_target = q_target.copy()
        else:
            # 保持目标只在切换时锁定，随后不能逐拍跟随实测位置。
            q_target = self._hold_target

        # 实测控制周期（记录用；整形器内部也各自计时）
        now_ns = time.monotonic_ns()
        if self._last_cmd_ns is not None:
            self._last_control_dt = (now_ns - self._last_cmd_ns) / 1e9
        self._last_cmd_ns = now_ns

        # 夹爪**始终跟随扳机，不受离合器影响**：
        #   扳机松开(=0) -> 张开（默认姿态）；扳机按下(=1) -> 闭合
        # 代价：松开扳机就会张开——夹住物体时必须一直按住扳机。
        # 走**夹爪专用控制器**：vmax/amax 比手臂高得多（要极短时间开合），
        # 但仍然限加速度——MIT 没有 vlim，不限就会高速撞限位/物体。
        gripper_cmd = None
        gripper_gains = None
        if self.enable_gripper and self.robot.has_gripper and self._gripper_meas is not None:
            if self._frozen and not self._returning:
                g_target = self._gripper_meas.copy()
                self.gripper_controller.reset(g_target)
                self._reset_gripper_stall()
            else:
                g_target = np.array(
                    [config.gripper_travel_to_motor_rad(self._current_gripper_travel())],
                    dtype=np.float64,
                )
                g_target = np.clip(g_target, *self.robot.gripper_limits)
                g_target = self._limit_gripper_force(g_target)
            if self._gripper_contact:
                # ★ 接触后切**力矩模式**：p_des = 当前实测，kp = 0，
                # 只发固定的 tau = ±GRIPPER_MAX_CLAMP_TORQUE。
                # 这样电机不再按"位置误差 × kp"放大，撞击峰值和稳态都被
                # 直接限在夹持力矩上（2026-11-04，TMAX 方案失败后的替代）。
                sign = 1.0 if float(g_target[0] - self._gripper_meas[0]) >= 0.0 else -1.0
                gripper_cmd = self._gripper_meas.copy()
                gripper_gains = (
                    0.0,
                    float(config.GRIPPER_CONTACT_KD),
                    sign * float(config.GRIPPER_CONTACT_TORQUE),
                )
            else:
                gc = self.gripper_controller.step(g_target, self._gripper_meas, self._last_control_dt,
                                                  self._gripper_vel)
                gripper_cmd = gc.pos
                gripper_gains = (float(gc.kp[0]), float(gc.kd[0]), float(gc.tau[0]))

        # 共享低层控制器：整形 → 速度前馈 → 积分 → MIT 指令
        # **采集和推理都走这里**，保证两侧完全一致
        prepare_done_ns=time.perf_counter_ns()
        self._control_period_fault=self._last_control_dt>self.joint_controller.shaper.max_dt
        if self._control_period_fault or not getattr(self,'_mit_delivery_healthy',True):
            history=RebotB601DMHardwareController._submission_history(self)
            if history.state is None:
                previous=self.joint_controller._last_command
                if previous is not None:history.state=SubmittedState.capture(self.joint_controller,previous)
            if history.state is None:raise RuntimeError('No primed MIT frame for late-tick recovery')
            RebotB601DMHardwareController._freeze_transport_motion(self,self._q_meas)
            cmd=history.powered_hold(self.joint_controller,self._q_meas,self._last_control_dt,self._vel_meas,refresh=True)
            self._hold_target=cmd.pos.copy();q_target=self._hold_target.copy();following=False
        else:
            control_target = q_target
            if not following and getattr(self.joint_controller, '_holding', False):
                # An explicit stop retains its low-level position reference.
                # The recorded action remains the producer's last goal even
                # when the arm stopped before reaching that goal.
                control_target = self.joint_controller.shaper.p.copy()
            elif not following and getattr(self, '_stop_reference', None) is not None:
                # Preserve legacy controllers' stopping behaviour too, without
                # changing the upper-level action to the measured reference.
                control_target = self._stop_reference.copy()
            cmd = self.joint_controller.step(control_target, self._q_meas, self._last_control_dt, self._vel_meas)
        if getattr(self.joint_controller,"limit_guard_emergency",False):
            self._frozen=True
            self._tracking_motion_requested=False
            self._hold_target=self._q_meas.copy()
            q_target=self._hold_target.copy()
            self.joint_controller.set_tracking_motion(False)
            print('[限位保护] 前馈预算不足，已进入带支撑保持；需要人工解除冻结。')
        self._last_q_target = np.asarray(q_target, dtype=np.float64).copy()
        if self._gripper_meas is not None:
            self._last_gripper_meas = float(self._gripper_meas[0])
        if self._gripper_torq is not None:
            self._last_gripper_tau = float(self._gripper_torq[0])
        controller_done_ns=time.perf_counter_ns()
        # 遥操作固定 MIT；POS_VEL 仅保留在 interface 里给标定脚本用。
        cmd,sent,following=RebotB601DMHardwareController._dispatch_mit(self,cmd,gripper_cmd,gripper_gains,following)
        submit_done_ns=time.perf_counter_ns()
        self._control_stage_ms=dict(camera_drain_ms=(camera_done_ns-send_start_ns)/1e6,
            command_prepare_ms=(prepare_done_ns-camera_done_ns)/1e6,
            joint_control_ms=(controller_done_ns-prepare_done_ns)/1e6,
            mit_submit_ms=(submit_done_ns-controller_done_ns)/1e6)
        if getattr(self,'_mit_tick_fault',False):
            q_target=self._hold_target.copy();self._last_q_target=q_target.copy()
        # Log the actual bounded position sent, not the shaper's unclipped value.
        actual_gripper_cmd = getattr(self.robot, "last_gripper_command", None)
        if gripper_cmd is not None and actual_gripper_cmd is not None:
            gripper_cmd = actual_gripper_cmd

        self._maybe_reload_tune()
        tune_done_ns = time.perf_counter_ns()
        self._telemetry_tick(cmd, gripper_cmd, following)
        telemetry_done_ns = time.perf_counter_ns()

        # 实时监控（--profile）：跟踪误差与力矩，便于操作时直接看手感对应的数据
        if self.profile and self._q_meas is not None and self._torq_meas is not None:
            err = np.degrees(np.abs(np.asarray(sent, dtype=np.float64)[:6] - self._q_meas))
            self._prof_err_sum += err
            self._prof_err_max = np.maximum(self._prof_err_max, err)
            self._prof_tau_max = np.maximum(self._prof_tau_max, np.abs(self._torq_meas))

        profile_done_ns = time.perf_counter_ns()
        self._record_tick(q_target, sent, gripper_cmd, cmd)
        record_done_ns = time.perf_counter_ns()
        self._last_post_submit_ms=(record_done_ns-submit_done_ns)/1e6
        self._post_stage_ms = dict(zip(_POST_TIMING_NAMES, (
            (tune_done_ns-submit_done_ns)/1e6,
            (telemetry_done_ns-tune_done_ns)/1e6,
            (profile_done_ns-telemetry_done_ns)/1e6,
            (record_done_ns-profile_done_ns)/1e6)))

    # ------------------------------------------------------------------ 真机诊断遥测
    _TELE_HEADER = (
        "t_mono_ns,dt,following,frozen,returning,"
        + ",".join(f"qm{i+1}" for i in range(6))
        + ","
        + ",".join(f"qik{i+1}" for i in range(6))
        + ","
        + ",".join(f"qcmd{i+1}" for i in range(6))
        + ","
        + ",".join(f"vcmd{i+1}" for i in range(6))
        + ","
        + ",".join(f"tauff{i+1}" for i in range(6))
        + ","
        + ",".join(f"taum{i+1}" for i in range(6))
        + ","
        + ",".join(f"qvel{i+1}" for i in range(6))
        + ",g_meas,g_cmd,g_tau"
        # XR 链路健康度：grip=手柄握把原始值（>0.9 才跟随）；
        # xr_stale_s=手柄位姿"逐位不变"的持续时长（>0.6 s 基本就是流断了）。
        # 加这两列的动机：2026-10-06 出现"手臂不再跟随"，光看原来的列**分不清**
        # 是"手柄没发数据"还是"程序逻辑卡住"——只能靠旁路跑 SDK 探测才知道。
        # xr_a=头显上报的 A 键原始值，用来验证"A 键与掉线是否有因果关系"。
        + ",xr_grip,xr_stale_s,xr_a"
        # 电机 MOS 温度（°C）：判断"扛重力久了烫不烫"用，出厂过温保护 100°C。
        + "," + ",".join(f"tmos{i+1}" for i in range(6))
        # 末端目标位置（手映射过来的世界坐标，单位 m）。用来区分
        # "手/追踪跳了"（目标跳）和"IK 求解器自己跳了"（目标平滑但解跳）。
        # 姿态（四元数 w,x,y,z 按 tf 约定输出为 x,y,z,w）也要记：IK 是 6 维 frame task，
        # 只记位置**没法离线忠实回放**（2026-10-07 想回放时发现缺姿态）。
        + ",tgt_x,tgt_y,tgt_z,tgt_qx,tgt_qy,tgt_qz,tgt_qw"
        + "," + ",".join(f"hold_bias{i+1}" for i in range(6))
        + ",hold_bias_saturated,tracking_motion_requested,awaiting_tracking_motion,gripper_contact"
        + ",record_submit_prev_ms,writer_pending_samples,writer_pending_bytes,writer_error,feedback_read_ms"
        + ",continuous_limit_guard,limit_guard_emergency"
        + "," + ",".join(f"limit_guard_correction{i+1}" for i in range(6))
        + ",ik_step_guard,ik_retry_total,ik_reject_total,ik_raw_step_deg"
        + ',' + ','.join(name if not shape else f'{name}{i+1}'
                         for name,(shape,_) in DELIVERY_SPEC.items()
                         for i in range(shape[0] if shape else 1))
        + ',' + ','.join(_CONTROL_TIMING_NAMES)
        + ',' + ','.join('feedback_'+name if not shape else f'feedback_{name}{i+1}'
                         for name,(shape,_) in FEEDBACK_SPEC.items()
                         for i in range(shape[0] if shape else 1))
        + ',' + ','.join(_POST_TIMING_NAMES) + '\n'
    )

    def _extra_telemetry_values(self):
        """Optional candidate diagnostics; ordinary CSV rows remain unchanged."""
        return []

    def _telemetry_open(self) -> None:
        if self._tele_fh is not None or not self.telemetry_path or getattr(self,'_tele_io_error',None):
            return
        try:
            from .async_telemetry import AsyncTelemetry
            comment = ("# rebot B601-DM 逐拍诊断遥测 50 Hz"
                                "  qm=实测角 qik=IK目标(整形前=action口径)"
                                "  qcmd=下发位置 vcmt=下发速度 tauff=积分力矩"
                                "  taum=实测力矩 qvel=实测速度\n")
            self._tele_fh = AsyncTelemetry(self.telemetry_path, self._TELE_HEADER,
                                           comment=comment, monitor=True)
            print(f"[监控] 逐拍遥测写入 {self.telemetry_path}")
        except OSError as e:  # noqa: BLE001
            print(f"[监控] 遥测文件打开失败，已关闭遥测：{e}")
            self._tele_fh = None
            self.telemetry_path = None

    def _telemetry_tick(self, cmd, gripper_cmd, following: bool) -> None:
        """把本拍所有原始量写盘；并做滑窗抽动/嗡鸣检测。"""
        if not self.telemetry_path and not self.profile:
            return
        q = self._q_meas.copy()
        tm = self._torq_meas.copy() if self._torq_meas is not None else np.zeros(6)
        qv = self._vel_meas.copy() if self._vel_meas is not None else np.zeros(6)
        qik = self._last_q_target if self._last_q_target is not None else q
        g_meas = self._last_gripper_meas
        g_cmd = float(gripper_cmd[0]) if gripper_cmd is not None else float("nan")
        now_ns = time.monotonic_ns()

        # Diagnostics must never terminate the control loop or unload the arm.
        # Contact switches kp to zero and rebases p to measured: that position
        # change is not a velocity-limit violation because the gains changed.
        monitor = getattr(self, "_gripper_monitor", None)
        if monitor is not None and gripper_cmd is not None:
            warning = monitor.update(now_ns / 1e9, g_meas, g_cmd, self._last_gripper_tau)
            if warning:
                print(f"[夹爪监测] ⚠ {warning}；仅告警，未执行整机失能")

        if self.telemetry_path:
            # The process is opened before enable, never spawned by a tick.
            if self._tele_fh is not None and not getattr(self, '_tele_io_error', None):
                target_pose=self._target_pose_for_recording()
                row = (
                    [now_ns, self._last_control_dt, int(following), int(self._frozen), int(self._returning)]
                    + q.tolist() + qik.tolist() + cmd.pos.tolist() + cmd.vel.tolist()
                    + cmd.tau.tolist() + tm.tolist() + qv.tolist()
                    + [g_meas, g_cmd, self._last_gripper_tau,
                       self._xr_grip_val, self._xr_stale_s, self._xr_a_val]
                    + (self._t_mos[:6].tolist() if self._t_mos is not None and self._t_mos.size >= 6
                       else [float("nan")] * 6)
                    + target_pose['ee_pos'].tolist()+target_pose['ee_quat'].tolist()
                    + self.joint_controller.hold_bias.tolist()
                    + [int(self.joint_controller.hold_bias_saturated),
                       int(getattr(self, "_tracking_motion_requested", False)),
                       int(self.joint_controller._awaiting_tracking_motion),
                       int(self._gripper_contact)]
                )
                recorder = getattr(self, "recorder", None)
                feedback = getattr(self, "_feedback_record_snapshot", None) or {}
                read_ms = ((getattr(self,'_feedback_attempt_end_ns',feedback.get('read_end_ns',0))
                            -getattr(self,'_feedback_attempt_start_ns',feedback.get('read_start_ns',0)))/1e6
                           if "read_end_ns" in feedback else float("nan"))
                row += [getattr(self, "_last_record_submit_ms", 0.),
                        getattr(recorder, "_pending_samples", 0),
                        getattr(recorder, "_pending_bytes", 0),
                        int(bool(getattr(recorder, "error", None))), read_ms]
                row += [int(getattr(self.joint_controller,'continuous_limit_guard',False)),
                        int(getattr(self.joint_controller,'limit_guard_emergency',False)),
                        *getattr(self.joint_controller,'limit_guard_correction',np.zeros(6)).tolist()]
                ik = getattr(self, '_ik_guard_diagnostic', {})
                row += [int(getattr(self, '_ik_step_guard_enabled', False)),
                        ik.get('retry_total', 0), ik.get('reject_total', 0),
                        float(np.degrees(ik.get('raw_max_step_rad', 0.)))]
                submission=RebotB601DMHardwareController._delivery_snapshot(self)
                # Preserve exact cached payload values for offline force replay.
                row += [format(float(value),'.17g') for name in DELIVERY_SPEC
                        for value in np.asarray(submission[name]).reshape(-1)]
                stage=getattr(self,'_control_stage_ms',{})
                row += [stage.get(name,float('nan')) for name in _CONTROL_TIMING_NAMES[:4]]
                row += [getattr(self,name,float('nan')) for name in
                        ('_last_post_submit_ms','_last_control_tick_ms','_last_deadline_late_ms')]
                feedback_meta=feedback_snapshot(getattr(self,'_feedback_last_frame',None),
                    fault=not getattr(self,'_feedback_delivery_healthy',True),
                    read_start_ns=getattr(self,'_feedback_attempt_start_ns',None),
                    read_end_ns=getattr(self,'_feedback_attempt_end_ns',None))
                row += [format(float(value),'.17g') if np.issubdtype(dtype,np.floating) else str(int(value))
                        for name,(_,dtype) in FEEDBACK_SPEC.items()
                        for value in np.asarray(feedback_meta[name]).reshape(-1)]
                row += [getattr(self, '_post_stage_ms', {}).get(name, float('nan'))
                        for name in _POST_TIMING_NAMES]
                row += self._extra_telemetry_values()
                RebotB601DMHardwareController._write_telemetry_row(self,row)

        # 过温提醒（限速 10 s 一次）
        if self._t_mos is not None and self._t_mos.size >= 6:
            # 注意：刚上电/反馈没回来时温度可能全是 NaN，nanmax 会抛 RuntimeWarning
            finite = self._t_mos[:6][np.isfinite(self._t_mos[:6])]
            if finite.size and float(finite.max()) > 70.0:
                tmax = float(finite.max())
                now_s = time.monotonic()
                if now_s - self._temp_warn_t > 10.0:
                    self._temp_warn_t = now_s
                    hot = [f"J{i+1}:{self._t_mos[i]:.0f}°C" for i in range(6) if self._t_mos[i] > 70.0]
                    print(f"[温度] ⚠️ 电机偏热（{' '.join(hot)}），出厂过温保护 100°C —— "
                          f"建议降低持续负载或让机械臂歇一会儿")

        # CSV formatting, file writes and the sliding-window monitor run in
        # the diagnostic process. Retain profile-only monitoring without CSV.
        if hasattr(getattr(self, '_tele_fh', None), 'submit'):
            return
        # ---- 滑窗抽动检测（1 s 窗，≥4 Hz 才算）----
        self._tele_hist_q.append(q)
        self._tele_hist_tau.append(tm)
        self._tele_hist_t.append(now_ns / 1e9)
        while self._tele_hist_t and (self._tele_hist_t[-1] - self._tele_hist_t[0]) > self._monitor_window:
            self._tele_hist_q.pop(0)
            self._tele_hist_tau.pop(0)
            self._tele_hist_t.pop(0)
        if len(self._tele_hist_q) >= 20 and (now_ns - self._tele_last_warn_ns) > 1e9:
            self._tele_last_warn_ns = now_ns
            arr_q = np.array(self._tele_hist_q)
            arr_t = np.array(self._tele_hist_tau)
            win = self._tele_hist_t[-1] - self._tele_hist_t[0]
            if win > 0.3:
                fs = len(arr_q) / win
                msgs = []
                for j in range(6):
                    v = np.gradient(arr_q[:, j], win / len(arr_q))
                    v = v - v.mean()
                    amp = float(np.ptp(v))
                    zc = int(np.sum(np.diff(np.sign(v)) != 0))
                    tau_amp = float(np.ptp(arr_t[:, j]))
                    # 位置在抖 + 力矩也在抖 -> 疑似极限环/弛豫振荡
                    if zc >= 2 * self._monitor_hz_min * win and amp > 0.03 and tau_amp > 0.15:
                        msgs.append(
                            f"J{j+1} 抖 {zc/win/2:.1f}Hz 速度幅{amp:.3f}rad/s 力矩幅{tau_amp:.2f}N·m"
                        )
                    elif np.ptp(arr_t[:, j]) > 1.0 and zc >= self._monitor_hz_min * win:
                        msgs.append(f"J{j+1} 力矩脉动 {tau_amp:.2f}N·m @{zc/win/2:.1f}Hz")
                if msgs:
                    print(f"[监控] ⚠ 疑似抽动/嗡鸣  {' | '.join(msgs)}")

    def _write_telemetry_row(self,row):
        writer = self._tele_fh
        if hasattr(writer, 'submit'):
            if writer.submit(row):
                self._tele_n += 1
                return True
            if not getattr(self, '_tele_io_error', None):
                self._tele_io_error = writer.error or 'Telemetry submission refused'
                remember_io_failure('telemetry', self._tele_io_error)
                print(f'[监控] {self._tele_io_error}；遥操控制继续。')
            # Keep the resource for bounded close only after motor unload.
            return False
        try:
            self._tele_fh.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")
            self._tele_n+=1
            return True
        except OSError as error:
            self._tele_io_error=str(error);remember_io_failure('telemetry',error)
            failed_file=self._tele_fh;self._tele_fh=None
            try:failed_file.close()
            except OSError:pass
            print(f'[监控] 遥测写入失败，已关闭该文件，遥操控制继续：{error}',flush=True)
            return False

    def _maybe_reload_tune(self) -> None:
        """在线调参：`--tune-file` 的 JSON 一变就热更新到控制器，不用重启回零。"""
        if not self.tune_file:
            return
        now = time.monotonic()
        if now - self._tune_last_check < 0.5:
            return
        self._tune_last_check = now
        try:
            mtime = os.path.getmtime(self.tune_file)
        except OSError:
            return
        if mtime <= self._tune_mtime:
            return
        self._tune_mtime = mtime
        try:
            with open(self.tune_file) as fh:
                cfg = json.load(fh)
        except (OSError, ValueError) as e:  # noqa: BLE001
            print(f"[调参] 读取失败（忽略本次）：{e}")
            return
        applied = []
        jc = self.joint_controller
        for key, attr in (("kp", "kp"), ("kd", "kd"), ("ki", "ki")):
            if key in cfg:
                val = np.asarray(cfg[key], dtype=np.float64)
                val = np.full(6, float(val)) if val.ndim == 0 else val
                if val.size != 6:
                    print(f"[调参] {key} 长度必须为 6，忽略")
                    continue
                setattr(jc, attr, val.copy())
                applied.append(f"{key}={np.round(val,4).tolist()}")
        if "integral_deadband" in cfg:
            jc.integral_deadband = float(cfg["integral_deadband"])
            applied.append(f"deadband={jc.integral_deadband}")
        if "limit_margin" in cfg:
            jc.limit_margin = float(cfg["limit_margin"])
            applied.append(f"limit_margin={jc.limit_margin}")
        if "vmax" in cfg:
            jc.shaper.vmax[:] = float(cfg["vmax"])
            applied.append(f"vmax={float(cfg['vmax'])}")
        if "omega" in cfg:
            jc.shaper.omega[:] = float(cfg["omega"])
            applied.append(f"omega={float(cfg['omega'])}")
        if "integral" in cfg:
            jc.integ[:] = np.asarray(cfg["integral"], dtype=np.float64)
            applied.append(f"integral={np.round(jc.integ,3).tolist()}")
        # 卡住时冻结积分（真机 A/B 用）
        if "integral_rest" in cfg:
            jc.rest_gate_enable = bool(cfg["integral_rest"])
            if not jc.rest_gate_enable:
                jc._rest_t[:] = 0.0
            applied.append(f"integral_rest={jc.rest_gate_enable}")
        if "integral_rest_v" in cfg:
            jc.rest_v = float(cfg["integral_rest_v"])
            jc._rest_t[:] = 0.0
            applied.append(f"integral_rest_v={jc.rest_v}")
        if "integral_rest_v_cmd" in cfg:
            jc.rest_v_cmd = float(cfg["integral_rest_v_cmd"])
            jc._rest_t[:] = 0.0
            applied.append(f"integral_rest_v_cmd={jc.rest_v_cmd}")
        # 摩擦前馈（路线 C，真机 A/B 用）
        if "friction_comp" in cfg:
            jc.friction_comp = bool(cfg["friction_comp"])
            if not jc.friction_comp:
                jc._fric_static[:] = 0.0
            applied.append(f"friction_comp={jc.friction_comp}")
        if "friction_ke" in cfg:
            jc.friction_ke = float(cfg["friction_ke"])
            jc._fric_static[:] = 0.0
            applied.append(f"friction_ke={jc.friction_ke}")
        if "friction_kv" in cfg:
            jc.friction_kv = float(cfg["friction_kv"])
            applied.append(f"friction_kv={jc.friction_kv}")
        if "friction_rate" in cfg:
            jc.friction_rate = float(cfg["friction_rate"])
            applied.append(f"friction_rate={jc.friction_rate}")
        if "gravity_ff_scale" in cfg:
            # 重力前馈倍率（0=关）。开环，不构成反馈环 -> 不产生极限环。
            jc.gravity_ff_scale = float(cfg["gravity_ff_scale"])
            applied.append(f"gravity_ff_scale={jc.gravity_ff_scale:g}")
        if "gravity_ff_mask" in cfg:
            v = np.asarray(cfg["gravity_ff_mask"], dtype=np.float64).reshape(-1)
            if v.size != 6:
                print("[调参] gravity_ff_mask 长度必须为 6，忽略")
            else:
                jc.gravity_ff_mask = v.copy()
                applied.append(f"gravity_ff_mask={np.round(v, 3).tolist()}")
        if "integral_rest_ramp" in cfg:
            jc.rest_ramp = float(cfg["integral_rest_ramp"])
            jc._rest_t[:] = 0.0
            applied.append(f"integral_rest_ramp={jc.rest_ramp}")
        if "integral_rest_ki_scale" in cfg:
            jc.rest_ki_scale = float(cfg["integral_rest_ki_scale"])
            jc._rest_t[:] = 0.0
            applied.append(f"integral_rest_ki_scale={jc.rest_ki_scale}")
        if "integral_rest_delay" in cfg:
            jc.rest_delay = float(cfg["integral_rest_delay"])
            jc._rest_t[:] = 0.0
            applied.append(f"integral_rest_delay={jc.rest_delay}")
        if "gripper_kp" in cfg:
            self.gripper_controller.kp[:] = float(cfg["gripper_kp"])
            applied.append(f"gripper_kp={float(cfg['gripper_kp'])}")
        if "gripper_kd" in cfg:
            self.gripper_controller.kd[:] = float(cfg["gripper_kd"])
            applied.append(f"gripper_kd={float(cfg['gripper_kd'])}")
        print(f"[调参] 已热更新：{'  '.join(applied) if applied else '（无有效字段）'}")
    # ---------------------------------------------------------------------- 采集
    def _fk_ee_pose(self, arm_q: np.ndarray, gripper_travel: float):
        """用独立模型对给定关节角做正运动学，返回指定末端的位姿。"""
        if self._fk_robot is None:
            return None, None
        for i, name in enumerate(config.ARM_JOINT_NAMES):
            self._fk_robot.state.q[self._fk_idx[name]] = float(arm_q[i])
        self._fk_robot.state.q[self._fk_idx[config.GRIPPER_JOINT_NAME]] = float(
            np.clip(gripper_travel, *config.GRIPPER_LIMITS)
        )
        self._fk_robot.update_kinematics()
        T = self._fk_robot.get_T_world_frame(self.manipulator_config["right_arm"]["link_name"])
        return T[:3, 3].copy(), tf.quaternion_from_matrix(T)

    def _record_tick(
        self,
        q_target: np.ndarray,
        arm_cmd: np.ndarray,
        gripper_cmd: Optional[np.ndarray],
        ctrl_cmd=None,
    ) -> None:
        """记录本拍实测状态、整形前动作目标和最终执行参考。"""
        if self.recorder is None:
            return

        g_travel = config.gripper_motor_rad_to_travel(float(self._gripper_meas[0])) if self._gripper_meas is not None else float("nan")
        if gripper_cmd is not None:
            g_cmd_travel = config.gripper_motor_rad_to_travel(float(gripper_cmd[0]))
            g_cmd_rad = float(gripper_cmd[0])
        else:
            g_cmd_travel = g_travel
            g_cmd_rad = float(self._gripper_meas[0]) if self._gripper_meas is not None else float("nan")

        obs = {
            "qpos": np.concatenate([self._q_meas, [g_travel]]),
            # 第 7 维的口径说明（重要，别当成"7 个同类关节"用）：
            #   qpos[6] = 夹爪**归一化行程** 0~1（由实测电机角经标定换算）
            #   qvel[6] = 夹爪**电机角速度** rad/s（实测，与前 6 维同为电机侧）
            #   qtau[6] = 夹爪**电机力矩** N·m（实测，与前 6 维同单位）
            # 原始电机角/速度/力矩另有三列 gripper_motor_* 可直接对账。
            "qvel": np.concatenate([self._vel_meas, [float(self._gripper_vel[0]) if self._gripper_vel is not None else np.nan]]),
            "qtau": np.concatenate([self._torq_meas, [float(self._gripper_torq[0]) if self._gripper_torq is not None else np.nan]]),
            "ee_pos": self._obs_ee_pos if self._obs_ee_pos is not None else np.full(3, np.nan),
            "ee_quat": self._obs_ee_quat if self._obs_ee_quat is not None else np.array([1.0, 0, 0, 0]),
            "gripper": [g_travel],
            "gripper_motor_rad": [float(self._gripper_meas[0])] if self._gripper_meas is not None else [np.nan],
            "gripper_motor_vel": [float(self._gripper_vel[0])] if self._gripper_vel is not None else [np.nan],
            "gripper_motor_tau": [float(self._gripper_torq[0])] if self._gripper_torq is not None else [np.nan],
        }
        action = {
            # ★ action = **策略的输出空间** = 低层控制器的输入（整形之前）。
            # 不是最终电机指令：那里面混了积分项贡献，是策略不控制的。
            "qpos": np.concatenate([np.asarray(q_target, dtype=np.float64)[:6], [g_cmd_travel]]),
            "gripper": [g_cmd_travel],
            "gripper_motor_rad": [g_cmd_rad],
        }
        # Save the requested open/close intent, before motion shaping or a
        # grasped object stops the fingers. Intermediate motor angles are not labels.
        from .binary_gripper import closed_from_travel
        action_gripper_travel = g_cmd_travel
        if getattr(self, 'enable_gripper', False) and not getattr(self, '_frozen', False):
            action_gripper_travel = self._current_gripper_travel()
            action['gripper_binary'] = [closed_from_travel(
                action_gripper_travel, config.GRIPPER_TRAVEL_M)]
        # All action fields describe the same pre-shaper input. Derive the
        # Cartesian action from the exact joint array being recorded, not cmd.
        a_pos, a_quat = self._fk_ee_pose(action['qpos'][:6], action_gripper_travel)
        if a_pos is not None:
            action["ee_pos"] = a_pos
            action["ee_quat"] = a_quat
        # 低层控制器实际下发的值（诊断用）：形状/前馈/积分都在这
        cmd_rec = {
            "qpos": np.concatenate([np.asarray(arm_cmd, dtype=np.float64)[:6], [g_cmd_travel]]),
            "tau_ff": np.asarray(ctrl_cmd.tau, dtype=np.float64) if ctrl_cmd is not None else np.zeros(6),
            "vel_ff": np.asarray(ctrl_cmd.vel, dtype=np.float64) if ctrl_cmd is not None else np.zeros(6),
        }
        cmd_rec.update(RebotB601DMHardwareController._delivery_snapshot(self))
        flags = {
            "clutch_active": bool(self.active.get("right_arm", False)),
            "frozen": bool(self._frozen),
            "returning": bool(self._returning),
        }
        # ★ 滑移/抽动标记（2026-10-06 加）
        # 判据：**指令几乎不动、但关节实测速度明显** —— 就是"被静摩擦卡住后突然
        # 脱扣"那一类事件（保持时周期性抽动、或停下瞬间的小抖）。
        # 训练时建议把标记帧前后 ±0.3 s 一起 mask 掉，避免把这种
        # "同一动作有时抽有时不抽"的多模态学进策略。
        if ctrl_cmd is not None and self._vel_meas is not None:
            still = np.abs(np.asarray(ctrl_cmd.vel, dtype=np.float64)) < 0.01
            moving = np.abs(self._vel_meas) > 0.08
            flags["slip"] = bool(np.any(still & moving))
        else:
            flags["slip"] = False
        # IK 目标位姿：只有"离合器接合、未冻结、未在回零"时才是本拍真正在追的目标。
        # 其他情况下任务目标保持上一拍的值（陈旧），所以置 valid=False。
        target = self._target_pose_for_recording()

        feedback = getattr(self, "_feedback_record_snapshot", None)
        if feedback is not None:
            obs = {**obs, **feedback["obs"]}
        obs['feedback_acquisition']=feedback_snapshot(getattr(self,'_feedback_last_frame',None),
            fault=not getattr(self,'_feedback_delivery_healthy',True),
            read_start_ns=getattr(self,'_feedback_attempt_start_ns',None),
            read_end_ns=getattr(self,'_feedback_attempt_end_ns',None))
        self._recording_tick(obs=obs, action=action, flags=flags, target=target, cmd=cmd_rec,
                             frames=self._grab_camera_frames(),
                             t_state_mono_ns=feedback["read_end_ns"] if feedback else None,
                             t_state_read_start_mono_ns=feedback["read_start_ns"] if feedback else None,
                             feedback_sequence=feedback.get("sequence") if feedback else None)

    def _target_pose_for_recording(self):
        return dict(ee_pos=self._ik_target_pos.copy() if self._ik_target_pos is not None else np.full(3,np.nan),
            ee_quat=self._ik_target_quat.copy() if self._ik_target_quat is not None else np.array([1.,0.,0.,0.]),
            valid=bool(self.active.get('right_arm',False) and not self._frozen and not self._returning))

    def _delivery_snapshot(self):
        return delivery_snapshot(getattr(self,'_mit_history',None),
            gripper_requested=getattr(self,'_mit_gripper_requested',False),
            gripper_accepted=getattr(self,'_mit_gripper_accepted',False),
            period_fault=getattr(self,'_control_period_fault',False))

    def _recording_ready(self) -> bool:
        if not self.enable_camera:
            return True
        cams = self.camera_interfaces or ([self.camera_interface] if self.camera_interface else [])
        if len(cams) != len([c for c in self.camera_specs if c]):
            return False
        now = time.monotonic_ns()
        for cam in cams:
            proc = getattr(cam, "_proc", None)
            if proc is not None and not proc.is_alive():
                return False
            frame = (cam.get_compressed_frames() or {}).get(cam.serial, {})
            from .wrist_recording import frame_time
            capture,_ = frame_time(frame, now)
            if not frame.get("jpeg") or capture <= 0 or not -20_000_000 <= now-capture <= 500_000_000:
                return False
        health = getattr(self, '_camera_pair_health', None)
        if len(cams)>1 and (health is None or not health.status(now)['ready']):
            return False
        return True

    def _grab_camera_frames(self) -> dict:
        """取所有相机本拍刚取到的那一帧（含相机硬件时间戳），按 serial 合并。"""
        cams = getattr(self, "camera_interfaces", None) or ([self.camera_interface] if self.camera_interface else [])
        if not cams:
            return {}
        out = {}
        for cam in cams:
            try:
                raw = (getattr(cam, "drain_compressed_frames", cam.get_compressed_frames)()
                       if getattr(cam, "enable_compression", False) else {})
            except Exception:  # noqa: BLE001
                continue
            for serial, frames in (raw or {}).items():
                out[serial] = {
                    # 注意：压缩缓存的键名是 "jpeg"（camera.py 里专门起的名），
                    # 不是 "color"。读错键名不会报错、只会静默存空字节——
                    # 曾经因此让整场采集没有任何图像。
                    **({"_batch": frames["_batch"]} if "_batch" in frames else {}),
                    "jpeg": frames.get("jpeg"),
                    "t_stamp_ms": float(frames.get("t_stamp_ms") or 0.0),
                    "host_rx_mono_ns": int(frames.get("host_rx_mono_ns") or 0),
                    # 相机硬件时间戳换算出的曝光时刻（0=不可信，下游回退到 host_rx−常数）
                    "t_image_mono_ns": int(frames.get("t_image_mono_ns") or 0),
                    "timestamp_domain": frames.get("timestamp_domain", "unknown"),
                    "frame_number": int(frames.get("frame_number", -1)),
                    "actual_exposure": int(frames.get("actual_exposure", -1)),
                    "actual_gain": int(frames.get("actual_gain", -1)),
                }
        return out

    # ---------------------------------------------------------------------- 日志
    def _get_robot_state_for_logging(self) -> Dict:
        return {
            "qpos": self._q_meas,
            "qvel": self._vel_meas,
            "qtau": self._torq_meas,
            "qpos_des": np.array(
                [self.placo_robot.state.q[self._joint_idx[n]] for n in config.ARM_JOINT_NAMES],
                dtype=np.float64,
            ),
            "active": bool(self.active.get("right_arm", False)),
            "frozen": self._frozen,
            "returning_to_zero": self._returning,
            "gripper_target_m": self._current_gripper_travel(),
        }

    def _get_camera_frame_for_logging(self) -> Dict:
        if not self.camera_interface:
            return {}
        if self.camera_interface.enable_compression:
            frames_by_serial = self.camera_interface.get_compressed_frames()
        else:
            frames_by_serial = self.camera_interface.get_frames()
        return {"base": frames_by_serial.get(self.camera_serial, {})} if frames_by_serial else {}

    # ---------------------------------------------------------------------- 收尾
    def _shutdown_robot(self):
        # Only enqueue the capture boundary here. Disk flush remains after
        # unloading, without counting unload/serial latency as missing capture.
        try:
            seal=getattr(getattr(self,'recorder',None),'seal_submission',None)
            if seal is not None:
                try:seal(time.monotonic_ns())
                except Exception as error:print(f'[录制] 停止边界提交失败，继续卸力：{error}',flush=True)
        finally:
            try:RebotB601DMHardwareController._unload_hardware_motors(self)
            finally:self._finish_recording_resources()

    def _unload_hardware_motors(self):
        # Motor unloading cannot wait for a writer flush or a hung camera SDK.
        # The control worker is the motor owner; other resources are closed only
        # after its bounded final hold and serial disconnect attempt.
        if self.robot is not None and self._started:
            try:
                print("[B601-DM] 收尾：保持 0.3 s 后失能（手臂会下垂，请扶住）...")
                for _ in range(15):
                    if self._q_meas is not None:
                        if getattr(self,'joint_controller',None) is not None:
                            history=RebotB601DMHardwareController._submission_history(self)
                            hold=history.powered_hold(self.joint_controller,self._q_meas,
                                getattr(self,'dt',.02),getattr(self,'_vel_meas',None),refresh=False)
                            RebotB601DMHardwareController._dispatch_mit(self,hold,None,None,False)
                        else:
                            self.robot.hold(self._q_meas)
                    time.sleep(0.02)
            except Exception as error:
                print(f'[B601-DM] 最后保持失败，继续尝试失能：{error}',flush=True)
            finally:
                try:self.robot.close()
                except Exception:
                    print('[B601-DM] 失能/断开失败，尚未确认卸力。',flush=True)
                    raise
                self._started=False

    def _finish_recording_resources(self):
        recording_error=None
        try:self._close_recording()
        except Exception as error:recording_error=error
        # 每台相机的子进程都要显式停：不关会留下孤儿进程 + /dev/shm 残段
        for cam in (getattr(self, "camera_interfaces", None) or ([self.camera_interface] if self.camera_interface else [])):
            try:
                cam.stop()
            except Exception as e:  # noqa: BLE001
                print(f"[相机] 停止失败（忽略）：{type(e).__name__}: {e}")
        self.camera_interfaces = []
        if self._tele_fh is not None:
            try:
                if not hasattr(self._tele_fh, 'submit'):
                    self._tele_fh.flush()
                self._tele_fh.close()
                if getattr(self._tele_fh, 'error', None):
                    print(f'[监控] 遥测未完整保存：{self._tele_fh.error}')
                print(f"[监控] 遥测已关闭，共 {self._tele_n} 拍 -> {self.telemetry_path}")
            except OSError:
                pass
            self._tele_fh = None
        if recording_error is not None:raise recording_error

    # ---------------------------------------------------------------------- 运行
    def _ik_thread(self, stop_event):
        """One IK update per deadline; feedback is owned by the control loop."""
        next_t = time.monotonic()
        try:
            while not stop_event.is_set():
                self._update_gripper_target()
                # Our wrapper invokes _pre_ik_update once, then base IK consumes
                # the existing feedback snapshot. No outer duplicate read/hook.
                self._update_ik()
                if self.visualize_placo:
                    self._update_placo_viz()
                next_t += self.dt
                now = time.monotonic()
                if next_t > now:
                    stop_event.wait(next_t-now)
                elif now-next_t > 2*self.dt:
                    next_t = now
        except Exception:
            import traceback
            print(f"[IK] ❌ 更新失败：{traceback.format_exc()}")
            stop_event.set()
        finally:
            print("IK loop has stopped.")

    def _control_thread(self, stop_event):
        """覆盖基类：用截止时间调度，避免「干完活再补睡」造成的周期漂移。

        数据质量直接取决于这个循环的实际周期是否稳定——采样率不等于标称值
        会让训练时的动作序列长度失真。
        """
        next_t = time.monotonic()
        # ★ try/finally：控制线程**无论怎么退出都必须走收尾**（失能电机、关文件）。
        #   2026-10-07 真机踩到：相机接口抛了 AttributeError，控制线程直接死掉，
        #   跳过了 _shutdown_robot()，电机就这么留在使能状态、进程却已经没了。
        #   任何异常都不允许把"使能中的机械臂"丢在那儿。
        try:
            while not stop_event.is_set():
                next_t = self._control_tick(next_t)
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"[控制环] ❌ 异常退出：{type(e).__name__}: {e}")
            print(traceback.format_exc())
        finally:
            self._shutdown_robot()
            print("Control loop has stopped.")

    def _control_tick(self, next_t: float) -> float:
        """控制环的一拍，返回下一个截止时刻（拆出来只为让外层用 try/finally 包住循环）。"""
        if True:
            t0 = time.perf_counter()
            try:
                self._read_hardware_feedback()
            except FeedbackAcquisitionError as error:
                self._feedback_delivery_healthy=False
                self._feedback_last_frame=error.frame
                self._feedback_fault_count=getattr(self,'_feedback_fault_count',0)+1
                RebotB601DMHardwareController._send_feedback_hold(self)
                if self._feedback_fault_count==1 or self._feedback_fault_count%50==0:
                    print(f'[反馈故障] {error}；保持最后已提交支撑，等待完整反馈并保持冻结。',flush=True)
            else:
                self._send_command()
            elapsed = time.perf_counter() - t0
            self._last_control_tick_ms=elapsed*1000
            if self.profile:
                self._prof_n += 1
                self._prof_sum += elapsed
                self._prof_max = max(self._prof_max, elapsed)
            next_t += self.dt
            now = time.monotonic()
            self._last_deadline_late_ms=max(0.,now-next_t)*1000
            if self.profile and self._prof_n % 250 == 0 and self._prof_n:
                avg = self._prof_sum / self._prof_n
                err_avg = self._prof_err_sum / self._prof_n
                print(
                    f"[控制环] {self._prof_n} 拍  单拍耗时 均值 {avg*1000:.2f} ms / 最大 "
                    f"{self._prof_max*1000:.2f} ms  预算 {self.dt*1000:.1f} ms  "
                    f"负载 {avg/self.dt*100:.0f}%"
                )
                print(
                    "        跟踪误差(deg) 均 " + " ".join(f"J{i+1}:{err_avg[i]:4.2f}" for i in range(6))
                    + "   |  最大 " + " ".join(f"J{i+1}:{self._prof_err_max[i]:5.2f}" for i in range(6))
                )
                print(
                    "        峰值力矩(N·m) " + " ".join(f"J{i+1}:{self._prof_tau_max[i]:5.2f}" for i in range(6))
                )
                self._prof_n, self._prof_sum, self._prof_max = 0, 0.0, 0.0
                self._prof_err_sum = np.zeros(6)
                self._prof_err_max = np.zeros(6)
                self._prof_tau_max = np.zeros(6)
            if next_t > now:
                time.sleep(next_t - now)
            elif now - next_t > 2 * self.dt:
                next_t = now
            return next_t

    def run(self):
        from .hardware_lifecycle import close_xr_after_workers
        try:
            RebotB601DMHardwareController._run_hardware_session(self)
        finally:
            # A startup/metadata error can occur before any control worker was
            # launched. Do not leave an enabled arm without a cleanup owner.
            workers=getattr(self,'_owned_worker_threads',[])
            try:
                if not any(t.is_alive() for t in workers) and getattr(self,'_started',False):
                    RebotB601DMHardwareController._shutdown_robot(self)
            finally:
                close_xr_after_workers(self)

    def _run_hardware_session(self):
        """先确认 XR 链路可用，再使能电机，然后进入多线程遥操作。"""
        if self.enable_record:
            try:require_recording_capacity(self.record_dir)
            except OSError:
                robot=getattr(self,'robot',None)
                if robot is not None:robot.close()
                raise
        # XrClient 在基类 __init__ 里已 init()；这里只做一次连通性自检
        try:
            _ = self.xr_client.get_pose_by_name("headset")
        except Exception as e:  # noqa: BLE001
            print(f"[B601-DM] XR 数据不可用，请检查 PC 服务与 Pico 连接：{e}")
            self.robot.close()
            return

        # Camera failure must not leave an enabled robot waiting for recovery.
        try:
            self._initialize_camera()
        except Exception:
            self.robot.close()
            raise
        # Process startup and the initial file/header flush precede enable.
        RebotB601DMHardwareController._telemetry_open(self)
        try:
            self._start_hardware()
        except Exception:
            try:self.robot.close()
            finally:
                if self._tele_fh is not None:
                    self._tele_fh.close()
                    self._tele_fh=None
            raise
        time.sleep(0.5)
        cam_status = getattr(self.camera_interface, "status", {}) if self.camera_interface else {}

        self._init_recording(
            asynchronous=True,
            enabled=self.enable_record,
            record_dir=self.record_dir,
            task_text=self.task_text,
            robot="reBot B601-DM",
            urdf_path=self.robot_urdf_path,
            ee_frame=self.manipulator_config["right_arm"]["link_name"],
            control_rate_hz=self.control_rate_hz,
            # RecordingMixin resolves the named wrist camera as the real row clock.
            camera_trigger=self.camera_serial if self.enable_camera else None,
            camera_expected=bool(self.enable_camera),
            camera_info=(self._camera_info_list() if self.enable_camera else []),
            simulated=False,
            shaper_info={
                "enabled": self.enable_shaping,
                "vmax": self.joint_controller.shaper.vmax.tolist(),
                "amax": self.joint_controller.shaper.amax.tolist(),
                "jmax": self.joint_controller.shaper.jmax.tolist(),
                "smooth_velocity_limit": self.joint_controller.smooth_velocity_limit,
                "amax_j1_j3": float(self.joint_controller.shaper.amax[0]) if np.all(self.joint_controller.shaper.amax[:3] == self.joint_controller.shaper.amax[0]) else None,
                "amax_j4_j6": float(self.joint_controller.shaper.amax[3]) if np.all(self.joint_controller.shaper.amax[3:] == self.joint_controller.shaper.amax[3]) else None,
                "jmax_j1_j3": float(self.joint_controller.shaper.jmax[0]) if np.all(self.joint_controller.shaper.jmax[:3] == self.joint_controller.shaper.jmax[0]) else None,
                "jmax_j4_j6": float(self.joint_controller.shaper.jmax[3]) if np.all(self.joint_controller.shaper.jmax[3:] == self.joint_controller.shaper.jmax[3]) else None,
                "omega": float(self.joint_controller.shaper.omega[0]),
            },
            # ★ 控制器指纹：换过控制器而元数据不记录的话，事后分不清哪批数据能用
            controller_info={
                "mode": self.robot_control_mode,
                "arm_kp": self.joint_controller.kp.tolist(),
                "arm_kd": self.joint_controller.kd.tolist(),
                "arm_ki": self.joint_controller.ki.tolist(),
                "integral_deadband_rad": float(self.joint_controller.integral_deadband),
                "integral_limit_ratio": float(config.INTEGRAL_LIMIT_RATIO),
                "integral_rest_gate": {
                    "enabled": bool(self.joint_controller.rest_gate_enable),
                    "v": float(self.joint_controller.rest_v),
                    "v_cmd": float(self.joint_controller.rest_v_cmd),
                    "delay_s": float(self.joint_controller.rest_delay),
                    "ki_scale": float(self.joint_controller.rest_ki_scale),
                    "ramp_s": float(self.joint_controller.rest_ramp),
                },
                "friction_ff": {
                    "enabled": bool(self.joint_controller.friction_comp),
                    "fc_nm": self.joint_controller.friction_fc.tolist(),
                    "ke": float(self.joint_controller.friction_ke),
                    "kv": float(self.joint_controller.friction_kv),
                    "eps_e_rad": float(self.joint_controller.friction_eps_e),
                    "eps_v_rad_s": float(self.joint_controller.friction_eps_v),
                    "rate_nm_s": float(self.joint_controller.friction_rate),
                },
                "gripper": {
                    "mode": "mit",
                    "kp": config.GRIPPER_MIT_KP, "kd": config.GRIPPER_MIT_KD, "ki": config.GRIPPER_MIT_KI,
                    "open_rad": config.GRIPPER_OPEN_RAD, "closed_rad": config.GRIPPER_CLOSED_RAD,
                    "command_min_rad": config.GRIPPER_COMMAND_MIN_RAD,
                    "open_guard_rad": config.GRIPPER_OPEN_GUARD_RAD,
                    "friction_comp": self.gripper_controller.friction_comp,
                    "max_clamp_nm": config.GRIPPER_MAX_CLAMP_TORQUE,
                    "vmax": config.GRIPPER_VMAX,
                    "amax": config.GRIPPER_AMAX, "jmax": config.GRIPPER_JMAX,
                    "omega": config.GRIPPER_OMEGA,
                    "tmax_nm": config.GRIPPER_TMAX,
                    "contact_tau_nm": config.GRIPPER_CONTACT_TAU,
                    "contact_debounce_s": config.GRIPPER_CONTACT_DEBOUNCE_S,
                    "contact_torque_nm": config.GRIPPER_CONTACT_TORQUE,
                    "contact_kd": config.GRIPPER_CONTACT_KD,
                    "contact_only_closing": True,
                    # ★ 这一批数据里夹爪到底在不在控制回路里（2026-10-07 加）：
                    #   in_loop=False 时 action/gripper 那一维记的是**实测值**而不是
                    #   操作者意图，训练时应当 mask 掉这一维，否则等于教模型"别动夹爪"。
                    #   （爪片损伤期间采的数据就属于这种）
                    "motor_enabled": bool(self.engage_gripper_motor),
                    "in_loop": bool(self.enable_gripper),
                },
                "action_def": "action/* == 低层控制器输入（整形之前）= 策略输出空间；实际下发值见 cmd/*",
            },
            notes=self.record_notes,
        )
        # Startup/metadata work occurs before any episode. Establish a clean
        # acquisition boundary so initialization backlog is not labelled as
        # lost recording frames. Runtime loss counters are never reset again.
        for cam in (self.camera_interfaces or ([self.camera_interface] if self.camera_interface else [])):
            prepare = getattr(cam, "prepare_stream", None)
            if prepare:
                prepare()
        from .hardware_lifecycle import run_owned_workers
        run_owned_workers(self)
