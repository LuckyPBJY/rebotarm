#!/usr/bin/env python3
"""第二阶段：真机遥操作（危险操作，务必先跑通 teleop_sim.py）。

首次运行建议：
    python scripts/teleop_real.py --arm-vlim 0.3 --max-joint-step-deg 1.5

安全提醒：
  - 先确认机械臂周围 1 米无人/无障碍，手放在电源开关上
  - 捏住右手侧键才跟随手柄，松开即保持
  - 手柄 A 键 = 冻结；物理断电 = 真正的急停
  - 默认不驱动夹爪（--enable-gripper 打开，且需先低速验证映射）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import tyro  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController  # noqa: E402


def main(
    urdf_path: str = config.DEFAULT_REAL_URDF_PATH,
    ee_frame: str = config.TCP_FRAME_NAME,
    port: str = config.DEFAULT_ARM_PORT,
    hw_yaml: str | None = None,
    scale_factor: float = config.DEFAULT_REAL_SCALE_FACTOR,
    arm_vlim: float | None = config.DEFAULT_VLIM,
    max_joint_step_deg: float = float(np.degrees(config.DEFAULT_MAX_JOINT_STEP_RAD)),
    enable_gripper: bool = False,
    engage_gripper_motor: bool = True,
    control_rate_hz: int = config.DEFAULT_CONTROL_RATE_HZ,
    visualize_placo: bool = False,
    enable_log_data: bool = False,
    log_dir: str = config.DEFAULT_LOG_DIR,
    enable_camera: bool = False,
    camera_mode: str = "process",
    # 第二台相机的默认值来自 config.CAMERAS[1]（配置收口到 config.py）
    camera2_serial: str | None = (config.CAMERAS[1]["serial"]
                                  if len(config.CAMERAS) > 1 else None),
    camera2_width: int = (config.CAMERAS[1]["width"] if len(config.CAMERAS) > 1 else 848),
    camera2_height: int = (config.CAMERAS[1]["height"] if len(config.CAMERAS) > 1 else 480),
    camera2_fps: int = (config.CAMERAS[1]["fps"] if len(config.CAMERAS) > 1 else 30),
    no_camera2: bool = False,   # 只开第一台（排查用）
    camera_serial: str = config.DEFAULT_CAMERA_SERIAL,
    enable_camera_depth: bool = False,
    camera_global_time: bool = True,
    camera_lock_exposure: bool = False,
    camera_width: int = config.DEFAULT_CAMERA_WIDTH,
    camera_height: int = config.DEFAULT_CAMERA_HEIGHT,
    camera_fps: int = config.DEFAULT_CAMERA_FPS,
    camera_jpg_quality: int = 85,
    return_duration: float = 2.0,
    enable_shaping: bool = True,
    enable_hold_transfer: bool = False,  # Candidate: enable only for an authorized A/B test
    smooth_velocity_limit: bool = False,  # Opt-in anticipatory velocity-boundary shaping
    continuous_limit_guard: bool = False,  # Candidate: continuous near-limit drive protection
    ik_step_guard: bool = False,  # Candidate: bounded QP retry only for large IK steps
    arm_vmax: list[float] | None = None,  # Optional J1–J6 limits; overrides scalar shaper_vmax for the arm
    arm_amax: list[float] | None = None,  # Arm-only acceleration limits; gripper is independent
    arm_jmax: list[float] | None = None,  # Arm-only jerk limits
    arm_dynamic_friction_rate: float | None = None,  # Nm/s; opt-in motion-only friction ramp
    arm_omega: float = config.SHAPER_OMEGA,  # Arm-only reference response; gripper/simulation unchanged
    shaper_vmax: float | None = config.DEFAULT_SHAPER_VMAX,
    mit_kp: float | list[float] = config.MIT_KP_DEFAULT,
    mit_kd: list | None = None,   # None=用 config.MIT_KD_DEFAULT（列表；注解成 float 会让 tyro --help 崩）
    mit_ki: float = config.MIT_KI_DEFAULT,
    telemetry_path: str | None = None,
    tune_file: str | None = None,
    enable_record: bool = False,
    record_dir: str = config.DEFAULT_RECORD_DIR,
    task_text: str = "unspecified task",
    record_notes: str = "",
    profile: bool = False,
    feedback_batch: bool = False,
    feedback_timeout_ms: float = 4.,
    feedback_skew_ms: float = 2.,
    feedback_total_timeout_ms: float | None = None,
    feedback_sdk_hash: str | None = None,
):
    """Pico 手柄遥操作真实 B601-DM。

    录制按键：B = 开始/结束（成功）、右摇杆按下 = 结束（失败）、Y = 丢弃当前 episode
    建议一次会话只做一个任务（--task-text 写清楚），任务文本会写进 HDF5。

    真机调试（推荐）：
        --telemetry-path /tmp/arm_telemetry.csv   逐拍 50 Hz 记录，实时打印抽动/嗡鸣
        --tune-file /tmp/arm_tune.json            改这个 JSON 即热更新增益，不用重启回零
    """
    # Validate before constructing hardware; legacy scalar CLI remains valid.
    kp_values = np.asarray(mit_kp, dtype=float)
    if (kp_values.ndim > 1 or kp_values.size not in (1, 6)
            or not np.isfinite(kp_values).all()
            or np.any((kp_values <= 0) | (kp_values > 500))):
        raise ValueError("mit_kp must be one or six finite gains in (0, 500]")
    if kp_values.size == 1:
        mit_kp = float(kp_values.reshape(-1)[0])
    if arm_vmax is not None:
        velocity_limits = np.asarray(arm_vmax, dtype=float)
        if velocity_limits.shape != (6,) or not np.all(np.isfinite(velocity_limits) & (velocity_limits > 0)):
            raise ValueError('arm_vmax must contain six finite positive limits')
        arm_vmax = velocity_limits.tolist()
    controller = RebotB601DMHardwareController(
        feedback_batch=feedback_batch,feedback_timeout_ms=feedback_timeout_ms,feedback_skew_ms=feedback_skew_ms,
        feedback_sdk_hash=feedback_sdk_hash,
        feedback_total_timeout_ms=feedback_total_timeout_ms,
        robot_urdf_path=urdf_path,
        ee_frame=ee_frame,
        port=port,
        hw_yaml=hw_yaml,
        scale_factor=scale_factor,
        arm_vlim=arm_vlim,
        max_joint_step_deg=max_joint_step_deg,
        enable_gripper=enable_gripper,
        engage_gripper_motor=engage_gripper_motor,
        control_rate_hz=control_rate_hz,
        visualize_placo=visualize_placo,
        enable_log_data=enable_log_data,
        log_dir=log_dir,
        enable_camera=enable_camera,
        camera_mode=camera_mode,
        cameras=([
            {"serial": camera_serial, "width": camera_width, "height": camera_height,
             "fps": camera_fps, "mount": "base", "rotate": 0},
            # D405 不支持 SDK rotation；180° 在相机子进程编码前软件旋转，
            # 保证录制/HDF5/LeRobot 拿到的就是转好的图。
            {"serial": camera2_serial, "width": camera2_width, "height": camera2_height,
             "fps": camera2_fps, "mount": "wrist", "rotate": 180},
        ] if (camera2_serial and not no_camera2) else None),
        camera_serial=camera_serial,
        enable_camera_depth=enable_camera_depth,
        camera_global_time=camera_global_time,
        camera_lock_exposure=camera_lock_exposure,
        camera_width=camera_width,
        camera_height=camera_height,
        camera_fps=camera_fps,
        camera_jpg_quality=camera_jpg_quality,
        return_duration=return_duration,
        enable_shaping=enable_shaping,
        enable_hold_transfer=enable_hold_transfer,
        smooth_velocity_limit=smooth_velocity_limit,
        continuous_limit_guard=continuous_limit_guard,
        ik_step_guard=ik_step_guard,
        arm_vmax=arm_vmax,
        arm_amax=arm_amax, arm_jmax=arm_jmax,
        arm_dynamic_friction_rate=arm_dynamic_friction_rate,
        arm_omega=arm_omega,
        shaper_vmax=shaper_vmax,
        mit_kp=mit_kp,
        mit_kd=(config.MIT_KD_DEFAULT if mit_kd is None else mit_kd),
        mit_ki=mit_ki,
        telemetry_path=telemetry_path,
        tune_file=tune_file,
        enable_record=enable_record,
        record_dir=record_dir,
        task_text=task_text,
        record_notes=record_notes,
        profile=profile,
    )
    controller.run()


if __name__ == "__main__":
    tyro.cli(main)
