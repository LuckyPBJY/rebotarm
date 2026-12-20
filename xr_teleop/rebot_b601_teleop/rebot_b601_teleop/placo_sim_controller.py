"""第一阶段：纯仿真遥操作控制器（placo IK + meshcat 可视化，不碰真机）。

用于在接真机之前核验：
  1. 手柄 -> 末端位姿的坐标映射方向是否正确
  2. scale_factor 手感
  3. 离合器（捏住右手侧键）行为
  4. 夹爪开合方向
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import meshcat.transformations as tf
import numpy as np

from xrobotoolkit_teleop.common.base_teleop_controller import BaseTeleopController
from xrobotoolkit_teleop.utils.geometry import R_HEADSET_TO_WORLD

from . import config
from .recorder import RecordingMixin
from .safety import JointShapingMixin, ReturnToZeroMixin


class RebotB601DMPlacoSimController(
    ReturnToZeroMixin, JointShapingMixin, RecordingMixin, BaseTeleopController
):
    """B601-DM 的仿真遥操作控制器。不连接、不使能任何硬件。"""

    def __init__(
        self,
        robot_urdf_path: str = config.DEFAULT_URDF_PATH,
        manipulator_config: Optional[Dict[str, Dict[str, Any]]] = None,
        scale_factor: float = config.DEFAULT_SCALE_FACTOR,
        q_init: Optional[np.ndarray] = None,
        dt: float = 1.0 / config.DEFAULT_CONTROL_RATE_HZ,
        R_headset_world: np.ndarray = R_HEADSET_TO_WORLD,
        floating_base: bool = False,
        return_duration: float = 2.0,
        camera_view: str = config.DEFAULT_CAMERA_VIEW,
        arm_vlim: float = config.DEFAULT_VLIM,
        enable_shaping: bool = True,
        enable_record: bool = False,
        record_dir: str = config.DEFAULT_RECORD_DIR,
        task_text: str = "unspecified task",
        record_notes: str = "",
        viz_rate_hz: float = 25.0,
        profile: bool = False,
    ):
        super().__init__(
            robot_urdf_path=robot_urdf_path,
            # TCP 写在 URDF 里（gripper_tcp），这里按**实际的** urdf 解析，
            # 换 URDF 就自动换末端控制点，不用改代码。
            manipulator_config=manipulator_config or config.ee_manipulator_config(robot_urdf_path),
            floating_base=floating_base,
            R_headset_world=R_headset_world,
            scale_factor=scale_factor,
            q_init=config.Q_INIT if q_init is None else q_init,
            dt=dt,
        )

        # IK 解必须满足关节限位（仿真也照做，保证与真机行为一致）
        self.solver.enable_joint_limits(True)
        self._joint_idx = config.joint_offsets(self.placo_robot)
        self._last_reported_ratio: float | None = None
        self._init_return_to_zero(duration=return_duration)
        # 仿真里也套同一层整形，这样真机的跟踪迟滞手感可以提前感受到
        self._init_shaper(arm_vlim, enabled=enable_shaping)
        self._sync_shaper(config.Q_INIT[:6])

        # 仿真里的"实际状态"= 上一拍整形后的输出（等价于真机的实测位姿）
        self._sim_actual = config.Q_INIT[:6].copy()
        self._sim_gripper_prev = 0.0
        self._sim_ee_pos = np.full(3, np.nan)
        self._sim_ee_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._last_control_dt = dt
        self._last_cmd_ns: float | None = None
        # meshcat 的 display() 每拍都要整模型序列化，很贵；可视化降频，控制节拍不受影响
        self._viz_period = 1.0 / max(viz_rate_hz, 1e-6)
        self._last_viz_t = 0.0

        self.profile = bool(profile)
        self._prof = {"n": 0, "ik": 0.0, "send": 0.0, "viz": 0.0, "loop": 0.0}
        self._init_placo_viz()
        self._set_camera_view(camera_view)
        self._init_recording(
            enabled=enable_record,
            record_dir=record_dir,
            task_text=task_text,
            robot="reBot B601-DM (sim)",
            urdf_path=robot_urdf_path,
            control_rate_hz=1.0 / dt,
            camera_info=[],
            simulated=True,
            shaper_info={
                "enabled": enable_shaping,
                "vmax": arm_vlim,
                "amax_j1_j3": config.SHAPER_AMAX_J1_J3,
                "amax_j4_j6": config.SHAPER_AMAX_J4_J6,
                "jmax_j1_j3": config.SHAPER_JMAX_J1_J3,
                "jmax_j4_j6": config.SHAPER_JMAX_J4_J6,
                "omega": config.SHAPER_OMEGA,
            },
            notes=record_notes,
        )

        print("=" * 66)
        print(" reBot B601-DM 仿真遥操作（未连接真机）")
        print("  捏住右手侧键(right grip) > 0.9 = 离合器接合，可拖动虚拟机械臂")
        print("  松开侧键 = 离合器释放，姿态保持不动，重新捏住即重新对基准")
        print("  右手扳机(right trigger) = 夹爪，0=张开 1=闭合")
        print("  手柄 A 键 = 平滑回到零位")
        print("  Ctrl+C 退出")
        print("=" * 66)

    # ------------------------------------------------------------------ 视角
    def _set_camera_view(self, view: str) -> None:
        """设置 meshcat 相机位置（只改变观察角度，不影响任何运动学）。"""
        if view not in config.CAMERA_LOCAL_POSITIONS:
            print(f"[相机] 未知视角 {view!r}，可选：{list(config.CAMERA_LOCAL_POSITIONS)}")
            return
        pos = config.CAMERA_LOCAL_POSITIONS[view]
        self.placo_vis.viewer["/Cameras/default/rotated/<object>"].set_property("position", pos)
        print(f"[相机] 视角 = {view}，相机局部位置 {pos}（鼠标左键拖动可随时改）")

    # ---------------------------------------------------------------- 基类接口
    def _robot_setup(self):
        """仿真：无硬件需要初始化。"""
        pass

    def _update_robot_state(self):
        """仿真：状态由 IK 求解器自己维护，无需从硬件读取。"""
        pass

    def _get_link_pose(self, link_name: str):
        T = self.placo_robot.get_T_world_frame(link_name)
        return T[:3, 3].copy(), tf.quaternion_from_matrix(T)

    def _send_command(self):
        """仿真：把夹爪目标写进模型并刷新可视化。"""
        # 注意：基类只在硬件线程里调用 _update_gripper_target()，
        # 仿真循环必须自己调，否则扳机值不会被读进来。
        self._update_gripper_target()
        self._apply_gripper_targets()
        self._shape_arm_state()
        self._record_tick()
        self._report_gripper()
        self._throttled_viz()

    def _throttled_viz(self):
        now = time.monotonic()
        if now - self._last_viz_t < self._viz_period:
            return
        self._last_viz_t = now
        self._update_placo_viz()

    def _shape_arm_state(self):
        """把 IK 解经整形器限幅后写回模型状态（等价于真机下发给电机）。"""
        target = np.clip(
            np.array([self.placo_robot.state.q[self._joint_idx[n]] for n in config.ARM_JOINT_NAMES]),
            config.ARM_LOWER,
            config.ARM_UPPER,
        )
        cmd = self._shape_arm_targets(target)
        for i, name in enumerate(config.ARM_JOINT_NAMES):
            self.placo_robot.state.q[self._joint_idx[name]] = float(cmd[i])
        self.placo_robot.update_kinematics()
        # 这一拍动作执行完后，模型所处的位姿 = 下一拍开始时的"实测"位姿
        T = self.placo_robot.get_T_world_frame(self.manipulator_config["right_arm"]["link_name"])
        self._sim_ee_pos = T[:3, 3].copy()
        self._sim_ee_quat = tf.quaternion_from_matrix(T)
        self._sim_actual = np.asarray(cmd, dtype=np.float64).copy()

    # ---------------------------------------------------------------------- 采集
    def _return_actual_max(self) -> float:
        """仿真里"实测"就是上一拍整形后的输出。"""
        return float(np.max(np.abs(self._sim_actual))) if self._sim_actual is not None else 0.0

    def _record_tick(self) -> None:
        if self.recorder is None:
            return
        now = time.monotonic_ns()
        if self._last_cmd_ns is not None:
            self._last_control_dt = (now - self._last_cmd_ns) / 1e9
        self._last_cmd_ns = now

        g_travel_now = float(np.clip(self.placo_robot.state.q[self._joint_idx[config.GRIPPER_JOINT_NAME]], *config.GRIPPER_LIMITS))
        obs = {
            "qpos": np.concatenate([self._sim_actual, [self._sim_gripper_prev]]),
            "qvel": np.zeros(7),
            "qtau": np.zeros(7),
            "ee_pos": self._sim_ee_pos,
            "ee_quat": self._sim_ee_quat,
            "gripper": [self._sim_gripper_prev],
            "gripper_motor_rad": [np.nan],
        }
        action = {
            "qpos": np.concatenate([self._sim_actual, [g_travel_now]]),
            "gripper": [g_travel_now],
            "gripper_motor_rad": [np.nan],
        }
        flags = {
            "clutch_active": bool(self.active.get("right_arm", False)),
            "frozen": False,
            "returning": bool(self._returning),
        }
        # IK 目标位姿：只有离合器接合、未在回零时才是本拍真正追的目标
        target_valid = bool(self.active.get("right_arm", False)) and not self._returning
        try:
            task = self.effector_task["right_arm"]
            if self.effector_control_mode.get("right_arm") == "position":
                t_pos = np.asarray(task.target_world, dtype=np.float64).reshape(3)
                t_quat = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                T = np.asarray(task.T_world_frame, dtype=np.float64).reshape(4, 4)
                t_pos = T[:3, 3]
                t_quat = tf.quaternion_from_matrix(T)
            target = {"ee_pos": t_pos.copy(), "ee_quat": t_quat, "valid": target_valid}
        except Exception:  # noqa: BLE001
            target = {"ee_pos": np.full(3, np.nan), "ee_quat": np.array([1.0, 0, 0, 0]), "valid": False}

        self._sim_gripper_prev = g_travel_now
        self._recording_tick(obs=obs, action=action, flags=flags, target=target, frames=None)

    def _report_gripper(self):
        """夹爪开度变化超过 2% 时打印一次，便于验证扳机链路。"""
        travel = float(self.gripper_pos_target["right_arm"].get(config.GRIPPER_JOINT_NAME, 0.0))
        ratio = travel / config.GRIPPER_TRAVEL_M
        if self._last_reported_ratio is None or abs(ratio - self._last_reported_ratio) > 0.02:
            self._last_reported_ratio = ratio
            print(f"[夹爪] 开度 {ratio * 100:5.1f}%  (0%=闭合, 100%=全开)")

    # ------------------------------------------------------------------- 夹爪
    def _apply_gripper_targets(self):
        for name, cfg in self.manipulator_config.items():
            gripper_cfg = cfg.get("gripper_config")
            if not gripper_cfg:
                continue
            for joint_name, target in self.gripper_pos_target[name].items():
                idx = self._joint_idx.get(joint_name)
                if idx is None:
                    continue
                self.placo_robot.state.q[idx] = float(np.clip(target, *config.GRIPPER_LIMITS))

        left = self._joint_idx.get(config.GRIPPER_JOINT_NAME)
        right = self._joint_idx.get(config.GRIPPER_MIMIC_JOINT_NAME)
        if left is not None and right is not None:
            # URDF 里 finger_right 是 mimic joint，pinocchio 不支持 mimic，手动镜像
            self.placo_robot.state.q[right] = -self.placo_robot.state.q[left]

    # --------------------------------------------------------------- 主循环
    def run(self):
        self._report_profile(force=True)
        try:
            next_t = time.monotonic()
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                self._update_ik()
                t1 = time.perf_counter()
                self._send_command()
                t2 = time.perf_counter()

                if self.profile:
                    self._prof["n"] += 1
                    self._prof["ik"] += t1 - t0
                    self._prof["send"] += t2 - t1

                # 截止时间调度：以绝对时间为基准，避免每拍误差累积
                next_t += self.dt
                now = time.monotonic()
                if next_t > now:
                    time.sleep(next_t - now)
                elif now - next_t > 2 * self.dt:
                    # 落后太多就不追了，直接重新对齐（否则会连续满速追赶）
                    next_t = now

                if self.profile:
                    self._prof["loop"] += time.perf_counter() - t0
                    self._report_profile()
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C，仿真停止。")
            self._report_profile(force=True)
        finally:
            self._close_recording()
            self.xr_client.close()
            print("仿真已退出。")

    def _report_profile(self, force: bool = False):
        if not self.profile:
            return
        n = self._prof["n"]
        if n == 0 or (n % 200 != 0 and not force):
            return
        ms = lambda x: x / n * 1000  # noqa: E731
        print(
            f"[性能] {n} 拍  平均 IK {ms(self._prof['ik']):.2f} ms  "
            f"send+viz {ms(self._prof['send']):.2f} ms  整拍 {ms(self._prof['loop']):.2f} ms  "
            f"实测 {n / max(self._prof['loop'], 1e-9):.1f} Hz"
        )
        self._prof = {"n": 0, "ik": 0.0, "send": 0.0, "viz": 0.0, "loop": 0.0}
