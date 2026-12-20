"""通用安全动作：手柄 A 键 -> 平滑回到零位。

为什么要「平滑」：零位与当前位姿可能差很多，直接跳变等于给电机一个阶跃目标，
加速度不受控，会激发结构振动（这台臂刚度高、质量轻、阻尼低）。
这里用最小 jerk（五次多项式）插值，速度/加速度两端都为 0。
"""

from __future__ import annotations

import time

import numpy as np

from . import config
from .reference_shaper import JointReferenceShaper


class ReturnToZeroMixin:
    """给仿真/真机控制器加「A 键平滑回零位」。

    依赖宿主类提供：placo_robot, _joint_idx, manipulator_config,
    ref_ee_xyz/ref_ee_quat/ref_controller_xyz/ref_controller_quat,
    xr_client, sync_end_effector_poses_to_placo_tasks(), _update_ik()。
    """

    def _init_return_to_zero(self, duration: float = 2.0) -> None:
        self.return_duration = float(duration)
        self.return_duration_actual = float(duration)
        self._returning = False
        self._return_q0: np.ndarray | None = None
        self._return_t0 = 0.0
        self._prev_a_button = False
        # 轨迹走完后，还要等实测关节真正到位；给个上限避免卡死。
        #
        # 2026-10-06 真机修正：原来 8.0 s + "残差 < 1.5°" 的判据**永远不可能满足** ——
        # J3 静摩擦卡滞的稳定残差就是 2.3~2.9°（见 ACCEPTANCE §9.4），所以每次都要
        # 死等满 8 s。操作者的体感就是"按 A 回零后手臂 5~6 秒不跟随手柄"。
        # 现在改成：①判据用"误差不再下降"（真到位）；②上限收到 3 s；
        # ③settle 阶段捏侧键可直接接管（见 _drive_return_to_zero）。
        self._return_settle_timeout = 3.0
        self._return_last_err: float | None = None
        self._return_improve_t = 0.0

    def _return_actual_max(self) -> float:
        """宿主类覆盖：返回"实测关节角偏离零位的最大绝对值"(rad)。

        没有实测量的宿主（如纯仿真）返回 0.0，表示立即视为到位。
        """
        return 0.0

    # ------------------------------------------------------------------ 触发
    def _poll_return_button(self) -> None:
        a = self.xr_client.get_button_state_by_name("A")
        if a and not self._prev_a_button and not self._returning:
            self._start_return_to_zero()
        self._prev_a_button = a

    def _start_return_to_zero(self) -> None:
        self._return_q0 = np.array(
            [self.placo_robot.state.q[self._joint_idx[n]] for n in config.ARM_JOINT_NAMES],
            dtype=np.float64,
        )
        # 时长按距离自适应：最小 jerk 的峰值速度是 1.875·D/T，要求它不超过整形上限，
        # 否则指令会被整形器削掉、2 秒走不完，手臂停在半路（这正是"按好几次才回得去"的原因）。
        shaper_vmax = float(getattr(self, "effective_vmax", 0.0) or 0.0)
        dist = float(np.max(np.abs(self._return_q0)))
        if shaper_vmax > 1e-6 and dist > 1e-6:
            need = 1.875 * dist / shaper_vmax * 1.15 + 0.3
            self.return_duration_actual = max(self.return_duration, need)
        else:
            self.return_duration_actual = self.return_duration
        self._return_t0 = time.time()
        self._returning = True
        self._return_last_err = None
        self._return_improve_t = time.time()
        print(
            f"[安全] 开始平滑回零位（{self.return_duration_actual:.1f}s，"
            f"最大行程 {np.degrees(dist):.0f}°，整形上限 {shaper_vmax:.2f} rad/s）"
            f" 起点(deg)={np.degrees(self._return_q0).round(1).tolist()}"
        )

    # ------------------------------------------------------------------ 驱动
    def _drive_return_to_zero(self) -> bool:
        """回零过程中接管本帧运动，返回 True 表示已接管。"""
        if not self._returning:
            return False

        elapsed = time.time() - self._return_t0
        s = elapsed / max(self.return_duration_actual, 1e-6)
        s = float(np.clip(s, 0.0, 1.0))
        # 五次多项式（minimum jerk）：s=0/1 处速度、加速度均为 0
        alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        q = (1.0 - alpha) * self._return_q0

        for i, name in enumerate(config.ARM_JOINT_NAMES):
            self.placo_robot.state.q[self._joint_idx[name]] = float(q[i])
        self.placo_robot.update_kinematics()

        if s >= 1.0:
            # 轨迹已走完，但**不能就此收手**：整形器限速 + 电机滞后意味着真机
            # 可能还差得远。继续把目标钉在零位，直到实测到位（或超时）。
            err = float(self._return_actual_max())
            now = time.time()
            # ① 真到位（理想情况）
            settled = err < np.radians(1.5)
            # ② "停稳"：误差不再下降。静摩擦卡滞时残差会停在 2~3° 不动，
            #    这已经是物理极限，再等下去只是白等 —— 判据必须能认这个账。
            if self._return_last_err is None or err < self._return_last_err - np.radians(0.05):
                self._return_last_err = err
                self._return_improve_t = now
            parked = (now - self._return_improve_t) > 0.5
            # ③ 操作者捏侧键 = 想立刻接管，提前交出控制权
            takeover = elapsed > 0.5 and self._clutch_wants_control()
            overtime = elapsed > self.return_duration_actual + self._return_settle_timeout
            if settled or parked or takeover or overtime:
                if overtime and not settled:
                    print(f"[安全] 回零等待超时，实测仍差 {np.degrees(err):.1f}°，就此结束")
                elif parked and not settled:
                    print(f"[安全] 回零已停稳（残差 {np.degrees(err):.1f}°，静摩擦卡滞），提前结束")
                elif takeover:
                    print("[安全] 检测到捏侧键，提前结束回零、交还控制权")
                self._finish_return_to_zero()
        return True

    def _clutch_wants_control(self) -> bool:
        """操作者是否正在捏"跟随"键（握把/扳机）。读不到就当作没有。"""
        try:
            name = self.manipulator_config["right_arm"]["control_trigger"]
            return float(self.xr_client.get_key_value_by_name(name)) > 0.9
        except Exception:  # noqa: BLE001
            return False

    def _finish_return_to_zero(self) -> None:
        self._returning = False
        residual = float(self._return_actual_max())
        # 把 IK 目标对齐到零位，并清空基准，避免下一帧目标跳变
        self.sync_end_effector_poses_to_placo_tasks()
        for name in self.manipulator_config:
            self.ref_ee_xyz[name] = None
            self.ref_ee_quat[name] = None
            self.ref_controller_xyz[name] = None
            self.ref_controller_quat[name] = None
        print(f"[安全] 已回到零位（实测残差 {np.degrees(residual):.2f}°）。"
              f"重新捏住侧键即可继续遥操作。")

    # ------------------------------------------------------------------ 钩子
    def _update_ik(self):
        self._poll_return_button()
        if self._drive_return_to_zero():
            return
        super()._update_ik()


class JointShapingMixin:
    """给控制器加一层关节参考整形（限速/限加速度/限加加速度）。

    目的：抑制运动过程中的结构振动。依据见 reference_shaper.py 顶部注释。
    整形后的值要 *写回* 被控对象的状态（真机是发给电机，仿真写回 placo state），
    这样下一周期 IK 从整形后的位姿出发，等价于真机上「从实测位姿出发」。
    """

    def _init_shaper(
        self,
        vmax: float | None,
        enabled: bool = True,
        speed_margin: float = config.SHAPER_SPEED_MARGIN,
        shaper_vmax: float | None = None,
    ) -> None:
        # vmax=None 表示"不覆盖电机 vlim、用官方 yaml 值"，
        # 此时按官方最大值做兜底
        base_vmax = config.OFFICIAL_VLIM_MAX if vmax is None else float(vmax)
        # 整形速度上限：优先用显式指定的（与电机 vlim **解耦**），
        # 否则退回 vlim × 余量。绑在一起会出问题——官方 vlim 5.0 × 0.5 = 2.5 rad/s 等于没限速。
        sv = float(shaper_vmax) if shaper_vmax is not None else base_vmax * float(speed_margin)
        v, a, j = config.shaper_limits(sv)
        self.shaper = JointReferenceShaper(v, a, j, omega=config.SHAPER_OMEGA)
        self._shape_t_last: float | None = None
        self.shaping_enabled = bool(enabled)
        self.shaper_vmax = sv
        self.motor_vlim = base_vmax
        # 实际生效的速度上限：开整形时是整形 vmax，关整形时是电机 vlim。
        # 回零时长要按**实际生效**的那个算，否则关整形时会算得过长。
        self.effective_vmax = sv if enabled else base_vmax
        if not enabled:
            print("[整形] 已关闭参考整形（仅用于对比实验，真机不建议）")
        else:
            print(
                f"[整形] 开：速度上限 {sv:.3f} rad/s，"
                f"amax={config.SHAPER_AMAX_J1_J3}/{config.SHAPER_AMAX_J4_J6} rad/s²，"
                f"jmax={config.SHAPER_JMAX_J1_J3:.0f}/{config.SHAPER_JMAX_J4_J6:.0f} rad/s³，"
                f"ω={config.SHAPER_OMEGA}"
            )

    def _sync_shaper(self, p) -> None:
        """位置/速度/加速度全部归零重设（使能、冻结、离合器松开时调用）。"""
        self.shaper.sync_to(p)
        self._shape_t_last = None

    def _shape_arm_targets(self, target) -> np.ndarray:
        """按实测控制周期推进整形器，返回这一拍实际下发的关节角。"""
        now = time.time()
        dt = self.dt if self._shape_t_last is None else (now - self._shape_t_last)
        self._shape_t_last = now
        if not self.shaping_enabled:
            return np.asarray(target, dtype=np.float64).reshape(-1)
        return self.shaper.step(target, dt)
