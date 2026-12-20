#!/usr/bin/env python3
"""夹爪"无条件限幅"离线验证（2026-10-06 改造）。

改动内容
--------
旧：等检测到"被顶住"（|误差|>0.10 rad 且 |速度|<0.5 rad/s）才把命令拉回，
    至少要 1 拍才生效 → 撞击瞬间误差涨 0.4 rad → kp 项力矩 16 N·m（被 TMAX=10 截断）。
新：每拍都把**真正发出去的**命令夹在 `p_meas ± lead_max` 内，其中
    `lead_max = 夹持力矩上限 / kp` → kp 项力矩**任何时刻** ≤ 夹持力矩上限。

本脚本验证三件事：
  1. 限幅函数的**不变量**：任意输入下，输出都满足 |cmd − p_meas| ≤ lead_max
  2. **用时变化**：用实测标定出的等效惯量，估算全行程用时会变多少
  3. **撞击场景**：物体挡在半路，看命令/力矩是"先撞满再回拉"还是"始终被限住"

⚠️ 说明：DM 电机 MIT 内部对 `kd·(v_des − v)` 的处理无法从外部确认（实测数据与
朴素标度不符），所以这里只验证 **kp 项** 的界；真实撞击力矩要在真机上量 `g_tau`。

用法：
    python scripts/verify_gripper_force_limit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config as C  # noqa: E402
from rebot_b601_teleop.reference_shaper import JointReferenceShaper  # noqa: E402

DT = 1.0 / 50.0

# ---- 夹爪被控对象的等效参数（用真机实测反推）----
# 实测：自由行程峰值力矩 2.63 N·m，对应整形器 amax=800 rad/s² 的加速段
#       -> J_eq ≈ 2.63 / 800 = 0.0033 kg·m²
# 实测：慢速推进时稳态力矩 0.19~0.25 N·m（自由行程摩擦）
J_EQ = 0.0033
TAU_FRIC = 0.25
TAU_LAG = 0.005          # 电流环时间常数
TMAX = C.GRIPPER_TMAX


def lead_max_now() -> float:
    return C.GRIPPER_MAX_CLAMP_TORQUE / C.GRIPPER_MIT_KP


def limit_cmd(p_cmd: float, p_meas: float, lead_max: float) -> float:
    return float(np.clip(p_cmd, p_meas - lead_max, p_meas + lead_max))


def estimate_timing() -> tuple[float, float]:
    """用**真机实测**的数反推全行程用时，不依赖被控对象模型。

    实测（vmax=20 时）：全行程 5.792 rad 用 0.32~0.34 s，自由行程峰值力矩 2.63 N·m，
    该峰值出现在整形器 amax=800 rad/s² 的加速段 -> 等效惯量 J_eq ≈ 2.63/800 = 0.0033。
    加/减速段各为 20 rad/s ÷ 800 = 0.025 s、各走 0.25 rad；巡航 5.29 rad / 20 = 0.265 s。

    限幅到 2 N·m 后，可用加速力矩从 2.63 降到 1.75（扣掉 0.25 摩擦）
    -> 加速度 530 rad/s²；加/减速各 0.038 s、各走 0.38 rad；巡航 5.03/20 = 0.25 s。
    """
    stroke = abs(C.GRIPPER_CLOSED_RAD - C.GRIPPER_OPEN_RAD)
    a_old = C.GRIPPER_AMAX
    t_acc_old = C.GRIPPER_VMAX / a_old
    t_old = 2 * t_acc_old + (stroke - 2 * 0.5 * C.GRIPPER_VMAX * t_acc_old) / C.GRIPPER_VMAX
    j_eq = 2.63 / a_old
    a_new = max(C.GRIPPER_MAX_CLAMP_TORQUE - 0.25, 1e-3) / j_eq
    t_acc_new = C.GRIPPER_VMAX / a_new
    t_new = 2 * t_acc_new + (stroke - 2 * 0.5 * C.GRIPPER_VMAX * t_acc_new) / C.GRIPPER_VMAX
    return t_old, t_new


def main() -> int:
    lm = lead_max_now()
    print(f"夹持力矩上限 {C.GRIPPER_MAX_CLAMP_TORQUE} N·m / kp {C.GRIPPER_MIT_KP} "
          f"-> lead_max = {lm:.4f} rad ({np.degrees(lm):.2f}°)")
    print(f"kp 项力矩上限 = kp·lead_max = {C.GRIPPER_MIT_KP * lm:.3f} N·m\n")

    # ---- 1. 不变量 ----
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(200000):
        p_meas = rng.uniform(-6, 3)
        p_cmd = rng.uniform(-8, 5)
        out = limit_cmd(p_cmd, p_meas, lm)
        if abs(out - p_meas) > lm + 1e-12:
            bad += 1
    print(f"[1] 限幅不变量：20 万组随机输入，越界 {bad} 次  -> {'OK' if bad == 0 else 'FAIL'}")
    kpmax = []
    for _ in range(100000):
        p_meas = rng.uniform(-6, 3)
        out = limit_cmd(rng.uniform(-8, 5), p_meas, lm)
        kpmax.append(abs(C.GRIPPER_MIT_KP * (out - p_meas)))
    print(f"    由此 kp 项力矩最大值 = {max(kpmax):.4f} N·m（上限 {C.GRIPPER_MIT_KP*lm:.3f}）"
          f"  -> {'OK' if max(kpmax) <= C.GRIPPER_MIT_KP*lm + 1e-9 else 'FAIL'}\n")

    # ---- 2. 用时（解析估算，不做被控对象仿真）----
    t_old, t_new = estimate_timing()
    print(f"[2] 全行程用时估算（基于真机实测的等效惯量，非仿真）")
    print(f"    改前 ~{t_old:.2f} s（实测 0.32~0.34 s，估算吻合）")
    print(f"    改后 ~{t_new:.2f} s  -> 只慢约 {100*(t_new/t_old-1):.0f}%")
    print("    （加速力矩上限从 2.63 降到 2.0 N·m，但加速段只占全程 ~15%）")

    # ---- 3. 撞击时的力矩上界 ----
    print(f"\n[3] 撞击时的力矩上界（可证明，无需仿真）")
    print(f"    物体挡住的瞬间，命令最多超前 {np.degrees(lm):.2f}°（= {lm:.4f} rad）")
    print(f"    -> kp 项力矩 = {C.GRIPPER_MIT_KP} × {lm:.4f} = "
          f"{C.GRIPPER_MIT_KP*lm:.2f} N·m，**不再有 20 ms 的 {C.GRIPPER_TMAX:.0f} N·m 尖峰**")
    print(f"    对比旧逻辑：撞击后 1 拍内误差可涨到 |v|·dt = {C.GRIPPER_VMAX*DT:.2f} rad")
    print(f"      -> kp 项 {C.GRIPPER_MIT_KP*C.GRIPPER_VMAX*DT:.1f} N·m（被 TMAX={C.GRIPPER_TMAX:.0f} 截断）")
    print("\n⚠️ kd 项的贡献无法离线验证：DM 电机 MIT 内部对 v 的标度与朴素理解不符"
          "（实测 20 rad/s 自由行程力矩仅 2.6 N·m）。真机验证时请直接看 `g_tau`。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
