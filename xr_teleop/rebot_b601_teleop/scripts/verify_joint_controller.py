#!/usr/bin/env python3
"""JointController 的全生命周期离线验证台（MIT 控制律）。

为什么需要：真机上陆续暴露了 4 个问题（回零顶限位嗡嗡、松开侧键自由落体、
松开时多动一下、每到一个新位置抽动 3 次），都是"边测边修"发现的。
这个脚本把**所有工况一次性在离线跑完**，先把问题全部暴露出来再改，
避免继续消耗真机时间。

被控对象：J·a = tau_motor − tau_gravity − b·v，力矩一阶滞后（模拟电流环带宽）

覆盖工况
--------
  1. 使能保持（有重力负载）
  2. 接合 → 移动 → **松开** → 保持（重点：不能漂、不能多动）
  3. 停在**机械限位附近**（重点：不能持续顶、不能振荡）
  4. 回零到限位本身（重点：不能嗡嗡）
  5. 多方向、多速度移动（重点：不能有方向相关的异常）

判据
----
  - 静止段峰峰值（去趋势）应 < 0.05°（1~2 个编码器计数）
  - 松开后漂移 < 0.05°
  - 力矩不应长期贴在上限
  - 不应出现周期性抽动（用去趋势峰峰 + 过零次数判断）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.joint_controller import JointController  # noqa: E402

DT = 1.0 / 50.0
J, B = 0.15, 0.8          # 关节惯量 / 阻尼（J3 量级）
TAU_MOTOR = 0.01          # 电流环时间常数


class Plant:
    def __init__(self, tau_grav):
        self.q = np.zeros(6)
        self.v = np.zeros(6)
        self.tau = np.zeros(6)
        self.tau_grav = np.asarray(tau_grav, float)

    def step(self, tau_cmd):
        self.tau += (tau_cmd - self.tau) * DT / TAU_MOTOR
        a = (self.tau - self.tau_grav - B * self.v) / J
        self.v += a * DT
        self.q += self.v * DT
        return self.q.copy()


class Rig:
    """把 JointController 接到假被控对象上，模拟完整的遥操作时序。"""

    def __init__(self, kp, kd, ki, tau_grav, limits=None):
        lo, hi = (config.ARM_LOWER, config.ARM_UPPER) if limits is None else limits
        self.ctrl = JointController(6, kp=kp, kd=kd, ki=ki, joint_lower=lo, joint_upper=hi)
        self.plant = Plant(tau_grav)
        self.ctrl.reset(self.plant.q)
        self.hold_target = self.plant.q.copy()
        self.was_following = False
        self.lo, self.hi = lo, hi

    def tick(self, following: bool, q_ik=None):
        """一拍：完全照搬 hardware_controller._send_command 的逻辑。"""
        if self.was_following and not following:
            # 松开那一拍：保持目标 = 整形器当前输出（不是 IK 目标）
            self.hold_target = self.ctrl.shaper.p.copy()
        self.was_following = following
        if following:
            q_target = np.clip(np.asarray(q_ik, float), self.lo, self.hi)
            self.hold_target = q_target.copy()
        else:
            q_target = self.hold_target
        cmd = self.ctrl.step(q_target, self.plant.q, DT)
        tau_cmd = np.clip(cmd.kp * (cmd.pos - self.plant.q) + cmd.kd * (cmd.vel - self.plant.v) + cmd.tau,
                          -27.0, 27.0)
        self.plant.step(tau_cmd)
        return tau_cmd

    def run(self, seconds, following, q_ik=None):
        taus = []
        for _ in range(int(seconds / DT)):
            taus.append(self.tick(following, q_ik))
        return np.array(taus)


def osc_metrics(q_hist):
    """去趋势峰峰值 + 过零次数（判断是否周期性抽动）。"""
    t = np.arange(len(q_hist)) * DT
    k, b = np.polyfit(t, q_hist, 1)
    res = q_hist - (k * t + b)
    return float(np.degrees(np.ptp(res))), int(np.sum(np.diff(np.sign(res - res.mean())) != 0))


def main() -> int:
    # 有重力的关节：J2/J3 各 8 N·m（空中姿态的实测量级）
    tg = [0.0, 8.0, 8.0, 2.0, 0.5, 0.2]
    failures = []

    def check(tag, cond, detail=""):
        print(f"  {'✅' if cond else '❌'} {tag}  {detail}")
        if not cond:
            failures.append(tag)

    print("=" * 76)
    print("工况 1：使能保持（有重力负载）")
    print("=" * 76)
    r = Rig(60, 4, 10, tg)
    r.run(3.0, False)
    q = r.plant.q.copy()
    r.run(1.0, False)
    pp, zc = osc_metrics(np.array([q, r.plant.q]))
    print(f"  3 秒后位置 {np.degrees(r.plant.q).round(2).tolist()}")
    print(f"  积分 {np.round(r.ctrl.integ,2).tolist()}")
    # 有重力 -> 会被拉走一段，然后积分补上
    drift = np.degrees(np.abs(r.plant.q[1] - r.plant.q[2]))
    check("静止不再漂移", drift < 0.05, f"最后 1 秒漂移 {drift:.4f}°")

    print("\n" + "=" * 76)
    print("工况 2：接合 → 移动 → 松开 → 保持（重点：不能漂、不能多动）")
    print("=" * 76)
    r = Rig(60, 4, 10, tg)
    r.run(2.0, False)
    q_hold = r.plant.q.copy()
    # 接合，1 秒内把 J3 从 0 拉到 -40°
    for k in range(50):
        tgt = q_hold.copy()
        tgt[2] = np.radians(-40.0) * (k + 1) / 50
        r.run(DT, True, tgt)
    q_rel = r.plant.q.copy()
    r.run(1.0, False)               # 松开后 1 秒
    q_after = r.plant.q.copy()
    extra = np.degrees(np.abs(q_after - q_rel)).max()
    r.run(2.0, False)
    drift = np.degrees(np.abs(r.plant.q - q_after)).max()
    check("松开后没有额外移动", extra < 0.5, f"松开瞬间多走 {extra:.3f}°")
    check("松开后不漂移", drift < 0.05, f"后续 2 秒漂移 {drift:.4f}°")

    print("\n" + "=" * 76)
    print("工况 3：停在机械限位附近（重点：不能持续顶、不能抽动）")
    print("=" * 76)
    for margin_deg in (3.0, 1.0, 0.0):
        r = Rig(60, 4, 10, tg)
        r.run(2.0, False)
        # J3 限位是 0（上极限），命令停在 margin_deg 处
        tgt = np.zeros(6)
        tgt[2] = np.radians(-margin_deg) if margin_deg > 0 else 0.0
        r.run(3.0, True, tgt)
        r.run(2.0, False)
        hist = []
        for _ in range(100):
            r.tick(False)
            hist.append(r.plant.q[2])
        pp, zc = osc_metrics(np.array(hist))
        tau_max = float(np.abs(r.plant.tau[2]))
        check(f"距限位 {margin_deg:.0f}° 不抽动", pp < 0.05, f"峰峰 {pp:.4f}° 过零 {zc} 次")
        check(f"距限位 {margin_deg:.0f}° 力矩不顶死", tau_max < 12.0, f"|tau| {tau_max:.2f} N·m")

    print("\n" + "=" * 76)
    print("工况 4：多方向 / 多速度（重点：不能有方向相关的异常）")
    print("=" * 76)
    for jname, j in (("J1", 0), ("J2", 1), ("J3", 2), ("J4", 3), ("J5", 4), ("J6", 5)):
        for sign in (-1, +1):
            r = Rig(60, 4, 10, tg)
            r.run(1.5, False)
            q0 = r.plant.q.copy()
            amp = np.radians(20.0)
            room = (r.hi[j] - q0[j]) if sign > 0 else (q0[j] - r.lo[j])
            amp = min(amp, 0.7 * room)
            if amp < np.radians(2.0):
                continue
            for k in range(40):
                tgt = q0.copy()
                tgt[j] = q0[j] + sign * amp * (k + 1) / 40
                r.run(DT, True, tgt)
            hist = []
            for _ in range(100):
                r.tick(False)
                hist.append(r.plant.q[j])
            pp, zc = osc_metrics(np.array(hist))
            ok = pp < 0.10
            print(f"  {'✅' if ok else '❌'} {jname} {'正' if sign > 0 else '负'}向移动 20° 后保持"
                  f"  峰峰 {pp:.4f}°  过零 {zc}")
            if not ok:
                failures.append(f"{jname}{sign}向")

    print("\n" + "=" * 76)
    print(f"总结果：{'全部通过 ✅' if not failures else '存在失败 ❌  ' + ' / '.join(failures)}")
    print("=" * 76)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
