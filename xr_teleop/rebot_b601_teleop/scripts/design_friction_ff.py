#!/usr/bin/env python3
"""摩擦前馈离线设计台（路线 C / 路线 2）。

要解决的真机现象（2026-10-06 实测波形）
--------------------------------------
1. **保持时周期性抽动**：关节被静摩擦卡在离目标 1~5° 处，控制器的
   位置环/积分持续加力（实测 0.62 N·m/s），涨到顶开静摩擦就滑脱 1~5°，
   周期约 10 秒。（门控把这个压掉一半，但没根治。）
2. **停下瞬间的小抖**：动作结束、指令收敛后同样会卡住再脱扣。

根因都是**静摩擦**：驱动器输出的是力矩，而摩擦力矩在"静止"和"滑动"两种
状态下不一样（静 > 动）。只要让控制器**主动补上这份摩擦力矩**，关节就不会
先卡住再脱开——这才是根治。

补偿项
------
    τ_ff = kv · Fc · tanh(v_cmd / εv)      ← 动摩擦：按**指令运动方向**补
         + ke · Fc · tanh(err  / εe)      ← 静摩擦：按**位置误差方向**补

第二项是继电器型非线性，**CAN 传输延迟下容易自激**——本脚本的核心任务就是
把"会不会自激"扫出来，并找出既有效又稳定的参数（含限速率、平滑过渡）。

被控对象用真机观测量级标定：重力、静/动摩擦、惯量、延迟。

用法：
    python scripts/design_friction_ff.py            # 全部场景
    python scripts/design_friction_ff.py --delay 2  # 指定 CAN 延迟
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

DT = 1.0 / 50.0

# ---- 被控对象：按真机 J2/J3 量级标定 ----
J_EQ = 0.35          # kg·m²（J2 肩关节带整条前臂）
B_VISC = 0.25        # N·m·s/rad
TAU_LAG = 0.010      # 电流环时间常数 s
GRAV = 3.0           # N·m 重力负载（J2 实测约 2~3）
FC = 1.6             # N·m 动摩擦（实测 J2 ≈1.6）
FS = 2.6             # N·m 静摩擦（脱扣值，实测脱扣时力矩约 2.6~3）
TAU_MAX = 27.0
V_EPS = 1e-3


class Plant:
    """单关节：J·a = τ − 重力 − 粘性 − 摩擦。摩擦含静摩擦滞回。"""

    def __init__(self, grav=GRAV, fc=FC, fs=FS):
        self.q = 0.0
        self.v = 0.0
        self.tau = 0.0
        self.grav, self.fc, self.fs = grav, fc, fs

    def step(self, tau_cmd):
        alpha = 1.0 - np.exp(-DT / TAU_LAG)     # 精确离散（显式欧拉会炸）
        self.tau += (np.clip(tau_cmd, -TAU_MAX, TAU_MAX) - self.tau) * alpha
        self.tau = float(np.clip(self.tau, -TAU_MAX, TAU_MAX))
        net = self.tau - self.grav - B_VISC * self.v
        if abs(self.v) < V_EPS:
            if abs(net) <= self.fs:
                self.v = 0.0
                return self.q
            fric = np.sign(net) * self.fc      # 脱扣
        else:
            fric = self.fc * np.tanh(self.v / V_EPS)
        self.v += (net - fric) / J_EQ * DT
        if abs(self.v) < V_EPS and abs(net) <= self.fs:
            self.v = 0.0
        self.q += self.v * DT
        return self.q


class FrictionFF:
    """摩擦前馈。ve=False 表示关闭静摩擦项（只做动摩擦）。"""

    def __init__(self, kv=0.0, ke=0.0, eps_v=0.02, eps_e=0.017,
                 fc=FC, rate=1.0, smooth=0.0):
        self.kv, self.ke = kv, ke
        self.eps_v, self.eps_e = eps_v, eps_e
        self.fc = fc
        self.rate = rate          # N·m/s，静摩擦项的变化率上限（防自激）
        self.smooth = smooth      # s，静摩擦项的一阶平滑时间常数（0=不平滑）
        self.applied = 0.0
        self.lp = 0.0

    def step(self, v_cmd, err, dt):
        want = self.ke * self.fc * np.tanh(err / self.eps_e) if self.ke else 0.0
        if self.smooth > 0:
            self.lp += (want - self.lp) * dt / (self.smooth + dt)
            want = self.lp
        if self.rate > 0:
            want = self.applied + float(np.clip(want - self.applied,
                                                -self.rate * dt, self.rate * dt))
        self.applied = want
        return self.kv * self.fc * np.tanh(v_cmd / self.eps_v) + self.applied


class Ctl:
    """真实 JointController（整形器/死区/限位保护全在）+ 摩擦前馈。"""

    def __init__(self, kp, kd, ki, ff, delay=0):
        from rebot_b601_teleop.joint_controller import JointController
        self.jc = JointController(1, vmax=0.6, kp=kp, kd=kd, ki=ki,
                                  tau_max=np.array([TAU_MAX]),
                                  joint_lower=np.array([-10.0]),
                                  joint_upper=np.array([10.0]))
        self.ff = ff
        self.buf = [0.0] * delay

    def step(self, tgt, plant, dt=DT):
        cmd = self.jc.step(np.array([tgt]), np.array([plant.q]), dt, np.array([plant.v]))
        p, v = float(cmd.pos[0]), float(cmd.vel[0])
        err = p - plant.q
        tau = self.jc.kp[0] * err + self.jc.kd[0] * (v - plant.v) + float(cmd.tau[0])
        if self.ff is not None:
            tau += self.ff.step(v, err, dt)
        if self.buf:
            self.buf.append(tau)
            tau = self.buf.pop(0)
        plant.step(tau)
        return plant.q


def scenario_hold(ctl, plant, secs=60.0):
    """保持工况：指令冻结在目标，关节初始偏 3°（模拟"被摩擦卡住"）。
    返回 (滑脱事件数, 最大滑移°, 最大偏差°)。"""
    # 先让整形器收敛到目标
    tgt = plant.q
    for _ in range(int(2.0 / DT)):
        ctl.step(tgt, plant)
    holds = []
    prev_q = plant.q
    slips = []
    n_ev = 0
    for k in range(int(secs / DT)):
        ctl.step(tgt, plant)
        dq = abs(plant.q - prev_q)
        holds.append(dq)
        prev_q = plant.q
        if dq > np.radians(0.15):
            slips.append(dq)
    # 合并连续拍
    ev = 0
    i = 0
    h = np.array(holds)
    while i < len(h):
        if h[i] > np.radians(0.15):
            ev += 1
            while i < len(h) and h[i] > np.radians(0.02):
                i += 1
        i += 1
    return ev, (np.degrees(max(slips)) if slips else 0.0), float(np.degrees(np.abs(plant.q - tgt)))


def scenario_stop(ctl, plant, secs_move=1.0):
    """停下工况：先快速走 20°，再停住看有没有脱扣抖动。
    返回 (停后最大滑移°, 最终误差°)。"""
    q0 = plant.q
    for k in range(int(secs_move / DT)):
        ctl.step(q0 - np.radians(20.0) * (k + 1) / (secs_move / DT), plant)
    q_stop = plant.q
    mx = 0.0
    for _ in range(int(3.0 / DT)):
        ctl.step(q0 - np.radians(20.0), plant)
    # 重新测“停住瞬间”的过程
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--kp", type=float, default=33.0)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--ki", type=float, default=10.0)
    args = ap.parse_args()

    print(f"被控对象：重力 {GRAV} N·m，静摩擦 {FS} / 动摩擦 {FC} N·m，J={J_EQ}")
    print(f"控制器：kp={args.kp} kd={args.kd} ki={args.ki}   CAN 延迟 {args.delay} 拍\n")
    print(f"{'方案':34} {'滑脱次数':>8} {'最大滑移°':>10} {'最终误差°':>10}")
    cases = [
        ("不补偿（现状）", None),
        ("只补动摩擦 kv=0.6", FrictionFF(kv=0.6, ke=0.0)),
        ("静摩擦 ke=0.5 无限速率", FrictionFF(kv=0.0, ke=0.5, rate=0.0)),
        ("静摩擦 ke=0.7 无限速率", FrictionFF(kv=0.0, ke=0.7, rate=0.0)),
        ("静摩擦 ke=0.7 限速率1", FrictionFF(kv=0.0, ke=0.7, rate=1.0)),
        ("静摩擦 ke=0.7 限速率0.3", FrictionFF(kv=0.0, ke=0.7, rate=0.3)),
        ("静摩擦 ke=0.7 平滑0.3s", FrictionFF(kv=0.0, ke=0.7, smooth=0.3)),
        ("ke=0.7 限速率0.3+平滑0.2", FrictionFF(kv=0.0, ke=0.7, rate=0.3, smooth=0.2)),
    ]
    for tag, ff in cases:
        ctl = Ctl(args.kp, args.kd, args.ki, ff, delay=args.delay)
        plant = Plant()
        ev, slip, fe = scenario_hold(ctl, plant, secs=60.0)
        print(f"{tag:34} {ev:8d} {slip:10.2f} {fe:10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
