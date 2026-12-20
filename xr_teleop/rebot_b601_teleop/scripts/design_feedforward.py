#!/usr/bin/env python3
"""离线设计台：静摩擦补偿（路线 2），目标是消掉"到点顿一下"。

问题与已确认的事实（2026-10-05 真机实测）
-----------------------------------------
* "到点顿一下" = **一次静摩擦脱扣滑移**，不是振荡：关节被静态摩擦卡住，
  指令继续逼近，位置误差（= kp·err 力矩）攒到超过脱扣力矩 Fc 时突然滑过去。
  实测 Fc：J1≈1.0 / J2≈1.6 / J3≈1.5 / J4≈0.55 / J5≈0.50 / J6≈0.35 N·m
  （用「kp × 卡住误差」在 kp=60/45/38/33 四档各自算，结果一致 → 确认是摩擦）。
* 另外两条已知结论（不要在本脚本里重复踩）：
  - kd 不能大：kd=4 会让小关节在 50 Hz 下出现 ~15 Hz 自激（真机"嗡嗡响"）
  - kp 有物理下限（≈45）：重力必须由位置环即时承担，积分太慢
* 真机还有 **CAN 传输延迟**（约 1~2 拍）和速度测量噪声，这两样会把
  "继电器型"补偿变成自激源——本脚本的重点就是把这个测出来。

补偿方案
--------
  V  速度方向动摩擦前馈      Fc·tanh(v_des/εv)          —— 纯前馈，不可能自激
  E  V + 误差方向静摩擦前馈   + Fs·tanh(err/εe)         —— 反馈，继电器型
  R  V + 限速率的静摩擦前馈   同 E，但补偿量变化率受限  —— 断掉高频环路增益
  S  R + 只在"卡住"时投入    + |v_meas|<v_stuck 门控    —— 只在需要时出手

被控对象是 J3 量级的单关节（重力 8 N·m 随姿态变、静摩擦 1.8 / 动摩擦 1.5 N·m），
控制器里的整形器/积分/死区/限位保护全部用仓库里真正在跑的 `JointController`。

用法：
    python scripts/design_feedforward.py            # 全表
    python scripts/design_feedforward.py --delay 2  # 指定 CAN 延迟（拍）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

DT = 1.0 / 50.0

# ---- 被控对象（J3 量级，按真机观测量级标定）----
J_INERTIA = 0.15      # kg·m²
B_VISC = 0.08         # N·m·s/rad
TAU_MOTOR = 0.010     # 电流环时间常数 s
TAU_GRAV = 8.0        # N·m，重力负载
FC = 1.5              # N·m 动摩擦
FS = 1.8              # N·m 静摩擦（脱扣值）
TAU_MAX = 27.0
V_EPS = 1e-3          # rad/s，静止判据

TRANSPORT_DELAY = 1   # 拍，CAN + 内环等效延迟（真机量级 1~2）
V_NOISE = 0.02        # rad/s，速度测量噪声（真机静摩擦下实测 0.01~0.05）


class JointPlant:
    """单关节：J·a = τ_motor − τ_gravity − b·v − 摩擦(v)。带静摩擦滞回。"""

    def __init__(self, tau_grav=TAU_GRAV, fc=FC, fs=FS):
        self.q = 0.0
        self.v = 0.0
        self.tau = 0.0
        self.tau_grav = float(tau_grav)
        self.fc, self.fs = float(fc), float(fs)

    def step(self, tau_cmd):
        # 一阶滞后用精确离散（显式欧拉在 dt/τ=2 时会数值发散——踩过）
        alpha = 1.0 - np.exp(-DT / TAU_MOTOR)
        self.tau += (np.clip(tau_cmd, -TAU_MAX, TAU_MAX) - self.tau) * alpha
        self.tau = float(np.clip(self.tau, -TAU_MAX, TAU_MAX))
        net = self.tau - self.tau_grav - B_VISC * self.v
        if abs(self.v) < V_EPS:
            if abs(net) <= self.fs:            # 静摩擦抵得住 -> 不动
                self.v = 0.0
                return self.q
            fric = np.sign(net) * self.fc     # 脱扣
        else:
            fric = self.fc * np.tanh(self.v / V_EPS)
        self.v += (net - fric) / J_INERTIA * DT
        if abs(self.v) < V_EPS and abs(net) <= self.fs:
            self.v = 0.0
        self.q += self.v * DT
        return self.q


class Comp:
    """摩擦前馈补偿器。mode ∈ {'none','V','E','R','S'}。"""

    def __init__(self, mode, fc=FC, fs=FS, eps_v=0.02, eps_e=0.02,
                 rate_max=8.0, v_stuck=0.10, scale=1.0):
        self.mode = mode
        self.fc, self.fs = fc, fs
        self.eps_v, self.eps_e = eps_v, eps_e
        self.rate_max = rate_max       # N·m/s，静摩擦项的变化率上限
        self.v_stuck = v_stuck         # rad/s，"卡住"判据
        self.scale = scale             # 对真实 Fc/Fs 的失配系数
        self.applied = 0.0             # 实际投入的静摩擦项（限速率用）

    def step(self, v_des, err, v_meas, dt):
        out = 0.0
        if self.mode in ("V", "E", "R", "S"):
            out += self.scale * self.fc * np.tanh(v_des / self.eps_v)
        if self.mode == "E":
            out += self.scale * self.fs * np.tanh(err / self.eps_e)
        elif self.mode in ("R", "S"):
            want = self.fs * np.tanh(err / self.eps_e)
            if self.mode == "S" and abs(v_meas) > self.v_stuck:
                want = 0.0                       # 动起来就撤掉（避免拖尾/自激）
            step = np.clip(want - self.applied, -self.rate_max * dt, self.rate_max * dt)
            self.applied += step
            out += self.scale * self.applied
        return out


class Ctl:
    """把真实 JointController（整形+积分+死区+限位保护）接到单关节上。"""

    def __init__(self, kp, kd, ki, comp, vmax=0.6):
        from rebot_b601_teleop.joint_controller import JointController

        self.kp, self.kd = kp, kd
        self.comp = comp
        self.jc = JointController(1, vmax=vmax, kp=kp, kd=kd, ki=ki,
                                  tau_max=np.array([TAU_MAX]),
                                  joint_lower=np.array([-3.3]), joint_upper=np.array([0.3]))

    def step(self, q_target, plant, rng, delay_buf):
        v_meas_noisy = plant.v + rng.normal(0.0, V_NOISE)
        cmd = self.jc.step(np.array([q_target]), np.array([plant.q]), DT)
        p, v = float(cmd.pos[0]), float(cmd.vel[0])
        err = p - plant.q
        extra = self.comp.step(v, err, v_meas_noisy, DT)
        tau = self.kp * err + self.kd * (v - v_meas_noisy) + float(cmd.tau[0]) + extra
        if delay_buf:
            delay_buf.append(tau)
            tau = delay_buf.pop(0)
        plant.step(tau)
        return tau


def run(kp, kd, ki, mode, *, delay=TRANSPORT_DELAY, noise=V_NOISE,
        travel_deg=-20.0, move_s=2.0, hold_s=3.0, converge_s=5.0,
        comp_kw=None, seed=0):
    """一次实验：先收敛，再匀速走 travel_deg，然后停住观察。
    返回 dict：jolt_deg(停后 1s 内总滑出量) sharp(单拍最大位移°)
                fin_err(最终定位误差°) trk(运动段最大跟踪误差°)
                osc(停住 1s 后残余摆动°)  tau_pp(停后力矩峰峰)
    """
    rng = np.random.default_rng(seed)
    comp = Comp(mode, **(comp_kw or {}))
    ctl = Ctl(kp, kd, ki, comp)
    plant = JointPlant()
    ctl.jc.reset(np.array([0.0]))
    buf = [0.0] * delay

    for _ in range(int(converge_s / DT)):
        ctl.step(0.0, plant, rng, buf)
    q0 = plant.q
    n_move = int(move_s / DT)
    trk = 0.0
    taus, qs = [], []
    for k in range(n_move):
        tgt = q0 + np.radians(travel_deg) * (k + 1) / n_move
        ctl.step(tgt, plant, rng, buf)
        trk = max(trk, abs(np.degrees(plant.q - tgt)))
    q_stop = plant.q
    q_hist, tau_hist = [], []
    for _ in range(int(hold_s / DT)):
        ctl.step(q0 + np.radians(travel_deg), plant, rng, buf)
        q_hist.append(plant.q)
        tau_hist.append(plant.tau)
    q_hist = np.array(q_hist)
    # "顿一下"的定量刻画：指令停后，找出关节自己突然移动最快的那一下，
    #   顿的距离 = 那一瞬间前后 0.3s 内的位移；锐度 = 那一拍的峰值速度（°/s）
    n1 = int(1.0 / DT)
    v_after = np.abs(np.diff(q_hist[:n1])) / DT
    kpk = int(np.argmax(v_after))
    a0, a1 = max(0, kpk - int(0.15 / DT)), min(n1, kpk + int(0.15 / DT))
    jolt = abs(np.degrees(q_hist[a1 - 1] - q_hist[a0]))
    sharp = float(np.degrees(v_after[kpk]))
    # 停住 1s 之后的残余摆动
    tail = q_hist[n1:]
    osc = np.degrees(np.ptp(tail - np.poly1d(np.polyfit(np.arange(len(tail)), tail, 1))(np.arange(len(tail)))))
    fin = abs(np.degrees(plant.q - (q0 + np.radians(travel_deg))))
    return {"jolt": jolt, "sharp": sharp, "fin_err": fin, "trk": trk,
            "osc": osc, "tau_pp": float(np.ptp(tau_hist[n1:]))}


MODES = [("none", "现状(无补偿)"), ("V", "V 速度向动摩擦"),
         ("E", "E +误差向静摩擦"), ("R", "R +限速率"), ("S", "S +只在卡住时")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, default=TRANSPORT_DELAY)
    ap.add_argument("--noise", type=float, default=V_NOISE)
    ap.add_argument("--kp-list", type=float, nargs="*", default=[60.0, 45.0, 33.0, 20.0])
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--ki", type=float, default=10.0)
    args = ap.parse_args()

    print(f"工况：收敛5s → {2.0:.0f}s 走 -20° → 停 3s。CAN延迟 {args.delay} 拍，速度噪声 {args.noise} rad/s")
    print("每格：顿的距离° / 顿的锐度(单拍最大位移°) / 最终定位误差° / 运动跟踪误差° / 停后残余摆幅° / 停后力矩峰峰")
    for mode, name in MODES:
        print("\n" + "=" * 104)
        print(f"补偿方案 {name}")
        print("=" * 104)
        print(f"{'kp':>5} " + "".join(f"{'kp='+str(int(k)):>17}" for k in []), end="")
        print()
        for kp in args.kp_list:
            r = run(kp, args.kd, args.ki, mode, delay=args.delay, noise=args.noise)
            print(f"  kp={kp:5.1f}  顿 {r['jolt']:6.2f}°  锐度 {r['sharp']:5.2f}°  "
                  f"定位误差 {r['fin_err']:6.2f}°  跟踪误差 {r['trk']:6.2f}°  "
                  f"残余摆幅 {r['osc']:5.2f}°  力矩峰峰 {r['tau_pp']:5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
