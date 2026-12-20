#!/usr/bin/env python3
"""离线验证 MIT 控制律：整形 + 速度前馈 + 积分，能否"既软又准"。

被控对象（模拟电机 + 机械臂关节）
--------------------------------
    tau_cmd   = kp·(p_des − p) + kd·(v_des − v) + tau_ff      ← MIT 律
    tau_motor 一阶滞后(τ_m) 逼近 tau_cmd                       ← 电流环带宽有限
    a = (tau_motor − tau_gravity − b·v) / J                    ← 刚体 + 重力 + 阻尼

对比四种控制律
--------------
  A. 纯 P           （kp 高）                ← 相当于现在的 POS_VEL 行为
  B. 纯 P（软 kp）                            ← 只降 kp 求柔软 → 静态下垂
  C. P(软) + v_ff                             ← 修动态滞后，静态下垂仍在
  D. P(软) + v_ff + 积分                       ← 目标：静态误差→0，同时柔软

指标：静止误差、运动跟踪误差、超调、稳定时间。

不需要硬件。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.reference_shaper import JointReferenceShaper  # noqa: E402

DT = 1.0 / 100.0


class Plant:
    """单关节被控对象：J·a = tau_motor − tau_grav − b·v，力矩有一阶滞后。"""

    def __init__(self, J, b, tau_grav, tau_motor=0.01):
        self.J, self.b, self.tau_grav, self.tau_m = J, b, tau_grav, tau_motor
        self.p = self.v = self.tau = 0.0

    def step(self, tau_cmd):
        self.tau += (tau_cmd - self.tau) * DT / self.tau_m
        a = (self.tau - self.tau_grav - self.b * self.v) / self.J
        self.v += a * DT
        self.p += self.v * DT
        return self.p, self.v


def run(law, kp, kd, ki, use_vff, plant_kw, target_fn, dur=4.0, vmax=0.6, omega=10.0):
    v, a, j = config.shaper_limits(vmax)
    shaper = JointReferenceShaper(np.array([v[0]]), np.array([a[0]]), np.array([j[0]]), omega=omega)
    shaper.reset(np.array([0.0]))
    plant = Plant(**plant_kw)
    integ = 0.0
    tau_max = 27.0
    rows = []
    for k in range(int(dur / DT)):
        t = k * DT
        q_tgt = float(target_fn(t))
        p_sh = float(shaper.step(np.array([q_tgt]), DT)[0])
        v_ff = float(shaper.v[0]) if use_vff else 0.0
        # MIT 律
        tau_cmd = kp * (p_sh - plant.p) + kd * (v_ff - plant.v)
        if law == "I":
            integ = float(np.clip(integ + ki * (p_sh - plant.p) * DT, -tau_max, tau_max))
            tau_cmd += integ
        p, v = plant.step(tau_cmd)
        rows.append((t, q_tgt, p_sh, p, v, tau_cmd))
    return np.array(rows)


def report(tag, r, plant_kw):
    t, tgt, p_sh, p, v, tau = r.T
    # 静止误差：最后 0.5 秒
    m = t > t[-1] - 0.5
    static_err = np.degrees(np.abs(tgt[m] - p[m])).mean()
    # 运动跟踪误差（指令跟上之后）
    mm = (t > 0.3) & (t < t[-1] - 0.5)
    track = np.degrees(np.abs(p_sh[mm] - p[mm])).mean()
    over = np.degrees(max(0.0, p.max() - tgt[-1]))
    print(f"  {tag:<26}{static_err:>12.3f}{track:>13.3f}{over:>10.3f}{np.abs(tau).max():>12.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="离线验证 MIT 控制律")
    ap.add_argument("--deg", type=float, default=30.0)
    args = ap.parse_args()

    # 用测得的量级：J3 重力约 8 N·m；惯量/阻尼取一组有代表性的值
    cases = {
        "轻惯量小阻尼": dict(J=0.15, b=0.8, tau_grav=8.0),
        "重惯量大阻尼": dict(J=0.60, b=3.0, tau_grav=8.0),
    }
    tgt_rad = np.radians(args.deg)

    def target_fn(t):
        # 0.5s 处阶跃到目标（最恶劣：等效于操作者快速甩动）
        return tgt_rad if t >= 0.5 else 0.0

    for name, kw in cases.items():
        print(f"\n{'=' * 72}\n被控对象：{name}  (J={kw['J']}, b={kw['b']}, 重力={kw['tau_grav']} N·m)\n{'=' * 72}")
        print(f"  {'控制律':<26}{'静止误差(deg)':>12}{'运动误差(deg)':>13}{'超调(deg)':>10}{'峰值力矩':>12}")
        report("A 纯P kp=120", run("P", 120.0, 8.0, 0.0, False, kw, target_fn), kw)
        report("B 软P kp=30", run("P", 30.0, 6.0, 0.0, False, kw, target_fn), kw)
        report("C 软P+v_ff", run("P", 30.0, 6.0, 0.0, True, kw, target_fn), kw)
        report("D 软P+v_ff+积分 ki=8", run("I", 30.0, 6.0, 8.0, True, kw, target_fn), kw)
        report("D' 同上 ki=20", run("I", 30.0, 6.0, 20.0, True, kw, target_fn), kw)

    print("\n判读：")
    print("  - B 相对 A：静止误差明显变大（软 kp 的代价）")
    print("  - D 相对 C：静止误差应降到接近 0，且不出现超调/振荡")
    print("  - 若 ki 太大导致超调，就调小")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
