#!/usr/bin/env python3
"""分离「稳态滞后」与「换向瞬态」。

问题背景
--------
之前用往复最小 jerk 轨迹测"跟踪误差"，得到 P95≈7°，但换 vel_kp(8×) 和
ACC(10×) 都不变。怀疑这个 P95 主要是**换向瞬态**（每次反向时命令突然反向、
手臂还带着惯性），而真正关心的「匀速巡航时的稳态滞后」被淹没了。

做法
----
用**梯形速度曲线**（加速 → 匀速 → 减速），匀速段足够长，可以单独取出来量：

    稳态滞后  =  巡航段 |指令 − 实测| 的均值
    等效时间常数 τ = 滞后 / 巡航速度

同时报告加速段、减速段的峰值误差，用来对比"瞬态"到底有多大。

只做**单向一次**移动，不换向，避免反向污染。

用法：
    python scripts/measure_tracking_lag.py --joints joint2,joint3 --deg 30
    python scripts/measure_tracking_lag.py --vmax 0.3   # 换巡航速度再测，看滞后是否 ∝ 速度
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "logs"
PEAK_TORQUE = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])


def trapezoid_profile(t, dist, vmax, amax):
    """梯形速度曲线的位置，返回 (位置, 速度, 相位名)。"""
    t_acc = vmax / amax
    d_acc = 0.5 * amax * t_acc**2
    if 2 * d_acc >= dist:                      # 三角形（到不了 vmax）
        t_acc = np.sqrt(dist / amax)
        vmax = amax * t_acc
        total = 2 * t_acc
        if t <= 0:
            return 0.0, 0.0, "idle"
        if t < t_acc:
            return 0.5 * amax * t**2, amax * t, "accel"
        if t < total:
            td = t - t_acc
            return (0.5 * amax * t_acc**2 + vmax * td - 0.5 * amax * td**2,
                    vmax - amax * td, "decel")
        return dist, 0.0, "done"
    d_cruise = dist - 2 * d_acc
    t_cruise = d_cruise / vmax
    total = 2 * t_acc + t_cruise
    if t <= 0:
        return 0.0, 0.0, "idle"
    if t < t_acc:
        return 0.5 * amax * t**2, amax * t, "accel"
    if t < t_acc + t_cruise:
        td = t - t_acc
        return 0.5 * amax * t_acc**2 + vmax * td, vmax, "cruise"
    if t < total:
        td = t - t_acc - t_cruise
        return (0.5 * amax * t_acc**2 + d_cruise + vmax * td - 0.5 * amax * td**2,
                vmax - amax * td, "decel")
    return dist, 0.0, "done"


def main() -> int:
    ap = argparse.ArgumentParser(description="测稳态跟踪滞后（梯形曲线，含巡航段）")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--joints", default="joint2,joint3")
    ap.add_argument("--deg", type=float, default=30.0)
    ap.add_argument("--vmax", type=float, default=config.DEFAULT_SHAPER_VMAX, help="巡航速度 rad/s")
    ap.add_argument("--amax", type=float, default=1.0, help="梯形加减速度 rad/s²（要比驱动器 ACC 高，才不是它在限）")
    ap.add_argument("--motor-vlim", type=float, default=1.2, help="电机 vlim，默认 1.2")
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--abort-frac", type=float, default=0.85)
    args = ap.parse_args()
    args.joints = [j.strip() for j in args.joints.split(",") if j.strip()]
    jidx = [config.ARM_JOINT_NAMES.index(j) for j in args.joints]
    abort_lim = PEAK_TORQUE * args.abort_frac

    dev = RebotB601DMInterface(port=args.port, arm_vlim=args.motor_vlim)
    dev.connect()
    time.sleep(0.3)
    try:
        dev.enable(initial_vlim=0.05)
        time.sleep(0.3)
        q_home = dev.read_arm_positions().copy()
        g_home = dev.read_gripper_position()
        print(f"起点(deg): {np.degrees(q_home).round(2).tolist()}")

        delta = np.zeros(6)
        for i in jidx:
            room_neg = q_home[i] - config.ARM_LOWER[i]
            room_pos = config.ARM_UPPER[i] - q_home[i]
            sign = -1.0 if room_neg >= room_pos else 1.0
            delta[i] = sign * min(np.radians(args.deg), 0.8 * max(room_neg, room_pos))
        dist = float(np.max(np.abs(delta)))
        t_acc = args.vmax / args.amax
        t_total = (dist - args.vmax * t_acc) / args.vmax + 2 * t_acc
        print(f"行程 {np.degrees(dist):.1f}deg  巡航 {args.vmax} rad/s  加速 {args.amax} rad/s²  "
              f"预计总时长 {t_total:.2f}s（加速 {t_acc:.2f}s 减速 {t_acc:.2f}s）")

        rows = []
        t0 = time.monotonic()
        dt_nom = 1.0 / args.rate
        next_t = time.monotonic()
        prev = None
        aborted = False
        while True:
            now = time.monotonic()
            t = now - t0
            s, v, phase = trapezoid_profile(t, dist, args.vmax, args.amax)
            dt = dt_nom if prev is None else (now - prev)
            prev = now
            # 参考轨迹（未整形版，因为我们自己就是梯形，已经限好加速度了）
            ref = q_home + (delta / dist) * s
            _ = v
            dev.send(ref, g_home)
            pos, vel, tau = dev.read_state()
            err = np.degrees(np.asarray(ref) - np.asarray(pos[:6]))
            rows.append((t, phase, s, err.copy(), np.asarray(pos[:6]).copy(), np.abs(tau[:6]).copy()))
            if np.any(np.abs(tau[:6]) > abort_lim):
                print("  !! 力矩超限，中止 !!")
                aborted = True
                break
            if phase == "done" and t > t_total + 0.3:
                break
            next_t += dt_nom
            slp = next_t - time.monotonic()
            if slp > 0:
                time.sleep(slp)
            elif time.monotonic() - next_t > 4 * dt_nom:
                next_t = time.monotonic()
        # 回到起点
        for _ in range(40):
            dev.send(q_home, g_home)
            time.sleep(0.01)
    finally:
        dev.disable()
        dev.close()

    a = {k: np.array([r[i] for r in rows]) for i, k in enumerate(["t", "phase", "s", "err", "pos", "tau"])}
    print(f"\n{'相位':<8}{'样本':>6}{'误差均值(deg)':>16}{'误差P95(deg)':>16}{'峰值力矩':>12}")
    for ph in ("accel", "cruise", "decel"):
        m = a["phase"] == ph
        if m.sum() < 3:
            continue
        e = a["err"][m][:, jidx]
        print(f"{ph:<8}{int(m.sum()):>6}{np.abs(e).mean():>16.2f}"
              f"{np.percentile(np.abs(e), 95):>16.2f}{a['tau'][m].max():>12.2f}")
    m = a["phase"] == "cruise"
    if m.sum() >= 5:
        lag = float(np.abs(a["err"][m][:, jidx]).mean())
        print(f"\n稳态滞后 = {lag:.2f}°（巡航 {args.vmax} rad/s）"
              f"  -> 等效时间常数 τ ≈ {np.radians(lag)/args.vmax*1000:.0f} ms")
        print("把 --vmax 换几个值再测：滞后若与速度成正比，说明是纯滞后；")
        print("若基本不变，说明是固定偏差（另一种问题）。")

    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"tracking_lag_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(fn, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "phase", "s"] + [f"J{i+1}_err_deg" for i in range(6)]
                   + [f"J{i+1}_pos" for i in range(6)] + [f"J{i+1}_tau" for i in range(6)])
        for r in rows:
            w.writerow([f"{r[0]:.5f}", r[1], f"{r[2]:.6f}"]
                       + [f"{x:.5f}" for x in r[3]] + [f"{x:.6f}" for x in r[4]]
                       + [f"{x:.5f}" for x in r[5]])
    print(f"\n已保存 {fn}")
    return 1 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
