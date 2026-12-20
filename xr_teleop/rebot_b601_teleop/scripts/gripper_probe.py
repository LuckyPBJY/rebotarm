#!/usr/bin/env python3
"""夹爪单方向限位标定：逐步推进、力矩超限即停，找出真实机械限位。

为什么需要：2026-10-05 发现 config 里只标定过**张开**方向（-6.0 rad 开始顶限位），
**闭合**方向从来没探过，而软件把闭合硬限制在 0 rad —— 结果"松开扳机时夹爪
不能完全闭合，留一道缝"。本脚本就是去把闭合方向的全闭位置量出来。

安全：小步长 + 低速度 + 力矩上限，超限立即回退。**夹爪里不能有任何东西**。

用法：
    python scripts/gripper_probe.py --direction +1          # 探闭合方向（正）
    python scripts/gripper_probe.py --direction -1 --step 0.3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="夹爪单方向限位标定")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--direction", type=float, default=+1.0, help="+1=闭合方向, -1=张开方向")
    ap.add_argument("--step", type=float, default=0.05, help="每步推进量 rad")
    ap.add_argument("--coarse-step", type=float, default=0.30, help="粗逼近步长 rad")
    ap.add_argument("--fine-step", type=float, default=0.05, help="细扫步长 rad")
    ap.add_argument("--fine-trigger", type=float, default=0.55, help="力矩超过此值即转细扫 N·m")
    ap.add_argument("--two-stage", action="store_true", help="启用两级步长（粗逼近+细扫）")
    ap.add_argument("--max-travel", type=float, default=1.5, help="最多推进多少 rad")
    ap.add_argument("--max-torque", type=float, default=1.2, help="力矩上限 N·m，超过即停")
    ap.add_argument("--hold", type=float, default=0.7, help="每步保持秒数")
    ap.add_argument("--vlim", type=float, default=0.15, help="标定用 vlim rad/s")
    args = ap.parse_args()

    dev = RebotB601DMInterface(port=args.port, arm_vlim=config.DEFAULT_VLIM,
                               gripper_vlim=args.vlim,
                               gripper_limits=(config.GRIPPER_MOTOR_MIN_RAD,
                                               config.GRIPPER_MOTOR_MAX_RAD))
    dev.connect()
    time.sleep(0.3)
    dev.enable(initial_vlim=0.05)
    time.sleep(0.4)
    q_hold = dev.read_arm_positions().copy()
    g0 = float(dev.read_gripper_position()[0])
    print(f"\n基准：手臂保持不动，夹爪起点 {g0:+.4f} rad ({np.degrees(g0):+.2f}°)\n")

    def hold_at(g_target: float) -> tuple[float, float, float]:
        """返回 (实测角度, 峰值力矩, **稳态力矩**)。

        关键：峰值力矩会被**运动瞬态**污染（大步长加速那一下就有 ~0.9 N·m），
        判断"是否顶到限位"必须用停下之后的稳态力矩。这里取最后 30% 时段的均值。
        """
        peak = 0.0
        g_meas = g0
        hist: list[float] = []
        t0 = time.time()
        while time.time() - t0 < args.hold:
            dev.send(q_hold, np.array([g_target]))
            pos, _, tau = dev.read_state()
            g_meas = float(pos[6])
            tq = abs(float(tau[6]))
            peak = max(peak, tq)
            hist.append(tq)
            time.sleep(0.02)
        tail = hist[-max(3, len(hist) // 3):]
        return g_meas, peak, float(np.mean(tail))

    print(f"{'指令 rad':>9} {'实测 rad':>9} {'位移 rad':>9} {'峰值':>7} {'稳态力矩':>9}  {'阶段'}")
    travel = 0.0
    plateau = 0
    last_meas = g0
    stop_at = None
    step = args.coarse_step if args.two_stage else args.step
    stage = "粗" if args.two_stage else "单"
    try:
        while travel < args.max_travel:
            travel += step
            tgt = g0 + args.direction * travel
            gm, peak, steady = hold_at(tgt)
            moved = gm - last_meas
            print(f"{tgt:9.3f} {gm:9.3f} {moved:9.4f} {peak:7.3f} {steady:9.3f}  {stage}")
            last_meas = gm
            if args.two_stage and stage == "粗" and steady >= args.fine_trigger:
                # 力矩开始抬头 -> 退回一步，改用细步长从头精扫这一段
                travel -= step
                step = args.fine_step
                stage = "细"
                last_meas = gm          # 允许细扫从当前位置继续
                print("  -> 力矩抬头，切换细扫")
                continue
            if steady >= args.max_torque:
                print(f"  -> 稳态力矩达到 {args.max_torque} N·m：已顶到机械限位")
                stop_at = gm
                break
            if abs(moved) < 0.2 * args.step:
                plateau += 1
                if plateau >= 2:
                    print("  -> 连续两步几乎不动：判定到达机械限位（无外力矩）")
                    stop_at = gm
                    break
            else:
                plateau = 0
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        for _ in range(25):
            try:
                dev.send(q_hold, np.array([g0]))
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.02)
        dev.close()

    if stop_at is not None:
        print(f"\n结论：{'闭合' if args.direction > 0 else '张开'}方向的机械限位 ≈ "
              f"{stop_at:+.3f} rad ({np.degrees(stop_at):+.2f}°)")
    else:
        print(f"\n在 {args.max_travel} rad 内没找到限位（可能行程还没走完）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
