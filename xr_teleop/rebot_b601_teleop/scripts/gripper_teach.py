#!/usr/bin/env python3
"""夹爪"手把手示教"读数：**手臂撑住、夹爪失能**，操作者用手把夹爪摆到
目标姿态（全开、全闭），脚本持续记录夹爪角度并自动标出停住的台阶。

为什么要这样：2026-10-05 用"逐级推进+力矩判据"标定闭合位置时，先后被
  ① 运动瞬态污染的峰值力矩、② 步长/保持时间超过 vlim 导致"指令跑飞" 坑过。
  直接让操作者用手摆到正确姿态再读数，最省事也最准。

安全：夹爪失能 = 可以自由推动；手臂仍然 MIT 撑住不会塌。

用法：
    python scripts/gripper_teach.py --seconds 90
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--kp", type=float, default=config.MIT_KP_DEFAULT)
    ap.add_argument("--kd", type=float, default=config.MIT_KD_DEFAULT)
    args = ap.parse_args()

    dev = RebotB601DMInterface(port=args.port, arm_vlim=config.DEFAULT_VLIM)
    dev.connect()
    time.sleep(0.3)
    # ★ 必须**主动把夹爪失能**：只"不使能"是不够的——上一个脚本若被 Ctrl+C 打断，
    #   电机可能还停在使能状态里用 kp 顶着，这时夹爪根本推不动（2026-10-06 踩到）。
    try:
        dev._arm.gripper.disable()
    except Exception as e:  # noqa: BLE001
        print(f"[teach] 夹爪失能调用失败（继续）：{e}")
    time.sleep(0.3)
    # ARM 手动使能（MIT 撑住），**夹爪保持失能** -> 可以用手自由推动
    dev._arm.arm.mode_mit()
    q = np.asarray(dev.read_arm_positions(), dtype=np.float64)
    n = dev.NUM_ARM_JOINTS
    dev._arm.arm.send_mit(q, np.zeros(n), np.full(n, args.kp), np.full(n, args.kd), np.zeros(n))
    dev._arm.arm.enable()
    dev._enabled = True
    pos_chk, _, tau_chk = dev.read_state()
    print(f"[teach] 夹爪当前 {float(pos_chk[6]):+.4f} rad，力矩 {float(tau_chk[6]):+.4f} N·m"
          f"（应接近 0；若明显不为 0 说明没真正失能）")
    print("[teach] 手臂已撑住（MIT），**夹爪失能可自由推动**")
    print("[teach] 请用手把夹爪依次摆到：① 全开姿态 ② 全闭姿态，每个姿态停住 3 秒以上\n")

    g_prev = None
    stable_since = None
    t0 = time.time()
    plateaus: list[tuple[float, float, float]] = []   # (起点s, 终点s, 角度)
    cur: tuple[float, float, float] | None = None
    try:
        while time.time() - t0 < args.seconds:
            pos, _, tau = dev.read_state()
            g = float(pos[6])
            tag = ""
            if g_prev is not None and abs(g - g_prev) < 0.01:
                if stable_since is None:
                    stable_since = time.time()
                    cur = (stable_since - t0, stable_since - t0, g)
                elif time.time() - stable_since > 2.0:
                    tag = "  <== 停住（候选读数）"
                if cur is not None:
                    cur = (cur[0], time.time() - t0, g)
            else:
                stable_since = None
                if cur is not None and cur[1] - cur[0] > 2.0:
                    plateaus.append(cur)
                cur = None
            print(f"[{time.time()-t0:6.2f}s] g_meas = {g:+.4f} rad ({np.degrees(g):+7.2f}°)"
                  f"  tau={float(tau[6]):+.3f}{tag}", flush=True)
            g_prev = g
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        if cur is not None and cur[1] - cur[0] > 2.0:
            plateaus.append(cur)
        if plateaus:
            print("\n===== 稳定台阶汇总（挑你要的两个姿态）=====")
            for a, b, v in plateaus:
                print(f"  {a:6.1f}s ~ {b:6.1f}s  持续 {b-a:5.1f}s   g_meas = {v:+.4f} rad ({np.degrees(v):+.2f}°)")
        try:
            dev._arm.arm.disable()
        except Exception:  # noqa: BLE001
            pass
        dev._arm.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
