#!/usr/bin/env python3
"""真机第一道关卡：只做「使能并保持」，不接收任何 XR 输入。

目的：在接入遥操作之前，单独回答一个问题 ——
使能瞬间手臂会不会窜？

做法：
  1. 连接并静置采样，得到使能前的真实位置
  2. 先把目标设成当前实测位置（vlim 压到 0.05 rad/s），再使能
  3. 保持 4 秒，50 Hz 采样，记录每个关节相对初始位置的最大偏移
  4. 任何关节偏移超过阈值 -> 立即失能并中止
  5. 正常结束则失能

安全前提：机械臂周围 1 米清空，手边能随时断电。

用法：
    python scripts/arm_enable_check.py
    python scripts/arm_enable_check.py --hold 6 --abort-deg 1.0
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
    ap = argparse.ArgumentParser(description="使能并保持检查（真机第一道关卡）")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--hold", type=float, default=4.0, help="保持秒数")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--abort-deg", type=float, default=1.0, help="单关节偏移超过此值立即失能")
    ap.add_argument("--initial-vlim", type=float, default=0.05)
    args = ap.parse_args()

    dev = RebotB601DMInterface(port=args.port)
    dev.connect()

    print("\n静置采样（未使能）...")
    time.sleep(0.5)
    base = np.array([dev.read_arm_positions() for _ in range(20)])
    q0 = base.mean(axis=0)
    g0 = dev.read_gripper_position().copy()
    print(f"  使能前位置(deg): {np.degrees(q0).round(2).tolist()}")
    print(f"  未使能时的自身抖动 max {np.degrees(np.abs(base - q0).max()):.3f} deg")

    print(f"\n即将使能：目标=当前位置，首条指令 vlim={args.initial_vlim} rad/s，"
          f"保持 {args.hold}s，单关节偏移超过 {args.abort_deg}° 立即失能。")
    print("  >>> 手放在电源开关上 <<<\n")

    samples = []
    aborted = False
    try:
        dev.enable(initial_vlim=args.initial_vlim)
        t0 = time.time()
        while time.time() - t0 < args.hold:
            # 发**固定**目标（不是跟随实测），否则手臂下垂时目标也跟着走，
            # 就测不出"能不能保持住"这件事了
            dev.send(q0, g0)
            q = dev.read_arm_positions()
            samples.append(q)
            d = np.degrees(np.abs(q - q0))
            if d.max() > args.abort_deg:
                print(f"  !! 偏移 {d.max():.2f}° 超过阈值，立即失能中止 !!")
                aborted = True
                break
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        try:
            dev.hold()
        except Exception:  # noqa: BLE001
            pass
        dev.disable()
        dev.close()

    if samples:
        arr = np.array(samples)
        dmax = np.degrees(np.abs(arr - q0)).max(axis=0)
        drift = np.degrees(arr[-1] - q0)
        print(f"\n使能后 {len(samples)} 个采样点：")
        print(f"  各关节最大偏移(deg): {np.round(dmax, 3).tolist()}")
        print(f"  末态相对初始(deg)  : {np.round(drift, 3).tolist()}")
        verdict = "✅ 没有窜动" if dmax.max() < 0.3 else ("⚠️ 有轻微移动" if dmax.max() < 1.0 else "❌ 明显窜动")
        print(f"  结论: {verdict}（最大 {dmax.max():.3f}°）")
    else:
        print("\n没有采到样本。")

    return 1 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
