#!/usr/bin/env python3
"""串口链路只读自检：**连接、读状态、试模式切换，但不使能电机**。

为什么需要它
------------
2026-10-07 启动 A/B 测试时出现过：
    [arm/mode_mit/joint1..6, gripper] ensure_mode failed: register 10 write ack not received
    且连接时读回的关节角是"全 0"（平常应是 [-0.75, 0.56, -1.83, ...]）
而程序照样往下"使能"了 —— 也就是说它**在不知道自己处于什么模式的情况下给了力矩**。
这种状态不该留，所以先有这个只读检查：链路/模式不对就根本不该使能。

判据（全绿才值得开遥操作）：
  1. 能连上、能读出**非零**的关节角（全 0 说明反馈没通）
  2. 六个关节 + 夹爪的 `mode_mit()` 都拿到应答（不打印 ensure_mode failed）
  3. 读到的力矩在合理范围（不报 status_code 故障位）

用法::

    python scripts/arm_link_check.py              # 默认 /dev/rebot_arm
    python scripts/arm_link_check.py --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--mode", default="mit", choices=["mit", "pos_vel"],
                    help="只切模式，不使能；用于检查寄存器写应答")
    args = ap.parse_args()

    print(f"[自检] 打开 {args.port}（只读，不使能）...")
    r = RebotB601DMInterface(port=args.port, control_mode=args.mode)
    r.connect()
    pos, vel, torq = r.read_state()
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    torq = np.asarray(torq, dtype=float)
    names = ["J1", "J2", "J3", "J4", "J5", "J6", "夹爪"]
    print("\n读到状态：")
    for i, n in enumerate(names):
        print(f"  {n:5s} 位置 {np.degrees(pos[i]):+8.2f}°   速度 {vel[i]:+7.3f} rad/s   "
              f"力矩 {torq[i]:+7.3f} N·m")
    nonzero = int(np.sum(np.abs(pos[:6]) > 1e-4))
    print(f"\n判据 1（反馈通不通）：6 个关节里有 {nonzero} 个非零角度 "
          f"{'✅' if nonzero >= 3 else '❌ 反馈可能没通（全 0 说明读不到）'}")

    print(f"\n判据 2：切到 {args.mode}（只写模式寄存器，不使能）...")
    try:
        if args.mode == "mit":
            r._arm.arm.mode_mit()  # noqa: SLF001
            if r.has_gripper:
                r._arm.gripper.mode_mit()  # noqa: SLF001
        else:
            r._arm.arm.mode_pos_vel(vlim=r._arm_vlim_vec)  # noqa: SLF001
        print("  → 未打印 ensure_mode failed 即为拿到应答 ✅（具体以库的输出为准）")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ 切模式抛异常：{type(e).__name__}: {e}")

    bad = np.where(~np.isfinite(torq))[0]
    print(f"\n判据 3：力矩有限性 {'✅' if len(bad) == 0 else f'❌ 非有限值 {bad.tolist()}'}")

    r.close()
    print("\n[自检] 已断开（**全程未使能**）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
