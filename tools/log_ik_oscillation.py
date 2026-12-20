#!/usr/bin/env python3
"""复现 example/7 的 IK 测试，同时高频记录全部关节的位置/速度/力矩。

控制逻辑与 example/7_arm_ik_control.py 完全一致：
  同一个 RebotArm + RebotArmEndPose、同一份 rebotarm_dm.yaml、同一条 IK 指令。
区别仅在于：移动到位后，以尽可能高的频率采样并写入 CSV，用于分析振荡。

安全：结束后调用 ctrl.end() → 最小 jerk 轨迹回零 → 失能。
"""

from __future__ import annotations

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path("/home/fsh/zhaohao/rebotarm/reBotArm_control_py")
sys.path.insert(0, str(REPO))

from reBotArm_control_py.actuator import RebotArm  # noqa: E402
from reBotArm_control_py.controllers import RebotArmEndPose  # noqa: E402

# 与之前手工发送的横向移动指令完全一致
TARGET = dict(x=0.254990, y=0.049903, z=0.195000,
              roll=0.004657, pitch=0.053910, yaw=0.219248)
DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0

OUT = Path("/home/fsh/zhaohao/rebotarm/logs")
OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
path = OUT / f"ik_oscillation_{stamp}.csv"


def main() -> int:
    rebotarm = RebotArm("rebotarm_dm.yaml")
    ctrl = RebotArmEndPose(rebotarm)

    print(f"控制模式 arm = {rebotarm.arm_control_mode}, rate = {rebotarm.rate} Hz")
    ctrl.start()
    print("--- 已启动末端位置控制器（与 example/7 相同）---")

    time.sleep(1.0)
    ok = ctrl.move_to_ik(**TARGET)
    print(f"move_to_ik -> {'ok' if ok else 'FAILED'}")
    time.sleep(1.5)

    n_joints = len(rebotarm.joint_names)
    header = ["t"] + [f"J{i+1}_pos" for i in range(n_joints)] \
                    + [f"J{i+1}_vel" for i in range(n_joints)] \
                    + [f"J{i+1}_tau" for i in range(n_joints)]

    print(f"开始采样 {DURATION_S:.0f} 秒 ...")
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        t0 = time.time()
        while time.time() - t0 < DURATION_S:
            t = time.time() - t0
            pos, vel, tau = rebotarm.get_state()
            w.writerow([f"{t:.5f}"] + [f"{v:.6f}" for v in pos]
                       + [f"{v:.6f}" for v in vel] + [f"{v:.6f}" for v in tau])
            n += 1
        elapsed = time.time() - t0

    print(f"采样 {n} 组，用时 {elapsed:.2f} s，平均 {n/elapsed:.1f} Hz")
    print(f"日志: {path}")

    ctrl.end()
    print("已回零并失能。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
