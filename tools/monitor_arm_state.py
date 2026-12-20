#!/usr/bin/env python3
"""实时监测 reBot Arm B601-DM 各关节位置，自动记录最小/最大值。

安全说明：
  只发送反馈查询帧并解析回复。不调用 enable/disable/set_zero_position/
  ensure_mode/write_register，因此不会使能电机、不会写参数、不会让手臂运动。

用法：
  python3 tools/monitor_arm_state.py --port /dev/ttyACM1
  按 Ctrl+C 结束，会打印各关节的最小/最大值汇总。
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import sys
import time
from datetime import datetime

from motorbridge import Controller

MODELS = {1: "4340P", 2: "4340P", 3: "4340P", 4: "4310", 5: "4310", 6: "4310", 7: "4310"}
JOINT_IDS = list(MODELS)

# 固件行程范围（来自官方 URDF），用于对比
RANGE = {
    1: (-2.8, 2.8),
    2: (-3.14, 0.0),
    3: (-3.14, 0.0),
    4: (-1.87, 1.57),
    5: (-1.57, 1.57),
    6: (-3.14, 3.14),
    7: (-5.7, 0.0),
}


class Stats:
    def __init__(self) -> None:
        self.lo = {j: math.inf for j in JOINT_IDS}
        self.hi = {j: -math.inf for j in JOINT_IDS}
        self.last = {j: math.nan for j in JOINT_IDS}

    def update(self, j: int, pos: float) -> bool:
        """返回是否刷新了极值。"""
        new = False
        if pos < self.lo[j]:
            self.lo[j] = pos
            new = True
        if pos > self.hi[j]:
            self.hi[j] = pos
            new = True
        self.last[j] = pos
        return new


def fmt_row(vals: dict[int, float]) -> str:
    return " ".join(f"J{j}={math.degrees(vals[j]):+8.2f}°" for j in JOINT_IDS)


def main() -> int:
    ap = argparse.ArgumentParser(description="实时监测 B601-DM 关节位置（只读）")
    ap.add_argument("--port", default="/dev/ttyACM1")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--hz", type=float, default=4.0, help="打印刷新率")
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(args.log_dir, f"arm_monitor_{stamp}.csv")
    fh = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    writer.writerow(["t"] + [f"J{j}_rad" for j in JOINT_IDS])

    ctrl = Controller.from_dm_serial(args.port, args.baud)
    motors = {}
    for j in JOINT_IDS:
        motors[j] = ctrl.add_damiao_motor(j, j + 0x10, MODELS[j])

    stats = Stats()
    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    print(f"串口 {args.port} @ {args.baud}  (只读监测，未使能任何电机)")
    print(f"日志: {csv_path}")
    print("开始采样…… 手动转动机械臂，Ctrl+C 结束并输出汇总\n")

    period = 1.0 / max(args.hz, 0.5)
    t0 = time.time()
    last_print = 0.0
    cycle = 0

    try:
        while running:
            cycle += 1
            for j in JOINT_IDS:
                motors[j].request_feedback()
            for _ in range(24):
                ctrl.poll_feedback_once()
                time.sleep(0.004)

            cur = {}
            got = 0
            for j in JOINT_IDS:
                st = motors[j].get_state()
                if st is not None:
                    cur[j] = st.pos
                    got += 1
            if got:
                t = time.time() - t0
                writer.writerow([f"{t:.3f}"] + [f"{cur.get(j, float('nan')):.5f}" for j in JOINT_IDS])
                fh.flush()
                for j, p in cur.items():
                    stats.update(j, p)

            now = time.time()
            if now - last_print >= period:
                last_print = now
                print(f"[{time.time() - t0:7.1f}s] {fmt_row(stats.last)}", flush=True)
    finally:
        for m in motors.values():
            m.close()
        ctrl.close()
        fh.close()

    print("\n" + "=" * 92)
    print("采样汇总（手动推到极限后，极值即为该方向的机械端点读数）")
    print("=" * 92)
    print(f"{'关节':<5}{'最小(rad)':>12}{'最小(°)':>11}{'最大(rad)':>12}{'最大(°)':>11}{'跨度(°)':>11}{'中点(°)':>11}   固件范围(°)")
    for j in JOINT_IDS:
        lo, hi = stats.lo[j], stats.hi[j]
        if not math.isfinite(lo):
            print(f"J{j:<4}  (无数据)")
            continue
        mid = (lo + hi) / 2
        rlo, rhi = RANGE[j]
        print(
            f"J{j:<4}{lo:>+12.4f}{math.degrees(lo):>+11.2f}{hi:>+12.4f}{math.degrees(hi):>+11.2f}"
            f"{math.degrees(hi - lo):>+11.2f}{math.degrees(mid):>+11.2f}"
            f"   [{math.degrees(rlo):+.1f}, {math.degrees(rhi):+.1f}]"
        )
    print("=" * 92)
    print("说明：对 J1/J5/J6（固件范围对称）而言，'中点'就是零点偏移量。")
    print("      J2/J3/J7 的零位在行程上端，零点偏移量 = 最大读数 - 固件上限。")
    print(f"\n采样 {cycle} 轮，CSV 已保存: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
