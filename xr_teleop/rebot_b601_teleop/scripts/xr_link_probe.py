#!/usr/bin/env python3
"""XR 链路探针：找出**哪个信号才代表"数据真的在流"**。

为什么需要
----------
现在的看门狗用的是「手柄位姿逐位不变 → 认为冻结」。但用户实测：
**手柄静止时 Pico 本来就不回传数据**，位姿当然不变 —— 于是看门狗误报。
所以要换成"以数据是否在推进为准"，而 SDK 里有几个候选信号，得先用探针确认语义：

    get_time_stamp_ns()          最近一帧数据的时刻？
    get_motion_timestamp_ns()    运动数据时间戳？
    num_motion_data_available()  待读运动数据个数？

用法（**头显要开着、且已连上 PC 服务**）::

    python scripts/xr_link_probe.py --seconds 20

按提示分两段做：**前 10 秒手柄放在桌上别动**，**后 10 秒来回晃手柄**。
输出里哪个信号"静止时不动、晃动时推进"，哪个就是真正的活体信号。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--hz", type=float, default=4.0)
    args = ap.parse_args()

    import xrobotoolkit_sdk as xrt

    xrt.init()
    time.sleep(1.5)
    n = int(args.seconds * args.hz)
    half = n // 2
    print(f"\n{'t(s)':>6} {'time_stamp_ns':>16} {'motion_ts_ns':>16} {'num_motion':>10} "
          f"{'body?':>6} {'头显xyz':>22} {'右手xyz':>22}")
    prev = None
    for i in range(n):
        ts = xrt.get_time_stamp_ns()
        mts = xrt.get_motion_timestamp_ns() if hasattr(xrt, "get_motion_timestamp_ns") else -1
        nma = xrt.num_motion_data_available() if hasattr(xrt, "num_motion_data_available") else -1
        body = xrt.is_body_data_available() if hasattr(xrt, "is_body_data_available") else None
        hs = np.asarray(xrt.get_headset_pose(), float)
        rc = np.asarray(xrt.get_right_controller_pose(), float)
        phase = "静止" if i < half else "晃动"
        d_ts = "" if prev is None else f"(Δ{ts - prev:+d})"
        print(f"{i / args.hz:6.1f} {ts:16d} {mts:16d} {nma:10d} {str(body):>6} "
              f"{np.array2string(hs[:3], precision=3):>22} {np.array2string(rc[:3], precision=3):>22} {phase} {d_ts}")
        prev = ts
        time.sleep(1.0 / args.hz)
    print("\n判读：")
    print("  - 静止段里【仍在推进】的信号 → 它是『数据在流』的活体信号，可以用作看门狗判据")
    print("  - 静止段里就停住的信号 → 和位姿一样不能当判据")
    print("  - 若全部为 0 → 头显没在推流（未连接/未开应用）")
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
