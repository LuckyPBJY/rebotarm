#!/usr/bin/env python3
"""测两台相机之间**天然的时间偏移**，用来决定"多相机同步录制"的容差。

为什么要先测：同步录制的关键是"两台相机在同一时刻各有一张图"。差多少算"同一时刻"
完全取决于实测——如果两条流天然锁在某个小常数偏移上（都锚在 USB 的 SOF 时钟），
容差可以定得很严（±2 ms）且配对率接近 100%；如果偏移在漂，容差就得放宽（或者上硬件同步线）。

做法：两台相机各一个**独立子进程**（生产架构），收集每帧的曝光时刻
（相机硬件时间戳换算，负载无关），然后：
  1. 对每张 D435i 帧找最近的 D405 帧，统计偏移的均值/标准差/极值
  2. 看偏移随时间的漂移（线性拟合斜率）——这是"要不要硬件同步"的判据
  3. 给出各种容差下的**配对率**（±2/4/8/16.7 ms 各能配上多少）

用法::

    python scripts/measure_camera_sync.py --seconds 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop.camera_process import CameraProcess  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--tick-hz", type=float, default=100.0, help="主进程取帧频率（越高越不会漏）")
    ap.add_argument("--d435", default="233722070853")
    ap.add_argument("--d405", default="412622270826")
    args = ap.parse_args()

    cams = {}
    for tag, sn, w, h in (("d435", args.d435, 1280, 720), ("d405", args.d405, 848, 480)):
        c = CameraProcess(serial=sn, width=w, height=h, fps=30)
        print(f"启动 {tag} {sn} {w}x{h}@30 ...", flush=True)
        c.start()
        cams[tag] = (sn, c)

    print(f"\n同时采集 {args.seconds:.0f}s（主进程 {args.tick_hz:.0f}Hz 取帧）...")
    frames = {"d435": {}, "d405": {}}      # frame_number -> t_image_mono_ns
    t0, next_t = time.monotonic(), time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        for tag, (sn, c) in cams.items():
            c.tick()
            fr = (c.get_compressed_frames() or {}).get(sn)
            if fr and fr.get("frame_number", -1) >= 0:
                frames[tag][int(fr["frame_number"])] = int(fr.get("t_image_mono_ns") or 0)
        next_t += 1.0 / args.tick_hz
        now = time.monotonic()
        if next_t > now:
            time.sleep(next_t - now)
        else:
            next_t = now
    for _, c in cams.values():
        c.stop()

    a = np.array(sorted((f, t) for f, t in frames["d435"].items() if t), dtype=np.int64)
    b = np.array(sorted((f, t) for f, t in frames["d405"].items() if t), dtype=np.int64)
    print(f"\n收到 D435i {len(a)} 帧、D405 {len(b)} 帧")
    if len(a) < 20 or len(b) < 20:
        print("❌ 帧数不足，无法分析")
        return 1

    ta, tb = a[:, 1] / 1e9, b[:, 1] / 1e9        # 曝光时刻（秒）
    print(f"各自帧间隔：D435i 中位 {np.median(np.diff(ta))*1e3:.2f} ms，"
          f"D405 中位 {np.median(np.diff(tb))*1e3:.2f} ms")

    # 每张 D435i 帧找最近的 D405 帧
    idx = np.searchsorted(tb, ta)
    off = np.empty(len(ta))
    for i, k in enumerate(idx):
        cand = [j for j in (k - 1, k) if 0 <= j < len(tb)]
        j = min(cand, key=lambda j: abs(tb[j] - ta[i]))
        off[i] = (tb[j] - ta[i]) * 1e3            # ms，正=D405 比 D435i 晚
    print("\n最近邻偏移（D405 相对 D435i，ms）:")
    print(f"  均值 {off.mean():+.2f}  中位 {np.median(off):+.2f}  "
          f"标准差 {off.std():.2f}  范围 [{off.min():+.2f}, {off.max():+.2f}]")
    slope = np.polyfit(ta - ta[0], off, 1)[0]
    print(f"  随时间的漂移：{slope:+.3f} ms/s（20s 内累计 {slope*(ta[-1]-ta[0]):+.1f} ms）")
    if abs(slope * (ta[-1] - ta[0])) < 2:
        print("  → 偏移基本是常数（两条流锚在同一时基），软件配对可行且容差可以定很小 ✅")
    else:
        print("  → 偏移在漂，软件配对会周期性丢对；容差要放宽，或考虑硬件同步线")

    print("\n各容差下的配对率（D435i 帧里能配到 D405 帧的比例）:")
    for tol in (2.0, 4.0, 8.0, 16.7, 20.0):
        # 用"中心化后的偏移"评估：常数偏移可以先对齐再配对
        centered = np.abs(off - np.median(off))
        print(f"  ±{tol:4.1f} ms: {100 * (centered <= tol).mean():5.1f}% "
              f"（残余抖动 ≤{tol} ms）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
