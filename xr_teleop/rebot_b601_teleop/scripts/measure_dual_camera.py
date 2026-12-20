#!/usr/bin/env python3
"""双相机同时采集测试（**生产架构**：每台相机一个独立子进程 + 各自共享内存环）。

为什么必须用两个进程测：2026-10-10 把两台相机放在**同一进程的两个线程**里同时跑时，
D435i 丢 4 帧、D405 丢 1 帧。但那个测法又引入了 GIL 争用（正是单相机曾经丢 14% 的原因），
所以分不清丢帧是"USB 带宽/共用 hub"还是"GIL"。两个进程各管一台，就把两者分开了——
这也是生产设计（`camera_process.py` 本来就是一台一个子进程）。

判据：**两台都 ≈30 fps、帧号零跳变、环零溢出**。

用法::

    python scripts/measure_dual_camera.py --seconds 15
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rebot_b601_teleop.camera_process import CameraProcess  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--d435", default="233722070853")
    ap.add_argument("--d405", default="412622270826")
    args = ap.parse_args()

    specs = [
        ("D435i", args.d435, 1280, 720, 30),
        ("D405 ", args.d405, 848, 480, 30),   # 2026-10-10 定稿：848x480（720p 试过效果不好）
    ]
    cams = []
    for name, sn, w, h, f in specs:
        print(f"启动 {name} {sn} {w}x{h}@{f} ...", flush=True)
        c = CameraProcess(serial=sn, width=w, height=h, fps=f)
        try:
            c.start()
            cams.append((name, sn, c))
        except Exception as e:  # noqa: BLE001
            print(f"  ❌ 启动失败：{type(e).__name__}: {e}")
    if len(cams) < 2:
        print("⚠️ 只有一台起来了，结果不完整")

    print(f"\n两个独立进程同时采集 {args.seconds:.0f}s（主进程按 {args.tick_hz:.0f}Hz 取帧）...")
    rows = {sn: [] for _, sn, _ in cams}
    t0 = time.monotonic()
    next_t = t0
    while time.monotonic() - t0 < args.seconds:
        for _, sn, c in cams:
            c.tick()
            current = (c.drain_compressed_frames() or {}).get(sn, {})
            for fr in current.get("_batch", []):
                if fr.get("jpeg"):
                    rows[sn].append((int(fr.get("frame_number", -1)), int(fr["host_rx_mono_ns"])))
        next_t += 1.0 / args.tick_hz
        now = time.monotonic()
        if next_t > now:
            time.sleep(next_t - now)
        else:
            next_t = now

    print()
    bad = 0
    for name, sn, c in cams:
        c.tick()
        st = dict(c.status)
        c.stop()
        fn = [row[0] for row in rows[sn]]
        uniq = len(set(fn))
        span = (rows[sn][-1][1] - rows[sn][0][1]) / 1e9 if len(rows[sn]) > 1 else 0
        fps = (uniq - 1) / span if span > 0 else 0.0
        gaps = sum(1 for a, b in zip(fn, fn[1:]) if b - a > 1)
        lost = int(st.get("lost", 0) or 0)
        ok = fps > 29.0 and gaps == 0 and lost == 0
        bad += 0 if ok else 1
        print(f"  {'✅' if ok else '⚠️'} {name} {sn}: {fps:.2f} fps，唯一帧 {uniq}，"
              f"帧号跳变 {gaps} 处，环溢出 {lost} 帧，撕裂 {st.get('torn', 0)}")
    print("\n判据：两台都 >29 fps 且零跳变 → 双相机方案（每台一进程）成立 ✅"
          if not bad else "\n⚠️ 仍有丢帧 —— 若两台共用一个 USB hub，把其中一台换到别的控制器再试")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
