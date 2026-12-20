#!/usr/bin/env python3
"""量 RealSense 采集链路的吞吐与丢帧（**只开相机，不接机械臂**）。

为什么要这个脚本
----------------
2026-10-07 实测：相机源是稳定的 30.0 fps，但我们只采到 25.7~27.0 fps，
`frame_number` 每集跳变 74~81 处 —— **约 14% 的帧在源头就被丢了**。
丢帧的原因不是相机，是**相机线程自己跟不上**：每帧要做
``copy(2.7MB) + cvtColor + imencode``，一旦某几拍被抢占（GC、控制拍、写盘），
驱动队列满了就直接丢。

用法::

    python scripts/measure_camera_throughput.py --seconds 60
    python scripts/measure_camera_throughput.py --seconds 60 --queue 4
    python scripts/measure_camera_throughput.py --seconds 60 --encode off

输出：实测 fps、唯一帧数、丢帧数与比例、每帧各阶段耗时（wait/取数据/编码）
的均值与 P95、以及"相机线程周期"（= 相邻两次取帧的间隔）。
改完采集链路后重跑一遍对比即可，不需要机械臂在场。
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.camera import RealSenseCamera  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--serial", default=config.DEFAULT_CAMERA_SERIAL)
    ap.add_argument("--width", type=int, default=config.DEFAULT_CAMERA_WIDTH)
    ap.add_argument("--height", type=int, default=config.DEFAULT_CAMERA_HEIGHT)
    ap.add_argument("--fps", type=int, default=config.DEFAULT_CAMERA_FPS)
    ap.add_argument("--queue", type=int, default=-1,
                    help="frames_queue_size（-1=不改，用驱动默认）")
    ap.add_argument("--raw-format", default="bgr8", choices=["bgr8", "rgb8"])
    ap.add_argument("--encode", default="on", choices=["on", "off"],
                    help="off = 只取帧不编码，用来分离编码的代价")
    ap.add_argument("--stall-every", type=float, default=0.0,
                    help="每 N 秒制造一次卡顿（秒）；0=不制造")
    ap.add_argument("--stall-ms", type=float, default=0.0,
                    help="每次卡顿持续多少毫秒（纯 Python 忙等，持 GIL，模拟 GC/抢占）")
    ap.add_argument("--load-threads", type=int, default=0,
                    help="再起 N 个纯 Python 线程持续干活，制造 GIL 争用"
                         "（模拟真机上控制环/遥测/XR SDK 一堆线程同时抢 GIL）")
    args = ap.parse_args()

    cam = RealSenseCamera(
        serial=args.serial,
        width=args.width,
        height=args.height,
        fps=args.fps,
        enable_compression=(args.encode == "on"),
        enable_global_time=True,
        prof_timing=True,
        queue_size=None if args.queue < 0 else args.queue,
        raw_format=args.raw_format,
    )
    cam.start()
    print(f"测 {args.seconds:.0f}s ...（Ctrl+C 可提前结束）")

    stop_flag = threading.Event()

    def _staller():
        """纯 Python 忙等：占住 GIL，模拟真机上的偶发抢占（GC/调度/写盘）。"""
        while not stop_flag.is_set():
            stop_flag.wait(args.stall_every)
            if stop_flag.is_set():
                return
            t = time.perf_counter() + args.stall_ms / 1e3
            while time.perf_counter() < t:
                pass

    if args.stall_every > 0 and args.stall_ms > 0:
        threading.Thread(target=_staller, daemon=True).start()
        print(f"（每 {args.stall_every:.1f}s 制造一次 {args.stall_ms:.0f} ms 卡顿）")

    def _buzzer():
        x = 0
        while not stop_flag.is_set():
            x = (x + 1) % 1000003

    for _ in range(args.load_threads):
        threading.Thread(target=_buzzer, daemon=True).start()
    if args.load_threads:
        print(f"（另起 {args.load_threads} 个线程持续抢 GIL；"
              f"当前 switch interval = {sys.getswitchinterval() * 1e3:.1f} ms）")

    t_end = time.monotonic() + args.seconds
    periods: list[float] = []
    prev = None
    try:
        while time.monotonic() < t_end:
            cam.update_frames()
            now = time.monotonic()
            if prev is not None:
                periods.append(now - prev)
            prev = now
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        st = cam.get_stats()
        cam.stop()

    n = st["n_frames"]
    span = (st["host_last"] - st["host_first"]) / 1e9  # ns -> s
    uniq = st["unique_frames"]
    missing = st["missing"]
    fps_host = (uniq - 1) / span if span > 0 else 0.0
    total_src = uniq + missing

    print("\n" + "=" * 62)
    print(f"取帧调用     {n}")
    print(f"唯一帧       {uniq}")
    print(f"相机源帧数   {total_src}（唯一帧 + 丢掉的）")
    print(f"★ 丢帧       {missing}（{missing / max(total_src, 1) * 100:.1f}%）")
    print(f"★ 实测 fps   {fps_host:.2f}（请求 {args.fps}）")
    print(f"唯一帧占比   {uniq / max(n, 1) * 100:.1f}%（<100% 说明有重复取到同一帧）")
    if periods:
        p = np.asarray(periods) * 1e3
        print(f"取帧间隔     均值 {p.mean():.2f} ms  P95 {np.percentile(p, 95):.2f} ms  最大 {p.max():.1f} ms")
    print("-" * 62)
    print(f"每帧各阶段耗时（均值 / P95，ms）  格式={args.raw_format} 编码={args.encode} "
          f"队列={'默认' if args.queue < 0 else args.queue}")
    for k, name in (("wait", "wait_for_frames"), ("fetch", "取数据"),
                    ("encode", "编码"), ("total", "单帧总计")):
        v = np.asarray(cam.timing.get(k, []) or [0.0]) * 1e3
        print(f"  {name:18s} {v.mean():6.2f} / {np.percentile(v, 95):6.2f}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
