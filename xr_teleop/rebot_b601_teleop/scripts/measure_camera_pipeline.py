#!/usr/bin/env python3
"""A/B 对比两种采集路径**最终录进数据的行**（不需要机械臂、不需要夹爪、不需要 Pico）。

模拟生产条件：一个 50 Hz 的"控制环"按拍取帧（和真机录制完全一样的节奏），
外加 N 个纯 Python 线程抢 GIL（模拟控制环/IK/遥测/写盘那一堆线程）。

    --mode inproc   线程内采集（camera.RealSenseCamera，老路径）
    --mode process   独立进程采集（camera_process.CameraProcess，新路径）

判据（也正是"根治"的判据）：
  - 记录行数 == 相机真实出图数（源帧数由帧号差算出），丢失 = 0
  - 记录下来的曝光间隔**只有 33.3 ms 一种**（混进 66.7 就说明有帧没进数据）
  - 丢帧率与 --load-threads 无关

用法::

    python scripts/measure_camera_pipeline.py --mode inproc  --load-threads 4 --seconds 25
    python scripts/measure_camera_pipeline.py --mode process --load-threads 4 --seconds 25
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["inproc", "process"], required=True)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--load-threads", type=int, default=0)
    ap.add_argument("--load-duty-ms", type=float, default=3.0,
                    help="每个负载线程每个周期干多少 ms 的活（真机的控制环/IK/写盘量级）")
    ap.add_argument("--load-period-ms", type=float, default=20.0)
    ap.add_argument("--hog", action="store_true",
                    help="极端负载：纯 Python 忙等（不现实，只用于看劣化曲线）")
    ap.add_argument("--tick-hz", type=float, default=50.0, help="模拟控制环频率")
    ap.add_argument("--serial", default=config.DEFAULT_CAMERA_SERIAL)
    ap.add_argument("--width", type=int, default=config.DEFAULT_CAMERA_WIDTH)
    ap.add_argument("--height", type=int, default=config.DEFAULT_CAMERA_HEIGHT)
    ap.add_argument("--fps", type=int, default=config.DEFAULT_CAMERA_FPS)
    args = ap.parse_args()

    stop = threading.Event()
    cam = None
    cam_thread = None
    if args.mode == "inproc":
        from rebot_b601_teleop.camera import RealSenseCamera

        cam = RealSenseCamera(serial=args.serial, width=args.width, height=args.height,
                              fps=args.fps, enable_compression=True, enable_global_time=True,
                              prof_timing=True)
        cam.start()
        # 老路径：相机线程自己刷缓存
        cam_thread = threading.Thread(target=lambda: [cam.update_frames()
                                                      for _ in iter(lambda: not stop.is_set(), False)],
                                      daemon=True)
        cam_thread.start()
    else:
        from rebot_b601_teleop.camera_process import CameraProcess

        cam = CameraProcess(serial=args.serial, width=args.width, height=args.height,
                            fps=args.fps)
        cam.start()

    def worker():
        """模拟真机上的一个 Python 线程：每 load_period_ms 干 load_duty_ms 的活。"""
        while not stop.is_set():
            t0 = time.perf_counter()
            if args.hog:
                x = 0
                while not stop.is_set():
                    x = (x + 1) % 1000003
            # 真活：一点 numpy（和遥测/关节控制器量级相当）
            _ = float(np.linalg.norm(np.arange(64, dtype=np.float64)))
            while (time.perf_counter() - t0) * 1e3 < args.load_duty_ms:
                pass
            rest = args.load_period_ms / 1e3 - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)

    for _ in range(args.load_threads):
        threading.Thread(target=worker, daemon=True).start()
    if args.load_threads:
        print(f"（{args.load_threads} 个线程：每 {args.load_period_ms:.0f} ms 干 "
              f"{args.load_duty_ms:.1f} ms 的活"
              f"{'，纯忙等模式' if args.hog else ''}；switch interval="
              f"{sys.getswitchinterval()*1e3:.1f} ms）")

    rows_fno: list[int] = []
    rows_timg: list[float] = []
    tick_dt: list[float] = []
    t_start = time.monotonic()
    next_t = t_start
    n_tick = 0
    last_fno = None
    try:
        while time.monotonic() - t_start < args.seconds:
            t0 = time.perf_counter()
            if args.mode == "process":
                cam.tick()
            frames = cam.get_compressed_frames()
            f = frames.get(args.serial) if frames else None
            if f and f.get("frame_number") != last_fno:
                last_fno = f.get("frame_number")
                rows_fno.append(last_fno)
                rows_timg.append(int(f.get("t_image_mono_ns") or f.get("host_rx_mono_ns") or 0) / 1e9)
            n_tick += 1
            tick_dt.append(time.perf_counter() - t0)
            next_t += 1.0 / args.tick_hz
            now = time.monotonic()
            if next_t > now:
                time.sleep(next_t - now)
            else:
                next_t = now
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        time.sleep(0.2)

    fn = np.asarray(rows_fno, dtype=np.int64)
    ti = np.asarray(rows_timg, dtype=np.float64)
    src = int(fn[-1] - fn[0] + 1) if len(fn) > 1 else 0
    lost = src - len(fn)
    span = (ti[-1] - ti[0]) if len(ti) > 1 else 0.0
    iv = np.diff(ti) * 1e3 if len(ti) > 1 else np.array([0.0])
    mixed = int(np.sum(iv > 45))          # 66.7 ms 那种"有一帧没进来"
    ring = dict(getattr(cam, "status", {}) or {})

    print("\n" + "=" * 66)
    print(f"模式            {args.mode}   负载线程 {args.load_threads}   {args.seconds:.0f}s")
    print(f"控制拍          {n_tick}（单拍均值 {np.mean(tick_dt)*1e3:.2f} ms）")
    print(f"★ 记录行数       {len(fn)}")
    print(f"  相机源帧数     {src}（由帧号差算出）")
    print(f"★ 丢失           {lost}（{lost/max(src,1)*100:.1f}%）")
    print(f"★ 实测行率       {(len(fn)-1)/span:.2f} Hz" if span > 0 else "★ 实测行率       -")
    print(f"★ 曝光间隔       中位 {np.median(iv):.1f} ms  含 66.7 的间隔 {mixed} 个"
          f"（{'干净' if mixed == 0 else '有帧没进数据'}）")
    if args.mode == "process":
        print(f"  环状态         发布 {ring.get('published')}  取走 {ring.get('consumed')}  "
              f"溢出丢 {ring.get('lost')}  撕裂重试 {ring.get('torn')}  "
              f"心跳 {ring.get('heartbeat_age_s', -1):.2f}s前  告警={ring.get('alarm') or '无'}")
    else:
        st = cam.get_stats()
        print(f"  相机线程       唯一帧 {st['unique_frames']}  丢帧 {st['missing']}")
        for k in ("wait", "fetch", "encode", "total"):
            v = np.asarray(cam.timing.get(k, []) or [0.0]) * 1e3
            print(f"    {k:14s} 均值 {v.mean():5.2f} ms  P95 {np.percentile(v, 95):5.2f} ms")
    print("=" * 66)
    cam.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
