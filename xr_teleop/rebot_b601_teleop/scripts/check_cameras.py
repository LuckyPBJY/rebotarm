#!/usr/bin/env python3
"""枚举并逐个/同时检查所有 RealSense 相机是否正常。

为什么要"同时跑"这一项：D435i 1280x720@30 单独就约 80 MB/s，
再加一台会共用 USB 控制器带宽 —— **单台正常不代表两台一起正常**
（表现为 fps 掉、帧号跳变）。数据采集里"相机丢帧"是最难事后补救的问题。

用法::

    python scripts/check_cameras.py                 # 枚举 + 各测 4s + 同时测 6s
    python scripts/check_cameras.py --seconds 6 --together-seconds 10
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import pyrealsense2 as rs  # noqa: E402

from rebot_b601_teleop.camera import RealSenseCamera  # noqa: E402

# D405 在 1280x720 下**不支持 rgb8**（只支持 bgr8）-> 统一用 bgr8
PROFILES = [(1280, 720, 30), (848, 480, 30), (640, 480, 30)]


def enumerate_devices() -> list[dict]:
    out = []
    for d in rs.context().query_devices():
        def g(key, default="?"):
            try:
                return d.get_info(key)
            except Exception:  # noqa: BLE001
                return default

        out.append({
            "name": g(rs.camera_info.name),
            "serial": g(rs.camera_info.serial_number),
            "fw": g(rs.camera_info.firmware_version),
            "usb": g(rs.camera_info.usb_type_descriptor),
            "product": g(rs.camera_info.product_line),
        })
    return out


def run_one(dev: dict, seconds: float, width=None, height=None, fps=None) -> dict:
    """起一台相机跑 seconds 秒，返回实测 fps / 丢帧 / JPEG 大小 / 图像统计。"""
    tried = [(width, height, fps)] if width else list(PROFILES)
    for (w, h, f) in tried:
        cam = RealSenseCamera(serial=dev["serial"], width=w, height=h, fps=f,
                              enable_compression=True, enable_global_time=True,
                              raw_format="bgr8")
        try:
            cam.start()
        except Exception as e:  # noqa: BLE001
            print(f"    {w}x{h}@{f} 启动失败：{type(e).__name__}: {str(e)[:90]}")
            continue
        stop = threading.Event()
        th = threading.Thread(target=lambda: [cam.update_frames()
                                              for _ in iter(lambda: not stop.is_set(), False)],
                              daemon=True)
        th.start()
        t0 = time.monotonic()
        jp_size, gray_mean, gray_std = None, None, None
        while time.monotonic() - t0 < seconds:
            time.sleep(0.25)
            fr = (cam.get_compressed_frames() or {}).get(dev["serial"]) or {}
            if fr.get("jpeg"):
                jp_size = len(fr["jpeg"])
                import cv2

                im = cv2.imdecode(np.frombuffer(fr["jpeg"], np.uint8), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    gray_mean, gray_std = float(im.mean()), float(im.std())
        stop.set()
        time.sleep(0.2)
        st = cam.get_stats()
        cam.stop()
        span = (st["host_last"] - st["host_first"]) / 1e9
        return {
            "profile": f"{w}x{h}@{f}", "unique": st["unique_frames"],
            "fps": (st["unique_frames"] - 1) / span if span > 0 else 0.0,
            "missing": st["missing"], "jpeg_kb": (jp_size or 0) / 1024,
            "gray_mean": gray_mean, "gray_std": gray_std,
        }
    return {"profile": "全部失败", "fps": 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--together-seconds", type=float, default=6.0)
    ap.add_argument("--skip-together", action="store_true")
    args = ap.parse_args()

    devs = enumerate_devices()
    print(f"\n发现 {len(devs)} 台 RealSense：")
    for i, d in enumerate(devs):
        print(f"  [{i}] {d['name']:<28} SN={d['serial']:<14} 固件={d['fw']:<10} USB={d['usb']}")
    if not devs:
        print("❌ 没发现设备")
        return 1

    print(f"\n=== 单台测试（各 {args.seconds:.0f}s）===")
    results = []
    for d in devs:
        print(f"\n  {d['name']} SN={d['serial']}")
        r = run_one(d, args.seconds)
        results.append(r)
        if r.get("fps"):
            print(f"    {r['profile']}: 实测 {r['fps']:.2f} fps，唯一帧 {r['unique']}，"
                  f"帧号跳变 {r['missing']} 处，JPEG {r['jpeg_kb']:.1f} KB，"
                  f"灰度 均值{r['gray_mean']:.1f} 标准差{r['gray_std']:.1f}")
            ok = r["fps"] > 25 and r["missing"] == 0 and r["jpeg_kb"] > 5 and (r["gray_std"] or 0) > 3
            print(f"    → {'✅ 正常' if ok else '⚠️ 需注意'}"
                  + ("（图像几乎没有纹理，镜头被挡？）" if (r["gray_std"] or 99) < 3 else ""))
        else:
            print("    ❌ 无法启动任何 profile")

    if len(devs) >= 2 and not args.skip_together:
        print(f"\n=== 同时测试（{args.together_seconds:.0f}s，共用 USB 带宽）===")
        cams, threads = [], []
        for d in devs:
            for (w, h, f) in PROFILES:
                cam = RealSenseCamera(serial=d["serial"], width=w, height=h, fps=f,
                                      enable_compression=True, enable_global_time=True,
                                      raw_format="bgr8")
                try:
                    cam.start()
                    cams.append((d, cam, f"{w}x{h}@{f}"))
                    break
                except Exception:  # noqa: BLE001
                    continue
        stop = threading.Event()
        for _, cam, _ in cams:
            t = threading.Thread(target=lambda c=cam: [c.update_frames()
                                                       for _ in iter(lambda: not stop.is_set(), False)],
                                 daemon=True)
            t.start()
            threads.append(t)
        time.sleep(args.together_seconds)
        stop.set()
        time.sleep(0.3)
        print("  同时运行时各相机表现：")
        bad = 0
        for d, cam, prof in cams:
            st = cam.get_stats()
            span = (st["host_last"] - st["host_first"]) / 1e9
            fps = (st["unique_frames"] - 1) / span if span > 0 else 0.0
            flag = "✅" if (fps > 25 and st["missing"] == 0) else "⚠️"
            bad += 0 if flag == "✅" else 1
            print(f"    {flag} {d['name']:<28} {prof}: {fps:.2f} fps，唯一帧 {st['unique_frames']}，"
                  f"帧号跳变 {st['missing']} 处")
        for _, cam, _ in cams:
            cam.stop()
        if bad:
            print("  ⚠️ 有相机在同时运行时掉帧/掉速 —— 检查是否共用同一个 USB 控制器（换口再试）")
    print("\n完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
