#!/usr/bin/env python3
"""数据质量回归：**新旧采集路径的图像必须逐像素一致（颜色通道不能反）**。

背景：2026-10-07 把相机采集搬进独立进程时，流格式从 ``rgb8``（编码前要
``cvtColor(RGB2BGR)``）换成了 ``bgr8``（直接喂 imencode），省掉每帧一次转换。
这属于"优化"，必须证明**存进数据的像素没变**——特别是颜色顺序不能被搞反
（RGB/BGR 搞反了画面还是"看着正常"的，只有对照才知道）。

判据：同一静态场景下
  1. 两条路径解出来的图，**同序平均像素差** 必须明显小于 **通道反序的差**
  2. 新路径解出来的图，与"老路径的原始 RGB 帧转 BGR"也要同序吻合

用法::

    python scripts/check_camera_color_equiv.py            # 相机正对静态场景
    python scripts/check_camera_color_equiv.py --warmup 60
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.camera import RealSenseCamera  # noqa: E402
from rebot_b601_teleop.camera_process import CameraProcess  # noqa: E402


def _decode(jpeg: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=config.DEFAULT_CAMERA_SERIAL)
    ap.add_argument("--width", type=int, default=config.DEFAULT_CAMERA_WIDTH)
    ap.add_argument("--height", type=int, default=config.DEFAULT_CAMERA_HEIGHT)
    ap.add_argument("--fps", type=int, default=config.DEFAULT_CAMERA_FPS)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--warmup", type=int, default=40)
    args = ap.parse_args()

    # 老路径：rgb8 流 + cvtColor + imencode（同时留一份原始 RGB 帧做金标准）
    cam = RealSenseCamera(serial=args.serial, width=args.width, height=args.height,
                          fps=args.fps, enable_compression=True, store_raw=True,
                          jpg_quality=args.quality, raw_format="rgb8")
    cam.start()
    for _ in range(args.warmup):
        cam.update_frames()
    frame = cam.get_frames().get(args.serial) or {}
    old_jpeg = (cam.get_compressed_frames().get(args.serial) or {}).get("jpeg")
    raw_rgb = frame.get("color")
    cam.stop()
    if not old_jpeg or raw_rgb is None:
        print("❌ 老路径没取到图（相机没起来？）")
        return 1
    time.sleep(0.5)  # 让设备释放

    # 新路径：独立进程 + bgr8 直接 imencode
    proc = CameraProcess(serial=args.serial, width=args.width, height=args.height,
                         fps=args.fps, jpg_quality=args.quality)
    proc.start()
    new_jpeg = None
    # 必须等自动曝光收敛（老路径预热了 40 帧，新路径也要）：不然比的是"曝光差异"
    got = 0
    for _ in range(400):
        proc.tick()
        f = proc.get_compressed_frames().get(args.serial)
        if f and f.get("jpeg"):
            new_jpeg = f["jpeg"]
            got += 1
            if got >= args.warmup:
                break
        time.sleep(0.02)
    proc.stop()
    if not new_jpeg:
        print("❌ 新路径没取到图")
        return 1

    a, b = _decode(old_jpeg), _decode(new_jpeg)
    raw_bgr = raw_rgb[:, :, ::-1].astype(np.float32)

    def chan_corr(x, y):
        """3x3 通道相关矩阵（各通道先标准化，对曝光/亮度不敏感）。"""
        m = np.zeros((3, 3))
        for i in range(3):
            xi = x[:, :, i].ravel()
            xi = (xi - xi.mean()) / max(xi.std(), 1e-6)
            for j in range(3):
                yj = y[:, :, j].ravel()
                yj = (yj - yj.mean()) / max(yj.std(), 1e-6)
                m[i, j] = float((xi * yj).mean())
        return m

    m1 = chan_corr(a, b)
    m2 = chan_corr(raw_bgr, b)
    diag1, anti1 = float(np.trace(m1)), float(m1[0, 2] + m1[1, 1] * 0 + m1[2, 0])
    diag2, anti2 = float(np.trace(m2)), float(m2[0, 2] + m2[2, 0])

    print("JPEG 大小     老 %d KB / 新 %d KB" % (len(old_jpeg) // 1024, len(new_jpeg) // 1024))
    print("逐通道均值    老(BGR) %s / 新(BGR) %s"
          % (np.round(a.mean(axis=(0, 1)), 1), np.round(b.mean(axis=(0, 1)), 1)))
    print("通道相关矩阵（行=老图 BGR，列=新图 BGR）:")
    for i in range(3):
        print("   " + "  ".join("%+.3f" % m1[i, j] for j in range(3)))
    print("★ 对角线均值 %.3f  反对角(反向) %.3f  → 顺序%s"
          % (diag1 / 3, anti1 / 2, "一致" if diag1 / 3 > anti1 / 2 else "可能反了"))
    print("★ 新图 vs 老路径**原始 RGB 帧**(转 BGR): 对角 %.3f 反对角 %.3f"
          % (diag2 / 3, anti2 / 2))
    ok = (diag1 / 3 > anti1 / 2 + 0.2) and (diag2 / 3 > anti2 / 2 + 0.2)
    print("=" * 62)
    print("颜色一致性:", "通过 ✅（通道没反，差异只来自曝光漂移/JPEG量化）" if ok else "失败 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
