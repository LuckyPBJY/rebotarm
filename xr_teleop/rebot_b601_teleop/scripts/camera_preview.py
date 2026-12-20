#!/usr/bin/env python3
"""RealSense 实时预览（用来调整相机位姿，让它对准机械臂工作区域）。

只读相机，不接触机械臂，可以随时运行。

窗口里的取景辅助：
  - 中心十字 + 中心方框：对应相机光轴与主视野
  - 三分线：构图参考
  - 左上角信息：实际帧率、时钟域、曝光/增益、分辨率

按键：
  q / ESC   退出
  s         保存一张快照到 captures/
  d         切换深度图（彩色伪彩）
  g         切换取景辅助线

用法：
    python scripts/camera_preview.py
    python scripts/camera_preview.py --width 1280 --height 720 --fps 30
    python scripts/camera_preview.py --depth --lock-exposure
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyrealsense2 as rs  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.camera import RealSenseCamera  # noqa: E402

WINDOW = "reBot B601-DM camera preview"


def list_devices() -> list[tuple[str, str]]:
    ctx = rs.context()
    out = []
    for d in ctx.query_devices():
        try:
            out.append((d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number)))
        except Exception:  # noqa: BLE001
            pass
    return out


def draw_guides(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    c = (60, 220, 255)
    cv2.drawMarker(img, (cx, cy), c, cv2.MARKER_CROSS, 28, 1, cv2.LINE_AA)
    bw, bh = int(w * 0.30), int(h * 0.30)
    cv2.rectangle(img, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), c, 1, cv2.LINE_AA)
    for i in (1, 2):
        cv2.line(img, (w * i // 3, 0), (w * i // 3, h), c, 1, cv2.LINE_AA)
        cv2.line(img, (0, h * i // 3), (w, h * i // 3), c, 1, cv2.LINE_AA)
    cv2.putText(img, f"{w}x{h}", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)


def draw_hud(img: np.ndarray, lines: list[str]) -> None:
    y = 22
    for i, text in enumerate(lines):
        color = (0, 255, 0) if i == 0 else (230, 230, 230)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        y += 24


def main() -> int:
    ap = argparse.ArgumentParser(description="RealSense 实时预览（只读相机）")
    ap.add_argument("--serial", default=config.DEFAULT_CAMERA_SERIAL)
    ap.add_argument("--width", type=int, default=config.DEFAULT_CAMERA_WIDTH)
    ap.add_argument("--height", type=int, default=config.DEFAULT_CAMERA_HEIGHT)
    ap.add_argument("--fps", type=int, default=config.DEFAULT_CAMERA_FPS)
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="软件旋转角度（D405 用 180）")
    ap.add_argument("--depth", action="store_true", help="并排显示深度伪彩")
    ap.add_argument("--lock-exposure", action="store_true", help="锁定曝光（自动曝光收敛后取实测值）")
    ap.add_argument("--no-global-time", action="store_true", help="不请求 Global Time")
    ap.add_argument("--save-dir", default=str(Path(__file__).resolve().parents[1] / "captures"))
    args = ap.parse_args()

    devs = list_devices()
    print("检测到的 RealSense:", devs if devs else "无")
    if not devs:
        print("❌ 没有检测到 RealSense，请检查 USB 连接（建议直插 USB 3.0 口）")
        return 1
    if args.serial not in [s for _, s in devs]:
        print(f"⚠️ 没找到序列号 {args.serial}，改用第一个：{devs[0][1]}")
        args.serial = devs[0][1]
    for name, serial in devs:
        if serial == args.serial:
            print(f"使用: {name} ({serial})")

    cam = RealSenseCamera(
        serial=args.serial,
        width=args.width,
        height=args.height,
        fps=args.fps,
        rotate=args.rotate,
        enable_depth=args.depth,
        enable_compression=False,
        enable_global_time=not args.no_global_time,
        lock_exposure=args.lock_exposure,
    )
    cam.start()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    show_guides = True
    show_depth = args.depth
    last_ts, fps_est = None, 0.0
    t_prev, n_prev = time.time(), 0
    n = 0

    print("\n窗口按键: q/ESC 退出 | s 存快照 | d 深度 | g 参考线")
    print("提示：把机械臂工作区域摆到中心框内；中心十字就是相机光轴。\n")
    try:
        while True:
            cam.update_frames()
            frame = cam.get_frames().get(args.serial)
            if not frame:
                time.sleep(0.005)
                continue
            n += 1

            bgr = cv2.cvtColor(frame["color"], cv2.COLOR_RGB2BGR)
            if show_guides:
                draw_guides(bgr)

            if frame["t_stamp_ms"]:
                ts = frame["t_stamp_ms"] / 1e3
                if last_ts is not None and ts > last_ts:
                    inst = 1.0 / (ts - last_ts)
                    fps_est = inst if fps_est == 0 else 0.9 * fps_est + 0.1 * inst
                last_ts = ts

            now = time.time()
            if now - t_prev >= 0.5:
                fps_est = (n - n_prev) / (now - t_prev)
                t_prev, n_prev = now, n

            delta_ms = (frame["host_rx_mono_ns"] - frame["t_stamp_ms"] * 1e6) / 1e6
            lines = [
                f"FPS {fps_est:5.1f}   帧号 {frame['frame_number']}   时钟域 {frame['timestamp_domain']}",
                f"相机->主机 原始差 {delta_ms:+.1f} ms（epoch 不同，看差值即可判断是否跳变）",
                f"曝光 {frame['actual_exposure']}   增益 {frame['actual_gain']}"
                + ("   [已锁曝光]" if cam.status.get("exposure_locked") else ""),
            ]
            canvas = bgr
            if show_depth and frame.get("depth") is not None:
                depth_col = cv2.applyColorMap(
                    cv2.convertScaleAbs(frame["depth"], alpha=0.03), cv2.COLORMAP_JET
                )
                canvas = np.hstack([bgr, depth_col])
                draw_hud(canvas, lines)
            else:
                draw_hud(canvas, lines)

            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                path = Path(args.save_dir) / f"preview_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), canvas)
                print(f"已保存快照: {path}")
            elif key == ord("d") and args.depth:
                show_depth = not show_depth
            elif key == ord("g"):
                show_guides = not show_guides
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print(f"共取帧 {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
