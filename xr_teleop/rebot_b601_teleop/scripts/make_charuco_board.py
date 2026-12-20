#!/usr/bin/env python3
"""生成可**按 1:1 打印**的 ChArUco 标定板（手眼标定用）。

为什么用 ChArUco 而不是纯棋盘：D405 视野窄（88.5° 但近场 7~50 cm），采样姿态时很容易
只看到板子的一部分；ChArUco 只要看到任意几个角点就能算姿态，棋盘必须整板可见。

**打印要求（关键）**：
  - 打印机设置里选 **"实际大小 / 100%"**，绝对不要"适应页面"——缩放会让方格边长不是设定值，
    标定结果会整体错一个比例。
  - 打完后**用尺子量一下方格边长**，必须等于脚本打印出来的 `square_mm`（误差 <0.5%）。
    量出来不对就重打（或按实测值改脚本里的 `--square-mm` 重新生成）。
  - 贴到**硬板**上（亚克力/铝板/厚纸板都行），**不能弯**——弯一点标定就废。

用法::

    python scripts/make_charuco_board.py                       # A4, 方格 20mm, 5x7
    python scripts/make_charuco_board.py --square-mm 25 --paper a3
    python scripts/make_charuco_board.py --dpi 600             # 更精细
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

PAPERS = {"a4": (210, 297), "a3": (297, 420), "letter": (216, 279)}  # mm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--squares-x", type=int, default=5)
    ap.add_argument("--squares-y", type=int, default=7)
    ap.add_argument("--square-mm", type=float, default=20.0, help="方格边长（mm）")
    ap.add_argument("--marker-mm", type=float, default=15.0, help="ArUco 标记边长（mm），通常 0.75×方格")
    ap.add_argument("--paper", choices=list(PAPERS), default="a4")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--margin-mm", type=float, default=12.0, help="板子四周留白（mm）")
    ap.add_argument("--dict-size", type=int, default=5, choices=[4, 5, 6, 7], help="ArUco 字典位宽")
    args = ap.parse_args()

    dict_id = {4: cv2.aruco.DICT_4X4_1000, 5: cv2.aruco.DICT_5X5_1000,
               6: cv2.aruco.DICT_6X6_1000, 7: cv2.aruco.DICT_7X7_1000}[args.dict_size]
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard((args.squares_x, args.squares_y),
                                   args.square_mm / 1000.0, args.marker_mm / 1000.0, aruco_dict)

    px_per_mm = args.dpi / 25.4
    pw, ph = PAPERS[args.paper]
    W, H = int(round(pw * px_per_mm)), int(round(ph * px_per_mm))
    bw = int(round(args.squares_x * args.square_mm * px_per_mm))
    bh = int(round(args.squares_y * args.square_mm * px_per_mm))
    margin = int(round(args.margin_mm * px_per_mm))
    if bw + 2 * margin > W or bh + 2 * margin + int(40 * px_per_mm) > H:
        print(f"❌ {args.paper} 放不下：板子 {args.squares_x*args.square_mm:.0f}×"
              f"{args.squares_y*args.square_mm:.0f} mm + 留白。换大纸或减小方格。")
        return 1

    canvas = np.full((H, W), 255, np.uint8)
    # 板子渲染成 bw×bh 像素（内部坐标按 mm 比例，所以边长精确）
    img = board.generateImage((bw, bh), marginSize=0, borderBits=1)
    y0, x0 = margin, (W - bw) // 2
    canvas[y0:y0 + bh, x0:x0 + bw] = img

    # 打印校验信息：方格边长 + 一条"量这里"的标尺线
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = px_per_mm / 3.2
    txt_y = y0 + bh + int(12 * px_per_mm)
    cv2.putText(canvas, f"ChArUco {args.squares_x}x{args.squares_y}  "
                        f"square={args.square_mm:g}mm  marker={args.marker_mm:g}mm  "
                        f"dict={args.dict_size}x{args.dict_size}_1000",
                (margin, txt_y), font, fs, 0, max(int(fs * 1.6), 1))
    cv2.putText(canvas, "PRINT AT 100% / ACTUAL SIZE  (NOT 'fit to page')",
                (margin, txt_y + int(6 * px_per_mm)), font, fs, 0, max(int(fs * 1.6), 1))
    # 标尺线：10 个方格的长度，方便拿尺子量
    ruler_len = int(round(10 * args.square_mm * px_per_mm))
    ry = txt_y + int(13 * px_per_mm)
    cv2.line(canvas, (margin, ry), (margin + ruler_len, ry), 0, 3)
    for i in range(11):
        x = margin + int(round(i * args.square_mm * px_per_mm))
        cv2.line(canvas, (x, ry - 8), (x, ry + 8), 0, 2)
    cv2.putText(canvas, f"this line = {10*args.square_mm:g} mm (measure it!)",
                (margin + ruler_len + int(4 * px_per_mm), ry + 6), font, fs * 0.9, 0, 2)

    out_dir = Path(__file__).resolve().parents[1] / "captures"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"charuco_{args.squares_x}x{args.squares_y}_{args.square_mm:g}mm_{args.paper}_{args.dpi}dpi"
    png = out_dir / f"{stem}.png"
    cv2.imwrite(str(png), canvas)
    print(f"✅ 已生成 {png}")
    print(f"   纸张 {args.paper.upper()} {pw}×{ph} mm，{args.dpi} dpi → {W}×{H} px")
    print(f"   板子 {args.squares_x*args.square_mm:.0f}×{args.squares_y*args.square_mm:.0f} mm，"
          f"方格 {args.square_mm:g} mm、标记 {args.marker_mm:g} mm")
    print(f"   打印：**100% / 实际大小**，打完用尺子量底部那条标尺线（应为 "
          f"{10*args.square_mm:g} mm）")
    print(f"   标定脚本要用的参数：--squares {args.squares_x}x{args.squares_y} "
          f"--square-mm {args.square_mm:g} --dict {args.dict_size}x{args.dict_size}_1000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
