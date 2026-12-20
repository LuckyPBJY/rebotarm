#!/usr/bin/env python3
"""实时盯 `teleop_real.py --telemetry-path` 写出的逐拍 CSV，专门抓"抽动/嗡鸣"。

为什么单独写一个：真机调试时操作者在动、控制进程满负荷，
不可能停下来看数字；这个脚本只读文件，零侵入，1 s 刷一次屏，
把每个关节的「跟踪误差 / 抖动幅值 / 抖动频率 / 力矩脉动」压成一行，
超过阈值直接标 ⚠。发现异常后可以再回头查 CSV 的原始波形。

用法：
    python scripts/watch_telemetry.py /tmp/arm_telemetry.csv
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--window", type=float, default=1.0, help="滑窗长度（秒）")
    p.add_argument("--interval", type=float, default=1.0, help="打印间隔（秒）")
    p.add_argument("--hz-warn", type=float, default=4.0, help="判定为嗡鸣的最低频率")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cols = None
    buf: deque = deque()
    fh = None
    print(f"[watch] 盯 {args.path}（Ctrl-C 退出）")
    while True:
        if fh is None:
            if not os.path.exists(args.path):
                time.sleep(0.3)
                continue
            fh = open(args.path)
        chunk = fh.read()
        if not chunk:
            time.sleep(args.interval)
        for line in chunk.splitlines():
            if line.startswith("#") or not line:
                continue
            parts = line.split(",")
            if cols is None:
                cols = parts
                continue
            try:
                row = [float(v) for v in parts]
            except ValueError:
                continue
            buf.append(row)
        if cols is None or len(buf) < 20:
            time.sleep(args.interval)
            continue
        # 时间戳是 1e18 量级的整数纳秒，先做差再转秒，避免 float64 精度吃掉增量
        t_ns = np.array([r[0] for r in buf])
        t = (t_ns - t_ns[0]) * 1e-9
        while len(buf) > 20 and (t[-1] - t[0]) > args.window:
            buf.popleft()
            t_ns = np.array([r[0] for r in buf])
            t = (t_ns - t_ns[0]) * 1e-9
        arr = np.array(buf)
        win = float(t[-1] - t[0])
        if win < 0.2 or not np.isfinite(win):
            time.sleep(args.interval)
            continue
        idx = {name: i for i, name in enumerate(cols)}
        qm = np.column_stack([arr[:, idx[f"qm{i+1}"]] for i in range(6)])
        qik = np.column_stack([arr[:, idx[f"qik{i+1}"]] for i in range(6)])
        tm = np.column_stack([arr[:, idx[f"taum{i+1}"]] for i in range(6)])
        follow = arr[-1, idx["following"]]

        err = np.degrees(np.abs(qik - qm))
        dt = win / len(arr)
        rows, warns = [], []
        for j in range(6):
            v = np.gradient(qm[:, j], dt)
            v = v - v.mean()
            amp_deg = float(np.degrees(np.ptp(qm[:, j] - np.poly1d(np.polyfit(t, qm[:, j], 1))(t))))
            zc = int(np.sum(np.diff(np.sign(v)) != 0))
            hz = zc / win / 2.0
            tau_pp = float(np.ptp(tm[:, j]))
            tau_mean = float(np.mean(tm[:, j]))
            warn = (hz >= args.hz_warn and float(np.ptp(v)) > 0.03) or tau_pp > 1.5
            if warn:
                warns.append(f"J{j+1}")
            rows.append(
                f"{'⚠ ' if warn else '  '}J{j+1} err{err[-1, j]:5.2f}° 抖{amp_deg:5.3f}° "
                f"{hz:4.1f}Hz τ{tau_mean:6.2f}±{tau_pp / 2:4.2f}"
            )
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}] follow={int(follow)} " + " | ".join(rows))
        if warns:
            print(f"           ⚠ 疑似抽动/嗡鸣：{' '.join(warns)}")
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
