#!/usr/bin/env python3
"""离线剖析 `--telemetry-path` 的逐拍 CSV：把"抽动/嗡鸣"从"正常负载变化"里分出来。

用途：真机跑完一段后，判断
  1. 静止保持时位置/力矩是否在自激振荡（极限环），频率多少
  2. 每次「松开侧键停住」之后的 1.5 s 内有没有余振（用户说的"到一个新位置抽 3 下"）
  3. 跟踪误差与"积分为主"还是"kp 为主"
判据用**去趋势峰峰 + 谱峰 + 高频能量占比**，比肉眼看曲线稳定。

用法：
    python scripts/analyze_telemetry.py /tmp/arm_telemetry.csv
    python scripts/analyze_telemetry.py /tmp/arm_telemetry.csv --events   # 只列每次松开的余振
"""

from __future__ import annotations

import argparse

import numpy as np


def load(path):
    cols = None
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.strip().split(",")
        if cols is None:
            cols = parts
            continue
        rows.append([float(v) for v in parts])
    arr = np.array(rows)
    return {n: arr[:, i] for i, n in enumerate(cols)}, arr.shape[0], cols


def band_energy(x, fs, f_lo, f_hi):
    """返回 [f_lo, f_hi] 频带能量占 (0, fs/2] 总能量的比例。"""
    x = x - x.mean()
    if len(x) < 16:
        return 0.0, 0.0
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    tot = spec[1:].sum()
    if tot <= 0:
        return 0.0, 0.0
    band = spec[(f >= f_lo) & (f <= f_hi)].sum()
    k = int(np.argmax(spec[1:])) + 1
    return float(band / tot), float(f[k])


def report_steady(d, t, mask, tag, fs, f_hi_warn):
    idx = np.where(mask)[0]
    if len(idx) < 25:
        return None
    out = [f"\n== {tag}  {len(idx)} 拍 / {len(idx)/fs:.1f}s =="]
    out.append(" 关节 |  位幅°  |  速幅rad/s | 力矩均值±半幅 | >4Hz能量 | 谱峰Hz")
    warns = []
    for j in range(6):
        qm = d[f"qm{j+1}"][idx]
        tm = d[f"taum{j+1}"][idx]
        trend = np.poly1d(np.polyfit(t[idx], qm, 1))(t[idx])
        amp = np.degrees(np.ptp(qm - trend))
        v = np.gradient(qm, 1.0 / fs)
        v_amp = float(np.ptp(v - v.mean()))
        frac, fpk = band_energy(tm, fs, 4.0, fs / 2)
        out.append(
            f"  J{j+1}   |  {amp:6.3f} |   {v_amp:7.4f}  |  {tm.mean():6.2f} ±{np.ptp(tm)/2:5.2f}"
            f" |  {frac*100:5.1f}%  | {fpk:5.1f}"
        )
        if amp > 0.15 and frac > 0.25 and fpk >= f_hi_warn:
            warns.append(f"J{j+1}({amp:.2f}°@{fpk:.0f}Hz)")
    if warns:
        out.append(f"  ⚠ 自激嫌疑：{' '.join(warns)}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--events", action="store_true", help="只列每次松开的余振")
    args = ap.parse_args()
    d, n, cols = load(args.path)
    t = (d["t_mono_ns"] - d["t_mono_ns"][0]) * 1e-9
    dt = np.median(np.diff(t))
    fs = 1.0 / dt
    follow = d["following"].astype(bool)
    print(f"总 {n} 拍 / {t[-1]:.1f}s / 实测 {fs:.1f} Hz / following={follow.sum()} 拍")

    # ---- 1. 松开后的余振事件 ----
    edges = np.where((~follow[:-1]) & follow[1:])[0]      # 接合
    rel = np.where(follow[:-1] & (~follow[1:]))[0]        # 松开
    if len(rel):
        print(f"\n===== 松开侧键后的余振（共 {len(rel)} 次）=====")
        for k, i0 in enumerate(rel):
            seg = slice(i0, min(i0 + int(1.5 * fs), n))
            if seg.stop - seg.start < 20:
                continue
            tp = t[seg]
            msgs = []
            for j in range(6):
                qm = d[f"qm{j+1}"][seg]
                tm = d[f"taum{j+1}"][seg]
                trend = np.poly1d(np.polyfit(tp, qm, 1))(tp)
                amp = np.degrees(np.ptp(qm - trend))
                frac, fpk = band_energy(tm, fs, 4.0, fs / 2)
                if amp > 0.10 and frac > 0.2:
                    msgs.append(f"J{j+1} {amp:.2f}°@{fpk:.0f}Hz")
            tag = "⚠ " + " ".join(msgs) if msgs else "干净"
            print(f"  #{k+1} t={t[i0]:7.2f}s  余振 {tag}")
        if args.events:
            return 0

    # ---- 2. 分段统计 ----
    print(report_steady(d, t, ~follow, "松开保持（非跟随）", fs, 4.0) or "")
    # 跟随段里的静止/慢速子段：速度 < 0.05 rad/s
    vmag = np.zeros(n)
    for j in range(6):
        vmag = np.maximum(vmag, np.abs(np.gradient(d[f"qm{j+1}"], dt)))
    print(report_steady(d, t, follow & (vmag < 0.05), "跟随中近乎静止", fs, 4.0) or "")
    print(report_steady(d, t, follow & (vmag >= 0.05), "跟随中运动", fs, 6.0) or "")

    # ---- 3. 跟踪误差 ----
    err = np.zeros((n, 6))
    for j in range(6):
        err[:, j] = d[f"qik{j+1}"] - d[f"qm{j+1}"]
    if follow.any():
        e = np.degrees(np.abs(err[follow]))
        print("\n===== 跟随段跟踪误差 (qik - qm, deg) =====")
        print("      " + " ".join(f"{'J'+str(j+1):>7}" for j in range(6)))
        print("  均值 " + " ".join(f"{e[:,j].mean():7.2f}" for j in range(6)))
        print("  P95  " + " ".join(f"{np.percentile(e[:,j],95):7.2f}" for j in range(6)))
        print("  最大 " + " ".join(f"{e[:,j].max():7.2f}" for j in range(6)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
