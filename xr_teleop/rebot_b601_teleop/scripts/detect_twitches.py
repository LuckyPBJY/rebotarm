#!/usr/bin/env python3
"""实时抽动检测器：专门抓"指令静止，但关节自己动了一下"。

为什么单独写：2026-10-06 操作者反馈"用 Pico 把手臂抬到半空停住时，手臂会
稍稍抽动几下"。这个现象的判据很明确——**指令没动、关节却动了**，
而不是"整条手臂在跟随手抖"。所以判据用**指令速度**和**实测速度**的对比，
不去看绝对运动量，避免把正常跟随也算进来。

判据
----
  静止条件：最近 QUIET_WIN 秒内 |指令速度| < V_CMD_QUIET（整形器输出速度）
            **且实测速度也一直很小**（2026-10-06 修：只看指令会误报"新动作刚起步"
            —— 那时指令速度还很小、关节已经动起来了）
  抽动条件：某关节 |实测速度| > V_TWITCH
  事件合并：速度回落到 0.3×V_TWITCH 以下并持续 GAP 秒后，事件结束

每个事件打印：关节、峰值速度、事件期间位移、峰值力矩、积分值、指令是否静止。
另外把事件前后的原始数据存成 CSV，方便事后看波形。

用法（另开一个终端，遥操作同时跑）：
    python scripts/detect_twitches.py /tmp/arm_pico.csv
    python scripts/detect_twitches.py /tmp/arm_pico.csv --v-twitch 0.05
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--v-quiet", type=float, default=0.01, help="判定指令静止的指令速度阈值 rad/s")
    ap.add_argument("--v-twitch", type=float, default=0.08, help="判定抽动的实测速度阈值 rad/s")
    ap.add_argument("--quiet-win", type=float, default=0.4, help="指令静止需要持续多久 s")
    ap.add_argument("--gap", type=float, default=0.3, help="速度回落多久算事件结束 s")
    ap.add_argument("--out", default="/tmp/twitch_events.csv")
    ap.add_argument("--from-start", action="store_true",
                    help="从文件开头重放（离线回放已有数据），而不是从末尾跟新数据")
    args = ap.parse_args()

    fs = 50.0
    nq = int(args.quiet_win * fs)
    ngap = int(args.gap * fs)
    print(f"[抽动检测] 盯 {args.path}")
    print(f"  判据：指令静止(最近{args.quiet_win:.1f}s |v_cmd|<{args.v_quiet}) 时 "
          f"|v_meas|>{args.v_twitch} rad/s")
    print(f"  事件存到 {args.out}\n")

    fh = None
    cols = None
    t = 0
    quiet = 0            # 连续满足"指令静止"的拍数
    quiet_m = 0          # 连续满足"实测也静止"的拍数
    ev = None            # 当前事件
    ev_rows: list[list[float]] = []
    events: list[dict] = []
    while True:
        if fh is None:
            if not os.path.exists(args.path):
                time.sleep(0.3)
                continue
            fh = open(args.path)
            # 先读表头，然后跳到文件末尾 —— 只统计"从现在开始"的新数据，
            # 否则会把之前的历史一次性刷成事件，淹没有效信息。
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                cols = line.strip().split(",")
                break
            if not args.from_start:
                fh.seek(0, 2)
        chunk = fh.read()
        if chunk:
            for line in chunk.splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split(",")
                if cols is None:
                    cols = parts
                    continue
                try:
                    row = [float(v) for v in parts]
                except ValueError:
                    continue
                t += 1
                idx = {n: i for i, n in enumerate(cols)}
                vcmd = np.array([row[idx[f"vcmt{j+1}"]] if f"vcmt{j+1}" in idx else
                                 row[idx[f"vcmd{j+1}"]] for j in range(6)])
                vmeas = np.array([row[idx[f"qvel{j+1}"]] for j in range(6)])
                qmeas = np.array([row[idx[f"qm{j+1}"]] for j in range(6)])
                tau_ff = np.array([row[idx[f"tauff{j+1}"]] for j in range(6)])
                tau_m = np.array([row[idx[f"taum{j+1}"]] for j in range(6)])
                following = bool(row[idx["following"]])
                # 判据要用**本拍之前**的安静累积量：本拍正在动时安静计数必然为 0，
                # 若放在后面判断就永远触发不了。
                hot = np.where(np.abs(vmeas) > args.v_twitch)[0]
                cmd_still = float(np.abs(vcmd).max()) < args.v_quiet
                # 事件起点：本拍有运动 + 指令静止 + **此前**指令和实测都安静过
                if hot.size and cmd_still and quiet > nq and quiet_m > nq and ev is None:
                    j = int(hot[np.argmax(np.abs(vmeas[hot]))])
                    ev = dict(j=j, t=t / fs, vpk=float(vmeas[j]), q0=float(qmeas[j]),
                              tau_m=float(abs(tau_m[j])), tau_ff=float(tau_ff[j]),
                              following=following, frames=0, gap=0)
                    ev_rows = []
                    print(f"[抽动] 第 {len(events)+1} 次  t={ev['t']:7.2f}s  "
                          f"J{j+1}  v={vmeas[j]:+.3f} rad/s  指令静止  "
                          f"力矩 {tau_m[j]:+.2f}  积分 {tau_ff[j]:+.2f}  "
                          f"{'跟随中' if following else '松开保持'}")
                elif ev is not None:
                    if abs(vmeas[ev["j"]]) > 0.3 * args.v_twitch:
                        if abs(vmeas[ev["j"]]) > abs(ev["vpk"]):
                            ev["vpk"] = vmeas[ev["j"]]
                        ev["gap"] = 0
                        ev["frames"] += 1
                    else:
                        ev["gap"] += 1
                    ev_rows.append([t / fs] + list(qmeas) + list(vmeas) + list(tau_m) + list(tau_ff))
                    if ev["gap"] > ngap:
                        j = ev["j"]
                        disp = abs(qmeas[j] - ev["q0"])
                        print(f"         峰值 {ev['vpk']:+.3f} rad/s  位移 {np.degrees(disp):.3f}°  "
                              f"持续 {ev['frames']/fs:.2f}s")
                        ev["disp_deg"] = float(np.degrees(disp))
                        events.append(ev)
                        ev = None
                        if ev_rows:
                            arr = np.array(ev_rows)
                            if len(events) == 1:
                                with open(args.out, "w") as f:
                                    f.write("t,"
                                            + ",".join(f"q{j+1}" for j in range(6))
                                            + "," + ",".join(f"v{j+1}" for j in range(6))
                                            + "," + ",".join(f"taum{j+1}" for j in range(6))
                                            + "," + ",".join(f"tauff{j+1}" for j in range(6)) + "\n")
                            with open(args.out, "a") as f:
                                np.savetxt(f, arr, delimiter=",")
                # 更新安静累积量（放在事件判断**之后**）
                quiet = quiet + 1 if cmd_still else 0
                quiet_m = quiet_m + 1 if hot.size == 0 else 0
        if t and t % 500 == 0 and not chunk:
            n = len(events)
            if n:
                amps = np.array([e["disp_deg"] for e in events])
                print(f"[统计] 运行 {t/fs/60:.1f} 分钟，共 {n} 次抽动，"
                      f"位移中位 {np.median(amps):.3f}° 最大 {amps.max():.3f}°")
        time.sleep(0.3)


if __name__ == "__main__":
    raise SystemExit(main())
