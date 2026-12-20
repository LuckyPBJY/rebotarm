#!/usr/bin/env python3
"""整形器 A/B 力矩验证（脚本化、可重复）。

同一段关节空间轨迹，跑两次：
  A) 参考整形 **开**  —— 限速/限加速度/限加加速度
  B) 参考整形 **关**  —— 直接把参考角发给电机

比较每个关节的：
  - 峰值力矩 |tau|max
  - 力矩均方根
  - **5~50 Hz 高频能量占比**（结构振动就藏在这里，编码器上看不出来）
  - 峰值加速度（由速度差分估计）

为什么必须脚本化：人操作不可重复，"整形前后"就没有可比性。
参考轨迹是**最小 jerk**，两次完全一样，唯一变量是整形层。

安全：
  - 力矩超过 --abort-torque 立即失能中止
  - 动作幅度小、速度可控；运行前请确认路径无遮挡
  - 结束自动回起点并失能

用法：
    python scripts/ab_shaper_torque.py
    python scripts/ab_shaper_torque.py --move-deg 40 --move-time 0.5 --repeats 3
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402
from rebot_b601_teleop.reference_shaper import JointReferenceShaper  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "logs"

# 电机峰值力矩（来自官方 URDF 的 effort 字段）：J1~J3 = 4340P，J4~J6 = 4310
PEAK_TORQUE = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def hf_fraction(x: np.ndarray, fs: float, lo: float = 5.0, hi: float = 50.0) -> float:
    x = np.asarray(x, float)
    if len(x) < 64:
        return float("nan")
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x), 1.0 / max(fs, 1e-6))
    p = np.abs(np.fft.rfft(x)) ** 2
    tot = p[f >= 0.5].sum()
    band = p[(f >= lo) & (f <= hi)].sum()
    return float(band / tot) if tot > 0 else float("nan")


def run_case(dev, q_home, g_home, args, shaping: bool, tag: str):
    # 整形速度上限 = 电机 vlim × 余量系数（留跟踪余量，否则误差累积成大力矩）
    v, a, j = config.shaper_limits(args.vlim * args.speed_margin)
    shaper = JointReferenceShaper(v, a, j, omega=config.SHAPER_OMEGA)
    shaper.reset(q_home)

    delta = np.zeros(6)
    for name in args.joints:
        idx = config.ARM_JOINT_NAMES.index(name)
        # J2/J3 的限位是 [-3.14, 0]（只能往负走），所以按当前位置自动选方向，
        # 否则目标会被限位截断、关节根本不动
        room_pos = config.ARM_UPPER[idx] - q_home[idx]
        room_neg = q_home[idx] - config.ARM_LOWER[idx]
        sign = 1.0 if room_pos >= room_neg else -1.0
        mag = np.radians(args.move_deg)
        mag = min(mag, 0.8 * max(room_pos, room_neg))
        delta[idx] = sign * mag
    print(f"  目标增量(deg): {np.degrees(delta).round(2).tolist()}")

    print(f"\n[{tag}] 整形={'开' if shaping else '关'}  "
          f"幅度={args.move_deg}° 单程={args.move_time}s 重复={args.repeats}")

    rows = []
    aborted = False
    abort_lim = PEAK_TORQUE * args.abort_frac
    t_start = time.monotonic()
    next_t = t_start
    prev_loop_t: float | None = None
    dt_nom = 1.0 / args.rate
    k = 0
    total_cycles = args.repeats + 1  # 最后一遍回起点

    try:
        while k < total_cycles and not aborted:
            # 半个周期：去（第 k 段）或回
            going = (k % 2 == 0)
            q_from = q_home + (delta if not going else np.zeros(6))
            q_to = q_home + (np.zeros(6) if not going else delta)
            # 每一段都用最小 jerk 从 q_from 到 q_to
            seg_t0 = time.monotonic()
            while True:
                s = (time.monotonic() - seg_t0) / args.move_time
                if s >= 1.0:
                    s = 1.0
                q_ref = q_from + min_jerk(s) * (q_to - q_from)

                now = time.monotonic()
                dt = dt_nom if prev_loop_t is None else (now - prev_loop_t)
                prev_loop_t = now
                q_cmd = shaper.step(q_ref, dt) if shaping else q_ref
                dev.send(q_cmd, g_home)
                pos, vel, torq = dev.read_state()

                rows.append((now - t_start, np.asarray(pos[:6]), np.asarray(vel[:6]),
                             np.asarray(torq[:6]), np.asarray(q_cmd)))

                over = np.where(np.abs(torq[:6]) > abort_lim)[0]
                if len(over):
                    j0 = int(over[0])
                    print(f"  !! J{j0+1} 力矩 {abs(torq[j0]):.2f} N·m 超过上限 "
                          f"{abort_lim[j0]:.2f}（峰值额定 {PEAK_TORQUE[j0]:.0f} 的 "
                          f"{args.abort_frac*100:.0f}%），立即失能中止 !!")
                    aborted = True
                    break

                next_t += dt_nom
                slp = next_t - time.monotonic()
                if slp > 0:
                    time.sleep(slp)
                elif time.monotonic() - next_t > 4 * dt_nom:
                    next_t = time.monotonic()

                if s >= 1.0:
                    break
            k += 1
    except KeyboardInterrupt:
        print("  收到 Ctrl+C")
        aborted = True
    finally:
        # 回到起点再失能
        try:
            for _ in range(40):
                dev.send(q_home, g_home)
                time.sleep(0.01)
        except Exception:  # noqa: BLE001
            pass

    arr = {"t": np.array([r[0] for r in rows]),
           "pos": np.array([r[1] for r in rows]),
           "vel": np.array([r[2] for r in rows]),
           "torq": np.array([r[3] for r in rows]),
           "cmd": np.array([r[4] for r in rows])}
    return arr, aborted


def summarize(arr, tag):
    t = arr["t"]
    if len(t) < 32:
        return None
    dur = t[-1] - t[0]
    fs = (len(t) - 1) / max(dur, 1e-9)
    dt = np.diff(t)
    acc = np.diff(arr["vel"], axis=0) / np.maximum(dt, 1e-6)[:, None]
    res = {
        "tag": tag, "n": len(t), "fs": fs,
        "dur": dur,
        "dt_mean": float(dt.mean()), "dt_std": float(dt.std()),
        "peak_torque": np.abs(arr["torq"]).max(axis=0),
        "rms_torque": np.sqrt((arr["torq"] ** 2).mean(axis=0)),
        "peak_acc": np.abs(acc).max(axis=0),
        "hf": np.array([hf_fraction(arr["torq"][:, i], fs) for i in range(6)]),
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="整形器 A/B 力矩验证")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--vlim", type=float, default=1.0)
    ap.add_argument("--joints", default="joint3,joint4", help="逗号分隔，如 joint3,joint4")
    ap.add_argument("--move-deg", type=float, default=35.0)
    ap.add_argument("--move-time", type=float, default=0.45, help="单程时间（越小越激进）")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--abort-frac", type=float, default=0.85,
                    help="力矩中止阈值 = 电机峰值额定 × 该比例（J1~J3 峰值 27，J4~J6 峰值 7）")
    ap.add_argument("--speed-margin", type=float, default=config.SHAPER_SPEED_MARGIN,
                    help="整形速度上限 / 电机 vlim")
    ap.add_argument("--cases", default="AB", help="跑哪些用例：A=整形开，B=整形关，如 A / AB")
    args = ap.parse_args()
    args.joints = [j.strip() for j in args.joints.split(",") if j.strip()]
    for jn in args.joints:
        if jn not in config.ARM_JOINT_NAMES:
            ap.error(f"未知关节 {jn}")

    dev = RebotB601DMInterface(port=args.port, arm_vlim=args.vlim)
    dev.connect()
    time.sleep(0.3)
    q_home = np.array([dev.read_arm_positions() for _ in range(10)]).mean(axis=0)
    g_home = dev.read_gripper_position()
    print(f"起点(deg): {np.degrees(q_home).round(2).tolist()}")

    results = []
    try:
        dev.enable(initial_vlim=0.05)
        time.sleep(0.3)
        # 使能过程要 1~2 秒（逐个电机 sleep），期间手臂失能下垂，
        # 必须使能后重读，否则拿旧位姿当目标会让手腕力矩虚高
        q_home = dev.read_arm_positions().copy()
        g_home = dev.read_gripper_position().copy()
        print(f"使能后基准(deg): {np.degrees(q_home).round(2).tolist()}")
        # 预热：小幅度整形移动，确认路径通畅
        print("\n[预热] 整形开、幅度 10°，确认路径通畅 ...")
        warm = argparse.Namespace(**{**vars(args), "move_deg": 10.0, "move_time": 0.8, "repeats": 1})
        run_case(dev, q_home, g_home, warm, True, "warmup")
        time.sleep(1.0)

        cases = []
        if "B" in args.cases.upper():
            cases.append((False, "B 整形关"))
        if "A" in args.cases.upper():
            cases.append((True, "A 整形开"))
        for shaping, tag in cases:
            arr, aborted = run_case(dev, q_home, g_home, args, shaping, tag)
            results.append((tag, arr))
            if len(arr["t"]):
                pk = np.abs(arr["torq"]).max(axis=0)
                print(f"  [{tag}] 采样 {len(arr['t'])} 点，峰值力矩(N·m): {np.round(pk, 3).tolist()}")
            time.sleep(2.0)  # 让残余振动衰减，避免污染下一轮
            if aborted:
                break
    finally:
        dev.disable()
        dev.close()

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summaries = []
    for tag, arr in results:
        s = summarize(arr, tag)
        if s is None:
            continue
        summaries.append(s)
        fn = OUT / f"ab_shaper_{stamp}_{tag.split()[0]}.csv"
        with open(fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t"] + [f"J{i+1}_pos" for i in range(6)] + [f"J{i+1}_vel" for i in range(6)]
                       + [f"J{i+1}_tau" for i in range(6)] + [f"J{i+1}_cmd" for i in range(6)])
            for i in range(len(arr["t"])):
                w.writerow([f"{arr['t'][i]:.6f}"]
                           + [f"{v:.6f}" for v in arr["pos"][i]] + [f"{v:.6f}" for v in arr["vel"][i]]
                           + [f"{v:.6f}" for v in arr["torq"][i]] + [f"{v:.6f}" for v in arr["cmd"][i]])
        print(f"  已保存 {fn}")

    if len(summaries) == 2:
        b, a = summaries[0], summaries[1]
        print(f"\n{'=' * 78}\n对比（B=整形关  ->  A=整形开）\n{'=' * 78}")
        print(f"  采样 {b['n']} 点 @ {b['fs']:.1f} Hz   实际周期 {b['dt_mean']*1000:.2f}±{b['dt_std']*1000:.2f} ms")
        hdr = f"  {'关节':<6}{'峰值力矩(N·m)':>22}{'力矩RMS':>20}{'5-50Hz能量占比':>20}"
        print(hdr)
        print(f"  {'':<6}{'B':>10}{'A':>11}{'B':>10}{'A':>10}{'B':>10}{'A':>10}")
        for i, name in enumerate(config.ARM_JOINT_NAMES):
            print(f"  {name:<6}{b['peak_torque'][i]:>10.3f}{a['peak_torque'][i]:>11.3f}"
                  f"{b['rms_torque'][i]:>10.3f}{a['rms_torque'][i]:>10.3f}"
                  f"{b['hf'][i]*100:>9.1f}%{a['hf'][i]*100:>9.1f}%")
        pb, pa = b["peak_torque"].max(), a["peak_torque"].max()
        print(f"\n  全局峰值力矩: B(关) {pb:.3f} -> A(开) {pa:.3f} N·m   "
              + (f"降低 {(1 - pa / pb) * 100:.0f}%" if pb > 0 else ""))
        hb, ha = np.nanmax(b["hf"]), np.nanmax(a["hf"])
        print(f"  最高高频能量占比: B(关) {hb*100:.1f}% -> A(开) {ha*100:.1f}%")
        print("\n  判读: A 的峰值力矩和高频占比都应明显低于 B，否则整形层没起作用。")
    elif len(summaries) == 1:
        s = summaries[0]
        print(f"\n  单用例 [{s['tag']}]：峰值力矩(N·m) {np.round(s['peak_torque'], 3).tolist()}")
        print(f"  采样 {s['n']} 点 @ {s['fs']:.1f} Hz，实际周期 {s['dt_mean']*1000:.2f}±{s['dt_std']*1000:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
