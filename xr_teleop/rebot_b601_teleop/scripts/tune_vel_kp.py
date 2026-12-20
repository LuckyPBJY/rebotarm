#!/usr/bin/env python3
"""速度环增益（vel_kp）调参实验。

问题
----
实测 J1~J3 运动时跟踪滞后明显（指令 0.5 rad/s 时滞后约 6.8°），
滞后被 `pos_kp=150` 放大成力矩。怀疑是速度环带宽不足
（`vel_kp` 出厂 0.0125 偏低），想扫一组值看能否把滞后压下来。

安全设计（重要）
----------------
`write_register_f32(25, v)` 只写**临时寄存器**，掉电即恢复；
持久化要单独调 `store_parameters()`。**本脚本绝不调用它**，
并且结束时会把原值写回去、再读一次核对。

所以这个实验是完全可逆的：最坏情况下断电重启就回到基线。

每个候选值测三样东西：
  1. 静止保持时的峰峰值抖动 —— 提 vel_kp 的主要风险是引入振荡
  2. 运动时的跟踪误差 |指令−实际| —— 想压下去的就是它
  3. 峰值力矩 —— 最终关心的量

用法：
    python scripts/tune_vel_kp.py                    # 扫默认候选
    python scripts/tune_vel_kp.py --candidates 0.0125,0.025,0.05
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
REG_VEL_KP = 25  # KP_ASR
REG_VEL_KI = 26
REG_POS_KP = 27
REG_POS_KI = 28
REG_ACC = 4      # 驱动器内部加速度曲线
REG_DEC = 5      # 内部减速度曲线（负值）
PEAK_TORQUE = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def read_params(dev, names):
    grp = dev._arm.arm
    out = {}
    for n in names:
        m = grp._mm[n]
        out[n] = {r: float(m.get_register_f32(r)) for r in (REG_VEL_KP, REG_VEL_KI, REG_POS_KP, REG_POS_KI)}
    return out


def write_vel_kp(dev, names, value: float):
    grp = dev._arm.arm
    for n in names:
        grp._mm[n].write_register_f32(REG_VEL_KP, float(value))
    time.sleep(0.05)
    got = [float(grp._mm[n].get_register_f32(REG_VEL_KP)) for n in names]
    return got


def hold_and_measure(dev, q_home, g_home, seconds, hz=100.0):
    """静止保持，返回 (总峰峰, 去趋势后的峰峰=振荡成分, 峰值力矩, 平均力矩)。

    为什么要去趋势：总峰峰把"缓慢下垂"也算进去了，看不出到底是振荡还是重力导致的
    慢漂。扣掉一条最佳拟合直线后剩下来的才是真正的**振荡**幅度。
    """
    rows = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        dev.send(q_home, g_home)
        pos, _, tau = dev.read_state()
        rows.append(np.r_[time.time() - t0, pos[:6], tau[:6]])
        time.sleep(1.0 / hz)
    a = np.array(rows)
    tt, pos, tau = a[:, 0], a[:, 1:7], a[:, 7:13]
    pp_total = np.zeros(6)
    pp_osc = np.zeros(6)
    for i in range(6):
        pp_total[i] = np.ptp(pos[:, i])          # NumPy 2.0 起 ndarray.ptp() 被移除
        # 扣掉最佳拟合直线，剩下的是振荡
        k, b = np.polyfit(tt, pos[:, i], 1)
        resid = pos[:, i] - (k * tt + b)
        pp_osc[i] = np.ptp(resid)
    # 顺序换成 (pp_total, pp_osc, tau_pk, tau_mean)
    return np.degrees(pp_total), np.degrees(pp_osc), np.abs(tau).max(axis=0), tau.mean(axis=0)


def wait_settle(dev, q_home, g_home, tol_deg=0.05, window=1.0, timeout=20.0, hz=100.0):
    """等待运动**真正停稳**再测量。

    这一步不能省：运动结束时通常还差好几度没追上，如果直接开始采样，
    那个指数收敛过程会被当成"振荡"统计进峰峰值。
    判据：连续 `window` 秒内位置变化 < `tol_deg` 才算停稳。
    """
    t0 = time.time()
    hist = []          # (t, pos6)
    while time.time() - t0 < timeout:
        dev.send(q_home, g_home)
        pos, _, _ = dev.read_state()
        now = time.time()
        hist.append((now, np.asarray(pos[:6], dtype=np.float64)))
        hist = [h for h in hist if now - h[0] <= window]
        if len(hist) > 5 and now - hist[0][0] >= window * 0.95:
            span = np.degrees(np.max([h[1] for h in hist], axis=0)
                              - np.min([h[1] for h in hist], axis=0))
            if span.max() < tol_deg:
                return time.time() - t0, span
        time.sleep(1.0 / hz)
    return time.time() - t0, None


def run_motion(dev, q_home, g_home, args, jidx, abort_lim):
    """脚本化最小 jerk 往复，返回跟踪误差与力矩统计。"""
    shaper = JointReferenceShaper(*config.shaper_limits(args.vlim * args.speed_margin),
                                  omega=config.SHAPER_OMEGA)
    shaper.reset(q_home)
    delta = np.zeros(6)
    for i in jidx:
        room_neg = q_home[i] - config.ARM_LOWER[i]
        room_pos = config.ARM_UPPER[i] - q_home[i]
        sign = -1.0 if room_neg >= room_pos else 1.0
        delta[i] = sign * min(np.radians(args.move_deg), 0.8 * max(room_neg, room_pos))

    err, tau_pk = [], np.zeros(6)
    aborted = False
    dt_nom = 1.0 / args.rate
    next_t = time.monotonic()
    prev = None
    for k in range(args.repeats + 1):
        going = (k % 2 == 0)
        q_from = q_home + (delta if going else np.zeros(6))
        q_to = q_home + (np.zeros(6) if going else delta)
        seg0 = time.monotonic()
        while True:
            s = (time.monotonic() - seg0) / args.move_time
            s = min(s, 1.0)
            ref = q_from + min_jerk(s) * (q_to - q_from)
            now = time.monotonic()
            dt = dt_nom if prev is None else (now - prev)
            prev = now
            cmd = shaper.step(ref, dt)
            dev.send(cmd, g_home)
            pos, _, tau = dev.read_state()
            err.append(np.degrees(np.abs(np.asarray(cmd) - np.asarray(pos[:6]))))
            tau_pk = np.maximum(tau_pk, np.abs(tau[:6]))
            if np.any(np.abs(tau[:6]) > abort_lim):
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
        if aborted:
            break
    e = np.array(err)
    return {
        "err_rms": e.mean(axis=0),
        "err_p95": np.percentile(e, 95, axis=0),
        "tau_pk": tau_pk,
        "aborted": aborted,
        "delta": delta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="速度环增益 vel_kp 调参")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--joints", default="joint2,joint3", help="要调哪些关节")
    ap.add_argument("--candidates", default="0.0125,0.025,0.05,0.1")
    ap.add_argument("--sweep", default="vel_kp", choices=["vel_kp", "acc"],
                    help="扫哪个参数：vel_kp(速度环Kp) 或 acc(驱动器内部加速度曲线)")
    ap.add_argument("--vlim", type=float, default=1.2)
    ap.add_argument("--speed-margin", type=float, default=config.SHAPER_SPEED_MARGIN)
    ap.add_argument("--move-deg", type=float, default=30.0)
    ap.add_argument("--move-time", type=float, default=0.45)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--hold", type=float, default=2.5, help="每步前后的静止观察时长")
    ap.add_argument("--abort-frac", type=float, default=0.85)
    args = ap.parse_args()
    args.joints = [j.strip() for j in args.joints.split(",") if j.strip()]
    for j in args.joints:
        if j not in config.ARM_JOINT_NAMES:
            ap.error(f"未知关节 {j}")
    cands = [float(x) for x in args.candidates.split(",")]
    jidx = [config.ARM_JOINT_NAMES.index(j) for j in args.joints]
    all_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]

    dev = RebotB601DMInterface(port=args.port, arm_vlim=args.vlim)
    dev.connect()
    time.sleep(0.3)
    baseline = read_params(dev, all_names)
    # 扫 ACC 时也要记原值，结束一并还原
    probe = dev._arm.arm._mm[all_names[0]]
    ACC_DEC_ORIG = (
        float(probe.get_register_f32(REG_ACC)),
        float(probe.get_register_f32(REG_DEC)),
    )
    print(f"当前 ACC/DEC = {ACC_DEC_ORIG[0]:.4f} / {ACC_DEC_ORIG[1]:.4f}")
    print("原始参数（将原样恢复）:")
    for n in all_names:
        p = baseline[n]
        print(f"  {n:<8} vel_kp={p[REG_VEL_KP]:.6f}")

    results = []
    aborted = False
    try:
        dev.enable(initial_vlim=0.05)
        time.sleep(0.3)
        q_home = dev.read_arm_positions().copy()
        g_home = dev.read_gripper_position().copy()
        print(f"\n使能后基准(deg): {np.degrees(q_home).round(2).tolist()}")

        pp_t, pp_o, tau_static, tau_mean = hold_and_measure(dev, q_home, g_home, 1.5)
        # 中止阈值直接用"电机峰值额定 × 比例"。
        # 不要用"静态基线 + 余量"：运动中本来就带动态力矩（实测 J3 达 8.35 N·m，
        # 占额定 31%），按基线加余量会误报中止。
        abort_lim = PEAK_TORQUE * args.abort_frac
        print(f"静置基线: 总峰峰 {np.round(pp_t, 3).tolist()} deg")
        print(f"          去趋势后(振荡) {np.round(pp_o, 3).tolist()} deg")
        print(f"          静置 |tau|max {np.round(tau_static, 2).tolist()}")
        print(f"力矩中止阈值: {np.round(abort_lim, 2).tolist()}\n")

        for c in cands:
            # 关键：**必须先失能**，模式切换（会写 yaml 参数）→ 覆盖候选值 → 再使能。
            # 在使能状态下写增益寄存器会让电机进入持续振荡（实测 11° 级），
            # 而且和写入的值无关——第一档写的 0.0125 和基线相同也照样振荡。
            dev.disable()
            time.sleep(0.3)
            if args.sweep == "acc":
                # 覆盖驱动器内部加减速曲线。此时电机已失能，写寄存器是安全的；
                # mode_pos_vel() 只写 25~28，不会覆盖 4/5。
                for n in args.joints:
                    dev._arm.arm._mm[n].write_register_f32(REG_ACC, float(c))
                    dev._arm.arm._mm[n].write_register_f32(REG_DEC, -float(c))
                time.sleep(0.05)
                dev.enable()
                got = [float(dev._arm.arm._mm[n].get_register_f32(REG_ACC)) for n in args.joints]
            else:
                dev.enable(vel_kp_override={n: c for n in args.joints})
                got = [float(dev._arm.arm._mm[n].get_register_f32(REG_VEL_KP)) for n in args.joints]
            time.sleep(0.3)
            print(f"=== {args.sweep} = {c} （重使能后读回 {np.round(got, 6).tolist()}） ===")
            wait_settle(dev, q_home, g_home)
            pp1t, pp1o, _, _ = hold_and_measure(dev, q_home, g_home, args.hold)
            m = run_motion(dev, q_home, g_home, args, jidx, abort_lim)
            settle_t, span = wait_settle(dev, q_home, g_home)
            pp2t, pp2o, _, _ = hold_and_measure(dev, q_home, g_home, args.hold)
            ppv = np.maximum(pp1t, pp2t)
            ppv_osc = np.maximum(pp1o, pp2o)
            print(f"  静止总峰峰(deg)   {np.round(ppv, 3).tolist()}")
            print(f"  静止振荡(去趋势)  {np.round(ppv_osc, 3).tolist()}   ← 看这个判断有没有振荡")
            print(f"  运动后停稳耗时    {settle_t:.1f}s" + ("" if span is not None else "  ⚠️ 超时未停稳"))
            print(f"  跟踪误差 RMS  {np.round(m['err_rms'], 2).tolist()}")
            print(f"  跟踪误差 P95  {np.round(m['err_p95'], 2).tolist()}")
            print(f"  峰值力矩      {np.round(m['tau_pk'], 2).tolist()}"
                  + ("   ⚠️ 已中止" if m["aborted"] else ""))
            results.append({"vel_kp": c, "pp": ppv, "pp_osc": ppv_osc, "m": m, "got": got})
            if m["aborted"]:
                aborted = True
                print("  -> 力矩超限，停止继续扫")
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        # 还原原始 vel_kp 并核对
        print("\n还原原始参数 ...")
        for n in all_names:
            try:
                dev._arm.arm._mm[n].write_register_f32(REG_VEL_KP, baseline[n][REG_VEL_KP])
            except Exception as e:  # noqa: BLE001
                print(f"  还原 {n} 失败: {e}")
            if args.sweep == "acc":
                # 扫 ACC 时也要把 4/5 还原（原值在 baseline 里没存，用当前读回值兜底）
                try:
                    dev._arm.arm._mm[n].write_register_f32(REG_ACC, ACC_DEC_ORIG[0])
                    dev._arm.arm._mm[n].write_register_f32(REG_DEC, ACC_DEC_ORIG[1])
                except Exception as e:  # noqa: BLE001
                    print(f"  还原 {n} 的 ACC/DEC 失败: {e}")
        time.sleep(0.2)
        after = read_params(dev, all_names)
        ok = all(abs(after[n][REG_VEL_KP] - baseline[n][REG_VEL_KP]) < 1e-9 for n in all_names)
        print("  核对:", "✅ 全部恢复" if ok else "❌ 有不一致！")
        for n in all_names:
            print(f"    {n:<8} {baseline[n][REG_VEL_KP]:.6f} -> {after[n][REG_VEL_KP]:.6f}")
        dev.disable()
        dev.close()

    if len(results) >= 1:
        OUT.mkdir(parents=True, exist_ok=True)
        fn = OUT / f"tune_vel_kp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        with open(fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["vel_kp", "joint", "static_pp_deg", "static_osc_deg",
                        "err_rms_deg", "err_p95_deg", "peak_tau_Nm"])
            for r in results:
                for i in range(6):
                    w.writerow([r["vel_kp"], config.ARM_JOINT_NAMES[i],
                                f"{r['pp'][i]:.4f}", f"{r['pp_osc'][i]:.4f}",
                                f"{r['m']['err_rms'][i]:.4f}",
                                f"{r['m']['err_p95'][i]:.4f}", f"{r['m']['tau_pk'][i]:.4f}"])
        print(f"\n已保存 {fn}")

        print(f"\n{'=' * 78}\n汇总：{' / '.join(args.joints)}\n{'=' * 78}")
        print(f"{'vel_kp':>9}{'误差RMS':>10}{'误差P95':>10}{'峰值力矩':>11}{'静止总峰峰':>12}{'静止振荡':>11}")
        for r in results:
            print(f"{r['vel_kp']:>9.4f}"
                  f"{max(r['m']['err_rms'][i] for i in jidx):>10.2f}"
                  f"{max(r['m']['err_p95'][i] for i in jidx):>10.2f}"
                  f"{max(r['m']['tau_pk'][i] for i in jidx):>11.2f}"
                  f"{max(r['pp'][i] for i in jidx):>12.3f}"
                  f"{max(r['pp_osc'][i] for i in jidx):>11.3f}")
        print("\n判读：跟踪误差应随 vel_kp 上升而下降；")
        print("      如果静止峰峰开始变大（>0.3°），说明增益过高开始振荡，那档不能用。")
    return 1 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
