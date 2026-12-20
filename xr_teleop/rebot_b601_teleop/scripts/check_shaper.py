#!/usr/bin/env python3
"""离线验证关节参考整形器。不需要手柄，也不需要真机。

检查项：
  1. 逐关节满足 vmax / amax / jmax（不是拿全局峰值去比最小值）
  2. 阶跃（多种幅度/方向）超调在容差内、能收敛

超调容差不是一刀切：**出厂默认档**要求严格（0.05°，约 2 个编码器计数），
**压力档**放宽到 0.5°。原因：ω=13 时 vmax 一旦超过约 0.95，二阶参考发生器
本身就会带出固有超调（2026-10-06 离线+真机实测 0.118°）。压力档要看的是
"别失控、别发散"，不是"必须零超调"。
  3. 控制周期抖动 ±50% 时仍稳定（真机循环不可能精确 20 ms）
  4. 匀速拖动只有稳态滞后，不算误差
  5. 来回换向（操作者抖动）不振荡
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.reference_shaper import JointReferenceShaper  # noqa: E402

DT = 1.0 / config.DEFAULT_CONTROL_RATE_HZ


def simulate(target_fn, duration, vmax, p0=None, dt_jitter=0.0, seed=0):
    v, a, j = config.shaper_limits(vmax)
    shaper = JointReferenceShaper(v, a, j, omega=config.SHAPER_OMEGA)
    shaper.reset(np.zeros(6) if p0 is None else p0)

    rng = np.random.default_rng(seed)
    t, p, vel, acc, tgt, dts = [], [], [], [], [], []
    tk = 0.0
    while tk < duration:
        dt = DT * (1.0 + rng.uniform(-dt_jitter, dt_jitter))
        g = np.asarray(target_fn(tk), dtype=np.float64)
        y = shaper.step(g, dt)
        t.append(tk)
        dts.append(dt)
        p.append(y)
        vel.append(shaper.v.copy())
        acc.append(shaper.a.copy())
        tgt.append(g)
        tk += dt
    return {
        "t": np.array(t),
        "p": np.array(p),
        "v": np.array(vel),
        "a": np.array(acc),
        "tgt": np.array(tgt),
        "dt": np.array(dts),
        "vmax": v,
        "amax": a,
        "jmax": j,
    }


def check_limits(r, tol=1.01):
    # 注意：diff(a)[k] = a[k+1] - a[k]，对应的是第 k+1 步所用的 dt（不是第 k 步）
    dt = np.maximum(r["dt"][1:], 1e-4)
    jerk = np.diff(r["a"], axis=0) / dt[:, None]
    peak_v = np.max(np.abs(r["v"]), axis=0)
    peak_a = np.max(np.abs(r["a"]), axis=0)
    peak_j = np.max(np.abs(jerk), axis=0)
    bad = []
    for i in range(6):
        if peak_v[i] > r["vmax"][i] * tol:
            bad.append(f"J{i + 1} 速度 {peak_v[i]:.3f}>{r['vmax'][i]:.3f}")
        if peak_a[i] > r["amax"][i] * tol:
            bad.append(f"J{i + 1} 加速度 {peak_a[i]:.3f}>{r['amax'][i]:.3f}")
        if peak_j[i] > r["jmax"][i] * 1.10:
            bad.append(f"J{i + 1} jerk {peak_j[i]:.1f}>{r['jmax'][i]:.1f}")
    return bad, peak_v, peak_a, peak_j


def overshoot(r, final):
    s = np.sign(np.asarray(final) - r["p"][0])
    return float(np.max((r["p"] - np.asarray(final)) * s)) * 180 / np.pi


def residual(r, final):
    return float(np.max(np.abs(np.asarray(final) - r["p"][-1]))) * 180 / np.pi


def settle_time(r, final, tol_deg=0.02):
    final = np.asarray(final)
    for k in range(len(r["t"])):
        if np.all(np.abs(r["p"][k:] - final) < np.radians(tol_deg)):
            return r["t"][k]
    return None


def main() -> int:
    all_ok = True
    cases = [
        (config.DEFAULT_SHAPER_VMAX, 0.05, "出厂默认"),
        (1.0, 0.5, "压力档（高于出厂默认）"),
        (0.3, 0.05, "慢速档"),
    ]
    for vmax, over_tol, tag in cases:
        v, a, j = config.shaper_limits(vmax)
        print(f"\n{'=' * 72}")
        print(f"[{tag}] vmax = {vmax} rad/s    ω = {config.SHAPER_OMEGA} rad/s"
              f"    超调容差 {over_tol}°")
        print(f"  上限 vmax={np.round(v, 2).tolist()}")
        print(f"       amax={np.round(a, 1).tolist()}  jmax={np.round(j, 0).tolist()}")
        print("=" * 72)

        steps = {
            "40°（最恶劣）": np.radians([40.0, -35.0, -25.0, 20.0, 12.0, 15.0]),
            "5°（小位移）": np.radians([5.0, -4.0, -3.0, 2.0, 1.0, 1.5]),
            "90°（大位移）": np.radians([90.0, -60.0, -55.0, 40.0, 30.0, 45.0]),
            "反向 40°": np.radians([-40.0, -50.0, -60.0, -30.0, -12.0, -15.0]),
        }
        for label, tgt in steps.items():
            # 时长要够走完全程：|最大目标| / vmax + 稳定余量
            dur = max(4.0, float(np.max(np.abs(tgt))) / vmax + 3.0)
            r = simulate(lambda t, s=tgt: s, dur, vmax)
            bad, pv, pa, pj = check_limits(r)
            over, resid = overshoot(r, tgt), residual(r, tgt)
            st = settle_time(r, tgt)
            print(f"\n[{label}]")
            print(f"  峰值 速度 {np.round(pv, 3).tolist()}")
            print(f"       加速度 {np.round(pa, 2).tolist()}   jerk {np.round(pj, 0).tolist()}")
            print(f"  超调 {over:.5f}°   残差 {resid:.6f}°   "
                  + (f"稳定 {st:.2f}s" if st is not None else "稳定 —— 未收敛"))
            if over > over_tol:
                bad.append(f"超调 {over:.3f}°")
            if resid > 0.01:
                bad.append(f"残差 {resid:.4f}°")
            print("  ✅ 通过" if not bad else "  ❌ " + "；".join(bad))
            all_ok &= not bad

        tgt = steps["40°（最恶劣）"]
        r = simulate(lambda t: tgt, 6.0, vmax, dt_jitter=0.5, seed=7)
        bad, pv, pa, pj = check_limits(r)
        over, resid = overshoot(r, tgt), residual(r, tgt)
        print("\n[40° + 控制周期抖动 ±50%]")
        print(f"  峰值 速度 {np.round(pv, 3).tolist()}")
        print(f"       加速度 {np.round(pa, 2).tolist()}   jerk {np.round(pj, 0).tolist()}")
        print(f"  超调 {over:.5f}°   残差 {resid:.6f}°")
        if over > 0.05:
            bad.append(f"超调 {over:.3f}°")
        if resid > 0.05:
            bad.append(f"残差 {resid:.4f}°")
        print("  ✅ 通过" if not bad else "  ❌ " + "；".join(bad))
        all_ok &= not bad

        vel_cmd = 0.8 * vmax
        r = simulate(lambda t: np.full(6, -vel_cmd * t), 4.0, vmax)
        bad, pv, pa, pj = check_limits(r)
        lag = residual(r, np.full(6, -vel_cmd * r["t"][-1]))
        print(f"\n[匀速拖动 {vel_cmd:.2f} rad/s]")
        print(f"  稳态滞后 {lag:.3f}°  （软弹簧手感，正常滞后，不算误差）")
        print("  ✅ 通过" if not bad else "  ❌ " + "；".join(bad))
        all_ok &= not bad

        def zigzag(t):
            return np.full(6, 0.5 * np.sin(2 * np.pi * 0.5 * t))

        r = simulate(zigzag, 4.0, vmax)
        bad, pv, pa, pj = check_limits(r)
        err = float(np.max(np.abs(r["tgt"] - r["p"]))) * 180 / np.pi
        print("\n[0.5 Hz 来回换向]")
        print(f"  最大跟踪误差 {err:.3f}°（饱和跟随时有滞后）")
        print("  ✅ 通过" if not bad else "  ❌ " + "；".join(bad))
        all_ok &= not bad

    print(f"\n{'=' * 72}")
    print("总结果:", "全部通过 ✅" if all_ok else "存在不通过项 ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--velocity-guard', action='store_true', help='Test the opt-in velocity-boundary candidate.')
    if parser.parse_args().velocity_guard:
        from rebot_b601_teleop.velocity_guard_shaper import VelocityGuardShaper
        JointReferenceShaper = VelocityGuardShaper
    raise SystemExit(main())
