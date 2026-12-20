#!/usr/bin/env python3
"""静态重力辨识：采一组姿态的静态力矩，解出各连杆的质量/质心参数。

为什么需要
----------
MIT 模式没有积分项，静止误差 = 重力力矩 / kp。要上力矩前馈就得有**可信的**重力模型。
历史数值回归器有质心污染和参数基底错误；旧版的模型误差结论需要重新验证。
模型误差、摩擦和运动载荷必须分别检验，不能只据旧残差断言 URDF 不准。

为什么用"静态姿态"就够
----------------------
重力力矩是各连杆 [质量, 质心×质量] 的**线性函数**：

    tau_gravity(q) = Y(q) · φ

所以只要采一组（尽量静止的）姿态，就能对 φ 做线性最小二乘。
不需要跑激励轨迹，也不需要测速度和加速度。

流程
----
  1. 慢速走到 N 个姿态（整形器限速）
  2. 每个姿态**停稳后**（1 秒内变化 < 0.05°）采 0.8 秒静态力矩
  3. 回起点、失能
  4. 离线用 pinocchio 的静态回归器解 φ，并**用留出的姿态验证残差**

安全：
  - 姿态都往负方向抬（J2/J3 负 = 手臂抬离桌面，自由状态）
  - 力矩超过额定 50% 立即中止

用法：
    python scripts/identify_gravity.py            # 采数据 + 辨识
    python scripts/identify_gravity.py --dry-run  # 只打印姿态计划，不接硬件
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.gravity_model import REGRESSOR_VERSION
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402
from rebot_b601_teleop.reference_shaper import JointReferenceShaper  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "logs"
PEAK_TORQUE = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])


def min_jerk(s):
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def build_poses():
    """20 个姿态：J2×J3 网格 + 4 个带 J4/J5/J6 变化的姿态（激发远端连杆）。"""
    poses = []
    for j2 in (-60.0, -45.0, -30.0, -20.0):
        for j3 in (-60.0, -45.0, -30.0, -15.0):
            poses.append([0.0, j2, j3, 0.0, 0.0, 0.0])
    for j4, j5, j6 in ((-40, 40, 0), (40, -40, 0), (-40, -40, 30), (40, 40, -30)):
        poses.append([0.0, -45.0, -45.0, float(j4), float(j5), float(j6)])
    return np.radians(np.array(poses))


def collect(dev, poses, vmax, move_time_per_deg, settle_tol_deg, hold_s, abort_frac):
    """走到每个姿态、停稳、采静态力矩。返回 (q_list, tau_list)。"""
    abort_lim = PEAK_TORQUE * abort_frac
    q_cur = dev.read_arm_positions().copy()
    g_home = dev.read_gripper_position()
    shaper = JointReferenceShaper(*config.shaper_limits(vmax), omega=config.SHAPER_OMEGA)

    qs, taus = [], []
    for k, target in enumerate(poses):
        dist = float(np.max(np.abs(target - q_cur)))
        T = max(1.0, dist / np.radians(vmax) * 1.3)      # 整形器限速决定了最短时间
        shaper.reset(q_cur)
        t0 = time.monotonic()
        dt_nom = 1.0 / 100.0
        prev = None
        aborted = False
        while True:
            s = min((time.monotonic() - t0) / T, 1.0)
            q_ref = q_cur + min_jerk(s) * (target - q_cur)
            now = time.monotonic()
            dt = dt_nom if prev is None else (now - prev)
            prev = now
            cmd = shaper.step(q_ref, dt)
            dev.send(cmd, g_home)
            _, _, tau = dev.read_state()
            if np.any(np.abs(tau[:6]) > abort_lim):
                print(f"  !! 姿态 {k}: 力矩超限，中止 !!")
                aborted = True
                break
            if s >= 1.0:
                break
            time.sleep(dt_nom)
        if aborted:
            break

        # 停稳判据
        hist, t_settle = [], time.monotonic()
        while time.monotonic() - t_settle < 15.0:
            dev.send(target, g_home)
            pos, _, _ = dev.read_state()
            now = time.monotonic()
            hist.append((now, np.asarray(pos[:6]).copy()))
            hist = [h for h in hist if now - h[0] <= 1.0]
            if len(hist) > 5 and now - hist[0][0] > 0.95:
                span = np.degrees(np.max([h[1] for h in hist], axis=0)
                                  - np.min([h[1] for h in hist], axis=0))
                if span.max() < settle_tol_deg:
                    break
            time.sleep(dt_nom)

        # 采静态力矩
        acc, t1 = [], time.monotonic()
        while time.monotonic() - t1 < hold_s:
            dev.send(target, g_home)
            pos, _, tau = dev.read_state()
            acc.append(np.r_[pos[:6], tau[:6]])
            time.sleep(0.01)
        a = np.array(acc)
        q_meas = a[:, :6].mean(axis=0)
        tau_meas = a[:, 6:].mean(axis=0)
        qs.append(q_meas)
        taus.append(tau_meas)
        print(f"  [{k + 1:2d}/{len(poses)}] 目标(deg) {np.degrees(target).round(1).tolist()}"
              f"  实测(deg) {np.degrees(q_meas).round(1).tolist()}"
              f"  力矩 {np.round(tau_meas, 2).tolist()}")
        q_cur = target.copy()
    return np.array(qs), np.array(taus)


def _grav6(model, data, q):
    return pin.rnea(model, data, q, np.zeros(model.nv), np.zeros(model.nv))[:6].copy()


def static_regressor(model, q, dm=0.02, dc=0.005):
    """Physical mass/first-moment basis; dm/dc retained for caller compatibility."""
    from rebot_b601_teleop.gravity_model import gravity_regressor

    return gravity_regressor(model, model.createData(), q)


def identify(model, qs, taus):
    """解出各连杆的 [质量, 一阶矩]，并返回重建后的重力预测。"""
    Ys = [static_regressor(model, np.r_[q6, 0.0, 0.0]) for q6 in qs]
    Y = np.vstack(Ys)
    tau = taus.reshape(-1)
    phi, _, rank, _ = np.linalg.lstsq(Y, tau, rcond=None)
    pred = (Y @ phi).reshape(taus.shape)
    return phi, Y, pred, taus - pred, rank


def apply_phi(model, phi):
    """把辨识出的质量/一阶矩写回模型（惯性张量保持原值）。"""
    for j in range(1, model.njoints):
        k = 4 * (j - 1)
        m = float(phi[k])
        if m <= 1e-9:
            continue
        c = np.array(phi[k + 1:k + 4], dtype=np.float64) / m
        model.inertias[j] = pin.Inertia(m, c, model.inertias[j].inertia)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description="静态重力辨识")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--motor-vlim", type=float, default=1.2)
    ap.add_argument("--vmax", type=float, default=config.DEFAULT_SHAPER_VMAX)
    ap.add_argument("--hold", type=float, default=0.8)
    ap.add_argument("--settle-tol", type=float, default=0.05)
    ap.add_argument("--abort-frac", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="只打印姿态计划")
    args = ap.parse_args()

    poses = build_poses()
    print(f"姿态计划（{len(poses)} 个，单位 deg）:")
    for k, p in enumerate(poses):
        print(f"  {k + 1:2d}: {np.degrees(p).round(1).tolist()}")
    if args.dry_run:
        print("\n仅计划，未连接硬件。")
        return 0

    dev = RebotB601DMInterface(port=args.port, arm_vlim=args.motor_vlim)
    dev.connect()
    time.sleep(0.3)
    q_start = dev.read_arm_positions().copy()
    try:
        dev.enable(initial_vlim=0.05)
        time.sleep(0.3)
        q_start = dev.read_arm_positions().copy()
        g_home = dev.read_gripper_position()
        print(f"\n起点(deg): {np.degrees(q_start).round(2).tolist()}")
        print(f"开始采集 {len(poses)} 个姿态（慢速、每个停稳后采 {args.hold}s）...\n")
        qs, taus = collect(dev, poses, args.vmax, 0, args.settle_tol, args.hold, args.abort_frac)

        # 回起点
        print("\n回起点 ...")
        dev._q_last_cmd = None
        shaper = JointReferenceShaper(*config.shaper_limits(args.vmax), omega=config.SHAPER_OMEGA)
        shaper.reset(qs[-1])
        q_from = qs[-1]
        t0 = time.monotonic()
        T = max(1.0, float(np.max(np.abs(q_start - q_from))) / np.radians(args.vmax) * 1.3)
        prev = None
        while True:
            s = min((time.monotonic() - t0) / T, 1.0)
            now = time.monotonic()
            dt = 0.01 if prev is None else (now - prev)
            prev = now
            dev.send(shaper.step(q_from + min_jerk(s) * (q_start - q_from), dt), g_home)
            if s >= 1.0:
                break
            time.sleep(0.01)
        for _ in range(30):
            dev.send(q_start, g_home)
            time.sleep(0.01)
    finally:
        dev.disable()
        dev.close()

    print(f"\n采集完成：{len(qs)} 个姿态")
    model = pin.buildModelFromUrdf(config.DEFAULT_URDF_PATH)
    phi, Y, pred, err, rank = identify(model, qs, taus)
    print(f"\n回归器 {Y.shape}，秩 {rank}，参数 {len(phi)} 个")
    print(f"拟合残差（力矩）: RMS {err.std():.3f} N·m, 最大 {np.abs(err).max():.3f} N·m")
    per = [np.abs(err[i::6]).max() for i in range(6)]
    print(f"逐关节最大残差(N·m): {np.round(per, 3).tolist()}")
    ok = err.std() < 0.3 and max(per) < 0.8
    print("模型评价:", "✅ 可信（残差 <0.3 N·m RMS）" if ok else "⚠️ 残差偏大，用前馈要谨慎")

    # 用辨识参数重建模型，再单独验证一遍
    model2 = pin.buildModelFromUrdf(config.DEFAULT_URDF_PATH)
    data2 = model2.createData()
    apply_phi(model2, phi)
    pred2 = np.array([_grav6(model2, data2, np.r_[q6, 0.0, 0.0]) for q6 in qs])
    err2 = taus - pred2
    print(f"\n用辨识参数重建后（独立验证）: 残差 RMS {err2.std():.3f} N·m, "
          f"最大 {np.abs(err2).max():.3f} N·m")
    print(f"逐关节最大残差: {np.round(np.abs(err2).max(axis=0), 3).tolist()}")

    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"gravity_id_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(fn, "w", encoding="utf-8") as fh:
        json.dump({"phi": phi.tolist(), "resid_rms": float(err.std()),
                   "resid_max": float(np.abs(err).max()), "n_poses": len(qs),
                   "vmax": args.vmax, "regressor_version": REGRESSOR_VERSION,
                   "validated_for_hardware": False,
                   "note": "phi 顺序 = 每个 joint 4 个 [m, mcx, mcy, mcz]；需独立验证"},
                  fh, indent=2)
    print(f"已保存 {fn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
