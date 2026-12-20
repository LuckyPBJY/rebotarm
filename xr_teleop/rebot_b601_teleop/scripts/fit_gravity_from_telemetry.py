#!/usr/bin/env python3
"""**离线**从遥测数据拟合重力+摩擦前馈模型（不接机械臂）。

为什么值得做
------------
现在控制器里**没有重力前馈**，重力载荷全靠积分项在线学（`joint_controller.py` 开头
解释了原因：URDF 的质量参数和实测对不上）。代价在 2026-10-07 的遥测里看得很清楚：

    J2 有符号误差 均值 -0.18°、P5 -6.87°、P95 +8.38°     ← 均值对，但摆幅 ±8°
    力矩构成：实测 +2.15 N·m   积分项 +2.30   kp*e 只有 -0.10
    corr(误差, 实测力矩) = +0.92                          ← 误差跟着负载走

也就是重力是积分项扛着，而积分**滞后**于姿态变化 → 一有运动误差就摆起来。

做法
----
把实测力矩拆成"重力 + 摩擦"并**联合最小二乘**：

    tau_meas[j] = Y_j(q)·φ  +  fc_j·sign(v_j)  +  fv_j·v_j
                  └ 重力 ┘     └── 摩擦（每关节两个标量）──┘

φ 是所有连杆的 [质量, 一阶矩] 共 4*(njoints-1) 个参数，被 6 个关节**共享**；
fc/fv 每关节各一组。这样做的关键好处：摩擦项能靠"运动样本"辨出来，不必只用静止姿态
（当初秩亏就是因为只有静止样本，sign(v)=0 没有信息）。

验证：按时间分块留出 20% 做交叉验证，报每关节残差 RMS —— 这才是模型能不能用的判据。

用法::

    python scripts/fit_gravity_from_telemetry.py /tmp/arm_telemetry_proc.csv
    python scripts/fit_gravity_from_telemetry.py /tmp/a.csv --vmax 0.5 --accmax 3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.gravity_model import REGRESSOR_VERSION


def _load_regressor():
    """Load only the mathematical model; no hardware interface imports."""
    import pinocchio as pin
    from rebot_b601_teleop.gravity_model import gravity_regressor

    model = pin.buildModelFromUrdf(config.DEFAULT_URDF_PATH)
    data = model.createData()

    def reg(model, q):
        return gravity_regressor(model, data, q)

    return reg, model


def read_telemetry(path: str) -> dict:
    lines = [l for l in open(path) if not l.startswith("#")]
    rd = list(csv.reader(lines))
    hdr = [h.strip() for h in rd[0]]
    d = np.array([r[:len(hdr)] for r in rd[1:] if r], dtype=float)
    ix = {n: k for k, n in enumerate(hdr)}
    return {
        "qm": d[:, [ix[f"qm{i}"] for i in range(1, 7)]],
        "vm": d[:, [ix[f"qvel{i}"] for i in range(1, 7)]],
        "tau": d[:, [ix[f"taum{i}"] for i in range(1, 7)]],
        "vcmd": d[:, [ix[f"vcmd{i}"] for i in range(1, 7)]],
        "following": d[:, ix["following"]] > 0.5,
        "time_s": d[:, ix["t_mono_ns"]] / 1e9,
        "returning": d[:, ix["returning"]] > 0.5 if "returning" in ix else np.zeros(len(d), bool),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("telemetry", help="逐拍遥测 CSV（50 Hz）")
    ap.add_argument("--vmax", type=float, default=0.6, help="只用 |v| < vmax 的样本（避开惯量项）")
    ap.add_argument("--accmax", type=float, default=4.0, help="|dv/dt| < accmax rad/s²")
    ap.add_argument("--holdout", type=float, default=0.2, help="按时间块留出的比例")
    ap.add_argument("--fix-mass", action="store_true",
                    help="固定连杆质量为 URDF 值，只辨识质心（m·c）。"
                         "好处：结果能**精确烘焙**回一个 pinocchio 模型（质量必须为正），"
                         "前馈才能每拍只花一次 rnea。质量自由时某些连杆会被辨识成负质量。")
    ap.add_argument("--output", type=Path,
                    default=Path(__file__).resolve().parents[1] / "logs/gravity_ff_fit_v2_candidate.json",
                    help="Candidate output; never overwrites the active legacy fit by default")
    args = ap.parse_args()
    if not 0 < args.holdout < 1:
        ap.error("holdout must lie between 0 and 1")

    reg, model = _load_regressor()
    d = read_telemetry(args.telemetry)
    q, v, tau, vcmd, fol = d["qm"], d["vm"], d["tau"], d["vcmd"], d["following"]
    dt = np.diff(d["time_s"])
    if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        raise ValueError("Telemetry timestamps must strictly increase")
    acc = np.vstack([np.zeros((1, 6)), np.diff(v, axis=0) / dt[:, None]])
    keep = fol & ~d["returning"] & (np.abs(v).max(axis=1) < args.vmax) & (np.abs(acc).max(axis=1) < args.accmax)
    print(f"总拍数 {len(q)}，采用 {keep.sum()} 拍（跟随中且 |v|<{args.vmax}、|a|<{args.accmax}）")
    q, v, tau = q[keep], v[keep], tau[keep]

    if len(q) < 20:
        raise ValueError("Too few usable motion samples to fit and hold out")

    # 设计矩阵：6 关节方程堆叠；φ 共享，fc/fv 每关节 2 个
    Ys = np.array([reg(model, np.r_[qq, 0.0, 0.0]) for qq in q])   # (N,6,P)
    N, nj, P = Ys.shape
    A = np.zeros((N * nj, P + 2 * nj))
    # (N*nj,)：**必须按样本交错**（每样本占 nj 行），与 A 的行布局一致。
    # 写成 tau.T.reshape(-1)（按关节分块）会让回归去拿"别的关节"的力矩拟合——2026-10-07 踩过。
    b = tau.reshape(-1)
    for j in range(nj):
        A[j::nj, :P] = Ys[:, j, :]
        A[j::nj, P + 2 * j] = np.sign(v[:, j])
        A[j::nj, P + 2 * j + 1] = v[:, j]

    # 按时间块做交叉验证（避免相邻样本泄漏）
    n_blocks = 10
    blocks = np.array_split(np.arange(N), n_blocks)
    n_hold = max(1, int(n_blocks * args.holdout))
    hold_idx = np.concatenate(blocks[-n_hold:])
    train_idx = np.concatenate(blocks[:-n_hold])
    def rows_of(idx):
        """样本号 -> 方程行号。A 的行是**按样本交错**排的（第 n 个样本占 nj 行），
        所以这里必须同样交错展开——2026-10-07 这里写反过一次，
        导致留出集残差算出来是乱序的（力矩 RMS 只有 0.1 N·m，与实测 3.6 对不上）。"""
        idx = np.asarray(idx)
        return (idx[:, None] * nj + np.arange(nj)).reshape(-1)
    tr, ho = rows_of(train_idx), rows_of(hold_idx)
    phi, *_ = np.linalg.lstsq(A[tr], b[tr], rcond=None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.fix_mass:
        # 把"质量"那一列固定成 URDF 值，只留 m·c 三列重新解一次
        A2 = np.zeros((N * nj, 3 * (model.njoints - 1) + 2 * nj))
        col = 0
        for jj in range(model.njoints - 1):
            for k in range(3):  # m·cx, m·cy, m·cz
                A2[:, col] = Ys[:, :, 4 * jj + 1 + k].reshape(-1)
                col += 1
        for j in range(nj):
            A2[j::nj, col] = np.sign(v[:, j])
            A2[j::nj, col + 1] = v[:, j]
            col += 2
        fixed = np.zeros(N * nj)
        for j in range(1, model.njoints):
            m_urdf = float(model.inertias[j].mass)
            fixed += m_urdf * Ys[:, :, 4 * (j - 1)].reshape(-1)
        phi2, *_ = np.linalg.lstsq(A2[tr], (b - fixed)[tr], rcond=None)
        r_ho2 = A2[ho] @ phi2 + fixed[ho] - b[ho]
        print("\n【固定质量版】留出残差 RMS（这是能烘焙的那版）:")
        for j in range(nj):
            print(f"  J{j+1}  {np.sqrt(np.mean(r_ho2[j::nj]**2)):6.3f} N·m")
        import json as _json

        _json.dump({"mode": "fix_mass",
                    "mass": [float(model.inertias[j].mass) for j in range(model.njoints)],
                    "first_moment": phi2[:3 * (model.njoints - 1)].reshape(-1, 3).tolist(),
                    "com": (phi2[:3 * (model.njoints - 1)].reshape(-1, 3) /
                            np.array([model.inertias[j].mass for j in range(1, model.njoints)])[:, None]).tolist(),
                    "regressor_version": REGRESSOR_VERSION,
                    "fc": phi2[-2 * nj::2].tolist(), "fv": phi2[-2 * nj + 1::2].tolist(),
                    "source": args.telemetry, "n_samples": int(keep.sum())},
                   open(args.output.with_name(args.output.stem + "_fixed_mass.json"), "w"),
                   ensure_ascii=False)
        print("已保存候选固定质量模型（com 单位为米，first_moment 单位为 kg·m）")

    print("\n每关节残差 RMS（训练 / 留出，N·m）与当前实测力矩 RMS 对比：")
    print("  关节   训练残差   留出残差   实测力矩RMS   解释度R²")
    resid_hold = A[ho] @ phi - b[ho]
    for j in range(nj):
        r_tr = (A[tr][j::nj] @ phi - b[tr][j::nj])
        r_ho = resid_hold[j::nj]
        tot = b[ho][j::nj] - b[ho][j::nj].mean()
        r2 = 1 - np.sum(r_ho ** 2) / max(np.sum(tot ** 2), 1e-9)
        print(f"  J{j+1}   {np.sqrt(np.mean(r_tr**2)):8.3f}   {np.sqrt(np.mean(r_ho**2)):8.3f}"
              f"   {np.sqrt(np.mean(b[ho][j::nj]**2)):10.3f}   {r2:8.3f}")

    # 与"完全没有前馈"（现状态）对比：现状态靠积分项扛，离线无法直接比较，
    # 但可以看模型能解释多少实测力矩 -> 残差小就意味着积分项不必再扛这些
    fc = phi[P::2]
    fv = phi[P + 1::2]
    print("\n辨识出的摩擦参数（N·m / N·m·s/rad）:")
    print("  fc:", np.round(fc, 3))
    print("  fv:", np.round(fv, 3))

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    out.write_text(json.dumps({"regressor_version": REGRESSOR_VERSION,
                               "urdf_sha256": hashlib.sha256(Path(config.DEFAULT_URDF_PATH).read_bytes()).hexdigest(),
                               "holdout_rms_nm": np.sqrt(np.mean(resid_hold.reshape(-1, nj)**2, axis=0)).tolist(),
                               "validated_for_hardware": False,
                               "phi": phi[:P].tolist(), "fc": fc.tolist(), "fv": fv.tolist(),
                               "vmax": args.vmax, "accmax": args.accmax,
                               "n_samples": int(keep.sum()), "source": args.telemetry}))
    print(f"\n已保存 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
