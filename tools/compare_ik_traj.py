#!/usr/bin/env python3
"""对比两种运动方式在同一条路径上的动态冲击：

  A. move_to_ik    —— 直接给关节目标，由 POS_VEL 自行加减速（加速度不受控）
  B. move_to_traj  —— 先规划最小 jerk 笛卡尔轨迹，再跟踪（加速度受控）

两者都从中性位走到同一目标，采样全过程，比较：
  峰值速度 / 峰值加速度 / 力矩尖峰 / 力矩的高频能量占比

安全：沿用 yaml 的 vlim；每个动作后回中性位；结束回零失能。
"""

from __future__ import annotations

import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pinocchio as pin

REPO = Path("/home/fsh/zhaohao/rebotarm/reBotArm_control_py")
sys.path.insert(0, str(REPO))

from reBotArm_control_py.actuator import RebotArm  # noqa: E402
from reBotArm_control_py.controllers import RebotArmEndPose  # noqa: E402
from reBotArm_control_py.kinematics import (  # noqa: E402
    load_robot_model, get_end_effector_frame_id, pos_rot_to_se3, solve_ik, compute_fk,
)
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams  # noqa: E402

STRONG_IK = IKParams(max_iter=2000, damping=0.01)
NEUTRAL = (0.255, 0.0, 0.195)
TRAJ_DURATION = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
METHODS = (sys.argv[2],) if len(sys.argv) > 2 else ("ik", "traj")

TARGETS = [
    ("方位+90°",  (0.000, 0.255, 0.195)),
    ("方位135°",  (0.255 * math.cos(math.radians(135)),
                    0.255 * math.sin(math.radians(135)), 0.195)),
    ("前伸 r0.40", (0.400, 0.000, 0.080)),
]

OUT = Path("/home/fsh/zhaohao/rebotarm/logs")
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / f"ik_vs_traj_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"


def main() -> int:
    model = load_robot_model()
    data = model.createData()
    fid = get_end_effector_frame_id(model)
    rebotarm = RebotArm("rebotarm_dm.yaml")
    ctrl = RebotArmEndPose(rebotarm)
    ctrl._ik_solver_params = STRONG_IK
    ctrl._clik_params = STRONG_IK
    print(f"模式={rebotarm.arm_control_mode}  rate={rebotarm.rate}Hz  "
          f"轨迹时长 {TRAJ_DURATION}s")
    ctrl.start()
    time.sleep(1.0)

    fh = open(CSV, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(["target", "method", "t"] + [f"J{i+1}_pos" for i in range(7)]
               + [f"J{i+1}_vel" for i in range(7)] + [f"J{i+1}_tau" for i in range(7)])

    def sample(tgt, method, dur):
        t0 = time.time(); n = 0
        while time.time() - t0 < dur:
            p, v, tau = rebotarm.get_state()
            w.writerow([tgt, method, f"{time.time()-t0:.5f}"]
                       + [f"{x:.6f}" for x in p] + [f"{x:.6f}" for x in v]
                       + [f"{x:.6f}" for x in tau])
            n += 1
        fh.flush()
        return n

    def ik_to(tgt, method):
        q_now = rebotarm.get_positions()
        n = min(len(q_now), model.nq)
        q0 = np.zeros(model.nq); q0[:n] = q_now[:n]
        r1 = solve_ik(model, data, fid, pos_rot_to_se3(np.array(tgt), roll=0, pitch=0, yaw=0),
                      q0, STRONG_IK, controlled_joints=6, position_only=True)
        if not r1.success:
            return None
        qs = np.zeros(model.nq); qs[:6] = r1.q[:6]
        pos, rot, _ = compute_fk(model, qs)
        rpy = pin.rpy.matrixToRpy(rot)
        if method == "ik":
            ok = ctrl.move_to_ik(float(pos[0]), float(pos[1]), float(pos[2]),
                                 float(rpy[0]), float(rpy[1]), float(rpy[2]))
        else:
            ok = ctrl.move_to_traj(float(pos[0]), float(pos[1]), float(pos[2]),
                                   float(rpy[0]), float(rpy[1]), float(rpy[2]),
                                   duration=TRAJ_DURATION)
        return np.degrees(r1.q[:6]) if ok else None

    try:
        ik_to(NEUTRAL, METHODS[0]); time.sleep(2.0)
        for label, tgt in TARGETS:
            for method in METHODS:
                ik_to(NEUTRAL, METHODS[0]); time.sleep(1.5)
                deg = ik_to(tgt, method)
                if deg is None:
                    print(f"[跳过] {label} {method} 规划失败"); continue
                dur = TRAJ_DURATION + 2.0 if method == "traj" else 3.0
                n = sample(label, method, dur)
                print(f"[完成] {label:10s} {method:5s} 关节="
                      + "".join(f"{v:+6.1f}" for v in deg) + f"  采样{n}")
        ik_to(NEUTRAL, METHODS[0])
    finally:
        fh.close()
        ctrl.end()
        print("已回零并失能。")

    # ── 分析 ──────────────────────────────────────────────────────────
    rows = list(csv.reader(open(CSV)))
    rec = {}
    for r in rows[1:]:
        rec.setdefault((r[0], r[1]), []).append([float(x) for x in r[2:]])
    names = ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]

    print("\n" + "=" * 100)
    print("动态冲击对比（同一条路径）")
    print("=" * 100)
    print(f"{'目标':10s}{'方式':6s}{'关节':>5s}{'行程(°)':>9s}"
          f"{'峰值速度(°/s)':>15s}{'峰值加速度(°/s²)':>18s}{'力矩尖峰(N·m)':>15s}{'高频能量':>10s}")
    for label, _ in TARGETS:
        for method in METHODS:
            key = (label, method)
            if key not in rec:
                continue
            arr = np.array(rec[key]); t = arr[:, 0]; dt = float(np.mean(np.diff(t)))
            for j in range(7):
                p = np.degrees(arr[:, 1 + j])
                travel = p.max() - p.min()
                if travel < 5:
                    continue
                v = np.degrees(arr[:, 8 + j])
                a = np.gradient(v, dt)
                tau = arr[:, 15 + j]
                # 运动阶段 = 位置变化中心 60%
                lo, hi = p.min(), p.max()
                sel = (p > lo + 0.2 * travel) & (p < hi - 0.2 * travel)
                seg = tau[sel] - tau[sel].mean()
                hf = 0.0
                if len(seg) > 16:
                    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
                    fr = np.fft.rfftfreq(len(seg), dt)
                    tot = X[1:].sum()
                    if tot > 0:
                        hf = 100 * X[(fr >= 5) & (fr < 50)].sum() / tot
                print(f"{label:10s}{method:6s}{names[j]:>5s}{travel:>9.1f}"
                      f"{np.abs(v).max():>15.0f}{np.abs(a).max():>18.0f}"
                      f"{np.abs(tau).max():>15.2f}{hf:>9.1f}%")
    print("=" * 100)
    print(f"数据: {CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
