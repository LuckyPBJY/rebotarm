#!/usr/bin/env python3
"""测量"运动过程中"的动态响应（超调 / 振铃 / 稳定时间）。

与 scan_oscillation_poses.py 的区别：本脚本**不等运动结束**，从下达指令的
那一刻起就持续高频采样，因此能捕捉到执行过程中的振动 —— 这正是稳态测试
看不到的部分。

安全：沿用 yaml 的速度上限；每个动作前后都回到中性位；结束回零失能。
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

LIMITS_DEG = {"joint1": (-160.4, 160.4), "joint2": (-179.9, 0.0), "joint3": (-179.9, 0.0),
              "joint4": (-107.1, 90.0), "joint5": (-90.0, 90.0), "joint6": (-179.9, 179.9)}
JN = list(LIMITS_DEG)

MOVES = [
    ("中等 横向 5cm",      (0.255, 0.05, 0.195)),
    ("中等 前伸 8cm",      (0.335, 0.0, 0.195)),
    ("大幅 前伸 11cm",     (0.365, 0.0, 0.195)),
    ("大幅 方位+90°",      (0.0, 0.255, 0.195)),
    ("大幅 方位135°",      (0.255 * math.cos(math.radians(135)),
                            0.255 * math.sin(math.radians(135)), 0.195)),
    ("大幅 下压 r0.40",    (0.400, 0.0, 0.080)),
]

SAMPLE_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
OUT = Path("/home/fsh/zhaohao/rebotarm/logs")
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / f"transient_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"


def main() -> int:
    model = load_robot_model()
    data = model.createData()
    fid = get_end_effector_frame_id(model)
    rebotarm = RebotArm("rebotarm_dm.yaml")
    ctrl = RebotArmEndPose(rebotarm)
    ctrl._ik_solver_params = STRONG_IK
    ctrl._clik_params = STRONG_IK
    print(f"模式={rebotarm.arm_control_mode}  rate={rebotarm.rate}Hz  "
          f"每次动作采样 {SAMPLE_S:.1f}s（含运动过程）")
    ctrl.start()
    time.sleep(1.0)

    fh = open(CSV, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(["move", "phase", "t"] + [f"J{i+1}_pos" for i in range(7)]
               + [f"J{i+1}_vel" for i in range(7)] + [f"J{i+1}_tau" for i in range(7)])

    def sample(label, phase, dur):
        t0 = time.time()
        n = 0
        while time.time() - t0 < dur:
            p, v, tau = rebotarm.get_state()
            w.writerow([label, phase, f"{time.time()-t0:.5f}"]
                       + [f"{x:.6f}" for x in p] + [f"{x:.6f}" for x in v] + [f"{x:.6f}" for x in tau])
            n += 1
        return n

    def plan(tgt):
        q_now = rebotarm.get_positions()
        q0 = np.zeros(model.nq); q0[:min(len(q_now), model.nq)] = q_now[:model.nq]
        r1 = solve_ik(model, data, fid, pos_rot_to_se3(np.array(tgt), roll=0, pitch=0, yaw=0),
                      q0, STRONG_IK, controlled_joints=6, position_only=True)
        if not r1.success:
            return None, f"仅位置IK失败 {r1.error:.1e}"
        qs = np.zeros(model.nq); qs[:6] = r1.q[:6]
        pos, rot, _ = compute_fk(model, qs)
        rpy = pin.rpy.matrixToRpy(rot)
        deg = np.degrees(r1.q[:6])
        bad = [JN[i] for i in range(6) if not (LIMITS_DEG[JN[i]][0] <= deg[i] <= LIMITS_DEG[JN[i]][1])]
        if bad:
            return None, f"关节超限 {bad}"
        ok = ctrl.move_to_ik(x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
                             roll=float(rpy[0]), pitch=float(rpy[1]), yaw=float(rpy[2]))
        return (deg, None) if ok else (None, "控制器IK失败")

    try:
        # 先到中性位并稳定
        plan(NEUTRAL); time.sleep(2.0)
        for label, tgt in MOVES:
            deg, why = plan(tgt)
            if deg is None:
                print(f"[跳过] {label:18s} {why}")
                continue
            n1 = sample(label, "move", SAMPLE_S)     # 运动全过程
            fh.flush()
            plan(NEUTRAL)
            n2 = sample(label, "back", min(2.0, SAMPLE_S))
            fh.flush()
            time.sleep(0.5)
            print(f"[完成] {label:18s} 目标关节=" + "".join(f"{v:+6.1f}" for v in deg)
                  + f"  采样 {n1}+{n2} 组")
    finally:
        fh.close()
        ctrl.end()
        print("已回零并失能。")

    # ── 分析 ───────────────────────────────────────────────────────────
    rows = list(csv.reader(open(CSV)))
    rec = {}
    for r in rows[1:]:
        rec.setdefault((r[0], r[1]), []).append([float(x) for x in r[2:]])
    names = ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
    print("\n" + "=" * 104)
    print("运动瞬态分析（phase=move 段，含加速/减速全过程）")
    print("=" * 104)
    print(f"{'动作':18s}{'关节':>5s}{'运动幅度(°)':>12s}{'超调(°)':>10s}"
          f"{'振铃峰峰(°)':>13s}{'振铃主频(Hz)':>13s}{'稳定时间(s)':>12s}")
    for label, _ in MOVES:
        if (label, "move") not in rec:
            continue
        arr = np.array(rec[(label, "move")])
        t = arr[:, 0]
        dt = float(np.mean(np.diff(t)))
        for j in range(7):
            p = np.degrees(arr[:, 1 + j])
            if p.max() - p.min() < 0.05:
                continue
            final = np.median(p[int(len(p) * 0.9):])
            start = p[0]
            travel = final - start
            if abs(travel) < 0.3:
                continue
            # 首次到达最终值 90% 的时刻
            idx = np.where((p - start) * np.sign(travel) >= abs(travel) * 0.9)[0]
            k = idx[0] if len(idx) else len(p) // 2
            tail = p[k:]
            overshoot = (tail.max() - final) if travel > 0 else (final - tail.min())
            # 到达后 0.6s 内的振铃
            seg = p[k:k + max(3, int(0.6 / dt))]
            ringing = seg.max() - seg.min()
            x = seg - seg.mean()
            f0 = 0.0
            if len(x) > 8:
                X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                fr = np.fft.rfftfreq(len(x), dt)
                f0 = float(fr[int(np.argmax(X[1:]) + 1)])
            band = 0.05 * abs(travel) + 0.05
            outside = np.where(np.abs(p - final) > band)[0]
            settle = t[outside[-1]] - t[0] if len(outside) else 0.0
            print(f"{label:18s}{names[j]:>5s}{abs(travel):>12.2f}{overshoot:>10.2f}"
                  f"{ringing:>13.3f}{f0:>13.1f}{settle:>12.2f}")
    print("=" * 104)
    print(f"数据: {CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
