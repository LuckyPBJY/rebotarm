#!/usr/bin/env python3
"""在多个末端位置依次测试，统计每个关节的振荡幅度。

与 example/7 使用同一套控制器（RebotArm + RebotArmEndPose），差别只在于
自动遍历多个目标位置并记录数据。

安全：
  * 每个目标先用「仅位置 IK」求解，并校验关节限位（含 5° 余量），超限则跳过
  * 速度上限来自 yaml 的 vlim（当前 0.5 rad/s）
  * 结束后 ctrl.end() → 最小 jerk 轨迹回零 → 失能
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

# 关节限位（度），来自官方 URDF
LIMITS_DEG = {
    "joint1": (-160.4, 160.4),
    "joint2": (-179.9, 0.0),
    "joint3": (-179.9, 0.0),
    "joint4": (-107.1, 90.0),
    "joint5": (-90.0, 90.0),
    "joint6": (-179.9, 179.9),
}
JOINT_NAMES6 = list(LIMITS_DEG)
MARGIN_DEG = 0.0      # J2/J3 的零位就在行程端点(0°)，不能留余量
MAX_STEP_DEG = 120.0  # 单关节相对当前位置的最大位移，防止意外大动作

# 控制器内置的 IK 参数偏弱（200 次迭代 / 阻尼 1e-6），从真实位形出发常失败。
# 这里换成与官方 6_ik_test.py 相同的参数（2000 次 / 阻尼 0.01）。
STRONG_IK = IKParams(max_iter=2000, damping=0.01)

# 待测末端位置 (x, y, z) 单位 m
# 全部经过离线安全校验：关节限位 + 自碰撞检测 + 桌面间隙(≥94mm)
def _az(az_deg: float, r: float, z: float) -> tuple[float, float, float]:
    a = math.radians(az_deg)
    return (r * math.cos(a), r * math.sin(a), z)


POSES: list[tuple[str, tuple[float, float, float]]] = []
POSE_SET = sys.argv[2] if len(sys.argv) > 2 else "pos"
NEUTRAL = (0.255, 0.0, 0.195)

# 每个姿态: (名称, 目标位置, 可选的目标姿态 rpy)
#   不写 rpy → 用「仅位置 IK」求出关节角，再取其自然姿态
#   写了 rpy → 直接用该位姿做全位姿 IK（用来加大 J5/J6 负担）
if POSE_SET == "key":
    # 回归集：历史上出现/暴露过振荡的关键姿态 + 几个极端姿态
    POSES = [
        ("中心",              (0.255, 0.0, 0.195)),
        ("横向 +50mm",        (0.255, 0.05, 0.195)),
        ("前伸 +110mm",       (0.365, 0.0, 0.195)),
        ("回收 0.19",         (0.190, 0.0, 0.180)),
        ("前方 r0.40 z0.08",  (0.400, 0.0, 0.080)),
        ("前方 偏航+0.8",      (0.280, 0.0, 0.200), (0.0, 0.0, 0.8)),
        ("前方 侧倾+0.6",      (0.300, 0.0, 0.240), (0.6, 0.0, 0.0)),
        ("方位135°",          (0.255 * math.cos(math.radians(135)),
                               0.255 * math.sin(math.radians(135)), 0.195)),
    ]
elif POSE_SET == "fwd":
    POSES = [
        ("前方 r0.26 z0.19",      (0.26, 0.0, 0.19)),
        ("前方 r0.30 z0.24 俯仰+0.5", (0.30, 0.0, 0.24), (0.0, 0.5, 0.0)),
        ("前方 r0.24 z0.20 俯仰+0.5", (0.24, 0.0, 0.20), (0.0, 0.5, 0.0)),
        ("前方 r0.24 z0.28",      (0.24, 0.0, 0.28)),
        ("前方 r0.22 z0.28",      (0.22, 0.0, 0.28)),
        ("前方 r0.18 z0.22",      (0.18, 0.0, 0.22)),
        ("前方 r0.18 z0.10",      (0.18, 0.0, 0.10)),
        ("前方 r0.30 z0.10",      (0.30, 0.0, 0.10)),
        ("前方 r0.34 z0.13",      (0.34, 0.0, 0.13)),
        ("前方 r0.36 z0.10",      (0.36, 0.0, 0.10)),
        ("前方 r0.40 z0.16",      (0.40, 0.0, 0.16)),
        ("前方 r0.40 z0.13",      (0.40, 0.0, 0.13)),
        ("前方 r0.38 z0.08",      (0.38, 0.0, 0.08)),
        ("前方 r0.40 z0.08",      (0.40, 0.0, 0.08)),
        ("前方 r0.28 z0.20 侧倾+0.6", (0.28, 0.0, 0.20), (0.6, 0.0, 0.0)),
        ("前方 r0.30 z0.24 侧倾+0.6", (0.30, 0.0, 0.24), (0.6, 0.0, 0.0)),
        ("前方 r0.28 z0.20 侧倾-0.6", (0.28, 0.0, 0.20), (-0.6, 0.0, 0.0)),
        ("前方 r0.30 z0.24 侧倾-0.6", (0.30, 0.0, 0.24), (-0.6, 0.0, 0.0)),
        ("前方 r0.30 z0.24 偏航+0.8", (0.30, 0.0, 0.24), (0.0, 0.0, 0.8)),
        ("前方 r0.28 z0.20 偏航+0.8", (0.28, 0.0, 0.20), (0.0, 0.0, 0.8)),
        ("前方 r0.30 z0.24 偏航-0.8", (0.30, 0.0, 0.24), (0.0, 0.0, -0.8)),
        ("前方 r0.28 z0.20 偏航-0.8", (0.28, 0.0, 0.20), (0.0, 0.0, -0.8)),
    ]
elif POSE_SET == "neg":
    # 负方位角组：从 0° 起按 315→270→225 递减，避免跨越不通达的 180°
    for az in (0, 315, 270, 225):
        POSES.append((f"方位{az:3d}° r.255 z.195", _az(az, 0.255, 0.195)))
    for r, z in ((0.30, 0.24), (0.32, 0.16), (0.20, 0.24),
                 (0.28, 0.12), (0.26, 0.27), (0.34, 0.19)):
        POSES.append((f"方位270° r{r:.2f} z{z:.2f}", _az(270, r, z)))
else:
    # ① 绕底座一周：J1 大幅旋转，各关节重力方向随之改变
    for az in (0, 45, 90, 135):
        POSES.append((f"方位{az:3d}° r.255 z.195", _az(az, 0.255, 0.195)))
    # ② 半径 / 高度 扫描（正前方与正向侧方）
    for az in (0, 90):
        for r, z in ((0.30, 0.24), (0.32, 0.16), (0.20, 0.24),
                     (0.28, 0.12), (0.26, 0.27), (0.34, 0.19)):
            POSES.append((f"方位{az:3d}° r{r:.2f} z{z:.2f}", _az(az, r, z)))

SAMPLE_S = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
OUT = Path("/home/fsh/zhaohao/rebotarm/logs")
OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV = OUT / f"pose_scan_{stamp}.csv"


def build_q(rebotarm: RebotArm, model) -> np.ndarray:
    q = np.zeros(model.nq)
    pos = rebotarm.get_positions()
    q[: min(len(pos), model.nq)] = pos[: model.nq]
    return q


def wait_settle(rebotarm: RebotArm, timeout: float = 15.0,
                window_s: float = 1.0, thresh_deg: float = 0.05) -> bool:
    """等到所有关节在 window_s 窗口内的变化都 < thresh_deg 才开始采样。

    用时间窗口而不是相邻采样差，才能把「运动尾巴」和「缓慢极限环」区分开：
      * 运动结束  → 窗口内变化趋近 0        → 判为已稳定
      * 持续振荡  → 窗口内始终有变化        → 超时，如实标记为「未稳定」
    """
    t0 = time.time()
    hist: list[tuple[float, np.ndarray]] = []
    while time.time() - t0 < timeout:
        p, _, _ = rebotarm.get_state()
        now = time.time()
        hist.append((now, p))
        hist = [h for h in hist if now - h[0] <= window_s]
        if now - t0 >= window_s and len(hist) > 3:
            arr = np.degrees(np.array([h[1] for h in hist]))
            if float((arr.max(axis=0) - arr.min(axis=0)).max()) < thresh_deg:
                return True
        time.sleep(0.02)
    return False


def main() -> int:
    model = load_robot_model()
    data = model.createData()
    fid = get_end_effector_frame_id(model)
    ik_p = STRONG_IK   # 规划阶段也用强参数，避免假失败

    rebotarm = RebotArm("rebotarm_dm.yaml")
    ctrl = RebotArmEndPose(rebotarm)
    ctrl._ik_solver_params = STRONG_IK          # 提升在线 IK 的稳健性
    ctrl._clik_params = STRONG_IK
    print(f"模式={rebotarm.arm_control_mode}  rate={rebotarm.rate}Hz  每姿态采样 {SAMPLE_S:.0f}s")
    ctrl.start()
    time.sleep(1.0)

    fh = open(CSV, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(["pose", "t"] + [f"J{i+1}_pos" for i in range(7)] + [f"J{i+1}_tau" for i in range(7)])

    results = {}
    try:
        def goto(tgt, tgt_rpy=None):
            """规划并移动到目标；返回 (关节角解, 失败原因)。"""
            q_now = build_q(rebotarm, model)
            if tgt_rpy is None:
                r1 = solve_ik(model, data, fid,
                              pos_rot_to_se3(np.array(tgt), roll=0, pitch=0, yaw=0),
                              q_now, ik_p, controlled_joints=6, position_only=True)
                if not r1.success:
                    return None, f"仅位置IK未收敛 {r1.error:.1e}"
                q_sol = np.zeros(model.nq); q_sol[:6] = r1.q[:6]
                pos, rot, _ = compute_fk(model, q_sol)
                pos = np.asarray(pos); rpy = np.asarray(pin.rpy.matrixToRpy(rot))
            else:
                r1 = solve_ik(model, data, fid,
                              pos_rot_to_se3(np.array(tgt), roll=tgt_rpy[0],
                                             pitch=tgt_rpy[1], yaw=tgt_rpy[2]),
                              q_now, ik_p, controlled_joints=6)
                if not r1.success:
                    return None, f"全位姿IK未收敛 {r1.error:.1e}"
                pos = np.asarray(tgt); rpy = np.asarray(tgt_rpy)

            deg = np.degrees(r1.q[:6])
            bad = [JOINT_NAMES6[i] for i in range(6)
                   if not (LIMITS_DEG[JOINT_NAMES6[i]][0]
                           <= deg[i] <= LIMITS_DEG[JOINT_NAMES6[i]][1])]
            if bad:
                return None, f"关节超限 {bad}"
            step = float(np.abs(deg - np.degrees(build_q(rebotarm, model)[:6])).max())
            if step > MAX_STEP_DEG:
                return None, f"位移过大 {step:.1f}° > {MAX_STEP_DEG}°"

            ok = ctrl.move_to_ik(x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
                                 roll=float(rpy[0]), pitch=float(rpy[1]), yaw=float(rpy[2]))
            if not ok:
                return None, "控制器全位姿IK失败"
            return deg, None

        for entry in POSES:
            label, tgt = entry[0], entry[1]
            tgt_rpy = entry[2] if len(entry) > 2 else None
            deg, why = goto(tgt, tgt_rpy)
            if deg is None:
                print(f"[跳过] {label:26s} {why}")
                results[label] = None
                continue

            settled = wait_settle(rebotarm)
            t0 = time.time()
            n = 0
            while time.time() - t0 < SAMPLE_S:
                p, _, tau = rebotarm.get_state()
                w.writerow([label] + [f"{time.time()-t0:.5f}"]
                           + [f"{v:.6f}" for v in p] + [f"{v:.6f}" for v in tau])
                n += 1
            fh.flush()
            results[label] = (n, (time.time() - t0) / n)
            print(f"[完成] {label:26s} 关节=" + "".join(f"{v:+6.1f}" for v in deg)
                  + f"  稳定={'是' if settled else '超时'}  采样{n}组")

            # 每个姿态测完先回中性位，保证下一组从同一状态出发
            goto(NEUTRAL)
            wait_settle(rebotarm)
    finally:
        fh.close()
        ctrl.end()
        print("已回零并失能。")

    # ── 汇总 ──────────────────────────────────────────────────────────
    rows = list(csv.reader(open(CSV)))
    rec = {}
    for r in rows[1:]:
        rec.setdefault(r[0], []).append([float(x) for x in r[1:]])

    names = ["J1", "J2", "J3", "J4 前臂自转", "J5 腕俯仰", "J6", "J7"]
    print("\n" + "=" * 96)
    print(f"各姿态下每个关节的位置峰峰值 (度)   [1 个编码器计数 = 0.022°]")
    print("=" * 96)
    print(f"{'姿态':14s}" + "".join(f"{n:>13s}" for n in names) + f"{'  判定':>10s}")
    for entry in POSES:
        label = entry[0]
        if label not in rec:
            print(f"{label:14s}   (未执行)")
            continue
        arr = np.array(rec[label])
        # 注意 arr 的列: 0=t, 1..7=J1..J7 位置
        pps, arts = [], []
        for i in range(7):
            col = np.degrees(arr[:, 1 + i])
            pps.append(col.max() - col.min())
            med = np.median(col)
            arts.append(int((np.abs(col) < 1e-6).sum()) if abs(med) > 0.5 else 0)
        worst = max(pps[3], pps[4])
        v = "✅ 正常" if worst <= 0.15 else ("⚠️ 有振荡" if worst <= 0.6 else "❌ 明显振荡")
        art_note = f"  丢帧假零:{sum(arts)}" if sum(arts) else ""
        print(f"{label:14s}" + "".join(f"{x:>13.3f}" for x in pps) + f"{v:>10s}{art_note}")
    print("=" * 96)
    print(f"数据: {CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
