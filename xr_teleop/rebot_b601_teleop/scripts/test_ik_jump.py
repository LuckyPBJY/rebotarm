"""离线复现"伸展姿态下 IK 解逐拍跳变"，并对比候选修法。

复现要点（照着真机条件来）：
  * 求解器设置与 base_teleop_controller._placo_setup 完全一致
  * 每拍**从实测关节角出发**去解（硬件控制器就是这么干的）
  * 实测 = 解的滞后版本（跟踪误差），伸展姿态下实测能落后 20~40°
  * 末端目标沿"往前伸 + 下探"的直线走，并叠加手部抖动
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, placo  # noqa: E402
from rebot_b601_teleop import config  # noqa: E402

R = np.pi / 180
LINK = config.EE_LINK_NAME          # TCP（URDF 里的 gripper_tcp），不是 end_link


def build(reg=0.0, manip_w=1e-2, q_init=None):
    robot = placo.RobotWrapper(config.DEFAULT_URDF_PATH)
    solver = placo.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_joint_limits(True)
    solver.mask_fbase(True)
    robot.state.q[7:13] = np.zeros(6) if q_init is None else q_init
    robot.update_kinematics()
    if reg > 0:
        solver.add_kinetic_energy_regularization_task(reg)
    T = robot.get_T_world_frame(LINK)
    task = solver.add_frame_task(LINK, T)
    task.configure(LINK, "soft", 1.0)
    if manip_w > 0:
        m = solver.add_manipulability_task(LINK, "both", 1.0)
        m.configure("manipulability", "soft", manip_w)
    return robot, solver, task


def run(reg=0.0, manip_w=1e-2, warm_start=False, seed_from="meas",
        tau=0.18, jitter=0.004, seed_offset_deg=25.0, ticks=400, seed=0):
    rng = np.random.default_rng(seed)
    robot, solver, task = build(reg, manip_w)
    q = robot.state.q[7:13].copy()
    # 起点：手往前伸的姿态（约等于 J2=-45°、J3=-20°、J4=-15°），从这里再往前下探
    robot.state.q[7:13] = np.array([0.0, -45 * R, -20 * R, -15 * R, 0.0, 0.0])
    robot.update_kinematics()
    T0 = robot.get_T_world_frame(LINK)
    q = robot.state.q[7:13].copy()
    q_meas = q + np.array([0, -seed_offset_deg * R, -seed_offset_deg * R, 0, 0, 0])
    prev_sol = q.copy()
    jumps = []
    for k in range(ticks):
        s = k / ticks
        # 目标：向前 0.42 m、向下 0.30 m（走进伸展区）
        T = T0.copy()
        T[0, 3] += 0.42 * s
        T[2, 3] -= 0.30 * s
        # 手抖：10 Hz 正弦 + 白噪，量级与 Pico 手柄静止噪声相当
        j = jitter * (np.sin(2 * np.pi * 10 * k * 0.02) + 0.5 * rng.normal(0, 1))
        T[0, 3] += j
        T[1, 3] += jitter * 0.6 * rng.normal(0, 1)
        task.T_world_frame = T
        # 初值：真机是"实测关节角"
        if warm_start:
            robot.state.q[7:13] = prev_sol
        else:
            robot.state.q[7:13] = q_meas
        robot.update_kinematics()
        try:
            solver.solve(True)
        except Exception:
            return None
        sol = robot.state.q[7:13].copy()
        jumps.append(np.abs(sol - prev_sol).max())
        # 实测：一阶滞后跟随解（模拟跟踪误差）
        alpha = 0.02 / tau
        q_meas = q_meas + alpha * (sol - q_meas)
        prev_sol = sol
    jumps = np.array(jumps) / R
    return jumps


def report(tag, jumps):
    if jumps is None:
        print(f"  {tag:34s} ❌ 求解失败"); return
    n_big = int((jumps > 3.0).sum())
    print(f"  {tag:34s} 单拍跳变 最大 {jumps.max():6.2f}°  >3°的拍数 {n_big:4d}/{len(jumps)}  "
          f"中位 {np.median(jumps):.2f}°")


print("=" * 84)
print("离线复现：末端目标前伸+下探，手抖 4mm，实测滞后 tau=0.18s")
print("=" * 84)
report("① 现状（实测做初值）", run())
report("② 现状 + 正则化 1e-6", run(reg=1e-6))
report("③ 现状 + 正则化 1e-7", run(reg=1e-7))
report("④ 去掉 manipulability 任务", run(manip_w=0.0))
report("⑤ 用上一拍的解做初值(warm start)", run(warm_start=True))
report("⑥ warm start + 正则化 1e-6", run(warm_start=True, reg=1e-6))
print("\n多种子重复（每种 3 个随机种子，取最大跳变的中位）：")
for tag, kw in [("① 现状", {}), ("② +reg 1e-6", dict(reg=1e-6)),
                ("⑤ warm start", dict(warm_start=True)),
                ("⑥ warm+reg1e-6", dict(warm_start=True, reg=1e-6))]:
    vals = [run(**kw, seed=s) for s in (0, 1, 2)]
    ok = [v for v in vals if v is not None]
    if not ok:
        print(f"  {tag:16s} ❌ 全部求解失败"); continue
    print(f"  {tag:16s} 最大跳变 {np.median([v.max() for v in ok]):6.2f}°   "
          f">3°拍数 {np.median([(v>3).sum() for v in ok]):5.0f}")
