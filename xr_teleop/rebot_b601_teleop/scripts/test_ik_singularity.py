"""离线：伸直奇异场景下，扫 QP 阻尼(problem.regularization) 与 manipulability 权重。

两个指标一起看：IK 解跳变（越小越好）与末端跟随误差（代价，越小越好）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, placo  # noqa: E402
from rebot_b601_teleop import config  # noqa: E402

R = np.pi / 180
LINK = config.EE_LINK_NAME          # TCP（URDF 里的 gripper_tcp），不是 end_link


def build(manip_w, manip_param, prob_reg):
    robot = placo.RobotWrapper(config.DEFAULT_URDF_PATH)
    solver = placo.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_joint_limits(True)
    solver.mask_fbase(True)
    if prob_reg > 0:
        solver.problem.regularization = prob_reg
    robot.state.q[7:13] = np.array([0.0, -30 * R, -30 * R, 0.0, 0.0, 0.0])
    robot.update_kinematics()
    T = robot.get_T_world_frame(LINK)
    task = solver.add_frame_task(LINK, T)
    task.configure(LINK, "soft", 1.0)
    if manip_w > 0:
        m = solver.add_manipulability_task(LINK, "both", manip_param)
        m.configure("manipulability", "soft", manip_w)
    return robot, solver, task


def run(manip_w=1e-2, manip_param=1.0, prob_reg=0.0, warm=True, tau=0.18,
        jitter=0.004, push=0.22, ticks=300, seed=0):
    rng = np.random.default_rng(seed)
    robot, solver, task = build(manip_w, manip_param, prob_reg)
    T0 = robot.get_T_world_frame(LINK).copy()
    d = T0[:3, 3].copy(); d[2] = 0.0
    d = d / (np.linalg.norm(d) + 1e-9)
    q = robot.state.q[7:13].copy()
    q_meas = q.copy()
    prev = q.copy()
    jumps, errs = [], []
    for k in range(ticks):
        s = min(1.0, k / (ticks * 0.35))
        T = T0.copy()
        T[:3, 3] += d * push * s
        j = jitter * (np.sin(2 * np.pi * 10 * k * 0.02) + 0.5 * rng.normal())
        T[0, 3] += j
        T[1, 3] += jitter * 0.6 * rng.normal()
        task.T_world_frame = T
        robot.state.q[7:13] = prev if warm else q_meas
        robot.update_kinematics()
        try:
            solver.solve(True)
        except Exception:
            return None
        sol = robot.state.q[7:13].copy()
        jumps.append(np.abs(sol - prev).max())
        errs.append(float(np.linalg.norm(robot.get_T_world_frame(LINK)[:3, 3] - T[:3, 3])))
        q_meas = q_meas + (0.02 / tau) * (sol - q_meas)
        prev = sol
    return np.array(jumps) / R, np.array(errs)


def report(tag, kw):
    vals = [run(**kw, seed=s) for s in (0, 1, 2)]
    ok = [v for v in vals if v is not None]
    if not ok:
        print(f"  {tag:34s} ❌ 求解失败"); return
    mx = np.median([v[0].max() for v in ok])
    nb = np.median([(v[0] > 3).sum() for v in ok])
    e_med = np.median([np.median(v[1]) for v in ok]) * 1000
    e_max = np.median([v[1].max() for v in ok]) * 1000
    print(f"  {tag:34s} 跳变 {mx:5.2f}°  >3°拍 {nb:3.0f}/300   末端误差 {e_med:5.2f}/{e_max:6.2f} mm")


print("=" * 92)
print("伸直奇异（末端外推 0.22m + 手抖 4mm + 实测滞后 0.18s，warm start 开）")
print("=" * 92)
for tag, kw in [("现状（manip 1e-2，无阻尼）", dict(manip_w=1e-2)),
                ("QP 阻尼 1e-5", dict(manip_w=1e-2, prob_reg=1e-5)),
                ("QP 阻尼 1e-4", dict(manip_w=1e-2, prob_reg=1e-4)),
                ("QP 阻尼 1e-3", dict(manip_w=1e-2, prob_reg=1e-3)),
                ("QP 阻尼 1e-2", dict(manip_w=1e-2, prob_reg=1e-2)),
                ("manip 3e-2（离线最优候选）", dict(manip_w=3e-2)),
                ("manip 3e-2 + 阻尼 1e-4", dict(manip_w=3e-2, prob_reg=1e-4))]:
    report(tag, kw)
