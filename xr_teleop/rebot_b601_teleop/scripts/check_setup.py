#!/usr/bin/env python3
"""离线自检：不需要手柄、不需要真机。

检查：URDF 能否加载、关节顺序/限位是否正确、IK 是否收敛。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import meshcat.transformations as tf  # noqa: E402
import numpy as np  # noqa: E402
import placo  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402


def main() -> int:
    robot = placo.RobotWrapper(config.DEFAULT_URDF_PATH)
    print(f"URDF           : {config.DEFAULT_URDF_PATH}")
    print(f"nq={robot.model.nq}  nv={robot.model.nv}")

    idx = config.joint_offsets(robot)
    print("\n关节在 q 中的下标：")
    for name, i in idx.items():
        lo, hi = robot.model.lowerPositionLimit[i], robot.model.upperPositionLimit[i]
        print(f"  {name:<14} q[{i:>2}]  limits=[{lo:+.4f}, {hi:+.4f}]")

    q = config.Q_INIT.copy()
    robot.state.q[:] = 0.0
    robot.state.q[7:] = q
    robot.update_kinematics()
    T = robot.get_T_world_frame(config.EE_LINK_NAME)
    print(f"\n零位末端位置 : {T[:3, 3].round(4).tolist()} m")

    # 目标：末端向 +x 平移 5 cm，看 IK 是否收敛
    target = T.copy()
    target[0, 3] += 0.05

    solver = placo.KinematicsSolver(robot)
    solver.dt = 1.0 / config.DEFAULT_CONTROL_RATE_HZ
    solver.mask_fbase(True)
    solver.enable_joint_limits(True)
    task = solver.add_frame_task(config.EE_LINK_NAME, target)
    task.configure("ee", "soft", 1.0)

    for _ in range(200):
        solver.solve(True)
        robot.update_kinematics()

    got = robot.get_T_world_frame(config.EE_LINK_NAME)[:3, 3]
    err = float(np.linalg.norm(got - target[:3, 3]))
    q_sol = np.array([robot.state.q[idx[n]] for n in config.ARM_JOINT_NAMES])
    print(f"IK 目标误差   : {err * 1000:.3f} mm")
    print(f"IK 解(deg)    : {np.degrees(q_sol).round(2).tolist()}")

    ok = err < 1e-3
    print("\n自检结果      : " + ("通过 ✅" if ok else "失败 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
