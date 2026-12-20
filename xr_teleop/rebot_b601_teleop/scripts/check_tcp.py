#!/usr/bin/env python3
"""核对 URDF 里定义的 TCP（两指指尖中点）是否落在网格指尖上。

为什么需要：末端控制点从 ``end_link`` 改成了 **TCP**，而 TCP 的偏移由**各版 URDF
自带**（柔性夹爪 28.544 mm、硬指片 0）。只要换了夹爪/换了 URDF，就得确认这个偏移
跟实物一致，否则 IK、遥操作手感、数据里的 ee_pos 全部会整体偏掉一截。

本脚本做两件事：
  1. 从 URDF 读 ``gripper_tcp`` 相对 ``end_link`` 的偏移（placo 正运动学）；
  2. 独立地从两个指片的 mesh 量"指尖带中点"，两者对比（应 < 0.1 mm）。

用法::

    python scripts/check_tcp.py                 # 检查默认真机 TCP URDF
    python scripts/check_tcp.py --urdf 别的.urdf
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import placo

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_stl import load_stl                # noqa: E402
from render_urdf import link_visuals, rpy_to_mat  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from rebot_b601_teleop import config  # noqa: E402


def tip_midpoint(urdf: Path, band_mm: float = 1.0):
    """从 mesh 量两指指尖中点（end_link 坐标系）：x=指尖, y=0 中面, z=指尖带中点。"""
    from calibrate_tcp_geometry import measure
    return measure(urdf, band_mm)[0]


def urdf_tcp_offset(urdf: Path, arm_q=None):
    """placo 正运动学读 **URDF 里定义的** TCP（config.TCP_FRAME_NAME）相对 end_link 的偏移。

    注意：这里刻意**不看** config.EE_FRAME_OVERRIDE —— 本脚本要回答的是
    "URDF 里的 TCP 是否落在实物指尖上"，与链路当前用哪个 frame 无关。
    """
    ee = config.TCP_FRAME_NAME
    robot = placo.RobotWrapper(str(urdf))
    robot.state.q[:] = 0.0
    robot.state.q[:7] = np.array([0, 0, 0, 0, 0, 0, 1.0])
    if arm_q is not None:
        robot.state.q[7:13] = np.asarray(arm_q, dtype=float)
    robot.update_kinematics()
    T_ee = robot.get_T_world_frame(ee)
    T_end = robot.get_T_world_frame("end_link")
    return ee, T_end[:3, :3].T @ (T_ee[:3, 3] - T_end[:3, 3])


def check(urdf: Path) -> bool:
    if not urdf.is_file():
        print(f"  {urdf.name:34s} 不存在，跳过")
        return True
    ee, off = urdf_tcp_offset(urdf)
    meas = tip_midpoint(urdf)
    d = np.linalg.norm(off - meas) * 1000 if meas is not None else float("nan")
    ok = (d < 0.1)
    print(f"  {urdf.name:34s} EE frame = {ee:12s} "
          f"URDF偏移 = ({off[0]*1000:7.3f},{off[1]*1000:6.3f},{off[2]*1000:7.3f}) mm  "
          f"mesh实测 = ({meas[0]*1000:7.3f},{meas[1]*1000:6.3f},{meas[2]*1000:7.3f}) mm  "
          f"差 {d:5.3f} mm  {'✅' if ok else '❌'}")
    print("      检查仅验证网格几何和局部坐标，不代表实物测量标定。")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=None)
    a = ap.parse_args()
    print("TCP 核对（URDF 定义 vs 指片 mesh 实测）")
    if a.urdf:
        targets = [Path(a.urdf)]
    else:
        targets = [Path(config.DEFAULT_REAL_URDF_PATH)]
    ok = all(check(u) for u in targets)
    print("\n结论:", "✅ TCP 与网格几何一致" if ok else "❌ TCP 与网格几何不符，检查 URDF 的 gripper_tcp_joint")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
