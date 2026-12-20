#!/usr/bin/env python3
"""第一阶段：仿真遥操作（placo IK + meshcat），不连接真机。

用法：
    conda activate xrteleop
    cd ~/zhaohao/rebotarm/xr_teleop/rebot_b601_teleop
    python scripts/teleop_sim.py                 # 默认 scale=1.0, 50Hz
    python scripts/teleop_sim.py --scale-factor 0.5
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tyro  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.placo_sim_controller import RebotB601DMPlacoSimController  # noqa: E402


def main(
    urdf_path: str = config.DEFAULT_URDF_PATH,
    scale_factor: float = config.DEFAULT_SCALE_FACTOR,
    control_rate_hz: int = config.DEFAULT_CONTROL_RATE_HZ,
    return_duration: float = 2.0,
    camera_view: str = config.DEFAULT_CAMERA_VIEW,
    arm_vlim: float = config.DEFAULT_VLIM,
    enable_shaping: bool = True,
    enable_record: bool = False,
    record_dir: str = config.DEFAULT_RECORD_DIR,
    task_text: str = "sim task",
    viz_rate_hz: float = 25.0,
    profile: bool = False,
):
    """Pico 手柄遥操作虚拟 B601-DM。

    camera_view: behind（从臂身后看，臂指向屏幕里）| front（meshcat 默认）| left

    录制（validate 采集链路用）：
      B = 开始/结束（成功）、右摇杆按下 = 结束（失败）、Y = 丢弃
    """
    controller = RebotB601DMPlacoSimController(
        robot_urdf_path=urdf_path,
        scale_factor=scale_factor,
        dt=1.0 / control_rate_hz,
        return_duration=return_duration,
        camera_view=camera_view,
        arm_vlim=arm_vlim,
        enable_shaping=enable_shaping,
        enable_record=enable_record,
        record_dir=record_dir,
        task_text=task_text,
        viz_rate_hz=viz_rate_hz,
        profile=profile,
    )
    controller.run()


if __name__ == "__main__":
    tyro.cli(main)
