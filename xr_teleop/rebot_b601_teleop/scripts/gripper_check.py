#!/usr/bin/env python3
"""夹爪标定：探明**真实的开合方向与行程**，并拍照留证。

背景：config 里的映射（5.7 rad ↔ 0.05 m、负方向张开）是从 Studio 显示推的，
而且那个版本的 Studio 已知有显示 bug，所以必须实测。

做法：
  1. 先朝**正、负两个方向**各试一小步（各 0.2 rad），看哪个方向真的能动
     （力矩超限就说明撞到机械限位了）
  2. 沿可动方向逐步推进（默认每步 0.4 rad），每步保持并采样力矩
  3. 力矩超限即判定到达机械限位，停止推进
  4. 每一步都抓一帧相机图存盘，用于人工确认爪子是张开还是闭合

安全前提：**夹爪里不能有任何东西**。力矩超限会自动停止。

用法：
    python scripts/gripper_check.py
    python scripts/gripper_check.py --step 0.3 --max-torque 2.0
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyrealsense2 as rs  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.camera import RealSenseCamera  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="夹爪方向与行程标定")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--arm-vlim", type=float, default=config.DEFAULT_VLIM)
    ap.add_argument("--probe", type=float, default=0.2, help="先试方向的小步长 (rad)")
    ap.add_argument("--step", type=float, default=0.4, help="推进步长 (rad)")
    ap.add_argument("--max-travel", type=float, default=abs(config.GRIPPER_OPEN_RAD - config.GRIPPER_CLOSED_RAD))
    ap.add_argument("--max-torque", type=float, default=2.0, help="夹爪力矩上限 (N·m)")
    ap.add_argument("--hold", type=float, default=1.2, help="每步保持秒数")
    ap.add_argument("--camera", action="store_true", help="每步抓一帧存盘")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "captures"))
    args = ap.parse_args()

    # 默认使用当前示教范围；max-travel 只限制本次相对推进距离。
    dev = RebotB601DMInterface(
        port=args.port,
        arm_vlim=args.arm_vlim,
        gripper_limits=(config.GRIPPER_MOTOR_MIN_RAD, config.GRIPPER_MOTOR_MAX_RAD),
    )
    dev.connect()
    time.sleep(0.3)
    q_home = np.array([dev.read_arm_positions() for _ in range(10)]).mean(axis=0)
    g0 = float(dev.read_gripper_position()[0])
    print(f"\n夹爪当前位置 {g0:+.4f} rad ({np.degrees(g0):+.2f}°)")

    cam = None
    if args.camera:
        cam = RealSenseCamera(serial=config.DEFAULT_CAMERA_SERIAL,
                              width=config.DEFAULT_CAMERA_WIDTH, height=config.DEFAULT_CAMERA_HEIGHT,
                              fps=config.DEFAULT_CAMERA_FPS, enable_compression=False)
        cam.start()
        for _ in range(30):
            cam.update_frames()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def hold_at(g_target: float, label: str):
        """把夹爪送到目标并保持，返回 (实测角度, 峰值力矩, 图像路径)。"""
        peak = 0.0
        g_meas = g_target
        t0 = time.time()
        while time.time() - t0 < args.hold:
            dev.send(q_home, np.array([g_target]))
            _, _, tau = dev.read_state()
            g_meas = float(dev.read_gripper_position()[0])
            peak = max(peak, abs(float(tau[6])))
            time.sleep(0.02)
        path = None
        if cam is not None:
            for _ in range(5):
                cam.update_frames()
            f = cam.get_frames().get(cam.serial)
            if f:
                path = outdir / f"gripper_{stamp}_{label}.png"
                cv2.imwrite(str(path), cv2.cvtColor(f["color"], cv2.COLOR_RGB2BGR))
        return g_meas, peak, path

    results = []
    try:
        dev.enable(initial_vlim=0.05)
        time.sleep(0.3)
        # 使能后重读：使能过程 1~2 秒里手臂是失能下垂的
        q_hold = dev.read_arm_positions().copy()
        g0 = float(dev.read_gripper_position()[0])
        q_home = q_hold
        print(f"使能后基准(deg): {np.degrees(q_home).round(2).tolist()}  夹爪 {g0:+.4f}")

        # ---- 第一步：探方向 ----
        print("\n=== 探方向（各试一小步）===")
        direction = 0
        for sign, name in ((+1, "正"), (-1, "负")):
            tgt = g0 + sign * args.probe
            gm, peak, _ = hold_at(tgt, f"probe_{'pos' if sign > 0 else 'neg'}")
            moved = abs(gm - g0)
            print(f"  指令 {tgt:+.3f} -> 实测 {gm:+.3f} (动了 {moved:.3f} rad), 峰值力矩 {peak:.2f} N·m")
            if moved > 0.5 * args.probe and peak < args.max_torque:
                direction = sign
                print(f"  -> {name}方向可动，且力矩正常")
            else:
                print(f"  -> {name}方向{'撞限位' if peak >= args.max_torque else '没动'}")
            hold_at(g0, "back")
            time.sleep(0.4)

        if direction == 0:
            print("\n❌ 两个方向都不可动，无法继续。请检查夹爪是否被卡住。")
            return 1
        print(f"\n结论：夹爪{'正' if direction > 0 else '负'}方向为可动/张开方向")

        # ---- 第二步：逐步推进找限位 ----
        print(f"\n=== 沿{'正' if direction > 0 else '负'}方向推进（步长 {args.step} rad）===")
        travel = 0.0
        while travel < args.max_travel:
            travel += args.step
            tgt = g0 + direction * travel
            gm, peak, path = hold_at(tgt, f"t{travel:.1f}")
            print(f"  行程 {travel:5.2f} rad ({np.degrees(travel):6.1f}°)  实测 {gm:+.3f}  "
                  f"峰值力矩 {peak:.2f} N·m" + (f"  图 {Path(path).name}" if path else ""))
            results.append((travel, gm, peak))
            if peak >= args.max_torque:
                print(f"  -> 力矩达到 {args.max_torque} N·m，判定已到机械限位，停止推进")
                break
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        try:
            for _ in range(30):
                dev.send(q_home, np.array([g0]))
                time.sleep(0.01)
        except Exception:  # noqa: BLE001
            pass
        dev.disable()
        dev.close()
        if cam is not None:
            cam.stop()

    print(f"\n{'=' * 66}\n汇总")
    print(f"  闭合位置(初始): {g0:+.4f} rad")
    if results:
        lim = results[-1]
        print(f"  张开方向: {'正' if direction > 0 else '负'}")
        print(f"  达到的行程: {lim[0]:.2f} rad ({np.degrees(lim[0]):.1f}°)  (限位处力矩 {lim[2]:.2f} N·m)")
        print(f"  -> 若把这块当作全开，则 config 应写成:")
        print(f"     GRIPPER_OPEN_RAD = {lim[1]:.7f}   GRIPPER_CLOSED_RAD = {g0:.7f}")
    if cam is not None:
        print(f"  图像已存到 {outdir}/gripper_{stamp}_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
