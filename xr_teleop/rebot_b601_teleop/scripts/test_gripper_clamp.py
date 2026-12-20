#!/usr/bin/env python3
"""真机验证：夹爪"无条件限幅"是否真的把夹持力矩钉在上限内、撞击有没有尖峰。

特点：**不需要手柄/Pico**。手臂用 MIT 撑住，夹爪按固定时序开→合→开→合。

关键：限幅调用的就是生产代码里的 `RebotB601DMHardwareController._limit_gripper_force`
与 `_gripper_lead_max`（用未绑定方法 + 轻量 shim 调用），**不是重写一遍**，
所以验证的是真机上实际跑的那条路径。

用法：
    # 先在两指之间放个不怕压的东西（放厨房秤最好，能直接读出指端力）
    python scripts/test_gripper_clamp.py
    python scripts/test_gripper_clamp.py --cycles 3 --out /tmp/gripper_clamp.csv
    # 扫档：每个循环用不同的夹持力矩上限，看"设定值 → 实测稳态力矩"是否对得上
    python scripts/test_gripper_clamp.py --cycles 4 --sweep 0.5,1.0,2.0,4.0

怎么判读（2026-10-11 修过一版输出，之前打印的"实测力矩"取的其实是命令位置列）
---------------------------------------------------------------
* **峰值** = 撞上物体那一瞬的 `g_tau`（瞬态，参考用）
* **稳态** = 顶住之后保持段的 `g_tau` 中位数 ← 这才是"夹持力"，拿它跟厨房秤读数对照
* 稳态 ≈ 设定上限 → 限幅有效；稳态远小于设定 → 电机 MIT 的 kp 缩放吃掉了（见
  hardware_controller._limit_gripper_force 的备注：DM 实际 kp 约发送值的 1/4）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from types import MethodType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config as C  # noqa: E402
from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402
from rebot_b601_teleop.joint_controller import JointController  # noqa: E402

DT = 1.0 / 50.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=C.DEFAULT_ARM_PORT)
    ap.add_argument("--cycles", type=int, default=2, help="完整 开→合 的循环次数")
    ap.add_argument("--idle", type=float, default=4.0, help="开始前的准备时间（秒）")
    ap.add_argument("--hold", type=float, default=2.0, help="每个端点保持时间")
    ap.add_argument("--vmax", type=float, default=C.GRIPPER_VMAX,
                    help="夹爪速度上限 rad/s（默认用 config.GRIPPER_VMAX，当前 4.5）")
    ap.add_argument("--gripper-kp", type=float, default=C.GRIPPER_MIT_KP,
                    help="自由行程的位置刚度 kp（默认 config.GRIPPER_MIT_KP=40；接触后仍切 kp=0）")
    ap.add_argument("--out", default="/tmp/gripper_clamp.csv")
    ap.add_argument("--sweep", default="",
                    help="逗号分隔的夹持力矩上限 N·m，每个开→合循环换一个值；空=用 config 现值")
    args = ap.parse_args()
    sweep = [float(v) for v in args.sweep.split(",") if v.strip()] or [None]

    # 必须显式 MIT：脚本后面发的是 MIT 帧；若接口停在默认 pos_vel，
    # 电机会静默忽略 MIT 帧（2026-10-05 夹爪"完全不动"就是这么来的）。
    dev = RebotB601DMInterface(port=args.port, arm_vlim=C.DEFAULT_VLIM, control_mode="mit")
    dev.connect()
    time.sleep(0.3)
    dev.enable(mit_gains=(C.MIT_KP_DEFAULT, C.MIT_KD_DEFAULT))
    time.sleep(0.4)
    q_hold = dev.read_arm_positions().copy()

    # 夹爪专用控制器（与生产代码同参）
    gc = JointController(
        1, vmax=args.vmax, amax=C.GRIPPER_AMAX, jmax=C.GRIPPER_JMAX,
        omega=C.GRIPPER_OMEGA, substeps=C.GRIPPER_SUBSTEPS,
        kp=args.gripper_kp, kd=C.GRIPPER_MIT_KD, ki=C.GRIPPER_MIT_KI,
        tau_max=np.array([C.GRIPPER_TMAX]), use_shaper=True, friction_comp=False,
    )
    pos0, vel0, tau0 = dev.read_state()
    g_meas = float(pos0[6])
    g_vel = float(vel0[6])
    g_tau = float(tau0[6])
    gc.reset(np.array([g_meas]))
    # 用轻量 shim 调用**生产代码**里的限幅函数。
    # 注意要把 _gripper_lead_max 也绑上去——_limit_gripper_force 内部会调 self._gripper_lead_max()；
    # 它还会读 _gripper_meas / _gripper_vel 判断"是否被顶住"。
    shim = SimpleNamespace(
        gripper_controller=gc,
        _gripper_meas=np.array([g_meas]),
        _gripper_vel=np.array([g_vel]),
        # 新的"持续无进展"判据所需状态（见 hardware_controller._limit_gripper_force）
        _gripper_stall_t=0.0,
        _gripper_stall_ref=None,
        _gripper_stall_sign=0.0,
        _gripper_torq=np.array([g_tau]),
        _gripper_contact_t=0.0,
        _gripper_contact=False,
        _last_control_dt=DT,
    )
    shim._gripper_lead_max = MethodType(HC._gripper_lead_max, shim)
    shim._reset_gripper_stall = MethodType(HC._reset_gripper_stall, shim)
    lead_max = HC._gripper_lead_max(shim)
    print(f"夹爪起点 {g_meas:+.3f} rad；夹持上限 {C.GRIPPER_MAX_CLAMP_TORQUE} N·m / "
          f"接触后 tau {C.GRIPPER_CONTACT_TORQUE} N·m / kp {float(gc.kp[0]):g} "
          f"-> 命令超前量上限 {lead_max:.4f} rad ({np.degrees(lead_max):.2f}°)")
    print(f"\n>>> 现在有 {args.idle:.0f} 秒：请把不怕压的东西（最好厨房秤）放进两指之间 <<<")
    if len(sweep) > 1 and sweep[0] is not None:
        print(f">>> 本轮会扫 {len(sweep)} 个上限：{sweep} N·m（每个循环换一个）")
    print()

    rows = []
    cycles = []                      # 每个循环的统计
    t0 = time.monotonic()
    # 每段：(时长, 目标位置, 本段生效的夹持力矩上限, 是否闭合段)
    # 闭合状态按计划标记判断，不按电机角正负判断；端点由 config 当前标定决定。
    plan: list[tuple[float, float, float | None, bool]] = [
        (args.idle, C.GRIPPER_COMMAND_MIN_RAD, None, False)
    ]
    for k in range(args.cycles):
        clamp_k = sweep[k % len(sweep)]
        plan.append((args.hold, C.GRIPPER_CLOSED_RAD, clamp_k, True))   # 闭合 + 保持
        plan.append((args.hold, C.GRIPPER_COMMAND_MIN_RAD, None, False))  # 张开，留制动余量
    next_t = time.monotonic()
    idx = 0
    seg_end = t0 + plan[0][0]
    clamp_now = float(C.GRIPPER_MAX_CLAMP_TORQUE)
    cycle_rows: list[int] = []       # 本闭合段的行号
    try:
        while idx < len(plan):
            now = time.monotonic()
            if now >= seg_end:
                idx += 1
                if idx >= len(plan):
                    break
                seg_end += plan[idx][0]
                is_close = plan[idx][3]
                if is_close:
                    # 扫档：改 config 里的上限（_gripper_lead_max 每次都现读它）。
                    # 不传 --sweep 时 plan[idx][2] 是 None -> 用 config 当前值。
                    if plan[idx][2] is not None:
                        C.GRIPPER_MAX_CLAMP_TORQUE = float(plan[idx][2])
                    clamp_now = float(C.GRIPPER_MAX_CLAMP_TORQUE)
                    cycle_rows = []
                elif cycle_rows:
                    cycles.append((clamp_now, cycle_rows.copy()))
                    cycle_rows = []
                print(f"[{now-t0:6.2f}s] -> 目标 {plan[idx][1]:+.3f} rad "
                      f"({'全闭' if is_close else '全开'})"
                      + (f"  夹持上限 {clamp_now:.2f} N·m" if is_close else ""))
            tgt_raw = np.array([plan[idx][1]])
            shim._gripper_meas = np.array([g_meas])
            shim._gripper_vel = np.array([g_vel])
            shim._gripper_torq = np.array([g_tau])
            shim._last_control_dt = DT
            tgt_lim = HC._limit_gripper_force(shim, tgt_raw)
            # ⚠️ 不要在这里无条件 clip 到 `g_meas ± lead_max`！
            # 那会把**自由行程**也限成爬行（2026-10-06 已因此否决过"无条件限幅"）。
            if shim._gripper_contact:
                # 与生产代码一致：接触后切力矩模式（kp=0 + 固定 tau）
                sign = 1.0 if float(tgt_lim[0] - g_meas) >= 0.0 else -1.0
                cmd = g_meas
                gkp, gkd, gtau = 0.0, C.GRIPPER_CONTACT_KD, sign * C.GRIPPER_CONTACT_TORQUE
            else:
                gc_cmd = gc.step(tgt_lim, np.array([g_meas]), DT)
                cmd = float(gc_cmd.pos[0])
                gkp, gkd, gtau = float(gc_cmd.kp[0]), float(gc_cmd.kd[0]), float(gc_cmd.tau[0])
            dev.send_mit(q_hold, np.zeros(6), np.full(6, C.MIT_KP_DEFAULT), np.full(6, C.MIT_KD_DEFAULT),
                         np.zeros(6), np.array([cmd]),
                         gripper_gains=(gkp, gkd, gtau))
            cmd = float(dev.last_gripper_command[0])
            pos, vel, tau = dev.read_state()
            g_meas = float(pos[6])
            g_vel = float(vel[6])
            g_tau = float(tau[6])
            rows.append((time.monotonic() - t0, float(tau[6]), float(cmd), g_meas,
                         float(cmd) - g_meas, clamp_now))
            if plan[idx][3]:
                cycle_rows.append(len(rows) - 1)
            next_t += DT
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        for _ in range(30):
            try:
                dev.send_mit(q_hold, np.zeros(6), np.full(6, C.MIT_KP_DEFAULT),
                             np.full(6, C.MIT_KD_DEFAULT), np.zeros(6), np.array([g_meas]),
                             gripper_gains=(C.GRIPPER_MIT_KP, C.GRIPPER_MIT_KD, 0.0))
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.02)
        dev.close()

    if cycles and cycle_rows:
        cycles.append((clamp_now, cycle_rows.copy()))

    a = np.array(rows)
    np.savetxt(args.out, a, delimiter=",", comments="",
               header="t,tau_meas_Nm,cmd_pos_rad,g_meas_rad,lead_rad,clamp_limit_Nm")
    print(f"\n共 {len(a)} 拍 -> {args.out}")
    print(f"{'循环':>4} {'上限设定':>9} {'峰值 g_tau':>10} {'稳态 g_tau':>10} {'命令超前峰值':>12} {'稳态位置':>10}")
    for i, (clamp, ridx) in enumerate(cycles):
        seg = a[ridx]
        peak = float(np.abs(seg[:, 1]).max())
        # 稳态 = 该段后 40% 的 g_tau 中位数（已顶住、抖动稳定）
        tail = seg[int(len(seg) * 0.6):, 1]
        steady = float(np.median(tail)) if len(tail) else float("nan")
        lead = float(np.degrees(np.abs(seg[:, 4]).max()))
        gpos = float(np.median(seg[int(len(seg) * 0.6):, 3])) if len(tail) else float("nan")
        print(f"{i:>4} {clamp:9.2f} {peak:10.3f} {steady:10.3f} {lead:11.2f}° {gpos:10.3f}")
    if cycles:
        print("\n判读：稳态 ≈ 上限设定 → 限幅有效；稳态 ≪ 设定 → DM 的 MIT kp 缩放吃掉了"
              "（见 hardware_controller._limit_gripper_force 备注）。")
        print("      再拿厨房秤读数对照：能夹住目标物体又不压坏，就取那个上限。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
