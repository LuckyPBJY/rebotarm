#!/usr/bin/env python3
"""实测控制回路延迟（CAN 往返 + 采样结构），供摩擦前馈的稳定性设计使用。

为什么要实测：离线设计里"延迟几拍"直接决定"静摩擦前馈会不会自激"。
之前离线台的延迟结论不可信（被控对象模型太粗），所以拿真实数字。

做法：
  1. MIT 撑住，静止 2 秒记录基线
  2. 对 J4 给一个明确的**阶跃**命令（0.05 rad ≈ 2.9°，安全）
  3. 50 Hz 逐拍记录 命令 / 实测位置 / 实测力矩
  4. 找"命令已经变了、但实测还没动"的拍数 = 回路延迟（拍）
  5. 另外直接给 `read_state()` 计时 200 次，量总线往返耗时

安全：只动一个小关节、只走 2.9°。夹爪空载。

用法：
    python scripts/measure_can_delay.py
    python scripts/measure_can_delay.py --joint 4 --step-deg 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config as C  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402

DT = 1.0 / 50.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=C.DEFAULT_ARM_PORT)
    ap.add_argument("--joint", type=int, default=4, help="用哪个关节做阶跃（1~6）")
    ap.add_argument("--step-deg", type=float, default=2.9)
    ap.add_argument("--baseline", type=float, default=2.0, help="阶跃前的静止时长 s")
    ap.add_argument("--out", default="/tmp/can_delay.csv")
    args = ap.parse_args()
    j = args.joint - 1

    # ⚠️ 必须显式 control_mode="mit"：默认是 pos_vel，那样发 MIT 帧会被电机静默忽略
    dev = RebotB601DMInterface(port=args.port, arm_vlim=C.DEFAULT_VLIM, control_mode="mit")
    dev.connect()
    time.sleep(0.3)
    dev.enable(mit_gains=(C.MIT_KP_DEFAULT, C.MIT_KD_DEFAULT))
    time.sleep(0.5)
    q = dev.read_arm_positions().copy()

    # ---- 总线往返耗时：直接给 read_state 计时 ----
    t0 = time.perf_counter()
    for _ in range(200):
        dev.read_state()
    bus_ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"\nread_state() 单次耗时（含串口往返+解析）= {bus_ms:.2f} ms")

    kp = np.full(6, C.MIT_KP_DEFAULT)
    kd = np.full(6, C.MIT_KD_DEFAULT)
    rows: list[list[float]] = []
    t_start = time.monotonic()
    n_base = int(args.baseline / DT)
    n_after = int(1.5 / DT)
    next_t = time.monotonic()
    for k in range(n_base + n_after):
        step = 0.0 if k < n_base else np.radians(args.step_deg)
        tgt = q.copy()
        tgt[j] += step
        dev.send_mit(tgt, np.zeros(6), kp, kd, np.zeros(6),
                     np.array([C.GRIPPER_CLOSED_RAD]),
                     gripper_gains=(C.GRIPPER_MIT_KP, C.GRIPPER_MIT_KD, 0.0))
        pos, vel, tau = dev.read_state()
        rows.append([time.monotonic() - t_start, float(tgt[j]), float(pos[j]), float(vel[j]),
                     float(tau[j]), float(pos[6])])
        next_t += DT
        sl = next_t - time.monotonic()
        if sl > 0:
            time.sleep(sl)
    a = np.array(rows)
    np.savetxt(args.out, a, delimiter=",",
               header="t,tgt,q_meas,v_meas,tau_meas,g_meas", comments="")

    k_step = n_base
    base_trq = a[max(0, n_base - 30):n_base, 4].mean()
    base_q = a[max(0, n_base - 30):n_base, 2].mean()
    print(f"  阶跃前：tgt={np.degrees(a[n_base-1,1]):.3f}° q={np.degrees(a[n_base-1,2]):.3f}° "
          f"tau={a[n_base-1,4]:.3f}   阶跃后首拍：tgt={np.degrees(a[n_base,1]):.3f}° "
          f"（命令跳变 {(np.degrees(a[n_base,1]-a[n_base-1,1])):.3f}°）")
    # 第几拍实测力矩开始偏离基线 / 位置开始动
    dtau = np.abs(a[:, 4] - base_trq)
    dq = np.abs(a[:, 2] - base_q)
    i_tau = next((i for i in range(k_step, len(a)) if dtau[i] > 0.02), None)
    i_q = next((i for i in range(k_step, len(a)) if dq[i] > 0.0005), None)
    gt = a[:, 5]
    i_g = next((i for i in range(k_step, len(a)) if abs(gt[i] - gt[k_step - 1]) > 1e-4), None)

    print(f"阶跃发生在第 {k_step} 拍（t={k_step*DT:.2f}s），命令 J{args.joint} +{args.step_deg}°")
    print(f"  实测力矩开始变化的拍数: {i_tau}   → 延迟 {(i_tau-k_step) if i_tau else 'n/a'} 拍")
    print(f"  实测位置开始变化的拍数: {i_q}     → 延迟 {(i_q-k_step) if i_q else 'n/a'} 拍")
    print("  （位置有编码器量化，力矩更灵敏，以力矩为准）")
    print(f"\n逐拍（阶跃前后各 8 拍）：")
    print("   拍   cmd(deg)  q(deg)    v        tau")
    for i in range(max(0, k_step - 4), min(len(a), k_step + 10)):
        print(f"  {i:4d} {np.degrees(a[i,1]):8.3f} {np.degrees(a[i,2]):8.3f} "
              f"{a[i,3]:8.3f} {a[i,4]:8.3f}")
    print(f"\n数据存到 {args.out}")

    for _ in range(20):
        dev.send_mit(q, np.zeros(6), kp, kd, np.zeros(6), np.array([C.GRIPPER_CLOSED_RAD]),
                     gripper_gains=(C.GRIPPER_MIT_KP, C.GRIPPER_MIT_KD, 0.0))
        time.sleep(0.02)
    dev.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
