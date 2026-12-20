#!/usr/bin/env python3
"""只读读取 reBot Arm B601-DM 各关节的当前状态。

安全说明：
  本脚本只做三件事 —— 打开串口、发送反馈查询帧、解析回复。
  不调用 enable / disable / set_zero_position / ensure_mode / write_register，
  因此不会使能电机、不会写入任何参数、不会产生任何运动指令。

用法：
  python3 tools/read_arm_state.py --port /dev/ttyACM1
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from motorbridge import Controller

# B601-DM 电机型号：1~3 号为大扭矩 J4340P，4~7 号为 J4310
DEFAULT_MODELS = {
    1: "4340P",
    2: "4340P",
    3: "4340P",
    4: "4310",
    5: "4310",
    6: "4310",
    7: "4310",
}


def parse_ids(spec: str) -> list[int]:
    ids: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    return ids


def read_one(ctrl: Controller, motor_id: int, model: str, attempts: int = 20) -> dict | None:
    motor = ctrl.add_damiao_motor(motor_id, motor_id + 0x10, model)
    try:
        motor.request_feedback()
        for _ in range(attempts):
            ctrl.poll_feedback_once()
            st = motor.get_state()
            if st is not None:
                return {
                    "joint": motor_id,
                    "model": model,
                    "pos": st.pos,
                    "vel": st.vel,
                    "torq": st.torq,
                    "t_mos": st.t_mos,
                    "t_rotor": st.t_rotor,
                    "status": st.status_code,
                }
            time.sleep(0.008)
        return None
    finally:
        motor.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="只读读取 B601-DM 关节状态")
    ap.add_argument("--port", default="/dev/ttyACM1", help="串口设备，默认 /dev/ttyACM1")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--ids", default="1-7", help="要读取的关节，如 1-7 或 1,3,7")
    ap.add_argument("--settle-ms", type=int, default=0, help="打开串口后的等待时间")
    args = ap.parse_args()

    if args.settle_ms:
        time.sleep(args.settle_ms / 1000.0)

    ctrl = Controller.from_dm_serial(args.port, args.baud)
    try:
        rows = []
        for jid in parse_ids(args.ids):
            rows.append(read_one(ctrl, jid, DEFAULT_MODELS.get(jid, "4310")))
    finally:
        ctrl.close()

    print(f"\n串口 {args.port} @ {args.baud}  (只读查询，未使能任何电机)\n")
    header = f"{'关节':<4} {'型号':<7} {'位置(rad)':>11} {'位置(deg)':>11} {'速度(rad/s)':>12} {'力矩(Nm)':>10} {'MOS°C':>7} {'转子°C':>7} {'status':>7}"
    print(header)
    print("-" * len(header))
    ok = 0
    for r in rows:
        if r is None:
            print(f"{'?':<4} {'':<7} {'-- 无回复 --':>11}")
            continue
        ok += 1
        print(
            f"J{r['joint']:<3} {r['model']:<7} {r['pos']:>+11.4f} {math.degrees(r['pos']):>+11.2f} "
            f"{r['vel']:>+12.4f} {r['torq']:>+10.3f} {r['t_mos']:>7.1f} {r['t_rotor']:>7.1f} {r['status']:>7}"
        )
    print(f"\n读取成功 {ok}/{len(rows)}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
