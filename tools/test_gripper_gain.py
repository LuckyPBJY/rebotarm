#!/usr/bin/env python3
"""测试夹爪 J7 在 POS_VEL 模式下不同 vel_kp 的保持稳定性。

流程：对每个候选 vel_kp：
   1. 写入寄存器 25（只写 RAM，不存 flash）
   2. 命令夹爪移动到中间开度并保持
   3. 高频采样位置，统计保持阶段的振荡幅度

安全：vlim 用 1.0 rad/s（比出厂 3.0 慢）；结束后返回标定闭合位并失能。
"""

from __future__ import annotations

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from motorbridge import Controller, Mode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xr_teleop/rebot_b601_teleop"))
from rebot_b601_teleop import config as gripper_config

CANDIDATES = [0.00372, 0.008, 0.0008]     # 电机现值 / 我们给 J4-J6 的值 / 配置文件的值
TARGET_OPEN = gripper_config.gripper_travel_to_motor_rad(
    0.5 * gripper_config.GRIPPER_TRAVEL_M
)  # 当前标定的半开位置
VLIM = 1.0                                  # rad/s
SAMPLE_S = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0

OUT = Path("/home/fsh/zhaohao/rebotarm/logs")
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / f"gripper_gain_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"


def main() -> int:
    c = Controller.from_dm_serial("/dev/rebot_arm", 921600)
    m = c.add_damiao_motor(7, 0x17, "4310")
    m.ensure_mode(Mode.POS_VEL, 1000)
    m.set_can_timeout_ms(0)
    m.enable()
    time.sleep(0.5)

    fh = open(CSV, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(["vel_kp", "t", "pos", "vel", "tau"])
    stats = []

    try:
        for vkp in CANDIDATES:
            m.write_register_f32(25, vkp)
            time.sleep(0.3)
            # 先移动到目标开度
            t0 = time.time()
            while time.time() - t0 < 3.0:
                m.send_pos_vel(TARGET_OPEN, VLIM)
                time.sleep(0.005)
            time.sleep(1.5)          # 等运动结束
            # 保持并采样
            t0 = time.time()
            pos = []
            while time.time() - t0 < SAMPLE_S:
                m.send_pos_vel(TARGET_OPEN, VLIM)
                m.request_feedback()
                c.poll_feedback_once()
                st = m.get_state()
                if st is not None:
                    tt = time.time() - t0
                    w.writerow([f"{vkp:.5f}", f"{tt:.5f}",
                                f"{st.pos:.6f}", f"{st.vel:.6f}", f"{st.torq:.6f}"])
                    pos.append(st.pos)
                time.sleep(0.004)
            fh.flush()
            arr = np.degrees(np.array(pos))
            dt = SAMPLE_S / max(len(arr), 1)
            pp = arr.max() - arr.min()
            sd = arr.std()
            cnt = pp / 0.0219727
            f0 = 0.0
            if len(arr) > 16:
                x = arr - arr.mean()
                X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                fr = np.fft.rfftfreq(len(arr), dt)
                f0 = float(fr[int(np.argmax(X[1:]) + 1)])
            stats.append((vkp, np.mean(arr), pp, cnt, sd, f0, len(arr)))
            print(f"vel_kp={vkp:.5f}  均值={np.mean(arr):+8.3f}°  峰峰={pp:6.3f}°"
                  f"({cnt:5.1f}计数)  标准差={sd:.4f}  主频={f0:4.2f}Hz  采样{len(arr)}")
    finally:
        fh.close()
        # 恢复夹爪到闭合位并失能
        t0 = time.time()
        while time.time() - t0 < 3.0:
            m.send_pos_vel(gripper_config.GRIPPER_CLOSED_RAD, VLIM)
            time.sleep(0.005)
        time.sleep(1.0)
        m.disable()
        m.close()
        c.close()
        print("\n夹爪已闭合、电机已失能。")

    print("\n" + "=" * 76)
    print("夹爪 vel_kp 对比")
    print("=" * 76)
    print(f"{'vel_kp':>10s}{'峰峰(°)':>11s}{'编码器计数':>12s}{'标准差(°)':>12s}{'主频(Hz)':>11s}   判定")
    best = min(stats, key=lambda s: s[2])
    for vkp, mean, pp, cnt, sd, f0, n in stats:
        v = "✅ 干净" if pp <= 0.05 else ("⚠️ 有抖动" if pp <= 0.3 else "❌ 明显振荡")
        print(f"{vkp:>10.5f}{pp:>11.3f}{cnt:>12.1f}{sd:>12.4f}{f0:>11.2f}   {v}")
    print(f"\n振荡最小的是 vel_kp = {best[0]:.5f}（峰峰 {best[2]:.3f}°）")
    print(f"数据: {CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
