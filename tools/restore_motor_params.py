#!/usr/bin/env python3
"""把 config/rebotarm_dm.yaml 里的 POS_VEL 参数写回 7 个电机并存 flash。

用途：MotorBridge Studio 的 "Write Default Params" 会用它自己的模板覆盖
电机内部参数（J4~J6 的 vel_kp 会被改回 0.00372，导致振荡复发）。用它恢复。

默认只做"读回比对 + 报告"，加 --apply 才真正写入。

用法：
    python tools/restore_motor_params.py            # 只检查，不修改
    python tools/restore_motor_params.py --apply    # 写入并存 flash
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml
from motorbridge import Controller

CFG_PATH = Path("/home/fsh/zhaohao/rebotarm/reBotArm_control_py/config/rebotarm_dm.yaml")
PORT = "/dev/rebot_arm"


def load_expected() -> dict[int, tuple[float, float, float, float]]:
    cfg = yaml.safe_load(open(CFG_PATH, encoding="utf-8"))
    out = {}
    for j in cfg["joints"]:
        name = j["name"]
        jid = 7 if name == "gripper" else int(name.replace("joint", ""))
        pv = j["POS_VEL"]
        out[jid] = (pv["vel_kp"], pv["vel_ki"], pv["pos_kp"], pv["pos_ki"])
    return out


def main() -> int:
    apply = "--apply" in sys.argv
    want = load_expected()
    c = Controller.from_dm_serial(PORT, 921600)
    bad = []
    print(f"{'关节':8s}{'vel_kp':>22s}{'vel_ki':>18s}{'pos_kp':>18s}{'pos_ki':>16s}   状态")
    for jid in range(1, 8):
        model = "4340P" if jid <= 3 else "4310"
        m = c.add_damiao_motor(jid, jid + 0x10, model)
        try:
            got = [m.get_register_f32(r, 800) for r in (25, 26, 27, 28)]
            w = want[jid]
            ok = all(abs(a - b) < 1e-4 for a, b in zip(got, w))
            if not ok:
                bad.append(jid)
            label = "夹爪" if jid == 7 else f"J{jid}"
            print(f"{label:8s}" + "".join(f"{g:>11.5g}/{v:<9.5g}" for g, v in zip(got, w))
                  + f"   {'✅' if ok else '❌ 需恢复'}")
            if apply and not ok:
                for rid, v in zip((25, 26, 27, 28), w):
                    m.write_register_f32(rid, v)
                    time.sleep(0.05)
                m.store_parameters()
                time.sleep(0.3)
                back = [m.get_register_f32(r, 800) for r in (25, 26, 27, 28)]
                ok2 = all(abs(a - b) < 1e-4 for a, b in zip(back, w))
                print(f"         → 已写入并存 flash: {'✅ 成功' if ok2 else '❌ 失败'}")
        finally:
            m.close()
    c.close()
    if not bad:
        print("\n✅ 全部与配置文件一致，无需处理。")
    elif apply:
        print(f"\n已恢复 {len(bad)} 个关节: {bad}")
    else:
        print(f"\n⚠️ 以下关节与配置不一致: {[('夹爪' if j == 7 else f'J{j}') for j in bad]}")
        print("   执行 `--apply` 可写入并存储恢复。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
