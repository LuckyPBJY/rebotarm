#!/usr/bin/env python3
"""JointController 不变量回归检查（离线，不碰真机）。

为什么需要：2026-10-06 加"卡住时冻结积分"时，把局部变量命名成 `v`，
**覆盖了本拍要下发的速度前馈**，导致 MIT 的 `kd·(v_des − v_meas)` 恒为 0——
阻尼和前馈全丢。症状（当时都出现了）：
  - 遥测里 vcmd 峰值超过整形器上限（因为记的是实测速度）
  - 停住后来回抽动（没有阻尼）
  - 慢速跟踪误差变大
这个脚本把几条**必须成立的不变量**钉住，改代码后先跑它。

用法：
    python scripts/check_joint_controller_invariants.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config as C  # noqa: E402
from rebot_b601_teleop.joint_controller import JointController  # noqa: E402

DT = 0.02
FAILS: list[str] = []


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✅' if ok else '❌'} {tag}  {detail}")
    if not ok:
        FAILS.append(tag)


def mk(**kw) -> JointController:
    # 用**宽松限位**：本测试只关心前馈与积分逻辑，不想被"J2/J3 上限是 0°
    # 触发限位保护冻结积分"干扰（那是另一条正确的逻辑，已在别处覆盖）。
    kw.setdefault("ki", 10.0)  # Exercise integration even when the production default is zero.
    jc = JointController(6, vmax=0.6, joint_lower=np.full(6, -10.0),
                         joint_upper=np.full(6, 10.0), **kw)
    jc.reset(np.zeros(6))
    return jc


def main() -> int:
    print("=" * 78)
    print("1) 速度前馈必须等于整形器输出，且不超过 vmax")
    print("=" * 78)
    jc = mk()
    tgt = np.zeros(6)
    tgt[1] = -1.0
    vpk, mismatch = 0.0, 0.0
    for _ in range(300):
        cmd = jc.step(tgt, np.zeros(6), DT, np.zeros(6))
        vpk = max(vpk, float(np.abs(cmd.vel).max()))
        mismatch = max(mismatch, float(np.abs(cmd.vel - jc.shaper.v).max()))
    check("速度前馈 = 整形器输出", mismatch < 1e-12, f"最大偏差 {mismatch:.2e}")
    check("速度前馈 ≤ vmax", vpk <= 0.6 + 1e-9, f"峰值 {vpk:.3f} rad/s")
    check("确实用上了前馈（非恒 0）", vpk > 0.5, f"峰值 {vpk:.3f} rad/s")

    print()
    print("=" * 78)
    print("2) 卡住时积分减速、慢速拖动不误伤")
    print("=" * 78)

    def run(kind, n=600):
        c = mk()
        c.shaper.reset(np.full(6, 1.0))       # 指令预置到位，保证"指令静止"判据成立
        for k in range(n):
            if kind == "hold":
                q, v, t = 0.0, 0.0, 1.0
            else:
                q = min(1.0, 0.05 * k * DT)
                v, t = 0.05, q + 0.05
            c.step(np.full(6, t), np.full(6, q), DT, np.full(6, v))
        return c.integ[1]

    hold_gate = run("hold")
    hold_no = None
    c = mk(rest_gate_enable=False)
    c.shaper.reset(np.full(6, 1.0))
    for _ in range(600):
        c.step(np.full(6, 1.0), np.zeros(6), DT, np.zeros(6))
    hold_no = c.integ[1]
    check("卡住 12s：门控版积分明显小于不门控", hold_gate < hold_no - 0.5,
          f"门控 {hold_gate:.2f} vs 不门控 {hold_no:.2f} N·m")
    slow = run("slow")
    check("慢速拖动不被误伤（积分照常增长）", slow > 1.0, f"积分 {slow:.2f} N·m")

    print()
    print("=" * 78)
    print("3) 摩擦前馈：力矩有界、速率受限")
    print("=" * 78)
    jc = mk(friction_comp=True)
    tgt = np.full(6, -0.5)
    mx = 0.0
    rate_viol = 0.0
    prev = None
    for _ in range(400):
        cmd = jc.step(tgt, np.zeros(6), DT, np.zeros(6))
        # 摩擦前馈 = 总 tau 减去积分
        ff = cmd.tau - jc.integ
        mx = max(mx, float(np.abs(ff).max()))
        # 速率限制只加在**静摩擦项**上（动摩擦项是指令速度的纯前馈，没有反馈回路，
        # 可以快）；所以这里直接读内部状态量测它的变化率。
        if prev is not None:
            rate_viol = max(rate_viol, float((np.abs(jc._fric_static - prev) / DT).max()))
        prev = jc._fric_static.copy()
    fc_max = float(np.max(C.FRICTION_FC))
    bound = (C.FRICTION_KE + C.FRICTION_KV) * fc_max
    check("摩擦前馈力矩有界", mx <= bound + 1e-6, f"最大 {mx:.3f} ≤ 上限 {bound:.3f} N·m")
    check("静摩擦项速率受限", rate_viol <= C.FRICTION_RATE + 1e-6,
          f"最大 {rate_viol:.3f} ≤ {C.FRICTION_RATE} N·m/s")
    jc2 = mk(friction_comp=False)   # 显式关闭
    cmd = jc2.step(tgt, np.zeros(6), DT, np.zeros(6))
    check("关闭时摩擦前馈为 0", abs(float(np.abs(cmd.tau - jc2.integ).max())) < 1e-12)
    check("默认配置里摩擦前馈已启用", bool(C.FRICTION_COMP_ENABLE), f"ke={C.FRICTION_KE} kv={C.FRICTION_KV}")

    print()
    print("=" * 78)
    print(f"总结：{'全部通过 ✅' if not FAILS else '失败 ❌ ' + ' / '.join(FAILS)}")
    print("=" * 78)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
