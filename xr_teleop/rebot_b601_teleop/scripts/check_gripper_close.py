#!/usr/bin/env python3
"""检查柔性夹爪的闭合：两片指爪在不同指爪行程下的最小间隙 + 出图。

为什么需要这个：官方 URDF 的 `finger_left/finger_right` 限位 [0, 0.05] 是
**硬指片**的几何（q=0 时两片刚好贴合）。换成 TPU 柔性指片后，指片比硬指片窄
1.83 mm/侧，所以直接沿用官方限位会出现"夹爪合不拢"——q=0 时两片还差 3.65 mm。
本脚本把两个指尖的间隙量出来，确认修好之后 q=0 正好贴合、q=0.05 是全开。

用法::

    python scripts/check_gripper_close.py            # 打印表 + 出图
    python scripts/check_gripper_close.py --png /tmp/g.png
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from render_stl import load_stl
from render_urdf import link_visuals, rpy_to_mat

HERE = Path(__file__).resolve().parent
DEFAULT_URDF = HERE / "../../assets/reBot_Arm_DM/urdf/ReBot_Arm_DM.urdf"


def joint_origin(urdf: Path, joint: str):
    root = ET.parse(urdf).getroot()
    for j in root.findall("joint"):
        if j.get("name") == joint:
            o = j.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            return xyz, axis
    raise SystemExit(f"joint {joint} not found")


def link_meshes(urdf: Path, link: str, shift: np.ndarray, kind: str = "visual"):
    """kind='visual' 取 <visual>，kind='collision' 取 <collision>（两套都按 origin 变换）。"""
    out = []
    if kind == "visual":
        items = [(n, f, x, r, s) for n, f, x, r, s in link_visuals(urdf, link)]
    else:
        root = ET.parse(urdf).getroot()
        items = []
        for l in root.findall("link"):
            if l.get("name") != link:
                continue
            for i, c in enumerate(l.findall("collision")):
                m = c.find("geometry/mesh")
                if m is None:
                    continue
                o = c.find("origin")
                xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
                scale = np.array([float(v) for v in m.get("scale", "1 1 1").split()])
                items.append((f"collision{i}:{Path(m.get('filename')).name}", m.get("filename"), xyz, rpy, scale))
    for name, fn, xyz, rpy, scale in items:
        tris = load_stl((urdf.parent / fn).resolve()) * scale
        out.append((name, tris @ rpy_to_mat(rpy).T + xyz + shift))
    return out


def min_gap(a_list, b_list, stride=3, only_a=None, only_b=None):
    from scipy.spatial import cKDTree
    best, pair = 1e9, None
    for na, ta in a_list:
        if only_a and na not in only_a:
            continue
        pa = ta.reshape(-1, 3)[::stride]
        tree = cKDTree(np.concatenate([tb.reshape(-1, 3)[::stride] for nb, tb in b_list
                                       if not only_b or nb in only_b]))
        d, _ = tree.query(pa)
        if d.min() < best:
            best, pair = d.min(), na
    return best * 1000, pair


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    ap.add_argument("--png", default="/tmp/gripper_close.png")
    ap.add_argument("--qs", nargs="*", type=float, default=[0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05])
    a = ap.parse_args()
    urdf = Path(a.urdf).resolve()
    o_l, ax_l = joint_origin(urdf, "finger_left")
    o_r, ax_r = joint_origin(urdf, "finger_right")

    print(f"URDF: {urdf}")
    print(f"  finger_left  origin={o_l} axis={ax_l}")
    print(f"  finger_right origin={o_r} axis={ax_r}")
    print(f"\n{'q (m)':>7} {'单侧 (mm)':>10} {'指爪间隙(视觉)':>15} {'指爪间隙(碰撞)':>15} "
          f"{'碰撞体最近':>11}  最近的一对")
    rows = []
    for q in a.qs:
        sl = o_l + q * ax_l
        sr = o_r + (-q) * ax_r          # mimic multiplier = -1
        L = link_meshes(urdf, "finger_left_link", sl)
        R = link_meshes(urdf, "finger_right_link", sr)
        CL = link_meshes(urdf, "finger_left_link", sl, kind="collision")
        CR = link_meshes(urdf, "finger_right_link", sr, kind="collision")
        fgap, _ = min_gap(L, R, only_a={"finger_left_body"}, only_b={"finger_right_body"})
        cgap, _ = min_gap(CL, CR, only_a={n for n, _ in CL if "finger" in n},
                          only_b={n for n, _ in CR if "finger" in n})
        cmin, cpair = min_gap(CL, CR)
        rows.append((q, fgap, cgap, cmin))
        print(f"{q:7.3f} {q * 1000:10.2f} {fgap:15.2f} {cgap:15.2f} {cmin:11.2f}  {cpair}")
    ok = rows[0][1] < 0.25 and rows[-1][1] > 60
    print(f"\n闭合(q=0) 两指间隙 {rows[0][1]:.2f} mm；全开(q=0.05) 两指开口 "
          f"{rows[-1][1]:.1f} mm（全碰撞体最近 {rows[-1][3]:.1f} mm）")
    print("结论:", "✅ 闭合正常（q=0 两片刚好贴合）" if ok else "❌ 闭合仍不对，检查关节原点/限位")
    if abs(rows[0][2] - rows[0][1]) > 0.3:
        print(f"⚠️ 碰撞体与视觉不一致（{rows[0][2]:.2f} vs {rows[0][1]:.2f} mm），检查 <collision> 配置")
    else:
        print(f"碰撞体与视觉一致 ✅（q=0 间隙 {rows[0][2]:.2f} mm）")

    # ---- 出图：3 个开度各一张俯视图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    show = [a.qs[0], a.qs[len(a.qs) // 2], a.qs[-1]]
    idx_of = lambda q: min(range(len(a.qs)), key=lambda k: abs(a.qs[k] - q))  # noqa: E731
    fig = plt.figure(figsize=(19, 7), dpi=100)
    for i, q in enumerate(show):
        for j, (elev, azim, tag) in enumerate([(89, -90, "top x-y"), (2, -90, "side x-z")]):
            ax = fig.add_subplot(2, 3, j * 3 + i + 1, projection="3d")
            sl = o_l + q * ax_l
            sr = o_r + (-q) * ax_r
            tris, cols = [], []
            pal = {"finger_left_body": (0.80, 0.25, 0.15), "finger_right_body": (0.20, 0.45, 0.85),
                   "finger_left_soft_mount": (0.85, 0.75, 0.55),
                   "finger_right_soft_mount": (0.55, 0.70, 0.85)}
            for link, shift in (("finger_left_link", sl), ("finger_right_link", sr)):
                for name, t in link_meshes(urdf, link, shift):
                    c = np.array(pal.get(name, (0.5, 0.5, 0.5)))
                    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                    light = np.array([0.4, -0.4, 0.8]); light /= np.linalg.norm(light)
                    shade = 0.45 + 0.55 * np.clip(n @ light, 0, 1)
                    tris.append(t); cols.append(np.clip(c[None, :] * shade[:, None], 0, 1))
            tris, cols = np.concatenate(tris), np.concatenate(cols)
            pc = Poly3DCollection(tris, facecolors=cols, linewidths=0, antialiased=False)
            pc.set_zsort("average")
            ax.add_collection3d(pc)
            flat = tris.reshape(-1, 3)
            lo, hi = flat.min(0), flat.max(0)
            mid, span = (lo + hi) / 2, float((hi - lo).max()) * 0.52
            ax.set_xlim(mid[0] - span, mid[0] + span)
            ax.set_ylim(mid[1] - span, mid[1] + span)
            ax.set_zlim(mid[2] - span, mid[2] + span)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            ax.set_title(f"q={q * 1000:.0f} mm/side  {tag}  (finger gap {rows[idx_of(q)][1]:.1f} mm)",
                         fontsize=9)
    fig.tight_layout()
    fig.savefig(a.png, facecolor="white")
    print(f"出图: {a.png}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
