#!/usr/bin/env python3
"""渲染 URDF 里某个 link 的装配体，用来离线检查零件对齐（不用开 RViz）。

原理：读 URDF → 取目标 link 的每个 <visual> → mesh 按 <origin> 的 xyz/rpy
变换到 link 坐标系 → 全部三角形塞进一个 Poly3DCollection（按深度排序，避免
matplotlib 多集合互相遮挡出错）→ 每个 mesh 一个颜色。

用法::

    python scripts/render_urdf.py URDF --link finger_left_link
    python scripts/render_urdf.py URDF --link finger_left_link --views front top side iso
    python scripts/render_urdf.py URDF --link finger_left_link \
        --mesh-tf finger_left_body="0 0 0 0 3.1416 0"
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from render_stl import load_stl  # 同目录


def rpy_to_mat(rpy) -> np.ndarray:
    """URDF 固定轴 XYZ 外旋 rpy → 3x3 旋转矩阵（R = Rz @ Ry @ Rx）。"""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def parse_xyzrpy(el):
    if el is None:
        return np.zeros(3), np.zeros(3)
    xyz = np.array([float(v) for v in el.get("xyz", "0 0 0").split()])
    rpy = np.array([float(v) for v in el.get("rpy", "0 0 0").split()])
    return xyz, rpy


def link_visuals(urdf: Path, link: str):
    root = ET.parse(urdf).getroot()
    for l in root.findall("link"):
        if l.get("name") != link:
            continue
        out = []
        for i, v in enumerate(l.findall("visual")):
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename")
            scale = np.array([float(x) for x in mesh.get("scale", "1 1 1").split()])
            xyz, rpy = parse_xyzrpy(v.find("origin"))
            out.append((v.get("name", f"visual{i}"), fn, xyz, rpy, scale))
        return out
    raise SystemExit(f"link {link!r} not found in {urdf}")


PALETTE = [
    (0.85, 0.30, 0.20), (0.20, 0.50, 0.85), (0.25, 0.70, 0.30),
    (0.90, 0.75, 0.15), (0.60, 0.30, 0.75), (0.15, 0.70, 0.70),
    (0.80, 0.40, 0.60), (0.50, 0.50, 0.50),
]


def build(urdf: Path, link: str, mesh_tf: dict):
    base = urdf.parent
    tris_all, colors_all, legend = [], [], []
    for i, (name, fn, xyz, rpy, scale) in enumerate(link_visuals(urdf, link)):
        if name in mesh_tf:
            xyz, rpy = mesh_tf[name]
        path = (base / fn).resolve()
        if not path.exists():
            print(f"  缺失: {fn}")
            continue
        tris = load_stl(path) * scale
        tris = tris @ rpy_to_mat(rpy).T + xyz
        col = np.array(PALETTE[i % len(PALETTE)])
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        light = np.array([0.4, -0.5, 0.75])
        light /= np.linalg.norm(light)
        shade = 0.45 + 0.55 * np.clip(n @ light, 0, 1)
        tris_all.append(tris)
        colors_all.append(np.clip(col[None, :] * shade[:, None], 0, 1))
        legend.append((name, col, len(tris)))
    if not tris_all:
        raise SystemExit("没有任何 mesh 被加载")
    return np.concatenate(tris_all), np.concatenate(colors_all), legend


VIEWS = {"iso": (22, -58), "iso2": (18, 122), "front": (2, -90), "back": (2, 90),
         "side": (2, 0), "top": (89, -90), "bottom": (-89, -90)}


def render(tris, colors, out: Path, view: str, size=(1400, 1000), legend=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    elev, azim = VIEWS[view]
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    ax = fig.add_subplot(projection="3d")
    pc = Poly3DCollection(tris, facecolors=colors, linewidths=0, antialiased=False)
    pc.set_zsort("average")
    ax.add_collection3d(pc)
    flat = tris.reshape(-1, 3)
    lo, hi = flat.min(0), flat.max(0)
    mid, span = (hi + lo) / 2, float((hi - lo).max()) * 0.55
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    txt = " | ".join(n for n, _, _ in (legend or []))
    ax.set_title(
        f"{out.stem}   [{txt}]\n"
        f"mm:  x {lo[0]:.0f}..{hi[0]:.0f}   y {lo[1]:.0f}..{hi[1]:.0f}   z {lo[2]:.0f}..{hi[2]:.0f}",
        fontsize=8,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("urdf")
    ap.add_argument("--link", required=True)
    ap.add_argument("--views", nargs="+", default=["iso"])
    ap.add_argument("--out-dir", default="/tmp/urdf_render")
    ap.add_argument("--scale", type=float, default=1000.0, help="米→毫米（默认 x1000）")
    ap.add_argument("--mesh-tf", nargs="*", default=[],
                    help='覆盖某 mesh 的 origin，单位 mm/deg: name="x y z r p y"')
    a = ap.parse_args()

    mesh_tf = {}
    for spec in a.mesh_tf:
        name, vals = spec.split("=")
        v = [float(x) for x in vals.replace(",", " ").split()]
        mesh_tf[name] = (np.array(v[:3]) / a.scale, np.deg2rad(v[3:6]))

    tris, colors, legend = build(Path(a.urdf), a.link, mesh_tf)
    tris = tris * a.scale
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for view in a.views:
        out = out_dir / f"{a.link}_{view}.png"
        render(tris, colors, out, view, legend=legend)
        print(f"✅ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
