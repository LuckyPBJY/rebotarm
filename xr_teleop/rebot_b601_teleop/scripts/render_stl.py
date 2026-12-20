#!/usr/bin/env python3
"""把 STL 模型渲染成图片（只用 matplotlib，不依赖 trimesh/open3d），并打印零件尺寸。

用途：拿到官方 STL（夹爪指片/齿条/基座、D405 支架…）后先"看一眼"——
确认哪块是哪块、量出关键尺寸，再决定要不要打印、怎么打。

用法::

    python scripts/render_stl.py 文件1.stl 文件2.stl ...
    python scripts/render_stl.py --out-dir /tmp/renders --size 1200 目录/*.stl
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


def load_stl(path: Path) -> np.ndarray:
    """读 STL，返回 (N,3,3) 的三角形顶点数组。自动识别二进制/ASCII。"""
    raw = path.read_bytes()
    # 二进制：84 字节头 + 50 字节/三角
    if len(raw) >= 84:
        n = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + 50 * n and n > 0:
            rec = np.frombuffer(raw, dtype=np.uint8, count=50 * n, offset=84).reshape(n, 50)
            f = rec[:, :48].copy().view("<f4").reshape(n, 12)
            return f[:, 3:12].reshape(n, 3, 3).astype(np.float64)
    # ASCII
    tris, cur = [], []
    for line in raw.decode("utf-8", "ignore").splitlines():
        s = line.strip().split()
        if len(s) == 4 and s[0] == "vertex":
            cur.append([float(x) for x in s[1:]])
            if len(cur) == 3:
                tris.append(cur)
                cur = []
    if not tris:
        raise ValueError(f"{path.name}: 既不是二进制也不是 ASCII STL")
    return np.asarray(tris, dtype=np.float64)


def render(tris: np.ndarray, out: Path, size: tuple[int, int] = (1000, 800)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # 居中
    c = (tris.reshape(-1, 3).max(0) + tris.reshape(-1, 3).min(0)) / 2
    t = tris - c
    # 简单 Lambert 光照：用面法线点乘一个固定光向
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    light = np.array([0.4, -0.5, 0.75])
    light = light / np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    colors = np.stack([shade * 0.75, shade * 0.78, shade * 0.85, np.ones_like(shade)], axis=1)

    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(t, facecolors=colors, linewidths=0, antialiased=False))
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    span = float((hi - lo).max()) * 0.55
    mid = (hi + lo) / 2
    for setter, m in ((ax.set_xlim, mid[0]), (ax.set_ylim, mid[1]), (ax.set_zlim, mid[2])):
        setter(m - span, m + span)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:  # noqa: BLE001
        pass
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--size", nargs=2, type=int, default=[1000, 800])
    ap.add_argument("--max-faces", type=int, default=60000, help="超过就均匀抽样（渲染更快）")
    a = ap.parse_args()
    out_dir = Path(a.out_dir) if a.out_dir else None
    for f in a.files:
        p = Path(f)
        try:
            tris = load_stl(p)
        except Exception as e:  # noqa: BLE001
            print(f"❌ {p.name}: {e}")
            continue
        n0 = len(tris)
        if n0 > a.max_faces:
            idx = np.linspace(0, n0 - 1, a.max_faces).astype(int)
            tris = tris[idx]
        d = out_dir or p.parent / "renders"
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"{p.stem}.png"
        render(tris, out, tuple(a.size))
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        print(f"✅ {p.name:42s} {n0:6d} 三角 包围盒 "
              f"{hi[0]-lo[0]:6.1f} × {hi[1]-lo[1]:6.1f} × {hi[2]-lo[2]:6.1f} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
