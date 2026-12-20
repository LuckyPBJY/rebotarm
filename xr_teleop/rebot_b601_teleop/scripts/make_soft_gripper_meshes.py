#!/usr/bin/env python3
"""从官方 STEP 生成柔性夹爪的 URDF mesh，并打印两个手指 link 的 origin。

背景 / 为什么这样做
-------------------
官方 URDF 只有"硬指片"版本。柔性夹爪（TPU 指片 + 金属支架）要替换硬指片，
但这两个零件的 STEP 各自在自己的零件坐标系里，必须精确算出到 URDF
``finger_left_link`` / ``finger_right_link`` 的刚体变换。

这里不用人眼调，用**孔位**定：三对孔是硬约束
  * 支架的 2×2 四个孔（10 × 15 mm，r1.75 + 沉孔 r3.25）== 滑车
    ``02_Slider_Extension`` 的四个安装孔（也就是硬指片原来的安装孔）；
  * 指片内侧的三个孔（20 × 14 mm 直角三角形）
    == 支架"侧面"的三个螺丝孔（同样是 20 × 14）。
滑车在 link 坐标系里的四个孔由 ICP 配准得到（``colored_left_finger_carriage_grey.stl``，
残差 0.07 mm），于是整条链都有数值依据：

    滑车孔 -> 支架 -> 指片

生成的 mesh（统一放在 ``meshes/visual/``，单位米，保留**零件自身坐标系**）::

    soft_gripper_mount_L.stl   / soft_gripper_mount_R.stl   (R 为镜像件)
    soft_gripper_finger_L.stl  / soft_gripper_finger_R.stl

``_L`` 直接来自 STEP，装在 ``finger_left_link``；``_R`` 是 ``_L`` 关于自身 x 轴的
镜像（左右指片互为镜像件），装在 ``finger_right_link``。URDF 里的 <origin>
用本脚本打印的值。

用法::

    python scripts/make_soft_gripper_meshes.py        # 默认读描述包自带的 step/
    python scripts/make_soft_gripper_meshes.py --step-dir /来自/下载的/step \
        --out-dir ../../assets/reBot_Arm_DM/meshes/visual

素材来源（都能重新下载，本地副本可选）::

    # 柔性夹爪两个零件（生成 mesh 只需要这两个）
    # https://github.com/Seeed-Projects/reBot-DevArm/blob/main/hardware/reBot_B601_DM/
    #     3D_Printed_Parts/Soft_Gripper_Finger.step
    #     3D_Printed_Parts/Soft_Gripper_Mount.step
    # 整机装配 STEP（37 MB，只用来核对/重推坐标系；孔位变换就是拿它 + 单件 STEP 反解出来的）
    # https://github.com/Seeed-Projects/reBot-DevArm/blob/main/hardware/reBot_B601_DM/
    #     reBot_B601_DM_v1.1_20260625.step

本仓库里 Soft_Gripper_*.step 已随描述包放在
``assets/reBot_Arm_DM/step/`` —— **脚本只依赖这一份**（2026-10-11 已把下载来的
``assets/reBot_B601_DM_hardware/`` 删掉，需要重新下载的 URL 见上）。
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

# --------------------------------------------------------------------------
# 几何常量（单位 mm，全部来自 STEP / 装配体配准，勿手改）
# --------------------------------------------------------------------------

# 滑车（02_Slider_Extension）在 link 坐标系里的四个安装孔（ICP，残差 0.07mm）
CAR_HOLES_LINK = np.array([[-67.754, 14.743, 6.831], [-67.754, 14.743, -8.169],
                           [-67.754, 24.743, 6.831], [-67.754, 24.743, -8.169]])
CAR_FACE_X = -64.85            # 滑车与该支架的贴合面
CAR_CTR = np.array([CAR_FACE_X, 19.743, -0.669])

# 支架（Soft_Gripper_Mount）自身坐标系
MOUNT_FACE_Y = -15.0                                     # 2×2 孔板外表面
MOUNT_4H = np.array([[x, MOUNT_FACE_Y, z]
                     for x in (-5.15, 4.85) for z in (-7.5, 7.5)])
MOUNT_4H_CTR = np.array([-0.15, MOUNT_FACE_Y, 0.0])
MOUNT_SHELF_Z = 16.75                                    # 三孔所在的两个面
# 三孔三角形（与指片三孔一一对应；顺序 = 直角顶点, 14mm 边, 20mm 边）
MOUNT_TRI = np.array([[-9.13, -5.5], [-9.13, 8.5], [10.87, -5.5]])

# 指片（Soft_Gripper_Finger）自身坐标系
FING_TRI = np.array([[85.08, 146.63], [85.08, 132.63], [105.08, 146.63]])
FING_HALF_Z = 14.25

# 选定的装配方案：
#   mount option "B"：支架 (x,y,z) -> (y, -x, z)（这一支让两个指片夹紧时几乎贴合）
#   finger side = +1：指片贴在支架 +z 那个面（指片 z 带区间与原来的硬指片最接近）
MOUNT_OPT = "B"
FINGER_SIDE = +1


def rot_mount(opt: str) -> np.ndarray:
    """支架零件坐标系 -> link 坐标系的旋转（两个候选）。"""
    if opt == "A":
        return np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    return np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])


def place_mount(opt: str):
    R = rot_mount(opt)
    off = (MOUNT_4H - MOUNT_4H_CTR) @ R.T
    tgt = np.tile(CAR_CTR, (4, 1)) + off
    t = np.mean(tgt - MOUNT_4H @ R.T, axis=0)
    return R, t


def place_finger(side: int):
    """指片零件坐标系 -> 支架零件坐标系。"""
    R = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    fm = side * MOUNT_SHELF_Z
    ff = -side * FING_HALF_Z
    A = np.c_[FING_TRI, np.full(3, ff)]
    B = np.c_[MOUNT_TRI, np.full(3, fm)]
    return R, np.mean(B - A @ R.T, axis=0)


def mat_to_rpy(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> URDF 的固定轴 XYZ rpy（rad）。"""
    sy = -R[2, 0]
    cy = np.sqrt(max(0.0, 1.0 - sy * sy))
    if cy > 1e-8:
        return np.array([np.arctan2(R[2, 1], R[2, 2]),
                         np.arctan2(sy, cy),
                         np.arctan2(R[1, 0], R[0, 0])])
    return np.array([np.arctan2(-R[1, 2], R[1, 1]), np.arctan2(sy, cy), 0.0])


# --------------------------------------------------------------------------
# STEP -> 三角网格（保留零件坐标系）
# --------------------------------------------------------------------------

def step_triangles(path: Path, defl: float = 0.05) -> np.ndarray:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != 1:
        raise RuntimeError(f"cannot read {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, defl, False, 0.25, True)
    out = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            pts = [tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1)]
            flip = face.Orientation() == TopAbs_REVERSED
            for t in tri.Triangles():
                a, b, c = t.Get()
                if flip:
                    b, c = c, b
                out.append((pts[a - 1], pts[b - 1], pts[c - 1]))
        exp.Next()
    return np.array([[[p.X(), p.Y(), p.Z()] for p in f] for f in out])


def write_binary_stl(path: Path, tris: np.ndarray, scale: float = 1e-3) -> None:
    """tris: (N,3,3) mm  ->  binary STL in metres."""
    arr = tris * scale
    n = len(arr)
    nrm = np.cross(arr[:, 1] - arr[:, 0], arr[:, 2] - arr[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(ln, 1e-12)
    rec = np.zeros((n, 12), np.float32)
    rec[:, 0:3] = nrm
    rec[:, 3:12] = arr.reshape(n, 9)
    buf = np.zeros((n, 50), np.uint8)
    buf[:, :48] = rec.view(np.uint8).reshape(n, 48)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", n))
        f.write(buf.tobytes())


def mirror_x(tris: np.ndarray) -> np.ndarray:
    """关于自身 x=0 平面镜像（左右件互为镜像），并翻转绕序保持体积为正。"""
    t = tris.copy()
    t[:, :, 0] *= -1
    t[:, [1, 2]] = t[:, [2, 1]]
    return t


def sphere_volume(tris: np.ndarray) -> float:
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--step-dir", default=None,
                    help="Soft_Gripper_*.step 所在目录；默认用描述包自带的 "
                         "assets/reBot_Arm_DM/step/（需要时可从上面 URL 重新下载）")
    ap.add_argument("--out-dir", default=str(here / "../../assets/reBot_Arm_DM/meshes/visual"))
    ap.add_argument("--defl", type=float, default=0.05, help="网格细分尺寸(mm)")
    a = ap.parse_args()
    if a.step_dir:
        step_dir = Path(a.step_dir).resolve()
    else:
        step_dir = (here / "../../assets/reBot_Arm_DM/step").resolve()
    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"STEP 源目录: {step_dir}")

    finger = step_triangles(step_dir / "Soft_Gripper_Finger.step", a.defl)
    mount = step_triangles(step_dir / "Soft_Gripper_Mount.step", a.defl)

    files = {
        "finger_L": (finger, "soft_gripper_finger_L.stl"),
        "finger_R": (mirror_x(finger), "soft_gripper_finger_R.stl"),
        "mount_L": (mount, "soft_gripper_mount_L.stl"),
        "mount_R": (mirror_x(mount), "soft_gripper_mount_R.stl"),
    }
    for key, (tris, name) in files.items():
        write_binary_stl(out_dir / name, tris)
        lo, hi = tris.min((0, 1)) * 1e-3, tris.max((0, 1)) * 1e-3
        print(f"写 {name:30s} {len(tris):5d} 三角  "
              f"体积 {sphere_volume(tris) / 1e3:8.2f} cm3  "
              f"包围盒 {np.round(hi - lo, 4)} m")

    # ---------------- 碰撞网格（放 meshes/collision/，跟官方命名 left_finger/right_finger 对齐）
    col_dir = out_dir.parent / "collision"
    col_dir.mkdir(parents=True, exist_ok=True)
    import scipy.spatial

    def convex_hull(tris: np.ndarray) -> np.ndarray:
        hull = scipy.spatial.ConvexHull(tris.reshape(-1, 3))
        return tris.reshape(-1, 3)[hull.simplices].copy()

    coll = {
        "soft_left_finger.stl": finger,                     # TPU 指片：必须非凸（肋槽+夹持面）
        "soft_right_finger.stl": mirror_x(finger),
        "soft_left_mount.stl": convex_hull(mount),          # 金属支架：凸包足够（厚实方块）
        "soft_right_mount.stl": convex_hull(mirror_x(mount)),
    }
    for name, tris in coll.items():
        write_binary_stl(col_dir / name, tris)
        lo, hi = tris.min((0, 1)) * 1e-3, tris.max((0, 1)) * 1e-3
        print(f"写 collision/{name:22s} {len(tris):5d} 三角  "
              f"包围盒 {np.round(hi - lo, 4)} m")

    # ---------------- 打印 URDF origin ----------------
    Rm, tm = place_mount(MOUNT_OPT)
    Rf, tf = place_finger(FINGER_SIDE)
    Rfl, tfl = Rm @ Rf, Rm @ tf + tm

    My = np.diag([1.0, -1.0, 1.0])          # link 坐标系关于 y=0 镜像
    Mx = np.diag([-1.0, 1.0, 1.0])          # 零件坐标系关于 x=0 镜像
    Rmr, tmr = My @ Rm @ Mx, My @ tm
    Rfr, tfr = My @ Rfl @ Mx, My @ tfl

    def fmt(R, t):
        rpy = mat_to_rpy(R)
        return (f'xyz="{t[0] * 1e-3:.6f} {t[1] * 1e-3:.6f} {t[2] * 1e-3:.6f}" '
                f'rpy="{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"   '
                f'# deg {np.round(np.rad2deg(rpy), 3)}')

    print("\n---- URDF <origin> (米 / 弧度) ----")
    print(f"finger_left_link  soft_gripper_mount_L.stl   {fmt(Rm, tm)}")
    print(f"finger_left_link  soft_gripper_finger_L.stl  {fmt(Rfl, tfl)}")
    print(f"finger_right_link soft_gripper_mount_R.stl   {fmt(Rmr, tmr)}")
    print(f"finger_right_link soft_gripper_finger_R.stl  {fmt(Rfr, tfr)}")

    # ---------------- 数值自检 ----------------
    mh = MOUNT_4H @ Rm.T + tm
    err4 = max(np.linalg.norm(mh[i, 1:] - CAR_HOLES_LINK[
        np.argmin(np.linalg.norm(CAR_HOLES_LINK[:, 1:] - mh[i, 1:], axis=1)), 1:])
        for i in range(4))
    fh = np.c_[FING_TRI, np.zeros(3)] @ Rf.T + tf
    err3 = max(np.linalg.norm(fh[i, :2] - MOUNT_TRI[
        np.argmin(np.linalg.norm(MOUNT_TRI - fh[i, :2], axis=1))]) for i in range(3))
    print(f"\n自检：支架四孔对滑车四孔 最大误差 = {err4:.4f} mm；"
          f"指片三孔对支架三孔 最大误差 = {err3:.4f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
