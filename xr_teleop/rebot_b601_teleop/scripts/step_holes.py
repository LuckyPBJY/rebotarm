#!/usr/bin/env python3
"""Extract screw holes (cylindrical faces) from a STEP file.

Reads a STEP file with OCP/OpenCASCADE and reports every cylindrical face,
grouped by its axis direction.  For each hole we print the radius, the axis
direction, and the point on the axis (the face bounding-box centre projected
onto the axis line).

This is a read-only analysis helper used while rebuilding the soft-gripper
URDF visuals: it tells us where the screw holes actually are on each part so
the mating faces can be aligned numerically instead of by eye.

Usage:
    python scripts/step_holes.py FILE.step [FILE.step ...]
    python scripts/step_holes.py FILE.step --axis 0 1 0     # only side holes
    python scripts/step_holes.py FILE.step --rmin 1.0 --rmax 2.0
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def _axis_key(direction, ndigits=3):
    """Unit axis direction with sign canonicalised (cylinder axis is bidirectional)."""
    d = (direction.X(), direction.Y(), direction.Z())
    for c in d:
        if abs(c) > 1e-6:
            if c < 0:
                d = tuple(-x for x in d)
            break
    return tuple(round(x, ndigits) for x in d)


def load_faces(path):
    reader = STEPControl_Reader()
    status = reader.ReadFile(path)
    if status != 1:
        raise RuntimeError(f"ReadFile({path}) returned {status}")
    reader.TransferRoots()
    shape = reader.OneShape()
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    faces = []
    while exp.More():
        faces.append(TopoDS.Face_s(exp.Current())) if hasattr(TopoDS, "Face_s") else faces.append(TopoDS.Face(exp.Current()))
        exp.Next()
    return faces


def cylinder_holes(path):
    """Return list of dicts: radius, axis(unit), point-on-axis, face bbox span."""
    holes = []
    for face in load_faces(path):
        try:
            surf = BRepAdaptor_Surface(face, True)
        except Exception:
            continue
        if surf.GetType() != GeomAbs_Cylinder:
            continue
        cyl = surf.Cylinder()
        ax = cyl.Axis()
        loc = ax.Location()
        d = ax.Direction()
        r = cyl.Radius()

        box = Bnd_Box()
        if hasattr(BRepBndLib, "Add_s"):
            BRepBndLib.Add_s(face, box, True)
        else:
            BRepBndLib.Add(face, box)
        cmin = box.CornerMin()
        cmax = box.CornerMax()
        xmin, ymin, zmin = cmin.X(), cmin.Y(), cmin.Z()
        xmax, ymax, zmax = cmax.X(), cmax.Y(), cmax.Z()
        c = ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, (zmin + zmax) / 2.0)

        # project bbox centre onto the axis line through loc
        l = (loc.X(), loc.Y(), loc.Z())
        dv = (d.X(), d.Y(), d.Z())
        t = sum((c[i] - l[i]) * dv[i] for i in range(3))
        p = tuple(l[i] + t * dv[i] for i in range(3))

        # how deep the hole is along the axis (from the two extreme bbox corners)
        ts = []
        for xs in (xmin, xmax):
            for ys in (ymin, ymax):
                for zs in (zmin, zmax):
                    ts.append(sum((v - l[i]) * dv[i] for i, v in enumerate((xs, ys, zs))))
        depth = max(ts) - min(ts)

        holes.append(
            {
                "radius": r,
                "axis": (dv[0], dv[1], dv[2]),
                "axis_key": _axis_key(d),
                "point": p,
                "depth": depth,
                "t": t,
            }
        )
    return holes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--axis", nargs=3, type=float, default=None)
    ap.add_argument("--rmin", type=float, default=0.2)
    ap.add_argument("--rmax", type=float, default=8.0)
    ap.add_argument("--round", type=float, default=0.05,
                    help="merge tolerance (mm) for coaxial holes at same spot")
    args = ap.parse_args()

    want_axis = _axis_key(type("D", (), {"X": lambda s: args.axis[0],
                                        "Y": lambda s: args.axis[1],
                                        "Z": lambda s: args.axis[2]})()) if args.axis else None

    for path in args.files:
        print(f"\n=== {path} ===")
        holes = cylinder_holes(path)
        groups = defaultdict(list)
        for h in holes:
            if not (args.rmin <= h["radius"] <= args.rmax):
                continue
            if want_axis is not None and h["axis_key"] != want_axis:
                continue
            groups[h["axis_key"]].append(h)
        for axis_key in sorted(groups):
            hs = groups[axis_key]
            print(f"\n-- axis ~ {axis_key}   ({len(hs)} cylinder faces)")
            # merge coaxial faces at the same location (counterbore + through hole)
            merged = []
            for h in sorted(hs, key=lambda x: (round(x["radius"], 2), x["point"])):
                placed = False
                for m in merged:
                    if abs(m["radius"] - h["radius"]) < 1e-3 and math.dist(m["point"], h["point"]) < args.round:
                        m["depth"] = max(m["depth"], h["depth"])
                        placed = True
                        break
                if not placed:
                    merged.append(dict(h))
            for m in sorted(merged, key=lambda x: (round(x["radius"], 2), -x["point"][2], x["point"][0])):
                p = m["point"]
                print(f"    r={m['radius']:5.2f}  at ({p[0]:8.2f},{p[1]:8.2f},{p[2]:8.2f})  depth≈{m['depth']:6.2f}  axis=({m['axis'][0]:5.2f},{m['axis'][1]:5.2f},{m['axis'][2]:5.2f})")


if __name__ == "__main__":
    main()
