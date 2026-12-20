#!/usr/bin/env python3
"""Read STL geometry/material evidence without modifying URDF or meshes.

Closed surface volume is a geometry diagnostic. Printed infill, inserts,
overlapping solids and actual assembly mass remain unmeasured.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np
from scipy.spatial import cKDTree


def triangles(path):
    payload = path.read_bytes()
    count = struct.unpack_from('<I', payload, 80)[0] if len(payload) >= 84 else -1
    if count >= 0 and len(payload) == 84 + 50 * count:
        dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
        return np.frombuffer(payload, dtype=dtype, offset=84)['vertices'].astype(float)
    vertices = re.findall(rb'\bvertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)', payload)
    if not vertices or len(vertices) % 3:
        raise ValueError('Unsupported or incomplete STL')
    return np.array(vertices, dtype=float).reshape(-1, 3, 3)


def inspect(path):
    tri = triangles(path)
    if not np.isfinite(tri).all() or not len(tri):
        raise ValueError('Invalid mesh coordinates')
    vertices, inverse = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, ids, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    signs = np.where(directed[:, 0] < directed[:, 1], 1., -1.)
    signed_counts = np.bincount(ids, weights=signs)
    volume_parts = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.
    volume = float(volume_parts.sum())
    centroid = np.sum(volume_parts[:, None] * tri.sum(axis=1) / 4., axis=0) / volume if abs(volume) > 1e-20 else np.full(3, np.nan)
    closed = bool(np.all(counts == 2))
    winding = bool(np.all(signed_counts[counts == 2] == 0))
    # CAD STL export can repeat a shared vertex a few floating-point bits
    # apart. Check a1nm weld separately; do not move any original triangles.
    parent = np.arange(len(vertices))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    pairs = cKDTree(vertices).query_pairs(1e-9)
    for left, right in pairs:
        left, right = find(left), find(right)
        if left != right:
            parent[left] = right
    welded = np.array([find(i) for i in range(len(vertices))])[faces]
    welded_edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]])
    _, wi, wc = np.unique(np.sort(welded_edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    ws = np.bincount(wi, weights=np.where(welded_edges[:, 0] < welded_edges[:, 1], 1., -1.))
    welded_closed = bool(np.all(wc == 2))
    welded_consistent = bool(np.all(ws[wc == 2] == 0))
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                faces=len(tri), unique_vertices=len(vertices),
                bounds_mesh_units=np.stack([vertices.min(axis=0), vertices.max(axis=0)]).tolist(),
                extents_mesh_units=np.ptp(vertices, axis=0).tolist(),
                boundary_edges=int(sum(counts == 1)), nonmanifold_edges=int(sum(counts > 2)),
                watertight=closed, shared_edge_winding_consistent=winding,
                signed_surface_volume_mesh_units_cubed=volume,
                signed_volume_centroid_mesh_units=centroid.tolist(),
                topology_tolerance_mesh_units=1e-9,
                near_duplicate_vertex_pairs=len(pairs),
                watertight_after_tolerance_weld=welded_closed,
                winding_consistent_after_tolerance_weld=welded_consistent,
                original_triangle_coordinates_unchanged=True,
                closed_surface_volume_usable=welded_closed and welded_consistent and volume > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    directory = root / 'xr_teleop/assets/reBot_Arm_DM/meshes/visual'
    names = ['colored_gripper_base_seeed_yellow.stl', 'colored_gripper_base_metal.stl',
             'colored_gripper_base_hardware_black.stl']
    report = dict(hardware_commands_issued=False, urdf_modified=False, meshes_modified=False,
        actual_material_facts={names[0]: dict(material='steel', source='explicit user statement', steel_grade=None),
            names[1]: dict(material='yellow PLA', source='explicit user statement',
                           approximate_infill_fraction=.4, infill_exact=False,
                           shell_and_top_bottom_settings=None, slicer_or_measured_mass_g=None),
            names[2]: dict(material=None)},
        geometry=[inspect(directory / name) for name in names],
        urdf_end_link_mass_kg=.5, physical_mass_validated=False,
        density_based_inertia_applied=False,
        limitations=['Mesh coordinates are used unscaled by the current URDF; no physical dimensional measurement is asserted.',
                     'Material/color filenames do not identify actual physical materials.',
                     'Approximate40% interior infill is not40% of the total solid part mass.',
                     'Open/nonmanifold meshes are not accepted as closed physical solid volumes.',
                     'Closed meshes may still overlap or omit internal components; assembly mass needs independent evidence.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
