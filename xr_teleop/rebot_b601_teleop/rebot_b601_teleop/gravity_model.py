"""Gravity regressor in the physical [m, m*cx, m*cy, m*cz] basis.

Use Pinocchio's torque regressor at zero velocity/acceleration. Unlike finite
differences on model.inertias, this does not mutate the model or double-count
the centre of mass in the mass column.
"""
from __future__ import annotations

import numpy as np

REGRESSOR_VERSION = "pinocchio_gravity_m_first_moment_v2"


def gravity_regressor(model, data, q):
    import pinocchio as pin

    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != model.nq or not np.all(np.isfinite(q)):
        raise ValueError("Gravity configuration has the wrong size or is nonfinite")
    zero = np.zeros(model.nv)
    full = pin.computeJointTorqueRegressor(model, data, q, zero, zero)
    # toDynamicParameters(): m, mx, my, mz, then six inertia entries.
    columns = [10 * j + k for j in range(model.njoints - 1) for k in range(4)]
    return full[:6, columns].copy()
