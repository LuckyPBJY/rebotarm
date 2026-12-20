"""Gravity feedforward from a versioned mass/first-moment fit.

Legacy numerical regressors mutated the model and used a different mass basis.
Their coefficients must be refitted, never silently loaded into this regressor.
Fit quality must be checked on held-out poses before enabling feedforward.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from .gravity_model import REGRESSOR_VERSION, gravity_regressor


class GravityFF:
    """重力前馈力矩计算（线程内只读，构造一次即可）。"""

    def __init__(self, fit_path: str | Path, urdf_path: str | None = None,
                 *, allow_unvalidated: bool = False):
        import pinocchio as pin

        if urdf_path is None:
            from . import config

            urdf_path = config.DEFAULT_URDF_PATH
        d = json.loads(Path(fit_path).read_text())
        if d.get("regressor_version") != REGRESSOR_VERSION:
            raise ValueError("Legacy/unversioned gravity fit: refit with the corrected v2 regressor")
        if not allow_unvalidated and d.get("validated_for_hardware") is not True:
            raise ValueError("Gravity candidate has not been validated for hardware")
        expected_hash = d.get("urdf_sha256")
        if expected_hash != hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest():
            raise ValueError("Gravity fit URDF fingerprint mismatch; refit/revalidate")
        self.phi = np.asarray(d["phi"], dtype=np.float64)
        if not np.all(np.isfinite(self.phi)):
            raise ValueError("Nonfinite gravity parameters")
        self.fc = np.asarray(d.get("fc", [0.0] * 6), dtype=np.float64)
        self.fv = np.asarray(d.get("fv", [0.0] * 6), dtype=np.float64)
        self.source = d.get("source", "")
        self.model = pin.buildModelFromUrdf(urdf_path)
        self._data = self.model.createData()
        n_links = self.model.njoints - 1
        if self.phi.size != 4 * n_links:
            raise ValueError(f"φ 长度 {self.phi.size} 与模型 {n_links} 个连杆不符（应为 {4*n_links}）")

    def _regressor(self, q) -> np.ndarray:
        return gravity_regressor(self.model, self._data, q)

    # ------------------------------------------------------------------ 对外
    def torque(self, q6) -> np.ndarray:
        """重力前馈力矩 (6,)。q6 = 当前 6 个关节角（rad）。"""
        return self._regressor(np.r_[np.asarray(q6, dtype=np.float64)[:6], 0.0, 0.0]) @ self.phi

    def friction(self, v6, vref6=None) -> np.ndarray:
        """拟合得到的摩擦项（可选，很小：fc 约 0.04~0.17 N·m）。"""
        v = np.asarray(vref6 if vref6 is not None else v6, dtype=np.float64)[:6]
        return self.fc * np.tanh(v / 0.02) + self.fv * v
