"""Opt-in arm reference shaping with anticipatory velocity limiting.

The existing shaper is kept as the default, including for simulation and gripper.
This variant bounds acceleration before integration. For each joint it preserves
v + a_+**2/(2*jmax) <= vmax (and the negative counterpart), so there is room to
remove acceleration with bounded jerk instead of abruptly clipping velocity.
This is reference-command shaping, not a robot dynamics or safety proof.
"""
from __future__ import annotations
import numpy as np
from .reference_shaper import JointReferenceShaper


class VelocityGuardShaper(JointReferenceShaper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name in ('vmax', 'amax', 'jmax', 'omega'):
            value = getattr(self, name)
            if not np.all(np.isfinite(value) & (value > 0)):
                raise ValueError(f'{name} must be finite and positive')

    def step(self, target, dt: float) -> np.ndarray:
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.size != self.n or not np.all(np.isfinite(target)):
            raise ValueError('target must contain n finite values')
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be finite and positive')
        if not self._initialized:
            self.reset(target)
            return self.p.copy()
        dt = float(np.clip(dt, self.min_dt, self.max_dt))
        a_des = self.omega**2 * (target - self.p) - 2 * self.omega * self.v
        # Solve v + a_next*dt + a_next**2/(2*jmax) <= vmax.
        # Rationalized roots avoid cancellation near zero velocity headroom.
        jdt = self.jmax * dt
        up = np.maximum(self.vmax - self.v, 0.)
        down = np.maximum(self.vmax + self.v, 0.)
        a_up = 2 * self.jmax * up / (np.sqrt(jdt**2 + 2*self.jmax*up) + jdt)
        a_down = -2 * self.jmax * down / (np.sqrt(jdt**2 + 2*self.jmax*down) + jdt)
        lower = np.maximum.reduce([-self.amax, self.a - jdt, a_down])
        upper = np.minimum.reduce([self.amax, self.a + jdt, a_up])
        if np.any(lower > upper + 1e-10):
            raise ValueError('Reset state is incompatible with velocity/acceleration/jerk bounds')
        a_new = np.clip(a_des, lower, upper)
        v_new = self.v + a_new * dt
        p_new = self.p + v_new * dt
        # No hard position snap or velocity clip: reported derivatives agree
        # with consecutive output commands, including saturation boundaries.
        self.p, self.v, self.a = p_new, v_new, a_new
        return self.p.copy()
