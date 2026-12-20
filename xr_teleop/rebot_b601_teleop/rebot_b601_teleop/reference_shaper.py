"""关节参考整形：把 IK 输出的关节角变成速度/加速度/加加速度都有界的指令。

为什么需要
----------
2026-10-03 在真机上实测：
  - 直接给终点（POS_VEL 只给目标角）：50 ms 内从 0 冲到 5 rad/s（≈98 rad/s²）
    力矩尖峰 9.63 N·m，激发结构振动
  - 先规划最小 jerk 轨迹：力矩尖峰 1.52 N·m（差 6 倍）

这台臂是铝件 + 3D 打印，刚度高质量轻阻尼低，对加速度冲击特别敏感，
而且**编码器上看不出来**（位置曲线平滑，只有力矩频谱能暴露）。

单步位移限幅只限制速度，速度从 0 到饱和仍然是加速度阶跃。
本模块把上面那条结论做成在线版本，每个控制周期对每关节做：

    a_desired = ω²·(target − p) − 2ω·v      # 临界阻尼二阶跟踪（连续，无硬切换）
    a_desired = clip(a_desired, ±amax)      # 加速度受限
    jerk      = clip((a_desired − a) / dt, ±jmax)   # 加加速度受限
    a += jerk·dt ; v = clip(v + a·dt, ±vmax) ; p += v·dt

为什么不用「制动距离约束 + 比例追踪」那种写法
--------------------------------------------
初版用 `v_des = clip(d/dt, ±sqrt(2·amax·|d|))`，实测量出**极限环振荡**：
`d/dt` 相当于一拍到位的 deadbeat 控制，配上 sqrt 制动约束的硬切换，
误差会在正负之间反复跳，加速度长期贴着 ±amax 打摆子，根本不收敛。

改成临界阻尼二阶形式后，a_desired 是 (d, v) 的连续函数，没有硬切换，
配合 jerk 限幅就不抖了。代价是匀速拖动时有稳态滞后 d = 2·v_cmd/ω，
这是「软弹簧」手感，属于正常现象，不是误差。

参数选择（离线扫描，见 scripts/check_shaper.py）
-----------------------------------------------
ω = 10 rad/s 时，vmax = 0.3 和 1.0 rad/s 下阶跃都零超调；
ω = 15 时在 vmax = 1.0 会出现约 2.2° 超调。权衡：

    ω      vmax=0.3 滞后   vmax=1.0 滞后   阶跃超调
    8        3.2°            10.5°          0
   10        2.5°             8.3°          0     <-- 默认
   15        1.6°             5.2°          2.2°（不要）
"""

from __future__ import annotations

import numpy as np


class JointReferenceShaper:
    """在线 jerk 受限参考整形器（每关节独立，无状态耦合）。"""

    def __init__(
        self,
        vmax,
        amax,
        jmax,
        omega=10.0,
        min_dt: float = 1e-4,
        max_dt: float = 0.2,
        snap_pos: float = 1e-4,
        snap_vel: float = 1e-3,
        snap_acc: float = 1e-2,
    ):
        self.vmax = np.asarray(vmax, dtype=np.float64).reshape(-1)
        self.amax = np.asarray(amax, dtype=np.float64).reshape(-1)
        self.jmax = np.asarray(jmax, dtype=np.float64).reshape(-1)
        if not (len(self.vmax) == len(self.amax) == len(self.jmax)):
            raise ValueError("vmax/amax/jmax 长度必须一致")
        self.n = len(self.vmax)

        omega = np.asarray(omega, dtype=np.float64).reshape(-1)
        self.omega = np.full(self.n, omega[0]) if len(omega) == 1 else omega
        if len(self.omega) != self.n:
            raise ValueError("omega 长度必须是 1 或 n")

        self.min_dt = float(min_dt)
        self.max_dt = float(max_dt)
        self.snap_pos = float(snap_pos)
        self.snap_vel = float(snap_vel)
        self.snap_acc = float(snap_acc)

        self.p = np.zeros(self.n)
        self.v = np.zeros(self.n)
        self.a = np.zeros(self.n)
        self._initialized = False

    # ------------------------------------------------------------------ 状态
    def reset(self, p, v=None, a=None) -> None:
        """把内部状态设为给定的位置/速度/加速度（默认速度、加速度为 0）。"""
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        if len(p) != self.n:
            raise ValueError(f"p 长度应为 {self.n}，实际 {len(p)}")
        self.p = p.copy()
        self.v = np.zeros(self.n) if v is None else np.asarray(v, dtype=np.float64).reshape(-1).copy()
        self.a = np.zeros(self.n) if a is None else np.asarray(a, dtype=np.float64).reshape(-1).copy()
        self._initialized = True

    def sync_to(self, p) -> None:
        """重新以当前位置为零速基准（离合器接合/松开、冻结切换时调用）。

        否则整形器会从旧状态去追赶新目标，接合瞬间抖一下。
        """
        self.reset(p)

    # ------------------------------------------------------------------ 步进
    def step(self, target, dt: float) -> np.ndarray:
        """推进一个控制周期，返回整形后的关节角（长度 n）。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if len(target) != self.n:
            raise ValueError(f"target 长度应为 {self.n}，实际 {len(target)}")
        if not self._initialized:
            self.reset(target)
            return self.p.copy()

        dt = float(np.clip(dt, self.min_dt, self.max_dt))
        d = target - self.p

        # 临界阻尼二阶跟踪：a = ω²d − 2ωv（连续函数，无硬切换 -> 不 chatter）
        a_des = np.clip(self.omega**2 * d - 2.0 * self.omega * self.v, -self.amax, self.amax)
        jerk = np.clip((a_des - self.a) / dt, -self.jmax, self.jmax)

        a_new = np.clip(self.a + jerk * dt, -self.amax, self.amax)
        v_new = np.clip(self.v + a_new * dt, -self.vmax, self.vmax)
        p_new = self.p + v_new * dt

        # 已经贴住目标且几乎静止 -> 直接吸附，消除残余蠕变
        snap = (
            (np.abs(d) < self.snap_pos)
            & (np.abs(v_new) < self.snap_vel)
            & (np.abs(a_new) < self.snap_acc)
        )
        p_new = np.where(snap, target, p_new)
        v_new = np.where(snap, 0.0, v_new)
        a_new = np.where(snap, 0.0, a_new)

        self.p, self.v, self.a = p_new, v_new, a_new
        return self.p.copy()

    # ------------------------------------------------------------------ 信息
    @property
    def state(self):
        return self.p.copy(), self.v.copy(), self.a.copy()

    def is_settled(self, target, pos_tol: float = 1e-4, vel_tol: float = 1e-3) -> bool:
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        return bool(np.all(np.abs(target - self.p) < pos_tol) and np.all(np.abs(self.v) < vel_tol))
