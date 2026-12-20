"""共享的低层关节控制器：从「目标关节角」到「电机指令」的**唯一一条路径**。

为什么必须共享
--------------
数据采集（遥操作）和部署（VLA 推理）**必须走完全相同的低层控制**，否则：
  - 采集时策略学到的动作语义，和推理时执行的不一致
  - 整形器的加速度限制、前馈、积分、kp/kd 任何一项不同，都会引入系统性偏差

设计上两侧的入口应汇聚到本类：

    遥操作：  手柄 → IK → q_target ─┐
                                    ├→ JointController → 电机
    推理：    策略      → q_target ─┘

这是部署接口要求，不是已验证的部署结论。当前仓库尚未提供完整模型执行入口；
遥操作的 enter_hold/resume_tracking 与 XR 运动门控会改变控制器内部状态。
推理接入必须对齐动作定义、参考状态和承重状态，不能仅凭复用本类声称完全一致。

控制律（MIT 模式）
-----------------
    p_des  = shaper.step(q_target, dt)          整形后的位置
    v_des  = shaper.v                           整形后的速度
    I     += ki·(p_des − q_meas)·dt             积分（在线学出重力矩，替代重力前馈）
    I      = clip(I, ±tau_max)                  抗饱和

    下发：send_mit(p_des, v_des, kp, kd, I)

离线仿真结论（scripts/sim_joint_controller.py）
---------------------------------------------
kp=30 / kd=4 / ki=20 时，对"轻惯量"和"重惯量"两种对象都**零超调**：
    静止误差 <0.06°，运动误差 <3°，峰值力矩与硬 kp=120 相当
也就是说**柔软（kp 降 4 倍）与精度可以同时拿到**——积分项承担静态力矩，
kp 只管动态刚度。

⚠️ 真机修正（2026-10-05 验收实测，务必以这一条为准）
--------------------------------------------------
上面的离线结论**只在没有速度噪声的理想对象上成立**。真机上 kd=4 会让 J4~J6
（4310 小惯量关节）出现 ~15 Hz 自激：实测速度每拍 ±4 rad/s、关节抖 3° 的嗡嗡声。
机理是 MIT 阻尼项 kd·(v_des − v_meas) 放大了电机端高频速度噪声，50 Hz 下离散
阻尼环要求 kd < 2J/dt。真机标定结果（见 config.MIT_*_DEFAULT）：

    kp=33 / kd=1 / ki=10   ← 现在的默认值

kd=1 之后自激消失、静止 12~18 Hz 抖动 ≤0.05°、慢速跟踪误差反而从 2.16° 降到 1.23°。
kp 在 60/45/33 三档做过同段动作的真机 A/B：到点静摩擦滑移最大分别是 3.26° / 3.26°
级的偶发大顿 / **1.49°（唯一没有大顿的一档，峰值角速度 17.5°/s 也最低）**，操作者
手感与数据一致，因此取 kp=33。代价是跟随中位误差从 2.63°(kp=45) 增到 4.16°。
kp 再往下（30→5）精度继续变差、15 Hz 噪声变大，kp=5 时直接变成重力主导的大幅
上下摆动——重力必须由位置环即时承担，所以 kp 有物理下限，再软必须先做重力/摩擦
前馈（见 scripts/design_feedforward.py 的离线结论）。

为什么不用重力前馈：URDF 的重力模型和实测对不上（相关性差、独立验证残差 2.7 N·m），
参数辨识又秩亏（12/32）。积分项不需要任何模型，在线就能收敛到正确的重力矩。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .reference_shaper import JointReferenceShaper


@dataclass
class Command:
    """一条下发给电机的指令。"""

    pos: np.ndarray          # 位置目标（整形后）
    vel: np.ndarray          # 速度目标
    kp: np.ndarray           # 刚度
    kd: np.ndarray           # 阻尼
    tau: np.ndarray          # 力矩前馈（本实现里是积分项）


class JointController:
    """整形 + 前馈 + 积分 + 下发，采集与推理共用。"""

    def __init__(
        self,
        n: int,
        *,
        vmax: float | list | np.ndarray = config.DEFAULT_SHAPER_VMAX,
        omega: float = config.SHAPER_OMEGA,
        kp: float | np.ndarray = config.MIT_KP_DEFAULT,
        kd: float | np.ndarray = config.MIT_KD_DEFAULT,
        ki: float | np.ndarray = config.MIT_KI_DEFAULT,
        tau_max: np.ndarray | None = None,
        integral_limit_ratio: float = 0.4,
        integral_deadband: float = 0.0087,   # rad ≈ 0.5°
        rest_gate_enable: bool = config.INTEGRAL_REST_ENABLE,
        rest_v: float = config.INTEGRAL_REST_V,
        rest_v_cmd: float = config.INTEGRAL_REST_V_CMD,
        rest_delay: float = config.INTEGRAL_REST_DELAY,
        rest_ki_scale: float = config.INTEGRAL_REST_KI_SCALE,
        rest_ramp: float = config.INTEGRAL_REST_RAMP,
        friction_comp: bool = config.FRICTION_COMP_ENABLE,
        gravity_ff_scale: float = 0.0,
        gravity_ff_path: str = "logs/gravity_ff_fit.json",
        gravity_ff_mask: list | np.ndarray | None = None,
        friction_fc: list | np.ndarray = config.FRICTION_FC,
        friction_ke: float = config.FRICTION_KE,
        friction_eps_e: float = config.FRICTION_EPS_E,
        friction_kv: float = config.FRICTION_KV,
        friction_eps_v: float = config.FRICTION_EPS_V,
        friction_rate: float = config.FRICTION_RATE,
        joint_lower=None,
        joint_upper=None,
        limit_margin: float = 0.052,         # rad ≈ 3°：进入限位这个范围内就开始保护
        limit_lead_max: float = 0.02,        # rad：限位附近允许的最大"超前量"
        use_shaper: bool = True,
        amax: float | list | np.ndarray | None = None,
        jmax: float | list | np.ndarray | None = None,
        substeps: int = 1,
        enable_hold_transfer: bool = False,
        hold_release_rate: float = 1.0,
        smooth_velocity_limit: bool = False,
        dynamic_friction_rate: float | None = None,
        continuous_limit_guard: bool = False,
        reference_velocity_mode: str = 'displacement',
    ):
        self.n = int(n)
        if reference_velocity_mode not in ('displacement','endpoint'):
            raise ValueError('Unsupported reference velocity mode')
        if reference_velocity_mode=='endpoint' and not use_shaper:
            raise ValueError('Endpoint velocity requires a trajectory shaper')
        self.reference_velocity_mode=reference_velocity_mode
        _, a6, j6 = config.shaper_limits(config.DEFAULT_SHAPER_VMAX)
        # 允许覆盖加速度/加加速度上限（夹爪要快得多，不能用手臂那套保守值）
        def limit_vector(value, default, name):
            if value is None:
                result = default[:self.n].copy()
            else:
                values = np.asarray(value, dtype=float).reshape(-1)
                result = np.full(self.n, values[0]) if values.size == 1 else values.copy()
            if result.size != self.n or not np.all(np.isfinite(result) & (result > 0)):
                raise ValueError(f"{name} must contain one or n finite positive limits")
            return result
        v = limit_vector(vmax, np.zeros(self.n), "vmax")
        a = limit_vector(amax, a6, "amax")
        j = limit_vector(jmax, j6, "jmax")
        if len(v) != self.n or len(a) != self.n or len(j) != self.n:
            raise ValueError(f"整形器上限长度与自由度 {self.n} 不匹配")
        self.smooth_velocity_limit = bool(smooth_velocity_limit)
        shaper_cls = JointReferenceShaper
        if self.smooth_velocity_limit:
            from .velocity_guard_shaper import VelocityGuardShaper
            shaper_cls = VelocityGuardShaper
        self.shaper = shaper_cls(v, a, j, omega=omega)
        self.shaper_vmax = float(vmax) if np.isscalar(vmax) else v.tolist()
        self.use_shaper = bool(use_shaper)
        # 整形器内部细分步数：控制周期 50 Hz 时 ω 受 ω·dt<1 限制（ω≤30）。
        # 细分 4 步后等效 200 Hz，ω 就能提到 60 以上，夹爪才能在"极短时间"内走完全行程。
        self.substeps = max(int(substeps), 1)

        self.kp = np.full(self.n, float(kp)) if np.isscalar(kp) else np.asarray(kp, float)
        self.kd = np.full(self.n, float(kd)) if np.isscalar(kd) else np.asarray(kd, float)
        self.ki = np.full(self.n, float(ki)) if np.isscalar(ki) else np.asarray(ki, float)
        # 积分上限：**刻意压低到额定力矩的 40%**。
        #
        # 教训：原先取额定值（J1~J3 27 N·m），结果回零到机械限位时（J2/J3 的 0°
        # 就是它们的上极限、零位又是折叠顶住桌面的姿态），误差消不掉 -> 积分一路
        # 涨到 27 N·m -> 电机持续大力顶着限位 -> **嗡嗡响**。
        # 40% 足够补重力（实测 J3 空中负载约 8 N·m，27*0.4=10.8），但顶不动机械限位。
        peak = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0]) if tau_max is None else np.asarray(tau_max, float)
        self.tau_max = peak * float(integral_limit_ratio)
        self.integral_deadband = float(integral_deadband)
        # 卡住时冻结积分（见 config.INTEGRAL_REST_* 的说明）
        self.rest_gate_enable = bool(rest_gate_enable)
        self.rest_v = float(rest_v)
        self.rest_v_cmd = float(rest_v_cmd)
        self.rest_delay = float(rest_delay)
        self.rest_ki_scale = float(rest_ki_scale)
        self.rest_ramp = float(rest_ramp)
        self._rest_t = np.zeros(self.n)
        # 摩擦前馈（路线 C，见 config 注释）
        self.friction_comp = bool(friction_comp)
        # ★ 重力前馈（2026-10-08）：默认 0 = 完全不改变行为；tune 热切。
        #   为什么必须走前馈：抽动的元凶是积分项（反馈式重力补偿），
        #   前馈是开环、不看误差、不构成反馈环，因此不会形成粘滑极限环。
        self.gravity_ff_scale = float(gravity_ff_scale)
        self.gravity_ff_path = str(gravity_ff_path)
        # 逐关节掩码：只对验证过残差的关节开前馈（见 config.GRAVITY_FF_MASK）
        m = np.asarray(
            config.GRAVITY_FF_MASK if gravity_ff_mask is None else gravity_ff_mask,
            dtype=np.float64,
        ).reshape(-1)
        if m.size == 1:
            m = np.full(self.n, float(m[0]))
        elif m.size < self.n:
            m = np.r_[m, np.zeros(self.n - m.size)]
        self.gravity_ff_mask = m[: self.n].copy()
        self._gff = None
        fc = np.asarray(friction_fc, dtype=np.float64).reshape(-1)
        self.friction_fc = np.full(self.n, float(fc[0])) if fc.size == 1 else fc[: self.n].copy()
        if self.friction_fc.size != self.n:
            raise ValueError(f"friction_fc 长度应为 {self.n} 或 1，实际 {self.friction_fc.size}")
        self.friction_ke = float(friction_ke)
        self.friction_eps_e = float(friction_eps_e)
        self.friction_kv = float(friction_kv)
        self.friction_eps_v = float(friction_eps_v)
        self.friction_rate = float(friction_rate)
        self._fric_static = np.zeros(self.n)
        self._fric_dynamic = np.zeros(self.n)
        self.dynamic_friction_rate = None if dynamic_friction_rate is None else float(dynamic_friction_rate)
        if self.dynamic_friction_rate is not None:
            if not np.isfinite(self.dynamic_friction_rate) or self.dynamic_friction_rate <= 0:
                raise ValueError("dynamic_friction_rate must be finite and positive")
        # 限位保护：接近 URDF 限位时（1）冻结积分（2）限制命令超前量
        #
        # 教训：回零目标是 J2/J3 = 0°，而 0° **就是它们的机械限位**。
        # 手臂顶在限位上、误差消不掉 -> 积分一路涨到上限 -> 电机持续大力顶着限位
        # -> 极限环 -> **嗡嗡响**。死区挡不住这种情况（限位附近的误差可以持续 >0.5°）。
        self.limit_margin = float(limit_margin)
        self.limit_lead_max = float(limit_lead_max)
        self.joint_lower = None if joint_lower is None else np.asarray(joint_lower, float)
        self.joint_upper = None if joint_upper is None else np.asarray(joint_upper, float)
        self.continuous_limit_guard=bool(continuous_limit_guard)
        self._continuous_guard=None
        if self.continuous_limit_guard:
            if not self.use_shaper or self.joint_lower is None or self.joint_upper is None:
                raise ValueError('Continuous limit guard requires a shaper and joint bounds')
            from .continuous_limit_guard import ContinuousLimitGuard
            self._continuous_guard=ContinuousLimitGuard(self.joint_lower,self.joint_upper,self.limit_margin,self.limit_lead_max)
        self.limit_guard_correction=np.zeros(self.n)
        self.limit_guard_emergency=False
        self.integ = np.zeros(self.n)
        # Real-arm mode handoff only; simulation and gripper callers keep this off.
        self.enable_hold_transfer = bool(enable_hold_transfer)
        self.hold_release_rate = float(hold_release_rate)
        if not np.isfinite(self.hold_release_rate) or self.hold_release_rate <= 0:
            raise ValueError("hold_release_rate must be finite and positive")
        self.hold_bias_limit = peak[:self.n] * 0.8
        self.command_tau_limit = peak[:self.n].copy()
        self.hold_bias = np.zeros(self.n)
        self.hold_bias_saturated = False
        self._holding = False
        self._tracking_motion_requested = False
        self._awaiting_tracking_motion = False
        self._resume_anchor = None
        self._last_command: Command | None = None

    # ------------------------------------------------------------------ 状态
    def reset(self, q) -> None:
        """使能/显式重新初始化时清空状态。

        遥操作松键用 enter_hold、重新接合用 resume_tracking，不能清掉承重状态。
        """
        initial=np.asarray(q,dtype=np.float64).reshape(-1)[:self.n]
        if self.continuous_limit_guard:initial=np.clip(initial,self.joint_lower,self.joint_upper)
        self.shaper.sync_to(initial)
        self.limit_guard_correction[:]=0.
        self.limit_guard_emergency=False
        self.integ[:] = 0.0
        self._rest_t[:] = 0.0
        self._fric_static[:] = 0.0
        self._fric_dynamic[:] = 0.0
        self.hold_bias[:] = 0.0
        self.hold_bias_saturated = False
        self._holding = False
        self._tracking_motion_requested = False
        self._awaiting_tracking_motion = False
        self._resume_anchor = None
        self._last_command = None

    def enter_hold(self, q_meas) -> None:
        """Request a fast stop while retaining the local supporting torque.

        kp*(p_old-q) + static_friction becomes an explicit torque bias when
        p is rebased to q. Clear desired v/a immediately: the next MIT frame
        applies -kd*v_measured braking instead of continuing the motion ramp.
        Dynamic friction feedforward is removed too, not folded into the bias.
        This intentionally changes braking torque; it is not a gravity identifier.
        """
        if not self.enable_hold_transfer or self._holding:
            return
        q = np.asarray(q_meas, dtype=float).reshape(-1)
        if q.size != self.n or not np.all(np.isfinite(q)):
            raise ValueError("Hold position must contain n finite values")
        if self._last_command is not None:
            hold_reference=np.clip(q,self.joint_lower,self.joint_upper) if self.continuous_limit_guard else q
            bias = (self.hold_bias + self._last_command.kp *
                    (self._last_command.pos - hold_reference) + self._fric_static)
            if self.continuous_limit_guard:
                bias=bias+self.limit_guard_correction
            self.hold_bias = np.clip(bias, -self.hold_bias_limit, self.hold_bias_limit)
            self.hold_bias_saturated = bool(np.any(np.abs(bias) > self.hold_bias_limit))
            self._fric_static[:] = 0.0
        # Do not carry motion into the hold reference, including on first use.
        self.shaper.reset(np.clip(q,self.joint_lower,self.joint_upper) if self.continuous_limit_guard else q)
        self._fric_dynamic[:] = 0.0
        self._holding = True

    def resume_tracking(self, q_meas=None) -> None:
        """Engage without unloading support; motion intent is supplied separately."""
        if self.enable_hold_transfer and self._holding and q_meas is not None:
            # The arm may have settled slightly away from the old hold anchor.
            # Rebase to the measured pose and transfer the remaining spring
            # torque, just as at release; otherwise re-engaging removes it.
            self._holding = False
            self.enter_hold(q_meas)
        self._holding = False
        self._tracking_motion_requested = False
        if self.enable_hold_transfer:
            # Preserving torque alone is insufficient: an IK solve can change
            # joints at an unchanged Cartesian target, especially near extension.
            # Lock the rebased joint reference until actual XR motion is requested.
            self._resume_anchor = self.shaper.p.copy()
            self._awaiting_tracking_motion = True

    def set_tracking_motion(self, requested: bool) -> None:
        """Retire local support only while the operator requests actual motion."""
        self._tracking_motion_requested = bool(requested)

    def _advance_hold_bias(self, q_meas, dt: float) -> None:
        """Default legacy retirement; specialized load controllers may override."""
        if self.enable_hold_transfer and not self._holding and self._tracking_motion_requested:
            decay = self.hold_release_rate * max(0.0, float(dt))
            self.hold_bias -= np.clip(self.hold_bias, -decay, decay)

    def _extra_tracking_torque(self, q_meas, v_ref, v_meas, dt):
        """Optional velocity feedback; default preserves the legacy law."""
        return np.zeros(self.n)

    # ------------------------------------------------------------------ 步进
    def step(self, q_target, q_meas, dt: float, v_meas=None) -> Command:
        """推进一拍，返回要下发的指令。

        q_target : 策略/IK 给的目标关节角（**这就是 action 的口径**）
        q_meas   : 本拍实测关节角
        dt       : 实测控制周期
        v_meas   : 本拍实测关节速度。给定后启用"卡住时冻结积分"（见下）；
                   不传就退化成旧行为（离线脚本可以继续不传）。
        """
        q_target = np.asarray(q_target, dtype=np.float64).reshape(-1)[: self.n]
        q_meas = np.asarray(q_meas, dtype=np.float64).reshape(-1)[: self.n]
        if self.continuous_limit_guard:
            if not np.isfinite(dt) or dt<=0 or not np.isfinite(np.r_[q_target,q_meas]).all():
                raise ValueError('Continuous limit guard requires finite state/target and positive dt')
            q_target=np.clip(q_target,self.joint_lower,self.joint_upper)
        self.limit_guard_emergency=False
        self.limit_guard_correction[:]=0.
        if self.enable_hold_transfer and not self._holding and self._awaiting_tracking_motion:
            if self._tracking_motion_requested:
                # Latch once per engagement: do not snap back when the hand
                # subsequently returns inside the motion threshold.
                self._awaiting_tracking_motion = False
            else:
                q_target = self._resume_anchor.copy()
        self._advance_hold_bias(q_meas, dt)

        if self.use_shaper:
            previous_reference=self.shaper.p.copy()
            sub_dt = dt / self.substeps
            for _ in range(self.substeps):
                p = self.shaper.step(q_target, sub_dt)
        else:
            p = q_target.copy()
        v = self.shaper.v.copy() if self.use_shaper else np.zeros(self.n)
        if self.continuous_limit_guard:
            bounded=np.clip(p,self.joint_lower,self.joint_upper)
            clipped=bounded!=p
            p=bounded
            # Accepted command displacement defines feedforward velocity in
            # ordinary tracking. Hold/reengage rebases reset previous_reference.
            if self.reference_velocity_mode=='displacement':
                v=(p-previous_reference)/float(dt)
            self.shaper.p=p.copy()
            if np.any(clipped):
                self.shaper.v[clipped]=0.;self.shaper.a[clipped]=0.
            if self.reference_velocity_mode=='endpoint':
                # Position, velocity and acceleration now describe the same
                # trajectory endpoint, including an axis clipped by a guard.
                v=self.shaper.v.copy()

        err = p - q_meas
        # A transferred load must not bypass the existing mechanical-limit guard.
        if not self.continuous_limit_guard and self.joint_lower is not None and self.joint_upper is not None:
            into_hi = (q_meas > self.joint_upper - self.limit_margin) & (self.hold_bias > 0)
            into_lo = (q_meas < self.joint_lower + self.limit_margin) & (self.hold_bias < 0)
            self.hold_bias[into_hi | into_lo] = 0.0
        # ---- 限位保护 ----
        # 正在往限位方向推、且已经进入限位余量内 -> 冻结积分并限制超前量，
        # 避免"顶住限位持续出力"造成嗡嗡响与发热。
        blocked = np.zeros(self.n, dtype=bool)
        if self.joint_lower is not None and self.joint_upper is not None:
            integral_margin=self.limit_margin*(2. if self.continuous_limit_guard else 1.)
            near_hi = q_meas > (self.joint_upper - integral_margin)
            near_lo = q_meas < (self.joint_lower + integral_margin)
            blocked = ((err > 0) & near_hi) | ((err < 0) & near_lo)
            if np.any(blocked) and not self.continuous_limit_guard:
                lead = np.clip(err, -self.limit_lead_max, self.limit_lead_max)
                p = np.where(blocked, q_meas + lead, p)
                err = p - q_meas
        # 死区：误差很小就不再积分，避免"被限位顶住 -> 误差消不掉 -> 积分无限涨"
        err_i = err - np.clip(err, -self.integral_deadband, self.integral_deadband)
        # 条件积分（抗饱和）：已经顶到上限、误差还在往同方向推时就不再积分
        want = self.ki * err_i
        same_dir = np.sign(want) == np.sign(self.integ)
        # Saturation prevents further growth, but must permit opposite-error
        # unloading. Gating both directions by remaining room locks an exactly
        # saturated integral forever, including after the target reverses.
        allow = np.where(same_dir & (np.abs(self.integ) >= self.tau_max), 0.0, 1.0)
        allow = np.where(blocked, 0.0, allow)     # 限位附近**彻底冻结积分**（这次事故的直接解）
        # ---- 卡住时冻结积分 ----
        # 关节被静摩擦卡住不动时，继续按 ki·err 加力只是在给下一次"滑脱"蓄能
        # （实测：卡在离目标 5° 处、电机已给 -10 N·m，积分仍以 0.62 N·m/s 上涨，
        #   涨到顶开静摩擦就滑出去 4°）。判据用实测速度，关节一动立刻恢复；
        # 积分若不够重力会把关节拉下沉，速度一上来积分自动恢复，所以不会下垂。
        if v_meas is not None and self.rest_gate_enable:
            # ⚠️ 变量名必须避开发送给电机的"速度前馈" `v`！
            # 2026-10-06 踩坑：这里原本写成 `v = ...` 把上面的 v 覆盖掉，导致
            # 下发的速度前馈变成实测速度 -> `kd·(v_des − v_meas)` 恒为 0 ->
            # **阻尼和前馈全丢**。症状：vcmd 峰值超过整形器上限（因为记的是实测速度）、
            # 停住后来回抽动（没阻尼）、慢速跟踪变差。
            vm = np.asarray(v_meas, dtype=np.float64).reshape(-1)[: self.n]
            # ★ 必须**同时**要求"指令也不动"：慢速拖动时关节本来就落后、实测速度很低，
            #   只看实测速度会把慢速跟随误判成"卡住" -> 冻结积分 -> 失去积分帮忙 ->
            #   误差更大 -> 速度更低（负反馈变恶性循环）。实测 J2 慢速跟随误差因此
            #   从 0.10° 恶化到 1.33°。
            at_rest = (np.abs(vm) < self.rest_v) & (np.abs(self.shaper.v) < self.rest_v_cmd)
            self._rest_t = np.where(at_rest, self._rest_t + dt, 0.0)
            # ★ 不用硬冻结（会出现"冻结->下沉->解冻->补回"的来回抽动），
            #   改成按比例降低积分速率：仍然缓慢补偿重力，但蓄能速度降到 1/30。
            # 平滑过渡：0 -> rest_delay 之后在 rest_ramp 秒内把速率从 1 渐降到 rest_ki_scale。
            # 不用阶跃，避免"开关"本身踢出一小下抖动。
            frac = np.clip((self._rest_t - self.rest_delay) / max(self.rest_ramp, 1e-6), 0.0, 1.0)
            allow = allow * (1.0 + (self.rest_ki_scale - 1.0) * frac)
        self.integ += allow * want * dt
        self.integ = np.clip(self.integ, -self.tau_max, self.tau_max)

        # ---- 摩擦前馈（路线 C）----
        # 静摩擦项按**位置误差方向**补，但限速率、避免"继电器 + 延迟"自激；
        # 动摩擦项按**指令运动方向**补。两者都只补 Fc 的一部分（ke/kv ≤ 1）。
        fric = np.zeros(self.n)
        if self.friction_comp:
            want_static = self.friction_ke * self.friction_fc * np.tanh(err / self.friction_eps_e)
            # 速率限制：把"阶跃式"的继电器输出磨成斜坡（延迟下更稳）
            step = np.clip(want_static - self._fric_static,
                           -self.friction_rate * dt, self.friction_rate * dt)
            self._fric_static = self._fric_static + step
            dynamic = self.friction_kv * self.friction_fc * np.tanh(v / self.friction_eps_v)
            if self.dynamic_friction_rate is None:
                self._fric_dynamic = dynamic
            else:
                # For the usual nonnegative friction gains, tanh is concave
                # on v>=0. Bounding it by (rate/amax)*v makes the resulting
                # odd curve Lipschitz with slope <= rate/amax. Since reference
                # |dv/dt| <= amax, motion-induced |d(tau_dynamic)/dt| <= rate.
                # Unlike a time-domain slew filter this has no delayed force
                # tail and cannot keep assisting the old direction at reversal.
                # This curve reads only execution-reference velocity and limits,
                # not teleop buttons or the hold/engagement flags. Policy and XR
                # target streams therefore use the same friction law.
                envelope = self.dynamic_friction_rate * np.abs(v) / self.shaper.amax
                self._fric_dynamic = np.clip(dynamic, -envelope, envelope)
            fric = self._fric_static + self._fric_dynamic
        else:
            self._fric_dynamic[:] = 0.0

        return self._assemble_mit_command(p,v,q_meas,dt,v_meas,fric)

    def hold_command(self,q_meas,dt,v_meas=None):
        """Render an explicit hold without advancing a trajectory or integrator.

        Used by transport recovery after an attempted tick, including a late
        tick where integration is inappropriate. The actual period is retained.
        """
        q=np.asarray(q_meas,float).reshape(-1)
        if q.shape!=(self.n,) or not np.isfinite(np.r_[q,dt]).all() or dt<=0:
            raise ValueError('Hold requires finite measured position and positive period')
        self.enter_hold(q)
        self._fric_dynamic[:]=0.
        return self._assemble_mit_command(self.shaper.p.copy(),np.zeros(self.n),q,dt,v_meas,self._fric_static.copy())

    def _assemble_mit_command(self,p,v,q_meas,dt,v_meas,fric):
        # ---- 重力前馈：τ_g = Y(q)·φ（开环，参数来自实测遥测离线辨识）----
        gff = np.zeros(self.n)
        if self.gravity_ff_scale:
            gff = self.gravity_ff_scale * self._gravity_torque(q_meas)

        extra_tracking = self._extra_tracking_torque(q_meas,v,v_meas,dt)
        tau = self.integ.copy() + fric + gff + self.hold_bias + extra_tracking
        if self.continuous_limit_guard:
            # Match the effective DM protocol gain, not an unclipped kd request.
            safe_tau,diagnostic=self._continuous_guard.apply(p,v,q_meas,self.kp,np.clip(self.kd,0.,5.),tau)
            self.limit_guard_correction=diagnostic['correction'].copy()
            payload=np.clip(safe_tau,-self.command_tau_limit,self.command_tau_limit)
            # If the required cancellation does not fit the payload, an
            # explicit protective stop takes priority over reference continuity.
            self.limit_guard_emergency=bool(np.any(abs(payload-safe_tau)>1e-9))
            if self.limit_guard_emergency:
                p=np.clip(q_meas,self.joint_lower,self.joint_upper);v=np.zeros(self.n)
                self.shaper.reset(p)
                stopped_extra=self._extra_tracking_torque(q_meas,v,v_meas,dt)
                tau=tau+stopped_extra-extra_tracking
                extra_tracking=stopped_extra
                safe_tau,_=self._continuous_guard.apply(p,v,q_meas,self.kp,np.clip(self.kd,0.,5.),tau)
                payload=np.clip(safe_tau,-self.command_tau_limit,self.command_tau_limit)
                self.integ[:]=0.;self._fric_static[:]=0.;self._fric_dynamic[:]=0.
                self.hold_bias=np.clip(payload-gff-extra_tracking,-self.hold_bias_limit,self.hold_bias_limit)
                # Correction must describe the rebased command, not the
                # discarded moving reference, or a later hold/resume transfers
                # the old cancellation into support a second time.
                self.limit_guard_correction=payload-(gff+self.hold_bias+extra_tracking)
                self._holding=True;self._tracking_motion_requested=False
            tau=payload
        if self.enable_hold_transfer:
            clipped = np.clip(tau, -self.command_tau_limit, self.command_tau_limit)
            self.hold_bias_saturated |= bool(np.any(clipped != tau))
            tau = clipped
        command = Command(pos=p.copy(), vel=v, kp=self.kp.copy(), kd=self.kd.copy(), tau=tau)
        self._last_command = command
        return command

    def _gravity_torque(self, q_meas) -> np.ndarray:
        """惰性加载重力前馈模型（首次用到才构建）；失败则永久关闭并明确报错。"""
        if self._gff is None and self.gravity_ff_scale:
            try:
                from pathlib import Path

                from .gravity_ff import GravityFF

                p = Path(self.gravity_ff_path)
                if not p.is_absolute():
                    p = Path(__file__).resolve().parents[1] / p
                self._gff = GravityFF(p)
                print(f"[重力前馈] 已加载 {p.name}（φ 长度 {self._gff.phi.size}，"
                      f"单拍约 0.1 ms），scale={self.gravity_ff_scale:.2f}")
            except Exception as e:  # noqa: BLE001
                print(f"[重力前馈] ❌ 加载失败，已关闭：{type(e).__name__}: {e}")
                self.gravity_ff_scale = 0.0
                return np.zeros(self.n)
        if self._gff is None:
            return np.zeros(self.n)
        return self.gravity_ff_mask * np.asarray(self._gff.torque(q_meas), dtype=np.float64)

    # ------------------------------------------------------------------ 描述
    def describe(self) -> dict:
        return {
            "type": "JointController",
            "mode": "mit" if self.use_shaper is not None else "?",
            "shaper": self.use_shaper,
            "smooth_velocity_limit": self.smooth_velocity_limit,
            "continuous_limit_guard": self.continuous_limit_guard,
            "reference_velocity_mode": self.reference_velocity_mode,
            "limit_guard_correction_nm": self.limit_guard_correction.tolist(),
            "limit_guard_emergency": self.limit_guard_emergency,
            "shaper_vmax": self.shaper_vmax,
            "gravity_ff_mask": self.gravity_ff_mask.tolist(),
            "kp": self.kp.tolist(),
            "kd": self.kd.tolist(),
            "ki": self.ki.tolist(),
            "tau_max": self.tau_max.tolist(),
            "hold_transfer": self.enable_hold_transfer,
            "hold_release_rate_nm_s": self.hold_release_rate,
            "hold_bias_nm": self.hold_bias.tolist(),
            "hold_bias_saturated": self.hold_bias_saturated,
            "awaiting_tracking_motion": self._awaiting_tracking_motion,
            "dynamic_friction_rate_nm_s": self.dynamic_friction_rate,
        }
