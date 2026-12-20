"""reBot B601-DM 硬件接口（封装本仓库 reBotArm_control_py）。

安全设计：
  - 只做「连接 / 读状态 / 使能 / 发送位置」四类操作
  - 发送前统一做：关节限位裁剪 -> 单步变化限幅 -> vlim 限制
  - ``hold()`` 把目标锁在当前实测位置；``estop()`` 立即失能
  - ``enable()`` 时用实测位置初始化指令，保证上电第一帧不发生跳变
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from .. import config
from ..joint_controller import Command
from ..mit_delivery import MITTransportError,copy_command
from ..diagnostic_io import safe_print as print

# 控制库不在 conda 环境里安装，这里显式引用本仓库副本。
# 延迟到实例化时才导入，这样第一阶段（纯仿真）不需要 motorbridge。
_OFFICIAL_REPO = Path("/home/fsh/zhaohao/rebotarm/reBotArm_control_py")


def _load_rebotarm_cls():
    if str(_OFFICIAL_REPO) not in sys.path:
        sys.path.insert(0, str(_OFFICIAL_REPO))
    from reBotArm_control_py.actuator import RebotArm

    return RebotArm


class RebotB601DMInterface:
    """6 自由度机械臂 + 1 自由度夹爪的硬件接口。"""

    NUM_ARM_JOINTS = len(config.ARM_JOINT_NAMES)

    def __init__(
        self,
        hw_yaml: str | None = None,
        port: str | None = None,
        arm_vlim: float | None = config.DEFAULT_VLIM,
        gripper_vlim: float | None = config.DEFAULT_VLIM,
        max_joint_step_rad: float = config.DEFAULT_MAX_JOINT_STEP_RAD,
        gripper_limits: tuple[float, float] | None = None,
        control_mode: str = "pos_vel",
        engage_gripper_motor: bool = True,
        feedback_reader=None,
    ):
        self._feedback_reader=feedback_reader
        self.last_feedback_frame=None
        self._last_gripper_mit_command=None
        RebotArm = _load_rebotarm_cls()
        if hw_yaml is None:
            # 不传时用 rebotarm.yaml -> rebotarm_dm.yaml（已验证的 DM 配置）
            self._arm = RebotArm()
        else:
            self._arm = RebotArm(hw_yaml)

        # 串口覆盖：官方 yaml 里写的是 /dev/ttyACM0，这里允许换成稳定路径
        if port is not None:
            self._arm._channel = self._resolve_port(port)  # 运行时覆盖，不修改上游文件

        # None = 不覆盖，用官方 yaml 里的 per-joint vlim（J1~J3 5.0 / J4~J6 3.0）
        self.arm_vlim = None if arm_vlim is None else float(arm_vlim)
        self.gripper_vlim = None if gripper_vlim is None else float(gripper_vlim)
        self.max_joint_step_rad = float(max_joint_step_rad)
        # "pos_vel"（位置速度模式）或 "mit"（阻抗/运控模式）。
        # ⚠️ 遥操作主路径固定传 "mit"（hardware_controller 不再暴露切换）。
        # 默认 "pos_vel" 只为**标定脚本**保留（它们需要位置模式慢速探边界）；
        # 新写的遥操作/控制代码不要再依赖这个默认值。
        if control_mode not in ("pos_vel", "mit"):
            raise ValueError(f"control_mode 只能是 pos_vel 或 mit，收到 {control_mode!r}")
        self.control_mode = control_mode
        # ★ 夹爪电机是否参与使能（2026-10-07 加，为了"夹爪损伤时别让它出力"）
        #   False = 夹爪电机根本不让能：不进 MIT、不发任何帧、不 enable
        #   -> 零力矩、可以手推，不会顶着卡死的机构憋着发热
        #   （历史教训：夹爪曾因 MOS 过温锁存 status_code=12 而"看起来坏了"）
        self.engage_gripper_motor = bool(engage_gripper_motor)
        # 夹爪电机角的安全范围。默认用 config 里的经验值；
        # 标定时可以放宽，以便先探明真实的开合方向与行程。
        self.gripper_limits = tuple(gripper_limits) if gripper_limits else (
            config.GRIPPER_COMMAND_MIN_RAD,
            config.GRIPPER_COMMAND_MAX_RAD,
        )

        self._arm_vlim_vec = (
            None if self.arm_vlim is None
            else np.full(self.NUM_ARM_JOINTS, self.arm_vlim, dtype=np.float64)
        )
        self._gripper_vlim_vec = (
            None if self.gripper_vlim is None
            else np.full(self._arm.gripper.num_joints, self.gripper_vlim, dtype=np.float64)
        )

        self._q_last_cmd: np.ndarray | None = None
        self._gripper_last_cmd: np.ndarray | None = None
        self._enabled = False
        self._connected = False
        self._last_arm_mit_command=None

    @staticmethod
    def _resolve_port(port: str) -> str:
        """把 /dev/rebot_arm 这类 udev 符号链接解析成真实的 /dev/ttyACM*。

        上游 RebotArm 只在通道名以 ``/dev/tty`` 开头时才走串口，否则会当成
        网卡名（现象是 ``if_nametoindex failed``）。所以这里必须解析链接，
        同时又保留用稳定符号链接配置的好处。
        """
        real = os.path.realpath(port)
        if not real.startswith("/dev/tty"):
            raise ValueError(
                f"串口路径 {port!r} 解析为 {real!r}，不是 /dev/tty* 设备；"
                "请检查机械臂 USB-CAN 桥是否插好"
            )
        if real != port:
            print(f"[B601-DM] {port} -> {real}")
        return real

    # ------------------------------------------------------------------ 生命周期
    def connect(self) -> None:
        print(f"[B601-DM] 打开串口 {self._arm._channel} ...")
        self._arm.connect()
        self._connected = True
        try:pos, _, _ = self.read_state()
        except Exception:
            self.close()
            raise
        print(f"[B601-DM] 已连接。当前关节角(deg): {np.degrees(pos).round(2).tolist()}")

    @staticmethod
    def _status_text(code: int) -> str:
        return {
            0: "失能", 1: "使能", 8: "未标定", 9: "过压", 10: "欠压",
            11: "过流", 12: "MOS过温", 13: "线圈过温", 14: "通信丢失", 15: "过载",
        }.get(int(code), "未知")

    def _clear_motor_faults(self) -> None:
        """使能前读 7 个电机的 status_code，有锁存故障就 clear_error 并复读。

        为什么必须做（2026-10-07 真机踩到）：DM 电机被保护锁存后会**拒绝使能**，
        但它的**反馈正常、控制模式也是 MIT** —— 于是"命令帧发出去了、电机就是不动、
        力矩恒为 ±0.002 N·m"，极易误判成"电机坏了/夹爪坏了"。
        实测那次是夹爪 status_code=12（MOS 过温保护，而当时温度只有 33°C，
        属于**历史触发后锁存**）。clear_error() 之后立刻恢复正常出力。

        DM 状态码：0 失能 / 1 使能 / 8 未标定 / 9 过压 / A 欠压 / B 过流 /
                  C MOS过温 / D 线圈过温 / E 通信丢失 / F 过载
        """
        motors = list(self._arm.arm._mm.items()) + list(self._arm.gripper._mm.items())
        still_bad: list[str] = []
        for name, motor in motors:
            code = None
            try:
                motor.request_feedback()
                time.sleep(0.05)
                st = motor.get_state()
                code = int(st.status_code) if st is not None else None
            except Exception:  # noqa: BLE001
                continue
            if code is None or code <= 1:
                continue
            print(f"[B601-DM] ⚠️ {name} 处于故障态 status_code={code}"
                  f"（{self._status_text(code)}），尝试清故障 …")
            try:
                motor.clear_error()
                time.sleep(0.25)
                motor.request_feedback()
                time.sleep(0.1)
                st2 = motor.get_state()
                code2 = int(st2.status_code) if st2 is not None else None
            except Exception as e:  # noqa: BLE001
                print(f"[B601-DM]    → 清故障异常：{type(e).__name__}: {e}")
                code2 = None
            if code2 is not None and code2 > 1:
                still_bad.append(f"{name}({self._status_text(code2)})")
                print(f"[B601-DM]    → 仍为 status_code={code2}（{self._status_text(code2)}）")
            else:
                print(f"[B601-DM]    → 已清除，status_code={code2}")
        if still_bad:
            raise RuntimeError(
                "以下电机清故障后仍处于保护态，拒绝使能（继续运行会表现为"
                f"'发了命令不动'）：{', '.join(still_bad)}"
            )

    def set_gripper_tmax(self, value: float) -> bool:
        """写夹爪电机 TMAX（寄存器 23）并读回校验，返回是否成功。

        必须在 ``mode_mit()`` 之后、电机使能之前调用。写失败时调用方应让夹爪
        不使能，避免在没有力矩上限的情况下夹到硬物。
        """
        if self._arm.gripper.num_joints <= 0:
            return False
        from motorbridge import RID_TMAX

        name = self._arm.gripper._jn[0]
        motor = self._arm.gripper._mm[name]
        old = None
        try:
            old = motor.get_register_f32(RID_TMAX, 500)
        except Exception as e:  # noqa: BLE001
            print(f"[B601-DM] ⚠️ 读夹爪 TMAX 失败：{e}")
        try:
            motor.write_register_f32(RID_TMAX, float(value))
            time.sleep(0.05)
            new = float(motor.get_register_f32(RID_TMAX, 500))
        except Exception as e:  # noqa: BLE001
            print(f"[B601-DM] ❌ 写夹爪 TMAX 失败：{e}")
            return False
        print(f"[B601-DM] 夹爪 TMAX: {old} -> {new:.3f} N·m（目标 {value:.3f}）")
        return abs(new - float(value)) < 0.05

    def enable(
        self,
        initial_vlim: float = 0.05,
        vel_kp_override: dict[str, float] | None = None,
        mit_gains: tuple[float | np.ndarray, float | np.ndarray] | None = None,
    ) -> None:
        """按 ``control_mode`` 切换模式并使能（遥操作固定 MIT）。

        安全顺序（很重要，别改）：**先把目标设成当前实测位置，再使能**。
        如果驱动器上电后的默认目标不是当前位置，直接使能会让手臂瞬间猛冲。
        这里还额外把第一条指令的 vlim 压到 0.05 rad/s（≈2.9°/s），
        万一真发生意外运动也是慢速的。

        vel_kp_override: {关节名: vel_kp}，在**切完模式之后、使能之前**写入。
        顺序很关键——``mode_pos_vel()`` 会把 yaml 里的参数写进电机，
        所以覆盖必须放在它后面；而**绝不能在使能状态下写增益寄存器**：
        实测那样做会让电机进入持续振荡（11° 级），且与写入的值无关。
        """
        if not self._connected:
            raise RuntimeError("先调用 connect()")

        if self.control_mode == "mit":
            # Expand scalar or per-axis gains before any mode/register writes.
            gains = mit_gains if mit_gains is not None else (30.0, 4.0)
            kp, kd = [np.broadcast_to(np.asarray(g, dtype=float),
                                     (self.NUM_ARM_JOINTS,)).copy() for g in gains]
            if (not np.isfinite(np.r_[kp, kd]).all()
                    or np.any((kp <= 0) | (kp > 500)) or np.any(kd < 0)):
                raise ValueError("Invalid MIT startup gains")

        if self.control_mode == "mit":
            # MIT 没有 vlim，速度限制完全由上层整形器承担
            if self._arm.arm.mode_mit() is False:
                raise RuntimeError('手臂 MIT 模式设置失败，拒绝使能')
            # ⚠️ 夹爪必须也用 MIT：send_mit() 里给夹爪发的是 **MIT 帧**。
            # 若这里设成 pos_vel（旧代码就是这样），帧类型与模式不匹配，
            # 电机会直接忽略 —— 2026-10-05 实测：夹爪 66 秒一动不动、
            # 力矩恒为 ±0.002 N·m，看起来像"夹爪坏了"，其实命令根本没生效。
            # 夹持力由上层 _limit_gripper_force() 限制（kp·超前量 ≤ 2 N·m）。
            if self.engage_gripper_motor:
                if self._arm.gripper.mode_mit() is False:
                    raise RuntimeError('夹爪 MIT 模式设置失败，拒绝使能')
                # 2026-11-04：把 TMAX 从 10 降到 config.GRIPPER_TMAX（2.5），
                # 作为撞击力矩的硬上限。必须在 mode_mit() 之后、使能之前写。
                if (self._arm.gripper.num_joints > 0
                        and not self.set_gripper_tmax(config.GRIPPER_TMAX)):
                    print("[B601-DM] ❌ 夹爪 TMAX 设置失败 -> 夹爪不使能（防止无保护夹持）")
                    self.engage_gripper_motor = False
            else:
                print("[B601-DM] ⚠️ 夹爪电机**不参与使能**（--no-gripper-motor）："
                      "不进 MIT、不发帧、不使能，保持零力矩可手推")
        else:
            if self._arm.arm.mode_pos_vel(vlim=self._arm_vlim_vec) is False:
                raise RuntimeError('手臂位置模式设置失败，拒绝使能')
            if self.engage_gripper_motor:
                if self._arm.gripper.mode_pos_vel(vlim=self._gripper_vlim_vec) is False:
                    raise RuntimeError('夹爪位置模式设置失败，拒绝使能')

        if vel_kp_override and self.control_mode == "pos_vel":
            for name, val in vel_kp_override.items():
                self._arm.arm._mm[name].write_register_f32(25, float(val))
            time.sleep(0.05)

        # 使能前先清故障（2026-10-07 真机踩到，见 _clear_motor_faults 的说明）
        self._clear_motor_faults()

        pos, _, _ = self.read_state()
        self._q_last_cmd = np.asarray(pos[: self.NUM_ARM_JOINTS], dtype=np.float64).copy()
        self._gripper_last_cmd = np.asarray(pos[self.NUM_ARM_JOINTS :], dtype=np.float64).copy()

        if self.control_mode == "mit":
            # ⚠️ 绝对不能发零增益：MIT 下 kp=0 就是**零力矩**，手臂会直接掉下去。
            # 必须用**真实增益 + 当前位置**做首条指令，电机才会立刻撑住。
            n = self.NUM_ARM_JOINTS
            print(f"[B601-DM] 使能前先撑住当前位置（MIT kp={kp.tolist()} kd={kd.tolist()}，积分从 0 开始）")
            self._arm.arm.send_mit(self._q_last_cmd, np.zeros(n),
                                   kp, kd, np.zeros(n))
            self._last_arm_mit_command=Command(self._q_last_cmd.copy(),np.zeros(n),kp.copy(),kd.copy(),np.zeros(n))
            if self.engage_gripper_motor and self._arm.gripper.num_joints > 0:
                # 夹爪同样用真实增益撑住当前位置（绝不能发零增益）
                ng = self._arm.gripper.num_joints
                self._arm.gripper.send_mit(
                    self._gripper_last_cmd, np.zeros(ng),
                    np.full(ng, config.GRIPPER_MIT_KP), np.full(ng, config.GRIPPER_MIT_KD),
                    np.zeros(ng),
                )
                self._last_gripper_mit_command=Command(self._gripper_last_cmd.copy(),np.zeros(ng),
                    np.full(ng,config.GRIPPER_MIT_KP),np.full(ng,config.GRIPPER_MIT_KD),np.zeros(ng))
        else:
            tiny = np.full(self.NUM_ARM_JOINTS, float(initial_vlim), dtype=np.float64)
            g_tiny = np.full(self._arm.gripper.num_joints, float(initial_vlim), dtype=np.float64)
            print(f"[B601-DM] 使能前先把目标设为当前位置，首条指令 vlim={initial_vlim} rad/s")
            self._arm.arm.send_pos_vel(self._q_last_cmd, tiny)
            if self.engage_gripper_motor and self._arm.gripper.num_joints > 0:
                self._arm.gripper.send_pos_vel(self._gripper_last_cmd, g_tiny)

        if self.engage_gripper_motor:
            self._arm.enable_all()
        else:
            # 只使能手臂那一组；夹爪组保持未使能
            for gname, g in self._arm._groups.items():
                if gname == "gripper":
                    continue
                g.enable()
        self._enabled = True
        if self.control_mode == "mit":
            # MIT 没有 vlim；速度上限由上层整形器负责。别再打印 vlim，免得误以为它生效。
            mode_txt = "MIT（无 vlim；速度由上层整形器限制）"
        else:
            mode_txt = "POS_VEL，vlim=" + (
                f"{self.arm_vlim} rad/s（统一覆盖）" if self.arm_vlim is not None
                else f"官方 yaml 值（J1~J3 {config.OFFICIAL_VLIM_J1_J3} / "
                     f"J4~J6 {config.OFFICIAL_VLIM_J4_J6} rad/s）"
            )
        print(
            f"[B601-DM] 已使能：{mode_txt}，"
            f"单步限幅={np.degrees(self.max_joint_step_rad):.1f} deg"
        )
        # 使能后读回确认 TMAX 没被 enable 流程覆盖（只读，不再写）
        if (self.control_mode == "mit" and self.engage_gripper_motor
                and self._arm.gripper.num_joints > 0):
            try:
                from motorbridge import RID_TMAX

                name = self._arm.gripper._jn[0]
                val = float(self._arm.gripper._mm[name].get_register_f32(RID_TMAX, 500))
                print(f"[B601-DM] 使能后夹爪 TMAX 读回 = {val:.3f} N·m")
                if abs(val - float(config.GRIPPER_TMAX)) > 0.05:
                    print("[B601-DM] ⚠️ TMAX 与设定不符！夹爪力矩上限可能未生效")
            except Exception as e:  # noqa: BLE001
                print(f"[B601-DM] ⚠️ 使能后读夹爪 TMAX 失败：{e}")

    def close(self) -> None:
        """先失能再断开（失能后手臂会靠重力下垂，请先扶住）。"""
        if self._connected:
            self.disable()
            self._arm.disconnect()
            self._connected = False
            print("[B601-DM] 已断开串口。")

    def disable(self) -> None:
        if self._connected:
            self._arm.disable_all()
            self._enabled = False
            print("[B601-DM] 全部电机失能指令已由 SDK 提交（非逐电机回执）。")

    def estop(self) -> None:
        """急停：立即失能电机。注意手臂会失去支撑。"""
        if self._connected:
            self._arm.estop()
            self._enabled = False
            print("[B601-DM] !! 急停：电机已失能 !!")

    # -------------------------------------------------------------------- 读取
    def read_state(self):
        """返回 (pos[7], vel[7], torq[7])，顺序 = joint1..joint6, gripper。"""
        reader=getattr(self,'_feedback_reader',None)
        if reader is not None:
            from ..feedback_acquisition import FeedbackAcquisitionError
            self.last_feedback_frame=None
            controllers=getattr(self._arm,'_ctrl_map',{})
            if set(controllers)!= {'damiao'}:
                raise FeedbackAcquisitionError(reason='ordered batch requires one Damiao bus')
            joints=self._arm._all_joints
            if len(joints)!=7:raise FeedbackAcquisitionError(reason='ordered batch requires six arm axes and one gripper')
            frame=reader.read(controllers['damiao'],[int(j.motor_id) for j in joints])
            self.last_feedback_frame=frame
            frame.require_complete()
            return frame.position.copy(),frame.velocity.copy(),frame.torque.copy()
        return self._arm.get_state()

    def read_temperatures(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (t_mos[7], t_rotor[7])，单位 °C，只读、不发指令。

        上游 `RebotArm.get_state()` 只返回 pos/vel/torq，把 DM 反馈帧里的
        温度丢掉了；但底层 `MotorState` 是有 `t_mos`（MOS 温度）和 `t_rotor`
        （转子温度）的。这里直接遍历电机读数（只读，不改上游代码）。

        用途：2026-10-06 操作者反馈"J2 电机有点烫手"，从此不再靠手感判断。
        出厂过温保护 `OT_Value = 100°C`（寄存器 2）。
        """
        frame=getattr(self,'last_feedback_frame',None)
        if getattr(self,'_feedback_reader',None) is not None and frame is not None:
            return frame.temperature_mos.copy(),frame.temperature_rotor.copy()
        mos, rot = [], []
        for jc in getattr(self._arm, "_all_joints", []):
            st = None
            try:
                st = self._arm._motor_map[jc.name].get_state()
            except Exception:  # noqa: BLE001
                pass
            mos.append(float(getattr(st, "t_mos", float("nan"))) if st is not None else float("nan"))
            rot.append(float(getattr(st, "t_rotor", float("nan"))) if st is not None else float("nan"))
        return np.asarray(mos, dtype=np.float64), np.asarray(rot, dtype=np.float64)

    def read_arm_positions(self) -> np.ndarray:
        pos, _, _ = self._arm.get_state()
        return np.asarray(pos[: self.NUM_ARM_JOINTS], dtype=np.float64)

    def read_gripper_position(self) -> np.ndarray:
        pos, _, _ = self._arm.get_state()
        return np.asarray(pos[self.NUM_ARM_JOINTS :], dtype=np.float64)

    # -------------------------------------------------------------------- 发送
    def send_mit(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau: np.ndarray,
        gripper_pos: np.ndarray | None = None,
        gripper_gains: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """MIT 模式下发（阻抗 + 速度 + 力矩前馈）。返回实际发出的位置。

        注意：MIT **没有 vlim**，速度上限完全由上层整形器承担。所以上层必须保证
        整形器始终开着（`JointController.use_shaper=True`），否则就没有任何速度限制。
        """
        if not self._enabled:
            raise RuntimeError("电机未使能")
        values=[np.asarray(x,float).reshape(-1) for x in (pos,vel,kp,kd,tau)]
        if any(x.shape!=(self.NUM_ARM_JOINTS,) or not np.isfinite(x).all() for x in values):
            raise ValueError('MIT requires five finite six-axis vectors before sending')
        if np.any(values[2]<0) or np.any(values[3]<0):raise ValueError('Negative MIT gain')
        cmd=np.clip(values[0],config.ARM_LOWER,config.ARM_UPPER);values[0]=cmd
        if gripper_pos is not None:
            raw=np.asarray(gripper_pos,float).reshape(-1)
            if raw.shape!=(1,) or not np.isfinite(raw).all():raise ValueError('Invalid gripper command')
            if gripper_gains is not None and (len(gripper_gains)!=3 or not np.isfinite(gripper_gains).all()):
                raise ValueError('Invalid gripper gains')
            if gripper_gains is not None and (gripper_gains[0]<0 or gripper_gains[1]<0):
                raise ValueError('Negative gripper MIT gain')
        accepted=np.ones(self.NUM_ARM_JOINTS,bool);errors=[];gripper_accepted=False
        try:self._arm.arm.send_mit(*values)
        except Exception as error:
            if not getattr(error,'mit_send_failure',False):raise
            accepted[:]=False;accepted[list(error.accepted_indices)]=True;errors.append(str(error))
        previous=getattr(self,'_last_arm_mit_command',None)
        if previous is None:
            previous=Command(*[np.full(self.NUM_ARM_JOINTS,np.nan) for _ in range(5)])
        self._last_arm_mit_command=Command(**{key:np.where(accepted,value,getattr(previous,key)).copy()
            for key,value in zip(('pos','vel','kp','kd','tau'),values)})
        self._q_last_cmd=self._last_arm_mit_command.pos.copy()
        if gripper_pos is not None and self._arm.gripper.num_joints > 0 and self.engage_gripper_motor:
            g = np.clip(np.asarray(gripper_pos, float).reshape(-1), *self.gripper_limits)
            if self.control_mode == "mit":
                # 夹爪也走 MIT：给足 kp 才夹得住；没有 vlim，靠上层整形器限加速度。
                # 未显式给增益时用 config 默认值 —— **绝不回退 POS_VEL**：
                # MIT 模式下电机只认 MIT 帧，发 POS_VEL 会被静默忽略
                # （2026-10-05 的踩坑：夹爪 66 秒一动不动，原因就是这个）。
                gkp, gkd, gtau = (
                    gripper_gains
                    if gripper_gains is not None
                    else (config.GRIPPER_MIT_KP, config.GRIPPER_MIT_KD, 0.0)
                )
                # A position clamp alone cannot stop outward torque-mode drive.
                if np.any(g <= self.gripper_limits[0] + 1e-6) and gtau < 0:
                    gtau = 0.0
                    gkp = max(gkp, config.GRIPPER_MIT_KP)
                    gkd = max(gkd, config.GRIPPER_MIT_KD)
                n = self._arm.gripper.num_joints
                try:
                    self._arm.gripper.send_mit(g, np.zeros(n), np.full(n, gkp),np.full(n, gkd), np.full(n, gtau))
                    gripper_accepted=True
                except Exception as error:
                    if not getattr(error,'mit_send_failure',False):raise
                    errors.append(str(error))
            else:
                self._arm.gripper.send_pos_vel(g, self._gripper_vlim_vec)
                gripper_accepted=True
            if gripper_accepted:
                self._gripper_last_cmd=g.copy()
                if self.control_mode=='mit':
                    self._last_gripper_mit_command=Command(g.copy(),np.zeros(n),np.full(n,gkp),np.full(n,gkd),np.full(n,gtau))
        if errors:raise MITTransportError('; '.join(errors),accepted,gripper_accepted=gripper_accepted)
        return cmd

    @property
    def last_arm_mit_command(self):
        """Last per-axis SDK-accepted payload, not a motor acknowledgement."""
        value=getattr(self,'_last_arm_mit_command',None)
        if value is None or not np.isfinite(np.r_[value.pos,value.vel,value.kp,value.kd,value.tau]).all():return None
        return copy_command(value)

    @property
    def last_gripper_command(self) -> np.ndarray | None:
        """Actual clipped motor position last sent; callers receive a copy."""
        return None if self._gripper_last_cmd is None else self._gripper_last_cmd.copy()

    @property
    def last_gripper_mit_command(self):
        value=getattr(self,'_last_gripper_mit_command',None)
        return None if value is None else copy_command(value)

    def send(self, arm_pos: np.ndarray, gripper_pos: np.ndarray | None = None) -> np.ndarray:
        """发送一条指令，返回实际下发的关节角。

        arm_pos: (6,) rad，期望关节角
        gripper_pos: (1,) rad，夹爪电机角度（None = 夹爪保持不动）
        """
        if not self._enabled:
            raise RuntimeError("电机未使能")

        if self._q_last_cmd is None:
            self._q_last_cmd = self.read_arm_positions()

        target = np.clip(np.asarray(arm_pos, dtype=np.float64).reshape(-1), config.ARM_LOWER, config.ARM_UPPER)
        delta = np.clip(target - self._q_last_cmd, -self.max_joint_step_rad, self.max_joint_step_rad)
        cmd = np.clip(self._q_last_cmd + delta, config.ARM_LOWER, config.ARM_UPPER)
        self._q_last_cmd = cmd

        self._arm.arm.send_pos_vel(cmd, self._arm_vlim_vec)

        if gripper_pos is not None and self._arm.gripper.num_joints > 0:
            g = np.asarray(gripper_pos, dtype=np.float64).reshape(-1)
            g = np.clip(g, *self.gripper_limits)
            if self._gripper_last_cmd is None:
                self._gripper_last_cmd = self.read_gripper_position()
            g_step = np.clip(g - self._gripper_last_cmd, -self.max_joint_step_rad, self.max_joint_step_rad)
            g_cmd = np.clip(
                self._gripper_last_cmd + g_step,
                *self.gripper_limits,
            )
            self._gripper_last_cmd = g_cmd
            self._arm.gripper.send_pos_vel(g_cmd, self._gripper_vlim_vec)

        return cmd

    def hold(self, arm_pos: np.ndarray | None = None, gripper_pos: np.ndarray | None = None) -> None:
        """把目标锁到给定（或实测）位置，不产生新运动。

        传入 arm_pos/gripper_pos 可复用上一帧已读到的状态，避免额外的总线往返。
        """
        if not self._enabled:
            return
        pos = self.read_arm_positions() if arm_pos is None else np.asarray(arm_pos, dtype=np.float64).reshape(-1)
        self._q_last_cmd = pos.copy()
        self._arm.arm.send_pos_vel(pos, self._arm_vlim_vec)

        if self._arm.gripper.num_joints > 0:
            g = (
                self.read_gripper_position()
                if gripper_pos is None
                else np.asarray(gripper_pos, dtype=np.float64).reshape(-1)
            )
            self._gripper_last_cmd = g.copy()
            self._arm.gripper.send_pos_vel(g, self._gripper_vlim_vec)

    # -------------------------------------------------------------------- 工具
    @property
    def has_gripper(self) -> bool:
        return self._arm.gripper.num_joints > 0

    @property
    def channel(self) -> str:
        return str(self._arm._channel)
