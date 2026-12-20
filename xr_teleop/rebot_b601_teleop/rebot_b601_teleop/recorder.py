"""HDF5 遥操作数据采集（面向 VLA 微调）。

当前真机默认使用 schema2.8：保存根目录配对 obs、action、图像和 t_mono_ns。
t_mono_ns 为当前wrist帧采集时刻，主机单调时钟纳秒。
每张新wrist图像选取最近base图像和完整obs/action快照，允许base复用，不设曝光差门槛。
不写原始流、时间线、其他时间字段或文件属性；未配对数据不保存。
action/joints/qpos7维、action/eef8维，末位为夹爪意图。
action 关节与末端字段统一为整形前输入。
图像为 obs/images/base_camera,wrist_camera 两个字段。
joint qpos7维、EEF8维，末位为0=张开/1=闭合。
关节 qvel/qtau 第7维固定为0占位；动作夹爪打包进关节和末端字段。
不写夹爪电机细节、反馈/SDK诊断、控制配置/说明或 flags。
保留双相机、六轴实测状态和整形前动作的配对记录。仿真保持既有格式。
下文包含历史完整格式说明；完整诊断仅可由离线测试显式选择。

设计要点
--------
1. **★ 采样节拍由相机决定（2026-10-07 改）**：一行样本 = 一张**没写过的**新图。
   控制线程照常每拍把状态交上来，但只有当某台相机送来了新的 `frame_number`
   时才真正落盘，其余拍只更新"最近状态"。

   为什么不是按控制拍（50 Hz）存：
     - 相机 30 Hz、控制 50 Hz，比例 5:3 → 每 3 张图被写进 5 行，**约 40% 的行是
       同一张图的重复拷贝**，存储白涨、下游还得再去重。
     - 一行的图片可能是 0~33 ms 之前的旧图，和同一行的关节角不是同一时刻。
     - 相机的**真实**帧率本身就在波动（线程争用、编码、写盘都在挤它），
       **不存在**一个可以写死的标称值。以"新帧到达"为触发条件，就自动跟着真实
       节奏走：掉一帧就少一行，晚了 80 ms 就如实记 80 ms，不做任何补齐/平滑。
   代价与边界：采样率上限 = 控制频率（现在 50 Hz）——相机比控制还快时，两拍之间
   到达的多张图只有最后一张能被看到。相机超过 50 fps 前不需要处理这件事。
2. **动作 = 低层控制器的输入（整形之前）= 策略输出空间**。
   ★ 2026-10-05 修正：早先写成"真正下发的值（整形器输出之后）"，与代码不符。
   实际口径是 **IK 目标（整形前）**——因为那才是策略要学的输出空间；
   整形器输出、积分前馈、速度前馈这些"控制器内部量"另存在 `cmd/*` 里做诊断。
   采集使用 JointController；推理接入还须验证动作定义与内部控制状态一致。
   遥操作存在保持/重新接合门控，不能仅凭共享类认为两侧语义天然一致。
3. **单调时钟**：`time.monotonic_ns()` 为唯一时间基准。`t_mono_ns` = **这一行
   采样时刻 = 图像的曝光时刻**；`dt` = 与上一行的实测间隔（相机节拍，首行用
   控制拍 dt 兜底）；状态来自哪一拍另记在 `t_state_mono_ns`。

   ★ 曝光时刻怎么来的（2026-10-07 改）：**优先用相机硬件时间戳**
   （`t_image_mono_ns`，Global Time，主机时钟域，不过我们的线程）。
   拿不到时才退回 `host_rx_mono_ns − CAMERA_CAPTURE_LATENCY_S`。
   为什么改：那个 55 ms 常数是手测的、精度只有 ±20 ms，而且 `host_rx` 里含着
   相机线程自己的落后量（线程忙/GC/写盘都会推后它）——同一条代码，干净标定时
   残差 0.3 ms、真实录制时 9.6 ms。相机时间戳没有这个负载依赖。
   每一行的来源都记在 `sample_time_source` / `camera_stats` 里，不靠假设。
4. **相机时间戳**：RealSense 的帧时间戳（**单位是毫秒**，见 camera.py 的单位警告）
   与「相机线程收到帧的主机时刻」一起存，便于事后标定「相机-状态」偏移，
   而不是靠最近邻硬配。
5. **事件标记**：clutch_active / frozen / returning / slip 四个布尔量必须记。
   离合器松开段和 A 键回零段都不是示范，转换时按标记切掉，
   否则策略会学会「发呆」和「自己回零」。
   `slip`（2026-10-06 加）= 指令几乎不动、但关节实测速度明显 —— 即静摩擦
   "卡住后脱扣"（保持时周期性抽动 / 停下瞬间的小抖）。建议把这些帧前后
   ±0.3 s 一起 mask，避免把这种"有时抽有时不抽"的多模态学进策略。
6. **raw-first**：原始关节角、末端位姿、手柄位姿都记；动作空间（绝对关节角 /
   末端位姿 / delta）留到数据集转换期再定，不在这里锁死。

HDF5 结构
---------
::

    <session>.h5
      attrs: schema_version / created_at / robot / urdf_path / control_rate_hz
             / host / simulated / shaper / **controller**(JSON) / cameras(JSON) / notes
             / sample_source("camera"|"control") / camera_trigger / sample_rate_hz
             / sample_time_source("camera_stamp"|"host_rx_minus_latency")
             / camera_stats(JSON：每台相机的实测 fps / 唯一帧 / 跳变 / 漏帧)
             / **urdf_sha256** / **urdf_gripper**("soft"|"hard")
      controller = 控制模式 + 全部增益 + 积分门控 + 摩擦前馈 + 夹爪参数
                          （换过控制器而不记录的话，事后分不清哪批数据能用）
      模型指纹 = urdf 文件内容的 sha256 + 夹爪版本；柔性夹爪版与硬指片版共用同一个
                          urdf_path，只靠路径分不清（同 controller 指纹的理由）
      episodes/ep_0000            attrs: task_text / success / aborted / n_frames
                                          / duration_s / start_mono_ns / end_mono_ns
        t_mono_ns                 int64   (T,)      本行采样时刻 = 图像曝光时刻（主机时钟）
        t_state_mono_ns           int64   (T,)      本行状态取自哪一拍控制（见下）
        dt                        float32 (T,)      与上一行的实测间隔（相机节拍）
        obs/qpos                  float32 (T,7)     实测关节角
        obs/qvel                  float32 (T,7)
        obs/qtau                  float32 (T,7)
        obs/ee_pos                float32 (T,3)
        obs/ee_quat               float32 (T,4)     w,x,y,z
        obs/gripper               float32 (T,1)     归一化 0..1 (0=闭合)
        obs/gripper_motor_rad     float32 (T,1)     实测夹爪电机角（原始值，便于对账）
        obs/gripper_motor_vel     float32 (T,1)     实测夹爪电机速度 (rad/s)
        obs/gripper_motor_tau     float32 (T,1)     实测夹爪电机力矩 (N·m)
        obs/frames/<cam>/jpeg     vlen uint8 (T,)   JPEG 原始字节
        obs/frames/<cam>/t_stamp_ms float64 (T,)    相机时间戳（毫秒！RS2 单位）
        obs/frames/<cam>/host_rx_mono_ns int64 (T,) 相机线程收到帧的主机时刻（会被线程负载影响）
        obs/frames/<cam>/t_capture_mono_ns int64 (T,) 曝光时刻(主机时钟，已扣掉流水线延迟)
        obs/frames/<cam>/image_time_source vlen str 该帧曝光时刻的来源（camera_stamp / host_rx_minus_latency）
        obs/frames/<cam>/timestamp_domain  vlen str  时钟域（判断 Global Time 是否生效）
        obs/frames/<cam>/frame_number      int64 (T,) 用于直接算丢帧
        obs/frames/<cam>/exposure, gain    int32 (T,) 逐帧曝光/增益（查自动曝光漂移）
        action/qpos               float32 (T,7)     低层控制器输入（整形之前）= 策略输出空间
        cmd/qpos, cmd/tau_ff, cmd/vel_ff  实际下发/积分/速度前馈（诊断用）
        action/gripper            float32 (T,1)
        action/gripper_motor_rad  float32 (T,1)
        action/ee_pos             float32 (T,3)     对 action/qpos（整形前）做 FK
        action/ee_quat            float32 (T,4)     w,x,y,z
        flags/clutch_active       uint8   (T,)
        flags/frozen              uint8   (T,)
        flags/returning           uint8   (T,)
        flags/slip                uint8   (T,)      指令静止但关节在动（摩擦脱扣）
        target/ee_pos             float32 (T,3)     IK 正在追的目标末端位置
        target/ee_quat            float32 (T,4)     w,x,y,z
        target/valid              uint8   (T,)      该拍目标是否有效

采样约定
--------
第 k 条样本对应**相机的第 k 张新图**：
  - `t_mono_ns[k]` = 这张图的曝光时刻（与 frames/<cam>/t_capture_mono_ns 同值）。
    **优先来自相机硬件时间戳**（Global Time，主机时钟域，负载无关）；
    拿不到时退回 `到达时刻 − config.CAMERA_CAPTURE_LATENCY_S`，
    每个 episode 用了哪条路记在 attrs.sample_time_source 里。
  - `t_state_mono_ns[k]` = 提供 `obs/action/flags/target` 的那一拍控制的时刻
    **它和 `t_mono_ns[k]` 的差 ≤ 半个控制周期**（= obs/图 的时刻偏移上限），
    取的是离曝光时刻最近的那一拍，不做插值——即 obs 永远是真实测到的数，不是算出来的。
  - 因此 `obs[k]` 是"图像曝光时刻附近最近的一次真实状态"，对齐残差就是
    `t_state_mono_ns - t_mono_ns`。
换相机、换帧率、掉帧都不需要改这里：行数自动等于真实到达的图数。
"""

from __future__ import annotations

import json
import os
import platform
import socket
import time
from collections import deque
import hashlib
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import h5py
from .camera_pairing import ExposurePairingMixin, _fno, _frame_key
import numpy as np

# 1.0 -> 1.1（2026-10-07）：采样节拍从"控制拍"改成"相机新帧"。
#   t_mono_ns 的含义随之改变（见文件头），新增 t_state_mono_ns。
# 1.1 -> 1.2（2026-10-07）：曝光时刻改用**相机硬件时间戳**（t_image_mono_ns），
#   不再无条件地 `host_rx − 55 ms`；新增 sample_time_source / image_time_source
#   与逐相机的实测传输延迟统计（attrs.camera_stats）。
# 1.2 -> 1.3（2026-10-11）：加**模型指纹** urdf_sha256 / urdf_gripper。
#   原因：柔性夹爪版与硬指片版用的是**同一个 urdf_path**
#   （assets/reBot_Arm_DM/urdf/ReBot_Arm_DM.urdf），只靠 urdf_path 事后分不清。
# 1.3 -> 1.4（2026-10-11）：末端控制点从 `end_link` 改成 **TCP**（两指指尖中点，
#   URDF 里的 gripper_tcp）。obs/ee_pos、action/ee_pos、target/ee_pos 的**语义变了**：
#   同一组关节角下数值会移动（柔性夹爪 +28.544 mm）。同时新增 ee_frame / ee_offset_m。
SCHEMA_VERSION = "1.6"

# Schema 1.9 omits optional diagnostics/configuration for real-arm episodes.
# These attributes describe file lifecycle and time boundaries, not controls.
EPISODE_STRUCTURE_ATTRS = frozenset({
    'schema_version', 'session_id', 'episode_index', 'created_at',
    'start_mono_ns', 'end_mono_ns', 'duration_s', 'n_frames',
    'success', 'aborted', 'saved', 'capture_incomplete',
})


def _urdf_fingerprint(urdf_path: str) -> tuple[str, str]:
    """按 URDF 内容算 (sha256, 夹爪版本)。路径为空/不存在时返回 ("", "")。

    为什么必须有：柔性夹爪版与硬指片版用的是**同一个 urdf_path**
    （assets/reBot_Arm_DM/urdf/ReBot_Arm_DM.urdf），只看路径事后分不清哪批数据是
    哪版模型采的（跟 controller 指纹踩过的坑同源）。
    夹爪版本直接看 URDF 里引用的 mesh 名：含 soft_gripper_ -> "soft"。
    """
    if not urdf_path:
        return "", ""
    p = Path(urdf_path)
    if not p.is_file():
        return "", ""
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8", "ignore")
    return sha, ("soft" if "soft_gripper_" in text else "hard")


def _urdf_frame_offset(urdf_path: str, frame: str):
    """读 URDF 里指向 ``frame`` 的固定关节的 origin.xyz（单位 m），读不到返回 None。

    用途：数据里记下"这一集的末端控制点(TCP)究竟在哪"。TCP 由各版 URDF 自带
    （柔性夹爪 28.544 mm / 硬指片 0），换 URDF 就换位置——写进 attrs 才追得回来。
    """
    if not urdf_path or not frame:
        return None
    if frame == "end_link":
        return [0.0, 0.0, 0.0]
    p = Path(urdf_path)
    if not p.is_file():
        return None
    try:
        root = ET.parse(p).getroot()
    except ET.ParseError:
        return None
    for j in root.findall("joint"):
        if j.get("type") != "fixed":
            continue
        child = j.find("child")
        if child is None or child.get("link") != frame:
            continue
        o = j.find("origin")
        if o is None:
            return [0.0, 0.0, 0.0]
        return [float(v) for v in o.get("xyz", "0 0 0").split()]
    return None


class _ArrayWriter:
    """可增长的一维/二维数据集，按块预分配，避免每拍 resize。"""

    def __init__(self, parent, name, tail_shape=(), dtype=np.float32, block=512, vlen=False):
        self.tail = tuple(tail_shape)
        self.n = 0
        self.cap = max(int(block), 1)
        if vlen:
            self.ds = parent.create_dataset(
                name, shape=(self.cap,), maxshape=(None,), dtype=h5py.special_dtype(vlen=dtype)
            )
        else:
            self.ds = parent.create_dataset(
                name,
                shape=(self.cap,) + self.tail,
                maxshape=(None,) + self.tail,
                dtype=dtype,
                chunks=(min(self.cap, 512),) + self.tail,
            )

    def append(self, value) -> None:
        if self.n >= self.cap:
            self.cap *= 2
            self.ds.resize((self.cap,) + self.tail)
        self.ds[self.n] = value
        self.n += 1

    def finalize(self) -> None:
        self.ds.resize((self.n,) + self.tail)


def default_camera_serial_to_name(serial: str) -> str:
    return f"cam_{serial[-4:]}" if serial else "cam"


class EpisodeRecorder(ExposurePairingMixin):
    """**每个 episode 写一个独立的 HDF5 文件**。

    目录布局::

        <out_dir>/session_<stamp>/ep_0000.h5
                                 /ep_0001.h5
                                 ...

    为什么一个 episode 一个文件：
      - 写完即 **关闭文件** -> 可以边采边体检（HDF5 不允许读到正在写的文件）
      - 单个文件损坏只损失一个 episode
      - 便于单独搬运、并行处理
      - 每个文件自带全部会话元数据，是自描述的
      - 采样序号写进 `episode_index` 属性和文件名，便于按会话聚合
    """

    def __init__(
        self,
        out_dir: str,
        *,
        session_id: str | None = None,
        robot: str = "reBot B601-DM",
        urdf_path: str = "",
        control_rate_hz: float = 50.0,
        camera_info=None,
        simulated: bool = False,
        shaper_info=None,
        controller_info=None,
        camera_trigger: str | None = None,
        camera_expected: bool = False,
        notes: str = "",
        flush_every: int = 50,
        ee_frame: str | None = None,
        save_diagnostics: bool | None = None,
        save_configuration: bool | None = None,
        save_runtime_flags: bool | None = None,
        structured_state: bool | None = None,
        pairing_diagnostics_dir: str | None = None,
        wrist_driven: bool | None = None,
    ):
        # Real-arm recordings are compact by default. Preserve simulation and
        # allow explicit legacy diagnostic fixtures without changing controls.
        self.save_diagnostics = bool(simulated) if save_diagnostics is None else bool(save_diagnostics)
        self.save_configuration = bool(simulated) if save_configuration is None else bool(save_configuration)
        self.save_runtime_flags = bool(simulated) if save_runtime_flags is None else bool(save_runtime_flags)
        legacy = self.save_diagnostics and self.save_configuration and self.save_runtime_flags
        self.structured_state = (not simulated and not legacy) if structured_state is None else bool(structured_state)
        from .image_layout import camera_names
        self._camera_names = camera_names(camera_info) if self.structured_state else {}
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_dir = Path(out_dir) / f"session_{self.session_id}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        from . import config as _cfg

        self._capture_latency_s = float(_cfg.CAMERA_CAPTURE_LATENCY_S)
        _urdf_sha, _urdf_gripper = _urdf_fingerprint(urdf_path)
        _ee_frame = ee_frame if ee_frame is not None else _cfg.resolve_ee_link(urdf_path)
        _ee_offset = _urdf_frame_offset(urdf_path, _ee_frame)
        self._meta = {
            "schema_version": SCHEMA_VERSION,
            "state_timestamp_definition": "t_state_mono_ns uses host feedback-read completion when provided; otherwise recording snapshot. Neither is motor hardware sample time. t_record_mono_ns timestamps action/command snapshot; read boundaries do not bound motor sample age.",
            "session_id": self.session_id,
            "robot": robot,
            "urdf_path": urdf_path,
            "control_rate_hz": float(control_rate_hz),
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "simulated": bool(simulated),
            "cameras": json.dumps(camera_info or [], ensure_ascii=False),
            # ★ 模型指纹：URDF 内容 sha256 + 夹爪版本（soft / hard）。
            #   原因：柔性夹爪版与硬指片版共用同一个 urdf_path，只靠路径分不清；
            #   训练/复现时要判定用的是哪版模型，靠这两个字段。
            "urdf_sha256": _urdf_sha,
            "urdf_gripper": _urdf_gripper,
            # ★ 末端控制点：obs/action/target 里的 ee_pos、ee_quat 都是这个 frame 的
            #   （2026-10-11 起 = URDF 里的 gripper_tcp；之前是 end_link）。
            #   ee_offset_m = 它相对 end_link 的平移，换夹爪时这个值会变。
            "ee_frame": _ee_frame,
            "ee_offset_m": json.dumps(_ee_offset if _ee_offset is not None else None),
            "ee_offset_reference_frame": "end_link",
            "shaper": json.dumps(shaper_info or {}, ensure_ascii=False),
            # ★ 控制器指纹：控制模式 + 全部增益 + 摩擦前馈参数。
            #   为什么必须有：2026-10-04 那批数据是"位置模式"采的，2026-10-06 换成了
            #   MIT + 积分门控 + 摩擦前馈，**执行语义完全不同**。早先的元数据里
            #   没有这个字段，事后根本分不清哪批是哪批，差点把两批混在一起训。
            "controller": json.dumps(controller_info or {}, ensure_ascii=False),
            "camera_capture_latency_s": self._capture_latency_s,
            "notes": notes,
        }
        from .timebase import EPOCH_MINUS_MONOTONIC_NS, CLOCK_ORIGIN_UNCERTAINTY_NS
        self._meta['clock_epoch_minus_monotonic_ns'] = EPOCH_MINUS_MONOTONIC_NS
        self._meta['clock_origin_uncertainty_ns'] = CLOCK_ORIGIN_UNCERTAINTY_NS
        self._f: h5py.File | None = None
        self._timeline = None
        self._w: dict = {}
        self._frame_writers: dict = {}
        # 采样节拍（见文件头）：触发相机 + 每台相机上一次写过的帧
        self._camera_trigger = camera_trigger
        # 上层显式声明"这个会话应该有相机"。**不能靠 frames 是否为空来判断**：
        # 相机还没出第一帧时 frames 也是空的，那时候退回"按控制拍存"
        # 会把没有图像的行混进相机节拍的数据里（2026-10-07 自测踩到）。
        self._camera_expected = bool(camera_expected)
        self._trigger_camera: str | None = None
        self._last_key: dict[str, int] = {}
        self._cam_stat: dict[str, dict] = {}
        self._time_source: dict[str, str] = {}
        self._src_mixed_warned = False
        # 最近若干拍的状态快照（用于"取离曝光时刻最近的那一拍"）
        self._hist: list[dict] = []
        self._hist_max: int | None = None
        self._last_state_ns: int | None = None
        self._prev_sample_ns: int | None = None
        self._first_sample_ns: int | None = None
        # Independent streams: bounded FIFO wait, nearest exposure matching.
        from . import config as _c
        # The operator's15ms change applies to real capture; preserve simulation's8ms.
        pair_tol_s = .008 if simulated else float(getattr(_c, "CAMERA_SYNC_TOL_S", 0.015))
        self._pair_tol_ns = int(round(pair_tol_s * 1e9))
        # 每台相机最近 N 帧（找最近邻用；只留最新一张会因相位漂移丢掉真正最近的那帧）
        self._pair_hist = 32
        self._expected_serials = {str(c["serial"]) for c in (camera_info or []) if c.get("serial")}
        self._wrist_driven = (self.structured_state and self._camera_expected and
                              len(self._expected_serials)>1) if wrist_driven is None else bool(wrist_driven)
        self._wrist_queue = None
        if self._wrist_driven:
            roles = {name: serial for serial, name in self._camera_names.items()}
            self._base_camera = roles['base_camera']
            self._camera_trigger = roles['wrist_camera']
        self._capture_quality_enabled = self.structured_state and self._camera_expected and len(self._expected_serials)>1
        self._pair_diagnostic_root = (Path(pairing_diagnostics_dir) if pairing_diagnostics_dir else
                                      Path(out_dir)/'_capture_diagnostics') / f'session_{self.session_id}'
        self._pair_audit = None
        self._last_pair_exposure = {}
        self.last_result = None
        self._recent_frames: dict = {}      # serial -> deque[frame]
        # 同一帧只处理一次：相机缓存会连续几拍返回同一张，不设闸门会把同一对图写进多行
        self._last_frame_no: dict = {}
        self._sync_stat = {"paired": 0, "unpaired": 0, "off_sum": 0.0, "off_sqsum": 0.0,
                           "off_n": 0, "off_max": 0.0}
        # "开始前陈旧帧"的容忍窗口：正常只有一帧（33 ms）的量级
        self._stale_window_ns = 250_000_000
        self._epoch_warned = False
        self._stall_warned = False
        self._n = 0
        self._t0_ns = 0
        self._flush_every = max(int(flush_every), 1)
        self.episode_index = 0
        self.current_path: str | None = None

    # ---------------------------------------------------------------- episode
    @property
    def recording(self) -> bool:
        return self._f is not None

    def _write_attrs(self, group, values):
        if self.structured_state:
            return
        for key, value in values.items():
            if self.save_configuration or key in EPISODE_STRUCTURE_ATTRS:
                group.attrs[key] = value

    def start_episode(self, task_text: str, notes: str = "", extra_attrs=None,
                      start_mono_ns: int | None = None) -> int:
        if self.recording:
            raise RuntimeError("已有 episode 正在录制")
        idx = self.episode_index
        # Recording and interrupted episodes must never look like saved data.
        while any((self.out_dir / f"ep_{idx:04d}{suffix}").exists()
                  for suffix in (".tmp", ".h5")) or (
                self._capture_quality_enabled and (self._pair_diagnostic_root/f'ep_{idx:04d}.jsonl').exists()):
            idx += 1
        self.episode_index = idx
        path = self.out_dir / f"ep_{idx:04d}.tmp"
        self._f = h5py.File(str(path), "x", libver="latest")
        g = self._f
        self._write_attrs(g, self._meta)
        if not self.structured_state:
            if not (self.save_diagnostics and self.save_configuration and self.save_runtime_flags):
                g.attrs['schema_version'] = '1.9'
            elif not self._meta['simulated']:
                g.attrs['schema_version'] = '1.8'
        self._write_attrs(g, {"episode_index": idx,
                              "created_at": datetime.now().isoformat(timespec="seconds")})
        self._write_attrs(g, {"task_text": task_text, "episode_notes": notes})
        self._write_attrs(g, {"success": False, "aborted": False, "saved": False,
                              "n_frames": 0, "duration_s": 0.0})
        self._write_attrs(g, extra_attrs or {})

        self.current_path = str(path)
        self._timeline = None
        if not self.structured_state:
            from .global_timeline import GlobalTimeline
            self._timeline = GlobalTimeline(g, _ArrayWriter, _frame_key, self._image_time_ns,
                                           delivery_fields=not self._meta['simulated'] and self.save_diagnostics,
                                           save_configuration=self.save_configuration,
                                           save_runtime_flags=self.save_runtime_flags,
                                           structured_state=False,
                                           camera_names=self._camera_names)
        self._n = 0
        self._t0_ns = int(start_mono_ns) if start_mono_ns is not None else time.monotonic_ns()
        self._write_attrs(g, {"start_mono_ns": self._t0_ns})

        obs = g.create_group("obs")
        act = g.create_group("action")
        joints = obs.require_group('joints') if self.structured_state else obs
        self._w = {
            "t_mono_ns": _ArrayWriter(g, "t_mono_ns", (), np.int64),
            "obs_qpos": _ArrayWriter(joints, "qpos", (7,)),
            "obs_qvel": _ArrayWriter(joints, "qvel", (7,)),
            "obs_qtau": _ArrayWriter(joints, "qtau", (7,)),
            "act_qpos": _ArrayWriter(act.require_group('joints') if self.structured_state else act, "qpos", (7,)),
        }
        if not self.structured_state:
            self._w.update({
                # 这一行的状态来自哪一拍控制；与 t_mono_ns 的差 = 状态/图像时间偏移
                "t_state_ns": _ArrayWriter(g, "t_state_mono_ns", (), np.int64),
                "t_record_ns": _ArrayWriter(g, "t_record_mono_ns", (), np.int64),
                "state_read_start_ns": _ArrayWriter(g, "t_state_read_start_mono_ns", (), np.int64),
                "state_time_source": _ArrayWriter(g, "state_time_source", (), str, vlen=True),
                "dt": _ArrayWriter(g, "dt", (), np.float32),
            })
        if self.structured_state:
            self._w['obs_eef'] = _ArrayWriter(obs, 'eef', (8,))
            self._w['act_eef'] = _ArrayWriter(act, 'eef', (8,))
        if not self.structured_state:
            self._w.update({
                "obs_ee_pos": _ArrayWriter(obs, "ee_pos", (3,)),
                "obs_ee_quat": _ArrayWriter(obs, "ee_quat", (4,)),
                "obs_gripper": _ArrayWriter(obs, "gripper", (1,)),
                "obs_gripper_rad": _ArrayWriter(obs, "gripper_motor_rad", (1,)),
                "obs_gripper_vel": _ArrayWriter(obs, "gripper_motor_vel", (1,)),
                "obs_gripper_tau": _ArrayWriter(obs, "gripper_motor_tau", (1,)),
                "act_gripper": _ArrayWriter(act, "gripper", (1,)),
                "act_ee_pos": _ArrayWriter(act, "ee_pos", (3,)),
                "act_ee_quat": _ArrayWriter(act, "ee_quat", (4,)),
                "act_gripper_rad": _ArrayWriter(act, "gripper_motor_rad", (1,)),
            })
        if self.save_runtime_flags and not self.structured_state:
            flg = g.create_group("flags")
            self._w.update({
                "f_clutch": _ArrayWriter(flg, "clutch_active", (), np.uint8),
                "f_frozen": _ArrayWriter(flg, "frozen", (), np.uint8),
                "f_returning": _ArrayWriter(flg, "returning", (), np.uint8),
                "f_slip": _ArrayWriter(flg, "slip", (), np.uint8),
            })
        if not self.structured_state:
            tg = g.create_group("target")
            self._w.update({
                "tg_pos": _ArrayWriter(tg, "ee_pos", (3,)),
                "tg_quat": _ArrayWriter(tg, "ee_quat", (4,)),
                "tg_valid": _ArrayWriter(tg, "valid", (), np.uint8),
            })
            cm = g.create_group("cmd")
            self._w.update({
                "cd_qpos": _ArrayWriter(cm, "qpos", (7,)),
                "cd_tau": _ArrayWriter(cm, "tau_ff", (6,)),
                "cd_vel": _ArrayWriter(cm, "vel_ff", (6,)),
            })
        self._delivery_w = {}
        self._feedback_w = {}
        if not self._meta['simulated'] and self.save_diagnostics and not self.structured_state:
            from .mit_delivery import DELIVERY_SPEC, DELIVERY_DEFINITION
            if self.save_configuration:
                cm.attrs['submission_definition'] = DELIVERY_DEFINITION
            self._delivery_w = {name:_ArrayWriter(cm,name,shape,dtype)
                               for name,(shape,dtype) in DELIVERY_SPEC.items()}
            self._w.update({f'delivery_{name}':writer for name,writer in self._delivery_w.items()})
            from .feedback_record import FEEDBACK_SPEC,FEEDBACK_DEFINITION
            fg=g.create_group('feedback_acquisition')
            if self.save_configuration:
                fg.attrs['definition']=FEEDBACK_DEFINITION
            self._feedback_w={name:_ArrayWriter(fg,name,shape,dtype) for name,(shape,dtype) in FEEDBACK_SPEC.items()}
            self._w.update({f'feedback_{name}':writer for name,writer in self._feedback_w.items()})
        self._frame_writers = {}
        if self.structured_state:
            images = obs.create_group('images')
            for serial, name in self._camera_names.items():
                self._frame_writers[serial] = {'jpeg':_ArrayWriter(images,name,(),np.uint8,vlen=True)}
        self._trigger_camera = self._camera_trigger
        self._last_key = {}
        self._cam_stat = {}
        self._time_source = {}
        self._src_mixed_warned = False
        self._hist = []
        self._hist_max = None
        self._last_state_ns = None
        self._recent_frames = {}
        self._last_frame_no = {}
        self._sync_stat = {"paired": 0, "unpaired": 0, "off_sum": 0.0, "off_sqsum": 0.0,
                           "off_n": 0, "off_max": 0.0}
        self._prev_sample_ns = None
        self._first_sample_ns = None
        self._epoch_warned = False
        self._stall_warned = False
        self._last_pair_exposure = {}
        self.capture_warning = None
        self._warning_sent = False
        if self._wrist_driven:
            from .wrist_recording import WristFrameQueue
            self._wrist_queue = WristFrameQueue(self._base_camera, self._camera_trigger,
                                                start_ns=self._t0_ns, event=self._pair_event)
        if self._capture_quality_enabled:
            from .camera_pairing import PairAudit
            self._pair_audit = PairAudit(self._pair_diagnostic_root/f'ep_{idx:04d}.jsonl')
            self._pair_event('start', processed_ns=self._t0_ns,
                             policy='wrist_nearest' if self._wrist_driven else 'strict_exposure',
                             trigger_camera=self._camera_trigger,
                             expected_cameras=sorted(self._expected_serials))
        print(f"[录制] 开始 {path.name}  任务：{task_text!r}")
        return idx

    def add(
        self,
        *,
        t_mono_ns: int,
        dt: float,
        obs: dict,
        action: dict,
        flags: dict,
        target: dict,
        cmd: dict | None = None,
        frames: dict | None = None,
        t_state_mono_ns: int | None = None,
        t_state_read_start_mono_ns: int | None = None,
        feedback_sequence: int | None = None,
    ) -> bool:
        """真机仅写合格配对行；旧格式另存原始流。时间仅用于内存配对。"""
        if not self.recording:
            return False
        frames = frames or {}
        sample = {
            "t_mono_ns": int(t_mono_ns),
            "t_state_mono_ns": int(t_state_mono_ns) if t_state_mono_ns else int(t_mono_ns),
            "state_read_start_ns": int(t_state_read_start_mono_ns or 0),
            "feedback_sequence": int(feedback_sequence) if feedback_sequence is not None else -1,
            "state_time_source": "host_feedback_read_end" if t_state_mono_ns else "record_snapshot",
            "dt_ctrl": float(dt),
            "obs": obs,
            "action": action,
            "flags": flags,
            "target": target,
            "cmd": cmd or {},
            "frames": frames,
        }
        if self._timeline is not None:
            self._timeline.add(sample)
        # 保留最近若干拍：新帧到达时挑离**曝光时刻**最近的那一拍作状态来源。
        # 历史长度必须盖住流水线延迟（曝光比到达早 ~55 ms ≈ 3 拍），
        # 只留 2 拍会够不到曝光时刻，状态会系统性偏晚（2026-10-07 自测测到 +26 ms）
        if self._hist_max is None:
            dt_ctrl = max(float(sample["dt_ctrl"]), 1e-3)
            self._hist_max = int(min(1000, max(4, np.ceil(1.0 / dt_ctrl) + 3)))
        self._hist.append(sample)
        if len(self._hist) > self._hist_max:
            del self._hist[0]

        if self._wrist_driven:
            return self._add_wrist(sample)
        # Legacy diagnostic and simulation paths retain their existing matcher.
        if len(frames) >= 2 or len(self._expected_serials) >= 2:
            wrote = self._add_paired(sample)
            if self._capture_quality_enabled and self.capture_warning is None:
                since = int(t_mono_ns)-(self._prev_sample_ns or self._t0_ns)
                if since > 150_000_000:
                    self.capture_warning = '双相机超过150 ms没有合格配对，片段可能不完整；请检查相机同步'
                    self._pair_event('warning', reason='live_pairing_gap', gap_ns=since, processed_ns=int(t_mono_ns))
                    print(f'[录制] ⚠️ {self.capture_warning}')
            return wrote

        # Single-camera sessions also preserve every frame drained from the ring.
        if len(frames) == 1:
            serial, current = next(iter(frames.items()))
            if "_batch" in current:
                wrote = False
                for frame in current["_batch"]:
                    wrote = self.add(t_mono_ns=t_mono_ns, dt=dt, obs=obs,
                                     action=action, flags=flags, target=target,
                                     cmd=cmd, frames={serial: frame},
                                     t_state_mono_ns=t_state_mono_ns,
                                     t_state_read_start_mono_ns=t_state_read_start_mono_ns,
                                     feedback_sequence=feedback_sequence) or wrote
                return wrote

        # 这一拍没有相机帧：相机还没出第一张，或者相机卡住了。
        # ★ 绝不在这里"退回按控制拍存"——那会写出没有图像的行，和相机节拍的
        #   行混在一起，事后分不清。宁可这一拍不写（信息量为零）。
        if not frames:
            if self._camera_expected:
                self._maybe_warn_stall(sample)
                return False
            # 确实没有相机（--no-camera）：退回按控制拍采样，别把 episode 录成空的
            return self._commit(sample, sample["frames"], t_sample_ns=None)

        trig = self._trigger_camera or self._pick_trigger(frames)
        if trig is None:
            return self._commit(sample, sample["frames"], t_sample_ns=None)
        self._trigger_camera = trig

        f = frames.get(trig) or {}
        key = _frame_key(f)
        last = self._last_key.get(trig)
        if key is not None and last is not None and key[0] == last[0] and key[1] <= last[1]:
            self._maybe_warn_stall(sample)
            return False  # 还是上一张图，这一拍没有新信息
        if key is not None:
            self._last_key[trig] = key

        host_ns = int(f.get("host_rx_mono_ns") or 0)
        if host_ns or int(f.get("t_image_mono_ns") or 0) > 0:
            # ★ 图像内容是在**曝光时刻**拍的，不是"相机线程收到它的时刻"。
            #   两者差一个流水线延迟；按到达时刻去挑最近的控制拍，会让状态
            #   系统性地比画面晚。基准优先取相机硬件时间戳（负载无关），
            #   没有才退回 host_rx − 常数。
            ref_ns, ref_kind = self._image_time_ns(f)
            self._note_time_source(trig, ref_kind)
            # ★ 历史窗口必须盖住"曝光 → 我们真正处理这一帧"的总延迟。
            #   交付一旦被队列化（相机进程的环缓冲），帧可能比 host_rx 晚上百 ms
            #   才轮到我们处理；窗口若还是写死的 6 拍，挑"最近一拍"就会取到错的拍
            #   —— 这正是"改了交付方式就必须同步改对齐"的地方。只增不减、上限 60 拍。
            if host_ns:
                dt_ctrl = max(float(sample["dt_ctrl"]), 1e-3)
                need = int(np.ceil((max(host_ns - ref_ns, 0) + 1e8) / dt_ctrl)) + 2
                self._hist_max = min(60, max(self._hist_max or 0, need))
            early_ns = self._t0_ns - ref_ns  # >0 = 这帧是按下 B 之前拍的
            if early_ns > 0:
                if early_ns <= self._stale_window_ns:
                    # 正常情况：开始前最后一张图（最多 0.25 s 前）。
                    # 消费掉帧号但不写——否则 episode 的第一行会配一张"动作还没开始"的图。
                    return False
                # 超窗：多半不是"陈旧一帧"，而是时钟域不一致或相机卡住。
                # 这里**不敢丢**：静默丢帧会让整场数据没有图像，是最糟的失败模式。
                if not self._epoch_warned:
                    self._epoch_warned = True
                    print(
                        f"[录制] ⚠️ 相机帧时刻比 episode 开始早 {early_ns / 1e9:.1f}s，"
                        f"远超一帧（时钟域不一致？相机卡住？）。此处照常记录，"
                        f"请用 obs/frames/*/host_rx_mono_ns 自行核对"
                    )
        # 图像列取这一拍（必然含新帧）；状态列取离**曝光时刻**最近的那一拍
        return self._commit(self._pick_nearest(ref_ns), sample["frames"], t_sample_ns=ref_ns)

    def _add_wrist(self, sample, *, flush=False, end_ns=None):
        self._wrist_queue.ingest(sample['frames'], sample['t_mono_ns'])
        def ready(stamp):
            return bool(self._hist) and self._hist[-1]['t_state_mono_ns'] >= stamp
        def commit(stamp, frames):
            state = self._pick_nearest(stamp)
            if abs(state['t_state_mono_ns']-stamp) > 500_000_000:
                return False
            return self._commit(state, frames, t_sample_ns=stamp)
        wrote = self._wrist_queue.drain(sample['t_mono_ns'], commit, ready,
                                         flush=flush, end_ns=end_ns)
        if self.capture_warning is None:
            missing = list(self._wrist_queue.faults)
            since = sample['t_mono_ns']-(self._prev_sample_ns or self._t0_ns)
            if missing or since > 500_000_000:
                self.capture_warning = f'腕部采样出现断流或数据缺失：{missing or "超过500ms没有新记录"}'
                print(f'[录制] ⚠️ {self.capture_warning}')
        return wrote

    # ------------------------------------------------------------ 节拍闸门内部
    def _image_time_ns(self, frame: dict) -> tuple[int, str]:
        """这一帧的曝光时刻（主机单调时钟）+ 它来自哪条路。0 = 两条路都不通。

        优先 `t_image_mono_ns`（相机硬件时间戳，Global Time，负载无关）；
        没有时才退回 `host_rx − CAMERA_CAPTURE_LATENCY_S`（那个 ±20 ms 的手测常数）。
        选路结果逐帧写进数据，事后能一眼看出哪一行是靠常数撑着的。
        """
        if getattr(self, '_wrist_driven', False):
            from .wrist_recording import frame_time
            return frame_time(frame, time.monotonic_ns())
        t_img = int(frame.get("t_image_mono_ns") or 0)
        if t_img > 0:
            return t_img, "camera_stamp"
        host = int(frame.get("host_rx_mono_ns") or 0)
        if host > 0:
            return host - int(round(self._capture_latency_s * 1e9)), "host_rx_minus_latency"
        return 0, "none"

    def _note_time_source(self, cam: str, kind: str) -> None:
        """记录/监控曝光时刻的来源。中途换路会让同一集的时间基准不一致。"""
        if kind == "none":
            return
        prev = self._time_source.get(cam)
        if prev is None:
            self._time_source[cam] = kind
            if kind == "host_rx_minus_latency":
                print(
                    f"[录制] ⚠️ {cam} 拿不到可信的相机硬件时间戳，改用 "
                    f"host_rx − {self._capture_latency_s * 1e3:.0f} ms 回退"
                    f"（那个常数只有 ±20 ms 精度，且会随负载漂）"
                )
            return
        if kind != prev:
            self._time_source[cam] = kind
            self._src_mixed_warned = True
            print(f"[录制] ⚠️ {cam} 曝光时刻来源中途由 {prev} 变成 {kind}——"
                  "这一集的时间基准不一致（体检会看到），别静默忽略")

    def _maybe_warn_stall(self, sample: dict) -> None:
        """相机节拍下迟迟没有新帧 → 提醒一次。

        数据采集最怕静默失败：相机卡住/掉线时不提醒，会录出一段"只有开头有图"
        的数据，体检时才发现整段白采。
        """
        if self._stall_warned or self._prev_sample_ns is None:
            return
        if (sample["t_mono_ns"] - self._prev_sample_ns) / 1e9 < 2.0:
            return
        self._stall_warned = True
        print("[录制] ⚠️ 已经超过 2 s 没有新的相机帧——相机卡住/掉线？"
              "这段的行率会塌下去，按 B 停下先查相机")

    def _pick_trigger(self, frames: dict) -> str | None:
        """多相机时挑一台做触发相机（单相机就是它自己）。"""
        if not frames:
            return None
        if len(frames) == 1:
            return next(iter(frames))
        # 多相机：默认按序号取第一台。要精确控制请显式传 camera_trigger=
        chosen = sorted(frames)[0]
        if not getattr(self, "_trigger_warned", False):
            self._trigger_warned = True
            print(f"[录制] 多相机 {sorted(frames)}：以 {chosen} 为触发相机，"
                  f"其余相机按曝光时刻等待最近邻配对，每帧只消费一次")
        return chosen

    def _pick_nearest(self, t_ref_ns: int) -> dict:
        """在保留的历史里挑离参考时刻最近的一拍。

        额外约束：状态时刻不允许倒退（`t_state_mono_ns` 必须单调不减），
        否则下游按时间轴做差分/插值会炸。正常情况下参考时刻单调增，
        最近拍自然单调，这个约束不会生效。
        """
        hist = self._hist
        cands = [
            s for s in hist
            if self._last_state_ns is None or s.get("t_state_mono_ns", s["t_mono_ns"]) >= self._last_state_ns
        ] or hist
        return min(cands, key=lambda s: abs(s.get("t_state_mono_ns", s["t_mono_ns"]) - t_ref_ns))

    def _commit(self, state: dict, frames: dict, t_sample_ns: int | None) -> bool:
        """真正落一行：状态取自 `state`，图像列取自 `frames`。"""
        if not self.recording:
            return False
        t_state = int(state.get("t_state_mono_ns", state["t_mono_ns"]))
        t_samp = int(t_sample_ns) if t_sample_ns else t_state
        if self._prev_sample_ns is not None:
            self._sync_stat["max_row_gap_ns"] = max(
                self._sync_stat.get("max_row_gap_ns", 0), t_samp-self._prev_sample_ns)
        if self._prev_sample_ns is None:
            # 首行没有"上一行的采样时刻"可用，退回控制拍实测 dt
            dt = float(state["dt_ctrl"])
        else:
            dt = (t_samp - self._prev_sample_ns) / 1e9
        obs, action, flags, target = state["obs"], state["action"], state["flags"], state["target"]
        cmd = state["cmd"]
        if getattr(self, "_timeline", None) is not None:
            self._timeline.pair(state, frames)

        w = self._w
        w["t_mono_ns"].append(t_samp)
        if not self.structured_state:
            w["t_state_ns"].append(t_state)
            w["t_record_ns"].append(int(state["t_mono_ns"]))
            w["state_read_start_ns"].append(int(state.get("state_read_start_ns", 0)))
            w["state_time_source"].append(state.get("state_time_source", "record_snapshot"))
            w["dt"].append(dt)
        if self.structured_state:
            from .recording_layout import state_values
            values = state_values(state)
            paths = {
                'obs_qpos':'obs/joints/qpos', 'obs_qvel':'obs/joints/qvel',
                'obs_qtau':'obs/joints/qtau', 'obs_eef':'obs/eef',
                'act_qpos':'action/joints/qpos', 'act_eef':'action/eef',
            }
            for key, path in paths.items():
                w[key].append(values[path])
        else:
            w["obs_qpos"].append(np.asarray(obs.get("qpos", np.full(7, np.nan)), np.float32))
            w["obs_qvel"].append(np.asarray(obs.get("qvel", np.full(7, np.nan)), np.float32))
            w["obs_qtau"].append(np.asarray(obs.get("qtau", np.full(7, np.nan)), np.float32))
            w["obs_ee_pos"].append(np.asarray(obs.get("ee_pos", np.full(3, np.nan)), np.float32))
            w["obs_ee_quat"].append(np.asarray(obs.get("ee_quat", np.array([1.0, 0, 0, 0])), np.float32))
            w["obs_gripper"].append(np.asarray(obs.get("gripper", [np.nan]), np.float32))
            w["obs_gripper_rad"].append(np.asarray(obs.get("gripper_motor_rad", [np.nan]), np.float32))
            w["obs_gripper_vel"].append(np.asarray(obs.get("gripper_motor_vel", [np.nan]), np.float32))
            w["obs_gripper_tau"].append(np.asarray(obs.get("gripper_motor_tau", [np.nan]), np.float32))
            w["act_qpos"].append(np.asarray(action.get("qpos", np.full(7, np.nan)), np.float32))
            w["act_gripper"].append(np.asarray(action.get("gripper", [np.nan]), np.float32))
            w["act_gripper_rad"].append(np.asarray(action.get("gripper_motor_rad", [np.nan]), np.float32))
            w["act_ee_pos"].append(np.asarray(action.get("ee_pos", np.full(3, np.nan)), np.float32))
            w["act_ee_quat"].append(
                np.asarray(action.get("ee_quat", np.array([1.0, 0, 0, 0])), np.float32)
            )
            if self.save_runtime_flags:
                w["f_clutch"].append(np.uint8(bool(flags.get("clutch_active", False))))
                w["f_frozen"].append(np.uint8(bool(flags.get("frozen", False))))
                w["f_returning"].append(np.uint8(bool(flags.get("returning", False))))
                w["f_slip"].append(np.uint8(bool(flags.get("slip", False))))
            w["tg_pos"].append(np.asarray(target.get("ee_pos", np.full(3, np.nan)), np.float32))
            w["tg_quat"].append(np.asarray(target.get("ee_quat", np.array([1.0, 0, 0, 0])), np.float32))
            w["tg_valid"].append(np.uint8(bool(target.get("valid", False))))
            w["cd_qpos"].append(np.asarray(cmd.get("qpos", np.full(7, np.nan)), np.float32))
            w["cd_tau"].append(np.asarray(cmd.get("tau_ff", np.zeros(6)), np.float32))
            w["cd_vel"].append(np.asarray(cmd.get("vel_ff", np.zeros(6)), np.float32))
            if self._delivery_w:
                from .mit_delivery import delivery_values
                for name,value in delivery_values(cmd).items():self._delivery_w[name].append(value)
            if self._feedback_w:
                from .feedback_record import feedback_values
                for name,value in feedback_values(obs.get('feedback_acquisition')).items():self._feedback_w[name].append(value)

        for cam, frame in frames.items():
            cw = self._frame_writers.get(cam)
            # 这一帧的曝光时刻：优先相机时间戳，没有才退回 host_rx − 常数
            cap_ns, cap_kind = self._image_time_ns(frame)
            if self.structured_state:
                if cw is None:
                    raise ValueError(f'Unconfigured camera {cam}; no image field was allocated')
                cw['jpeg'].append(np.frombuffer(frame.get('jpeg') or b'',dtype=np.uint8))
                self._stat_camera(cam,frame,cap_ns,cap_kind)
                continue
            if cw is None:
                grp = self._f.create_group(f"obs/frames/{cam}")
                cw = {
                    "jpeg": _ArrayWriter(grp, "jpeg", (), np.uint8, vlen=True),
                    "t": _ArrayWriter(grp, "t_stamp_ms", (), np.float64),
                    "host": _ArrayWriter(grp, "host_rx_mono_ns", (), np.int64),
                    "capture": _ArrayWriter(grp, "t_capture_mono_ns", (), np.int64),
                    "src": _ArrayWriter(grp, "image_time_source", (), str, vlen=True),
                    "domain": _ArrayWriter(grp, "timestamp_domain", (), str, vlen=True),
                    "fno": _ArrayWriter(grp, "frame_number", (), np.int64),
                    "exp": _ArrayWriter(grp, "exposure", (), np.int32),
                    "gain": _ArrayWriter(grp, "gain", (), np.int32),
                }
                self._frame_writers[cam] = cw
            payload = frame.get("jpeg")
            cw["jpeg"].append(np.frombuffer(payload, dtype=np.uint8) if payload else np.zeros(0, np.uint8))
            cw["t"].append(float(frame.get("t_stamp_ms", 0.0)))
            cw["host"].append(int(frame.get("host_rx_mono_ns", 0)))
            # 曝光时刻（下游直接拿这一列和 t_mono_ns 配对；它和 t_mono_ns 同值）
            cw["capture"].append(int(cap_ns))
            cw["src"].append(str(cap_kind))
            cw["domain"].append(str(frame.get("timestamp_domain", "unknown")))
            cw["fno"].append(int(frame.get("frame_number", -1)))
            cw["exp"].append(int(frame.get("actual_exposure", -1)))
            cw["gain"].append(int(frame.get("actual_gain", -1)))
            self._stat_camera(cam, frame, cap_ns, cap_kind)

        self._last_state_ns = t_state
        if self._first_sample_ns is None:
            self._first_sample_ns = t_samp
        self._prev_sample_ns = t_samp
        self._n += 1
        if self._n % self._flush_every == 0:
            self._f.flush()
        return True

    def _stat_camera(self, cam: str, frame: dict, cap_ns: int = 0, cap_kind: str = "") -> None:
        """逐相机统计**实测**节拍：真实 fps、唯一帧、帧号跳变（漏了多少帧）。

        为什么要记：`camera_info` 里的 fps 是**向相机请求的值**，不是它跑出来的值。
        相机真实帧率会被线程争用挤得波动，写请求值当实测值用会误导后面所有分析。

        另外记「到达 − 曝光」的**实测**延迟：这就是以前写死的 55 ms。
        现在它是个观测量，漂了多少一眼可见，而不是一个假设。
        """
        st = self._cam_stat.get(cam)
        if st is None:
            st = self._cam_stat[cam] = {
                "rows": 0, "uniq": 0, "gaps": 0, "missing": 0,
                "host_first": 0, "host_last": 0, "fno_first": -1, "fno_last": -1,
                "delay_n": 0, "delay_sum": 0.0, "delay_sqsum": 0.0,
                "delay_first": 0.0, "delay_last": 0.0,
                "src": {},
            }
        st["rows"] += 1
        st["src"][cap_kind or "none"] = st["src"].get(cap_kind or "none", 0) + 1
        host = int(frame.get("host_rx_mono_ns") or 0)
        if host:
            if not st["host_first"]:
                st["host_first"] = host
            st["host_last"] = host
            if cap_ns > 0:
                d_ms = (host - cap_ns) / 1e6
                st["delay_n"] += 1
                st["delay_sum"] += d_ms
                st["delay_sqsum"] += d_ms * d_ms
                if st["delay_first"] == 0.0:
                    st["delay_first"] = d_ms
                st["delay_last"] = d_ms
        fno = _fno(frame)
        if fno < 0:
            return
        if st["fno_first"] < 0:
            st["fno_first"] = fno
        elif fno != st["fno_last"]:
            d = fno - st["fno_last"]
            if d > 1:  # 相机自己丢帧，或者我们没来得及采（>50 fps 时）
                st["gaps"] += 1
                st["missing"] += d - 1
        if fno != st["fno_last"]:
            st["uniq"] += 1
        st["fno_last"] = fno

    def _camera_stats(self) -> dict:
        """把逐相机统计换算成"实测帧率"等可直接读的数（写进 episode attrs）。"""
        requested = {}
        for c in (self._meta.get("cameras") and json.loads(self._meta["cameras"])) or []:
            if c.get("serial"):
                requested[c["serial"]] = float(c.get("fps", 0.0))
        out = {}
        for cam, st in self._cam_stat.items():
            span_s = (st["host_last"] - st["host_first"]) / 1e9 if st["host_last"] > st["host_first"] else 0.0
            n = st["delay_n"]
            mean = st["delay_sum"] / n if n else 0.0
            var = max(st["delay_sqsum"] / n - mean * mean, 0.0) if n else 0.0
            out[cam] = {
                "rows": st["rows"],
                # 用**唯一帧号**算 fps：同一帧被多行引用时不该虚高
                "unique_frames": st["uniq"],
                "fps": float((st["uniq"] - 1) / span_s) if span_s > 0 and st["uniq"] > 1 else 0.0,
                "gaps": st["gaps"],
                "missing": st["missing"],
                "first_frame_number": st["fno_first"],
                "last_frame_number": st["fno_last"],
                "span_s": span_s,
                "requested_fps": requested.get(cam, 0.0),
                "is_trigger": cam == self._trigger_camera,
                # ★ 曝光时刻的来源（哪条路）；两种混用会在这里看到多个 key
                "image_time_source": st["src"],
                # ★ 「到达帧 − 曝光时刻」的实测延迟（= 以前写死的 55 ms）
                "transport_delay_ms_mean": mean,
                "transport_delay_ms_std": var ** 0.5,
                "transport_delay_ms_first": st["delay_first"],
                "transport_delay_ms_last": st["delay_last"],
            }
        return out

    def end_episode(self, success: bool = False, aborted: bool = False, extra_attrs=None,
                    end_mono_ns: int | None = None) -> None:
        if not self.recording:
            return
        requested_save = bool(success) and not aborted
        end_ns = int(end_mono_ns) if end_mono_ns is not None else time.monotonic_ns()
        if self._wrist_driven and self._hist:
            self._add_wrist({**self._hist[-1], 'frames': {}, 't_mono_ns': end_ns},
                            flush=True, end_ns=end_ns)
        elif self._recent_frames and self._hist:
            self._add_paired({**self._hist[-1], "frames": {}}, flush=True)
        g = self._f
        for w in self._w.values():
            w.finalize()
        for cw in self._frame_writers.values():
            for w in cw.values():
                w.finalize()

        duration = (end_ns - self._t0_ns) / 1e9
        self._write_attrs(g, {"n_frames": self._n, "end_mono_ns": end_ns,
                              "duration_s": duration, "success": bool(success),
                              "aborted": bool(aborted)})
        # ★ 采样节拍指纹：这份数据是"按相机新帧"还是"按控制拍"存的，
        #   以及相机**实测**跑了多少 fps（请求值不等于实测值）。
        stats = self._camera_stats()
        trig = stats.get(self._trigger_camera or "", {})
        trig_src = trig.get("image_time_source") or {}
        self._write_attrs(g, {"sample_source": "camera" if self._camera_expected else "control",
                              "camera_trigger": self._trigger_camera or ""})
        # ★ 这一集的曝光时刻是从哪条路来的（camera_stamp / host_rx_minus_latency）
        sample_time_source = max(trig_src, key=trig_src.get) if trig_src else "none"
        self._write_attrs(g, {"sample_time_source": sample_time_source,
                              "camera_stats": json.dumps(stats, ensure_ascii=False)})
        # ★ 多相机同步统计：配对率、两路时间差的均值/标准差/最大值
        sync = self._sync_summary()
        if self._wrist_driven:
            stream = self._wrist_queue.summary()
            sync.update(paired_rows=self._n, received_frames=stream['received_frames'],
                        pair_rate=self._n/max(1,stream['received_frames'][self._camera_trigger]))
        # Report B-start to B-save coverage, not just FPS inside surviving runs.
        wall_s = (end_ns-self._t0_ns)/1e9
        coverage = {
            "record_duration_s": wall_s,
            "retained_rows_per_wall_second": self._n/wall_s if wall_s > 0 else 0.,
            "first_frame_delay_s": max(0., (self._first_sample_ns-self._t0_ns)/1e9)
                if self._first_sample_ns is not None else None,
            "last_frame_to_end_s": max(0., (end_ns-self._prev_sample_ns)/1e9)
                if self._prev_sample_ns is not None else None,
            "max_row_gap_ms": self._sync_stat.get("max_row_gap_ns", 0)/1e6,
            "trigger_pair_rate": sync["pair_rate"],
        }
        quality = None
        if self._wrist_driven:
            stream = self._wrist_queue.summary()
            reasons = list(stream['faults'])
            if not self._n: reasons.append('no_wrist_rows')
            quality = dict(complete=not reasons, reasons=reasons, rows=self._n,
                           coverage=coverage, sampling=stream)
            if reasons:
                success = False
                print(f'[录制] ❌ 缺少有效图像/状态，保留.tmp：{reasons}')
        elif self._capture_quality_enabled:
            from .camera_pairing import episode_quality
            requested = [float(c.get('fps', 0)) for c in json.loads(self._meta['cameras'])]
            quality = episode_quality(coverage, sync, self._n, min(requested, default=0.))
            if not quality['complete']:
                success = False
                print(f"[录制] ❌ 采集不完整，保留 .tmp，不发布 .h5：{quality['reasons']}")
        self._write_attrs(g, {"capture_coverage": json.dumps(coverage, ensure_ascii=False),
                              "pairing_policy": "nearest_actual_exposure_once_bounded",
                              "state_pair_reference": "nearest_real_snapshot_to_exposure_midpoint_no_interpolation"})
        if sync["paired_rows"] or sync["unpaired_frames"]:
            self._write_attrs(g, {"sync_stats": json.dumps(sync, ensure_ascii=False)})
        span_s = (
            (self._prev_sample_ns - self._first_sample_ns) / 1e9
            if self._first_sample_ns is not None and self._prev_sample_ns is not None
            else 0.0
        )
        self._write_attrs(g, {"sample_rate_hz": float((self._n - 1) / span_s) if span_s > 0 and self._n > 1 else 0.0})
        self._write_attrs(g, extra_attrs or {})
        n = self._n
        path = self.current_path
        raw_summary = None
        if self._timeline is not None:
            raw_summary = self._timeline.finalize()
            print(f"[录制] 全局时间线：{raw_summary}")
        self._timeline = None
        commit = bool(success) and not aborted
        self.last_result = dict(episode_index=self.episode_index, success=commit,
                                quality=quality, path=str(Path(path).with_suffix('.h5')) if commit else path)
        if self._pair_audit is not None:
            self._pair_audit.finish(dict(self.last_result, requested_save=requested_save,
                                         end_mono_ns=end_ns))
            self._pair_audit = None
        self._write_attrs(g, {"saved": commit})
        g.flush()
        g.close()
        self._f = None
        if commit:
            final_path = Path(path).with_suffix(".h5")
            # Publish only a fully closed file, without replacing existing data.
            # Both names are in the same directory/filesystem.
            os.link(path, final_path)
            os.unlink(path)
            path = str(final_path)
        print(
            f"[录制] {Path(path).name} 结束：{n} 帧 / "
            f"{duration:.1f}s / success={bool(success)} / aborted={bool(aborted)}"
        )
        if self._camera_expected:
            print(f"[录制]   保存覆盖：{coverage['retained_rows_per_wall_second']:.1f} 行/s，"
                  f"起始缺口={coverage['first_frame_delay_s']} s，"
                  f"结束缺口={coverage['last_frame_to_end_s']} s")
        for cam, st in stats.items():
            line = f"[录制]   {cam}：实测 {st['fps']:.1f} fps"
            if st.get("requested_fps"):
                line += f"（请求 {st['requested_fps']:.0f}）"
            line += f"  唯一帧 {st['unique_frames']}  帧号跳变 {st['gaps']} 处"
            if st["missing"]:
                line += f"（漏 {st['missing']} 帧）"
            print(line)
            src = st.get("image_time_source") or {}
            if src:
                print("[录制]     曝光时刻来源: " + ", ".join(
                    f"{k}×{v}" for k, v in sorted(src.items(), key=lambda kv: -kv[1])))
            if st.get("transport_delay_ms_mean"):
                print(f"[录制]     实测「到达−曝光」延迟: "
                      f"{st['transport_delay_ms_mean']:.1f} ± {st['transport_delay_ms_std']:.1f} ms"
                      f"（首 {st['transport_delay_ms_first']:.1f} / 末 "
                      f"{st['transport_delay_ms_last']:.1f}）")
        if self._wrist_driven:
            print(f"[录制]   腕部驱动：{self._n} 行，base复用 {stream['base_reused_rows']} 行；"
                  f"最大相机时间差 {stream['max_camera_offset_ms']:.2f} ms（仅诊断，无曝光差门槛）")
        elif sync["paired_rows"] or sync["unpaired_frames"]:
            unpaired_policy = "未配对不保存" if self.structured_state else "原始帧仍保留"
            print(f"[录制]   派生配对：{sync['paired_rows']} 行，"
                  f"未配对 {sync['unpaired_frames']} 帧（{unpaired_policy}；配对率 {sync['pair_rate'] * 100:.1f}%），"
                  f"两路时间差 {sync['offset_ms_mean']:.2f} ± {sync['offset_ms_std']:.2f} ms"
                  f"（最大 {sync['offset_ms_max']:.2f}，容差 ±{sync['pair_tol_ms']:.1f} ms）")
            if sync["offset_ms_max"] > 20.0:
                print(f"[录制]   ⚠️ 两路时间差最大 {sync['offset_ms_max']:.1f} ms —— 超过半个帧周期，"
                      "可能是某路卡顿或配对边界问题，查 camera_stats")
            if sync["pair_rate"] < 0.9:
                print(f"[录制]   ⚠️ 配对率只有 {sync['pair_rate'] * 100:.0f}% —— 两路相位可能反相，"
                      "或某路在丢帧，查 camera_stats")
        if self._trigger_camera and sample_time_source == "host_rx_minus_latency":
            print("[录制]   ⚠️ 这一集用的是 host_rx−常数 回退基准（相机时间戳不可用），"
                  f"精度约 ±20 ms——别和 camera_stamp 的集混着训")
        if self._trigger_camera is None:
            if self._camera_expected:
                if raw_summary is None:
                    print("[录制]   未生成配对记录；未保存原始流")
                else:
                    print(f"[录制]   无派生触发帧；原始相机帧数={raw_summary['camera_frames']}，"
                          "请按 streams/timeline 检查采集情况")
            else:
                print("[录制]   本会话没有相机：按控制拍存、无图像（仅用于状态调试）")
        self._f = None
        self._w = {}
        self._frame_writers = {}
        self._trigger_camera = None
        self._last_key = {}
        self._cam_stat = {}
        self._time_source = {}
        self._src_mixed_warned = False
        self._hist = []
        self._hist_max = None
        self._last_state_ns = None
        self._prev_sample_ns = None
        self._first_sample_ns = None
        self._epoch_warned = False
        self._stall_warned = False
        self.current_path = None
        self.episode_index += 1

    def discard_episode(self) -> None:
        """丢弃当前 episode：关闭文件并删除。"""
        if not self.recording:
            return
        path = self.current_path
        if self._pair_audit is not None:
            self._pair_audit.finish(dict(discarded=True, episode_index=self.episode_index))
            self._pair_audit = None
        self._f.close()
        self._timeline = None
        self._f = None
        self._w = {}
        self._frame_writers = {}
        self._trigger_camera = None
        self._last_key = {}
        self._cam_stat = {}
        self._time_source = {}
        self._src_mixed_warned = False
        self._hist = []
        self._hist_max = None
        self._last_state_ns = None
        self._prev_sample_ns = None
        self._first_sample_ns = None
        self._epoch_warned = False
        self._stall_warned = False
        self.current_path = None
        try:
            os.remove(path)
        except OSError:
            pass
        self.episode_index += 1  # 序号继续前进，避免与已删文件名冲突
        print(f"[录制] 已丢弃 {Path(path).name}")

    def close(self) -> None:
        if self.recording:
            self.end_episode(success=False, aborted=True)
        n = len(list(self.out_dir.glob("*.h5")))
        pending = len(list(self.out_dir.glob("ep_*.tmp")))
        print(f"[录制] 会话目录 {self.out_dir}（已保存 {n} 个 .h5，未确认 {pending} 个 .tmp）")


def make_session_dir(root: str, prefix: str = "session") -> str:
    """返回本次会话的子目录路径（EpisodeRecorder 也会自己建，这里供外部预览用）。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(root, f"{prefix}_{stamp}")


class RecordingMixin:
    """给控制器加 HDF5 采集。必须在**控制拍**调用 `_recording_tick()`。

    按键：
      B                开始 / 结束（记为成功）
      右摇杆按下       结束并记为失败
      Y                丢弃当前 episode

    为什么用这些按键标记而不是事后切分：离合器松开段、A 键回零段都不是示范，
    在线标记是零成本的；事后用启发式切分一定会切错。
    """

    def _init_recording(
        self,
        *,
        enabled: bool,
        record_dir: str,
        task_text: str,
        robot: str,
        urdf_path: str,
        control_rate_hz: float,
        camera_info=None,
        simulated: bool = False,
        shaper_info=None,
        controller_info=None,
        camera_trigger: str | None = None,
        camera_expected: bool = False,
        notes: str = "",
        ee_frame: str | None = None,
        asynchronous: bool = False,
    ) -> None:
        self.recorder: EpisodeRecorder | None = None
        self._rec_enabled = bool(enabled)
        self._rec_task_text = str(task_text)
        self._prev_b_button = False
        self._prev_rclick = False
        self._prev_y_button = False
        self._img_checked = False
        self._camera_pair_health = None
        if enabled and not simulated and camera_expected and len(camera_info or [])>1:
            from .wrist_recording import CameraStreamHealth
            from .image_layout import camera_names
            camera_trigger = next(s for s,role in camera_names(camera_info).items() if role=='wrist_camera')
            self._camera_pair_health = CameraStreamHealth([c['serial'] for c in camera_info])

        if not enabled:
            return
        recorder_class = EpisodeRecorder
        if asynchronous:
            from .async_recorder import AsyncEpisodeRecorder
            recorder_class = AsyncEpisodeRecorder
        self.recorder = recorder_class(
            record_dir,
            robot=robot,
            urdf_path=urdf_path,
            ee_frame=ee_frame,
            control_rate_hz=control_rate_hz,
            camera_info=camera_info,
            simulated=simulated,
            shaper_info=shaper_info,
            controller_info=controller_info,
            camera_trigger=camera_trigger,
            camera_expected=camera_expected,
            notes=notes,
        )
        print(
            f"[录制] 会话目录：{self.recorder.out_dir}（录制中 .tmp，确认保存后 .h5）\n"
            "[录制] 真机精简格式以wrist新帧生成记录；base和完整状态选最近邻，允许base复用\n"
            f"[录制] 任务文本：{self._rec_task_text!r}\n"
            f"[录制] 采样节拍：相机新帧驱动（触发相机 {camera_trigger or '自动'}）——"
            "每张wrist图像一行；真实wrist时间戳，无曝光差门槛、不插值\n"
            "        B          = 开始临时录制 / 确认保存为 .h5\n"
            "        右摇杆按下 = 结束并记为失败（保留 .tmp）\n"
            "        Y          = 丢弃当前 episode"
        )

    def _live_controller_json(self) -> str:
        """把**当前此刻**的控制器状态序列化成 JSON（每个 episode 开始时抓一次）。

        为什么需要：`EpisodeRecorder._meta["controller"]` 是会话开始时固定的，
        热调参不会更新它；一旦会话中途改过参数，整场数据的元数据就全是错的。
        这个方法在每集开始时读一次"活"的状态，写进该集自己的 attrs。
        """
        jc = getattr(self, "joint_controller", None)
        if jc is None:
            return "{}"
        try:
            shaper = getattr(jc, "shaper", None)

            def _vec(name):
                v = getattr(jc, name, None)
                return None if v is None else np.asarray(v, dtype=np.float64).ravel().tolist()

            def _shaper_vec(name):
                v = getattr(shaper, name, None) if shaper is not None else None
                return None if v is None else np.asarray(v, dtype=np.float64).ravel().tolist()

            # ---- 夹爪参数（2026-11-04）----
            # 夹爪现在有独立的 kp/vmax/TMAX、接触阈值和"接触后力矩模式"。
            # 不逐集记录的话，事后无法判断某批数据是用哪套夹持力采的。
            from . import config as _cfg

            gc = getattr(self, "gripper_controller", None)
            gsh = getattr(gc, "shaper", None) if gc is not None else None

            def _gvec(name):
                v = getattr(gc, name, None) if gc is not None else None
                return None if v is None else np.asarray(v, dtype=np.float64).ravel().tolist()

            def _gshaper(name):
                v = getattr(gsh, name, None) if gsh is not None else None
                return None if v is None else np.asarray(v, dtype=np.float64).ravel().tolist()

            def _g_meas(name):
                v = getattr(self, name, None)
                if v is None:
                    return None
                a = np.asarray(v, dtype=np.float64).ravel()
                return float(a[0]) if a.size else None

            gripper_info = {
                "mode": "mit",
                "in_loop": bool(getattr(self, "enable_gripper", False)),
                "motor_enabled": bool(getattr(self, "engage_gripper_motor", False)),
                "kp": _gvec("kp"), "kd": _gvec("kd"), "ki": _gvec("ki"),
                "vmax": _gshaper("vmax"), "amax": _gshaper("amax"),
                "jmax": _gshaper("jmax"), "omega": _gshaper("omega"),
                "tmax_nm": float(getattr(_cfg, "GRIPPER_TMAX", float("nan"))),
                "open_rad": float(getattr(_cfg, "GRIPPER_OPEN_RAD", float("nan"))),
                "command_min_rad": float(getattr(_cfg, "GRIPPER_COMMAND_MIN_RAD", float("nan"))),
                "open_guard_rad": float(getattr(_cfg, "GRIPPER_OPEN_GUARD_RAD", 0.0)),
                "friction_comp": bool(getattr(getattr(self, "gripper_controller", None), "friction_comp", False)),
                "closed_rad": float(getattr(_cfg, "GRIPPER_CLOSED_RAD", float("nan"))),
                "max_clamp_nm": float(getattr(_cfg, "GRIPPER_MAX_CLAMP_TORQUE", float("nan"))),
                "contact_tau_nm": float(getattr(_cfg, "GRIPPER_CONTACT_TAU", float("nan"))),
                "contact_debounce_s": float(getattr(_cfg, "GRIPPER_CONTACT_DEBOUNCE_S", float("nan"))),
                "contact_torque_nm": float(getattr(_cfg, "GRIPPER_CONTACT_TORQUE", float("nan"))),
                "contact_kd": float(getattr(_cfg, "GRIPPER_CONTACT_KD", float("nan"))),
                "contact_only_closing": True,
                "contact_latched": bool(getattr(self, "_gripper_contact", False)),
                "measured_rad": _g_meas("_gripper_meas"),
                "measured_tau_nm": _g_meas("_gripper_torq"),
            }

            info = {
                "mode": getattr(self, "robot_control_mode", "?"),
                "use_shaper": bool(getattr(jc, "use_shaper", False)),
                "smooth_velocity_limit": bool(getattr(jc, "smooth_velocity_limit", False)),
                "kp": np.asarray(jc.kp).tolist(),
                "kd": np.asarray(jc.kd).tolist(),
                "ki": np.asarray(jc.ki).tolist(),
                "integral_deadband_rad": float(getattr(jc, "integral_deadband", float("nan"))),
                "integral": _vec("integ"),
                "hold_transfer": bool(getattr(jc, "enable_hold_transfer", False)),
                "hold_resume_policy": "lock_joint_reference_until_xr_motion_v3",
                "xr_reference_source": "measured_fk",
                "xr_motion_threshold_m": 0.002,
                "xr_motion_threshold_rad": float(np.radians(1.0)),
                "hold_bias_nm": _vec("hold_bias"),
                "hold_bias_saturated": bool(getattr(jc, "hold_bias_saturated", False)),
                "hold_release_rate_nm_s": float(getattr(jc, "hold_release_rate", 0.0)),
                "tau_max": _vec("tau_max"),
                "rest_gate": bool(getattr(jc, "rest_gate_enable", False)),
                "friction_comp": bool(getattr(jc, "friction_comp", False)),
                "friction_fc": _vec("friction_fc"),
                "friction_ke": float(getattr(jc, "friction_ke", float("nan"))),
                "friction_kv": float(getattr(jc, "friction_kv", float("nan"))),
                "friction_rate": float(getattr(jc, "friction_rate", float("nan"))),
                "dynamic_friction_rate_nm_s": getattr(jc, "dynamic_friction_rate", None),
                # 重力前馈：下一步要开它，必须逐集记录倍率，否则事后分不清开没开。
                "gravity_ff_scale": float(getattr(jc, "gravity_ff_scale", 0.0)),
                "gravity_ff_mask": _vec("gravity_ff_mask"),
                "shaper_vmax": _shaper_vec("vmax"),
                "shaper_amax": _shaper_vec("amax"),
                "shaper_jmax": _shaper_vec("jmax"),
                "shaper_omega": _shaper_vec("omega"),
                "control_rate_hz": float(getattr(self, "control_rate_hz", float("nan"))),
                "gripper": gripper_info,
            }
            return json.dumps(info, ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": f"{type(e).__name__}: {e}"})

    # ------------------------------------------------------------------ 按键
    def _apply_record_buttons(self) -> None:
        if self.recorder is None:
            return
        # 优先用 IK 线程发布的快照（真机走这条）。控制线程**不要**直接调 SDK：
        # 两线程并发调用会把进程内的 XR 客户端搞坏（2026-10-06 踩到，见 hardware_controller
        # 里 _XrLockProxy 的说明）。仿真控制器没有快照，就退回直接读。
        snap = getattr(self, "_xr_buttons", None)
        if snap is not None:
            b = bool(snap.get("B", False))
            rc = bool(snap.get("right_axis_click", False))
            y = bool(snap.get("Y", False))
        else:
            b = self.xr_client.get_button_state_by_name("B")
            rc = self.xr_client.get_button_state_by_name("right_axis_click")
            y = self.xr_client.get_button_state_by_name("Y")

        if b and not self._prev_b_button:
            if self.recorder.recording:
                self.recorder.end_episode(success=True)
            else:
                readiness = getattr(self, "_recording_ready", None)
                if readiness is not None and not readiness():
                    health = getattr(self, '_camera_pair_health', None)
                    detail = health.status(time.monotonic_ns()) if health is not None else '相机未持续出帧'
                    print(f"[录制] ❌ 相机未持续出帧，本次 B 不开始录制：{detail}；机械臂控制继续")
                    self._prev_b_button, self._prev_rclick, self._prev_y_button = b, rc, y
                    return
                # arm_vlim 可能是 None（= 不覆盖电机 vlim、用官方 yaml 值，
                # 见 config.DEFAULT_VLIM）。**不能直接 float()**：None 会抛
                # TypeError，把控制线程整个搞死 —— 2026-10-06 真机按 B 开始录制时
                # 就是这么炸的（自测没覆盖到，因为 Dummy 里根本没有 arm_vlim 这个属性，
                # getattr 走到了默认值 NaN，恰好不崩）。记 NaN 表示"没覆盖"，
                # 实际生效的形状速度上限在 shaper 元数据里。
                vlim_attr = getattr(self, "arm_vlim", None)
                self.recorder.start_episode(
                    self._rec_task_text,
                    extra_attrs={
                        "shaper_enabled": bool(getattr(self, "shaping_enabled", False)),
                        "vlim": float("nan") if vlim_attr is None else float(vlim_attr),
                        # ★ 2026-10-08：逐 episode 记录**当时的**控制器状态。
                        #   原来只有会话开始时的 `controller` 指纹，热调参后不更新 ——
                        #   实测出现过"一集里改了十几次参数、元数据却全标 ki=10"的情况，
                        #   导致那批数据无法按参数分组、只能作废。
                        #   有了这一列，热切参数的 A/B 才能事后严格分组。
                        "controller_live": self._live_controller_json(),
                    },
                )
        if rc and not self._prev_rclick and self.recorder.recording:
            self.recorder.end_episode(success=False)
        if y and not self._prev_y_button and self.recorder.recording:
            self.recorder.discard_episode()

        self._prev_b_button, self._prev_rclick, self._prev_y_button = b, rc, y

    # ------------------------------------------------------------------ 写样本
    def _recording_tick(self, *, obs: dict, action: dict, flags: dict, target: dict,
                        cmd: dict | None = None, frames=None,
                        t_state_mono_ns: int | None = None,
                        t_state_read_start_mono_ns: int | None = None,
                        feedback_sequence: int | None = None) -> None:
        if self.recorder is None:
            return
        submit_started_ns = time.monotonic_ns()
        self._last_record_submit_ms = 0.0
        health = getattr(self, '_camera_pair_health', None)
        if health is not None:
            health.update(frames or {}, submit_started_ns)
        self._apply_record_buttons()
        if not self.recorder.recording:
            self._img_checked = False
            return

        # 第一帧就核对图像是否真的采到了。读错键名/相机没开会静默存空字节，
        # 录完才发现就白采了整场。
        if not self._img_checked:
            self._img_checked = True
            if not frames:
                print("[录制] ⚠️ 没有相机数据——这个数据集将**没有任何图像**！"
                      "检查是否漏了 --enable-camera")
            else:
                sizes = {k: len(v.get("jpeg") or b"") for k, v in frames.items()}
                if all(s == 0 for s in sizes.values()):
                    print(f"[录制] ⚠️ 相机帧是空的 {sizes} —— 图像没采到，先停下排查，别继续录")
                else:
                    print(f"[录制] 相机 OK: " + ", ".join(f"{k}={s/1024:.1f}KB" for k, s in sizes.items()))
        # 注意：不能写成 getattr(self, "_last_control_dt", <带副作用/会抛异常的默认值>)——
        # Python 会**先求值默认值**再调用 getattr，哪怕属性存在也会执行。
        dt = getattr(self, "_last_control_dt", None)
        if dt is None:
            nominal = float(self.recorder._meta.get("control_rate_hz", 50.0))
            dt = 1.0 / max(nominal, 1e-6)
        dt = float(dt)
        self.recorder.add(
            t_mono_ns=time.monotonic_ns(),
            dt=dt,
            obs=obs,
            action=action,
            flags=flags,
            target=target,
            cmd=cmd or {},
            frames=frames,
            t_state_mono_ns=t_state_mono_ns,
            t_state_read_start_mono_ns=t_state_read_start_mono_ns,
            feedback_sequence=feedback_sequence,
        )
        self._last_record_submit_ms = (time.monotonic_ns()-submit_started_ns)/1e6

    def _close_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
