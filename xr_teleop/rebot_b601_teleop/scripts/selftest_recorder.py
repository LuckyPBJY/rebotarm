#!/usr/bin/env python3
"""用合成数据自测 HDF5 采集器与体检脚本（不需要手柄/真机）。

合成数据刻意贴近真实：
  - 控制 50 Hz，相机 30 Hz（5:3，同一帧会被连续两拍看到）
  - 控制周期带抖动
  - 有的 episode 中途松开离合器、有的走了 A 键回零

**采样节拍于 2026-10-07 改为"相机新帧驱动"**：一行 = 一张新图，所以
50 Hz 控制 / 30 Hz 相机下应该是 1200 行（每 5 拍写 3 行）而不是 2000 行，
且**重复率必须是 0**。下面 `test_frame_gate` 专门守这条语义。

断言体检脚本必须能：(a) 通过健康 episode；(b) 正确算出过滤后的可用帧数；
(c) 标记出「整段没接合离合器」的无效 episode。
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.recorder import EpisodeRecorder  # noqa: E402

CTRL_HZ = 50.0
CAM_HZ = 30.0
# 合成一个已知的相机->主机时钟关系：3 ppm 速率差 + 12 ms 固定偏移 + 0.4 ms 抖动
CAM_RATE_A = 1.0 + 3e-6
CAM_OFFSET_NS = 12_000_000


def synth(outdir: str) -> EpisodeRecorder:
    rec = EpisodeRecorder(
        outdir,
        robot="selftest",
        urdf_path=config.DEFAULT_URDF_PATH,
        control_rate_hz=CTRL_HZ,
        simulated=True,
        camera_trigger="selftest_cam",
        camera_expected=True,
    )
    rng = np.random.default_rng(0)
    t0 = 1_000_000_000_000

    cases = [
        # 帧数取大一些：时钟速率比是 ppm 级的量，跨度太短拟合不出来
        # （斜率误差 ~ σ/(√N·span)）。2000 拍 = 40 s，够用。
        (2000, lambda k: True, False),  # 全程接合 -> 2000 可用
        (2000, lambda k: k < 1000, False),  # 后半段松开 -> 1000 可用
        (2000, lambda k: True, True),  # 含 10 拍回零段 -> 2 段 / 1990 帧
        (800, lambda k: False, False),  # 完全没接合 -> 0 可用（应标为无效）
    ]

    for ep, (nticks, clutch_fn, has_return) in enumerate(cases):
        rec.start_episode(f"合成任务 {ep}")
        for k in range(nticks):
            q = float(np.sin(0.05 * k + ep) * 0.3)
            cam_idx = int(k * CAM_HZ / CTRL_HZ)
            obs = {
                "qpos": np.full(7, q),
                "qvel": np.zeros(7),
                "qtau": np.zeros(7),
                "ee_pos": np.array([0.26, 0.0, 0.19]),
                "ee_quat": np.array([1.0, 0, 0, 0]),
                "gripper": [0.5],
                "gripper_motor_rad": [-2.85],
            }
            act = {
                "qpos": np.full(7, q + 0.002),
                "gripper": [0.5],
                "gripper_motor_rad": [-2.85],
                # 让动作侧末端位姿也有限值，体检里的两级误差分解才算得出来
                "ee_pos": np.array([0.26 + 0.008 * np.sin(0.05 * k), 0.0, 0.19]),
                "ee_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            }
            rec.add(
                t_mono_ns=t0 + int(k * 1e9 / CTRL_HZ),
                dt=1.0 / CTRL_HZ + float(rng.normal(0, 0.0008)),
                obs=obs,
                action=act,
                flags={
                    "clutch_active": clutch_fn(k),
                    "frozen": False,
                    "returning": has_return and 40 <= k < 50,
                },
                target={
                    "ee_pos": np.array([0.26 + 0.01 * np.sin(0.05 * k), 0.0, 0.19]),
                    "ee_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                    "valid": bool(clutch_fn(k)),
                },
                frames={
                    "selftest_cam": {
                        "jpeg": bytes(rng.integers(0, 255, 200, dtype=np.uint8).tolist()),
                        "t_stamp_ms": (t0 / 1e6) + cam_idx * 1e3 / CAM_HZ,
                        # 主机收到帧的时刻 = A * 相机时间戳 + offset + 抖动
                        "host_rx_mono_ns": int(
                            ((t0 / 1e6) + cam_idx * 1e3 / CAM_HZ) * 1e6 * CAM_RATE_A
                            + CAM_OFFSET_NS
                            + rng.normal(0, 4e5)
                        ),
                        # ★ 相机硬件时间戳换算出来的曝光时刻（单调时钟域）。
                        #   合成里它就是真值：t0 + cam_idx/30 s —— 录制侧必须用它做基准。
                        "t_image_mono_ns": int(round(t0 + cam_idx * 1e3 / CAM_HZ * 1e6)),
                        "timestamp_domain": "system_time",
                        "frame_number": cam_idx,
                        "actual_exposure": 8500 + int(rng.normal(0, 20)),
                        "actual_gain": 60,
                    }
                },
            )
        rec.end_episode(success=True)  # Explicit save is independent of follow-button state.
    rec.close()
    return rec


def _dummy_state(k: int) -> dict:
    return dict(
        obs={"qpos": np.full(7, 0.1 * k), "qvel": np.zeros(7), "qtau": np.zeros(7),
             "ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0]),
             "gripper": [0.5], "gripper_motor_rad": [-2.85]},
        action={"qpos": np.full(7, 0.1 * k), "gripper": [0.5], "gripper_motor_rad": [-2.85],
                "ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0])},
        flags={"clutch_active": True, "frozen": False, "returning": False},
        target={"ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0]), "valid": True},
    )


def _synthetic_ref_episode(outdir, *, with_stamp: bool, transport_ms: float):
    """造一段 50 Hz 控制 / 30 Hz 相机的小 episode。

    `with_stamp=True`  -> 帧带相机硬件时间戳（新路径）
    `with_stamp=False` -> 帧只有 host_rx（回退路径）
    `transport_ms` 故意不等于 config 里的 55 ms，用来暴露回退路径的系统性偏差。
    返回 (rec, t0, {frame_number: 曝光时刻})。
    """
    from rebot_b601_teleop.recorder import EpisodeRecorder

    rec = EpisodeRecorder(outdir, robot="selftest", control_rate_hz=50.0, simulated=True,
                          camera_trigger="cam", camera_expected=True)
    rec.start_episode("基准回归")
    t0 = rec._t0_ns
    dt = 1.0 / 50.0
    lat_ns = int(round(transport_ms * 1e6))
    frames, exp_of = [], {}
    for i in range(40):
        exp = t0 + int(round(i * 1e9 / 30.0))
        exp_of[100 + i] = exp
        f = {"frame_number": 100 + i, "t_stamp_ms": 0.0,
             "host_rx_mono_ns": exp + lat_ns, "timestamp_domain": "global_time",
             "actual_exposure": -1, "actual_gain": -1, "jpeg": b"\xff" * 32}
        if with_stamp:
            f["t_image_mono_ns"] = exp
        frames.append(f)

    last_host = frames[-1]["host_rx_mono_ns"]
    k = 0
    while t0 + int(round(k * dt * 1e9)) <= last_host + int(dt * 1e9):
        t_tick = t0 + int(round(k * dt * 1e9))
        vis = [f for f in frames if f["host_rx_mono_ns"] <= t_tick]
        st = _dummy_state(k)
        rec.add(t_mono_ns=t_tick, dt=dt, obs=st["obs"], action=st["action"],
                flags=st["flags"], target=st["target"],
                frames={"cam": vis[-1]} if vis else {})
        k += 1
    rec.end_episode(success=True)
    return rec, t0, exp_of


def test_time_reference() -> tuple[bool, str]:
    """★ 对齐基准：有相机时间戳就用它，没有才回退到 host_rx−常数，且必须标明来源。

    这是 2026-10-07 取消"55 ms 常数"的核心回归：
      - 有戳：t_mono_ns 精确等于曝光时刻，来源标 camera_stamp，实测延迟如实记账
      - 无戳且真实延迟 70 ms（≠ config 的 55 ms）：回退后每行系统性偏 15 ms，
        但来源被标成 host_rx_minus_latency —— 偏差可见，不会伪装成精确值
    """
    import h5py
    import json

    out_a = tempfile.mkdtemp(prefix="tref_stamp_")
    rec_a, _, exp_a = _synthetic_ref_episode(out_a, with_stamp=True, transport_ms=70.0)
    with h5py.File(sorted(Path(rec_a.out_dir).glob("*.h5"))[0], "r") as f:
        t_a = f["t_mono_ns"][:]
        src_a = str(f.attrs["sample_time_source"])
        col_a = {x.decode() for x in f["obs/frames/cam/image_time_source"][:]}
        stats_a = json.loads(f.attrs["camera_stats"])["cam"]
    want_a = np.array(list(exp_a.values())[: len(t_a)], dtype=np.int64)
    if src_a != "camera_stamp":
        return False, f"有相机时间戳时来源应标 camera_stamp，实际 {src_a}"
    if col_a != {"camera_stamp"}:
        return False, f"逐帧来源列应为 camera_stamp，实际 {col_a}"
    if not np.array_equal(t_a, want_a):
        return False, "有戳时 t_mono_ns 没有精确等于曝光时刻"
    if abs(stats_a["transport_delay_ms_mean"] - 70.0) > 1.0:
        return False, f"实测延迟应≈70 ms（真实值），得到 {stats_a['transport_delay_ms_mean']:.1f} ms"

    out_b = tempfile.mkdtemp(prefix="tref_fb_")
    rec_b, _, exp_b = _synthetic_ref_episode(out_b, with_stamp=False, transport_ms=70.0)
    with h5py.File(sorted(Path(rec_b.out_dir).glob("*.h5"))[0], "r") as f:
        t_b = f["t_mono_ns"][:]
        src_b = str(f.attrs["sample_time_source"])
        col_b = {x.decode() for x in f["obs/frames/cam/image_time_source"][:]}
    if src_b != "host_rx_minus_latency":
        return False, f"无戳时应标 host_rx_minus_latency，实际 {src_b}"
    if col_b != {"host_rx_minus_latency"}:
        return False, f"逐帧来源列应标回退，实际 {col_b}"
    lat_ns = int(round(config.CAMERA_CAPTURE_LATENCY_S * 1e9))
    want_b = np.array(list(exp_b.values())[: len(t_b)], dtype=np.int64) + (70_000_000 - lat_ns)
    if not np.all(np.abs(t_b - want_b) <= 1):
        return False, "回退路径的时间不等于 host_rx−常数（回退逻辑不对）"
    return True, (f"有戳 {len(t_a)} 行精确对齐（来源 camera_stamp）；无戳 {len(t_b)} 行"
                  f"明确标为回退、系统性偏 {(70_000_000 - lat_ns) / 1e6:.0f} ms 但不伪装")


def test_jitter_follows_camera() -> tuple[bool, str]:
    """★ 核心语义：行数和时间戳**完全跟着相机的真实（抖动）节奏走**。

    刻意造一段抖动的到达序列（40 / 33.3 / 25 / 66.7 ms…，中间掉一帧），
    断言：(a) 行数 = 真实到的图数；(b) 每行的 t_mono_ns 精确等于那张图的
    曝光时刻；(c) dt 是真实间隔而非 1/30；(d) 掉帧在统计里体现为帧号跳变；
    (e) episode 开始前拍的图不算第一帧；(f) 状态取自离曝光时刻最近的一拍。
    """
    import h5py

    from rebot_b601_teleop.recorder import EpisodeRecorder

    out = tempfile.mkdtemp(prefix="gate_selftest_")
    rec = EpisodeRecorder(out, robot="selftest", control_rate_hz=50.0, simulated=True,
                          camera_expected=True)
    rec.start_episode("抖动节拍")
    t0 = rec._t0_ns
    dt_ctrl = 1.0 / 50.0
    lat_ns = int(round(config.CAMERA_CAPTURE_LATENCY_S * 1e9))

    # 曝光时刻（相对 episode 开始，ms）+ 帧号：-40 ms 那张是"按下 B 之前"拍的
    ivals = [40.0, 33.3, 25.0, 33.3, 33.3, 66.7, 28.0, 41.0, 30.0, 33.3, 33.3, 25.5]
    exp_ms, fnos, acc, fno = [], [], -40.0, 1000
    for iv in ivals * 4:
        exp_ms.append(acc)
        fnos.append(fno)
        fno += 2 if iv >= 66.0 else 1  # 66.7 ms 的间隔 = 中间掉了一帧
        acc += iv
    frames = [
        {
            "frame_number": fnos[i],
            "t_stamp_ms": (t0 / 1e6) + off,
            "host_rx_mono_ns": t0 + int(round(off * 1e6)) + lat_ns,  # 到达 = 曝光 + 延迟
            "timestamp_domain": "global_time",
            "actual_exposure": 8000,
            "actual_gain": 60,
            "jpeg": bytes([i % 256]) * 64,
        }
        for i, off in enumerate(exp_ms)
    ]

    def tick(k: int) -> None:
        t_tick = t0 + int(round(k * dt_ctrl * 1e9))
        # 相机线程的缓存：这一拍能看到的"最新一帧" = 到达时刻 ≤ 现在的那张
        vis = [f for f in frames if f["host_rx_mono_ns"] <= t_tick]
        rec.add(
            t_mono_ns=t_tick,
            dt=dt_ctrl,
            obs={"qpos": np.full(7, 0.1 * k), "qvel": np.zeros(7), "qtau": np.zeros(7),
                 "ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0]),
                 "gripper": [0.5], "gripper_motor_rad": [-2.85]},
            action={"qpos": np.full(7, 0.1 * k), "gripper": [0.5], "gripper_motor_rad": [-2.85],
                    "ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0])},
            flags={"clutch_active": True, "frozen": False, "returning": False},
            target={"ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0]), "valid": True},
            frames={"cam": vis[-1]} if vis else {},
        )

    last_host = max(f["host_rx_mono_ns"] for f in frames)
    for k in range(int((last_host - t0) / 1e9 / dt_ctrl) + 3):
        tick(k)
    rec.end_episode(success=True)

    path = sorted(Path(rec.out_dir).glob("*.h5"))[0]
    with h5py.File(path, "r") as f:
        t_samp = f["t_mono_ns"][:]
        t_state = f["t_state_mono_ns"][:]
        dt = f["dt"][:]
        cap = f["obs/frames/cam/t_capture_mono_ns"][:]
        fns = f["obs/frames/cam/frame_number"][:]
        stats = __import__("json").loads(f.attrs["camera_stats"])

    # episode 开始前拍的（-40 ms 那张）必须被丢掉
    keep = [i for i, off in enumerate(exp_ms) if off >= 0.0]
    want_t = np.array([t0 + int(round(exp_ms[i] * 1e6)) for i in keep], dtype=np.int64)
    want_fno = np.array([frames[i]["frame_number"] for i in keep], dtype=np.int64)
    if len(t_samp) != len(want_t):
        return False, f"行数 {len(t_samp)}，应为相机真实帧数 {len(want_t)}（不能按控制拍存）"
    if not np.array_equal(t_samp, want_t):
        bad = int(np.argmax(t_samp != want_t))
        return False, f"第 {bad} 行时间戳 {t_samp[bad]} ≠ 曝光时刻 {want_t[bad]}"
    if not np.array_equal(cap, t_samp):
        return False, "t_capture_mono_ns 与 t_mono_ns 不一致（同一张图必须是同一时刻）"
    if not np.array_equal(fns, want_fno):
        return False, "帧号序列不对（去重/落盘顺序有问题）"
    if len(np.unique(fns)) != len(fns):
        return False, "有重复帧被写了两次——节拍闸门没生效"
    want_dt = np.diff(want_t) / 1e9
    if len(dt) > 2 and not np.allclose(dt[1:], want_dt, atol=1e-9):
        return False, f"dt 不是真实相机间隔（首行除外）：{np.round(dt[1:4] * 1e3, 2)} vs {np.round(want_dt[:3] * 1e3, 2)} ms"
    want_gaps = ivals.count(66.7) * 4  # 每个 66.7 ms 间隔 = 中间掉了一帧
    if stats["cam"]["gaps"] != want_gaps:
        return False, f"掉帧统计不对：gaps={stats['cam']['gaps']}，应为 {want_gaps}"
    if stats["cam"]["missing"] < 1:
        return False, "帧号跳变没有算出漏了多少帧"
    # 状态/图像偏移：取的是离曝光最近的一拍 -> ≤ 半个控制周期（起步几拍除外）
    off_ms = np.abs(t_state - t_samp) / 1e6
    if float(np.percentile(off_ms, 90)) > 12:
        return False, f"状态离曝光时刻太远：P90 {np.percentile(off_ms, 90):.1f} ms"
    if not np.all(np.diff(t_state) >= 0):
        return False, "状态时刻倒退（t_state_mono_ns 必须单调不减）"
    return True, (f"{len(t_samp)} 行 = {len(want_t)} 张真实帧，"
                  f"dt 跟随相机抖动，漏帧 {stats['cam']['missing']} 帧，"
                  f"状态偏移 P90 {np.percentile(off_ms, 90):.1f} ms")


def test_jpeg_key() -> tuple[bool, str]:
    """回归测试：`_grab_camera_frames` 必须真的取到 JPEG 字节。

    这个 bug 极其隐蔽——压缩缓存的键名是 "jpeg"，代码里却写了
    `frames.get("color")`，字典取不到只返回 None，**不报任何错**，
    结果整场采集的图像全是空字节。只有体检时看 "JPEG 均值 0.0 KB" 才发现。
    """
    from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController

    payload = b"\xff\xd8\xff\xe0" + b"x" * 2000

    class FakeCam:
        enable_compression = True

        def get_compressed_frames(self):
            return {"camA": {
                "jpeg": payload,
                "t_stamp_ms": 1791079024710.5,
                "host_rx_mono_ns": 987654321,
                "timestamp_domain": "global_time",
                "frame_number": 42,
                "actual_exposure": -1,
                "actual_gain": -1,
            }}

    class FakeSelf:
        camera_interface = FakeCam()

    out = RebotB601DMHardwareController._grab_camera_frames(FakeSelf())
    got = out.get("camA", {}).get("jpeg")
    if got != payload:
        n = len(got) if got else 0
        return False, f"JPEG 字节没取到（拿到 {n} 字节，应为 {len(payload)}）"
    if out["camA"].get("timestamp_domain") != "global_time":
        return False, "元数据没带过来"
    return True, f"取到 {len(payload)} 字节"


def test_tick_path(outdir: str) -> tuple[bool, str]:
    """回归测试：走一遍 `RecordingMixin._recording_tick` 的完整路径。

    为什么需要这个测试：这条路径只在**真机录制**时才走到，之前的自测全走
    `EpisodeRecorder.add()`，完全没覆盖它。结果一次 rename 漏改（`f` -> `_f`）
    让真机一按开始录制就崩，白跑一次硬件。
    """
    import types

    from rebot_b601_teleop.recorder import RecordingMixin

    st = {"B": False, "right_axis_click": False, "Y": False}

    class Dummy(RecordingMixin):
        def __init__(self, arm_vlim=...):
            self._last_control_dt = 0.02
            # 真机上这个属性**存在**，而且默认就是 None（config.DEFAULT_VLIM）。
            # 旧版这里故意不设，getattr 走到默认值 NaN，于是掩盖了 float(None) 的崩溃
            # —— 2026-10-06 真机按 B 开始录制，控制线程当场炸掉。见下面的两种取值回归。
            if arm_vlim is not ...:
                self.arm_vlim = arm_vlim
            self._init_recording(
                enabled=True, record_dir=outdir, task_text="tick 回归",
                robot="selftest", urdf_path="", control_rate_hz=50.0,
            )
            self.xr_client = types.SimpleNamespace(
                get_button_state_by_name=lambda n: st.get(n, False)
            )

    obs = {
        "qpos": np.zeros(7), "qvel": np.zeros(7), "qtau": np.zeros(7),
        "ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0]),
        "gripper": [0.0], "gripper_motor_rad": [0.0],
        "gripper_motor_vel": [0.0], "gripper_motor_tau": [0.0],
    }
    action = {"qpos": np.zeros(7), "gripper": [0.0], "gripper_motor_rad": [0.0],
              "ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0])}
    flags = {"clutch_active": True, "frozen": False, "returning": False}
    target = {"ee_pos": np.zeros(3), "ee_quat": np.array([1.0, 0, 0, 0]), "valid": True}
    cmd = {"qpos": np.zeros(7), "tau_ff": np.zeros(6), "vel_ff": np.zeros(6)}

    # arm_vlim 覆盖三种真实取值：None（真机默认）/ 显式数值 / 属性干脆不存在
    dummies = []
    for vlim_case in (None, 0.6, ...):
        st["B"] = False
        d = Dummy(arm_vlim=vlim_case)
        dummies.append(d)
        try:
            # 1) 未开始录制：必须安全返回（不崩）
            d._recording_tick(obs=obs, action=action, flags=flags, target=target, cmd=cmd)
            # 2) 按 B 开始
            st["B"] = True
            d._recording_tick(obs=obs, action=action, flags=flags, target=target, cmd=cmd)
            st["B"] = False
            # 3) 录 20 拍
            for _ in range(20):
                d._recording_tick(obs=obs, action=action, flags=flags, target=target, cmd=cmd)
            # 4) 再按 B 结束
            st["B"] = True
            d._recording_tick(obs=obs, action=action, flags=flags, target=target, cmd=cmd)
            st["B"] = False
        except Exception as e:  # noqa: BLE001
            return False, f"arm_vlim={vlim_case!r} 时 {type(e).__name__}: {e}"

    # 前两个个案用完就关掉，最后一个留给下面查文件
    for dd in dummies[:-1]:
        dd._close_recording()

    files = sorted(Path(d.recorder.out_dir).glob("*.h5"))
    if not files:
        return False, "没有生成文件"
    import h5py

    with h5py.File(files[0], "r") as f:
        n = len(f["obs/joints/qpos"])
        has = all(k in f for k in ("obs/eef", "obs/joints/qpos", "action/joints/qpos", "action/eef"))
        has = has and all(k not in f for k in ('cmd','target','streams/state/cmd','streams/state/target'))
    d._close_recording()
    # 21 = 按下 B 开始的那一拍 + 之后 20 拍（开始那一拍也算一条有效样本）
    if n != 21:
        return False, f"帧数应为 21，实际 {n}"
    if not has:
        return False, "缺字段"
    return True, f"走通，{n} 帧"


def test_real_episode_omits_controller_configuration(outdir: str) -> tuple[bool, str]:
    """真机格式默认不保存控制配置；按键入口逐集传入的快照也不能泄漏。"""
    import json
    import types

    import h5py

    from rebot_b601_teleop.recorder import RecordingMixin

    st = {"B": False, "right_axis_click": False, "Y": False}

    class Dummy(RecordingMixin):
        def __init__(self):
            self._last_control_dt = 0.02
            self.arm_vlim = None
            self.joint_controller = types.SimpleNamespace(
                kp=np.array([33.0] * 6),
                kd=np.array([20, 20, 20, 2, 2, 2.0]),
                ki=np.zeros(6),
                integ=np.zeros(6),
                use_shaper=True,
                tau_max=np.array([10.8] * 3 + [2.8] * 3),
                integral_deadband=0.0087,
                rest_gate_enable=True,
                friction_comp=True,
                friction_ke=0.25,
                friction_kv=0.3,
                friction_rate=0.5,
                friction_fc=np.array([1.0, 1.6, 1.5, 0.55, 0.5, 0.35]),
                gravity_ff_scale=0.0,
                shaper=types.SimpleNamespace(
                    vmax=np.full(6, 0.9),
                    omega=np.full(6, 13.0),
                    amax=np.array([8, 8, 8, 5, 5, 5.0]),
                    jmax=np.array([200, 200, 200, 100, 100, 100.0]),
                ),
            )
            self.enable_gripper = True
            self.engage_gripper_motor = True
            self._gripper_meas = np.array([-0.5])
            self._gripper_torq = np.array([0.1])
            self._gripper_contact = False
            self.gripper_controller = types.SimpleNamespace(
                kp=np.array([20.0]), kd=np.array([1.5]), ki=np.array([0.0]),
                use_shaper=True,
                shaper=types.SimpleNamespace(
                    vmax=np.array([4.5]), amax=np.array([400.0]),
                    jmax=np.array([8000.0]), omega=np.array([25.0]),
                ),
            )
            self._init_recording(
                enabled=True, record_dir=outdir, task_text="meta 回归",
                robot="selftest", urdf_path="", control_rate_hz=50.0,
            )
            self.xr_client = types.SimpleNamespace(
                get_button_state_by_name=lambda n: st.get(n, False)
            )

    d = Dummy()
    try:
        def press_b():
            """模拟一次完整按键：按下 -> 松开（边沿触发）。"""
            st["B"] = True
            d._apply_record_buttons()
            st["B"] = False
            d._apply_record_buttons()

        d._apply_record_buttons()              # 初始化按键边沿
        press_b()                              # 开始 ep0
        press_b()                              # 结束 ep0

        # 模拟会话中途热调参：手臂 kp / 重力前馈 / 夹爪 kp 都变
        d.joint_controller.kp[:] = 40.0
        d.joint_controller.gravity_ff_scale = 0.8
        d.gripper_controller.kp[:] = 30.0
        d._gripper_contact = True

        press_b()                              # 开始 ep1
        press_b()                              # 结束 ep1
    finally:
        out_dir = d.recorder.out_dir
        d._close_recording()

    files = sorted(Path(out_dir).glob("ep_*.h5"))
    if len(files) != 2:
        return False, f"应生成 2 个 episode，实际 {len(files)}"
    try:
        for path in files:
            with h5py.File(path, "r") as f:
                if list(f.attrs):
                    return False, '真机格式不应保存文件属性'
                for key in ('controller_live', 'controller', 'shaper', 'task_text', 'notes', 'vlim'):
                    if key in f.attrs:
                        return False, f'不应保存配置/说明字段：{key}'
                if set(f) != {'obs','action','t_mono_ns'}:
                    return False, '真机格式应只含 obs/action 和配对时间戳'
    except Exception as e:  # noqa: BLE001
        return False, f"检查精简格式失败：{type(e).__name__}: {e}"
    return True, "两集均未保存参数快照、说明和运行标志，控制对象本身未改动"


def main() -> int:
    outdir = tempfile.mkdtemp(prefix="recorder_selftest_")
    rec = synth(outdir)
    files = sorted(rec.out_dir.glob("*.h5"))
    print(f"合成目录: {rec.out_dir}")
    print(f"  文件: {[p.name for p in files]}\n")

    r = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "check_dataset.py"), str(rec.out_dir)],
        capture_output=True,
        text=True,
    )
    print(r.stdout)

    checks = {
        "相机 JPEG 字节真取到": None,  # 占位，下面单独跑
        "真机录制路径 tick 回归": None,  # 占位，下面单独跑
        "★ 行数=相机真实帧数（抖动节拍）": None,  # 占位，下面单独跑
        "★ 对齐基准=相机时间戳（含回退标记）": None,  # 占位，下面单独跑
        "采样节拍被标成相机新帧": "采样节拍 = 相机新帧" in r.stdout,
        "相机实际帧率 30 fps": "30.0 fps" in r.stdout,
        # ★ 核心：50 Hz 控制 / 30 Hz 相机 -> 1200 行（每 5 拍 3 行），重复率必须 0
        "2000 拍 -> 1200 行（不是 2000 行）": "1200 帧, 39.97 s" in r.stdout,
        "重复率 0（不再有重复图）": "重复率 0.0%" in r.stdout,
        "样本间隔=相机间隔 33.3 ms": "33.32 ms (30.0 Hz)" in r.stdout,
        "状态/图像偏移被算出": "状态/图像时刻偏移" in r.stdout,
        # 600 还是 601 取决于离合器松开那一拍附近的边界（最近一拍只能到 ±半个控制周期）
        "半程松开 -> 约 600 帧": ("1 段 / 600 帧" in r.stdout) or ("1 段 / 601 帧" in r.stdout),
        # 回零段把连续段切成两段（不应该跨过人工跳变训练）
        "回零段被切掉 -> 2 段 / 1194 帧": "2 段 / 1194 帧" in r.stdout,
        "无效 episode 被标出": "没有可训练片段" in r.stdout,
        "无 NaN": "无 NaN" in r.stdout,
        "时钟域被识别": "Global Time 生效" in r.stdout,
        "跨模态残差被算出": "拟合后残差" in r.stdout,
    }

    ok_tick, msg_tick = test_tick_path(tempfile.mkdtemp(prefix="tick_selftest_"))
    checks["真机录制路径 tick 回归"] = ok_tick
    if not ok_tick:
        print(f"  ❌ tick 回归失败：{msg_tick}")

    ok_j, msg_j = test_jpeg_key()
    checks["相机 JPEG 字节真取到"] = ok_j
    if not ok_j:
        print(f"  ❌ JPEG 键名回归失败：{msg_j}")

    ok_m, msg_m = test_real_episode_omits_controller_configuration(tempfile.mkdtemp(prefix="meta_selftest_"))
    checks["★ 真机 episode 不保存配置说明和运行标志"] = ok_m
    if not ok_m:
        print(f"  ❌ 精简格式检查失败：{msg_m}")

    ok_g, msg_g = test_jitter_follows_camera()
    checks["★ 行数=相机真实帧数（抖动节拍）"] = ok_g
    print(f"  {'✅' if ok_g else '❌'} 抖动节拍：{msg_g}")

    ok_t, msg_t = test_time_reference()
    checks["★ 对齐基准=相机时间戳（含回退标记）"] = ok_t
    print(f"  {'✅' if ok_t else '❌'} 对齐基准：{msg_t}")

    # 标定脚本必须能把合成的 A/B 恢复出来
    cal = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "calibrate_camera_offset.py"), str(rec.out_dir)],
        capture_output=True,
        text=True,
    )
    print(cal.stdout[-1400:])
    import re

    ma = re.search(r"速率比 A = ([\d.]+)", cal.stdout)
    mb = re.search(r"偏移   B = ([+-][\d.]+)", cal.stdout)
    mr = re.search(r"拟合残差 std = ([\d.]+) ms", cal.stdout)
    checks["标定速率比 A 误差 <1e-6"] = bool(ma) and abs(float(ma.group(1)) - CAM_RATE_A) < 1e-6
    checks["标定偏移 B 误差 <1 ms"] = bool(mb) and abs(float(mb.group(1)) - 0.012) < 1e-3
    checks["标定残差 ~0.4 ms"] = bool(mr) and abs(float(mr.group(1)) - 0.4) < 0.15
    print("=" * 74)
    ok = True
    for name, passed in checks.items():
        print(f"  {'✅' if passed else '❌'} {name}")
        ok &= passed
    print("自测结果:", "通过 ✅" if ok else "失败 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
