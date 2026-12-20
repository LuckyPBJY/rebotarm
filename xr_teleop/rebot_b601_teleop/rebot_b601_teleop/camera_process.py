"""相机采集子进程（**单线程**）+ 主进程侧的鸭子类型接口。

为什么单线程：GIL 是进程级的。这个进程里只跑一个采集线程，就**没有任何 GIL 争用**，
每帧占用稳定在 4.6 ms（对 33.3 ms 的帧周期有 28 ms 余量）——这就是隔离实测到的能力
上界。主进程有 100+ 个线程也抢不到这里的 GIL。

与 ``camera.RealSenseCamera`` 的接口保持一致（``enable_compression`` /
``get_compressed_frames`` / ``get_frames`` / ``stop`` / ``status``），
所以上层录制逻辑一行不用改。

子进程侧额外做的事：
  - 流用 ``bgr8``，且**不拷贝原始帧**（直接拿 SDK 缓冲视图喂 imencode）
  - clock offset 只采一次，把相机硬件时间戳换算成主机单调时钟（曝光时刻）
  - 每帧写环 + 每 15 帧刷一次心跳
  - 父进程死了就自己退出（看 getppid），不留孤儿
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import traceback
import uuid
from collections import deque
from .timebase import EPOCH_MINUS_MONOTONIC_NS

from .shm_frames import (
    DEFAULT_PAYLOAD,
    DEFAULT_SLOTS,
    RingReader,
    RingWriter,
    forget_shm,
    init_header,
    ring_bytes,
    unlink,
)

STATE_STARTING, STATE_RUNNING, STATE_FAILED, STATE_STOPPED = 0, 1, 2, 3


# --------------------------------------------------------------------------- 子进程
def camera_process_main(
    *,
    shm_name: str,
    serial: str,
    width: int,
    height: int,
    fps: int,
    jpg_quality: int,
    rotate: int = 0,
    n_slots: int = DEFAULT_SLOTS,
    payload: int = DEFAULT_PAYLOAD,
    ready=None,
    stop=None,
    state=None,
    sys_path_extra: list[str] | None = None,
    clock_offset_ns: int | None = None,
    reset_device: bool = False,
) -> int:
    """子进程入口：**单线程**采集循环。"""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # parent owns orderly shutdown
    if sys_path_extra:
        for p in sys_path_extra:
            if p and p not in sys.path:
                sys.path.insert(0, p)
    pipe = writer = shm = None
    try:
        import cv2
        import numpy as np
        import pyrealsense2 as rs

        from .camera import _domain_name, _meta

        if state is not None:
            state.value = STATE_STARTING
        if reset_device:
            context = rs.context()
            devices = [d for d in context.query_devices()
                       if d.get_info(rs.camera_info.serial_number) == serial]
            if not devices:
                raise RuntimeError(f"{serial} USB 设备未枚举，无法自动恢复")
            print(f"[相机 {serial}] 启动重试前复位该相机 USB 设备", flush=True)
            devices[0].hardware_reset()
            del devices
            if stop is not None:
                if stop.wait(2.):return 0
            else:
                time.sleep(2.)
            deadline = time.monotonic() + 12.
            while time.monotonic() < deadline:
                if stop is not None and stop.wait(.2):
                    return 0
                if any(d.get_info(rs.camera_info.serial_number) == serial
                       for d in context.query_devices()):
                    break
            else:
                raise RuntimeError(f"{serial} 复位后未重新枚举")
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        # bgr8：省掉每帧一次 cvtColor；这份数据只用来编码，不留原始帧
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

        # Global Time 必须在 start 之前设置（帧时间戳才有主机时钟域）
        dev = cfg.resolve(pipe).get_device()
        gt_ok = False
        for s in dev.sensors:
            try:
                if s.supports(rs.option.global_time_enabled):
                    s.set_option(rs.option.global_time_enabled, 1.0)
                    gt_ok = True
            except Exception as e:  # noqa: BLE001
                print(f"[相机进程] GlobalTime 设置失败：{e}", flush=True)
        profile = pipe.start(cfg)
        _ = profile
        # epoch ↔ monotonic 偏移只采一次：相机时间戳在 epoch 域
        if clock_offset_ns is None:
            clock_offset_ns = EPOCH_MINUS_MONOTONIC_NS

        shm = _attach(shm_name)
        writer = RingWriter(shm, n_slots, payload)
        writer.set_pid(os.getpid())
        print(f"[相机进程 pid={os.getpid()}] 启动 {serial} {width}x{height}@{fps} "
              f"rotate={int(rotate) % 360}° "
              f"GlobalTime={'已设置' if gt_ok else '未设置'} epoch-offset={clock_offset_ns/1e9:.3f}s"
              f" 环={n_slots}槽×{payload//1024}KB", flush=True)

        n = 0
        n_timeout = 0
        consecutive_failures = 0
        startup_good = 0
        previous_capture = 0
        parent_pid = os.getppid()
        while True:
            if stop is not None and stop.is_set():
                break
            if os.getppid() != parent_pid:
                print("[相机进程] 父进程没了，自己退出", flush=True)
                break
            try:
                frames = pipe.wait_for_frames(timeout_ms=1000)
            except RuntimeError as e:
                n_timeout += 1
                consecutive_failures += 1
                print(f"[相机 {serial}] 取帧失败 {consecutive_failures}/3：{e}", flush=True)
                if consecutive_failures >= 3:
                    raise RuntimeError(f"{serial} 连续取帧失败，退出以便限次重连") from e
                # Fatal pipeline errors can return instantly. Never busy-spin.
                if stop is not None:
                    stop.wait(.1)
                else:
                    time.sleep(.1)
                continue
            consecutive_failures = 0
            host_rx = time.monotonic_ns()
            color = frames.get_color_frame()
            if not color:
                continue
            arr = np.asanyarray(color.get_data())  # 视图，不 copy
            # 2026-11-05：D405 不支持 SDK 的 rotation 选项，在编码前做软件旋转，
            # 保证下游（HDF5/LeRobot/预览）拿到的是**已经转好**的图。
            rot = int(rotate) % 360
            if rot:
                code = {90: cv2.ROTATE_90_CLOCKWISE,
                        180: cv2.ROTATE_180,
                        270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
                if code is not None:
                    arr = cv2.rotate(arr, code)
            ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
            if not ok:
                continue
            t_stamp_ms = float(color.get_timestamp())
            domain = _domain_name(color)
            t_image = (int(round(t_stamp_ms * 1e6)) - clock_offset_ns
                       if domain in ("global_time", "system_time") else 0)
            writer.publish(
                frame_number=int(color.get_frame_number()),
                t_stamp_ms=t_stamp_ms,
                host_rx_ns=host_rx,
                t_image_ns=t_image,
                exposure=-1,   # 这路流不暴露 actual_exposure（探测过），照旧写 -1
                gain=-1,
                domain=_domain_name(color),
                jpeg=buf.tobytes(),
            )
            n += 1
            valid_time = t_image > 0 and -20_000_000 <= host_rx-t_image <= 500_000_000
            startup_good = (startup_good+1 if valid_time and
                            0 < t_image-previous_capture < 200_000_000 else int(valid_time))
            previous_capture = t_image
            if startup_good >= 5 and state is not None and state.value == STATE_STARTING:
                state.value = STATE_RUNNING
                if ready is not None:
                    ready.set()
                print(f"[相机 {serial}] 已通过连续5帧与有效曝光时间戳检查", flush=True)
        print(f"[相机进程] 采集循环已停，正在释放资源；共发布 {n} 帧，取帧超时 {n_timeout} 次", flush=True)
        return 0
    except Exception:  # noqa: BLE001
        print("[相机进程] ❌ 异常退出：\n" + traceback.format_exc(), flush=True)
        if state is not None:
            state.value = STATE_FAILED
        if ready is not None:
            ready.set()  # 别让父进程干等
        return 1

    finally:
        # NumPy keeps the last SDK frame buffer alive through its view. Release
        # all frame/profile references before asking the native pipeline to
        # stop; stopped status means native cleanup finished, not only loop exit.
        frames=color=arr=buf=profile=dev=cfg=None
        cleanup_ok=True
        if pipe is not None:
            try:
                pipe.stop()
            except Exception as error:
                cleanup_ok=False
                print(f'[相机进程] pipeline.stop 失败：{error}',flush=True)
        if writer is not None:
            try:writer.close()
            except Exception as error:
                cleanup_ok=False
                print(f'[相机进程] 环写端关闭失败：{error}',flush=True)
        if shm is not None:
            try:shm.close()
            except Exception as error:
                cleanup_ok=False
                print(f'[相机进程] 共享内存关闭失败：{error}',flush=True)
        if state is not None and state.value!=STATE_FAILED:
            state.value=STATE_STOPPED if cleanup_ok else STATE_FAILED


def _attach(shm_name: str):
    from multiprocessing import shared_memory

    return shared_memory.SharedMemory(name=shm_name, create=False)


# --------------------------------------------------------------------------- 主进程侧
class CameraProcess:
    """主进程侧：起子进程 + 读环。接口与 ``RealSenseCamera`` 兼容。"""

    def __init__(self, serial: str, width: int, height: int, fps: int = 30,
                 jpg_quality: int = 85, rotate: int = 0,
                 n_slots: int = DEFAULT_SLOTS,
                 payload: int = DEFAULT_PAYLOAD, start_timeout_s: float = 25.0):
        self.serial = serial
        self.width, self.height, self.fps = width, height, fps
        self.jpg_quality = jpg_quality
        self.rotate = int(rotate) % 360
        self.n_slots, self.payload = n_slots, payload
        self.enable_compression = True
        self.start_timeout_s = start_timeout_s

        self.shm_name = f"rbm_cam_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        self._pending = deque(maxlen=64)
        self._shm = None
        self._proc = None
        self._reader: RingReader | None = None
        self._stop = None
        self._ready = None
        self._state = None
        self._latest: dict | None = None
        self._n_polled = 0
        self._last_health_check = 0.0
        self._started_mono = 0.0
        self.status: dict = {"capture": "process", "rotate": self.rotate,
                             "global_time_requested": True,
                             "global_time_applied": None, "child_pid": 0,
                             "child_state": "starting", "heartbeat_age_s": 0.0,
                             "lost": 0, "torn": 0, "published": 0, "polled": 0,
                             "alarm": ""}

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        for attempt in range(3):
            try:
                self._start_once(reset_device=attempt > 0)
                self.status['startup_attempts'] = attempt+1
                return
            except Exception as e:
                self._cleanup_failed_start()
                self.status['child_state'] = 'failed'
                print(f"[相机 {self.serial}] 启动尝试 {attempt+1}/3 失败：{e}", flush=True)
                if attempt == 2:
                    raise RuntimeError(f"相机 {self.serial} 三次启动验收失败，禁止开始采集") from e
                time.sleep(.5)

    def _start_once(self, *, reset_device=False) -> None:
        from multiprocessing import shared_memory

        self._latest = None
        self._pending.clear()

        unlink(self.shm_name)  # 清掉上次崩溃可能留下的同名段
        self._shm = shared_memory.SharedMemory(
            name=self.shm_name, create=True, size=ring_bytes(self.n_slots, self.payload))
        init_header(self._shm, self.n_slots, self.payload)  # 先建好段头，再 spawn
        forget_shm(self._shm)
        ctx = mp.get_context("spawn")  # spawn：子进程干净启动（不带着父进程的线程/锁）
        self._ready = ctx.Event()
        self._stop = ctx.Event()
        self._state = ctx.Value("i", STATE_STARTING, lock=False)
        self._proc = ctx.Process(
            target=camera_process_main, name="rbm_camera",
            kwargs=dict(shm_name=self.shm_name, serial=self.serial, width=self.width,
                        height=self.height, fps=self.fps, jpg_quality=self.jpg_quality,
                        rotate=self.rotate,
                        n_slots=self.n_slots, payload=self.payload,
                        ready=self._ready, stop=self._stop, state=self._state,
                        sys_path_extra=[str(p) for p in sys.path if p],
                        clock_offset_ns=EPOCH_MINUS_MONOTONIC_NS,
                        reset_device=reset_device),
            daemon=True,
        )
        self._proc.start()
        if not self._ready.wait(self.start_timeout_s):
            self._cleanup_failed_start()
            raise RuntimeError(
                f"相机子进程 {self.start_timeout_s:.0f}s 内没就绪"
                "（注意：子进程用 spawn，必须用真实脚本启动，不能在 REPL/stdin/-c 里跑）")
        if int(self._state.value) != STATE_RUNNING:
            self._cleanup_failed_start()
            raise RuntimeError("相机子进程启动失败（见上面的子进程输出）")
        self._reader = RingReader(self.shm_name, self.serial, self.n_slots, self.payload)
        self.status["child_pid"] = int(self._proc.pid or 0)
        self.status["child_state"] = "running"
        self.status["exposure_timestamp_verified"] = True
        self._started_mono = time.monotonic()

    def _cleanup_failed_start(self) -> None:
        """启动失败时把段和进程都收干净——错误路径不留垃圾（2026-10-07 加：
        之前失败一次就在 /dev/shm 里留下一个段）。"""
        if self._stop is not None:
            self._stop.set()
        if self._proc is not None:
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._shm is not None:
            try:
                self._shm.close()
                unlink(self.shm_name)
            except Exception:  # noqa: BLE001
                pass
        self._shm = None
        self._proc = None

    def prepare_stream(self) -> None:
        """Discard startup-only backlog before acquisition; never call mid-episode."""
        if self._reader is None:
            return
        published = self._reader.published()
        self.status['startup_unrecorded_frames'] = published
        self.status['startup_ring_overwrites'] = self._reader.lost
        self._reader.consumed = published
        self._reader.lost = self._reader.torn = 0
        self._pending.clear()
        self._latest = None
        self._n_polled = 0
        self.status.update(lost=0,torn=0,alarm='')

    def tick(self) -> None:
        """**每个控制拍都调用**：从环里取走最旧的一帧（不录制时也必须取，否则环会满）。

        取最旧而不是最新：主进程偶尔停顿时，按顺序把积压的帧逐拍取完，
        不会像"只留最新一帧"那样把中间帧直接抹掉。
        """
        if self._reader is None or self._shm is None:
            return  # 已经 stop() 过：安全空转（停机竞态下控制线程还会再调几拍）
        if self._proc is not None and not self._proc.is_alive():
            if not self.status.get("alarm"):
                self._check_health()
            return
        for _ in range(self.n_slots):
            f = self._reader.poll()
            if f is None:
                break
            self._latest = f
            self._pending.append(f)
            self._n_polled += 1
        now = time.monotonic()
        if now - self._last_health_check >= 1.0:
            self._last_health_check = now
            self._check_health()

    def _check_health(self) -> None:
        st = self.status
        alive = bool(self._proc and self._proc.is_alive())
        beat = self._reader.heartbeat_ns() if self._reader else 0
        st["heartbeat_age_s"] = (time.monotonic_ns() - beat) / 1e9 if beat else -1.0
        if self._reader is not None:
            st.update(self._reader.stats())
        st["polled"] = self._n_polled
        st["child_state"] = ({STATE_STARTING: "starting", STATE_RUNNING: "running",
                              STATE_FAILED: "failed", STATE_STOPPED: "stopped"}
                             .get(int(self._state.value) if self._state else -1, "?"))
        msg = ""
        # ★ "起来了但一直不出帧" —— D405 实测过：pipeline 能 start，但可能十几秒甚至
        #   一直不出帧（反复开关还会卡死到必须拔插 USB）。这种情况环里 published 恒为 0，
        #   不检测的话整场采集没有图像却毫无提示。
        if (alive and int(st.get("published", 0) or 0) == 0 and self._started_mono
                and time.monotonic() - self._started_mono > 8.0):
            msg = (f"相机已就绪但 {time.monotonic() - self._started_mono:.0f}s 内**一帧都没出**"
                   "（D405 常见）→ 拔插该相机的 USB 再试")
        if not alive:
            msg = f"相机子进程已死（state={st['child_state']}）"
        elif st["heartbeat_age_s"] > 1.0:
            msg = f"相机心跳停了 {st['heartbeat_age_s']:.1f}s"
        elif st["lost"]:
            msg = f"环溢出丢了 {st['lost']} 帧"
        elif st["torn"]:
            msg = f"检测到 {st['torn']} 次撕裂读"
        if msg and msg != st["alarm"]:
            st["alarm"] = msg
            print(f"[相机进程] ⚠️ {msg}", flush=True)
        elif not msg:
            st["alarm"] = ""

    def update_frames(self) -> None:
        """兼容上游的相机线程：真正的采集在子进程里，这里只是让那个线程**安静待着**。

        上游 ``_camera_thread`` 会死循环调用它，所以必须睡一下——不能空转烧 CPU，
        更不能抛异常（抛了整条链路会连锁崩，2026-10-07 真机就这么崩过一次）。
        """
        time.sleep(0.02)

    def get_compressed_frames(self) -> dict:
        if self._shm is None:
            return {}
        return {self.serial: self._latest} if self._latest else {}

    def drain_compressed_frames(self) -> dict:
        """Transfer all newly polled frames to the recorder, preserving FIFO."""
        if not self._latest or self._shm is None:
            return {}
        batch = list(self._pending)
        self._pending.clear()
        return {self.serial: {**self._latest, "_batch": batch}}

    def get_frames(self) -> dict:
        # 子进程只出 JPEG 字节，不留原始帧（省一次 2.7 MB 拷贝/帧）
        return {}

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._proc is not None:
            self._proc.join(timeout=5.0)
            if self._proc.is_alive():
                print("[相机进程] ⚠️ 子进程 5s 没退出，强制终止", flush=True)
                self._proc.terminate()
                self._proc.join(timeout=2.0)
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._shm is not None:
            try:
                self._shm.close()
                unlink(self.shm_name)
            except Exception:  # noqa: BLE001
                pass
            self._shm = None
        print("[相机进程] 已停止", flush=True)

    def close(self) -> None:
        """与 RealSenseCamera 一致：stop() 的别名（上游收尾会调 close()）。"""
        self.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
