"""RealSense D435i 采集接口（自研，面向数据质量）。

和上游 ``xrobotoolkit_teleop`` 的相机接口保持同样的鸭子类型
（start / update_frames / get_frames / get_compressed_frames / stop /
enable_compression），但补上三件对数据质量关键的事：

1. **开启 Global Time**：让 ``frame.get_timestamp()`` 落在主机时钟域，
   而不是相机自己的硬件时钟域。跨模态（相机 30 Hz vs 状态 50 Hz）
   的未知偏移，从「要标定的黑盒」变成「小残差」。
   必须在 ``pipeline.start()`` **之前**设置，流一旦起来就改不动。
2. **记录取帧主机时刻 ``host_rx_mono_ns``**：由**相机线程**在
   ``wait_for_frames`` 返回的那一刻取 ``time.monotonic_ns()``。
   不能用控制拍的时刻——那样会把 USB 传输延迟和我们自己的采样抖动
   混在一起，永远分不开。

   ★ 但它**不能**当曝光时刻用（2026-10-07 更正）：它是"我们线程拿到帧"的时刻，
   里面含着 USB 传输、驱动队列，**以及相机线程自己的落后量**（线程忙/被抢占/
   Python GC 都会把它往后推）。之前用一个手测常数 ``CAMERA_CAPTURE_LATENCY_S
   = 55 ms`` 去减它，那个常数本身只有 ±20 ms 精度（config 注释里写了），
   而且会随系统负载漂移——实测同样一段代码，干净标定时残差 0.3 ms，
   真实录制（编码+写盘）时涨到 9.6 ms。

   所以本模块另外输出 ``t_image_mono_ns``：**用相机硬件时间戳**（Global Time，
   本来就是主机时钟域）换算出来的曝光时刻。它不过我们的线程，负载无关。
   下游（recorder）优先用它；拿不到时才退回 ``host_rx - 常数``。
3. **逐帧元数据**：曝光、增益、帧号、时间戳时钟域。自动曝光漂移会让
   同一场景外观变化，是 VLA 泛化的隐形杀手；帧号用来直接算丢帧。

**单位警告**：RealSense 的 ``frame.get_timestamp()`` 返回的是**毫秒**（RS2 API 文档
如此），不是微秒。上游 ``xrobotoolkit_teleop`` 的相机接口把它标成 ``timestamp_us``
是错的——差 1000 倍。本项目统一按毫秒处理，字段名用 ``t_stamp_ms``。

另外提供可选的 ``lock_exposure``：先跑一段让自动曝光收敛，读出当时
的 exposure/gain，再切成手动固定值。比一上来就写死一个数安全得多。
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def _meta(frame, key) -> int:
    try:
        return int(frame.get_frame_metadata(key))
    except Exception:  # noqa: BLE001
        return -1


def _domain_name(frame) -> str:
    try:
        d = frame.get_frame_timestamp_domain()
        return {
            rs.timestamp_domain.hardware_clock: "hardware_clock",
            rs.timestamp_domain.system_time: "system_time",
            rs.timestamp_domain.global_time: "global_time",
        }.get(d, str(d))
    except Exception:  # noqa: BLE001
        return "unknown"


class RealSenseCamera:
    """单目（可选深度）RealSense 采集。"""

    def __init__(
        self,
        serial: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        rotate: int = 0,
        enable_depth: bool = False,
        enable_compression: bool = True,
        jpg_quality: int = 90,
        enable_global_time: bool = True,
        lock_exposure: bool = False,
        warmup_frames: int = 60,
        raw_format: str = "rgb8",
        queue_size: int | None = None,
        store_raw: bool = True,
        prof_timing: bool = False,
    ):
        self.serial = serial
        self.width = width
        self.height = height
        self.fps = fps
        self.rotate = int(rotate) % 360
        self.enable_depth = enable_depth
        self.enable_compression = enable_compression
        self.jpg_quality = jpg_quality
        self.enable_global_time = enable_global_time
        self.lock_exposure = lock_exposure
        self.warmup_frames = warmup_frames
        # "rgb8"=保持历史行为（编码前要转一次 BGR）；"bgr8"=省掉那次转换
        self.raw_format = raw_format
        # 驱动侧帧队列深度。默认 None=不改（librealsense 默认很浅，消费端一卡就丢帧）；
        # 调大之后偶发的调度卡顿会被队列吸收。**因为我们按每帧自带的时间戳对齐，
        # 队列加深带来的交付延迟不影响数据正确性**（这是 2026-10-07 换基准之后
        # 才成立的：以前拿"收到时刻"当图像时刻，队列=额外误差）。
        self.queue_size = queue_size
        # 是否把原始彩色帧拷进 frames_dict["color"]（预览/标定脚本要用；
        # 录制链路只用 JPEG 字节，可以关掉省一次 2.7 MB 拷贝）
        self.store_raw = store_raw
        self.prof_timing = prof_timing
        # 逐帧分阶段耗时（秒），仅在 prof_timing=True 时记录，生产零开销
        self.timing: dict[str, list[float]] = {"wait": [], "fetch": [], "encode": [], "total": []}

        self.pipeline: rs.pipeline | None = None
        self.config: rs.config | None = None
        self._color_sensor = None
        self._depth_sensor = None
        self._align = None
        self._started = False
        self._n = 0
        self._locked = False
        # 主机时钟（time.time 的 epoch）与单调时钟的偏移，用于把相机时间戳
        # （epoch 域，毫秒）换算成 time.monotonic_ns 域
        self._clock_offset_ns: int | None = None
        self._img_delay_ema_ns: float | None = None
        self._img_stamp_rejected = 0
        self._img_stamp_jumps = 0
        # 采集体检用的累计量（见 get_stats）
        self._stat_fno_last = -1
        self._stat_uniq = 0
        self._stat_missing = 0
        self._stat_host_first = 0
        self._stat_host_last = 0

        self.frames_dict: dict = {}
        self.compressed_frames_dict: dict = {}
        self.lock = threading.Lock()
        self.last_update_time: dict = {}
        self.status: dict = {
            "global_time_requested": enable_global_time,
            "global_time_applied": False,
            "exposure_locked": False,
            "global_time_error": "",
            "image_stamp_used": 0,
            "image_stamp_rejected": 0,
            "image_stamp_jumps": 0,
            "transport_delay_ms": 0.0,
        }

    # ---------------------------------------------------------------- 生命周期
    def start(self) -> None:
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device(self.serial)
        if self.enable_depth:
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        fmt = rs.format.bgr8 if self.raw_format == "bgr8" else rs.format.rgb8
        self.config.enable_stream(rs.stream.color, self.width, self.height, fmt, self.fps)

        # 关键：Global Time 和队列深度都必须在 start 之前设置
        if self.enable_global_time or self.queue_size:
            try:
                # ★ 不能只用 config.resolve()：D405 的彩色流挂在 **Stereo Module** 上，
                #   resolve() 会报 "Could not find requested sensor type!" 而直接起不来
                #   （2026-10-10 实测；同样 bgr8 配置下直接 pipeline.start() 是好的）。
                #   所以改成"按序列号在设备列表里找"，resolve 作为兜底。
                dev = None
                for d in rs.context().query_devices():
                    try:
                        if d.get_info(rs.camera_info.serial_number) == self.serial:
                            dev = d
                            break
                    except Exception:  # noqa: BLE001
                        continue
                if dev is None:
                    dev = self.config.resolve(self.pipeline).get_device()
                applied = False
                for s in dev.sensors:
                    if self.enable_global_time:
                        try:
                            if s.supports(rs.option.global_time_enabled):
                                s.set_option(rs.option.global_time_enabled, 1.0)
                                applied = True
                        except Exception as e:  # noqa: BLE001
                            self.status["global_time_error"] = str(e)
                    if self.queue_size:
                        try:
                            if s.supports(rs.option.frames_queue_size):
                                s.set_option(rs.option.frames_queue_size, float(self.queue_size))
                                self.status["queue_size_applied"] = self.queue_size
                        except Exception as e:  # noqa: BLE001
                            self.status["queue_size_error"] = str(e)
                self.status["global_time_applied"] = applied
            except Exception as e:  # noqa: BLE001
                self.status["global_time_error"] = str(e)

        # ★ start() 必须异常安全：pipeline 一旦 start 成功，后面任何一步抛异常
        #   都会把设备**占住不放**（再开就报 "Device or resource busy"）。
        try:
            profile = self.pipeline.start(self.config)
            dev = profile.get_device()
            # ★ D405 没有独立的彩色传感器（彩色流挂在 Stereo Module 上），
            #   first_color_sensor() 会抛 "Could not find requested sensor type!"
            #   —— 2026-10-10 实测，它导致 D405 完全起不来。
            #   这个字段只用于"锁定曝光"，缺失不影响采集，所以容忍它没有。
            try:
                self._color_sensor = dev.first_color_sensor()
            except RuntimeError:
                self._color_sensor = None
                print(f"[相机] {self.serial} 没有独立彩色传感器（彩色流在 Stereo Module 上），"
                      "锁定曝光不可用（不影响采集）")
            if self.enable_depth:
                self._depth_sensor = dev.first_depth_sensor()
                self._align = rs.align(rs.stream.color)
            self._started = True
        except Exception:
            try:
                self.pipeline.stop()
            except Exception:  # noqa: BLE001
                pass
            raise

        # 主机 epoch ↔ 单调时钟的偏移。相机 Global Time 时间戳在 epoch 域
        # （实测与 time.monotonic 差一个 ~1.8e9 s 的常数），换算成我们的单调
        # 时钟域之后才能和关节时刻比较。只采一次：NTP 若中途步进，会被
        # 逐帧的合理性检查抓出来（见 _to_monotonic_ns）。
        from .timebase import EPOCH_MINUS_MONOTONIC_NS
        self._clock_offset_ns = EPOCH_MINUS_MONOTONIC_NS

        gte = self.status["global_time_applied"]
        print(
            f"[相机] {self.serial} 启动 {self.width}x{self.height}@{self.fps}  "
            f"GlobalTime={'已设置' if gte else '未设置'}"
            f"  epoch-offset={self._clock_offset_ns / 1e9:.3f}s"
            + (f"  错误={self.status['global_time_error']}" if self.status["global_time_error"] else "")
        )

    def _to_monotonic_ns(self, t_stamp_ms: float, domain: str, host_rx_ns: int) -> int:
        """相机时间戳（epoch 毫秒）→ 主机单调时钟纳秒。不可信时返回 0。

        返回 0 表示"别用我，退回 host_rx − 常数"，下游据此回退。
        三道检查，任何一道不过就返回 0：
          1. 时钟域必须是 global_time / system_time（hardware_clock 是相机自己的表）
          2. 换算出来的时刻必须**早于**收到时刻，且差在合理范围（0 ~ 3 s）
          3. 与"最近一段的平均差"比不能突变 >300 ms（抓时钟步进/异常帧）
        """
        if self._clock_offset_ns is None or domain not in ("global_time", "system_time"):
            return 0
        try:
            t_ns = int(round(float(t_stamp_ms) * 1e6)) - self._clock_offset_ns
        except (TypeError, ValueError):
            return 0
        if t_ns <= 0:
            return 0
        delay_ns = int(host_rx_ns) - t_ns
        if not (0 < delay_ns < int(3e9)):
            self._img_stamp_rejected += 1
            self.status["image_stamp_rejected"] = self._img_stamp_rejected
            if self._img_stamp_rejected == 1:
                print(f"[相机] ⚠️ {self.serial} 时间戳不合理（换算后与收到时刻差 "
                      f"{delay_ns / 1e6:.1f} ms），这一帧改用 host_rx−常数 回退")
            return 0
        if self._img_delay_ema_ns is None:
            self._img_delay_ema_ns = float(delay_ns)
        elif abs(delay_ns - self._img_delay_ema_ns) > 300e6:
            self._img_stamp_jumps += 1
            self.status["image_stamp_jumps"] = self._img_stamp_jumps
            if self._img_stamp_jumps == 1:
                print(f"[相机] ⚠️ {self.serial} 时间戳差突变 "
                      f"{self._img_delay_ema_ns/1e6:.1f} → {delay_ns/1e6:.1f} ms"
                      "（时钟步进？），这一帧回退")
            return 0
        else:
            self._img_delay_ema_ns = 0.99 * self._img_delay_ema_ns + 0.01 * delay_ns
        self.status["image_stamp_used"] += 1
        self.status["transport_delay_ms"] = self._img_delay_ema_ns / 1e6
        return t_ns

    def _maybe_lock_exposure(self, frame) -> None:
        if not self.lock_exposure or self._locked or self._n < self.warmup_frames:
            return
        exp = _meta(frame, rs.frame_metadata_value.actual_exposure)
        gain = _meta(frame, rs.frame_metadata_value.actual_gain)
        try:
            if self._color_sensor is not None:
                if exp > 0 and self._color_sensor.supports(rs.option.exposure):
                    self._color_sensor.set_option(rs.option.enable_auto_exposure, 0)
                    self._color_sensor.set_option(rs.option.exposure, float(exp))
                if gain > 0 and self._color_sensor.supports(rs.option.gain):
                    self._color_sensor.set_option(rs.option.enable_auto_gain, 0)
                    self._color_sensor.set_option(rs.option.gain, float(gain))
                self.status["exposure_locked"] = True
                print(f"[相机] 已锁定曝光 exposure={exp} gain={gain}（取自自动曝光收敛后的实测值）")
        except Exception as e:  # noqa: BLE001
            print(f"[相机] 锁定曝光失败：{e}")
        self._locked = True

    def update_frames(self) -> None:
        """相机线程调用：取一帧并**立即**打上主机时刻。"""
        if not self._started:
            return
        t_start = time.perf_counter()
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
        except RuntimeError as e:
            print(f"[相机] 取帧超时/失败：{e}")
            return
        t_wait = time.perf_counter()

        host_rx_mono_ns = time.monotonic_ns()

        if self.enable_depth and self._align is not None:
            frames = self._align.process(frames)
        color = frames.get_color_frame()
        if not color:
            return
        depth = frames.get_depth_frame() if self.enable_depth else None

        self._n += 1
        self._maybe_lock_exposure(color)

        # ★ 这里拿到的是**视图**，SDK 会复用这块内存：要留就必须 copy，
        #   而"编码完就丢"不需要 copy —— 这就是省下的那一笔（1280x720x3 = 2.7 MB/帧）。
        arr = np.asanyarray(color.get_data())
        depth_arr = np.asanyarray(depth.get_data()).copy() if depth else None
        # 软件旋转（D405 不支持 SDK rotation）；彩色和深度必须一起转，否则对不齐
        code = {90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(self.rotate)
        if code is not None:
            arr = cv2.rotate(arr, code)
            if depth_arr is not None:
                depth_arr = cv2.rotate(depth_arr, code)

        entry = {
            "color": None if not self.store_raw else (
                arr.copy() if self.raw_format == "rgb8" else cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            ),
            "depth": depth_arr,
            # 注意：RealSense 返回毫秒，不是微秒
            "t_stamp_ms": float(color.get_timestamp()),
            "host_rx_mono_ns": int(host_rx_mono_ns),
            "timestamp_domain": _domain_name(color),
            "frame_number": _meta(color, rs.frame_metadata_value.frame_counter),
            "actual_exposure": _meta(color, rs.frame_metadata_value.actual_exposure),
            "actual_gain": _meta(color, rs.frame_metadata_value.gain_level),
        }
        # ★ 曝光时刻（主机单调时钟）：直接用相机硬件时间戳换算，不过我们的线程。
        #   0 = 不可信/不可用 -> 下游退回 host_rx − 常数（见 _to_monotonic_ns）
        entry["t_image_mono_ns"] = self._to_monotonic_ns(
            entry["t_stamp_ms"], entry["timestamp_domain"], entry["host_rx_mono_ns"]
        )

        t_fetch = time.perf_counter()
        compressed = None
        if self.enable_compression:
            # bgr8 流直接喂 imencode（省一次 cvtColor）；rgb8 流要先转
            bgr = arr if self.raw_format == "bgr8" else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), self.jpg_quality])
            if ok:
                compressed = buf.tobytes()
        t_encode = time.perf_counter()
        if self.prof_timing:
            self.timing["wait"].append(t_wait - t_start)
            self.timing["fetch"].append(t_fetch - t_wait)
            self.timing["encode"].append(t_encode - t_fetch)
            self.timing["total"].append(t_encode - t_start)
        self._stat_frame(entry)

        with self.lock:
            self.frames_dict = {self.serial: entry}
            if self.enable_compression:
                self.compressed_frames_dict = {
                    self.serial: {**{k: v for k, v in entry.items() if k not in ("color", "depth")}, "jpeg": compressed}
                }
            self.last_update_time[self.serial] = time.time()

    def get_frames(self) -> dict:
        with self.lock:
            return self.frames_dict.copy()

    def get_compressed_frames(self) -> dict:
        with self.lock:
            return self.compressed_frames_dict.copy()

    # ------------------------------------------------------------------ 统计
    def _stat_frame(self, entry: dict) -> None:
        """累计"收到多少帧、相机实际出了多少帧、丢了多少"（丢帧=帧号跳号）。"""
        fno = entry["frame_number"]
        host = entry["host_rx_mono_ns"]
        if not self._stat_host_first:
            self._stat_host_first = host
        self._stat_host_last = host
        if fno < 0:
            return
        if fno == self._stat_fno_last:
            return  # 同一帧被重复取到：不算新帧，也不算丢帧
        if self._stat_fno_last >= 0 and fno > self._stat_fno_last:
            d = fno - self._stat_fno_last
            if d > 1:
                self._stat_missing += d - 1
        self._stat_fno_last = fno
        self._stat_uniq += 1

    def get_stats(self) -> dict:
        return {
            "n_frames": self._n,
            "unique_frames": max(self._stat_uniq, 0),
            "missing": self._stat_missing,
            "host_first": self._stat_host_first,
            "host_last": self._stat_host_last,
            "status": dict(self.status),
        }

    def stop(self) -> None:
        if self.pipeline is not None and self._started:
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass
            self._started = False
            print(f"[相机] {self.serial} 已停止")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
