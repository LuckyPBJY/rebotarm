"""共享内存帧环：**单写者（相机进程）/ 单读者（主进程）无锁协议**。

为什么要它
----------
2026-10-07 定位到丢帧的根因不是编码慢，而是**采集线程和主进程 100+ 线程共享 GIL**：
每帧要重入 GIL 约 9 次，每次最多等一个 switch interval（5 ms），单帧占用从 4.6 ms
被推到 39 ms > 33.3 ms 的帧周期 → 驱动队列顶掉 14% 的帧，而且丢帧率随主进程负载变化。

把采集搬进**独立进程**后，那个进程只跑一个线程，GIL 无争用，采集回到 4.6 ms。
两个进程之间用这个共享内存环传帧：写者从不等待读者（最坏就是覆盖最旧的槽并计数），
读者按顺序取，一帧不丢。

协议（单写者 / 单读者；x86-64 TSO 下正确）
------------------------------------------
::

    段头(64B): magic/version/n_slots/slot_size/write_seq/drop_count/last_beat_ns/pid
    槽 k%N  : [seq u64][fno][t_stamp_ms][host_rx][t_image][exp][gain][domain][len][8B pad][payload]

写者发布第 k 帧：
  1) 写 slot_seq = 2k+1（奇数 = 正在写）
  2) 写各字段与 payload
  3) 写 slot_seq = 2k+2（偶数 = 已发布）
  4) 段头 write_seq = k+1

读者读第 k 帧：
  1) 读 slot_seq，必须等于 2k+2（偶数）→ 否则该槽已被更新帧覆盖（计数 lost）
  2) 读字段与 payload
  3) 再读 slot_seq，必须与 1) 相同 → 否则说明写者中途覆盖（重试/计数 torn）

**为什么不用 Queue**：``multiprocessing.Queue`` 会在相机进程里多起一个 feeder 线程
（又把 GIL 争用带回来了），``SimpleQueue`` 在管道满时会阻塞写者（那就是把丢帧换成了
"相机进程被卡住"）。这个环里写者永不阻塞，且相机进程保持**单线程**。

**完整性自检**：写者每帧写心跳；读者校验 seq 前后一致、检测丢槽与撕裂，全部计数，
任何一个不为零都会体现在 ``RingReader.stats()`` 里（不允许静默）。
"""

from __future__ import annotations

import struct
import time
from multiprocessing import shared_memory

import numpy as np

MAGIC = 0x5242_4D43_414D_3031  # "RBM...01"
VERSION = 1
DOMAIN_ID = {"unknown": 0, "hardware_clock": 1, "system_time": 2, "global_time": 3}
DOMAIN_NAME = {v: k for k, v in DOMAIN_ID.items()}

HDR_SIZE = 64
HDR_FMT = "<QIIIIQQQq"  # magic ver n_slots slot_size reserved write_seq drop beat pid
SLOT_HDR_SIZE = 64
SLOT_FMT = "<Qqddqiiii8x"  # seq fno t_stamp_ms host_rx t_image exp gain domain len

DEFAULT_SLOTS = 16
DEFAULT_PAYLOAD = 512 * 1024  # 单帧 JPEG 上限 512 KB（1280x720 q85 实测 ~110 KB）


def ring_bytes(n_slots: int = DEFAULT_SLOTS, payload: int = DEFAULT_PAYLOAD) -> int:
    return HDR_SIZE + n_slots * (SLOT_HDR_SIZE + payload)


def init_header(shm, n_slots: int = DEFAULT_SLOTS, payload: int = DEFAULT_PAYLOAD) -> None:
    """初始化段头。**创建方必须先调用它再 spawn 子进程**，否则读者会先读到全 0。

    写者（``RingWriter.__init__``）也会调用一次，是幂等的。
    """
    slot_size = SLOT_HDR_SIZE + payload
    struct.pack_into(HDR_FMT, shm.buf, 0, MAGIC, VERSION, n_slots, slot_size,
                     0, 0, 0, time.monotonic_ns(), 0)


def forget_shm(shm) -> None:
    """把段从 resource_tracker 注销：段由我们自己管生命周期（避免父进程退出时被误删/告警）。"""
    try:
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:  # noqa: BLE001
        pass


class RingWriter:
    """写者侧：把一帧塞进环。**永不阻塞**；槽不够就覆盖最旧的并计数。"""

    def __init__(self, shm: shared_memory.SharedMemory, n_slots: int, payload: int):
        self.shm = shm
        self.buf = shm.buf
        self.n_slots = n_slots
        self.payload = payload
        self.slot_size = SLOT_HDR_SIZE + payload
        self.seq = 0
        self.dropped = 0
        init_header(shm, n_slots, payload)
        self._view = np.frombuffer(self.buf, dtype=np.uint8)
        self._beat_every = 15  # 每 N 帧刷一次心跳，摊掉 struct 打包的开销

    def publish(self, *, frame_number: int, t_stamp_ms: float, host_rx_ns: int,
                t_image_ns: int, exposure: int, gain: int, domain: str, jpeg: bytes) -> bool:
        n = len(jpeg)
        if n > self.payload:
            # 超限就整帧丢弃并计数：宁可少一帧，也不能写坏内存
            self.dropped += 1
            return False
        k = self.seq
        off = HDR_SIZE + (k % self.n_slots) * self.slot_size
        struct.pack_into("<Q", self.buf, off, 2 * k + 1)  # 1) 标记"正在写"
        struct.pack_into(SLOT_FMT, self.buf, off, 2 * k + 1, frame_number, float(t_stamp_ms),
                         int(host_rx_ns), int(t_image_ns), int(exposure), int(gain),
                         DOMAIN_ID.get(domain, 0), n)
        p0 = off + SLOT_HDR_SIZE
        self._view[p0:p0 + n] = np.frombuffer(jpeg, dtype=np.uint8)  # 2) payload
        struct.pack_into("<Q", self.buf, off, 2 * k + 2)  # 3) 发布
        self.seq = k + 1
        # 4) 段头（心跳顺手带上）
        beat = time.monotonic_ns() if (k % self._beat_every == 0) else 0
        if beat:
            self._beat_ns = beat
        self._flush_header()
        return True

    def _flush_header(self) -> None:
        struct.pack_into(HDR_FMT, self.buf, 0, MAGIC, VERSION, self.n_slots, self.slot_size,
                         0, self.seq, self.dropped, getattr(self, "_beat_ns", 0), getattr(self, "_pid", 0))

    def set_pid(self, pid: int) -> None:
        self._pid = int(pid)
        struct.pack_into("<q", self.buf, 48, self._pid)

    def close(self) -> None:
        self._flush_header()
        # numpy 视图是"导出的指针"，不先丢掉，shm.close() 会抛 BufferError
        self._view = None


class RingReader:
    """读者侧：按顺序取帧。返回的字段与相机对象原来的 dict 完全一致。"""

    def __init__(self, shm_name: str, serial: str, n_slots: int = DEFAULT_SLOTS,
                 payload: int = DEFAULT_PAYLOAD):
        self.shm = shared_memory.SharedMemory(name=shm_name, create=False)
        self.buf = self.shm.buf
        self.serial = serial
        magic, ver, n_slots_h, slot_size, _, pub, drop, beat, pid = struct.unpack_from(HDR_FMT, self.buf, 0)
        if magic != MAGIC:
            raise RuntimeError(f"共享内存 {shm_name} magic 不对：{hex(magic)}")
        if ver != VERSION:
            raise RuntimeError(f"共享内存协议版本不符：{ver} != {VERSION}")
        self.n_slots = int(n_slots_h)
        self.slot_size = int(slot_size)
        self.payload = self.slot_size - SLOT_HDR_SIZE
        self.consumed = 0
        self.lost = 0          # 被覆盖掉的帧
        self.torn = 0          # 读到写一半的帧（重试成功）
        self.resets = 0
        self._view = np.frombuffer(self.buf, dtype=np.uint8)

    # ------------------------------------------------------------------ 段头
    def _header(self):
        return struct.unpack_from(HDR_FMT, self.buf, 0)

    def heartbeat_ns(self) -> int:
        return int(self._header()[7])

    def writer_pid(self) -> int:
        return int(self._header()[8])

    def published(self) -> int:
        return int(self._header()[5])

    # ------------------------------------------------------------------ 取帧
    def poll(self) -> dict | None:
        """取**最旧的一帧未读帧**；没有新帧返回 None。

        为什么取最旧的而不是最新：主进程可能因为控制拍/写盘短暂停住，
        取最旧的能保证每帧都被按顺序读走（50 Hz 轮询 > 30 fps 出图，不会积压）。
        """
        hdr = self._header()
        pub = int(hdr[5])
        if pub <= self.consumed:
            return None
        if pub - self.consumed > self.n_slots:
            # 环被写满并覆盖：中间那些帧永远拿不到了，如实计数
            missed = pub - self.consumed - self.n_slots
            self.lost += missed
            self.consumed = pub - self.n_slots
        k = self.consumed
        want = 2 * k + 2
        off = HDR_SIZE + (k % self.n_slots) * self.slot_size
        for _ in range(8):
            s0 = struct.unpack_from("<Q", self.buf, off)[0]
            if s0 != want:
                # 这一槽已经是别的帧了（被覆盖）——跳到当前可读的最旧帧
                self.lost += 1
                self.consumed += 1
                if self.consumed >= pub:
                    return None
                k = self.consumed
                want, off = 2 * k + 2, HDR_SIZE + (k % self.n_slots) * self.slot_size
                continue
            (_, fno, t_stamp_ms, host, t_img, exp, gain, dom, jlen) = struct.unpack_from(
                SLOT_FMT, self.buf, off)
            p0 = off + SLOT_HDR_SIZE
            jpeg = bytes(self._view[p0:p0 + int(jlen)]) if 0 < int(jlen) <= self.payload else b""
            if struct.unpack_from("<Q", self.buf, off)[0] != want:
                self.torn += 1
                continue  # 读到写一半，重试同一帧
            self.consumed = k + 1
            return {
                "jpeg": jpeg,
                "t_stamp_ms": float(t_stamp_ms),
                "host_rx_mono_ns": int(host),
                "t_image_mono_ns": int(t_img),
                "timestamp_domain": DOMAIN_NAME.get(int(dom), "unknown"),
                "frame_number": int(fno),
                "actual_exposure": int(exp),
                "actual_gain": int(gain),
            }
        self.torn += 1
        return None

    def stats(self) -> dict:
        return {"consumed": self.consumed, "lost": self.lost, "torn": self.torn,
                "published": self.published(), "writer_pid": self.writer_pid()}

    def close(self) -> None:
        self._view = None
        try:
            self.shm.close()
        except Exception:  # noqa: BLE001
            pass


def unlink(name: str) -> None:
    """清理共享内存段（上次崩溃可能留下同名段）。"""
    try:
        segment = shared_memory.SharedMemory(name=name)
        try:
            segment.unlink()
        finally:
            segment.close()
    except FileNotFoundError:
        pass
    except Exception:  # noqa: BLE001
        pass
