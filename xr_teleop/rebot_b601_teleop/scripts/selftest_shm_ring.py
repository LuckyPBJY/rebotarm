#!/usr/bin/env python3
"""共享内存帧环的无锁协议自测（**不需要相机、不需要机械臂**）。

要证明三件事：
  1. 不撕裂：读者永远读不到写一半的帧（payload 前缀必须与帧号自洽）
  2. 不乱序/不重复：读者拿到的帧号严格递增
  3. 溢出如实计数：写者覆盖旧帧时，读者算出的"丢了多少帧"必须准确

用法::

    python scripts/selftest_shm_ring.py
    python scripts/selftest_shm_ring.py --frames 5000 --poll-us 500
    python scripts/selftest_shm_ring.py --slow-reader      # 故意慢读，验证溢出计数
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rebot_b601_teleop.shm_frames import (  # noqa: E402
    DEFAULT_PAYLOAD,
    DEFAULT_SLOTS,
    RingReader,
    RingWriter,
    forget_shm,
    init_header,
    ring_bytes,
    unlink,
)


def _tag(fno: int) -> bytes:
    return ("%08d:" % fno).encode() * 8


def _writer(shm_name, n_slots, payload, n_frames, interval_us, done):
    shm = shared_memory.SharedMemory(name=shm_name, create=False)
    w = RingWriter(shm, n_slots, payload)
    for i in range(n_frames):
        body = _tag(1000 + i) + bytes([i % 251]) * (2048 + (i % 97) * 251)
        w.publish(frame_number=1000 + i, t_stamp_ms=float(i), host_rx_ns=10_000_000 + i,
                  t_image_ns=1_000_000 + i, exposure=-1, gain=-1,
                  domain="global_time", jpeg=body)
        if interval_us:
            time.sleep(interval_us / 1e6)
    w.close()
    shm.close()
    done.set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--slots", type=int, default=DEFAULT_SLOTS)
    ap.add_argument("--poll-us", type=int, default=2000, help="读者轮询间隔（微秒）")
    ap.add_argument("--writer-us", type=int, default=10000,
                    help="写者每帧间隔（微秒）；默认 10ms=100fps（比相机快 3 倍）")
    ap.add_argument("--slow-reader", action="store_true", help="读者故意很慢")
    ap.add_argument("--read-gap-ms", type=float, default=0.0,
                    help="模拟主进程两次取帧之间要干活：每次取到帧后固定停这么久")
    args = ap.parse_args()
    if args.slow_reader:
        args.read_gap_ms = 20.0   # 50 Hz 取帧 < 100 Hz 写帧 -> 必然溢出

    name = "rbm_ring_selftest_%d" % os.getpid()
    unlink(name)
    shm = shared_memory.SharedMemory(name=name, create=True,
                                     size=ring_bytes(args.slots, DEFAULT_PAYLOAD))
    init_header(shm, args.slots, DEFAULT_PAYLOAD)
    forget_shm(shm)
    ctx = mp.get_context("spawn")
    done = ctx.Event()
    proc = ctx.Process(target=_writer, args=(name, args.slots, DEFAULT_PAYLOAD,
                                             args.frames, args.writer_us, done), daemon=True)
    proc.start()

    rd = RingReader(name, "selftest", args.slots, DEFAULT_PAYLOAD)
    got = []
    bad = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < 90:
        f = rd.poll()
        if f is None:
            if done.is_set():
                break
            time.sleep(args.poll_us / 1e6)
            continue
        if not f["jpeg"].startswith(_tag(f["frame_number"])):
            bad += 1
        got.append(f["frame_number"])
        if args.read_gap_ms:
            time.sleep(args.read_gap_ms / 1e3)

    proc.join(timeout=5)
    st = rd.stats()
    rd.close()
    try:
        shm.close()
        shm.unlink()
    except Exception:  # noqa: BLE001
        pass

    monotonic = all(b > a for a, b in zip(got, got[1:]))
    dup = len(got) - len(set(got))
    expect_lost = args.frames - len(got)
    print("\n" + "=" * 62)
    print("写者发布      %d 帧（环 %d 槽）" % (args.frames, args.slots))
    print("读者收到      %d 帧" % len(got))
    print("★ 帧号乱序/重复  %s" % ("无" if (monotonic and dup == 0)
                                    else "有！乱序=%s 重复=%d" % (not monotonic, dup)))
    print("★ 撕裂/损坏帧    %d（应为 0）" % bad)
    print("★ 溢出丢帧       %d（读者算出来的）" % st["lost"])
    print("  未被读走的      %d" % expect_lost)
    print("  撕裂重试次数    %d" % st["torn"])
    ok = (bad == 0) and monotonic and dup == 0
    # 正常情况下读者（2ms 轮询 = 500Hz）必然跟得上 100fps 的写者 -> 不该丢
    if not args.slow_reader and st["lost"] != 0:
        ok = False
        print("  ❌ 读者跟得上时不该丢帧，却丢了 %d 帧" % st["lost"])
    if args.slow_reader and st["lost"] == 0:
        ok = False
        print("  ❌ 慢读者本该丢帧（写 100fps、读 50fps），却没报告丢帧——溢出计数有问题")
    if abs(st["lost"] - expect_lost) > args.slots:
        ok = False
        print("  ❌ 溢出计数不符：st.lost=%d 期望约 %d" % (st["lost"], expect_lost))
    print("=" * 62)
    print("自测结果:", "通过 ✅" if ok else "失败 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
