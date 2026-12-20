#!/usr/bin/env python3
"""标定「相机曝光时刻 → 主机时钟」的绝对延迟（相机↔机器人对齐的最后一块）。

背景
----
之前已经测出：相机帧从**被主机收到**那一刻算起，对齐精度是 0.3 ms
（见 `calibrate_camera_offset.py`）。但那只是"取帧时刻"。
真正决定视觉-动作配对的是：**这一帧拍到的是哪个时刻的场景**。

    曝光时刻 T_exp  --USB/驱动-->  主机收到 host_rx
                                  L = host_rx - T_exp  ← 本脚本要测的就是它

因为相机和主机的**时钟 epoch 不同**，单看两者的时间戳差没法把这个 L
从"epoch 差"里分离出来。所以必须引入一个**外部物理事件**：
让机械臂快速摆动，同时在两路信号里找同一个运动事件。

方法
----
1. 让 J1（底座，视觉变化最大、力矩余量最足）做一串**间隔随机**的往复摆动
   —— 间隔随机是为了避免周期性造成的相关峰混淆
2. 高频记录关节速度 |v(t)|（主机单调时钟）
3. 相机每帧记录：帧时间戳、主机收到时刻、以及一小块 ROI 的灰度图
4. 视觉运动能量 = 相邻帧 ROI 的帧间差
5. 对每个候选延迟 L，计算 visual_energy[k] 与 |v(host_rx[k] - L)| 的相关系数，
   取相关性最大的 L

输出：L（毫秒），以及相关系数曲线（用于判断结果可不可信）。

用法：
    python scripts/calibrate_camera_robot_latency.py
    python scripts/calibrate_camera_robot_latency.py --cycles 8 --amplitude-deg 15
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402
from rebot_b601_teleop.camera import RealSenseCamera  # noqa: E402
from rebot_b601_teleop.interface import RebotB601DMInterface  # noqa: E402
from rebot_b601_teleop.reference_shaper import JointReferenceShaper  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "logs"


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def build_schedule(rng: np.random.Generator, cycles: int, amp: float, move_time: float):
    """生成 [(t_start, t_end, q_from, q_to)] 的往复计划，停顿时长随机。"""
    segs = []
    t = 0.0
    for _ in range(cycles):
        segs.append((t, t + move_time, amp, -amp))
        t += move_time + float(rng.uniform(0.35, 1.0))
        segs.append((t, t + move_time, -amp, amp))
        t += move_time + float(rng.uniform(0.35, 1.0))
    return segs, t


def target_at(sched, t, q_home, jidx: int = 0):
    """只摆动 jidx 这一个关节。

    注意：早期版本写成 ``q_home + a``（a 是标量），NumPy 会把它广播到**全部 6 个关节**，
    等于命令整条手臂一起摆，力矩自然爆表。这里必须构造只改一个分量的向量。
    """
    def apply(val: float):
        q = q_home.copy()
        q[jidx] = q_home[jidx] + val
        return q

    for t0, t1, a, b in sched:
        if t < t0:
            return apply(a)
        if t <= t1:
            s = (t - t0) / max(t1 - t0, 1e-9)
            return apply(a + min_jerk(s) * (b - a))
    return apply(sched[-1][3])


def correlate(vis: np.ndarray, t_vis_ns: np.ndarray, t_joint: np.ndarray,
              v_joint: np.ndarray, lags_ms: np.ndarray):
    """返回每个候选延迟对应的相关系数。"""
    out = []
    for L_ms in lags_ms:
        t_query = (t_vis_ns - L_ms * 1e6) * 1e-9
        v_at = np.interp(t_query, t_joint, v_joint)
        if np.std(v_at) < 1e-9 or np.std(vis) < 1e-9:
            out.append(0.0)
            continue
        out.append(float(np.corrcoef(vis, v_at)[0, 1]))
    return np.array(out)


class CameraPump:
    """相机放进独立线程：``update_frames()`` 会阻塞到下一帧，放在主循环里
    会把关节采样率拖到相机帧率（30 Hz）。"""

    def __init__(self, cam, serial: str):
        self.cam = cam
        self.serial = serial
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="camera-pump", daemon=True)

    def _run(self):
        while not self.stop.is_set():
            self.cam.update_frames()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=2.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="相机↔机器人绝对延迟标定")
    ap.add_argument("--port", default=config.DEFAULT_ARM_PORT)
    ap.add_argument("--arm-vlim", type=float, default=1.6)
    ap.add_argument("--speed-margin", type=float, default=0.5)
    ap.add_argument("--amplitude-deg", type=float, default=15.0)
    ap.add_argument("--move-time", type=float, default=0.35)
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--joint", default="joint1",
                    help="用哪个关节做可见摆动。J1 视觉最强但会加速整条手臂、"
                         "把肘/腕的力矩带起来；J5 只动末端，对上游扰动小")
    ap.add_argument("--rate", type=float, default=150.0)
    ap.add_argument("--roi", default="0,0.45,0.15,0.85", help="ROI 归一化 x0,x1,y0,y1")
    ap.add_argument("--abort-frac", type=float, default=0.85)
    args = ap.parse_args()

    peak = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])
    abort_lim = peak * args.abort_frac
    amp = np.radians(args.amplitude_deg)
    if args.joint not in config.ARM_JOINT_NAMES:
        ap.error(f"未知关节 {args.joint}")
    jidx = config.ARM_JOINT_NAMES.index(args.joint)

    cam = RealSenseCamera(serial=config.DEFAULT_CAMERA_SERIAL,
                          width=config.DEFAULT_CAMERA_WIDTH, height=config.DEFAULT_CAMERA_HEIGHT,
                          fps=config.DEFAULT_CAMERA_FPS, enable_compression=False)
    cam.start()
    dev = RebotB601DMInterface(port=args.port, arm_vlim=args.arm_vlim)
    dev.connect()
    time.sleep(0.3)
    q_home = np.array([dev.read_arm_positions() for _ in range(10)]).mean(axis=0)
    g0 = dev.read_gripper_position()
    print(f"起点(deg): {np.degrees(q_home).round(2).tolist()}")

    # 力矩中止阈值改成**自适应**：先测静置基线，再按"基线 + 余量"设阈值。
    # 原因：某些姿态下重力负载本身就接近电机峰值额定（实测 J3 静态就有 5~6 N·m），
    # 用固定比例当阈值会在机械臂根本没动的时候就误报中止。
    # 上限仍卡在电机峰值额定，不允许超过。
    base_tau = None
    margin = 4.0

    rng = np.random.default_rng(1)
    sched, total = build_schedule(rng, args.cycles, amp, args.move_time)
    print(f"计划：{args.cycles} 个往复，总时长约 {total:.1f}s，摆动幅度 ±{args.amplitude_deg}°（J1）")

    v, a, j = config.shaper_limits(args.arm_vlim * args.speed_margin)
    shaper = JointReferenceShaper(v, a, j, omega=config.SHAPER_OMEGA)
    shaper.reset(q_home)

    joint = {"t": [], "q": [], "v": [], "tau": []}
    frames = {"t_stamp_ms": [], "host_ns": [], "roi": []}
    x0, x1, y0, y1 = [float(x) for x in args.roi.split(",")]
    seen_ts = set()
    aborted = False
    dt_nom = 1.0 / args.rate
    next_t = time.monotonic()
    prev_loop = None

    try:
        dev.enable(initial_vlim=0.05)
        time.sleep(0.3)
        # 关键：使能过程本身要 1~2 秒（mode_pos_vel 逐个电机 sleep），
        # 这期间电机失能、手臂在重力下垂。所以必须**使能后重新读一次**，
        # 否则拿使能前的旧位姿当目标，手腕会带着位置误差、力矩虚高。
        q_home = dev.read_arm_positions().copy()
        g0 = dev.read_gripper_position().copy()
        shaper.reset(q_home)
        print(f"使能后基准(deg): {np.degrees(q_home).round(2).tolist()}")

        hold = []
        for _ in range(60):
            dev.send(q_home, g0)
            _, _, tau = dev.read_state()
            hold.append(np.abs(tau[:6]))
            time.sleep(0.02)
        base_tau = np.median(np.array(hold), axis=0)
        abort_lim = np.minimum(base_tau + margin, peak)
        print("     静置力矩基线(N·m): " + str(np.round(base_tau, 2).tolist()))
        print("     -> 中止阈值(N·m):   " + str(np.round(abort_lim, 2).tolist())
              + f"  （基线 + {margin}，上限为峰值额定）")
        if base_tau.max() > 3.0:
            print("     ⚠️ 有静态负载超过 3 N·m：这个姿态对电机不友好，")
            print("        长时间采集建议把机械臂摆得更折叠一些。")
        with CameraPump(cam, cam.serial):
            t_start = time.monotonic()
            print(f"摆动中 ...（计划 {total:.1f}s，观察是否顺畅）")
            while True:
                t_rel = time.monotonic() - t_start
                if t_rel > total + 0.6:
                    print(f"  计划走完（t_rel={t_rel:.1f}s）")
                    break
                q_ref = target_at(sched, t_rel, q_home, jidx)
                now = time.monotonic()
                dt = dt_nom if prev_loop is None else (now - prev_loop)
                prev_loop = now
                q_one = q_ref.copy()
                q_cmd = shaper.step(q_one, dt)
                dev.send(q_cmd, g0)
                pos, vel, tau = dev.read_state()

                joint["t"].append(time.monotonic_ns() * 1e-9)
                joint["q"].append(np.asarray(pos[:6]))
                joint["v"].append(np.asarray(vel[:6]))
                joint["tau"].append(np.asarray(tau[:6]))
                if np.any(np.abs(tau[:6]) > abort_lim):
                    bad = int(np.argmax(np.abs(tau[:6]) > abort_lim))
                    print(f"  !! J{bad+1} 力矩 {abs(tau[bad]):.2f} N·m 超限，立即失能中止 !!")
                    aborted = True
                    break

                # 只取"新"帧；相机在独立线程里跑
                fr = cam.get_frames().get(cam.serial)
                if fr and fr["t_stamp_ms"] not in seen_ts:
                    seen_ts.add(fr["t_stamp_ms"])
                    H, W = fr["color"].shape[:2]
                    sub = fr["color"][int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
                    small = cv2.resize(cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY), (160, 90),
                                       interpolation=cv2.INTER_AREA)
                    frames["t_stamp_ms"].append(float(fr["t_stamp_ms"]))
                    frames["host_ns"].append(int(fr["host_rx_mono_ns"]))
                    frames["roi"].append(small)

                next_t += dt_nom
                slp = next_t - time.monotonic()
                if slp > 0:
                    time.sleep(slp)
                elif time.monotonic() - next_t > 4 * dt_nom:
                    next_t = time.monotonic()
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C")
    finally:
        try:
            for _ in range(30):
                dev.send(q_home, g0)
                time.sleep(0.01)
        except Exception:  # noqa: BLE001
            pass
        dev.disable()
        dev.close()
        cam.stop()

    tj = np.array(joint["t"])
    vj = np.abs(np.array(joint["v"])[:, jidx])
    if len(frames["roi"]) < 20 or len(tj) < 50:
        print(f"\n❌ 样本不足（关节 {len(tj)}，相机 {len(frames['roi'])}），无法标定")
        return 1

    roi = np.array(frames["roi"], dtype=np.float32)
    vis = np.abs(np.diff(roi, axis=0)).mean(axis=(1, 2))
    t_vis_ns = np.array(frames["host_ns"][1:], dtype=np.float64)
    t_vis_ms = np.array(frames["t_stamp_ms"], dtype=np.float64)
    print(f"\n关节样本 {len(tj)} @ {(len(tj)-1)/(tj[-1]-tj[0]):.0f} Hz；"
          f"相机有效帧 {len(vis)}，跨度 {(t_vis_ms[-1]-t_vis_ms[0])/1e3:.1f}s")
    print(f"视觉运动能量: 均值 {vis.mean():.2f} 最大 {vis.max():.2f}"
          f"（若最大值与均值接近，说明画面里机械臂不明显或没动）")

    lags = np.arange(-60.0, 120.0, 1.0)
    cc = correlate(vis, t_vis_ns, tj, vj, lags)
    best = float(lags[int(np.argmax(cc))])
    print(f"\n最优延迟 L = {best:.0f} ms   峰值相关系数 {cc.max():.3f}")
    print("相关系数曲线（每 10 ms 取一点）:")
    for i in range(0, len(lags), 10):
        bar = "#" * int(max(cc[i], 0) * 40)
        print(f"  {lags[i]:+6.0f} ms  {cc[i]:+.3f}  {bar}")

    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"latency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(fn, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t_host_s", "J1_pos", "J1_vel", "J1_tau"])
        for i in range(len(tj)):
            w.writerow([f"{tj[i]:.6f}", f"{joint['q'][i][0]:.6f}",
                        f"{joint['v'][i][0]:.6f}", f"{joint['tau'][i][0]:.6f}"])
    print(f"\n已保存 {fn}")
    print("\n判读：")
    print(f"  - L 就是「主机收到帧的时刻」比「这一帧曝光时刻」晚了多少。")
    print(f"  - 数据配对时应使用 t_exposure = host_rx - {best:.0f} ms。")
    print(f"  - 峰值相关系数应明显高于曲线两侧；若整个曲线都很平，说明画面里")
    print( "    机械臂运动不显著，需要加大幅度或把 ROI 调到机械臂上。")
    return 1 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
