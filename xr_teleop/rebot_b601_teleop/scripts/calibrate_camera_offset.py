#!/usr/bin/env python3
"""标定「相机时间戳 -> 主机单调时钟」的映射。

为什么不是加一个常数
--------------------
相机和主机是两个独立晶振，频率有 ppm 级差异。只加常数、忽略速率比，
跑几分钟就会漂掉几毫秒到几十毫秒。所以要拟合**线性**关系：

    t_host_s = A * t_cam_s + B

A 是速率比（同一时基时应为 1.000000±几个 ppm），B 是固定偏移（秒）。

判据是**去掉线性趋势后的残差**——它才是真正的对齐精度上限。

用法
----
    # 用真实录制数据标定
    python scripts/calibrate_camera_offset.py logs/session_xxx.h5

    # 把结果写回 HDF5 元数据
    python scripts/calibrate_camera_offset.py logs/session_xxx.h5 --write

    # 用合成数据自测算法（不需要相机/真机）
    python scripts/calibrate_camera_offset.py --selftest

前提：录制时必须带了 `host_rx_mono_ns`（见 camera.py）。若为 0 或缺失，
说明是用旧版本录的，需要重录。

跨度要够长
----------
时钟速率比是 ppm 级的量，拟合精度的量级是 ``σ / (√N · span)``
（σ = 取帧时刻抖动，N = 有效帧数，span = 录制时长）。以 σ=0.4 ms、
30 fps 为例：

    span=2.4 s  -> 误差约 2e-5   （几个 ppm 根本看不出来）
    span=40 s   -> 误差约 3e-7
    span=120 s  -> 误差约 1e-7

所以**判"是不是同一时基"要录几分钟**，不能只录十几秒就下结论。
偏移 B 是常数项，短录制也能测准；漂移项 A 才需要长跨度。

半段交叉验证（本工具会自动做）
----------------------------
实测发现：取帧抖动的 lag-1 自相关高达 +0.85（USB/驱动调度），**不是白噪声**。
相关噪声会让斜率估计产生远超理论值的偏差。所以要拿全段 A 和「前半 A、后半 A」
比：如果两半之差 ≥ 全段偏离 1 的量，说明那个"速率差"不可复现，是伪影，
用常数偏移就够了，不要去做 ppm 级标定。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py  # noqa: E402
import numpy as np  # noqa: E402


def fit(t_cam_ms: np.ndarray, t_host_ns: np.ndarray) -> dict:
    """最小二乘拟合 t_host_s = A * t_cam_s + B，返回系数与残差。

    t_cam_ms 是 RealSense 的帧时间戳，**单位毫秒**（RS2 API 如此；
    上游把它标成微秒是错的，差 1000 倍）。
    """
    x = np.asarray(t_cam_ms, dtype=np.float64) / 1e3  # 秒
    y = np.asarray(t_host_ns, dtype=np.float64) / 1e9  # 秒
    A, B = np.polyfit(x, y, 1)
    resid_ms = (y - (A * x + B)) * 1e3
    out = {
        "rate_ratio_A": float(A),
        "offset_B_s": float(B),
        "resid_std_ms": float(resid_ms.std()),
        "resid_max_ms": float(np.abs(resid_ms).max()),
        "n": int(len(x)),
        "span_s": float(x[-1] - x[0]),
        "mean_delta_ms": float(np.mean((y - x) * 1e3)),
    }
    # 抖动是否相关：相关噪声下斜率估计会偏，必须做半段交叉验证
    if len(resid_ms) > 3:
        out["resid_lag1_autocorr"] = float(np.corrcoef(resid_ms[:-1], resid_ms[1:])[0, 1])
    h = len(x) // 2
    if h > 20:
        out["A_half1"] = float(np.polyfit(x[:h], y[:h], 1)[0])
        out["A_half2"] = float(np.polyfit(x[h:], y[h:], 1)[0])
        out["A_half_diff"] = abs(out["A_half1"] - out["A_half2"])
    return out


def _s(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v)


def verdict(r: dict) -> str:
    dev = abs(r["rate_ratio_A"] - 1.0)
    half = r.get("A_half_diff")
    ac = r.get("resid_lag1_autocorr", 0.0)

    if half is not None and half >= dev:
        # 半段之间自己就对不上，说明全段那个偏离不可复现
        return (
            f"✅ 判定为**同一时基**：全段 A 偏离 1 的量 {dev:.1e}，"
            f"而两半之差 {half:.1e} ≥ 它（抖动自相关 {ac:+.2f} 导致斜率偏差）。\n"
            f"     → 只需一个常数偏移，不必做 ppm 级线性标定。"
            f"对齐残差 std {r['resid_std_ms']:.3f} ms 就是实际精度上限。"
        )
    if dev > 1e-5 and half is not None:
        return (
            f"⚠️ 速率比 {r['rate_ratio_A']:.9f} 偏离 1 且半段可复现（半段差 {half:.1e}）"
            f"——两路**确实不是**同一时基，必须用 (A, B) 线性映射并定期重标。"
        )
    if r["resid_std_ms"] < 1.0:
        return f"✅ 同一时基，残差 std {r['resid_std_ms']:.3f} ms —— 常数偏移即可"
    return f"⚠️ 同一时基，但残差 {r['resid_std_ms']:.1f} ms 偏大（USB/驱动延迟抖动）"


def calibrate_file(path: str, write: bool = False) -> bool:
    print(f"\n{'=' * 74}\n标定: {path}\n{'=' * 74}")
    try:
        f = h5py.File(path, "r" if not write else "r+")
    except OSError as e:
        print(f"❌ 无法打开（正在采集？HDF5 不允许边写边读）：{e}")
        return False

    with f:
        # 兼容两种布局：旧=一文件多 episode，新=一文件一 episode（数据在根）
        if "episodes" in f:
            eps = {n: f["episodes"][n].get("data", f["episodes"][n]) for n in sorted(f["episodes"])}
        elif "obs" in f:
            eps = {Path(path).stem: f}
        else:
            print("❌ 没找到 episode 数据")
            return False
        if not eps:
            print("❌ 没有 episode")
            return False

        ok = True
        results = {}
        for ep in sorted(eps):
            frames = eps[ep].get("obs/frames")
            if frames is None:
                print(f"{ep}: 没有相机数据，跳过")
                continue
            for cam in frames:
                cg = frames[cam]
                if "host_rx_mono_ns" not in cg:
                    print(f"{ep}/{cam}: 缺 host_rx_mono_ns（旧版本录的？），跳过")
                    ok = False
                    continue
                ts = cg["t_stamp_ms"][:]
                host = cg["host_rx_mono_ns"][:]
                m = (host > 0) & (ts > 0)
                if m.sum() < 50:
                    print(f"{ep}/{cam}: 有效样本太少 ({int(m.sum())})，跳过")
                    ok = False
                    continue
                # 同一帧会被连续多拍引用 -> 去重，只保留每个相机时间戳第一次出现
                ts_u, idx = np.unique(ts[m], return_index=True)
                host_u = host[m][idx]
                if len(ts_u) < 50:
                    print(f"{ep}/{cam}: 去重后样本太少，跳过")
                    ok = False
                    continue

                r = fit(ts_u, host_u)
                domains = {_s(cg["timestamp_domain"][i]) for i in range(len(cg["timestamp_domain"]))}
                print(f"\n{ep}/{cam}   时钟域={','.join(sorted(domains))}   样本={r['n']}  跨度={r['span_s']:.1f}s")
                print(f"  速率比 A = {r['rate_ratio_A']:.9f}   (1.000000000 表示同一时基)")
                print(f"  偏移   B = {r['offset_B_s']:+.6f} s")
                print(f"  原始时间戳差（含传输延迟）= {r['mean_delta_ms']:.2f} ms")
                print(f"  拟合残差 std = {r['resid_std_ms']:.3f} ms, max = {r['resid_max_ms']:.3f} ms")
                if "resid_lag1_autocorr" in r:
                    print(f"  残差 lag-1 自相关 = {r['resid_lag1_autocorr']:+.3f}"
                          + ("  (>0.3，抖动相关，斜率估计会偏，必须看半段一致性)" if r["resid_lag1_autocorr"] > 0.3 else ""))
                if "A_half_diff" in r:
                    print(f"  半段交叉验证: 前半 A={r['A_half1']:.9f}  后半 A={r['A_half2']:.9f}  "
                          f"差 {r['A_half_diff']:.2e}")
                print("  " + verdict(r))
                results[f"{ep}/{cam}"] = r

        if write and results:
            g = f.require_group("calibration")
            g.attrs["camera_timebase"] = json.dumps(results, ensure_ascii=False)
            print(f"\n已写回 {path}: /calibration/camera_timebase")
        elif results:
            print("\n（加 --write 可把结果写回 HDF5 元数据）")
        return ok


def selftest() -> int:
    """合成已知 A/B 的数据，验证拟合能恢复出来。"""
    print("自测：合成已知 offset 与 ppm 漂移的数据")
    rng = np.random.default_rng(0)
    n = 400
    t_cam_s = np.sort(rng.uniform(0, 120, n))  # 120 秒
    A_true, B_true = 1.0 + 3e-6, -12.5  # 3 ppm 漂移 + -12.5 s 偏移
    t_host_s = A_true * t_cam_s + B_true + rng.normal(0, 3e-4, n)  # 0.3 ms 抖动
    r = fit(t_cam_s * 1e3, t_host_s * 1e9)
    print(f"  A: 真值 {A_true:.9f} -> 拟合 {r['rate_ratio_A']:.9f}  (误差 {abs(r['rate_ratio_A'] - A_true):.2e})")
    print(f"  B: 真值 {B_true:+.6f} -> 拟合 {r['offset_B_s']:+.6f}  (误差 {abs(r['offset_B_s'] - B_true) * 1e6:.1f} us)")
    print(f"  残差 std {r['resid_std_ms']:.3f} ms (注入 0.3 ms)")
    ok = (
        abs(r["rate_ratio_A"] - A_true) < 1e-6
        and abs(r["offset_B_s"] - B_true) < 1e-3
        and abs(r["resid_std_ms"] - 0.3) < 0.05
    )
    print("自测结果:", "通过 ✅" if ok else "失败 ❌")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="标定相机时间戳 -> 主机时钟")
    ap.add_argument("path", nargs="?", help=".h5 文件")
    ap.add_argument("--write", action="store_true", help="把标定结果写回 HDF5")
    ap.add_argument("--selftest", action="store_true", help="用合成数据自测算法")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.path:
        ap.error("需要 .h5 路径，或用 --selftest")
    p = Path(args.path)
    if p.is_dir():
        files = sorted({str(x) for x in list(p.glob("*.h5")) + list(p.glob("*/*.h5"))})
        if not files:
            print(f"没找到 .h5 文件: {args.path}")
            return 1
        ok = True
        for fp in files:
            ok &= calibrate_file(fp, write=args.write)
        return 0 if ok else 1
    return 0 if calibrate_file(args.path, write=args.write) else 1


if __name__ == "__main__":
    raise SystemExit(main())
