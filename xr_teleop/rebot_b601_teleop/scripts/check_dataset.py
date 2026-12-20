#!/usr/bin/env python3
"""HDF5 采集数据的质量闸门。

采集质量必须可量化——否则你会在训练失败时才发现数据有问题。
本脚本不训练、不改数据，只做体检并给出可用样本量。

用法：
    python scripts/check_dataset.py logs/session_20261004_123456.h5
    python scripts/check_dataset.py logs/          # 目录下所有 .h5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from rebot_b601_teleop import config  # noqa: E402

WARN = "⚠️"
BAD = "❌"
OK = "✅"


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """把布尔掩码切成连续 True 段 [(start, end_exclusive), ...]。"""
    out = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _s(v) -> str:
    """h5py 读 vlen 字符串返回 bytes，统一解码成 str。"""
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v)


def _check_paired_only(name: str, d: h5py.Group) -> tuple[list[str], dict]:
    """Audit paired values and optional real timestamps; never invent a rate."""
    from rebot_b601_teleop.recording_layout import STATE_FIELDS
    issues = []
    n = len(d['obs/joints/qpos'])
    info = {'name': name, 'n': n, 'paired_only': True, 'timing_available': False,
            'runtime_flags_available': False, 'usable_frames': n,
            'usable_segments': int(n > 0)}
    print(f"\n{name}: {n} 帧（仅配对数据）")
    if 't_mono_ns' in d:
        stamps = d['t_mono_ns']
        if not isinstance(stamps, h5py.Dataset) or stamps.shape != (n,) or stamps.dtype != np.dtype('int64'):
            issues.append('t_mono_ns 应为与配对行数一致的 int64 一维数组')
        else:
            info['timing_available'] = True
            t = stamps[:]
            intervals = np.diff(t)
            if np.any(t <= 0) or np.any(intervals <= 0):
                issues.append('配对时间戳不是正值或非严格单调')
            elif n > 1:
                span = float(t[-1] - t[0]) / 1e9
                median_ns = float(np.median(intervals))
                info.update(duration_s=span, rate_hz=(n-1)/span,
                            interval_p50_ms=median_ns/1e6,
                            max_row_gap_ms=float(intervals.max())/1e6,
                            long_gap_count=int(np.count_nonzero(intervals > 3*median_ns)))
                print(f"  实际配对时间跨度 {span:.3f} s，保留行率 {info['rate_hz']:.2f} Hz，"
                      f"间隔中位数 {info['interval_p50_ms']:.2f} ms，最大 {info['max_row_gap_ms']:.2f} ms")
                if info['long_gap_count']:
                    issues.append(f"配对记录存在{info['long_gap_count']}处长间隔（超过中位间隔3倍）")
            else:
                print('  配对时间戳已保存；不足两行，无法统计行间隔')
        print('  仅有配对行时间戳：不推算原始相机漏帧数或逐相机/状态时间差')
    else:
        print("  未保存时间字段：不评估帧率、漏帧、时间间隔或时间对齐；不推算时间戳")
    for path, (size, _) in STATE_FIELDS.items():
        if path not in d or not isinstance(d[path], h5py.Dataset) or d[path].shape != (n, size):
            issues.append(f'{path} 缺失或形状不是 ({n}, {size})')
    for cam in ('base_camera', 'wrist_camera'):
        path = 'obs/images/' + cam
        if path not in d or not isinstance(d[path], h5py.Dataset) or d[path].shape != (n,):
            issues.append(f'{path} 缺失或行数不一致')
        else:
            empty = sum(len(payload) == 0 for payload in d[path])
            if empty:
                issues.append(f'{cam} 空 JPEG {empty} 帧')
            print(f"  相机 {cam}: {len(d[path])} 帧，空 JPEG {empty} 帧")
    if issues:
        print(f"  {BAD} " + '；'.join(issues))
        return issues, info
    if not n:
        issues.append('空 episode')
        print(f"  {BAD} 空 episode")
        return issues, info
    for path in STATE_FIELDS:
        if not np.isfinite(d[path][:]).all():
            issues.append(f'{path} 存在 NaN/Inf')
    for group in ('obs', 'action'):
        q = d[group + '/joints/qpos'][:]
        eef = d[group + '/eef'][:]
        if not set(np.unique(q[:, -1])) <= {0., 1.}:
            issues.append(f'{group} 夹爪含非0/1值')
        if not np.array_equal(q[:, -1], eef[:, -1]):
            issues.append(f'{group} 关节与末端的夹爪值不一致')
    for field in ('qvel', 'qtau'):
        if np.any(d['obs/joints/' + field][:, -1] != 0):
            issues.append(f'obs/joints/{field} 夹爪占位不是0')
    ag = d['action/joints/qpos'][:, -1]
    info['gripper'] = {'binary': True, 'switches': int(np.count_nonzero(np.diff(ag))),
                       'open_frac': float(np.mean(ag == 0)), 'shut_frac': float(np.mean(ag == 1))}
    print(f"  夹爪二值: 0=张开、1=闭合；意图切换{info['gripper']['switches']}次")
    aq, oq = d['action/joints/qpos'][:, :6], d['obs/joints/qpos'][:, :6]
    valid = np.isfinite(aq).all(axis=1) & np.isfinite(oq).all(axis=1)
    if valid.any():
        p95 = np.percentile(np.degrees(np.abs(aq[valid] - oq[valid])), 95, axis=0)
        info['action_obs_joint_p95_deg'] = p95.tolist()
        print('  整形前目标到实测关节偏差 P95(deg): ' +
              ' '.join(f'J{i+1}:{value:.2f}' for i, value in enumerate(p95)))
    ap, op = d['action/eef'][:, :3], d['obs/eef'][:, :3]
    valid = np.isfinite(ap).all(axis=1) & np.isfinite(op).all(axis=1)
    if valid.any():
        error = np.linalg.norm(ap[valid] - op[valid], axis=1) * 1000
        info['action_obs_position_p95_mm'] = float(np.percentile(error, 95))
        print(f"  目标到实测偏差（含整形与执行）: 均值{error.mean():.1f} mm，"
              f"P95 {np.percentile(error,95):.1f} mm（全部记录行）")
    print('  ' + (f'{OK} 已保存数据检查通过' if not issues else f'{BAD} ' + '；'.join(issues)))
    return issues, info


def check_episode(name: str, g: h5py.Group) -> tuple[list[str], dict]:
    issues: list[str] = []
    # 兼容两种布局：旧=一文件多 episode（数据在 g["data"]），新=一文件一 episode（数据在根）
    d = g["data"] if "data" in g else g
    if 'dt' not in d and 'obs/joints/qpos' in d:
        return _check_paired_only(name, d)
    joints = 'obs/joints' if 'obs/joints/qpos' in d else 'obs'
    eef_pos = ('obs/eef' if 'obs/eef' in d and isinstance(d['obs/eef'], h5py.Dataset) else
               'obs/eef/qpos' if 'obs/eef/qpos' in d else
               'obs/eef/pos' if 'obs/eef/pos' in d else 'obs/ee_pos')
    action_joints = 'action/joints/qpos' if 'action/joints/qpos' in d else 'action/qpos'
    action_eef = ('action/eef' if 'action/eef' in d and isinstance(d['action/eef'], h5py.Dataset) else
                  'action/eef/qpos' if 'action/eef/qpos' in d else 'action/ee_pos')
    t = d["t_mono_ns"][:]
    dt = d["dt"][:]
    n = len(t)
    # 时长以采集时间戳为准（墙钟 duration_s 只做参考，会受到写入速度影响）
    duration = (t[-1] - t[0]) / 1e9 if n > 1 else 0.0
    info: dict = {"name": name, "n": n, "task": g.attrs.get("task_text", "?")}

    print(f"\n{'─' * 74}")
    print(f"{name}   任务={g.attrs.get('task_text', '?')!r}   "
          f"success={bool(g.attrs.get('success', False))}  aborted={bool(g.attrs.get('aborted', False))}")
    sts = g.attrs.get("sample_time_source")
    if sts is not None:
        sts = _s(sts)
        mark = OK if sts == "camera_stamp" else WARN
        print(f"  曝光时刻基准 = {sts} {mark}"
              + ("（相机硬件时间戳，负载无关）" if sts == "camera_stamp"
                 else "（host_rx−常数 回退：精度约 ±20 ms，别和 camera_stamp 的集混训）"))
    # 夹爪在不在控制回路里（不在的话 action/gripper 那一维是实测值，不是意图）
    try:
        # 优先读每集开始重抓的 controller_live（热调参后仍准确）；
        # 老数据集没有这个 attr 才退回会话级 controller。
        ctl_raw = g.attrs.get("controller_live")
        if ctl_raw is None:
            ctl_raw = g.attrs.get("controller", "{}")
        ctl = json.loads(ctl_raw)
        grip = ctl.get("gripper", {})
        if grip:
            print(f"  夹爪：in_loop={grip.get('in_loop')}  kp={grip.get('kp')}  "
                  f"接触={grip.get('contact_tau_nm')} N·m/{grip.get('contact_debounce_s')} s  "
                  f"夹持={grip.get('contact_torque_nm')} N·m")
        if grip and grip.get("in_loop") is False:
            print(f"  {WARN} 夹爪**不在控制回路里**"
                  f"（motor_enabled={grip.get('motor_enabled')}）——"
                  "action/gripper 那一维是实测值，训练时应当 mask 掉")
            info["gripper_in_loop"] = False
    except (ValueError, TypeError):
        pass
    print(f"  {n} 帧, {duration:.2f} s (墙钟 {g.attrs.get('duration_s', 0.0):.2f} s)")
    raw_states = len(g['streams/state/t_mono_ns']) if 'streams/state/t_mono_ns' in g else 0
    if 'streams/images' in g:
        counts = {s:len(c) for s,c in g['streams/images'].items()}
        print(f"  全局时间线：原始状态 {raw_states} 拍，原始相机 {counts}；上面的 {n} 行仅为派生配对视图")
    elif 'streams/cameras' in g:
        counts = {s:len(c['jpeg']) for s,c in g['streams/cameras'].items()}
        print(f"  全局时间线：原始状态 {raw_states} 拍，原始相机 {counts}；上面的 {n} 行仅为派生配对视图")
    if n == 0:
        if raw_states:
            issues.append("派生配对视图为空，需从 streams/timeline 读取原始数据")
            print(f"  {WARN} 派生配对视图为空，原始状态仍有 {raw_states} 拍；不等于空 episode")
        else:
            issues.append("空 episode")
            print(f"  {BAD} 空 episode")
        return issues, info

    # 1) 时间戳单调
    if not np.all(np.diff(t) > 0):
        issues.append("时间戳非严格单调")
        print(f"  {BAD} 时间戳非严格单调（{int(np.sum(np.diff(t) <= 0))} 处）")
    else:
        print(f"  {OK} 时间戳严格单调")

    # 2) 采样间隔
    #    schema 1.1 起：一行 = 相机的一张新图 -> dt 是**相机真实帧间隔**（本身会波动）
    #    旧数据（sample_source 缺省=control）：一行 = 一拍控制 -> dt 是控制周期
    mean_dt, std_dt = float(np.mean(dt)), float(np.std(dt))
    rate = 1.0 / max(mean_dt, 1e-9)
    info["rate_hz"] = rate
    node = g
    while not isinstance(node, h5py.File):
        node = node.parent
    nominal = float(node.attrs.get("control_rate_hz", 0.0)) or 0.0
    source = str(node.attrs.get("sample_source", "camera" if "obs/frames" in d or "obs/images" in d else "control"))
    print(f"  样本间隔 dt: 均值 {mean_dt * 1000:.2f} ms ({rate:.1f} Hz), "
          f"标准差 {std_dt * 1000:.2f} ms, 最大 {dt.max() * 1000:.1f} ms")
    if source == "camera":
        # 行率就是相机真实帧率，拿控制标称频率去卡它是错的判据
        print(f"  采样节拍 = 相机新帧（触发相机 {node.attrs.get('camera_trigger', '?')}）"
              f"，控制标称 {nominal:.0f} Hz 不适用于行率")
        if rate < 10:
            issues.append(f"采样率只有 {rate:.1f} Hz")
            print(f"  {BAD} 采样率过低——相机是不是没在正常出图？")
    elif nominal:
        print(f"  标称 {nominal:.0f} Hz -> 实际 {rate:.1f} Hz ({rate / nominal * 100:.0f}%)")
        if rate < 0.9 * nominal:
            issues.append(f"实际控制频率只有标称的 {rate / nominal * 100:.0f}%")
            print(f"  {BAD} 控制循环没跑满（检查可视化开销/日志线程）")
    if std_dt > 0.2 * mean_dt:
        issues.append(f"采样间隔抖动大（std/mean={std_dt / mean_dt:.2f}）")
        print(f"  {WARN} 采样间隔抖动偏大（std/mean={std_dt / mean_dt:.2f}）")
    if dt.max() > 3 * mean_dt:
        issues.append(f"存在长卡顿 {dt.max() * 1000:.0f} ms")
        print(f"  {WARN} 存在长卡顿 {dt.max() * 1000:.0f} ms")

    # 2b) 状态/图像时刻偏移：这一行的关节状态取自哪一拍，跟图像曝光差多少
    #     相机新帧驱动时，取的是离图像最近的那一拍 -> |偏移| 必 ≤ 半个控制周期
    if "t_state_mono_ns" in d and ("obs/frames" in d or "obs/images" in d):
        t_state = d["t_state_mono_ns"][:]
        for cam in d["obs/images"] if 'obs/images' in d else d['obs/frames']:
            if 'obs/images' in d:
                indices=g['timeline/paired_view/'+cam][:]
                cap=g['timeline/images/'+cam+'/t_capture_mono_ns'][:][indices]
            else:
                cap = d["obs/frames"][cam]["t_capture_mono_ns"][:]
            v = (cap > 0) & (t_state > 0)
            if v.sum() < 10:
                continue
            off = (t_state[v] - cap[v]) / 1e6  # ms，正 = 状态比图像晚采
            info["state_img_offset_ms"] = float(off.mean())
            p95 = float(np.percentile(np.abs(off), 95))
            mx = float(np.abs(off).max())
            extra = "（最大那几个一般是 episode 起步，历史还没攒够）" if mx > p95 * 1.5 else ""
            print(f"    状态/图像时刻偏移 ({cam}): 均值 {off.mean():+.2f} ms, "
                  f"|P95| {p95:.2f} ms, |最大| {mx:.2f} ms{extra}")
            if p95 > 12:
                issues.append(f"{cam} 状态/图像对齐 P95 {p95:.1f} ms")
                print(f"  {WARN} 状态和图像对不齐（P95 {p95:.1f} ms > 半个控制周期）")

    # 3) 事件标记与可用段
    if 'flags/clutch_active' in d and 'flags/frozen' in d and 'flags/returning' in d:
        clutch = d["flags/clutch_active"][:].astype(bool)
        frozen = d["flags/frozen"][:].astype(bool)
        returning = d["flags/returning"][:].astype(bool)
        usable = clutch & ~frozen & ~returning
        selection_known = True
    else:
        usable = np.ones(n, dtype=bool)
        selection_known = False
        info['runtime_flags_available'] = False
    segs = _segments(usable)
    seg_lens = [e - s for s, e in segs]
    keep = [l for l in seg_lens if l >= int(0.5 / mean_dt)]  # 至少 0.5 s 的段
    info["usable_frames"] = int(np.sum(keep))
    info["usable_segments"] = len(keep)
    if selection_known:
        print(f"  标记: 离合器接合 {clutch.mean() * 100:.1f}%  冻结 {frozen.mean() * 100:.1f}%  "
              f"回零 {returning.mean() * 100:.1f}%")
    else:
        print("  未保存运行标志：对全部记录行统计，不按跟随/冻结状态筛选")
    label = "过滤后可训练" if selection_known else "全记录统计窗口（未判定示范有效性）"
    print(f"  {label}: {len(keep)} 段 / {int(np.sum(keep))} 帧 "
          f"({np.sum(keep) / max(n, 1) * 100:.1f}%)")
    if not keep:
        issues.append("过滤后没有可训练片段")
        print(f"  {BAD} 过滤后没有可训练片段（是不是没接合离合器就开始录了？）")

    # 4) 动作平滑度（这才是结构振动的间接指标）
    aq = d[action_joints][:]
    if action_joints == 'action/joints/qpos':
        aq = aq[:,:6]
    jerk = np.abs(np.diff(aq, axis=0)) / np.maximum(dt[1:, None], 1e-6)
    p99 = float(np.percentile(jerk, 99))
    mx = float(jerk.max())
    info["jerk_p99"], info["jerk_max"] = p99, mx
    print(f"  动作 jerk: p99 {p99:.1f} rad/s², max {mx:.1f} rad/s²")
    if mx > 50:
        issues.append(f"动作 jerk 尖峰 {mx:.0f} rad/s²")
        print(f"  {WARN} 动作 jerk 尖峰偏大（整形是否打开？）")

    # 4a) 关节空间：跟踪误差与峰值力矩 —— 真机上"电机跟不跟得上"的直接指标
    if action_joints in d and joints+"/qpos" in d:
        aq2 = d[action_joints][:]
        oq2 = d[joints+"/qpos"][:]
        if joints == 'obs/joints':
            aq2, oq2 = aq2[:,:6], oq2[:,:6]
        mm = np.isfinite(aq2).all(axis=1) & np.isfinite(oq2).all(axis=1)
        if mm.sum() > 10:
            terr = np.degrees(np.abs(aq2[mm] - oq2[mm]))
            nm = [f"J{i+1}" for i in range(6)] + ["爪"]
            print("  关节跟踪误差(deg) 均 " + " ".join(f"{nm[i]}:{terr[:, i].mean():4.2f}" for i in range(terr.shape[1])))
            print("                   P95 " + " ".join(f"{nm[i]}:{np.percentile(terr[:, i], 95):4.2f}" for i in range(terr.shape[1])))
            if joints+"/qtau" in d:
                tu = np.abs(d[joints+"/qtau"][:][mm])
                if joints == 'obs/joints':
                    tu = tu[:,:6]
                print("  峰值力矩(N·m)    " + " ".join(f"{nm[i]}:{tu[:, i].max():5.2f}" for i in range(tu.shape[1])))
                ratio = tu[:, :6].max(axis=0) / np.array([27.0, 27, 27, 7, 7, 7])
                worst = int(np.argmax(ratio))
                print(f"  峰值力矩占额定   最高 J{worst+1} {ratio[worst] * 100:.0f}%")
                if ratio[worst] > 0.6:
                    issues.append(f"J{worst+1} 峰值力矩占额定 {ratio[worst] * 100:.0f}%")
                    print(f"  {WARN} 有关节力矩超过额定的 60%，长期如此对电机不友好")

    # 5) NaN / 缺字段
    nan_report = []
    for key in (joints+"/qpos", joints+"/qvel", joints+"/qtau", eef_pos, action_joints, action_eef):
        if key in d:
            c = int(np.sum(~np.isfinite(d[key][:])))
            if c:
                nan_report.append(f"{key}={c}")
    if nan_report:
        issues.append("存在 NaN：" + ", ".join(nan_report))
        print(f"  {WARN} NaN：" + ", ".join(nan_report))
    else:
        print(f"  {OK} 无 NaN")

    # 6) 相机
    cg = {}
    if "obs/frames" in d or 'obs/images' in d:
        for cam in d["obs/images"] if 'obs/images' in d else d['obs/frames']:
            if 'obs/images' in d:
                cg=g['timeline/images/'+cam]
                indices=g['timeline/paired_view/'+cam][:]
                ts=cg['t_capture_mono_ns'][:][indices]/1e6
                jp=d['obs/images/'+cam]
            else:
                cg = d["obs/frames"][cam]
                ts = cg["t_stamp_ms"][:]
                jp = cg["jpeg"]
            # 注意：RealSense 时间戳单位是毫秒
            sizes = np.array([len(jp[i]) for i in range(len(ts))])
            dup = float(np.mean(ts[1:] == ts[:-1])) if len(ts) > 1 else 0.0
            uniq = len(np.unique(ts))
            span_s = (ts[-1] - ts[0]) / 1e3 if len(ts) > 1 else 0.0
            fps = (uniq - 1) / span_s if span_s > 0 else 0.0
            gaps = np.diff(ts) if len(ts) > 1 else np.array([0.0])
            print(f"  相机 {cam}: {uniq} 帧 ({fps:.1f} fps), 重复率 {dup * 100:.1f}%, "
                  f"最大间隔 {gaps.max():.1f} ms, JPEG 均值 {sizes.mean() / 1024:.1f} KB")
            if dup > 0.5:
                issues.append(f"{cam} 重复帧 {dup * 100:.0f}%")
                print(f"  {WARN} {cam} 重复帧比例偏高（相机掉帧？）")
            if sizes.mean() < 1024:
                issues.append(f"{cam} JPEG 平均只有 {sizes.mean():.0f} 字节（空图！）")
                print(f"  {BAD} {cam} 的 JPEG 基本是空的（{sizes.mean():.0f} 字节）"
                      f"——视觉模态缺失，这份数据不能用于 VLA 训练")
            if fps < 10:
                issues.append(f"{cam} 实际 {fps:.1f} fps")
                print(f"  {WARN} {cam} 实际帧率过低")

            # --- 时钟域与跨模态对齐 ---
            if "timestamp_domain" in cg:
                domains = {_s(cg["timestamp_domain"][i]) for i in range(len(ts))}
                dom = ",".join(sorted(domains))
                if domains == {"system_time"} or domains == {"global_time"}:
                    print(f"  {OK} 时钟域 {dom}（Global Time 生效，时间戳在主机时钟域）")
                elif "hardware_clock" in domains:
                    print(f"  {WARN} 时钟域 {dom}（相机自身时钟，跨模态需要标定 offset）")
                else:
                    print(f"  {WARN} 时钟域 {dom}")

            if "host_rx_mono_ns" in cg:
                host = cg["host_rx_mono_ns"][:]
                valid = (host > 0) & (ts > 0)
                if valid.sum() > 10:
                    # ts 是毫秒 -> 纳秒乘 1e6；跨模态真正要看的是"去掉线性趋势后的残差"
                    delta_ms = (host[valid] - ts[valid] * 1e6) / 1e6
                    x = ts[valid] / 1e3  # 秒
                    y = host[valid] / 1e9  # 秒
                    A, B = np.polyfit(x, y, 1)
                    resid_ms = (y - (A * x + B)) * 1e3
                    print(
                        f"    相机->主机: 原始差 {np.mean(delta_ms):.2f} ms（epoch 不同所以是个大常数）, "
                        f"速率比 {A:.9f}, "
                        f"拟合后残差 std {resid_ms.std():.3f} ms / max {np.abs(resid_ms).max():.3f} ms"
                    )
                    if abs(A - 1.0) > 1e-4:
                        issues.append(f"{cam} 时钟速率差 {abs(A - 1.0):.2e}")
                        print(f"  {WARN} 时钟速率差异明显，说明两路不是同一个时基")
                    elif span_s < 30:
                        print(f"    （跨度仅 {span_s:.0f}s，ppm 级漂移测不准；判定同一时基需要几分钟数据）")
                    if resid_ms.std() > 5:
                        if sts == "camera_stamp":
                            # host_rx 只是"我们线程拿到帧"的时刻，会被负载推后；
                            # 曝光时刻已经改用相机时间戳，所以这里的抖动不再影响对齐
                            print(f"    （host_rx 自身抖动 {resid_ms.std():.1f} ms，"
                                  "但曝光时刻已改用相机时间戳 → 不影响对齐）")
                        else:
                            issues.append(f"{cam} 对齐残差 std {resid_ms.std():.1f} ms")
                            print(f"  {WARN} 对齐残差偏大（USB/驱动延迟抖动）")

            # 实测「到达 − 曝光」延迟 = 以前写死的那个 55 ms 常数。
            # 现在它是个观测量：漂了多少、抖多少，一眼可见。
            if "t_capture_mono_ns" in cg and "host_rx_mono_ns" in cg:
                capw = cg["t_capture_mono_ns"][:]
                hostw = cg["host_rx_mono_ns"][:]
                vv = (capw > 0) & (hostw > 0)
                if vv.sum() > 10:
                    dd = (hostw[vv] - capw[vv]) / 1e6
                    drift = float(dd[-1] - dd[0])
                    srcs = {_s(cg["image_time_source"][i])
                            for i in range(len(cg["image_time_source"]))} \
                        if "image_time_source" in cg else set()
                    extra = (f"  来源={','.join(sorted(srcs))}" if srcs
                             else "  （旧格式：这一列原本就是 host_rx−常数，不是测量值）")
                    print(f"    实测「到达−曝光」延迟 {dd.mean():.1f} ± {dd.std():.1f} ms"
                          f"（首 {dd[0]:.1f} / 末 {dd[-1]:.1f}，漂移 {drift:+.1f}）{extra}")
                    if len(srcs) > 1:
                        issues.append(f"{cam} 曝光时刻来源混用 {sorted(srcs)}")
                        print(f"  {WARN} 这一集里曝光时刻的来源**混用了**——时间基准不一致")
                    if abs(drift) > 20:
                        issues.append(f"{cam} 传输延迟漂移 {drift:+.0f} ms")
                        print(f"  {WARN} 传输延迟在集内漂了 {drift:+.0f} ms"
                              "（线程/负载变化？这一段的对齐会跑偏）")
                    if dd.mean() < 1:
                        issues.append(f"{cam} 实测延迟仅 {dd.mean():.1f} ms")
                        print(f"  {WARN} 延迟小得反常——检查时间基准是否搞混了时基")

            if "exposure" in cg and len(ts) > 1:
                exp = cg["exposure"][:].astype(float)
                gain = cg["gain"][:].astype(float)
                exp_v = exp[exp > 0]
                gain_v = gain[gain > 0]
                if len(exp_v) > 1:
                    drift = "稳定" if exp_v.std() / max(exp_v.mean(), 1) < 0.05 else "有漂移"
                    extra = f", 增益 {gain_v.mean():.0f}±{gain_v.std():.0f}" if len(gain_v) else ""
                    print(f"    曝光 {exp_v.mean():.0f}±{exp_v.std():.0f} ({drift}){extra}")
                    if drift == "有漂移" and exp_v.std() / max(exp_v.mean(), 1) > 0.2:
                        issues.append(f"{cam} 曝光漂移大")
                        print(f"  {WARN} 自动曝光漂移大——VLA 泛化的隐形杀手，建议 --camera-lock-exposure")
                else:
                    print(f"    曝光/增益元数据不可用（这路流没暴露 actual_exposure/gain_level）")

    if "frame_number" in cg:
        fn = cg["frame_number"][:]
        fv = fn[fn >= 0]
        if len(fv) > 1:
            skipped = int(np.sum(np.diff(fv) > 1))
            if skipped:
                print(f"    {WARN} 相机丢帧：{skipped} 处不连续")
                issues.append(f"{cam} 丢帧 {skipped} 处")

    # 7) 夹爪通道：这一集夹爪真的动了吗？是几档？
    #    为什么加：2026-10-11 翻了全部 65 个 episode，action/gripper **全是常数**
    #    （0.048 或 0.050）——夹爪一次都没动过，但体检脚本当时完全没提。
    #    抓取任务里夹爪不动 = 这份数据不可用，必须能自动报出来。
    gsrc = 'action/joints/qpos' if 'action/joints/qpos' in d else "action/gripper" if "action/gripper" in d else (
        "action/qpos" if "action/qpos" in d else None)
    if gsrc is not None:
        gv = d[gsrc][:]
        gv = gv[:, -1] if gv.ndim > 1 else gv          # (T,7) 的最后一维就是夹爪
        binary = gsrc == 'action/joints/qpos' or d[gsrc].dtype.kind in ('b','u')
        if binary:
            values=set(np.unique(gv).tolist())
            if not values <= {0.,1.}:
                issues.append('夹爪二值字段含非0/1值')
            switches=int(np.count_nonzero(np.diff(gv)))
            info['gripper']={'binary':True,'n_values':len(values),'switches':switches,
                             'open_frac':float(np.mean(gv==0)),'shut_frac':float(np.mean(gv==1))}
            print(f"  夹爪二值({gsrc}):0=张开、1=闭合；切换{switches}次，"
                  f"闭合意图{np.mean(gv==1)*100:.1f}%")
        else:
            if len(gv) > 1:
                rng = float(gv.max() - gv.min())
                u = np.unique(np.round(gv, 3))
                step = np.abs(np.diff(gv))
                moving = float(np.mean(step > max(1e-4, rng * 0.02)))   # 跨过 2% 行程才算"在动"
                # 行程语义：0 = 闭合，0.05 = 全开（config.GRIPPER_TRAVEL_M）
                shut = float(np.mean(gv < gv.min() + 0.25 * rng)) if rng > 0 else 1.0
                open_ = float(np.mean(gv > gv.max() - 0.25 * rng)) if rng > 0 else 0.0
                info["gripper"] = {"n_values": int(len(u)), "range": rng,
                                   "moving_frac": moving, "shut_frac": shut, "open_frac": open_}
                print(f"  夹爪通道({gsrc}): 取值 {len(u)} 种, 行程 {rng:.4f} m "
                      f"({rng / config.GRIPPER_TRAVEL_M * 100:.0f}% 全行程)")
                if rng > 0:
                    print(f"    运动帧占比 {moving * 100:.1f}%  闭合侧 {shut * 100:.1f}%  "
                          f"张开侧 {open_ * 100:.1f}%")
                else:
                    print("    （整集恒定，无开合动作）")
                if len(u) == 1:
                    issues.append("夹爪全程没动（常数）")
                    print(f"  {BAD} **夹爪全程没动**（恒定 {float(u[0]):.4f} = "
                          f"{'全开' if u[0] > 0.5 * config.GRIPPER_TRAVEL_M else '全闭'}）"
                          "——若是抓取/放置任务，这集不可用（扳机没走通？夹爪未使能？）")
                elif len(u) <= 4:
                    print(f"  {WARN} 夹爪只有 {len(u)} 档取值（0/1 式分档控制）"
                          "——训练侧想要连续夹爪的话，采集侧应让扳机走 0~1 连续量")
                else:
                    print(f"  {OK} 夹爪是连续通道（{len(u)} 种取值）")

    # 8) target 有效性 + 两级误差分解
    # Schema2.3: action Cartesian pose is FK(action/qpos), before shaping.
    # Target-action is IK pose residual; action-obs includes shaping and tracking.
    try:
        version=tuple(int(part) for part in str(g.attrs.get('schema_version','0.0')).split('.')[:2])
    except ValueError:
        version=(0,0)
    pre_shaper_action = version >= (2,3)
    if "target/valid" in d and len(t) > 0:
        tvalid = d["target/valid"][:].astype(bool).copy()
        print(f"  target 有效占比 {tvalid.mean() * 100:.1f}%")
        if tvalid.sum() > 10 and "target/ee_pos" in d and action_eef in d and eef_pos in d:
            tp = d["target/ee_pos"][:]
            ap = d[action_eef][:,:3]
            op = d[eef_pos][:,:3]
            m = tvalid & np.isfinite(tp).all(axis=1) & np.isfinite(ap).all(axis=1) & np.isfinite(op).all(axis=1)
            if m.sum() > 10:
                lag_mm = np.linalg.norm(tp[m] - ap[m], axis=1) * 1000
                terr_mm = np.linalg.norm(ap[m] - op[m], axis=1) * 1000
                first_label = 'IK位置残差' if pre_shaper_action else '整形滞后'
                second_label = '目标到实测偏差（含整形与执行）' if pre_shaper_action else '跟踪误差'
                print(f"  {first_label} |target−action|: 均值 {lag_mm.mean():5.1f} mm, "
                      f"P95 {np.percentile(lag_mm, 95):5.1f} mm")
                print(f"  {second_label} |action−obs|: 均值 {terr_mm.mean():5.1f} mm, "
                      f"P95 {np.percentile(terr_mm, 95):5.1f} mm")
                # 跟踪误差长期偏大 = 操作者在跟机器人较劲，轨迹会含大量修正动作
                if np.percentile(terr_mm, 95) > 40:
                    issues.append(f"{second_label} P95 {np.percentile(terr_mm, 95):.0f} mm 偏大")
                    print(f"  {WARN} {second_label}偏大，")
                    print(f"       演示轨迹会包含大量修正动作，属于低质量示范")
                if np.percentile(lag_mm, 95) > 60:
                    print(f"  {WARN} {first_label}偏大" +
                          ("，需检查 IK 目标可达性和求解残差" if pre_shaper_action else
                           "——操作者手速超过整形上限，动作被大幅削平"))

    if 'target/valid' not in d and action_eef in d and eef_pos in d:
        ap=d[action_eef][:,:3];op=d[eef_pos][:,:3]
        valid=np.isfinite(ap).all(axis=1)&np.isfinite(op).all(axis=1)
        if np.count_nonzero(valid)>10:
            error=np.linalg.norm(ap[valid]-op[valid],axis=1)*1000
            info['action_obs_position_p95_mm']=float(np.percentile(error,95))
            print(f"  目标到实测偏差（含整形与执行）: 均值{error.mean():.1f} mm，"
                  f"P95 {np.percentile(error,95):.1f} mm（全部记录行）")

    print("  " + (f"{OK} 通过" if not issues else f"{BAD} " + "；".join(issues)))
    return issues, info


def check_file(path: str) -> bool:
    print(f"\n{'=' * 74}\n文件: {path}\n{'=' * 74}")
    try:
        f = h5py.File(path, "r")
    except OSError as e:
        msg = str(e)
        if "already open for write" in msg or "unable to lock" in msg:
            print(
                "❌ 文件正被采集进程占用，HDF5 不允许边写边读。\n"
                "   现在每写完一个 episode 就会关闭文件，所以检查**已结束**的 episode 通常没问题；\n"
                "   如果报这个错，说明正在录制的那个 episode 还没结束——等它结束或停掉采集再试。"
            )
        else:
            print(f"❌ 无法打开：{msg}")
        return False
    with f:
        a = f.attrs
        if 'dt' not in f and 'obs/joints/qpos' in f:
            print('根目录配对格式：无文件属性；按实际保存字段检查时间信息')
        else:
            print(f"schema={a.get('schema_version')}  创建={a.get('created_at')}  机器人={a.get('robot')}")
            print(f"控制频率={a.get('control_rate_hz')} Hz  仿真={bool(a.get('simulated', False))}")
            print(f"整形={a.get('shaper')}")
            print(f"相机={a.get('cameras')}")
        if (not bool(a.get("simulated", False)) and not a.get("cameras")
                and not ("streams/cameras" in f and len(f['streams/cameras']))
                and not ("obs/frames" in f and len(f['obs/frames']))
                and not ("streams/images" in f and len(f['streams/images']))
                and not ("obs/images" in f and len(f['obs/images']))):
            print(f"{WARN} 真机采集却没有相机信息——VLA 训练必须有视觉观测")

        ok = True
        infos = []
        if "episodes" in f:  # 旧布局：一文件多 episode
            items = [(n, f["episodes"][n]) for n in sorted(f["episodes"])]
        elif "t_mono_ns" in f or 'obs/joints/qpos' in f:  # 一文件一 episode，数据在根
            items = [(Path(path).stem, f)]
        else:
            print(f"{BAD} 既没有 episodes 组，也没有 episode 数据")
            return False
        for name, g in items:
            issues, info = check_episode(name, g)
            infos.append(info)
            ok &= not issues

        total_usable = sum(i.get("usable_frames", 0) for i in infos)
        total_segments = sum(i.get("usable_segments", 0) for i in infos)
        print(f"\n{'=' * 74}")
        label = "过滤后可用" if all(i.get('runtime_flags_available', True) for i in infos) else "参与统计"
        print(f"汇总: {len(infos)} 个 episode, {label} {total_segments} 段 / {total_usable} 帧")
        rates = [i["rate_hz"] for i in infos if "rate_hz" in i]
        if rates:
            rate_label = '配对记录保留行率' if all(i.get('paired_only',False) for i in infos) else '实际控制频率'
            print(f"      {rate_label} {np.mean(rates):.1f} Hz (±{np.std(rates):.2f})")
        print("总结果:", "通过 ✅" if ok else "存在问题 ⚠️（见上）")
        return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="HDF5 遥操作数据体检")
    ap.add_argument("path", help=".h5 文件或包含 .h5 的目录")
    args = ap.parse_args()

    p = Path(args.path)
    if p.is_dir():
        # 兼容：直接给 .h5 目录、给会话目录、或给包含多个会话目录的 logs/
        files = sorted({str(x) for x in list(p.glob("*.h5")) + list(p.glob("*/*.h5"))})
    else:
        files = [str(p)]
    if not files:
        print(f"没找到 .h5 文件: {args.path}")
        return 1
    ok = True
    for fp in files:
        ok &= check_file(fp)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
