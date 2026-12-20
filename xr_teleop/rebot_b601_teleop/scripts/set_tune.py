#!/usr/bin/env python3
"""真机在线调参：原子改写 `--tune-file` 指向的 JSON，控制环 0.5 s 内自动热更新。

为什么不用手改文件：手改容易写出非法 JSON、或者忘了存盘；这个脚本
「读-改-写-原子替换」，mtime 一定变化，控制环一定重载，且不会写坏半个文件。

用法：
    # 所有关节 kp 设 30
    python scripts/set_tune.py /tmp/arm_tune.json kp 30

    # 只改 J3 的 kp
    python scripts/set_tune.py /tmp/arm_tune.json kp 30 --joint 3

    # 只改 J2/J3 的 ki
    python scripts/set_tune.py /tmp/arm_tune.json ki 20 --joint 2,3

    # 其它可调：kd / integral_deadband / limit_margin / vmax / omega /
    #          gripper_kp / gripper_kd / integral(JSON 数组)
    python scripts/set_tune.py /tmp/arm_tune.json integral_deadband 0.004

    # 查看当前内容
    python scripts/set_tune.py /tmp/arm_tune.json --show
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

VECTOR_KEYS = {"kp", "kd", "ki", "integral"}
# 未在文件里出现时的填充默认值（与 JointController 构造默认一致）
VECTOR_DEFAULTS = {"kp": 30.0, "kd": 4.0, "ki": 20.0, "integral": 0.0}
SCALAR_KEYS = {
    "integral_deadband", "limit_margin", "vmax", "omega",
    "gripper_kp", "gripper_kd",
    "integral_rest_v", "integral_rest_v_cmd", "integral_rest_delay", "integral_rest_ki_scale", "integral_rest_ramp",
    "friction_ke", "friction_kv", "friction_rate",
}
BOOL_KEYS = {"integral_rest", "friction_comp"}


def _atomic_write(path: str, data: dict) -> None:
    """写临时文件再 rename：控制环永远读不到半个文件。"""
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tune_", suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
    p.add_argument("--joint", default="", help="逗号分隔的关节号 1~6；留空 = 全部")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    if not os.path.exists(args.path):
        data: dict = {}
        if not args.show:
            with open(args.path, "w") as fh:
                json.dump(data, fh)
    else:
        with open(args.path) as fh:
            data = json.load(fh)

    if args.show or args.key is None:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0

    if args.key in VECTOR_KEYS:
        val = float(args.value)
        if args.key == "integral":
            if args.joint:
                vec = list(data.get("integral", [0.0] * 6))
                for j in args.joint.split(","):
                    vec[int(j) - 1] = val
                data["integral"] = vec
            else:
                data["integral"] = [val] * 6
        else:
            cur = data.get(args.key)
            if cur is None or isinstance(cur, (int, float)):
                cur = [float(cur)] * 6 if cur is not None else [VECTOR_DEFAULTS[args.key]] * 6
            vec = [float(v) for v in cur]
            idx = [int(j) - 1 for j in args.joint.split(",")] if args.joint else range(6)
            for j in idx:
                vec[j] = val
            data[args.key] = vec
    elif args.key in SCALAR_KEYS:
        data[args.key] = float(args.value)
    elif args.key in BOOL_KEYS:
        data[args.key] = str(args.value).strip().lower() in ("1", "true", "on", "yes", "y")
    else:
        print(f"未知键 {args.key}；可用：{sorted(VECTOR_KEYS | SCALAR_KEYS | BOOL_KEYS)}", file=sys.stderr)
        return 2

    _atomic_write(args.path, data)
    print(f"已写入 {args.path}: {json.dumps({args.key: data[args.key]}, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
