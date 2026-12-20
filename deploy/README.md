# Fruit π0.5 推理部署包

目标：Ubuntu 22.04 / x86_64 / NVIDIA RTX 5080。模型执行引擎为 JAX。

包含 baseline **130000** 与 RTC **67500**，完整推理参数、原训练归一化、代码、独立 Python 与依赖。先阅读 [给机器人平台 AI 的交接文档](HANDOFF_TO_ROBOT_AI.md)。

```bash
# 首次运行前校验；本命令仅用系统 Python 标准库。
python3 scripts/verify_bundle.py --all
./run.sh doctor --cpu
./run.sh doctor --output var/robot_gpu_doctor.json
./run.sh smoke --model baseline --no-rtc --output var/robot_baseline_smoke.json
./run.sh smoke --model rtc --rtc --output var/robot_rtc_smoke.json

# 一个 GPU 上一次启动一个策略；服务会先完成预热。
./run.sh serve --rtc --host 127.0.0.1 --port 8000
# 普通推理：结束上面的服务后，使用以下启动参数。
# ./run.sh serve --no-rtc --host 127.0.0.1 --port 8000
# 另一个终端：只做通信试跑，不控制机械臂。
./run.sh client --host 127.0.0.1 --port 8000 --repeat 10
```

平台适配层已实现，说明见 `ROBOT_INFERENCE.md`。sample、smoke、client与矩阵验证器均不会下发硬件动作。

`manifest.json` 是当前模型与接口的权威配置。`metadata/` 中的评估报告保留构建端历史路径，不能用那些路径加载模型。checkpoint 位于项目根目录，与 `deploy/` 同级，按任务语言组织：

```text
../checkpoints/
└── pick fruits and put them in the basket/
    ├── baseline_130000/
    └── rtc_67500/
```

后续统一使用项目根目录的 `checkpoints/<任务language>/<checkpoint目录>/`。配置路径相对 `deploy/`，写成 `../checkpoints/...`；任务目录使用完整语言文本，保留空格，shell 引用完整路径时应加引号。增加或更换 checkpoint 时同步更新 `manifest.json` 的 `profiles.*.checkpoint`。推理服务按该配置加载，默认仍为 RTC67500。迁移项目需同时保留 `deploy/` 和同级 `checkpoints/`，单独复制 `deploy/` 不包含权重。

`--model baseline|rtc` 选择模型，`--rtc` / `--no-rtc` 独立控制运行时RTC，不自动切换checkpoint。
baseline开启RTC使用推理时VJP引导；训练式RTC模型开启时默认使用训练式前缀机制；
关闭时两个模型都使用普通异步推理。默认仍为 `--model rtc --rtc`。
服务和执行端参数需一致，并通过同源离线验证，才允许打开设备。详见 [ROBOT_INFERENCE.md](ROBOT_INFERENCE.md)。

一条命令运行多次任务（普通baseline、3次、每次最长30秒）：

```bash
./robot.sh launch --model baseline --no-rtc --tasks 3 --task-seconds 30 --execute-hardware
```

依提示托稳并Enter使能，松手确认后先Enter回零，完成后再Enter开始推理；每轮结束输入`y`成功/`n`失败，Enter回零，
再Enter开始下一轮。最后托稳并Enter关闭卸力。结果保存至`var/tasks_<时间>/tasks.json`。
加`--record`可逐轮保存原格式H5。省略`--execute-hardware`仅预览，不连接设备。

回零停稳后若残差在1.5至5度之间，会显示各关节误差，需额外按Enter确认接受；
随后再按Enter开始推理。超过5度、尚未停稳或反馈异常会阻止继续。
