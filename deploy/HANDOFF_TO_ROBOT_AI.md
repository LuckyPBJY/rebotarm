# 给机器人平台端 AI 的交接文档

## 平台实现更新（2026-11-13）

模型选择与运行时RTC已拆开：`--model baseline|rtc` 与 `--rtc/--no-rtc` 独立。baseline现在可使用推理时RTC，采样引导实现位于 `scripts/inference_rtc.py`；训练式前缀机制也保留。普通模式不发送RTC前缀。实际执行及同源离线验证检查以 `ROBOT_INFERENCE.md` 为准，下文原有构建记录和训练契约保留。

## 1. 本轮任务和交付边界

请先读取 `manifest.json`、`configs/robot.json` 和本文，再接入 SDK。目标是在 **Ubuntu 22.04 / x86_64 / RTX 5080** 上运行本次水果任务的 π0.5 关节动作策略，使用已有 checkpoint，不重新训练或重新计算归一化。

本包的两个候选为：

| 名称 | step | 同一 d=0 条件下的归一化六关节动作 MSE | checkpoint 相对路径 |
|---|---:|---:|---|
| baseline | 130000 | 0.04157655 | `../checkpoints/pick fruits and put them in the basket/baseline_130000` |
| RTC | 67500 | 0.04236665 | `../checkpoints/pick fruits and put them in the basket/rtc_67500` |

checkpoint 统一按项目根目录的 `checkpoints/<任务language>/<checkpoint目录>/` 保存，与 `deploy/` 同级。表中和 `manifest.json` 中的路径相对 `deploy/`，以 `../checkpoints/` 开头。任务目录保留完整语言文本；目录迁移不改变权重、归一化或默认策略。

RTC 67500 是按与 baseline 相同的 d=0 指标补评选出的候选，与 77500 接近。此前报告中的 RTC 15000 对应另一种“四延迟平均、示范前缀”指标；本包使用 **67500**。参考 `metadata/rtc_review_summary.json`。这些是验证集选型分数，不是控制器验收标准。

参数包含 backbone 和 LoRA 参数，保留原始 Orbax 格式；用原 LoRA 模型结构加载即可。推理所需的 `params/`、`assets/` 和 checkpoint 元信息已打包，optimizer/`train_state` 未打包，因此这是**推理部署包**。无需另下 pi05_base 或模型 tokenizer。原始演示数据未整体打包，仅提供一个观测样本用于离线自检和预热。

## 2. 运行环境：使用包内启动器

服务器使用包内独立 Python 3.11.17 和 `runtime/venv`，路径随解压目录迁移。`run.sh` 自动修复 venv 的本地路径，并设置包内代码、CUDA 库与 tokenizer 缓存位置。

原训练环境为 JAX 0.5.3 / CUDA 12.6 / cuDNN 9.5。为 RTX 5080 单独构建了 JAX 0.6.2、Flax 0.10.6、CUDA 12.8、cuDNN 9.8 的推理环境；原训练环境未修改。完整版本以 `metadata/runtime_versions.json` 为准，原版本保存在 `metadata/training_environment_versions.json`。

**PyTorch 在本包中刻意使用 CPU 版本，只用于原代码的导入兼容。** `torch.cuda.is_available()` 返回 False 是预期行为；GPU 是否正常应看 `jax.devices()` 和 `./run.sh doctor`，不要据此重新安装 CUDA 12.6 版 Torch。模型执行路径是 JAX/bfloat16，batch=1。

不要运行源码的 `uv sync`：源码训练锁文件会恢复旧 GPU 依赖。直接使用 `run.sh`。需要环境修复时，先记录错误，参照 `metadata/` 的版本文件操作，而不是覆盖平台的 ROS/SDK 环境。

主机仍需正确安装支持 RTX 5080 的 NVIDIA 驱动。建议使用至少 570.86.16 的适配驱动或平台维护的更新稳定驱动。包内包含用户态 CUDA 运行库，不包含系统显卡驱动。`nvidia-smi` 显示的 CUDA 数字是驱动支持上限，不能当作包内 CUDA 库版本；包内版本看 doctor。

已完成的构建端验证会保存在 `metadata/validation_*.json`。本地有 H100，**没有 RTX 5080 实机**；H100 验证使用约 12.75 GB 分配预算。`sm_120` 编译检查与 H100 模型试跑都不能替代机器人平台上的实际 GPU 试跑。先完成下面的自检再接硬件。

参考：[JAX 安装说明](https://docs.jax.dev/en/latest/installation.html)、[CUDA 12.8 版本相关变更](https://docs.jax.dev/en/latest/changelog.html)、[NVIDIA GPU 计算能力表](https://developer.nvidia.com/cuda/gpus)。RTX 5080 的计算能力为 12.0。

## 3. 下载、解压和首次自检

把压缩包和同名 `.sha256` 文件放到机器人平台。HPC 下载地址需使用用户真实可访问的 SSH 主机；交付方未提供主机名时，不要猜测外网地址。可使用 `rsync -avP` 断点续传。目录示例：

```bash
sha256sum -c fruit_pi05_rtx5080_20261113.tar.gz.sha256
mkdir -p ~/robot_policy
tar -xzf fruit_pi05_rtx5080_20261113.tar.gz -C ~/robot_policy
cd ~/robot_policy/fruit_pi05_rtx5080_20261113
python3 scripts/verify_bundle.py --all
./run.sh doctor --cpu --output var/robot_cpu_doctor.json
./run.sh doctor --output var/robot_gpu_doctor.json
./run.sh smoke --policy baseline --output var/robot_baseline_smoke.json
./run.sh smoke --policy rtc --output var/robot_rtc_smoke.json
```

在 Linux 上解压，保留符号链接。首次运行会更新 venv 的路径文件和脚本 shebang；以后若再校验，使用不带 `--all` 的 `verify_bundle.py`，它会跳过明确标注的迁移可变文件。模型、代码、归一化和运行库仍需校验通过。

验收点：

1. Python prefix 和 openpi 导入路径位于当前包内，而不是构建机的 `~/openarm`。
2. doctor 的预处理/反变换参考检查通过；GPU 模式显示一个 CUDA device，bfloat16 JIT 通过。
3. 两个 smoke 输出均为有限数值的 `[50,7]`；RTC 前缀检查为 `exact`。
4. 每次只加载一个策略，避免两个完整模型同时占用 5080 的显存。默认关闭大块预分配，显存比例为 0.80，可用环境变量调整。

`assets/sample_observation.npz` 是历史观测，只用于自检/编译，不应把其预测动作直接发送给机械臂。`assets/*_camera_reference.png` 用于核对摄像头视角和顺序。

## 4. 固定模型接口：关节动作，不是 EEF

| 项目 | 实际接口 |
|---|---|
| 指令 | `pick fruits and put them in the basket` |
| 状态 key | `obs/joints/qpos` |
| 状态 shape | `[7]`，前六维为记录中的关节位置，第七维为夹爪编码 |
| 基座图像 key | `obs/images/base_camera`，RGB uint8 HWC；样本为720×1280×3 |
| 腕部图像 key | `obs/images/wrist_camera`，RGB uint8 HWC；样本为480×848×3 |
| 回复 key | `actions`，shape `[50,7]` |
| 动作前六维 | **绝对关节位置目标**，与采集记录相同坐标/单位/顺序 |
| 动作第七维 | 夹爪连续预测值；训练目标为0/1，SDK含义需核对 |
| 策略控制频率 | 30Hz；50步约1.67秒 |
| 默认去噪步数 | 10 |
| RTC 支持范围 | 前缀长度0..10；异步队列请求使用1..10 |

服务端已经完成训练归一化、状态 token 化，以及关节 delta 到绝对目标的反变换。**客户端不再归一化，也不再对输出求累加或执行一次 delta 转换。** 不要把输出当末端位姿、速度或力矩。

前六维训练时使用 `action[t]-当前观测qpos`，不是相邻动作的差分；服务端已把当前关节位置加回。第七维不做 delta。

两路图像均需提供。传原始 RGB 数组，由包内原始 `ResizeImages` 保持比例缩放/padding 到224×224。OpenCV 采集通常为 BGR，适配器需正确转 RGB。模型槽 `left_wrist_0_rgb` 是固定槽名，不能凭名字改成另一侧；实际对应 `obs/images/wrist_camera`。第三路图像由适配器自动零填充并 mask，不需要新增相机。

`action/joints/qpos` 是训练目标字段，**不放入推理请求**。普通推理请求只包含当前观测与指令，可选 `rtc`；没有未来示范动作。

## 5. 服务启动与通信测试

```bash
# 本机 SDK/客户端优先使用 localhost。
./run.sh serve --policy rtc --host 127.0.0.1 --port 8000
# 或停掉该进程后运行 baseline：
# ./run.sh serve --policy baseline --host 127.0.0.1 --port 8000
```

服务先用包内观测编译普通请求和 RTC 前缀请求，再开始监听端口。看到 `warmup_complete` 后 `/healthz` 才可用。另一个终端：

```bash
curl --noproxy '*' http://127.0.0.1:8000/healthz
./run.sh client --host 127.0.0.1 --port 8000 --repeat 10 --output var/robot_rpc.json
```

协议是原 OpenPI **WebSocket + MsgPack NumPy**，不是 JSON REST。连接后的第一帧是服务元信息，之后发送观测、接收动作。参考 `scripts/timed_client.py`；它有连接/接收超时，并关闭自动代理。只在本机或受信网络使用；服务没有额外认证层。

`client` 默认只做历史观测通信试跑。普通往返时间仅供链路参考，真实 RTC 延迟需用实际 RTC 请求测量，不能把构建机 H100 的数值当作 5080 延迟。

SDK 若运行在 Ubuntu22.04 系统 Python3.10/ROS 环境中，保持其独立进程。使用 `clients/` 的轻量依赖和 `code/openpi/packages/openpi-client/src`，通过 localhost 连接服务器；不要把服务器的 cp311 site-packages 塞进 Python3.10，也不要用服务器 venv 覆盖 ROS 环境。

## 6. 机器人 SDK 适配：哪些信息尚未提供

本次尚未提供机械臂型号和 SDK/URDF/采集脚本。`fruit_joints` 是训练契约名，不是厂商品牌名。不要据此猜 SDK API、关节单位或夹爪方向。请实现 `scripts/robot_adapter_template.py` 中的三个方法：

| 待落实项 | 平台端需要确认 |
|---|---|
| 关节映射 | 采集时前六维对应的真实 joint 名称/顺序 |
| 单位和零点 | 采集单位、SDK单位、正负方向、零位偏置；数据未给单位元信息，不能自动认定为弧度 |
| 夹爪 | 记录中0/1分别表示何种物理开合状态；真实反馈如何编码到状态第七维；模型第七维如何映射到SDK |
| 相机 | 两个设备ID、安装视角、色彩格式与时间戳是否对应采集时配置 |
| 控制器 | 位置目标接口、真实关节限位/速度约束、停止/保持和复位接口 |

模型六关节映射来自采集机械臂，不是任意新本体的通用接口。若机器人本体不同，需要先判断运动学/控制表示兼容性。归一化 q01/q99 是训练统计，不能当真实机械限位。

向模型发送的是**测得的当前状态**；不要用上一次下发目标代替反馈。夹爪训练值是0/1，但模型输出可在边界附近波动；根据已确认的开合语义转换，不能当第七个旋转关节直接发送。

若需要限位、速率约束或命令修正，RTC 队列必须知道实际排定的命令；不要在 SDK 层悄悄改了命令，却继续把原始未修正命令当作已提交前缀。

## 7. RTC 队列、前缀和30Hz时钟

使用原 `openpi_client.rtc.ActionQueue` 与 `AsyncRTCClient`。前缀是**前一动作块中已排定、不会撤销的物理绝对关节命令**，不是示范标签、不是归一化张量、不是上一轮 delta。

```python
from openpi_client.rtc import ActionQueue, AsyncRTCClient
from timed_client import TimedPolicyClient

transport = TimedPolicyClient('127.0.0.1', 8000, timeout=2.0)
queue = ActionQueue(horizon=50, action_dim=7, max_delay=10)
rtc = AsyncRTCClient(transport, queue)
# adapter 是平台端已完成单位/顺序/夹爪映射的 SDK 实现。
initial = adapter.read_observation(controller_step=queue.step)
rtc.bootstrap(initial.policy_payload())  # 同步，先于固定频率下发循环
pending = False
try:
    # 以下只是控制逻辑；平台端必须实现30Hz调度和非阻塞观测缓冲。
    while running:
        accepted = rtc.poll()
        if accepted is not None:
            pending = False  # False 表示晚到/过期，旧队列仍保持
        if not pending and queue.remaining <= request_threshold:
            stamp = queue.step
            obs = adapter.read_observation(controller_step=stamp)
            rtc.request(obs.policy_payload(), observation_step=obs.controller_step, delay=delay)
            pending = True
        command = queue.pop()  # 每个30Hz策略步仅消费一行
        adapter.apply_joint_target(command)
        wait_until_next_policy_tick()
finally:
    try:
        adapter.stop()
    finally:
        try:
            transport.abort()  # 打断可能挂起的网络I/O后再等待线程退出
        finally:
            rtc.close()
```

`delay` 和 `request_threshold` 不是固定最优超参数。平台端应在预热后测实际 RTC 请求的完整端到端延迟，选择可覆盖该延迟的控制步数，且 delay≤10、提交时剩余命令数≥delay。30Hz 下 d=3/6/10 分别覆盖约100/200/333ms。网络、预处理、推理和客户端开销都计入延迟。

观测步号与 `queue.step` 必须来自同一控制时钟，在实际观测采集时标记。阻塞的相机读取应放在独立采集线程/缓冲中，避免破坏30Hz下发节奏。不要用相机帧号、Unix时间或请求次数直接冒充控制步号。控制超时后不要突发发送多行来追赶时间。

响应包括已提交的前缀行。由 `queue.merge` 对齐并保留这些命令，**不能把新块从第0行重放**。晚到响应丢弃，不能强行拼接。队列耗尽、状态/通信异常时调用真实 SDK stop/hold，再重建连接、reset队列并从新观测bootstrap。队列本身不提供低层机器人 stop。

baseline 服务拒绝 RTC 请求。不要把 `AsyncRTCClient` 的前缀请求发给 baseline。本机适配层现已提供普通异步重规划：`--no-rtc` 同时用于服务端和执行端，baseline返回时按已过去的策略步裁掉旧行并替换未来队列，不发送或冻结RTC前缀；底层整形和保护与RTC模式共用。操作入口见 `ROBOT_INFERENCE.md`。

## 8. 常见故障与处理依据

- GPU未发现/驱动错误：先看 nvidia-smi 和 doctor，确认CUDA_VISIBLE_DEVICES和驱动支持RTX5080；不要用Torch CUDA状态判定JAX健康。
- 显存不足：保持batch1、一次一个策略，确认其他GPU占用；包已关闭预分配。查看 smoke 的 `device_memory`，不要通过更改模型层数或关节维度解决。
- 缺lerobot或训练数据路径：通常用了训练入口；部署使用 `run.sh serve`，不依赖训练数据模块。
- 迁移后出现旧绝对路径：先通过 `run.sh` 自动迁移，或运行包内 Python 对 `scripts/relocate.py`；不要对二进制文件和checkpoint批量替换字符串。
- 归一化/RTC契约校验失败：检查profile、params、assets和configs是否成套。保持`fruit_joints`资产ID、原归一化和RTC max_delay=10；d=0推理也仍用RTC模型配置。
- 前缀shape错误：传 `[d,7]` 的实际物理命令，不传 `[50,32]` 的模型内部张量。以`client`前缀检查通过为基础再接SDK。
- 初次请求很慢：先完成服务器预热并等待healthz，不把冷编译包含在控制循环内。

## 9. 平台端 AI 的完成记录

保存实际平台的 doctor/smoke/RPC JSON 到 `var/`，明确实际 GPU、驱动、峰值显存和端到端时延。补齐第6节的具体机器人映射，说明数据采集到SDK的每个转换。先完成观测/通信和输出格式适配，实体机械臂的现场流程由平台端实现；本包脚本没有任何具体硬件下发实现。

若缺机械臂型号、SDK或采集映射，明确列出缺失信息，同时先完成可独立进行的环境与离线推理检查。不要猜测这些信息，也不要擅自切换成EEF控制、重算norm、选回RTC15000或重新训练。
