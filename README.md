# ReBotArm：V5 遥操作、数据采集与 RTC / RECAP 推理

| 使用场景 | 当前入口与配置 |
|---|---|
| Pico 遥操作与双相机 HDF5 录制 | [正式 V5 基准](xr_teleop/rebot_b601_teleop/CURRENT_BASELINE.md) · [录制启动器](xr_teleop/rebot_b601_teleop/scripts/start_recording.py) · [默认参数](xr_teleop/rebot_b601_teleop/profiles/runtime_20261111_formal_compat/tcp.json) |
| RTC 与 RECAP 推理部署 | [推理部署说明](deploy/ROBOT_INFERENCE.md) · [部署入口](deploy/robot.sh) · [RECAP 模式](deploy/ROBOT_INFERENCE.md#recap-模式2026-11-25) |

遥操作的 `current` 和 `coordinated_execution` 都使用正式 V5。
普通松开跟随键后，机械臂按该配置完成已接受的动作，再保持。旧快停配置可通过 `legacy_current` 选择。
RECAP 推理沿用正式 V5 控制计算，人工接管和回零的按键语义见推理部署说明。

本仓库提供部署源码、配置、当前 SDK 文件和 V5 参数。独立 Python/CUDA 环境位于
`deploy/runtime/`，任务清单、归一化与权重位于 `checkpoints/` 或 `checkpoints/RECAP/`。
这些部署文件需要另外准备。真机启动还需要匹配当前实现和任务的离线验证报告。
完整部署的前置条件见 [部署目录说明](deploy/README.md)。

## 遥操作与录制入口

在仓库根目录运行，使用已配置的 Python 环境：

```bash
conda activate xrteleop

# 查看启动命令和核对基准文件；不连接任何设备
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --dry-run

# 离线回归；不启动机械臂或相机
python xr_teleop/rebot_b601_teleop/scripts/run_offline_checks.py

# 真机遥操作和双相机录制：会连接、使能电机并等待手柄操作
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --task-text "本次采集任务"
```

先运行 Pico 所需的 PC 服务；服务未运行时使用 `bash xr_teleop/start_pc_service.sh`。
不要重复启动服务或真机控制进程。真机程序中 **B 开始/结束一段录制**，右摇杆按下记失败，
Y 丢弃当前片段；右手侧键控制跟随，松开不暂停已经开始的录制。
退出用 Ctrl+C，程序先收尾再失能，失能后需扶稳手臂。

基准启动器显式固定 scale、MIT 增益、控制频率、整形速度和承重保持选项，
按时间生成独立遥测文件名；也核对相关代码、标定配置和 URDF 的 SHA-256。
文件不匹配时停止启动，请先审查变更。基准 JSON 是记录，不是重新加载整套控制配置的替代品。

## 项目结构

| 路径 | 用途 |
|---|---|
| [deploy/](deploy/) | RTC / RECAP 推理源码、配置、执行入口与离线验证脚本 |
| `checkpoints/` 和 `checkpoints/RECAP/` | 分别存放普通任务和 RECAP 的任务清单、归一化与权重，与 `deploy` 同级 |
| [xr_teleop/rebot_b601_teleop/](xr_teleop/rebot_b601_teleop/) | 当前遥操作、控制器、相机、录制和检查脚本 |
| [CURRENT_BASELINE.md](xr_teleop/rebot_b601_teleop/CURRENT_BASELINE.md) | 当前参数、确认范围、已知限制与复现方式 |
| [当前 V5 兼容配置](xr_teleop/rebot_b601_teleop/profiles/runtime_20261111_formal_compat/tcp.json) | 正式录制默认参数与源码指纹 |
| [整形候选说明](xr_teleop/rebot_b601_teleop/SHAPER_CANDIDATE.md) | 速度边界版已试用；另有未试用的 soft 运动上限候选，默认关闭 |
| [PROJECT_LAYOUT.md](PROJECT_LAYOUT.md) | 模块关系、脚本分类、数据及历史资料说明 |
| [xr_teleop/assets/reBot_Arm_DM/](xr_teleop/assets/reBot_Arm_DM/) | URDF、网格及模型备份；影响 IK 和动力学，不能随意替换 |
| `datasets/` | HDF5 数据集；按会话存放，采集与推理共用；未纳入 Git |
| `xr_teleop/rebot_b601_teleop/logs/` | 标定 JSON、逐拍遥测及分析报告 |
| [tools/](tools/) | 仓库级分析与历史诊断工具，部分脚本会操作硬件 |
| `reBotArm_control_py/` | 官方控制库的独立 Git 仓库，内有本机适配改动 |
| `xr_teleop/XRoboToolkit-Teleop-Sample-Python/` | 已安装引用的上游示例/基类及其环境 |
| `docs/`、`_archive/` | 官方资料、历史依赖与归档，不是当前启动入口 |
| `skills/`、`.claude/`、`.codex/`、`.agents/` | 开发辅助材料，不属于机器人运行链路 |

## 遥操作历史记录

2026-11-06：原 URDF 的 TCP 已做网格几何校正，真机默认使用 `gripper_tcp`；
[校正及离线验证说明](xr_teleop/rebot_b601_teleop/TCP_CALIBRATION_20261106.md)。不等同于实物标定。

采集与持续推理的模式差异尚需对齐，见[控制一致性说明](xr_teleop/rebot_b601_teleop/CONTROL_CONSISTENCY.md)。

- 控制优先稳定性；不进行状态插值，不自动更改增益或重新标定夹爪。
- 早期操作者确认了 v3 / scale 0.8 的手感。后续采用的正式参数和验收范围见 V5 基准。
- 2026-11-05 23:10 会话退出时未保留 HDF5 片段，35,327 拍 CSV 遥测已保存。
  当时的数据目录为空；旧报告中的会话路径是历史引用。数据现统一位于项目根目录 `datasets/`，旧位置保留兼容链接。
- 双相机曝光差超过 8 ms 不写成帧对，因此可能有采样空档；录制不是固定 30 行/秒。
- 已观察到失能和文件关闭后 SDK 退出异常，以及相机退出超时；仍列为待修问题。

历史长文档：[系统说明](xr_teleop/README.md)、[技术说明](xr_teleop/rebot_b601_teleop/README.md)、
[调参记录](xr_teleop/rebot_b601_teleop/TUNING.md)、[10 月验收记录](xr_teleop/rebot_b601_teleop/ACCEPTANCE_2026-10-05.md)。
涉及“当前值”时以当前代码、启动参数和本次基准为准，历史实验值不要直接用于真机。
