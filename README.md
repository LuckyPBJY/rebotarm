# rebotarm：Pico 遥操作与机械臂数据采集

当前主线是 **Pico → XRoboToolkit → Placo IK → reBot B601-DM → 双相机 HDF5 录制**。
2026-11-05 操作者确认当前手感可用：真机 scale **0.8**，重新跟随时锁定关节参考，
松开快速停止。日常使用优先查看 [当前基准](xr_teleop/rebot_b601_teleop/CURRENT_BASELINE.md)。

## 常用入口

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
| [deploy/](deploy/) | 模型推理环境、配置、执行入口与离线验证 |
| `checkpoints/<任务language>/<checkpoint目录>/` | 推理权重；与 `deploy` 同级，加载路径由 `deploy/manifest.json` 指定 |
| [xr_teleop/rebot_b601_teleop/](xr_teleop/rebot_b601_teleop/) | 当前遥操作、控制器、相机、录制和检查脚本 |
| [CURRENT_BASELINE.md](xr_teleop/rebot_b601_teleop/CURRENT_BASELINE.md) | 当前参数、确认范围、已知限制与复现方式 |
| [当前兼容基准](xr_teleop/rebot_b601_teleop/profiles/runtime_20261106_gripper155358/tcp.json) | 当前 kp33 / omega7.5 / TCP 配置与代码指纹；历史快照另存 |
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

## 当前状态与边界

2026-11-06：原 URDF 的 TCP 已做网格几何校正，真机默认使用 `gripper_tcp`；
[校正及离线验证说明](xr_teleop/rebot_b601_teleop/TCP_CALIBRATION_20261106.md)。不等同于实物标定。

采集与持续推理的模式差异尚需对齐，见[控制一致性说明](xr_teleop/rebot_b601_teleop/CONTROL_CONSISTENCY.md)。

- 控制优先稳定性；不进行状态插值，不自动更改增益或重新标定夹爪。
- 操作者已确认 v3 / scale 0.8 的当前手感；这不代表所有姿态、负载均已验收。
- 2026-11-05 23:10 会话退出时未保留 HDF5 片段，35,327 拍 CSV 遥测已保存。
  当时的数据目录为空；旧报告中的会话路径是历史引用。数据现统一位于项目根目录 `datasets/`，旧位置保留兼容链接。
- 双相机曝光差超过 8 ms 不写成帧对，因此可能有采样空档；录制不是固定 30 行/秒。
- 已观察到失能和文件关闭后 SDK 退出异常，以及相机退出超时；仍列为待修问题。
- 根仓库与官方控制库都有未提交改动，本次整理不提交、不重置，也不删除数据、标定或备份。

历史长文档：[系统说明](xr_teleop/README.md)、[技术说明](xr_teleop/rebot_b601_teleop/README.md)、
[调参记录](xr_teleop/rebot_b601_teleop/TUNING.md)、[10 月验收记录](xr_teleop/rebot_b601_teleop/ACCEPTANCE_2026-10-05.md)。
涉及“当前值”时以当前代码、启动参数和本次基准为准，历史实验值不要直接用于真机。
