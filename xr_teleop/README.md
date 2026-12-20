# reBot B601-DM 自制数采与遥操作系统（Pico 4 Ultra）

> **2026-11-05 整理说明**：日常运行请先看[当前参数基准](rebot_b601_teleop/CURRENT_BASELINE.md)。
> 下文包含按时间保留的历史实验，旧增益、旧夹爪端点及“候选未验证”表述不代表当前配置。
> 当前真机为 scale 0.8 / 重新跟随 v3，操作者已认可当前手感；仿真参数未调整。

用 **Pico 4 Ultra** 作为主臂，遥操作 B601-DM 机械臂并采集示教数据，
转换后用于模仿学习训练。替代官方的 reBot 102 主臂方案。

## 代码与依赖边界

本目录组织遥操作代码、模型和采集输出；真机接口仍引用根目录的官方控制库，不能单独移动后直接运行：

- **Python 环境**：用独立的 conda 环境（`xr_teleop`），不共用 `../.venv` 或 `../reBotArm_control_py/.venv`
- **模型资源**：自带 `assets/reBot_Arm_DM/`（官方 URDF + 网格，已验证 44/44 引用可解析）
- **数据**：日志留在本目录，数据集统一写到项目根目录的 `../datasets/`
- **真机依赖**：`../reBotArm_control_py/` 及已配置的 XRoboToolkit 基类/SDK；本机官方库存在适配改动
- **共享硬件**：机械臂、相机、电机内部参数基线（下文保留历史记录）

## 目录结构

```
xr_teleop/
├── assets/reBot_Arm_DM/         官方 URDF + 网格（自带，不依赖外部）
├── xr_toolkit/                  XRoboToolkit PC 服务安装包
├── XRoboToolkit-Teleop-Sample-Python/  官方示例（只读引用，不修改）
├── datasets -> ../datasets      历史路径兼容链接，真实数据位于项目根目录
└── rebot_b601_teleop/           ★ 本项目自己的代码
```

`rebot_b601_teleop/` 的用法见其 [README](rebot_b601_teleop/README.md)。

**依赖关系说明**：本项目的遥操作与数据采集**不依赖 LeRobot**。
采集用自研的 HDF5 记录器（`rebot_b601_teleop/recorder.py`），
**每个 episode 一个 `.h5`**，落在项目根目录的 `datasets/session_<时间戳>/`（相对本目录为 `../datasets/`）。
只有后续要把数据转成 LeRobot 数据集格式并训练时，才需要 LeRobot。

LeRobot 主框架已暂存于 `../_archive/lerobot/`，需要时再取用。
官方主从臂路线的两个插件（`lerobot-robot-seeed-b601`、
`lerobot-teleoperator-rebot-arm-102`）与本路线无关，已移除。

## 系统架构

```
  Pico 4 Ultra ── 已安装 XRoboToolkit 客户端 APK
        ↓ Wi-Fi
  PC: XRoboToolkit PC Service
        ↓ gRPC
  Python (XRoboToolkit-Teleop-Sample-Python)
        ├── XR 输入：手柄/手部 6DoF 位姿
        ├── Placo IK → 关节角
        ├── 参考整形（限速/限加速度/限加加速度）→ B601-DM 适配器 → motorbridge → 机械臂
        ├── RealSense D435i + D405 双路彩色采集
        └── HDF5 记录（每 episode 一个文件）→ 转 LeRobot 数据集 → 训练
```

## 硬件

| 设备 | 说明 |
|---|---|
| reBot Arm B601-DM | 7 电机（1~3 号 J4340P，4~7 号 J4310），USB-CAN 串口桥 |
| 机械臂串口 | `/dev/rebot_arm`（udev 规则生成，见 rebotarm 的验收记录） |
| Intel RealSense D435i | **必须直插 USB 3.0 口**，序列号 233722070853 |
| Pico 4 Ultra | 已装 XRoboToolkit 客户端 |

## 机械臂参数基线（重要，勿破坏）

电机内部参数已于 2026-10-03 标定并存入 flash，**任何软件打开都是这套值**：

| 关节 | `vel_kp` | `vel_ki` | `pos_kp` | `pos_ki` |
|---|---|---|---|---|
| J1~J3 (4340P) | 0.0125 | 0.004 | 150 | 0.5 |
| J4 (4310) | 0.008 | 0.002 | 70 | 1 |
| J5 (4310) | 0.008 | 0.002 | 60 | 1 |
| J6 (4310) | 0.008 | 0.002 | 60 | 1 |
| J7 夹爪 (4310) | 0.00372 | 0.002 | 50 | 1 |

零点已标定（J1/J7 出厂偏差已修正），**本项目不做电机的零点校准**。

## 必须继承的两条经验（来自 B601-DM 的调试结论）

### 1. 限制加速度，不要只限速度

直接给关节目标（`send_pos_vel` 只给终点）会让电机以最大能力加速：
实测 50 ms 内从 0 冲到 5 rad/s（≈98 rad/s²），力矩尖峰 9.6 N·m，
**激发结构振动**（这台臂刚度高、质量轻、阻尼低）。

本机采用 Placo 做"笛卡尔空间增量 + IK"，天然是连续轨迹，比直接给终点温和。
但 `_send_command()` 里**仍要**：

- 设置合理的 `vlim`（建议 1~3 rad/s，不要用 XRoboToolkit/LeRobot 示例里那种硬编码大值）
- 限制单步位移（相对上一帧的关节变化上限，如 3~5°）

### 2. J4/J5/J6 的 vel_kp 不能低于 0.008

这三个关节出厂 `vel_kp=0.0008` 严重欠阻尼，在持续负载下会产生
**粘滞-滑动弛豫振荡**（实测峰峰 1.57°，周期约 2 s）。

若某天用 MotorBridge Studio 的 `Write Default Params`（会覆盖电机参数），
用下面的命令恢复：

```bash
cd ~/zhaohao/rebotarm
./reBotArm_control_py/.venv/bin/python tools/restore_motor_params.py --apply
```

## 安全须知

- 遥操作前先跑 **MuJoCo 仿真**验证链路，不要直接接真机
- 真机首次运行从**极低速**（vlim 0.3 rad/s 起）开始
- 保持 1 米安全距离，手边能随时断电
- 急停：手柄按键 + 物理断电双保险
- 遥操作中若电源/信号线脱落：**先停程序 → 手臂回到零点 → 再重新上电**

## 进度

| 步骤 | 状态 |
|---|---|
| Pico 端 XRoboToolkit 客户端 | ✅ 已安装 |
| PC 服务安装包下载 | ✅ `xr_toolkit/XRoboToolkit_PC_Service_1.0.0_ubuntu_24.04_amd64.deb`（110 MB） |
| PC 服务安装 | ✅ `roboticsservice` 1.0.0.0 已装到 `/opt/apps/roboticsservice/` |
| 克隆 XRoboToolkit Python 示例 | ✅（只读引用） |
| conda 环境 `xrteleop` | ✅ placo 0.10.1 + pinocchio 3.8.0 + xrobotoolkit_sdk 1.0.2 |
| 离线自检（URDF + IK） | ✅ `python scripts/check_setup.py` 通过 |
| 第一阶段：仿真遥操作 | ✅ 方向/灵敏度/离合器/夹爪/A 键回零 均已验证 |
| 编写 B601-DM 适配器 | ✅ 代码已写（`rebot_b601_teleop/`） |
| motorbridge 装进 conda 环境 | ✅ 0.5.6（与已验证基线同版本） |
| 真机首跑（跟随 / 离合器 / A 键回零） | ✅ 已跑通 |
| 参考整形（抑制结构振动） | ✅ 已实现 + 真机 A/B 实测（峰值力矩降 27%） |
| 夹爪标定（方向 / 行程 / 拍照留证） | ✅ 全开 -3.2431144714 rad / 全闭 +2.5648508072 rad；2026-11-05 20:03 重标，3 次空载开合完成，操作者确认正常 |
| 相机（Global Time / 分辨率 / 取景） | ✅ 1280x720@30 定稿；跨模态对齐残差 0.3 ms |
| 相机绝对延迟标定 | ✅ 55 ms，已做进数据（`t_capture_mono_ns`） |
| 真机控制环性能 | ✅ 单拍 1.3 ms / 预算 20 ms（负载 6%） |
| HDF5 采集器（每 episode 一个文件） | ✅ 30 个字段，自测 11 项全绿 |
| 接真机采集数据 | ⏳ 等 Pico 充电 |
| 转 LeRobot 数据集 | ⏳ |
| VLA 微调 | ⏳ |

## 遗留优化项

1. **J1~J3 的 `vel_kp` 偏低**（0.0125），运动时跟踪滞后被 `pos_kp=150` 放大成力矩。
   目前靠降速（实际 0.3 rad/s）把力矩压在峰值额定的 40%；想再降需要按
   J4~J6 那轮的方法重新标定速度环
2. 相机 55 ms 延迟的相关峰较宽（精度约 ±20 ms），要更准需要更高带宽的运动事件
3. 逐帧曝光/增益元数据在这路流上取不到（值为 −1），需查是否要单独开元数据上报
4. 相机外参（相对机器人底座）尚未标定
