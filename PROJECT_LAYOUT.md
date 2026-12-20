# 项目导航与维护约定

本次整理新增导航、当前基准和统一脚本入口，保持现有模块、资源、数据路径兼容。

## 运行链路

```text
scripts/start_recording.py                 当前基准入口，支持 --dry-run
  └─ scripts/teleop_real.py                原有真机入口，仍可直接使用
      └─ hardware_controller.py           XR、反馈快照、IK、命令与相机调度
          ├─ joint_controller.py          MIT、摩擦补偿、承重保持与重新跟随锁定
          ├─ reference_shaper.py          原版速度/加速度/加加速度参考整形
          ├─ velocity_guard_shaper.py     显式启用的速度边界候选
          ├─ safety.py                    回零与整形辅助
          ├─ interface/...dm_interface.py 官方控制库和电机接口
          ├─ camera_process.py            每台相机独立子进程
          │   └─ shm_frames.py            JPEG 共享内存环
          └─ recorder.py                  曝光配对、状态快照选择与 HDF5
```

`config.py` 是公共配置。真机 scale 使用 `DEFAULT_REAL_SCALE_FACTOR=0.8`；
仿真仍使用 `DEFAULT_SCALE_FACTOR=1.0`。真机稳定启动还需要显式
`--enable-hold-transfer`，单独运行 `teleop_real.py` 不会自动打开该选项。
当前启动器会带上该选项；本次没有修改仿真路径。

## 脚本分类

以下表格用于选择入口，不按文件名推断“运行就安全”。

| 类别 | 入口 | 设备影响 |
|---|---|---|
| 当前基准启动 | `scripts/start_recording.py` | 默认启动真机和相机；`--dry-run` 只检查与打印 |
| 离线统一回归 | `scripts/run_offline_checks.py` | 不连接设备；`--include-ring` 增加共享内存进程测试 |
| 真机控制 | `scripts/teleop_real.py` | 连接并使能电机 |
| 仿真 | `scripts/teleop_sim.py`、`scripts/sim_joint_controller.py` | 仿真入口，独立于当前真机基准 |
| 只开相机检查 | `scripts/verify_camera_pipeline.py`、`scripts/measure_dual_camera.py`、`scripts/camera_preview.py` | 启动相机；不属于离线回归 |
| 数据检查 | `scripts/check_dataset.py` | 只读 HDF5；“可训练片段”筛选是分析口径，不是录制开关 |
| 图像/状态时间分析 | `tools/analyze_capture_alignment.py` | 只读现存 HDF5；不按跟随状态过滤保存行 |
| 快停/下沉分析 | `tools/analyze_clutch_transitions.py` | 只读 CSV，使用当前 URDF 的 FK 估算位移 |
| 硬件标定和实验 | `scripts/gripper_*`、`identify_gravity.py`、`measure_*`、`tools/test_gripper_gain.py` 等 | 可能连接、运动或写参数，先读各脚本用途 |
| 原始电机工具 | `tools/restore_motor_params.py`、`tools/read_arm_state.py` 等 | 并非统一离线回归的一部分 |

表中 `scripts/` 相对 `xr_teleop/rebot_b601_teleop/`，`tools/` 相对仓库根目录。
统一离线回归只运行明确列出的 9 个脚本，不扫描执行全部 `test_*` 或 `check_*`，
避免把真机实验误作单元测试。

## 数据、标定与历史资料

- 根目录 `checkpoints/<任务language>/<checkpoint目录>/`：模型权重，与 `deploy/` 同级；`deploy/manifest.json` 中的 checkpoint 路径相对 `deploy/`，因此以 `../checkpoints/` 开头。迁移项目时同时保留这两个目录，权重不纳入 Git。
- `datasets/session_*/ep_*.h5`：每个片段一个文件，默认保存到项目根目录。`xr_teleop/datasets` 仅为历史路径的兼容链接，不保存第二份数据。没有文件就不能凭历史报告恢复图像。
- `xr_teleop/rebot_b601_teleop/logs/*.csv`：逐拍反馈、命令、力矩等遥测，不等同于图像数据集。
- `logs/gripper_calib.json`：夹爪重标历史。实际运行端点以当前配置和启动记录为准。
- `logs/gravity_ff_*.json`：不同模型/版本的拟合或候选。当前基准重力前馈为 0，不能挑一个文件就启用。
- 根目录的 `logs/`、`captures/` 和官方库下的同名目录属于早期或独立工具输出，不合并覆盖。
- `_original_meshes/`、`*.bak_before_*` 是模型修改前的备份，保留原位。
- `docs/` 和上游代码目录已有忽略规则；新维护说明放在根目录或本包内，以免被误忽略。

分析示例（把路径替换成实际存在的数据）：

```bash
python tools/analyze_capture_alignment.py datasets/session_实际时间 \
  --output xr_teleop/rebot_b601_teleop/logs/alignment_实际时间.json

python tools/analyze_clutch_transitions.py 路径/telemetry.csv \
  --output-prefix xr_teleop/rebot_b601_teleop/logs/stability_实际时间
```

## 版本与后续维护

根 Git 仓库和 `reBotArm_control_py/.git` 独立，不能用根仓库的提交号代表官方库的本机改动。
基准 JSON 记录关键源文件的 SHA-256、官方库 HEAD 和观测到的 Python 依赖版本；
它不替代完整环境锁定或电机内部参数备份。

修改控制器前先读取 [当前基准](xr_teleop/rebot_b601_teleop/CURRENT_BASELINE.md)，
修改后跑统一离线回归。需要真机验证时取得操作者授权；不得通过整理任务使能或运动机械臂。
参数基准升级时另存新版本和验证结论，不静默覆盖已有基准指纹。

待处理问题：SDK/相机退出流程、严格配对造成的采样空档、反馈缓存年龄无法直接从 SDK 读取。
这些与本次结构整理分开处理，避免整理过程中改变已认可的控制行为。
