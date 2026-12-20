# 整形器候选：提前处理速度边界

当前仍默认使用操作者认可的原版整形器。新增 `VelocityGuardShaper`，通过
`--smooth-velocity-limit` 显式启用，仅传给真机手臂控制器，夹爪和仿真保持原版。
速度边界版随后已实机试用，用户反馈有改善，但起步、换向和松开停下仍冲。
下面新增的柔和档只完成离线验证，未热切换到正在运行的程序。

## 修复的问题

原版先限制内部加速度和 jerk，再裁剪 `v + a·dt` 到速度上限；
速度触顶时实际加速度突然改变，但内部 `a` 仍可能保持原值。
因此仅对内部 `a` 做差分会漏掉边界冲击。

固定 20 ms、目标阶跃 1.5 rad、vmax=0.9 的例子：

| 关节 | 设置 jerk 上限 | 原版输出速度差分所得峰值 | 候选峰值 |
|---|---:|---:|---:|
| J1–J3 | 200 rad/s³ | 350 rad/s³ | 200 rad/s³ |
| J4–J6 | 100 rad/s³ | 200 rad/s³ | 100 rad/s³ |

候选提前给加速度预留制动余量，使正常连续步进时满足：

```text
v_next = v + a_next·dt
v_next + max(a_next, 0)² / (2·jmax) ≤ vmax
-v_next + max(-a_next, 0)² / (2·jmax) ≤ vmax
```

由此得到允许的加速度范围，再与 amax 和上一拍加速度 ±jmax·dt 取交集。
不再靠最终硬裁速度，不进行位置硬吸附；位置、速度与加速度状态保持积分关系。
这不是机械臂动力学模型，也不是碰撞安全或柔顺性保证。

## 保持的行为

- kp=33、scale=0.8、vmax/amax/jmax/ω 都不变，改善速度边界，不降低阻抗刚度。
- 松开跟随仍立即重置期望速度/加速度并保持，不引入缓慢减速。
- v3 重新跟随锁定、承重补偿和开始移动后的正常跟随保留。
- 夹爪和仿真仍使用原整形器；没有状态插值。
- 明确的停止/重置事件不受连续运动 jerk 上限约束，不能把它们混入“正常连续轨迹”统计。

## 离线结果

`check_velocity_guard_shaper.py` 的 7 项测试覆盖：正反向触顶与收敛、周期抖动、
随机目标跳变、原版超限可被检测、快停及重新接合、默认模式兼容、非法输入。
另用 `check_shaper.py --velocity-guard` 的阶跃/匀速/换向/抖动流程验证候选，现有整套回归 7/7 脚本通过。

对 `logs/stable_20261105_234042_746589.csv` 的一个完整行前缀回放，
包含 482 个跟随步进：原版有 12 个“关节 × 控制拍”超过 jerk 上限，候选为 0。
快停/重新接合按段重置，不计为连续 jerk。回放报告记录了前缀长度和 SHA-256；
原始遥测当时仍在增长，复现必须使用同一前缀。

回放仅输入同一组历史 IK 目标，不预测实际力矩、振动、下沉或真机手感改善比例。
报告：`logs/shaper_velocity_guard_comparison.json`。

## 入口与版本

在仓库根目录的 `xrteleop` 环境下：

```bash
# 默认原版：已认可的控制行为，新代码兼容指纹
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --dry-run

# 仅检查候选启动命令，不启动设备
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --profile smooth --dry-run

# 真机候选入口；需要操作者安排测试，不可与现有遥操作并行启动
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --profile smooth
```

原始 `profiles/stable_20261105.json` 和对应检查记录保留不变。
新增 `stable_20261105_shaper_compatible.json` 记录含候选代码、但明确关闭候选的兼容基准；
`smooth_velocity_guard_candidate.json` 明确启用候选并标为尚未真机验证。
默认启动入口选择兼容基准，不会静默启用候选。

检查记录：[profiles/smooth_velocity_guard_validation.json](profiles/smooth_velocity_guard_validation.json)。


## 2026-11-06：柔和运动档（soft，待真机试用）

针对“起步、换向、停下都有冲”的反馈，新增手臂专用可配置 amax/jmax：

| 参数 | 已试用速度边界版 | soft 候选 |
|---|---|---|
| vmax | 0.9 rad/s | 0.75 rad/s |
| J1–J3 amax | 8 rad/s² | 5 rad/s² |
| J4–J6 amax | 5 rad/s² | 3 rad/s² |
| J1–J3 jmax | 200 rad/s³ | 100 rad/s³ |
| J4–J6 jmax | 100 rad/s³ | 50 rad/s³ |

kp=33、scale=0.8、ω=13、夹爪参数保持不变，仍用速度边界整形和 v3 接合锁定。
松开时仍立即重置期望速度/加速度；主要通过减小运动速度与惯性，争取减轻停止冲击，
不承诺“快停而完全无冲击”。跟随会更慢，滞后增加。

同一段历史目标的 2,555 个有效跟随步进离线回放中，soft 输出满足新限值；
J4 的参考目标跟踪误差 RMS 从约 8.51° 增至 10.32°。
这是参考整形回放，不是实际机械臂误差或实机运动预测。
9 项针对性测试和完整 7 项脚本回归通过。

```bash
# 预览；不启动设备
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --profile soft --dry-run
# 真机试用入口，必须先停掉当前遥操作
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --profile soft
```

新增参数 `--arm-amax` / `--arm-jmax` 接受一个值或六关节列表，只传给手臂控制器。
实际数组写入 HDF5 `shaper` 和 `controller_live` 元数据，启动日志也打印实际值。
默认不传时继续使用原值，仿真与夹爪不变。

当前启动器 `stable` / `smooth` 使用 `*_20261106_limits_compatible.json`，
显式保留各自原有运动上限；旧参数快照与旧指纹文件保留。
新参数见 [soft 配置](profiles/soft_motion_candidate_20261106.json)，
检查记录见 [soft 离线验证](profiles/soft_motion_validation_20261106.json)，
对比报告为 `logs/shaper_soft_comparison.json`。


## 持续推理约束与动摩擦过渡候选

用户要求补偿不能以松开手柄键为依据，因为部署时模型持续推理。
新候选 `soft_ff` 将动摩擦项改为只由执行参考速度和加速度限值计算的无记忆曲线，
零速自然为零、不读取保持标志、不延迟保留旧方向推力。
正常运动的动摩擦项变化率设置为 4 N·m/s；它不是电机总力矩的变化率限制。
soft 档的其余上限、kp 与 scale 保持不变。

遥测曲线回放中，J3 动摩擦单拍变化由约 0.825 降至 0.081 N·m；
CSV 六位有效数字的舍入误差在变化率检查中单独注明。
这不是实际机械臂冲击的改善比例，尚未真机验证。

10 项针对性测试及 8 项脚本回归通过。现有承重交接、XR 门控及数据动作定义的
部署一致性问题仍需单独处理，见 [控制一致性说明](CONTROL_CONSISTENCY.md)。

`start_recording.py --profile soft_ff --dry-run` 仅检查与打印候选命令；
不带 `--dry-run` 会启动真机，需先停止现有遥操作。
当前四种启动档的指纹放在 `profiles/runtime_20261106_ff/`，历史配置保留原位。
候选检查记录为该目录下 `validation.json`。
