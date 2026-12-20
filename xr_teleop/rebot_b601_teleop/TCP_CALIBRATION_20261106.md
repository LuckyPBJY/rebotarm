# TCP 几何校正与离线验证（2026-11-06）

使用原文件 `xr_teleop/assets/reBot_Arm_DM/urdf/ReBot_Arm_DM.urdf`。
本次新增的临时 URDF 副本已经移除，不另维护模型文件。

## 定义与结果

TCP 取两片未变形柔性指爪最远端之间的中点：末端坐标系 +X 方向取最前端，
两侧居中，Z 为末端 1 mm 指尖带的高度中点。方向继承 `end_link`。

| 相对 end_link 的偏移 | 原定义 | 校正后 |
|---|---:|---:|
| X | 28.544 mm | 28.544 mm |
| Y | 0 mm | 0 mm |
| Z | +1.830 mm | −0.671 mm |

写入 `gripper_tcp_joint` 的 `origin xyz="0.028544 -0.000000 -0.000671"`，
`rpy="0 0 0"`。Z 方向修正 −2.501 mm。
计算应用原 URDF 当前引用的 `soft_gripper_finger_L/R.stl`、视觉 origin、
指爪关节 origin 的变换；没有把裸零件坐标当成装配坐标。

## 底座和支架

`link6 → end_joint → end_link → finger_left/right → 指片 visual` 是使用的装配链。
夹爪本体/固定底座在 `end_link`，`end_joint` 固定变换包含 155.39 mm 平移及旋转。
左右安装支架在 `finger_*_soft_mount`，指片 origin 已由“滑车孔 → 支架 → 指片”配准确定。
支架位置已通过装配坐标体现，不再将其长度额外累加到 TCP。

这只覆盖 URDF 已建模的装配。实物额外垫块、转接底座、装配误差或 TPU 变形
不能由模型自动确认，需要实际测量。

## 控制和录制接入

真机 `teleop_real.py` 和硬件控制器显式默认 `ee_frame='gripper_tcp'`，使用同一原 URDF。
观测 FK、动作 FK、XR 参考、IK task 和录制的 `ee_frame` 跟随实际 manipulator frame。
`ee_offset_m` 明确相对 `end_link`，新增 `ee_offset_reference_frame` 属性。

仿真仍通过原配置解析为 `end_link`，没有修改仿真末端选择或指爪关节运动参数。
旧的 `EE_FRAME_OVERRIDE='end_link'` 是兼容解析默认，真机通过显式 ee_frame 选择 TCP。

启动器默认 `--profile tcp` 保留最近一组运动设置：kp33、scale0.8、vmax0.6、
amax1.5/1.25、jmax100/50、omega7.5、动摩擦过渡4Nm/s，仅切换模型内的末端参考。
新源文件指纹和命令放在 `profiles/runtime_20261106_tcp/`，旧配置留存。
模型/末端切换不代表旧参数在新控制点上已重新完成实机验收。

## 离线检查

```bash
python xr_teleop/rebot_b601_teleop/scripts/check_tcp.py
python xr_teleop/rebot_b601_teleop/scripts/check_tcp_integration.py
python xr_teleop/rebot_b601_teleop/scripts/run_offline_checks.py
python xr_teleop/rebot_b601_teleop/scripts/start_recording.py --dry-run
```

检查覆盖网格指尖中点、底座和支架节点、所有 mesh 路径、真机/仿真末端选择、
3 组机械臂姿态 × 3 组夹爪开合下的固定 TCP 偏移、Placo/Pinocchio 两套 FK、
以 gripper_tcp 为末端的局部 IK 求解，以及 HDF5 中实际帧和模型指纹。
原检查器直接用世界坐标位置相减去比较末端局部偏移，现已改成相对刚体变换。

校正数据：`logs/tcp_geometry_calibration_20261106.json`。
最终离线验证：`logs/tcp_offline_validation_20261106.json`。

这是 **模型几何校正**，不是实物多姿态定点/pivot 标定；
网格误差小不代表实物也具备相同精度。本次检查未连接、使能或运动真机。
