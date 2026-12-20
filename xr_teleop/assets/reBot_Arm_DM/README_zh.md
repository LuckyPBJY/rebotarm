# ReBot Arm DM 机械描述包

<p align="center">
  <strong>
    <a href="./README_zh.md">简体中文</a> &nbsp;|&nbsp;
    <a href="./README.md">English</a>
  </strong>
</p>

本目录是可独立复制的 B601-DM 机械描述资源。RS/DM 总体差异及跨引擎复用说明见上一级 [`README_zh.md`](../README_zh.md)。

```text
DM/
├── urdf/
│   ├── ReBot_Arm_DM.urdf                 # 主模型 = 柔性夹爪（TPU 指片 + 金属支架）
│   └── ReBot_Arm_DM_hard_gripper.urdf    # 官方原版 = 硬指片（逐字节等于上游）
├── step/
│   ├── Soft_Gripper_Finger.step          # 上面柔性指片 mesh 的源文件
│   └── Soft_Gripper_Mount.step
└── meshes/
    ├── visual/             # 仅用于 URDF 渲染与配色的分件
    ├── collision/          # URDF 碰撞整件（含柔性夹爪的 4 件：指片 + 支架凸包）
    ├── shared/             # URDF 渲染与 MuJoCo 碰撞共用
    └── mujoco_collision/   # MuJoCo 夹指分段碰撞网格（⚠️ 仍是硬指片版，见下）
```

- `urdf/ReBot_Arm_DM.urdf` 是当前 DM 主模型：机械臂 + **柔性夹爪**（实机装的就是这版）。
- `urdf/ReBot_Arm_DM_hard_gripper.urdf` 是官方原版（硬指片），未做任何改动，可随时切回。
- `meshes/visual/` 包含 35 个仅用于 URDF 渲染和配色的分件。
- `meshes/collision/` 包含 14 个 URDF 碰撞整件（原 10 个 + 柔性夹爪的
  `soft_{left,right}_finger.stl` 与 `soft_{left,right}_mount.stl`）。
- `meshes/shared/` 包含 4 个由 URDF 渲染和 MuJoCo 碰撞共用的夹指滑块、限位块网格。
- `meshes/mujoco_collision/` 包含 6 个 MuJoCo 使用的左右夹指前、中、后段碰撞网格。
- URDF 使用 `../meshes/...` 相对路径，不依赖 ROS package URI，复制整个 `DM/` 目录即可使用。
- ROS 2 运行时模型仍位于 `reBotArm_ros2_DM/src/rebotarm_bringup/description/`，两处模型更新后应同步核对。

## 两个夹爪版本

两版 URDF **只差两个 `finger_*_link` 的视觉/碰撞和指爪关节原点**，其余（机械臂、夹爪基座、
滑车、限位块、齿条）完全一致，可以随时互换：

| | 柔性夹爪（默认） | 硬指片（官方原版） |
|---|---|---|
| URDF | `urdf/ReBot_Arm_DM.urdf` | `urdf/ReBot_Arm_DM_hard_gripper.urdf` |
| 指爪视觉件 | `visual/soft_gripper_finger_{L,R}.stl` + `visual/soft_gripper_mount_{L,R}.stl` | `visual/colored_{left,right}_finger_finger_black.stl` |
| 指爪碰撞件 | `collision/soft_{left,right}_finger.stl`（指片本体，**保持非凸**：肋槽就是真实接触面）<br>+ `collision/soft_{left,right}_mount.stl`（支架**凸包**，224 三角） | `collision/{left,right}_finger.stl` |
| 指爪关节原点 | 左右各内移 1.83 mm（`q=0` 两片刚好贴合） | `0 0 0`（`q=0` 硬指片刚好贴合） |
| **TCP**（末端控制点，`gripper_tcp`） | `end_link` 前伸 **28.544 mm**（两指指尖中点） | 与 `end_link` 重合 | 

> 两版 URDF 都自带 `<link name="gripper_tcp">`：代码按**名字**解析（不硬编码偏移），
> 所以**换 URDF 就自动换成实际夹爪的 TCP**。核对：
> `python ../rebot_b601_teleop/scripts/check_tcp.py`

> 硬指片时代没有"支架"这个件，所以官方每个手指只有 1 个碰撞体；柔性版每个手指有 2 个
> （指片 + 支架）——支架伸出滑车前方，等于夹爪的"掌"，不给碰撞体的话物体会直接穿过去。
> 实测左右指爪碰撞体在 `q=0` 间隙 0.01 mm，和视觉完全一致（`check_gripper_close.py`）。
>
> ⚠️ `meshes/mujoco_collision/` 里的 6 个分段网格仍是**硬指片**版，没有重新生成：
> 本仓库没有任何 MJCF/仿真场景引用它们（只有 README 提到）。如果你要用 MuJoCo，
> 需要按指片分段（前/中/后）重新切一套，告诉我即可。

柔性版的 mesh 保留**零件自身坐标系**，变换写在 URDF 的 `<origin>` 里；这些 origin 是用
**螺丝孔**反解出来的（支架 2×2 四孔 ↔ 滑车四孔；支架侧面三孔 ↔ 指片内侧三孔），
误差 0.0000 mm。重新生成 mesh / 打印 origin：

```bash
python ../rebot_b601_teleop/scripts/make_soft_gripper_meshes.py     # 自动读本目录的 step/
python ../rebot_b601_teleop/scripts/check_gripper_close.py          # 闭合/开口自检
```

细节与踩坑（为什么指爪关节原点要内移 1.83 mm）见
[`../rebot_b601_teleop/README.md`](../rebot_b601_teleop/README.md) 的「柔性夹爪 URDF 资产」一节。

例如，从仓库根目录加载：

```python
from pathlib import Path

urdf_path = Path("Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf")
```
