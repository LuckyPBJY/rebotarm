# ReBot Arm DM Mechanical Description Package

<p align="center">
  <strong>
    <a href="./README_zh.md">简体中文</a> &nbsp;|&nbsp;
    <a href="./README.md">English</a>
  </strong>
</p>

This directory contains the self-contained B601-DM mechanical description resources. See the parent [`README.md`](../README.md) for the overall RS/DM differences and cross-engine reuse guidance.

```text
DM/
├── urdf/
│   ├── ReBot_Arm_DM.urdf                 # main model = soft gripper (TPU fingers + metal mounts)
│   └── ReBot_Arm_DM_hard_gripper.urdf    # upstream original = hard fingers (byte-identical)
├── step/
│   ├── Soft_Gripper_Finger.step          # source STEP of the soft finger mesh
│   └── Soft_Gripper_Mount.step
└── meshes/
    ├── visual/             # Parts used only for URDF rendering and colors
    ├── collision/          # Complete URDF collision meshes (incl. 4 for the soft gripper)
    ├── shared/             # Shared by URDF rendering and MuJoCo collision
    └── mujoco_collision/   # Segmented MuJoCo finger-collision meshes (hard-finger version, see below)
```

- `urdf/ReBot_Arm_DM.urdf` is the current main DM model: arm + **soft gripper** (what is installed on the robot).
- `urdf/ReBot_Arm_DM_hard_gripper.urdf` is the upstream original (hard fingers), untouched, for switching back.
- `meshes/visual/` contains 35 material-separated parts used only for URDF rendering and colors.
- `meshes/collision/` contains 14 complete URDF collision meshes (the original 10 plus
  `soft_{left,right}_finger.stl` and `soft_{left,right}_mount.stl`).
- `meshes/shared/` contains four finger-carriage and travel-stop meshes shared by URDF rendering and MuJoCo collision.
- `meshes/mujoco_collision/` contains six MuJoCo collision meshes for the front, middle, and rear segments of both fingers.
- The URDF uses `../meshes/...` relative paths and does not depend on ROS package URIs. Copy the complete `DM/` directory to use it.
- The ROS 2 runtime model remains in `reBotArm_ros2_DM/src/rebotarm_bringup/description/`. Compare and synchronize the two locations after model updates.

## Two gripper versions

The two URDFs differ **only in the two `finger_*_link` visuals/collisions and the finger joint
origins**; everything else (arm, gripper base, carriages, travel stops, racks) is identical:

| | Soft gripper (default) | Hard fingers (upstream) |
|---|---|---|
| URDF | `urdf/ReBot_Arm_DM.urdf` | `urdf/ReBot_Arm_DM_hard_gripper.urdf` |
| Finger visuals | `visual/soft_gripper_finger_{L,R}.stl` + `visual/soft_gripper_mount_{L,R}.stl` | `visual/colored_{left,right}_finger_finger_black.stl` |
| Finger collision | `collision/soft_{left,right}_finger.stl` (exact, **non-convex**: the rib slots are the real contact faces)<br>+ `collision/soft_{left,right}_mount.stl` (mount **convex hull**, 224 tris) | `collision/{left,right}_finger.stl` |
| Finger joint origin | shifted 1.83 mm inward per side (`q=0` = the two TPU fingers just touch) | `0 0 0` (`q=0` = hard fingers just touch) |
| **TCP** (end-effector control point, `gripper_tcp`) | **28.544 mm** in front of `end_link` (midpoint of the two fingertips) | coincides with `end_link` |

> Both URDFs carry their own `<link name="gripper_tcp">`; the code resolves it **by name**
> (no hard-coded offsets), so **switching the URDF switches the TCP automatically**. Verify with
> `python ../rebot_b601_teleop/scripts/check_tcp.py`.

> The hard-finger model had no "mount" part, so each finger carried a single collision body;
> the soft version has two per finger (finger + mount) because the mount sticks out in front
> of the carriage like a palm. Measured: the two finger collision bodies are 0.01 mm apart at
> `q=0`, identical to the visuals (`check_gripper_close.py`).
>
> The six meshes in `meshes/mujoco_collision/` are still the **hard-finger** segments; nothing
> in this workspace references them (no MJCF). If you use MuJoCo, the soft finger needs its own
> front/middle/rear split - ask and it can be generated.

The soft meshes keep the **part's own coordinate system**; the transforms live in the URDF
`<origin>` and were solved from the **screw holes** (mount 2x2 pattern <-> carriage pattern;
mount side triangle <-> finger inner triangle), with 0.0000 mm residual. Regenerate /
re-print the origins with:

```bash
python ../rebot_b601_teleop/scripts/make_soft_gripper_meshes.py     # reads step/ by default
python ../rebot_b601_teleop/scripts/check_gripper_close.py          # closing/opening self-check
```

Background and pitfalls (why the joint origin needs the 1.83 mm shift) are in
`../rebot_b601_teleop/README.md`, section "柔性夹爪 URDF 资产".

For example, load it from the repository root with:

```python
from pathlib import Path

urdf_path = Path("Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf")
```
