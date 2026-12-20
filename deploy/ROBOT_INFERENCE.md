# ReBot 机械臂推理接入

模型权重、归一化和正式遥操底层源码/参数保持原样。平台适配位于 `robot_inference/`，
模型加载位于 `scripts/runtime_policy.py`，推理时RTC采样位于 `scripts/inference_rtc.py`。

## 模型与RTC开关

任务通过 `--task "任务语言目录名"` 选择，默认保留水果任务。列出已配置任务：

```bash
./deploy/robot.sh tasks
./deploy/robot.sh launch --task "Stack all three blocks on top of one another in the plate" --model baseline --no-rtc --tasks 3 --task-seconds 90
```

上面的命令只预览，不打开设备。`--task` 同时传给模型服务和控制器；language 强制取
`checkpoints/<目录名>` 的目录名，checkpoint、资产 ID、归一化统计、预热样例和离线报告随任务切换。
checkpoint 的原始训练契约保留原样，先校验后设置运行时 language；归一化不重新拟合。
水果 baseline/RTC 步数为 130000/67500，方块两版均为 197500。多个任务复用同一套推理代码与环境。
同一任务的模型选择和运行时 RTC 开关仍彼此独立，以下表格中的步数仅对应水果任务。

`--model baseline|rtc` 只选择checkpoint；`--rtc` / `--no-rtc` 只控制运行时RTC。
默认仍是 `--model rtc --rtc`。开关不再自动更换模型。

| 模型 | 运行时开关 | 自动选择的方法 |
|---|---|---|
| baseline130000 | --no-rtc | 普通异步动作块重规划 |
| baseline130000 | --rtc | 推理时RTC，VJP/inpainting引导 |
| RTC67500 | --no-rtc | 同一RTC权重的普通无前缀推理 |
| RTC67500 | --rtc | 训练式前缀执行 |

高级选项 `--rtc-method inference` 可让RTC67500也使用推理时引导，必须单独验证。
`--rtc-method trained` 仅适用于训练式RTC checkpoint；baseline使用该选项会在打开设备前报错。
状态与服务metadata分别标明checkpoint训练信息、`execution.rtc_enabled`和`execution.rtc_method`。

训练式执行使用原有干净前缀与逐动作时间条件，不改变checkpoint配置。
推理时RTC使用已提交前缀和旧队列后续动作，在每次去噪中对动作变量求VJP，
引导新动作块与旧计划一致。权重不更新；不会把baseline伪装成经过RTC训练的模型。
实现参考[原论文](https://arxiv.org/abs/2506.07339)及[作者代码](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py)，
转换为OpenPI的t=1噪声、t=0干净约定。引导仅约束7个真实动作维度，保留完整原模型32维采样。

普通模式不发送RTC字段，推理在后台进行；返回后裁掉已过去的整数策略步再替换未来队列。
RTC模式保留已提交前缀，晚于前缀期限的结果丢弃。两者都不做状态插值、不重播过期动作。

## 与数采共用的部分

采集：Pico → 手柄映射 → TCP目标 → IK → 整形前action。
推理：实测状态＋双相机 → 所选模型/算法 → 动作队列 → 相同整形前action入口。

继续使用正式V5的同步整形、连续重力补偿、摩擦/惯性补偿、速度反馈、保持交接、限位、
MIT下发与夹爪接触控制。启动仍校验正式manifest指纹。直接run只读验证MIT模式和TMAX；
一键launch在全部电机失能、反馈新鲜且静止时可将CTRL_MODE从2恢复为1，逐轴回读，
不修改增益、标定或TMAX，也不执行参数持久化。其他模式或已使能状态会拒绝启动。

状态经数采的 `recording_layout.state_values()` 转换，输入 `obs/joints/qpos` 是六个实测关节角
及0张开/1闭合；不把原始夹爪电机角或行程直接送入模型。
双相机继续使用独立采集进程，D435i为base、D405为wrist，腕部180度旋转在原采集进程完成。
推理仅读取缓存，不抢录制FIFO；JPEG转RGB后按原分辨率送入原预处理。
调度线程只选择不可变JPEG快照并检查新鲜度；解码、RGB复制和通信在异步推理请求线程完成，
快照保持采集时的状态与策略步号。不会为了每拍检查图像而重复解码，也不会重标旧状态。
30Hz策略时钟是独立线程；相机缓存收集、命令文件轮询和状态JSON写入由管理线程处理，
经命令队列交给策略时钟执行，文件I/O不能直接阻塞动作发布。原漏整拍保护不变。
推理进程及相机子进程的OpenCV固定1线程，避免默认24线程与50Hz控制计算争抢CPU。
服务在监听前对RTC前缀做10轮预热；每轮任务也在保持期间按实际delay预热4轮，
预热动作全部丢弃。随后重新获取当前step0的新鲜状态和图像，再生成可执行的bootstrap，
不沿用预热前的旧观测。延迟测量包含JPEG解码与RPC，并保留相同的10步训练式上限。

推理侧图像统一使用采集进程的`host_rx_mono_ns`，与反馈读取、策略调度共用主机单调时钟；
相机GlobalTime映射时间只作诊断，不参与推理配对或新鲜度判定。相机采集及录制代码保持原样。
每次选最新wrist、最近base和当前策略步内最近的完整实测状态。状态在实际读取时标记策略步，
不重新标记旧观测。状态最多100ms、图像最多500ms；保留采集端20ms相机前偏容差，不插值。
输出为六个绝对关节目标及夹爪值；物理限位裁剪与夹爪0.5阈值分类在进入队列前完成，
使RTC前缀与实际提交给底层的action一致。策略30Hz更新，底层50Hz保持/整形和发送。
不初始化Pico、不读跟随键、不运行IK求解；FK和动力学模型继续用于控制和记录。

checkpoint位于项目根目录，保持任务语言目录；下列路径相对`deploy/`：

```text
../checkpoints/pick fruits and put them in the basket/
├── baseline_130000/
└── rtc_67500/
../checkpoints/Stack all three blocks on top of one another in the plate/
├── baseline_197500/
├── rtc_197500/
├── configs/
├── assets/sample_observation.npz
└── manifest.json
```

## 启用设备前的离线验证

```bash
cd /home/fsh/zhaohao/rebotarm/deploy
./robot.sh run --model baseline --rtc        # 只读打印配置和验证状态
./robot.sh run --model baseline --no-rtc
/home/fsh/miniconda3/envs/xrteleop/bin/python tests/test_robot_inference.py
/home/fsh/miniconda3/envs/xrteleop/bin/python tests/test_task_supervisor.py
./run.sh python tests/test_inference_guidance.py
/home/fsh/miniconda3/envs/xrteleop/bin/python tests/validate_mode_matrix.py
```

矩阵验证器串行测试五种支持组合，一次只加载一个模型，并关闭每个自有服务。
使用包内历史观测和模拟50Hz反馈，不打开串口、相机或机械臂SDK。
结果汇总为 `var/rtc_mode_matrix.json`，各组合为 `var/preflight_<model>_<method>.json`。
方块等非默认任务的报告保存在 `var/tasks/<任务名哈希>/`，并绑定任务名、language、归一化及
checkpoint 数据指纹；另一个任务的通过报告不能用于当前任务。任务选择测试为 `tests/test_tasks.py`。
验证某个任务时，在矩阵命令后加 `--task "任务目录名"`；服务器、独立验证器和 smoke 入口也接受该参数。
包含CPU引导算法检查、模型通信、前缀精确保持、实际往返延迟、30/50Hz调度及故障检查。
首次或控制链路改动后还需集成验证：

```bash
/home/fsh/miniconda3/envs/xrteleop/bin/python tests/validate_mode_matrix.py --trained-first --trained-repeat 100 --integrated-seconds 90
```

这会并发执行真实V5关节控制计算、2.5ms模拟反馈、原尺寸JPEG回放及真实GPU模型，
并在管理线程每次状态写入前注入60ms停顿，验证该停顿不会阻塞策略时钟；
物理SDK构造和Pico初始化均被禁止。通过报告为`var/integrated_runtime_validation.json`；
真机入口也校验该报告与当前实现指纹，避免仅靠轻量反馈计数模拟就放行。

也可单独验证一个组合，在两个终端分别运行（两边参数一致）：

```bash
./run.sh serve --model baseline --rtc --host 127.0.0.1 --port 8013
/home/fsh/miniconda3/envs/xrteleop/bin/python scripts/validate_robot_inference.py --model baseline --rtc --port 8013
```

delay同时覆盖实测P95加一策略步与全部测得的最大延迟；两者所需步数取较大者，
仍检查最大延迟严格小于所选覆盖时间。测量明细保存在`var/latency_<model>_<method>.json`，失败也保留。
训练式RTC最多10步是训练契约；推理时RTC最多24步是50步horizon的滚动队列覆盖预算。
不能用增大delay绕过训练式模型的10步上限。队列阈值随测量结果设置。
未通过余量检查或持续调度检查的组合标记失败，不能启用设备。

真机入口必须同时匹配当前实现指纹、当前控制/任务流程/引导验证、对应模型与方法的端到端报告和
实际服务metadata（设备、驱动、去噪步数、归一化等）。过期或失败的报告在构造设备前拒绝。
代码或部署配置变化后，需要重启服务并重新验证；不会自动跳过检查。

## 真机操作入口（本次未执行）

推荐从仓库根目录使用一条命令启动服务和控制器。例如普通baseline，执行3次任务，每次最长30秒：

```bash
cd /home/fsh/zhaohao/rebotarm
./deploy/robot.sh launch --model baseline --no-rtc --tasks 3 --task-seconds 30 --execute-hardware
```

`--tasks`（别名`--rounds`）是任务次数；`--task-seconds`（别名`--round-seconds`）是每轮最长执行秒数，
从首次动作开始计时，不改变去噪步数。省略`--execute-hardware`只预览，不启动服务或打开设备。
模型和RTC选项与独立入口相同。端口默认自动选择空闲localhost端口，也可用`--port`指定；
已有本部署模型服务时会提示先关闭，不接管或终止其他进程。

交互顺序：

1. 自动加载、预热模型；提示后摆好并托稳机械臂，按Enter使能当前位置保持。
2. 松手确认稳定后，先按Enter平滑回零；回零成功后，再按Enter开始第一轮推理。初始回零失败会中断流程，不开始推理，也不计入任务次数或录制。
3. 停稳后输入`y`成功或`n`失败，结果立即写入该运行目录的`tasks.json`。
4. 按Enter平滑回零，成功后保持冻结；再按Enter开始下一轮。
5. 最后一轮同样标注并回零；托稳后按Enter退出、卸力并关闭自有模型服务。

每轮达到设定秒数自动保持，也可提前按Enter结束。

回零复用正式V5的连续action五次轨迹、现有限速/加速度/jerk、补偿和MIT下发；
严格到位仍要求最大零位误差小于1.5度、速度小于0.05rad/s，且位置/速度参考已到零。
若参考已到零、机械臂已停稳、支撑和反馈正常，但实测最大残差在1.5至5度之间，
会显示六个关节的残差并保持冻结，要求额外按Enter确认接受当前起点；再按Enter才开始推理。
参考到零的证据取自回零结束、保持交接之前；保持阶段的参考会按正式V5重设为实测角。
确认时由控制线程重新检查实时位置、速度和健康状态，超过5度或出现异常则拒绝继续。
初始回零和每轮结束回零均使用此规则，确认结果和残差记录在运行/任务JSON中，不增加H5字段。
回零未满足上述条件会保持并中断流程。运行中输入`q`或Ctrl+C会中断任务并保持，
仍需托稳后按Enter才卸力；终端输入断开时保持，可在托稳后从另一终端执行`./deploy/robot.sh control exit`。

每轮从新观测bootstrap，不继承上一轮动作队列。计时由控制器执行，结果标注在模型外完成。
默认只保存任务结果；额外加`--record`可每轮保存一个原有九字段H5，不改变H5结构。
`y`和`n`都会确认保存H5，失败任务也有可用记录；中断且未确认的录制保留`.tmp`。
记录起于每轮启动前，止于结果标注后，回零不包含在本轮H5中。
结果和日志位于`deploy/var/tasks_<时间>/`，`deploy/var/live_inference_current.json`指向最近运行。
数采与推理H5统一保存到项目根目录`datasets/session_<时间>/`，`tasks.json`逐轮关联文件路径。
旧的`xr_teleop/datasets`为兼容链接；历史报告和已有查看器仍能访问同一份数据，不占第二份空间。

独立服务与控制器入口仍可使用：

模型服务使用包内Python3.11；机械臂使用原SDK Python3.12。客户端msgpack仅放在
`var/client_deps`，没有覆盖SDK或模型环境。先完成上面的离线检查，再在现场条件具备时执行：

```bash
./run.sh serve --model baseline --rtc --host 127.0.0.1 --port 8000
./robot.sh run --model baseline --rtc --execute-hardware --port 8000
```

关闭RTC时，两条命令都改用 `--no-rtc`，模型参数保持不变。选择训练式模型则改为 `--model rtc`。
不带`--execute-hardware`时只打印方案。带该参数会连接相机/串口、使能当前位置保持，初始冻结；
delay和队列阈值默认从对应已通过的离线报告读取，不直接开始模型运动。
旧的 `serve --policy baseline|rtc` 是模型选择别名，可以与RTC开关组合。

```bash
./robot.sh status
./robot.sh control start             # 新观测bootstrap，再开始动作
./robot.sh control hold              # 带支撑冻结并取消旧队列
./robot.sh control home              # 停止模型，沿正式V5轨迹回零后冻结
./robot.sh control record            # 开始.tmp，等效B开始
./robot.sh control save              # 确认.h5，等效B保存
./robot.sh control discard           # 丢弃，等效Y
./robot.sh control exit              # 原收尾失能流程；先托稳
```

命令按会话ID隔离并逐条排队；`last_command_id`表示已读取的命令。
录制不依赖模型是否运行，保持期间仍按原逻辑保存九字段；未确认的段落保留.tmp。
切换模型/算法时先hold并保存，再托稳、exit结束当前控制器，关闭旧服务，启动新组合。
新组合从冻结和新观测开始，旧队列不会跨模式复用。

观测过期、队列耗尽、通信异常、漏整拍或底层漏消费时停止发布并保持。
`robot_status.json`保留故障相机、接收帧龄、相机时钟帧龄、帧号、接收间隔和最后故障；
任务中断时也写入该任务的`fault`字段。500ms过期保护继续生效，不重标旧图像时间戳。
退出仅排队一次exit命令，等待原控制线程卸力、关闭串口后退出；不等待已经退出的状态线程回执，
也不会因缺少回执而追加SIGINT打断收尾。控制器接收SIGINT时仅请求工作线程正常停止，避免重复卸力/断串口。
底层原有反馈/补偿/限位/发送保护继续生效，恢复必须显式start。
离线验证确认软件链路；实际相机、串口、机械臂及任务效果仍需现场验证。

2026-11-17反馈调用边界修复：推理控制器仅对已校验SDK中的原生反馈批读符号使用
`PYFUNCTYPE`，在该次有界调用期间保留控制线程的GIL，避免其他Python线程在原生批读
完成后拖延返回。相同指针、库哈希、ABI和原始反馈值保持不变；原SDK及正式遥操代码不改动。
单次8ms、总计12ms、组间偏差4ms的检查继续生效；真实超时、缺包、过期及故障后的显式恢复规则保留。
状态JSON新增`feedback_call_boundary`，记录调用墙钟时间和控制线程CPU时间；反馈错误消息包含
具体拒绝原因、主机调用耗时及原生耗时。该修改会在原生等待期间延迟同进程其他Python线程，
因此离线组合验证必须覆盖RTC调度。8ms是检查预算，并非操作系统/驱动阻塞的硬上限；
实际原生超时在调用返回后继续被拒绝。系统调度导致的停顿仍可能触发原有保护。

`tests/test_feedback_boundary.py`使用完全不含设备访问的C ABI模拟，复现GIL争用并验证真实
超时/缺包不会被掩盖。组合验证也使用该C反馈模拟，不再以Python的`sleep`代替原生读取。
启动检查要求当前版本的`var/feedback_boundary_validation.json`及带C反馈模拟的组合验证报告。
这证明了可复现GIL争用的修复效果，不代表已证实此前两次真机停顿均由GIL引起，也不替代现场验收。

策略漏拍的运行时隔离：推理控制器使用`spawn`创建只负责JPEG解码和websocket通信的子进程，
主进程只发送已经配对的压缩观测并接收小型动作数组；动作限位、夹爪二值化、RTC前缀检查和
30Hz队列推进仍在原位置执行。子进程不接收机械臂对象，也不继承设备FD。冻结先停止动作发布，
再结束该会话拥有的RPC进程；再次开始建立新进程与新队列，不复用上一轮预测。

进入控制生命周期前清理循环垃圾，运行期间关闭该进程的自动循环垃圾回收，全部工作线程和
RPC进程结束后恢复原设置。引用计数释放仍正常工作。模型服务和RPC进程保留自动GC，但在
预热后冻结静态导入/模型对象图，避免每次大回收重复扫描静态堆。启动脚本仅对自身进程禁用
NumPy的大页建议，不修改Linux全局设置、模型数值、权重、归一化、机械臂参数或原有控制、反馈和RTC时限。
新增IPC响应看门狗为3秒，原网络接收超时仍为2秒；动作有效期、队列耗尽和RTC前缀截止保护继续独立生效。

离线验证同时使用这些隔离设置，往返耗时包含RPC子进程的IPC、解码及网络成本。启动检查还
要求当前版本的`policy_runtime_validation.json`、真实C反馈模拟、独立RPC进程已关闭，以及
控制期间自动GC关闭的组合测试证据。故障注入确认：80ms的原生GIL占用可拖慢同进程时钟，
隔离后不再阻塞主进程时钟；该结果是可重复的致因证明，并非对历史62.5ms停顿的唯一归因。

## RECAP 模式（2026-11-25）

`--recap` 是独立于 `--model` 和 `--rtc` 的开关，默认关闭；`--no-recap` 显式使用原流程。
普通任务从 `checkpoints/<language>` 加载，RECAP 从 `checkpoints/RECAP/<language>` 加载。
RECAP 使用 manifest 中的准确 prompt（本次方块任务包括末尾句号），保持训练权重、norm 和 RTC 契约原样。
当前 RECAP 包只有 `rtc` profile、OOF step260000（2026-12-04 更新），选择 `baseline` 会报错，不会回退到其他任务。旧 step190000 完整包已迁移到外置 Music 目录，保留供回退；最新离线验证见 `deploy/var/recap_oof260000_20261204/`。

以下命令只预览启动配置，不打开设备：

```bash
./deploy/robot.sh tasks --recap
./deploy/robot.sh launch \
  --task "Stack all three blocks on top of one another in the plate." \
  --recap --model rtc --rtc --record --tasks 3 --task-seconds 90
```

执行真机仍需明确增加 `--execute-hardware`，并通过当前版本的离线门禁。
真实 Pico 输入和实际接管效果需要另外验证；离线验收使用合成 Pico 输入、模拟电机和录制图像。
RECAP 硬件控制进程使用真实 XR 客户端，模型服务和录制进程不连接 Pico 或电机。
使用人工功能前需连接 XRoboToolkit PC Service 和 Pico；普通推理继续使用 NoXR，不增加 Pico 依赖。
头显 XRoboToolkit 的 **Tracking → Controller** 和 **Data & Control → Send** 必须开启。
仅显示 WORKING、PC Service 端口可连接或输入时间戳更新，不代表手柄数据已发送。
未勾选 Controller 时，Tracking 包可能只有 Head/Hand，SDK 的手柄位姿、摇杆和侧键会保持零值；此时应先恢复头显手柄数据输出。

输入处理在七维实测状态分位数归一化后、padding 到32维前构造：

```text
Task: Stack all three blocks on top of one another in the plate., State: <7个分箱值>;
Advantage: positive;
Action:
```

`--no-rtc` 只关闭动作前缀机制，不移除 RECAP 的 Advantage 条件。当前方块任务按 2026-12-05 的操作要求恢复使用 `positive`，由任务 manifest 的 `advantage_condition` 决定，原启动命令不变。输入编码与服务元数据均读取同一条件，客户端拒绝条件不匹配的服务。包内原始交接和选型报告也使用 `positive`；历史 negative 条件数据和验证记录保留。
服务元数据包含 `recap_enabled`、`advantage_condition`、`encoding_version`，客户端和离线报告核对它们。

RECAP 推理任务中，按右手柄 **A** 键进入人工，再按一次交回模型；按住不重复触发。右摇杆按下不再切换接管。此推理入口的 A 键不触发回零，回零仍通过终端 Enter 流程执行；示范数据遥操录制链路的按键和回零逻辑保持不变。
人工阶段沿用已接受的 Pico 相对控制、跟随键、scale0.8、夹爪映射和 V5 整形/补偿。
模型切入 Pico 时，夹爪继承电机控制线程最后采用的开合指令，而不从物体撑开的实测角度推断开合，也不直接采用扳机初值。扳机先对齐该开合状态，再恢复原来的绝对 0/1 控制：例如原指令为闭合、扳机松开时，接管后继续闭合，先按下扳机完成同步，再松开才张开；若原指令张开、扳机已按住，则先松开同步，再按下才闭合。
夹爪同步不阻塞机械臂跟随。同步前，实际控制和录制 action 中的夹爪位都保持交接前最后指令；同步后才随扳机变化。每次新的人工接管重新同步，退出人工后不限制新模型动作的夹爪指令。`gripper_takeover` 状态中的 `active`、`command` 和 `synchronized` 用于确认当前人工夹爪同步状态，不增加 H5 数据字段。
接管取消旧模型队列及在途结果；返回模型使用最新观测重新 bootstrap，首块为空 RTC 前缀。
等待新模型动作期间保持支撑，直到电机控制线程实际采用新动作才恢复模型来源。
人工接管不中断任务计时，也不中断相机、obs 和 action 录制。
RECAP 使用独立的 `recap-pico-input` 线程读取 Pico 并完成 IK；图像读取、文件命令和状态写盘仍由管理线程负责，不能占用人工输入更新预算。输入节流仍为 20 ms，电机线程仍拒绝超过 100 ms 的人工 action，不重用过期动作，也不自动恢复故障后的运动。线程随控制器一起启动、停止，并在关闭 SDK 前完成退出。`robot_status.json` 的 `pico_input` 保存当前处理阶段、样本年龄及最近一次超时快照，不增加 H5 字段。
`--task-seconds` 是每轮最长时间；任务提前完成时，按 Pico **X** 或终端 **Enter** 结束本轮并保持。
X 在模型和人工阶段都有效，与 A 接管键分开；按住只触发一次，下一轮需松开后再按。
结束时截止录制，终端显示实际时长；随后输入 y/n 标注结果、保存，再按 Enter 回零和开始下一轮。
X 不自动标注成功，不自动回零，也不卸力；没有提前结束操作时，仍由控制器按最长时间结束。
推理的初始回零和每轮后的回零同时发送夹爪张开意图（0），沿用既有夹爪整形、标定与张开端限位保护。
回零完成同时检查六轴停稳和夹爪到达受保护的张开位置；夹爪未到位或反馈无效时不允许确认回零进入下一轮。
回零中发生反馈、发送或支撑健康故障时，在故障拍锁存首个中断原因并立即发布失败状态；即使下一拍反馈恢复，也不把它覆盖成“参考尚未到零”。状态中的 `home.interruption` 保留故障时刻和各次反馈尝试缺少新数据的关节/夹爪。保持冻结，不自动重试或继续运动；只有明确的新回零命令才清除上一轮中断记录。反馈完整性、采集时限及回零容差保持原值，示范遥操链路不改。

`--recap --record` 复用原腕部驱动配对和独立写盘进程，保留原九个数据字段，并新增：

| 数据集 | 含义 |
|---|---|
| `action/source` | `uint8[T]`，0模型、1实际采用的 Pico 操作按键输入、2系统启动/保护保持、3人工切换交接或无操作支撑；与同一 action 快照保存 |
| `success` | 标量 `int8`，确认后1成功、0失败；未标注 tmp 中为-1 |

任务停止时先固定单调时间截止边界，后台完成配对和封存 tmp，然后提示 y/n。
标签等待与随后回零不进入本条任务；y和n都发布完整h5。结果未知、异常中断或采集不完整保留tmp。
保存命令分两步确认：控制器接收人工标签后先回传命令 ID，主流程再等待写盘进程发布 h5。
命令回执不代表文件已经保存；收到写盘进程的发布成功结果才标记该轮数据已保存。发布成功后，即使自动迁移已移走源目录中的 H5，也不会误判保存失败。
单轮封口、质量检查或文件发布失败时保留 `.tmp`，在 `tasks.json` 记录 `recording_status=skipped`、错误原因和已知临时文件路径；人工 y/n 任务结果单独保留。流程仍按 Enter 回零并张开夹爪，再按 Enter 开始下一轮，不因这一轮无法保存而结束所有任务。
RECAP 开录前对相机就绪最多等待 2 秒，等待在逐拍检查中完成，不阻塞电机控制。就绪判定使用相机的 PC 接收时间及连续新帧进度；相机曝光时钟调整不会被误认成图像已停止，保存文件的配对时间戳和质量门槛保持原样。
相机暂未就绪属于本次开录请求的可恢复错误，不写入永久写盘错误。每次开录通过独立请求 ID 确认结果，相机恢复后下一次请求重新检查；跳过没有创建文件的请求不会占住待标注片段，也不会提示存在临时文件。磁盘、积压和写盘进程的真实错误保持原有保护。
RECAP 的质量/发布拒绝只释放当前片段，写盘进程继续处理下一轮，不删除失败片段或降低图像质量门槛。若写盘进程本身不可用，该轮跳过录制，推理与人工标注继续；终端明确提示，不能将未录制任务计作已保存。控制器失联、机械臂反馈故障、回零失败和用户中止仍按原流程停止。
离线回归通过真实文件命令、状态回执和 H5 写盘进程验证“首轮图像时间异常保留 tmp、下一轮正常发布”，不放宽等待超时。
episode属性保存任务文本、起止时间、终止原因和文件生命周期；不恢复原始诊断/配置/flags数据集。
人工成功救回的任务可以标成功，但统计自主成功率时应排除有人工区间的任务；对新标注文件，Pico 操作 1 和人工交接/支撑 3 都表示发生过人工介入。
人工模式下，来源按实际采用的同一份 Pico 输入标注：跟随键有效按住（即使目标静止）、夹爪扳机按住、或夹爪扳机从按下变为松开的输入记 1；未按跟随键、扳机松开且没有新的扳机操作时记 3。A 只切换控制权，单独按 A 不算操作输入；X 仍只结束本轮。夹爪扳机同步期间也按上述按键规则标注，不改变交接继承的夹爪指令。
切入人工后尚未采用有效输入、人工无操作稳定支撑、以及返回模型等待新一代有效模型动作均记 3。松开跟随键后，机械臂在既有限速下继续执行保留 action 的期间也记 3，不靠位置或速度阈值判断。首次实际采用新一代模型动作起记 0；旧代输出不能结束交接，故障保护仍记 2。人工无操作标为 3 仅改变录制标签，不冻结控制或切换 action 来源。
夹爪松开事件按电机线程实际采用的输入比较，在同一份输入被复用时保留释放标签；下一份无按键输入恢复 3。新一次人工接管重新确定按键边界，不把上一次人工接管的按住状态算作本次释放。
来源只随原 record 逻辑实际选中的 action 行保存，不额外写入 50 Hz 控制拍，不补帧、重采样或插值。来源与 action 来自同一配对状态快照；短交接没有被原配对过程选中时不补造 3 的记录。
新文件 `action/source` 的 `values` 属性以 `1=pico_button_input`、`3=handoff_or_manual_support` 声明新语义。历史文件不重写：旧属性 `1=pico,3=handoff_hold` 的 1 仍包含人工模式无操作支撑，更早的 `human_including_handoffs` 的 1 还包含交接等待；训练前应按文件属性区分语义。该来源标签不等于训练 Advantage 或人工任务成功标签。

离线验收报告按 RECAP/任务、模型和 RTC 方法隔离；权重、条件编码或代码变化会使旧门禁失效。
进程退出检查使用所属子进程的专用 exit sentinel，避免原生库回收 SIGCHLD 后 `waitpid` 无法取回退出码导致误报存活。
原通信、反馈、控制周期及 RTC 截止保护均保留。

失能启动阶段的首次连接及 MIT 准备使用独立的反馈准入：每次初始化状态读取最多重新整组采集5次、总窗口200ms，尝试间隔20ms。每次仍执行原有单次8ms、I/O总窗口12ms、解码时差4ms和交付年龄检查。仅缺包、缓存尚未建立及新鲜度/时限失败允许丢弃整组后重新查询；不拼包、不使用旧缓存补齐。完整新鲜的七轴反馈、全部电机失能、手臂速度不超过0.03rad/s才准入。观察到使能、故障、非有限/畸形值、请求提交失败或原生时间异常立即拒绝。该机制不使能、不运动、不清故障、不新增参数写入。退出连接初始化即恢复原运行读取器，运行阶段不使用200ms启动窗口。

启动诊断写入控制器日志及`deploy/var/startup_feedback_*.jsonl`，包含每次读取的缺失/过期/未知来源关节、请求错误、序号、状态和主机/原生耗时。诊断在初始化读取结束后写盘，不挤占单次采集的快照交付预算。持续缺包仍终止启动；这不构成对底层USB/CAN/电机丢包根因的修复证明。

推理反馈读取将 I/O 与快照整理分别计时：原有单次8ms、两次 I/O 总窗口12ms、解码时差4ms继续生效。
仅当七轴完整有效的最终读取在12ms内返回时，才进入单独最多1ms的快照整理阶段；交付前再按配置的8ms上限检查每轴数据年龄。
该阶段复用已拥有且只读的数组，避免外层再次复制整份反馈。数采使用的原 reader、SDK 和电机参数不变。
真实缺帧、原生调用越时、整理过慢或交付时数据已过期，仍走原有带支撑保持和故障停止；不自动恢复运动。
报错同时列出各次调用、总耗时、I/O耗时和整理耗时；状态中的 feedback_delivery 保留最近异常及原生调用墙钟/线程CPU耗时。

### 相机 SDK 身份与 Pico 服务启动修复

RealSense 的 USB/ASIC 序列号与 `rs.camera_info.serial_number` 不同；`enable_device()` 使用后者。
当前设备绑定如下：

| 角色 | 型号 | 配置使用的 SDK 序列号 | USB/ASIC 编号，仅用于识别 |
|---|---|---|---|
| base_camera | D435i | 233722070853 | 229123061576 |
| wrist_camera | D405 | 412622270826 | 408623070554 |

RECAP 真机启动先通过 SDK 枚举检查型号、角色和 BGR 分辨率/帧率，再加载模型、等待托稳使能。
检查只读取设备信息，不启动相机流、不打开机械臂。直接低层 `run` 入口也在任何模式初始化前检查。
ASIC 编号误填会给出对应的 SDK 编号，避免到控制器初始化相机时才发现 `No device connected`。

`launch --recap` 自动启动或复用 XRoboToolkit PC Service，检查本地 SDK 端口60061和头显端口63901。
服务在推理结束后继续保留，方便后续任务复用；不替换不相关的端口占用者。
也可以在不开模型、不连接机械臂时单独执行：

```bash
./deploy/robot.sh pico
./deploy/robot.sh pico --status
```

头显连接启动输出中的电脑局域网IPv4地址，端口63901。服务环境单独移除代理变量并配置 Qt 库路径。
服务日志位于 `deploy/var/pico_pc_service.log`，状态位于 `deploy/var/pico_pc_service.json`。
相机和服务检查通过仅代表主机依赖就绪；实际手动接管效果仍需操作者另行验证。

推理专用 SDK 修复（2026-12-07）：`robot.sh run/launch` 使用 `native/dm_serial_immediate_v1/libmotor_abi.so`；控制器和失能 MIT 准备均校验其 SHA-256，不允许自动退回旧 SDK。正式示范采集的 SDK、解释器环境、V5 电机参数和其已固定基线保持原样。启动计划的 `feedback_sdk` 可查看实际选择。

该 SDK 仅修改 `motor_core/src/dm_serial.rs` 的零等待接收：新读入的完整帧在本次调用内解析返回，避免错误地返回无数据并进入空队列休眠；每次非阻塞调用最多进行一次新的串口读取。8ms/12ms 反馈窗口、4ms 时差、完整七轴和新鲜度检查保持原样。101个原生导出符号、ABI能力声明、动作/录制格式保持一致。SDK文件及配置进入实现指纹；`tests/test_native_sdk.py` 使用虚拟串口和真实编译后的库，验证七轴反馈、丢失夹爪时拒绝、哈希防篡改和基线隔离。其报告为硬件启动的必要离线门槛。修复不消除所有系统调度/USB/CAN故障，持续不完整反馈仍冻结停止。
