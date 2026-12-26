# Robbyant R2 真机双臂视觉魔方还原系统：整体方案与端到端详细数据流

---

## 一、核心直觉：没有外部动捕、魔方里也没有传感器，真机怎么把 57 mm 魔方稳稳拧还原？

在真实物理世界里，57 mm 的三阶魔方每一层只有 **19 mm** 厚，双臂平行夹爪每一次交接和拧层允许的三维位置偏差通常不超过 **±5 mm**。而在 R2 真机上，机器人没有任何外部光学动捕（MoCap），魔方内部也没有任何编码器——机器人唯一能依赖的是**自身的本体传感器**：

1. **全身 23 维关节与夹爪编码器**：腰部 5 轴 + 颈部 2 轴 + 左臂 7 轴 + 右臂 7 轴 + 左右平行夹爪 2 轴，以及机器人实时发布的 `/robot_description` 标定 URDF；
2. **本体三路 Orbbec RGB-D 深度相机**：头顶俯视全局的 `head_camera`，以及左右手腕内侧近距特写的 `left_wrist_camera`、`right_wrist_camera`（外加 `/mnt/ssd/calib` 下的单机出厂内参）。

为了让双臂在连续几十次拧转、换手、翻转后依然**不掉魔方、不撞手、不卡层**，本方案采用了一套**“视觉迁就持握、归中消除累积、编译避开奇异”**的三重闭环设计：

- **拧转前“动自由手、不动持握手”**：每拧一层前，持握手死死夹住魔方中心层不动；由本体多路 RGB-D + `NVlabs/FoundationPose` 实时测出魔方在基坐标系 `base_link` 下的真实三维位置（精度 **~2.5 mm**），让即将去拧外层的自由手主动迁就魔方的实测偏移完成精准卡位。
- **拧完后“负反馈视觉归中”**：橡胶指垫在多次拧转和交接后会产生数毫米的微小滑移。每次原语结束时，系统再次视觉测位，计算当前魔方中心相对工作空间黄金中心 `(0.420, 0.000, 1.150) m` 的误差，反向微移持握手将魔方拉回黄金区，使多步误差**永不累积**。
- **规划层“只走宽肘安全翻转”**：96 状态动态规划（DP）编译器将全部 6 个面（`U, D, F, B, L, R`）的操作统一编译为**肘部宽幅外展的绕 `+Y` 翻转（`reorient_y`）+ 原位换手（`switch_holder`）+ 顶层/侧层拧转（`twist_top` / `twist_side`）**，从源头杜绝抬肘越过头顶引发的自碰撞报警（`error_code=304`）与头部相机遮挡。

---

## 二、全栈端到端数据流总览图

```mermaid
flowchart TD
    subgraph HW["1. R2 真机硬件与中间件层 (RFrame SHM + ROS 2 Humble)"]
        JS["/robotic/joint_states (23维全身关节+夹爪实测闭合度)"]
        URDF["/robot_description + /mnt/ssd/calib (实时标定 URDF + Orbbec 出厂内参)"]
        CAM["/robby/sensors/camera/head,wrist_left,wrist_right (color/raw + depth/raw, 8MB SHM)"]
        DIAG["/diagnostic + /system_state + GetSystemState (控制器状态机与 EtherCAT 21轴监控)"]
        SERVOJ["/robotic/servoj_data (全身关节平滑轨迹流 + 双爪闭合度指令)"]
    end

    subgraph PERCEP["2. 标定对齐与零作弊 URDF 自遮挡分割层 (vision.py)"]
        MIRROR["左爪 URDF 自动镜像修补 (_ensure_dual_gripper_urdf_xml)"]
        INTR["出厂内参无失真裁剪缩放 (fit_rgbd + fit_intrinsics -> 640x480)"]
        FK["全身编码器正运动学同步 (持握态虚拟爪开度钳位 >= 0.42 = 57mm)"]
        SELF["实时 URDF 自渲染深度图 robot_depth (19x19 膨胀 + 16mm 深度裕度剜除手指)"]
        ROI["base_link 三维裁剪 + 85mm 手中球形 ROI + 最近三维连通域提取 -> cube_mask"]
        URDF --> MIRROR --> FK
        URDF --> INTR
        JS --> FK --> SELF
        CAM --> INTR --> SELF --> ROI
    end

    subgraph FP["3. GPU 6D 姿态感知与多摄融合层 (R2EnvFoundationPose)"]
        MESH["57mm 黑底凹槽+中性灰贴片 CAD 网格 (抗任意打乱花色干扰)"]
        SYM["24阶手性立方体旋转群 G_24 (球面 252 假设压缩至 11 类)"]
        NET["FoundationPose 推理: register(5轮+Scorer) / track_one(3轮+4mm残差回退)"]
        FUSE["连续参考系对称消歧 + ROI 候选过滤 + 35mm 离群剔除 + 逆距离平方加权 SE(3) 融合"]
        MESH --> SYM --> NET --> FUSE
    end

    subgraph PLAN["4. 求解规划与 96状态防碰撞 DP 编译层 (llm_planner.py + move_compiler.py)"]
        STATE["3x3x3 魔方群状态 CubeState (facelets 6x3x3 + 54字符 + 2x3展开图 PNG)"]
        SOLVER["求解器规划: inverse_oracle (群逆元) / Cloud LLM (多模态分步规划)"]
        DP["96状态最少换手 DP 编译器 (24朝向 x 2持握手 x 2停泊位, 全 reorient_y 宽肘路线)"]
        STATE --> SOLVER --> DP
    end

    subgraph EXEC["5. 双臂闭环原语与分层故障自恢复层 (cube.py + r2.py)"]
        NORM["启动自检: --unlock 21轴上电解锁 + 非水平持握臂平滑归正"]
        PRIM["闭环原语执行: pickup / twist_top / twist_side / switch_holder / reorient_handoff"]
        IK["解析雅可比分段 DLS IK (64次多起点 + 90度四对称弧 + 2度倾角限幅 + 末步物理到位校验)"]
        RECENTER["负反馈视觉滑移归中 + 单摄离线/遮挡编码器 FK (~2.6mm) 无缝兜底"]
        RECOV["运行期可恢复故障自愈 + 持握爪 hold_opening=0.0 自动重夹紧"]
        NORM --> PRIM --> IK --> RECENTER
        RECOV -.-> PRIM
    end

    ROI -->|"cube_mask (480x640 bool)"| NET
    INTR -->|"RGB (480x640x3) + Depth (480x640) + K (3x3)"| NET
    FK -->|"相机外参 T_base_cam (4x4)"| FUSE
    FUSE -->|"融合 6D 位姿 (pos_world, rot_world)"| PRIM
    FUSE -->|"融合 6D 位姿"| RECENTER
    DP -->|"CompiledOp 序列"| PRIM
    IK -->|"JointStream 余弦插值设定点"| SERVOJ
    DIAG --> RECOV
```

---

## 三、物理空间坐标系、硬件话题与夹爪控制机制

### 3.1 机器人基坐标系 `base_link` 与魔方 Singmaster 六面映射

所有视觉三维点云、正逆运动学（FK/IK）和动作原语统一建立在机器人底盘基坐标系 **`base_link`** 下：
- **`+X`**：水平向前（远离机器人胸口，伸向操作台前方）；
- **`+Y`**：水平向左（指向机器人左臂一侧）；
- **`+Z`**：竖直向上（桌面高度约 `0.90 m`，空中双臂操作黄金中心为 **`(0.420, 0.000, 1.150) m`**）。

标准初始持握态下（`cube_rotation = I_3`），魔方六个 Singmaster 面与 `base_link` 坐标轴严格对齐（以**机器人自身第一人称视角**定义前后左右）：

```text
                       +Z (竖直向上: U 面 / 白色 W)
                        ^
                        |      [head_camera] (z ≈ 1.64m, 颈俯仰 -0.698 rad = -40° 俯视全局)
                        |         /
   +-------------+      |        v
   |             |      |     +--------+
   |   R2 躯干   |------+---->|  魔方  |---> +X (朝外远离胸口: B 面 / 蓝色 B)
   | (base_link) |  -X: F面   | 57 mm  |
   |             |  (绿色 G,  +--------+
   +-------------+  朝向胸口)   /      \
                              /        \
            +Y (左侧: L面/橙色O)        -Y (右侧: R面/红色R)
            左爪夹在 y = +14mm          右爪拧侧层 y = -22mm 或换手夹 y = -14mm
            指尖沿 -Y 伸入夹前绿/后蓝    指尖沿 +Y 伸入夹前绿/后蓝
```

| Singmaster 面 | 默认颜色 | `base_link` 外法向 | 机器人哪只手、用什么原语直接拧该面？ |
| :---: | :---: | :---: | :--- |
| **`U` (Up)** | 白 (`W`) | `(0, 0, +1)` | 左手夹持时由**右手 `twist_top`** 拧；右手夹持时由**左手 `twist_top`** 拧 |
| **`R` (Right)** | 红 (`R`) | `(0, -1, 0)` | 左手夹持左半部（`+14 mm`）时，由**右手 `twist_side`** 直接从右侧水平拧 |
| **`L` (Left)** | 橙 (`O`) | `(0, +1, 0)` | 右手夹持右半部（`-14 mm`）时，由**左手 `twist_side`** 直接从左侧水平拧 |
| **`F` (Front)** | 绿 (`G`) | `(-1, 0, 0)` | 执行 **1 次** `reorient_handoff('y', +1)` 后翻至顶面 `+Z`，由空闲手 `twist_top` 拧 |
| **`D` (Down)** | 黄 (`Y`) | `(0, 0, -1)` | 执行 **2 次** `reorient_handoff('y', +1)` 后翻至顶面 `+Z`，由空闲手 `twist_top` 拧 |
| **`B` (Back)** | 蓝 (`B`) | `(+1, 0, 0)` | 执行 **3 次** `reorient_handoff('y', +1)` 后翻至顶面 `+Z`，由空闲手 `twist_top` 拧 |

> **关键几何错位设计（`body_grasp_offset_y = ±14 mm`）**：三阶魔方单层厚 `19 mm`（中层占 `[-9.5, +9.5] mm`）。左爪持握中心偏置在 `y = +14 mm`（覆盖左层+中层），既留出右侧 `-22 mm` 处的 `R` 层供右爪单独拧转，又在双臂换手（`switch_holder` / `reorient_handoff`）双爪同时夹在魔方上时让左右指垫一左一右错开 `28 mm`，**物理上绝不打架**。

---

### 3.2 真机底层通信数据流（RFrame 共享内存通道 + ROS 2 服务）

`R2Connection`（[r2.py](../hardware/r2.py)）同时维护高频 **RFrame `HybridChannel`（本地共享内存 SHM + RTPS）** 与低频 **`rclpy` 服务客户端**：

#### （1）实时数据流通道（Topics）

| 方向 | 话题名称 | 消息类型 | 传输配置 | 数据内容、张量形状与单位 |
| :---: | :--- | :--- | :--- | :--- |
| **订阅** | `/robotic/joint_states` | `sensor_msgs/msg/JointState` | `best_effort`, SHM | 腰 `5` + 左臂 `7` + 右臂 `7` + 颈 `2`（`rad`）+ 双爪实测**闭合度** `GripperL/R ∈ [0,1]` |
| **订阅** | `/robotic/tcp_data` | `r2_motion_msgs/msg/TCP` | `reliable`, SHM | 控制器上报左右臂末端 `pose_l`, `pose_r` -> `[x, y, z, r, p, y]` (`(6,) float32`) |
| **订阅** | `/diagnostic` | `rdiagnostic_msgs/msg/HealthState` | `best_effort`, SHM | 实时捕获 `severity >= 4` 的运动/EtherCAT 故障（如 `C.MC-E-804` 碰撞 -> 锁存 `304`） |
| **订阅** | `/system_state` | `state_machine_msgs/msg/SystemState` | `best_effort`, SHM | 整机主状态机（检测 `main_state == 7` 物理急停 -> 锁存 `401`） |
| **订阅** | `/robby/sensors/camera/head/color/raw`<br/>`/robby/sensors/camera/head/depth/raw` | `sensor_msgs/msg/Image` | `best_effort`, 8MB SHM | 头部 Orbbec 原始彩色图（`1280×800` / `1280×720 uint8`）与毫米深度图（`uint16` -> 米 `float32`） |
| **订阅** | `/robby/sensors/camera/wrist_{left,right}/color/raw`<br/>`/robby/sensors/camera/wrist_{left,right}/depth/raw` | `sensor_msgs/msg/Image` | `best_effort`, 8MB SHM | 左右腕 Orbbec 近距彩色图（`640×480×3 uint8`）与深度图（`640×480 float32`，单位米） |
| **订阅** | `/robot_description` | `std_msgs/msg/String` | `TRANSIENT_LOCAL` | 真机实时标定后的完整机器人 URDF XML 字符串 |
| **发布** | `/robotic/servoj_data` | `r2_motion_msgs/msg/ServoJ` | `reliable`, SHM | `JointStream` 余弦限速平滑输出：`msg.joint` (`waist(5)+left(7)+right(7)+neck(2)` 共 21 维 `rad`) + `gripper_l`, `gripper_r` (**闭合度** `[0,1]`) |

#### （2）控制与故障恢复服务（Services）

| 服务名 | 类型 | 作用与关键参数 |
| :--- | :--- | :--- |
| `/robotic/get_system_state_cmd` | `r2_motion_msgs/srv/GetSystemState` | 查询控制器 `state`（`4` 为 `FAULT`，`2` 为正常就绪）、`run_mode`（`2` 为 `SERVOJ`）及 `error_code` |
| `/power_ctrl` | `system_msgs/srv/PowerCtrl` | `cmd = 4 (CMD_ENABLE_DRV_PWR)`，开启驱动器高压母线电源（等待 `5.0 s`） |
| `/clear_faults` | `rdiagnostic_msgs/srv/ClearFaults` | 清除控制器与 EtherCAT 锁存故障（等待 `10.0 s`，随后轮询直至 `state != 4`） |
| `/robotic/set_axis_enable_cmd` | `r2_motion_msgs/srv/SetAxisEnable` | 使能全部 **21 个身体 EtherCAT 轴**（从站地址 `1002..1008`, `1012..1018`, `1022..1028`，等待 `25.0 s`） |
| `/robotic/set_gripper_param_cmd` | `r2_motion_msgs/srv/SetGripperParam` | 配置左右平行夹爪额定电流 `0.5`、速度 `150.0`、加速度 `100.0` |
| `/robotic/release_stop` | `std_srvs/srv/Trigger` | 释放运动控制器软件保护停机锁 |
| `/robotic/switch_mode_cmd` | `r2_motion_msgs/srv/SwitchMode` | 切换运行模式（进入 `SERVOJ=2` 前必须先经 `AUTO=0` 握手） |

#### （3）平行夹爪“持续自适应夹紧且不自动松手”机制

- **方向约定**：RPent R2 驱动内部统一使用**开合度 `opening ∈ [0.0, 1.0]`**（`1.0` = 全开，`0.0` = 全闭）；而 R2 底层 `/robotic/joint_states` 和 `/robotic/servoj_data` 使用**闭合度 `closure = 1.0 - opening`**。
- **为什么设定 `hold_opening = 0.0` 且默认关闭空夹回退（`verify_grip = False`）？**
  在 R2 真机上，通过 `/robotic/set_gripper_param_cmd` 将夹爪电流上限设为额定安全值 `0.5` 后，直接下发 `hold_opening = 0.0`（即 `ServoJ closure = 1.0`），夹爪电机会**一直向内闭合直到两指垫紧紧贴合在 57 mm 魔方表面进入恒流力矩保持态**（实测编码器停在 `opening ≈ 0.429`，部分固件直接回报指令值 `0.006`）。由于不设僵硬的固定开度阈值，也不会因误判“空夹”而抛异常松爪，夹爪能够始终保持恒定夹持力矩。

---

## 四、三维视觉感知详细数据流（[vision.py](../vision.py)）

每一次调用 `vision.estimate_pose(stage=...)` 时，原始图像与编码器数据严格按以下 **5 个步骤**流转：

```text
[相机原始流]  head: 1280x800 RGB + Depth ──┐
             wrist_L/R: 640x480 RGB+Depth ─┼─► Step 2: fit_rgbd 中心等比裁剪缩放 ──► (480, 640, 3) uint8 RGB
[/mnt/ssd/calib/*/color_intrinsic.json] ───┘   + fit_intrinsics 同步变换内参 K     + (480, 640) float32 Depth + K(3,3)
                                                                                            │
[/robot_description] ──► Step 1: 左爪网格镜像修补 ──► MuJoCo 全身 FK 模型                    │
[/robotic/joint_states] ► Step 3a: 写入腰5+颈2+双臂14+双爪(钳位>=0.42) ──► T_base_cam(4,4)   │
                                   渲染“纯机器人无魔方”深度 robot_depth(480,640) ───────────┤
                                                                                            ▼
                         Step 3b: _segment_cube_mask ──► 19x19膨胀剜除自身(depth < r_min - 16mm)
                                  + base_link 工作空间裁剪 + 85mm 手中ROI + 最近3D连通域 ──► cube_mask(480,640 bool)
                                                                                            │
                         Step 4:  FoundationPose (CUDA) ──► register(11对称视角x5轮+Scorer) │
                                  或 track_one(3轮精修, >4mm残差自动回退register) ◄─────────┘
                                  ──► 单相机位姿 T_cam_obj(4,4) + 深度一致性残差 res_mm
                                                                                            │
                         Step 5:  T_base_cam @ T_cam_obj ──► 24阶对称消歧对齐 R_prior        ▼
                                  ──► ROI过滤 + 35mm离群剔除 + w=(fit*px)/z² 加权融合 ──► (pos_world, rot_world)
```

### Step 1：实时 `/robot_description` 监听与左爪 URDF 自动镜像修补
- `R2URDFSelfFilterModel` 启动时直接订阅真机 `/robot_description` 话题获取当次开机标定后的完整 URDF，自动将 `package://.../meshes/...` 解析到本地 `/opt/robby/r-model-assets/r2/{pvt,dvt}/meshes`。
- **真机工程痛点修复（`_ensure_dual_gripper_urdf_xml`）**：部分 R2 机型的 `/robot_description` 中右臂挂的是平行夹爪 `right_gripper_base_link`，左臂末端 `left_kw_ft_link` 挂的却是旧吸盘 `left_sucker_link`（没有手指网格！），导致自遮挡滤波无法剔除左爪手指。代码自动检测该情况，移除 `left_sucker_link`，并将右爪完整的 9 连杆平行四连杆手指子树与手腕相机光学支架**原位克隆重命名为 `left_*` 挂载到 `left_kw_ft_link`**，实现左右双爪毫米级对称自滤波。

### Step 2：Orbbec 出厂标定内参加载与无拉伸等比缩放
- 自动读取 `/mnt/ssd/calib/{Head,LeftWrist,RightWrist}MonoDepthCamera/color_intrinsic_params.json` 中的单机出厂标定矩阵 $K_{\text{raw}}$。
- 由于头部相机原始画面为宽屏（如 `1280×800` 或 `1280×720`），`fit_rgbd()` 先沿宽度方向做中心等比裁剪到 `4:3`，再缩放到统一的 `640×480`；`fit_intrinsics()` 对主点 $(c_x, c_y)$ 与焦距 $(f_x, f_y)$ 同步施加完全相同的平移与缩放变换，并同步反算更新 MuJoCo 渲染器的 `cam_fovy`。
- **真机实测内参矩阵（`640×480` 分辨率下）**：
  - `head_camera`：$f_x = 366.42,\ f_y = 366.35,\ c_x = 322.41,\ c_y = 240.18$（对应真实垂直视场角 $\text{fovy} \approx 66.4^\circ$）
  - `left_wrist_camera`：$f_x = 369.24,\ f_y = 369.31,\ c_x = 321.24,\ c_y = 239.08$
  - `right_wrist_camera`：$f_x = 370.39,\ f_y = 370.30,\ c_x = 318.35,\ c_y = 242.05$
  > **直观效果**：此前使用仿真默认 $\text{fovy}=58^\circ$（$f=432.98\text{ px}$）时，由于焦距偏大 `17%`，反投影点云偏窄、重投影 3D 绿框比真实魔方宽一圈且引发虚假姿态倾角；换用出厂内参后，3D 绿框在远距头部和近距腕部画面中与魔方物理棱边完全重合。

### Step 3：全身编码器同步与抗手指泄漏的自遮挡分割（`_segment_cube_mask`）
1. **虚拟夹爪开度防穿模钳位（`cube_hold_urdf_opening = 0.42`）**：当夹爪夹住 57 mm 魔方且下发 `hold_opening = 0.0` 时，若底层回报闭合度接近 `1.0`（即 `opening ≈ 0.006`），直接把 `0.006` 写入 URDF 会让虚拟手指在魔方正中央合拢到 `10 mm` 间距——不仅漏掉了真实停在 `57 mm` 外的手指，还会把魔方中心挖空。因此在一切持握阶段（`holding_cube = True`），虚拟夹爪开度自动下限钳位到 `0.42`（恰好对应物理指垫间距 `57 mm`）。
2. **膨胀轮廓自遮挡剔除**：渲染纯机器人深度 `robot_depth(u, v)` 后，先用 **`19×19` 最小深度腐蚀核**（等效将机器人手指轮廓向外膨胀 9 像素，吸收真机数毫米手眼安装误差），再仅保留比机器人自身表面至少近 **`16 mm`**（`self_filter_margin_m = 0.016`）或背景无机器人的有效深度像素。
3. **三维空间裁剪 + 手中球形 ROI + 最近连通域选取**：
   - 将像素利用内参 $K$ 和编码器外参 $T_{\text{base}\leftarrow\text{cam}}$ 反投影到 `base_link` 三维点云 $P_{\text{base}}$；
   - 裁剪工作空间：$x \in [0.22, 0.68]\text{ m}$，$y \in [-0.28, +0.28]\text{ m}$，$z \in [z_{\text{table}} + 4\text{ mm},\ 1.40\text{ m}]$；
   - 手中操作阶段叠加半径 **`85 mm`** 的球形 ROI（中心锚定在持握爪编码器 FK 算出的指垫中心 `roi_center_hint`）；
   - **关键防误检设计**：对前景做连通域分解，**选取三维质心离 `roi_center_hint` 最近的连通域**（而不是面积最大或离相机最近的连通域），再以该质心做 `1.05 × 57 mm ≈ 60 mm` 球形紧致聚类。这彻底消除了右臂停在 `side` 位时右腕相机把距离镜头仅 `13 cm` 的自家指尖黑色胶垫残影误当成魔方的问题。

### Step 4 & 5：FoundationPose 推理、24 阶对称消歧与多相机加权融合
1. **57 mm 中性反照率凹槽网格**：代码动态生成由 26 个深灰凹槽小块与 54 张凸起 `0.8 mm` 中性浅灰贴片组成的 `r2_rubiks_cube_57mm.obj`，不绑定任何固定还原态颜色，靠三维立方体几何轮廓与三阶十字缝隙完成配准，对任意打乱花色均适用。
2. **24 阶手性立方体对称群 $\mathcal{G}_{24}$**：将全部 24 个正八面体旋转对称矩阵传入 FoundationPose，把球面初始采样从 252 个压缩至 **11 个不等价姿态**；单相机输出旋转 $R_{\text{raw}}$ 后，通过 `canonicalize_cube_rotation()` 在 24 个对称等价矩阵中选出与连续参考姿态 $R_{\text{prior}}$ 夹角最小的唯一分支，保证多路相机姿态可直接融合。
3. **`register` 与 `track_one` 自适应切换**：首次检测、桌面拾取、换手与 90° 翻转后强制执行 `register`（5 轮 `PoseRefinePredictor` + `ScorePredictor` 全局打分）；连续拧转微调时优先运行高速 `track_one`（3 轮精修），并用 `nvdiffrast` 渲染预测深度与实测深度比对中位残差 `res_mm`，一旦 `res_mm > 4.0 mm` 立即自动回退 `register`。
4. **多相机加权 $SE(3)$ 融合公式**：
   - 剔除 `res_mm >= 18.0 mm` 的低置信相机；在持握阶段优先保留落在 `roi_center_hint` `85 mm` 内的相机估计；
   - 以最高权重相机为基准，剔除空间位置相差超过 **`35 mm`**（`outlier_reject_m = 0.035`）的被遮挡离群相机；
   - 按距离平方反比、深度残差与可见像素面积计算权重并做平移加权平均与旋转 SVD 投影平均：
     $$w_i = \frac{1}{z_i^2} \cdot \frac{1}{1 + (\text{res}_i / 2.5\text{ mm})^2} \cdot \min\!\left(1,\ \sqrt{\frac{N_{\text{px}, i}}{1500}}\right), \qquad \hat{p}_{\text{world}} = \frac{\sum_i w_i p_i}{\sum_i w_i}$$
   - **单相机离线自适应容错**：若某路相机硬件未开启（如左腕相机未发话题，掩码 `0 px`），自动标为 `[standby]`，由在线的 `head_camera + right_wrist_camera` 双目无缝完成融合。

#### 真机实测视觉数据流快照（来自 `log/vision_static_20261217_155202`，全身零移动连续 5 帧）

| 指标项 | 实测数值 | 物理含义 |
| :--- | :--- | :--- |
| 左爪编码器 FK 指垫理论中心 | `[0.42026, -0.00141, 1.14986] m` | 由全身 21 轴编码器经运动学链推算出的夹持中心 |
| 5 帧 FoundationPose 融合均值 | `[0.41821, -0.00123, 1.14832] m` | `head` (`0.54 m`) + `right_wrist` (`0.24 m`) 双目融合坐标 |
| **视觉 vs. 编码器 FK 三维总偏差** | **`2.57 mm`** (`Δx=-2.05, Δy=+0.19, Δz=-1.54 mm`) | 手眼外参、出厂内参与 6D 视觉配准端到端绝对吻合度 |
| 双相机独立三维定位差（稳态） | **`2.32 mm`**（5 帧均值 `4.49 mm`） | 相距 `30 cm` 的远近两颗相机在 `base_link` 下算出同一个点 |
| 连续 5 帧静态位置抖动 `std` | **`0.075 mm`**（最大波动 `0.441 mm`） | 亚毫米级重复定位稳定性 |
| 深度一致性残差中位数 | **`1.96 mm`** | 渲染 57 mm 模型深度与 Orbbec 实测深度的中位误差 |

---

## 五、求解规划与 96 状态防碰撞 DP 编译数据流

### 5.1 魔方群状态与双模式规划器（[cube_state.py](../cube_state.py)、[llm_planner.py](../llm_planner.py)）

`CubeState` 维护 `facelets`（形状 `(6, 3, 3)`，按 `U, R, F, D, L, B` 顺序存储 54 个色块），严格实现全部 18 种 Singmaster 基本转动（`U, U', U2, ..., B2`）以及整块魔方三维 90° 刚体旋转 `rotate_whole_cube(axis, quarter_turns)`。规划支持两种模式：
1. **`inverse_oracle`（离线群逆元规划）**：对已知或机器人自行执行的打乱序列求严格群逆（如打乱 `B U2 D F` -> 还原解 `F' D' U2 B'`），用于 100% 确定性地检验真机感知与双臂执行闭环；
2. **`llm`（云端多模态大模型闭环规划）**：将当前 `CubeState` 同时编码为结构化 54 面片文本提示词与 `2×3` 彩色十字展开图 Base64 PNG，调用 OpenAI 兼容多模态接口（支持 `--stepwise` 分步推进并在本地 `CubeState` 沙盒中校验能否还原，自动重试纠错）。

### 5.2 96 状态最少换手与宽肘防碰撞 DP 编译器（[move_compiler.py](../move_compiler.py)）

魔方规划器输出的是人类标准公式（如 `F' D' U2 B'`），但机器人每只手并不是固定绑在某一个面上——随着整块魔方翻转，原本的 `F/D/B` 面会不断变换空间朝向。`MoveToArmCompiler` 在以下 **96 个离散操作状态** 上做最短路动态规划：

$$\text{State} = \big(R_{\text{cube}} \in SO(3)_{\text{int}, 24},\ \text{holder} \in \{\text{left}, \text{right}\},\ \text{free\_park} \in \{\text{top}, \text{side}\}\big), \quad |S| = 24 \times 2 \times 2 = 96$$

1. **零换手双面直接拧**：在任意状态下，凡是当前朝向 `+Z`（顶面）的目标面直接生成 `twist_top`（代价 `0`）；凡是朝向自由手外侧（左手持握时的 `-Y`，或右手持握时的 `+Y`）的目标面直接生成 `twist_side`（代价 `0`）。
2. **相邻对面层交换律优化**：自动识别公式中相邻的平行对面动作（如 `U2 D`、`L R'`、`F B`），因为它们在魔方群中严格可交换（$U_2 D = D U_2$），DP 同时展开两种顺序并挑选总换手次数最少的路径。
3. **真机核心防碰撞设计——全 `reorient_y` 宽肘翻转路线**：
   - 在 R2 真机上，绕 `X` 轴翻转（`reorient_x`）需要持握臂把前臂高高抬过头顶（`J1 = -1.90 rad`，同时肩外展角内收至 `|J2| = 0.14 rad`），极易触碰控制器头部自碰撞保护边界（`error_code=304`）并挡死 `head_camera`。
   - 而绕 `+Y` 轴翻转 90°（`reorient_handoff('y', +1)`）仅需持握臂在胸前宽肘外展姿态（**`J1 = -1.07 rad, |J2| = 0.63 rad = 36°`**）下转动手腕即可把 `F`（1 次）、`D`（2 次）、`B`（3 次）依次翻到顶面 `+Z`，配合 `switch_holder` 即可 **100% 覆盖全部 6 个面**！因此编译器将 `reorient_x` 代价设为 `100.0`（`reorient_y` 为 `1.05`），使全流程生成的每一条翻转动作均走宽肘无碰撞的 `reorient_y` 轨迹。

---

## 六、双臂闭环动作原语逐帧交互时序（[cube.py](../cube.py)）

### 6.1 单次闭环拧层（`twist_top` / `twist_side`）详细数据流时序

```mermaid
sequenceDiagram
    participant C as MoveToArmCompiler
    participant P as R2CubeReal (cube.py)
    participant V as R2EnvFoundationPose
    participant K as R2KinematicsAdapter (IK)
    participant R as R2Connection (/robotic/servoj_data)

    C->>P: twist_top(quarter_turns) 或 twist_side(quarter_turns)
    P->>R: _check_health() + ensure_holder_grip(hold_opening=0.0)
    P->>R: _move_free_to_park("top" 或 "side", open_opening=1.0)
    P->>V: sense_cube_pose("twist_pregrasp")
    V-->>P: 返回实测 (pos_world, rot_world) [若遮挡则回退持握臂编码器 FK]
    P->>P: 姿态倾角限幅 _clamped_cube_rotation (<= 2.0°) 保护腕部 J7 行程
    P->>K: _select_verified_twist_start() 遍历 4 个 90度对称起始角 x 64 种子预验圆弧可达
    K-->>P: 返回最优无跳变分支 (start_deg, end_deg, hover_q, grasp_q)
    P->>R: 自由手移至 hover_q (50mm 悬停) -> 压入 grasp_q (pad_depth=73mm)
    P->>R: _close_on_cube(twister, hold_opening=0.0) 持续闭合夹紧外层
    loop 18 步余弦平滑 90° 圆弧 (12 Hz)
        P->>K: 分段 DLS IK 求解当前角度 TCP 目标 (max_delta=0.20 rad)
        P->>R: 流式下发关节角 (第 18 步末步 duration=0.36s 强制校验物理关节误差 <= 0.06 rad)
    end
    P->>R: 自由手张开 (open_opening=1.0) -> 沿旋转轴退出 -> 回到安全停泊位
    P->>P: 更新内部魔方群状态 cube.apply_move(face)
    P->>V: sense_cube_pose("recenter") 复核滑移
    P->>R: _recenter_cube_to_nominal_hold() 误差 >4mm 时微移持握手拉回 (0.42, 0.00, 1.15)m
```

### 6.2 单次 90° 整块翻转交接（`reorient_handoff('y', +1)`）详细数据流
1. **腾出接收空间**：持握手 `old` 锁紧 `hold_opening=0.0`；接收手 `new` 张开至交接预开度 `handoff_opening = 0.72` 并停到外侧 `side` 位。
2. **翻转前视觉测倾角**：调用 `sense_cube_pose("reorient_pre")` 获取魔方实测中心 `cube_pos` 与微小滑移倾角，构造带倾角补偿（限幅 `<= 5.0°`）的 `+90° Y` 轴角向量 `corr_rotvec`。
3. **预验并执行 20 步翻转圆弧**：围绕魔方中心 `cube_pos` 将持握手 `old` 的指垫与掌向整体旋转 `+90° Y`，预验全部 20 步 IK 无跳变后流式执行，末步强制校验物理到位。
4. **翻转后全局重配准与接力**：调用 `sense_cube_pose("reorient_grab")`（强制 `register` 全局配准；若与旋转后编码器 FK 中心相差 `> 45 mm` 或相机被遮挡，自动采用旋转编码器 FK 中心兜底）。接收手 `new` 切入对应的水平错位持握点（`±14 mm`）并闭合 `hold_opening = 0.0` 夹紧。
5. **旧手安全退出与状态翻转**：双爪共同夹稳后，旧手 `old` 张开至 `0.72` -> 沿掌轴反退 `40 mm` -> 经外侧 `clear` 位平滑退回上方 `top` 停泊位；同步更新 `cube.rotate_whole_cube((0,1,0), +1)`、`holder = new`、`vision.reset_tracking()`，最后执行一次 `_recenter_cube_to_nominal_hold()` 归中。

### 6.3 桌面四阶段自主视觉拾取（`--stage pickup`）
1. **`table_survey`（头部全局粗扫）**：双臂抬至外侧上方 `survey_targets`，让出无遮挡视野，由 `head_camera` 定位桌面上随机摆放魔方的粗略位置 $(x_0, y_0, z_0)$ 与桌面偏航角 $\hat{\psi}_0$；
2. **`table_closeup_verify`（右腕悬停多摄精扫）**：右臂携 `right_wrist_camera` 移至魔方正上方 `13.5 cm` 处俯视，左臂移至空中接力待命位，多相机近距精扫刷新毫米级位置与精确偏航角 $\hat{\psi}$；
3. **偏航对齐抓顶层 & 26 步边抬升边摆正**：右爪旋转对齐 $\hat{\psi}$ 夹紧魔方顶层，沿 26 步余弦轨迹从桌面平滑抬升至空中 `(0.42, 0.00, 1.15) m`，同时在抬升过程中将偏航角从 $\hat{\psi}$ 平滑归零至 `0°`；
4. **`midair_handoff`（空中重定位交接左手）**：空中多摄重定位后，左爪从左侧水平夹紧魔方中层（`+14 mm`），右爪松开退回上方 `top` 停泊位，无缝进入标准求解起始态。

---

## 七、全链路安全与故障自恢复体系

针对真机长时间运行可能遇到的**驱动掉电、瞬态碰撞保护、中途中断姿态歪斜、单相机离线、退出段错误**五类现实问题，系统内置了完整闭环保护：

1. **连接前 21 轴上电解锁（`unlock_r2_robot` / `--unlock`）**：当机器人处于 `state=4 (FAULT)` 或 `error_code=501 (SLAVE_NOT_READY)` 时不会发布 `/robotic/joint_states`。`unlock_r2_robot()` 直接通过独立 `rclpy` 节点依次执行 `PowerCtrl(cmd=4, 5s)` -> `ClearFaults(10s)` -> **每 `0.5 s` 轮询直至 `state != 4`（最长 `15 s`）** -> `SetAxisEnable(21 轴, 25s)`，将驱动拉起后再建立 RFrame 会话。
2. **运行期瞬态故障自愈与防掉魔方重夹紧（`_recover_and_hold_on_fault`）**：原语执行前或运动中一旦检测到可恢复故障，立即原位刹停 `hold()` 并执行分层恢复 `recover()`；由于清错会将指令目标同步到实测开度（零过驱力矩），恢复成功后系统**立即自动对当前持握爪补发 `hold_opening = 0.0`**，确保故障恢复瞬间魔方绝不滑落。
3. **`--already-holding` 中断姿态自动归正（`normalize_holding_posture`）**：若上次运行在翻转中途被中断、持握臂仍夹着魔方停在倾斜/过头姿态（角度偏差 `> 15°` 或位置偏差 `> 45 mm`），下次带 `--already-holding` 启动时会自动锁紧持握爪 -> 将空闲臂外撤至 `side_hover`（间距 `> 15 cm`）-> 将持握臂以 `0.25 rad/s` 平滑归正回标准水平持握位 -> 空闲臂归位 `top`，无需人工重新递魔方。
4. **RFrame 8MB 共享内存安全卸载与防二次 `Ctrl-C` 截断**：
   - `R2Connection._release()` 先置位 `_closing_session = True` 阻断后台新帧入队，先清空 `_camera_raw_frames` / `_camera_raw_depths` 中的 pybind11 消息引用并 `gc.collect()`，最后再调用 `channel.close()` 卸载共享内存段，彻底根除卸载后析构引发的 `Segmentation fault`。
   - 异常与 `finally` 释放全程包裹 `deferred_interrupts()`，防止 ROS 2 二次投递 `SIGINT` 截断刹停与资源清理。

---

## 八、工程代码模块映射与统一 CLI 速查表

### 8.1 代码目录与核心职责映射

| 文件路径 | 核心类 / 函数 | 模块职责 |
| :--- | :--- | :--- |
| [robot_spec.py](../robot_spec.py) | `get_robot_spec()`, `get_toolkit()` | RPent 机器人注册、运行配置、守护进程拉起与 Dashboard 声明 |
| [env_server.py](../env_server.py) / [env_client.py](../env_client.py) | `R2CubeService`, `R2EnvFacade`, `R2EnvClient` | RPent RPC 魔方环境服务与客户端（支持真机与 `--dummy` 离线仿真） |
| [toolkit.py](../toolkit.py) / [tools.py](../tools.py) | `R2Toolkit`, `R2Primitives` | 规划器工具暴露、原生 `terminated` 成功校验、经验导出与 HUD 录像保存 |
| [run_r2_cube.sh](../run_r2_cube.sh) / [run_r2_env_server.sh](../run_r2_env_server.sh) | Shell 统一入口 | 自动加载 ROS 2 Humble、`r-types`、FastRTPS 动态配置、EGL 与 Python 环境 |
| [cli.py](../cli.py) | `main()`, `evaluate_atomic_action()` | 统一真机 14 阶段 CLI，输出报告/2×2 HUD 图与视频至 `log/` |
| [vision.py](../vision.py) | `R2URDFSelfFilterModel`, `R2EnvFoundationPose` | `/robot_description` 左爪镜像、`/mnt/ssd/calib` 内参缩放、自遮挡分割、FoundationPose 多摄融合与 HUD 渲染 |
| [cube.py](../cube.py) | `R2CubeReal`, `R2CubeRealConfig` | 双臂闭环动作原语、对称多起点 IK、滑移归中、非水平持握归正、运行期自恢复重夹紧 |
| [move_compiler.py](../move_compiler.py) | `MoveToArmCompiler` | 96 状态最少换手 DP 编译器、对面层交换优化、全 `reorient_y` 防碰撞编译 |
| [cube_state.py](../cube_state.py) | `CubeState`, `invert_moves()` | 3×3×3 魔方群状态转移、整块三维旋转与逆序列生成 |
| [llm_planner.py](../llm_planner.py) | `LLMCubePlanner` | 多模态展开图渲染、云端大模型单次/分步闭环求解与本地沙盒校验 |
| [r2.py](../hardware/r2.py) | `R2Connection`, `R2KinematicsAdapter`, `unlock_r2_robot()` | RFrame 读写通道、`JointStream` 伺服流、解析 FK/雅可比 IK、上电清错与物理收敛校验 |
| [check_env.py](../check_env.py) | `main()`, `_run_interactive()` | 真机全自由度交互式调试、连接前 `--unlock` 解锁与诊断工具 |
| [test_r2_cube_real.py](../../../tests/unit_tests/robots/r2/test_r2_cube_real.py) / [test_r2_rpent_contracts.py](../../../tests/unit_tests/robots/r2/test_r2_rpent_contracts.py) | 离线 CPU 单元测试套件 | 覆盖群状态、DP 编译、出厂内参、URDF 镜像、自滤波防误检、IK 可达性、故障自恢复与 RPent RPC/Toolkit 契约 |

### 8.2 统一入口 14 个阶段（`--stage`）速查

```bash
# 1. 故障恢复 / 只读状态 / 起始就位
bash robots/r2/run_r2_cube.sh --stage recover --status-only             # 只读查看系统健康态与全身关节角
bash robots/r2/run_r2_cube.sh --stage recover                           # 一键驱动上电 + 清错 + 轮询退错 + 21轴使能
bash robots/r2/run_r2_cube.sh --stage check                             # 只读查看双臂 FK / TCP 偏差表
bash robots/r2/run_r2_cube.sh --stage start                             # 双臂安全移至起始位并张开双爪

# 2. 静态视觉精度单测（机器人全身零移动，输出同格式 2x2 HUD 图至 log/）
bash robots/r2/run_r2_cube.sh --stage vision_static --vision-samples 5 --save-video

# 3. 人递魔方与单原子闭环评测
bash robots/r2/run_r2_cube.sh --stage handoff       --save-video
bash robots/r2/run_r2_cube.sh --stage recenter      --already-holding --save-video
bash robots/r2/run_r2_cube.sh --stage twist_top     --already-holding --roundtrip --trials 3 --save-video
bash robots/r2/run_r2_cube.sh --stage twist_side    --already-holding --roundtrip --trials 3 --save-video
bash robots/r2/run_r2_cube.sh --stage switch_holder --already-holding --roundtrip --save-video
bash robots/r2/run_r2_cube.sh --stage reorient_y    --already-holding --save-video

# 4. 桌面四阶段自主拾取 / 端到端自行打乱并闭环还原
bash robots/r2/run_r2_cube.sh --stage pickup --table-height 0.90 --save-video
bash robots/r2/run_r2_cube.sh --unlock --stage solve --already-holding --scramble-steps 4 --seed 42 --save-video
```
