# NexArm（带夹爪从臂）模仿学习拧瓶盖方案与交接文档

> **生成日期**：2026-12-26  
> **工作目录**：`g:\rm65`（注：部分历史文档路径写为 `E:\rm65`，当前实际盘符为 `G:\`）  
> **文档用途**：供下一位智能体或开发者直接接手，无须重复调研。汇总已核实的 NexArm 官方资料、URDF 结构、本机算力、关键技术问答、论文参考与落地路线。  
> **安全与隔离原则**：新增模仿学习/仿真代码建议放在独立子目录（如 `g:\rm65\nexarm_cap_il\`），不要改动根目录已验证的 NexArm → RM65 真机遥操作脚本。

---

## 1. 任务目标与已确认的实验约束

- **目标任务**：让 **Hiwonder NexArm 带平行夹爪的从臂** 学习 **拧开桌面矿泉水瓶瓶盖**（允许「夹紧 → 拧 → 松开 → 回转」多次循环）。
- **已确认前提条件**：
  1. **真机暂不在手边**：当前先搭建代码 / 仿真框架，等真机和摄像头到位后切换驱动。
  2. **RM65 持瓶协作（非桌面固定）**：瓶子由 **RM65 机械臂**抓起并举在 NexArm 可达范围内的**约定交接区**（具体边界待真机测算），拧盖期间 RM65 须锁死静止并夹紧抗扭。
  3. **相机配置（真机）**：**仅有 2 路外置 RGB-D 深度相机（如 RealSense / Orbbec），没有腕部摄像头**（注：虽然 NexArm 官方套件和 URDF 含腕部相机，但本实验真机环境无腕部相机）。
  4. **学习路线**：打通 **20–30 Hz 同步数据采集 → HuggingFace LeRobot + ACT** 模仿学习（以 **RGB** 为主，深度图可选辅助阶段一在交接区内的 3D 粗定位，避免透明瓶盖深度空洞）。
  5. **无触觉皮肤 / 无物理六维力传感器**：尽量复用舵机本体信号（角度、跟踪误差、电流/负载）+ 外置视觉。
  6. **目标数据量**：计划采集 **80–120 条**拧瓶盖演示数据（在交接区内随机改变瓶子位置与小幅倾角以提升泛化）。

---

## 2. 已核实的本地硬件、URDF 与官方模仿学习资料

### 2.1 NexArm 从臂真实规格（综合 `nexarm.urdf.xacro` 与官方资料）
- **自由度**：**5 轴机械臂 + 1 自由度平行夹爪**（6 个可控舵机 `ID1–ID6`）：
  - `ID1 shoulder_pan`（底座偏航，`joint1`，`±2.09 rad` / `±120°`）
  - `ID2 shoulder_lift`（肩部俯仰，`joint2`）
  - `ID3 elbow_flex`（肘部俯仰，`joint3`）
  - `ID4 wrist_flex`（腕部俯仰，`joint4`）
  - **`ID5 wrist_roll`（腕部滚转，`joint5`，绕夹爪中轴，`±2.09 rad` / `±120°`，总行程 `~240°`）**
  - **`ID6 gripper`（平行夹爪主关节，`gripper_base_joint`，带动左右夹爪 `<mimic>` 同步开合，行程 `50 mm`，开口约 `77.12 mm → 27.12 mm`，带硅胶防滑垫；LeRobot 典型范围 `1195 ~ 2833` ticks）**
- **关键几何结论**：
  - `joint5` 滚转轴指向夹爪前方，配合 `joint2/3/4` 可从**正上方垂直**或**侧方水平**对准瓶盖。
  - 因为 `joint5` 仅 `±120°`（非 360° 连续旋转），**不可能一把拧到底，必须采用「夹紧 → 拧 → 松开 → 回转」循环**。
  - 负载 `500 g`、重复精度 `±2 mm`、12 位磁编码总线舵机（`4096 ticks/rev`），底座/肩部最大堵转扭矩最高 `65 kg·cm`。
- **现成主从控脚本**：`g:\rm65\nexarm_leader_follower.py`（主臂 `COM4 @ 115200` → 从臂 `COM3 @ 1000000`，`CMD_PC_SYNC_TEACH = 69`，固件自动处理 `ID2` 反向和 `ID6` 扳机 → 夹爪映射）。
- **URDF 差异提醒**：`g:\rm65\nexarm_description\urdf\nexarm.urdf`（SolidWorks 原始导出）与 `nexarm.urdf.xacro`（实际用于 ROS 2 的版本，含非对称限位与 `<mimic>`）存在差异；`effort`/`velocity` 字段为未标定占位值，仿真时需注意。

### 2.2 官方原生模仿学习支持（`G:\NexArm机械臂\`）
**Hiwonder 官方已原生支持 NexArm + HuggingFace LeRobot + ACT：**
- 官方教程：`G:\NexArm机械臂\1.教程资料\8. 模仿学习\01 模仿学习教程.pdf`
- 官方工程包：`G:\NexArm机械臂\1.教程资料\8. 模仿学习\02 附录\finsh.zip`（含 `examples/nexarm/{teleoperate,record,train,inference}.yaml` 与 `PR_DESCRIPTION.md`）
- 通信协议：`G:\NexArm机械臂\3.技术参数&图纸\9. NexArm通信协议(V1.2).pdf`
- 官方 GitHub：`https://github.com/Hiwonder-official/lerobot-nexarm`
- **官方默认参数参考**：
  - 串口波特率：`1000000`（1 Mbps）
  - 采样/控制帧率：`fps: 30`
  - 相机：`640×480 @ 30 FPS`（OpenCV, `MJPG`）
  - **重要避坑**：官方明确警告 **两路 USB 摄像头不要插在同一个 USB Hub 上**。
  - **重要避坑**：写指令后不要逐帧用 `CMD 96` 回读舵机位置（会引入 `~150 ms` 延迟，把帧率打回 2 Hz）。
  - 训练默认：`ACT`，`batch_size: 32`，`steps: 100000`，`save_freq: 25000`。

---

## 3. 核心问题与已确认解决方案（Q&A）

### Q1：以前连 RM65 时已经“2 Hz → 100 Hz”了，为什么模仿学习还要“2 Hz → 20–30 Hz”？
两者本质完全不同：
- **以前 NexArm → RM65 的 `2 Hz → 100 Hz` = 软件插值/平滑（“假提频”）**：
  - 代码中主臂仍停留在 `COM4 @ 115200` 被动读取默认 **2 Hz** `[Teach] Pos:`（每 0.5 s 一帧）。
  - `SecondOrderJointSmoother` / `LeaderAngleSmoother`（`cartesian_mapper.py` L97，`tau` 在 2 Hz 下放宽到 `0.275 s`）只是在两帧之间合成平滑过渡点喂给 RM65 `movej_canfd`，以消除 2 Hz 阶跃与减速器异响。
  - **真实带宽仍锁死在 2 Hz（Nyquist = 1 Hz），并引入 250–500 ms 滞后**。若直接拿它训模仿学习，模型学到的是平滑器伪影而非真实闭环操作。
- **模仿学习的 `2 Hz → 20–30 Hz` = 硬件串口“真提频”**：
  - 必须切到官方 **1 Mbps + `CMD 68` 透传模式**（或协议 V1.2 的 `CMD_LEROBOT_TELEOP 0x70` / `CMD_LEROBOT_TELEMETRY 0x71`，支持 50–100 Hz），真正以 20–30 Hz 采集与相机帧同步的真实运动数据。

### Q2：真机没有腕部摄像头（只有 2 路外置相机），如何判断「夹到了」和「拧开了」？
推荐 **“本体信号 + 外置视觉 + 状态计数”三合一**（零触觉皮肤成本）：
1. **外置相机摆位**：推荐 **前斜 45° + 侧斜 45°**（交叉视角），尽量减小夹爪自身遮挡瓶盖。
2. **判断「夹到了」**：
   - 下发闭合目标（如 `1195`）后，夹爪实际位置停滞在瓶盖直径对应的 tick 区间不再闭合，同时舵机电流/负载（协议 V1.2 `0x71` 返回电流 `mA`）或位置跟踪误差明显升高。
3. **判断「拧开了」**：
   - **侧视外置相机看「高度抬升」**：螺纹拧松时瓶盖相对瓶身上升约 3–8 mm，检测竖直位移比检测纯旋转角更稳（实验时可在瓶盖侧面贴一小条高对比色标辅助）。
   - **扭矩/阻力骤降 + 轻抬验证**：拧动期间负载从持续偏高转为接近空载，随后轻抬若瓶盖脱离瓶口则判定完成。
   - **循环计数兜底**：配合固定循环拧盖原语（抓 → 拧 `~180°` → 松 → 回转），跟踪已完成的拧动次数。

### Q3：录制演示数据时，要录「从头移过去 + 拧开」全过程，还是只录「拧瓶盖」？
- **结论：录制「整套端到端过程」**（起始位 → 移向瓶盖 → 对准夹紧 → 拧 → 松开 → 回转 → 直到拧开）。
  - 只录拧瓶盖会导致部署时模型不知道如何从起始位移动到瓶盖处。
  - 同一份完整数据集可同时支持两种部署方案：
    - **方式 A：端到端 ACT（先试，最省事）**——单一模型全程控制。
    - **方式 B：两阶段 Hybrid IL（更稳，参考论文 #4）**——**ACT** 负责视觉逼近与对准瓶盖，到位后触发固定循环原语「抓 → 拧 `~180°` → 松 → 回转」，由负载/抬升检测停止。
- **时长**：**15–30 秒不是硬限制**！多次拧瓶盖录 **30–60 秒+** 完全没问题（调大 `record.yaml` 的 `episode_time_s` 即可）。关键是：**别留大段发呆停顿、每条节奏与逆时针方向保持一致**。

### Q4：带夹爪从臂的夹爪是不是第 6 关节（`J6` / `ID6`）？
- **是！** 官方教程（`ID6 gripper`）、URDF（1 个 `gripper_base_joint` + 2 个 `<mimic>` 平行爪）、以及 `nexarm_leader_follower.py`（`CMD_PC_SYNC_TEACH` 第 6 槽位）均确认：**夹爪就是 1 个标量关节 `ID6`**，直接按 6 维机器人（`J1–J5` + 夹爪 `ID6`）录制和控制即可。

### Q5：本机算力够不够？要不要租 Google Colab？
已实测本机环境：`NVIDIA GeForce RTX 3060 (12 GB VRAM)`，默认 `PATH` 为裸 **Python 3.10.11**（现有 `mujoco 3.3.7` / `robotic-arm 1.1.7` 应位于另一 Python 3.9 环境，**请勿污染**）。

| 算力平台 | ACT (`ResNet-18`, ~2–6 GB) | Diffusion Policy (~8–14 GB) | SmolVLA (~12–24 GB) | 关键注意 |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 3060 12 GB**（本机） | ✅ **推荐，轻松跑**（50 条约 20–40 min） | 🟡 需 `bs=4–8` + AMP | 🔴 偏紧 | 首选本地训练卡 |
| **RTX 5070 8 GB**（Blackwell `sm_120`） | ✅ 可跑（`bs=4–8` + AMP） | 🔴 易 OOM | 🔴 不现实 | 需 **PyTorch 2.7+ / CUDA 12.8 (`cu128`)** 及新驱动 |
| **Google Colab** | ✅ 免费 T4 (16 GB) 可跑 | ✅ Pro 租 L4 (24 GB) | ✅ L4 / A100 (40/80 GB) | Pro `\$9.99`/月 100 CU；T4 `~1.6–1.9`、L4 `~3–4.8`、A100 `~10.6–15` CU/h；权重务必存 Google Drive |

---

## 4. 推荐技术方案与数据规范

- **算法**：HuggingFace **LeRobot + ACT**（优先跑通端到端；若圈数不稳定，平滑升级为「ACT 逼近 + 循环拧盖原语」两阶段方案，或借鉴 **FILIC** 加入电流/负载特征）。
- **统一数据 Schema（仿真与真机 100% 同构）**：
  - `observation.images.cam_front`：RGB（`640×480` 或 `480×640`，30 fps）
  - `observation.images.cam_side`：RGB（第二路外置视角，30 fps）
  - `observation.state`：6 维 float（从臂当前 `J1..J5` + 夹爪 `ID6`；可选扩展 6 维舵机负载/电流）
  - `action`：6 维 float（平滑/下发的目标 `J1..J5` + 夹爪 `ID6`）
  - *(Depth 图仅作为可选辅助/瓶盖定位裁剪，不强依赖用于 ACT 主输入)*
- **双臂协作握手与防撞（RM65 持瓶必备）**：
  - `RM65 → NexArm`：RM65 将瓶子举入约定交接区并锁死夹稳后发送 **`BOTTLE_READY`**，确认停稳才允许 NexArm 启动接近与拧盖。
  - `NexArm → RM65`：拧完瓶盖并退回安全位后发送 **`CAP_DONE`**，RM65 再执行松手或下一步动作。
  - **抗扭与防撞**：RM65 持瓶须保证夹紧防旋转；交接区重叠空间必须在 `safety/action_guard.py` 中配置防撞边界，避免 NexArm 碰撞 RM65 或其末端夹手。
- **部署安全护栏**：任何神经网络策略输出**绝不直连真机**，必须经过限速、加速度限幅、软限位、防撞边界与急停开关后再下发 `COM3`。

---

## 5. 精选 Top 5 贴合论文（平行夹爪 + 拧瓶盖/精密旋转）

1. **FILIC: Dual-Loop Force-Guided Imitation Learning with Impedance Torque Control for Contact-Rich Manipulation Tasks** (2025) — **最贴合**
   - 链接：https://arxiv.org/abs/2509.17053 | 代码：https://github.com/OpenGHz/mujoco-wrench-estimator
   - 要点：**2 路外置 RGB、零腕部相机、零触觉/F/T 传感器**，ACT 风格策略 + 无传感器外力估计，实测**固定瓶身拧瓶盖**。
2. **Intent-guided Adaptive Stiffening for Visuomotor Policies under Unknown Resistance** (2026)
   - 链接：https://arxiv.org/abs/2610.18386
   - 要点：**无力传感器**，纯靠「指令动作 vs 实际运动误差」检测未知阻力，实测**拧瓶盖**。（*缺口：实验用腕部相机。*）
3. **InterACT: Inter-dependency Aware Action Chunking with Hierarchical Attention Transformers for Bimanual Manipulation** (2024, CoRL)
   - 链接：https://arxiv.org/abs/2409.07914 | 代码：https://github.com/Soltanilara/InterACT-LeRobot
   - 要点：平行夹爪 + **LeRobot/ACT 直接可训**，纯 RGB + 关节角实测双臂**握瓶 + 拧瓶盖**——在更新为 **RM65 持瓶 + NexArm 拧盖** 后结构匹配度进一步提升。（*缺口：原生为双臂 ALOHA，当前只需训练拧盖侧 NexArm。*）
4. **Hybrid Imitation Learning: Teleoperation Augmentation Primitives that Policies Learn to Trigger** (2025)
   - 链接：https://arxiv.org/abs/2512.04960
   - 要点：策略自主触发「多圈拧盖」原语（TAPs），明确指出**纯图像难判断瓶盖是否拧过一圈**，非常适合 `±120°` 5-DOF 多次抓放。
5. **ORPA: Online Residual Policy Adaptation for Robot Manipulation Control with Human Feedback** (2026)
   - 链接：https://arxiv.org/abs/2608.17323
   - 要点：在冻结的 ACT 上加轻量残差在线纠偏，实测**开瓶罐**，适合对不准/打滑时的低成本补救。

*(其他已知但排名靠后的参考：UMI `2402.10329` 强依赖腕部鱼眼 SLAM；Reactive Diffusion Policy `2503.02881` 依赖 GelSight 触觉皮肤。)*

---

## 6. 给下一位智能体的落地清单（Next Steps）

1. **新建隔离 Python 3.10 虚拟环境**（不改动原有 Python 3.9 真机环境）：安装 `torch` (CUDA)、`lerobot`、`opencv-python`、`pyrealsense2`、`mujoco`、`pyserial`；若使用 RTX 5070 需装 `cu128` / PyTorch 2.7+。
2. **搭建独立目录 `g:\rm65\nexarm_cap_il\`**（真机不在手边时先在仿真跑通全链路）：
   - `io/camera_interface.py`：抽象统一相机接口（`MuJoCoRGBDCamera` / `RealSenseCamera` / `OpenCVCamera`）。
   - `io/robot_interface.py`：抽象 6 维机器人接口（`SimNexArm` / `RealNexArm` 基于 1 Mbps `CMD 68` 或 Protocol V1.2 `0x70`/`0x71`）。
   - `sim/`：基于 `nexarm_description/urdf/nexarm.urdf.xacro` 的独立 MuJoCo 场景（固定水瓶 + 可旋转瓶盖 + **双外置虚拟相机 `front` / `side`**）。
   - `data/record_episode.py`：严格 20–30 Hz 同步录制器，输出 LeRobot 数据集格式（含 6 维 `state` / `action` + 可选电流/负载槽位）。
   - `safety/action_guard.py`：限速、限加速度、软限位与急停护栏。
3. **验证官方 `finsh.zip` 配置**：必要时解压查看 `G:\NexArm机械臂\1.教程资料\8. 模仿学习\02 附录\finsh.zip` 中的 `examples/nexarm/` 与 `PR_DESCRIPTION.md`，直接复用官方串口协议实现与 `lerobot-nexarm` 适配器。
4. **真机到位后切换**：先测算 **RM65 持瓶交接区边界** 并联调 `BOTTLE_READY` / `CAP_DONE` 握手信号；将两路外置相机分别插入**不同 USB 控制器/接口**（禁共 Hub），实测 `0x70`/`0x71` 或 `CMD 68` 达到 20–30 Hz 真帧率，在交接区内随机变动瓶子位姿采集 **80–120 条** 完整演示并在 RTX 3060 12 GB 上训练 ACT。
