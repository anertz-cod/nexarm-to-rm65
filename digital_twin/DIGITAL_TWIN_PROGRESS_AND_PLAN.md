# 双 RM65-B + 双 BrainCo Revo 2 + 双 Astra Pro + Unitree L2 模仿学习拧瓶盖方案与进展（定版）

> **最终分工与方案定版（2026-12-27）**：
> - **搭档负责（左臂 `RM65-A` + 无触觉 Revo 2 左手 + 1 路腕部相机）**：自主抓起桌面水瓶，移入指定交接区后 **紧握瓶身并保持当前姿态完全锁死不归位**（充当抗扭固定台钳，防止拧盖时水瓶自转），发送 `BOTTLE_READY` 信号；等收到 `CAP_DONE` 后再放瓶归位。
> - **我们负责（右臂 `RM65-B` + 无触觉 Revo 2 右手，无腕部相机）**：**仅控制与采集 `RM65-B`**！收到 `BOTTLE_READY` 后，通过 **双外置 Orbbec Astra Pro（纯 RGB）+ Unitree 4D LiDAR L2** 定位被 `RM65-A` 持稳的水瓶盖 → `ACT_AlignCap` 从正上方垂直走廊自主对准瓶盖 → 触发**无触觉电流闭环 + J6 棘轮循环拧盖原语**拧开瓶盖 → 撤回竖直安全位并发送 `CAP_DONE`。
> - **安全与隔离原则**：所有数字孪生与模仿学习代码均隔离在 `E:\rm65\digital_twin\` 与 `E:\rm65\il_env\` 中，**绝不改动根目录已验证的 NexArm → RM65 真机遥操作脚本**。

---

## 一、已确认的硬件配置与软件环境

| 模块 | 已核实型号 / 配置 | 当前状态 |
| :--- | :--- | :---: |
| **机械臂布局** | 两台 **RM65-B / BI**，底座中心实测间距 **`1.20 m`**（`±0.60 m`），开机初始均为**竖直零位 `[0,0,0,0,0,0]`** | ✅ 已在数字孪生同步 |
| **灵巧手** | 两只 **强脑科技 BrainCo Revo 2（Basic / Pro 无触觉版）**；单指捏力 ≥15 N，四指无侧摆自由度 | ✅ 已确认，定案走电流/位移闭环 |
| **外置相机（我们侧）** | **2 台 Orbbec Astra Pro**（`VID_2BC5&PID_0501`），分别直连笔记本根集线器 Port #7 / #10 | ✅ 实测并发 `640×480 @ 30.2 FPS` 零掉帧 |
| **腕部相机（搭档侧）** | 仅左臂 `RM65-A` 配备 1 路腕部相机；右臂 `RM65-B` **无腕部相机** | ✅ 已在数字孪生同步 |
| **激光雷达** | **宇树 Unitree 4D LiDAR L2**（`360°×96°`、5 cm 盲区、≤2 cm 精度、64k 点/秒、UDP `192.168.1.62`） | ✅ 开源 STL 已入仿真，待真机网口联调 |
| **本机算力 & 隔离环境** | `NVIDIA GeForce RTX 5070 Laptop GPU (8 GB)`；独立 `E:\rm65\il_env`（Python 3.11.9） | ✅ `torch 2.10.0+cu128 (CUDA: True)` + `lerobot 0.4.4` + `cv2 4.12.0` + `mujoco 3.3.7` 验收通过 |

---

## 二、最新技术方案架构（RM65-A 静态持瓶 + RM65-B 自主找盖拧盖）

```mermaid
flowchart TD
    T0["搭档 RM65-A（有腕部相机）<br/>抓稳水瓶移入指定交接区 → 保持姿态完全锁死不归位 → 发 BOTTLE_READY"]
    T0 --> S_ALL

    subgraph S_ALL ["RM65-B 感知层（我们负责）"]
        S1["双外置 Orbbec Astra Pro<br/>前斜高位俯视 + 侧向平视 (~85°交叉)<br/>640×480 @ 30FPS 纯RGB 锁曝光"]
        S2["Unitree 4D LiDAR L2<br/>3D 点云去背景 + FK 分割<br/>输出: 瓶位粗坐标 / 手-瓶距离 / 臂间距"]
        S3["本体信号<br/>RM65-B 6轴角+J6电流<br/>无触觉 Revo 2 50Hz 位移滞后+电机电流"]
    end

    S_ALL --> ACT["阶段一：视觉+雷达对准（LeRobot + ACT_AlignCap）<br/>输入: 双路RGB + [RM65-B 6轴角, L2手-瓶位置/距离]<br/>仅需 50–80 条数据 → 沿瓶盖正上方垂直走廊移至瓶盖上方 2 cm"]
    ACT --> GATE{"双门控校验<br/>ACT 到位 AND L2 确认进入 ±2 cm 窗口？"}
    GATE -- "否（继续微调）" --> ACT
    GATE -- "是（防半空误触发）" --> PRIM["阶段二：确定性棘轮拧盖原语<br/>① 闭手前切 bc-stark-sdk 电流限幅 PD (I_max)<br/>② 50Hz 手指位移滞后(≤0.3)+电流抬升(≥60ms)判咬合防空转<br/>③ J6 逆时针 +120° & Z 微抬 0.8–1.0 mm → 张开 → J6 回转 -120° (3–4轮)<br/>④ J6 扭矩骤降 + 侧视 Astra Pro 瓶盖抬升 3–8 mm + Z 轻抬验证"]
    PRIM --> END["RM65-B 撤回竖直安全位 → 发 CAP_DONE → RM65-A 放瓶归位"]

    PRIM -. "全程串联，永不绕过" .-> SAFE["四重安全与防撞护栏<br/>① 严格时间解耦（RM65-A 全程锁死不动）<br/>② 伙伴底层双臂防撞驱动 + WorkspaceFence 静态禁区（仅开瓶肩+25mm垂直走廊）<br/>③ Unitree L2 实时 3D 点云防撞（监控两臂间距与人手闯入）<br/>④ dual_arm_twin.py 五重安全桥接（20°/s 限速 + 4态加速度锁死 + 空格/窗口急停）"]
```

### 核心设计要点（为什么这样最稳？）
1. **解决“单手拧盖水瓶跟着空转”的物理难题**：`RM65-A` 保持当前姿态不归位，充当高摩擦抗扭固定台钳；同时因为 `RM65-A` 全程锁死绝对不动（严格时间解耦），避免了双臂同时运动的动态避碰复杂度。
2. **绕开双 Astra Pro 硬件短板**：两台 Astra Pro 只开 **纯 RGB（`640×480 @ 30 FPS`）**，避免双机主动红外散斑互扰及 60 cm 深度盲区，采集与推理前用 [test_dual_astra_pro.py](file:///E:/rm65/digital_twin/test_dual_astra_pro.py) 手动锁定曝光。
3. **Unitree L2 激光雷达的精准定位（只干它擅长的事）**：
   - **不拿 L2 判“手指有没有碰到瓶盖”**（L2 精度 `≤2 cm` 且闭手自遮挡，毫米级接触判定交给无触觉 Revo 2 自身 50 Hz 位置滞后 + 电机电流）；
   - **拿 L2 干三件神活**：① 全局 3D 水瓶粗定位（对准不透明瓶盖/腰部标签避开透明瓶身穿洞）；② 为 `ACT_AlignCap` 提供 1–4 维低维手-瓶距离特征 + 拧盖原语 `±2 cm` 硬门控（消灭 Hybrid IL 半空误触发）；③ 独立于相机的 3D 物理防撞（监控 RM65-B 相对静止 RM65-A 机身/持瓶手与人手的安全距离）。
4. **保护 383 g 无触觉 Revo 2 与 RM65 硬件**：
   - Revo 2 指尖套**薄硅胶防滑指套**；闭手前切 `I_max` 电流限幅模式，单指连续超限 0.3 s 立刻松手；
   - RM65-B 仅从正上方俯抓、靠 J6 单轴同轴旋拧，设置 J6 扭矩软阈值（卡死超 0.5 s 立刻停转小幅回退卸力）。

---

## 三、当前已完成进展

| 模块 | 状态 | 关键文件与验证结果 |
| :--- | :---: | :--- |
| 单臂 NexArm + RM65 数字孪生与真机安全桥接 | ✅ 已实机验证 | [dual_arm_twin.py](file:///E:/rm65/digital_twin/dual_arm_twin.py)：4 态加速度锁死 + J6 法兰映射 + `--bridge-live` 真机完全对齐 |
| 双 RM65 + 双 Revo 2 + 双 Astra Pro + Unitree L2 新场景 | ✅ 已自检通过 | [build_dual_rm65_scene.py](file:///E:/rm65/digital_twin/build_dual_rm65_scene.py)：1.20 m 间距、竖直零位、真实开源 [l2_lidar.stl](file:///E:/rm65/digital_twin/assets/unitree_l2/meshes/l2_lidar.stl)、4 路相机与 L2 虚拟扫描全绿 |
| 双路 Orbbec Astra Pro 真机接入与预览工具 | ✅ 已实测 30.2 FPS | [test_dual_astra_pro.py](file:///E:/rm65/digital_twin/test_dual_astra_pro.py)：支持 `--probe` 测速与 `--preview` 双屏准星锁曝光 |
| 独立模仿学习训练环境 `E:\rm65\il_env` | ✅ 已验收通过 | `torch 2.10.0+cu128 (RTX 5070 CUDA: True)` + `lerobot 0.4.4` + `cv2 4.12.0` + `mujoco 3.3.7` |
| 原生 `.exe` 启动器与命令速查表 | ✅ 已交付 | [NexArm_RM65_数字孪生.exe](file:///E:/rm65/launchers/NexArm_RM65_%E6%95%B0%E5%AD%97%E5%AD%AA%E7%94%9F.exe)、[NexArm_to_RM65_真机遥操作.exe](file:///E:/rm65/launchers/NexArm_to_RM65_%E7%9C%9F%E6%9C%BA%E9%81%A5%E6%93%8D%E4%BD%9C.exe)、[PowerShell常用启动命令清单.txt](file:///E:/rm65/launchers/PowerShell%E5%B8%B8%E7%94%A8%E5%90%AF%E5%8A%A8%E5%91%BD%E4%BB%A4%E6%B8%85%E5%8D%95.txt) |

---

## 四、接下来分步落地清单（聚焦 RM65-B 任务二）

1. **Step 1｜在双 RM65 数字孪生里先离线跑通「RM65-A 静态持瓶 → RM65-B 仿真采数 + ACT 训练 + 棘轮拧盖」**
   - 在 [build_dual_rm65_scene.py](file:///E:/rm65/digital_twin/build_dual_rm65_scene.py) 场景中让 `RM65-A` 保持持瓶静止姿势，用 `astra_front_cam` + `astra_side_cam` + `simulate_l2_lidar_scan()` 自动生成 50 条标准 LeRobot 数据，在 `E:\rm65\il_env`（RTX 5070）上跑通 `ACT_AlignCap` 训练与推理闭环，确保整条代码链路 0 报错。
2. **Step 2｜真机 Unitree L2 网口接入 + 4 步标定脚本**
   - 配置 L2 网段（与 RM65 `192.168.31.18` 共存）、固定支架并标定 L2 → RM65-B 外参、静态背景扣除、基于 FK 的点云分割（水瓶中心 + 臂间距 + 闯入物拦截）。
3. **Step 3｜编写 30 Hz 多传感器同步采集器并采集 RM65-B 真机数据（50–80 条）**
   - 3 线程异步缓存（双 Astra Pro + Unitree L2 + RM65-B 6 轴）+ 30 Hz 主节拍器直写 LeRobot 数据集；
   - 让 `RM65-A` 在交接区内微调不同持瓶位置/倾角并锁死，遥操作 `RM65-B`（真机 NexArm 需开 1 Mbps 高速上报）流畅移至瓶盖正上方 2 cm 就绪位，采集 50–80 条数据并训练真机 `ACT_AlignCap`。
4. **Step 4｜无触觉 Revo 2 电流阈值标定 + 搭档防撞/握手联调 + 实机测试**
   - 完成 Revo 2 空载/夹盖 1 分钟电流与位置滞后标定，套上硅胶防滑指套；
   - 对接搭档的 `BOTTLE_READY` / `CAP_DONE` 握手信号与伙伴的底层双臂防撞驱动；
   - 全程串联 `dual_arm_twin.py` 五重安全桥接，先用**预松半圈**水瓶连测 20 轮（有固定小偏差按需补录 20 条纠偏），最后挑战未开封瓶盖！

---

## 五、当前仍需攻克的重点难点

1. **1.20 m 间距下的交接区可达边界实测**：RM65 单臂法兰伸展半径约 `0.61 m`（含 Revo 2 掌心约 `0.72 m`），两臂间距 `1.20 m` 时交接区须定在双臂连线中段附近（`y ≈ 0~0.15 m`），需在真机/仿真中实测确定两臂既不奇异又不相撞的精确交接区范围。
2. **RM65-A 静止持瓶时的空间遮挡与垂直进入走廊**：因 `RM65-A` 留在交接区不归位，须微调两台 Astra Pro 与 L2 的摆放角度避免被 `RM65-A` 遮住瓶盖，并在 `WorkspaceFence` 中把 `RM65-A` 持瓶手设为禁区，强制 `RM65-B` 从瓶盖正上方垂直进入。
3. **真机 NexArm 采数真提频**：真机遥操作采集模仿学习数据时，须将 NexArm 串口从默认 2 Hz 切到 1 Mbps 高速上报（`CMD 68` 或协议 V1.2 `0x70/0x71`），且严禁逐帧 `CMD 96` 回读。
4. **Unitree L2 透明瓶身点云稀疏与网段共存**：须优先提取不透明瓶盖与腰部标签段的高反射点云，并妥善配置 L2（默认 `192.168.1.62`）与 RM65（`192.168.31.18`）的网卡 IP。
5. **无物理急停下的自主策略安全边界**：任何 ACT 策略与拧盖原语输出严禁直连真机，必须 100% 经过低速限幅、空间围栏、4 态加速度锁死、L2 防撞拦截、以及空格/ESC/窗口关闭/`stop_rm65.py` 毫秒急停。
