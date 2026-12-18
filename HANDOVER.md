# NexArm → RM65 遥操作项目交接文档（Handover）

> 交接日期：2026-12-17  
> 工作目录：`E:\rm65`  
> 相关历史简报：[PROJECT_SUMMARY.md](file:///E:/rm65/PROJECT_SUMMARY.md)

---

## 1. 项目概况、硬件资料与安全红线

- **总目标**：打通 **Hiwonder NexArm**（主端 5 轴示教臂）与 **RealMan RM65-BI**（从端 6 轴协作机械臂），分两阶段实现平滑安全的遥操作：
  - **第一阶段（已完成）**：关节空间平滑映射 + 5 轴加速度突变 4 态柔和保护 + 解锁前位置同步追齐。
  - **第二阶段（代码与离线全链路自检已完成，待现场真机验收）**：NexArm FK → 6-DOF 空间增量映射 → RM65 官方 SDK `Algo` 端点逆解（IK），支持 RM65 默认竖直零位直接启动。
- **范围边界**：
  - **`ID6`（第 6 轴扳机）彻底闲置**，预留给后续 **BrainCo Revo 2 灵巧手**，不参与机械臂控制与安全门控。
  - 阶段一中 RM65 `joint6` 锁定 `0.0°`；阶段二通过 6-DOF IK 实现 RM65 全部 6 轴协同运动。
- **现场安全红线（极重要）**：
  - 现场**暂无物理急停按钮**！真机运行前必须确认机械臂周围净空；
  - 运行中随时在终端拍 **`Space` / `ESC` / `q` / `Ctrl+C`** 触发毫秒级 `set_arm_stop`，也可另开终端运行 `python E:\rm65\stop_rm65.py` 强制急停；
  - **禁止在非交互后台替用户启动 `--live`**，真机联动必须由用户在交互终端亲手输入 `yes` 启动。

### 1.1 第一阶段实测确认的硬件与环境资料

| 项目 | 实测确认参数 |
| :--- | :--- |
| **主臂 NexArm** | USB 串口 `COM4`，波特率 `115200`，8N1，`DTR=False, RTS=False`；默认 2 Hz 输出 `[Teach] Pos: p1 p2 p3 p4 p5 p6`；角度换算 `deg = pulse * 360.0 / 4096.0`；总连杆约 **0.4 m 级** |
| **从臂 RM65-BI** | 局域网 TCP `192.168.31.18:8080`，固件 `V1.7.5`，Ping 约 2–5 ms；连杆长度 **`0.2405 + 0.256 + 0.21 + 0.144 = 0.8505 m`**；系统默认启动姿势为**竖直零位 `[0, 0, 0, 0, 0, 0]`**（末端 `Z = 850.5 mm`） |
| **Python 环境** | Windows Python 3.9（位于沙盒外，执行脚本需注意路径/权限）；已安装验证：`numpy 2.0.2`、`robotic-arm 1.1.7`（官方 V2 SDK，含 `RoboticArm` / `Algo`）、`pyserial 3.5` |

---

## 2. 第一阶段总结：搜集资料与已完成功能

### 2.1 实测搜集的关键数据与关节映射
- **物理关节 ↔ 串口槽位确权**（遵循「图 1-1 推荐方案 A」）：
  - `ID1 (Pos[0]) → RM65 joint1`（`dir = +1`，软限位 `±175°`，硬件 `±178°`；注：J1 为多圈计数，曾读到 `-32614` 脉冲）
  - `ID2 (Pos[1]) → RM65 joint2`（`dir = -1`，软限位 `±127°`，硬件 `±130°`）
  - `ID3 (Pos[2]) → RM65 joint3`（`dir = +1`，软限位 `±132°`，硬件 `±135°`）
  - `ID4 (Pos[3]) → RM65 joint4`（`dir = +1`，软限位 `±175°`，硬件 `±178°`）
  - `ID5 (Pos[4]) → RM65 joint5`（`dir = +1`，软限位 `±125°`，硬件 `±128°`）
  - `ID6 (Pos[5])`：闲置；`RM65 joint6` 软限位 `±170°`（防绕线）。
- **5 轴逐关节加速度实测与安全阈值**（基于 2026-12-15 正常柔和移动 vs 猛掰停稳采样，数据见 [nexarm_accel_log.csv](file:///E:/rm65/nexarm_accel_log.csv)）：

| 关节 | 实测正常峰值 `\|a\|` | 锁死倍率 | **触发锁死上限** | **解除锁死上限（1/6）** |
| :--- | :---: | :---: | :---: | :---: |
| **J1** | `271.1 °/s²` | `× 1.15` | `> 311.8 °/s²` | `≤ 45.2 °/s²` |
| **J2** | `37.4 °/s²` | `× 3.50` | `> 130.9 °/s²` | `≤ 6.2 °/s²` |
| **J3** | `75.6 °/s²` | `× 2.80` | `> 211.7 °/s²` | `≤ 12.6 °/s²` |
| **J4** | `99.5 °/s²` | `× 3.30` | `> 328.3 °/s²` | `≤ 16.6 °/s²` |
| **J5** | `158.9 °/s²` | `× 1.30` | `> 206.6 °/s²` | `≤ 26.5 °/s²` |

### 2.2 第一阶段已完成的核心功能（[nexarm_to_rm65.py](file:///E:/rm65/nexarm_to_rm65.py)）
1. **信号预处理**：取模跨零解缠绕 `(deg - prev + 180) % 360 - 180`（抗 J1 `int16` 多圈计数溢出回绕）+ `0.20°` 编码器静止死区滤波。
2. **100 Hz 二阶无超调平滑透传**：
   - `winmm.timeBeginPeriod(1)` + 轻量自旋保证 100 Hz 周期误差 `< 0.2 ms`；
   - `SecondOrderJointSmoother`（速度/加速度双限幅 + 平方根无超调刹车包络 + J2/J3 大惯量轴加速度权重压低至 `0.65 / 0.60`），配合 `movej_canfd(follow=True, trajectory_mode=2, radio=600)` 彻底消除 2 Hz 阶跃引起的减速器异响。
3. **5 轴加速度突变 4 态柔和保护与解锁前位置同步**：
   - `ACTIVE`（正常跟随）→ `BRAKING`（单帧任一轴超限后不断发 CANFD，按余弦包络 `≥ 25` 帧 + J2/J3 静音减速度护栏平滑刹停；**刹停未完成前禁止解锁**）→ `LOCKED_HOLD`（完全停稳零下发）→ `SYNCING`（5 轴加速度均降至 `1/6` 上限以下后，**保留锁死前原对齐基准不覆写**，在解除锁死前一帧将 NexArm 当前位置同步给 RM65 平滑追齐后再切回 `ACTIVE`；若角差超 `--max-sync-deg 30` 则拒绝同步并保持锁死，提示将主臂移回附近）。
4. **配套调试工具**：状态诊断 `--status`、交互对零 `--calibrate`、快捷微调 `--adjust j2:+90 / flip:j3`、离线自检 `--selftest`、独立加速度保护测试 [nexarm_accel_guard_test.py](file:///E:/rm65/nexarm_accel_guard_test.py)、测算向导 [nexarm_accel_probe.py](file:///E:/rm65/nexarm_accel_probe.py)、轴识别工具 [identify_nexarm_axes.py](file:///E:/rm65/identify_nexarm_axes.py)。

### 2.3 第一阶段踩坑与避坑记录
1. **`movej_canfd` 不跟动坑**：`trajectory_mode=2` 必须配 `follow=True` + 100 Hz 高精度周期，旧版 `follow=False` + 50 Hz 会首步后失跟。
2. **J3 异响成因**：NexArm 默认 2 Hz（0.5 s/帧）直接透传或锁死瞬间一帧断发会敲击减速器，必须保留 `SecondOrderJointSmoother` + `step_soft_stop()`。
3. **J1 多圈特性**：底座为多圈计数且轻握有 `±10~32 °/s²` 微晃，需取模解缠绕且解锁阈值保持 `45.2 °/s²`；`nexarm_rm65_calib.json` 中 J1 存在多圈偏置，使用默认 `clutch` 模式或启动对齐零点可完全免疫。
4. **文档与真机差异**：原设计文档图 1-1 把 RM65 `J4/J5` 描述写反（真机 `J4` 绕小臂自转、`J5` 腕部俯仰），代码按 `ID4→J4, ID5→J5` 一致映射。

---

## 3. 第二阶段总结：目标、方案与技术架构

### 3.1 第二阶段核心目标
- 实现 **NexArm FK → 6-DOF 空间增量映射（位置 + 姿态） → RM65 官方 SDK `Algo` 端点逆解（IK）**，驱动 RM65 全部 6 轴协同平滑跟踪末端位姿；
- **原生支持 RM65 默认竖直零位 `[0, 0, 0, 0, 0, 0]` 直接启动**，消除单动某轴时无关关节（尤其是 `J3/J4/J5`）乱扭的问题；
- 全程保持高柔和度与完整安全防护（双重平滑 + 笛卡尔围栏 + IK 防甩臂 + 4 态加速度保护与解锁同步）。

### 3.2 采用方案与模块化结构（独立于阶段一，随时可回退）
- **映射模式**：**方案 A —— 默认 `--ik-mode pose`（6-DOF 位置 + 全姿态同步）**，同时保留 `--ik-mode pos`（仅 3D 位置 + 腕心跟踪 + 锁定初始姿态）可选切换。
- **IK 求解路线**：**路线 A —— 官方 `robotic-arm` V2 SDK `Algo(RM_MODEL_RM_65_E, RM_MODEL_RM_B_E)`**（单位：位置 `m`、姿态欧拉角 `rad`、关节角 `deg`）。
- **模块化文件**：
  1. [nexarm_kinematics.py](file:///E:/rm65/nexarm_kinematics.py)：NexArm 5 轴正运动学（FK）与官方一致的 `Rz @ Ry @ Rx` 欧拉角/旋转矩阵转换。采用与 RM65 严格同向（`J1:+Z, J2/J3/J5:-Y, J4:+Z`）的 **`0.5×` RM65 等比 0.425 m 模型**（`0.12025 / 0.128 / 0.105 / 0.072 m`），支持 JSON 配置按实测尺寸微调。
  2. [cartesian_mapper.py](file:///E:/rm65/cartesian_mapper.py)：`WorkspaceFence`（桌面墙 `z_min=0.15 m`、兼容竖直零位的顶墙 `z_max=0.852 m` 与球壳 `r_max=0.612 m`、低空防自撞圆柱）、`LeaderAngleSmoother`（100 Hz 主臂弧线二阶平滑）、`CartesianSecondOrderSmoother`（`pos` 模式笛卡尔平滑）与 `CartesianTeleopMapper`（6-DOF 增量映射，默认 `pos_scale=2.0`）。
  3. [rm65_ik_solver.py](file:///E:/rm65/rm65_ik_solver.py)：官方 `Algo` 双候选池逆解（合并 `rm_algo_inverse_kinematics_all` 全解析分支 + `rm_algo_inverse_kinematics` 单解）+ 软限位校验 + 单步防甩臂跳变拦截（`≤ 35°`）+ 腕部共轴奇异精确矩阵反算。
  4. [nexarm_cartesian_teleop.py](file:///E:/rm65/nexarm_cartesian_teleop.py)：阶段二主控入口（含 `--selftest`、`--check-fk`、`--dry-run` 100 Hz 真实仿真、`--live` 真机双重柔和联动）。

### 3.3 涉及的技术层面与阶段二踩坑修复
1. **传感预处理层**：复用取模跨零解缠绕、`0.20°` 死区、5 轴加速度监控（首帧置 `prev_vel=None` 消除启动第二帧误触发；刹停未完成禁止解锁）。
2. **运动学与空间变换层**：
   - 启动瞬间将 NexArm 逻辑角自动对齐到 RM65 当前真实角（竖直即 `[0,0,0,0,0]`），保证启动零跳变且免疫 J1 多圈偏移；
   - **已修坑 1（坐标反向 & `pos` 模式锁姿态导致 `J3/J4/J5` 乱扭）**：实测确认 RM65 关节轴为 `J2/J3/J5 = -Y` 后修正 `NexArmFK`，并切换默认 `pose` 全姿态同步；
   - **已修坑 2（直线割圆弦虚假弯肘）**：在 `pose` 模式下用 100 Hz `LeaderAngleSmoother` 沿主臂真实运动流形推进再做 FK → 6-DOF 映射 → IK，消除 0.5 s 割圆弦引发的 34° 虚假弯肘；
   - **已修坑 3（RM65 SDK `J5 = 0°` 数值缺陷导致 `J3` 负向冻结）**：实测发现在竖直腕部共轴（`|J5| < 0.5°`）处，SDK `all` 接口偶发算错 `J4/J6`、单解接口翻肘触发 50° 跳变拦截。已在 [rm65_ik_solver.py](file:///E:/rm65/rm65_ik_solver.py#L106-L129) 用目标旋转矩阵精确反算 `J4 + J6` 总转角并保持 `J6` 延续上一拍，经 **4,800 步 `0.1°` 密集扫描（`J2=0/±15/+40° × J3=0→±60°`）全 0 失败**！
3. **双重柔和滤波层**：前端 100 Hz 弧线二阶平滑 → 官方 IK 微步解算 → 后端 `SecondOrderJointSmoother`（J2/J3 权重 `65%/60%`）→ RM65 `radio=600` 控制器滤波；IK 不可达时用 `blocked_target` 记忆防边界反复蹭动。
4. **安全防护层**：`WorkspaceFence` + 软限位 + 防甩臂跳变拦截 + 4 态加速度柔和刹停与解锁前 3D 同步（超 `--max-sync-mm 150` 拒绝解锁并提示移回）+ 软件急停兜底。

### 3.4 当前离线自检验证结果（2026-12-15/17 全项 PASS）
- `NexArmFK × 2` vs `RM65 Algo FK` 逐轴对齐误差：**`0.0000 ~ 0.0001 mm`**；
- 竖直零位 `[0,0,0,0,0,0]` 直接启动单轴测试：仅动 `J2(30°)` / `J3(25°)` / `J5(25°)` 末端误差 `0.005 ~ 0.036 mm`，**非目标轴最大波动 `0.003° ~ 0.009°`**；5 轴联动 `[25,35,30,20,-15]` 末端误差 `0.081 mm`；
- 全部自检命令（`nexarm_to_rm65.py --selftest`、`nexarm_cartesian_teleop.py --selftest`、`nexarm_accel_guard_test.py --selftest`）均为 **PASS**。

---

## 4. 目录文件与常用命令速查

| 文件 | 用途 | 常用命令 |
| :--- | :--- | :--- |
| [nexarm_cartesian_teleop.py](file:///E:/rm65/nexarm_cartesian_teleop.py) | **阶段二主控（默认 `pose` 6-DOF + 竖直启动）** | `python E:\rm65\nexarm_cartesian_teleop.py --selftest`<br>`python E:\rm65\nexarm_cartesian_teleop.py --check-fk`<br>`python E:\rm65\nexarm_cartesian_teleop.py --dry-run`<br>`python E:\rm65\nexarm_cartesian_teleop.py --live --max-speed 20 --max-accel 30` |
| [nexarm_kinematics.py](file:///E:/rm65/nexarm_kinematics.py) | 阶段二：NexArm 5 轴 FK 与欧拉/矩阵工具 | 被主控导入；可用 `--save-link-config` 生成 `nexarm_cartesian_config.json` |
| [cartesian_mapper.py](file:///E:/rm65/cartesian_mapper.py) | 阶段二：6-DOF 增量映射、安全围栏与平滑器 | 被主控导入 |
| [rm65_ik_solver.py](file:///E:/rm65/rm65_ik_solver.py) | 阶段二：官方 SDK `Algo` 双池 IK + 共轴奇异修正 | 被主控导入 |
| [nexarm_to_rm65.py](file:///E:/rm65/nexarm_to_rm65.py) | **阶段一主控（关节映射 + 4 态保护 + 解锁同步）** | `python E:\rm65\nexarm_to_rm65.py --status`<br>`python E:\rm65\nexarm_to_rm65.py --live --max-speed 20 --max-accel 30` |
| [stop_rm65.py](file:///E:/rm65/stop_rm65.py) | **RM65 独立一键急停** | `python E:\rm65\stop_rm65.py` |
| [identify_nexarm_axes.py](file:///E:/rm65/identify_nexarm_axes.py) | NexArm 物理关节 ↔ 串口 `Pos[0..5]` 只读识别 | `python E:\rm65\identify_nexarm_axes.py` |
| [nexarm_accel_guard_test.py](file:///E:/rm65/nexarm_accel_guard_test.py) / [nexarm_accel_probe.py](file:///E:/rm65/nexarm_accel_probe.py) | 5 轴加速度保护独立测试 / 逐轴采样向导 | `python E:\rm65\nexarm_accel_guard_test.py --port COM4` |
| [nexarm_rm65_calib.json](file:///E:/rm65/nexarm_rm65_calib.json) | 阶段一标定文件（`offset_deg`, `directions`, `scales`） | 阶段二自动继承 `directions` |

---

## 5. 新对话接手后的下一步待办（Checklist）

- [ ] **1. 现场验收阶段二 & 确认 `J3` 实机表现**：
  - 先跑 `python E:\rm65\nexarm_cartesian_teleop.py --dry-run` 单独掰动 NexArm 第 3 节，验证修复 SDK `J5=0°` 缺陷后终端 `解算6轴(°)` 的 `J3` 是否正常跟随；
  - 若干跑中 `J3` 仍不动，立刻用 `python E:\rm65\identify_nexarm_axes.py` 排查主臂第 3 节串口读数或加速度触发状态；
  - 干跑全绿后，确认净空执行真机低速验收：`python E:\rm65\nexarm_cartesian_teleop.py --live --max-speed 20 --max-accel 30`，核对竖直启动、单动 J2/J3/J5 无无关轴乱扭、猛掰柔和刹停与解锁前 3D 同步追齐。
- [ ] **2. 实测微调 NexArm 连杆尺寸（可选）**：
  - 用 `--save-link-config` 导出 `nexarm_cartesian_config.json`，按卡尺/卷尺实测毫米数微调 `base_z / upper_arm / forearm / wrist_tip`（注：若偏离 RM65 `0.5×` 比例，需同步微调 `--pos-scale`）。
- [ ] **3. 高频通信升级（可选）**：
  - 排查 NexArm 固件是否支持高频主动查询（如 `CMD=68/96`），将主臂输入从 2 Hz 提升至 20–50 Hz 进一步降低延迟。
- [ ] **4. 后续扩展**：接入闲置的 `ID6` 扳机控制 **BrainCo Revo 2 灵巧手**。
