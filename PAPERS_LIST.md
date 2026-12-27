# 拧瓶盖模仿学习与 Revo 2 灵巧手论文及仓库汇总

> **整理日期**：2026-12-26  
> **关联文档**：
> - [DIGITAL_TWIN_PROGRESS_AND_PLAN.md](file:///g:/rm65/digital_twin/DIGITAL_TWIN_PROGRESS_AND_PLAN.md)（RM65-BI + Revo 2 数字孪生主线）
> - [NEXARM_BOTTLE_CAP_IL_HANDOVER.md](file:///g:/rm65/NEXARM_BOTTLE_CAP_IL_HANDOVER.md)（NexArm 从臂夹爪模仿学习方案）

---

## 一、Top 5 最贴合「平行夹爪 + 外置相机 + 拧瓶盖」论文（方案一）

| # | 论文 | 年份 | 论文链接 | 代码仓库 | 核心要点 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| 1 | **FILIC**: Dual-Loop Force-Guided Imitation Learning with Impedance Torque Control for Contact-Rich Manipulation Tasks | 2025 | https://arxiv.org/abs/2509.17053 | https://github.com/OpenGHz/mujoco-wrench-estimator | **最贴合**：2 路外置 RGB、无腕部相机、无触觉/F/T 传感器，ACT + 无传感器外力估计，实测拧瓶盖 |
| 2 | **Intent-guided Adaptive Stiffening** for Visuomotor Policies under Unknown Resistance | 2026 | https://arxiv.org/abs/2610.18386 | — | 无力传感器，靠「指令 vs 实际运动误差」检测未知阻力，实测拧瓶盖（实验含腕部相机） |
| 3 | **InterACT**: Inter-dependency Aware Action Chunking with Hierarchical Attention Transformers for Bimanual Manipulation | 2024 (CoRL) | https://arxiv.org/abs/2409.07914 | https://github.com/Soltanilara/InterACT-LeRobot | 平行夹爪 + LeRobot/ACT 直接可训，纯 RGB + 关节角实测双臂握瓶 + 拧瓶盖 |
| 4 | **Hybrid Imitation Learning (TAPs)**: Teleoperation Augmentation Primitives that Policies Learn to Trigger | 2025 | https://arxiv.org/abs/2512.04960 | — | 策略自主触发「多圈拧盖」原语，适合 `±120°` 腕关节多次抓放循环 |
| 5 | **ORPA**: Online Residual Policy Adaptation for Robot Manipulation Control with Human Feedback | 2026 | https://arxiv.org/abs/2608.17323 | — | 冻结 ACT 上叠加轻量残差在线纠偏，实测开瓶罐 |

---

## 二、BrainCo Revo 2 灵巧手相关论文（方案二）

> 注：目前**没有**公开发表的 **「RM65 + Revo 2 真机拧瓶盖」** 同行评审论文或开源代码。

| 论文 | 年份 | 论文链接 | 硬件 / 任务 | 关键结论 / 成功率 |
| :--- | :---: | :--- | :--- | :--- |
| **RoboTacDex** | 2026 | https://arxiv.org/abs/2606.31836 | Unitree G1 + **双 Revo 2 Touch** / `UnscrewBottle` | **唯一真机 Revo 2 拧瓶盖**：6,000 条数据（多视角 RGB-D + 100 Hz 触觉）；GR00T N1.5 **60%**、ACT **30%**、DP **20%**；去掉触觉易**空转失效** |
| **Bench2Dex** | 2026 | https://arxiv.org/abs/2609.15726 | Isaac Lab 仿真，内置 **RM65 + Revo 2** | 唯一包含 RM65+Revo 2 构型的公开基准（26 任务、~1,300 条数据）；平均基线 ~27%–28%（未单独列出拧瓶盖单项） |
| **AgenticTactileVLA** | 2026 | https://arxiv.org/abs/2610.04391 | Unitree G1 + **Revo 2**（无触觉贴片） | 仅用电机电流 + 关节位置 + 状态机监督，抓酱油瓶等（非拧瓶盖）；整体 61.3% → **84.0%**，酱油瓶 73.3% → **93.3%** |
| **CFG-DP** | 2025 | https://arxiv.org/abs/2510.09786 | 人形机器人 + BrainCo 灵巧手 | BrainCo 手系参考 |

---

## 三、其他延伸参考论文

| 论文 | 年份 | 论文链接 | 代码仓库 | 备注 |
| :--- | :---: | :--- | :--- | :--- |
| **Reactive Diffusion Policy (RDP)** | 2025 (RSS) | https://arxiv.org/abs/2503.02881 | — | 平行夹爪 + GelSight Mini 视触觉传感器，慢规划 + 快力控闭环 |
| **UMI** (Universal Manipulation Interface) | 2024 | https://arxiv.org/abs/2402.10329 | https://github.com/real-stanford/universal_manipulation_interface | 手持鱼眼相机示教，依赖腕部 SLAM |
| **ALOHA Unleashed** | 2024 | https://arxiv.org/abs/2410.13126 | — | 双臂 ALOHA 2 + Diffusion Policy 接触式精细操作 |
| **Twisting Lids Off with Two Hands** | 2024 | https://arxiv.org/abs/2403.02338 | — | 双多指灵巧手，纯仿真 RL 零样本迁移拧开多种瓶盖 |
| **Efficient Bimanual Manipulation Using Learned Task Schemas** | 2019 (ICRA) | https://arxiv.org/abs/1909.13874 | — | 双臂平行夹爪 RGB，高层任务模式 + 参数化 RL 拧瓶盖 |
| **Maintaining Grasps within Slipping Bound by Monitoring Incipient Slip** | 2018 | https://arxiv.org/abs/1810.03131 | — | 平行夹爪 + GelSlim/GelSight 监测微滑移调节握力拧瓶盖 |

---

## 四、官方与开源工程仓库

- **HuggingFace LeRobot（模仿学习框架）**：https://github.com/huggingface/lerobot
- **Hiwonder 官方 NexArm LeRobot 适配**：https://github.com/Hiwonder-official/lerobot-nexarm
- **BrainCo Revo 2 + RM65 官方 ROS 2 仓库**（含 `revo2_with_rm65_demo/`）：https://github.com/BrainCoTech/brainco_hand_ros2
- **BrainCo 官方 Hand SDK**：https://github.com/BrainCoTech/brainco-hand-sdk
- **BrainCo 官方 Python SDK (`bc-stark-sdk`)**：https://pypi.org/project/bc-stark-sdk/
- **BrainCo 官方 Revo 2 URDF 模型**：https://github.com/BrainCoTech/revo2_description
