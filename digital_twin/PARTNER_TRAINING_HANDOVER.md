# 搭档协同交接指南：RM65-B 瓶盖对准虚拟模仿学习（LeRobot + ACT）

> **致搭档 / 对方智能体**：欢迎一起同步跑通咱们的「双 RM65-B + 双 BrainCo Revo 2 + 双外置 Orbbec Astra Pro + Unitree 4D LiDAR L2」拧瓶盖模仿学习项目！  
> 本文档专门向你说明：**我们现在正在跑什么、它有什么用、仓库里哪些文件是跑起来必需的、以及你在自己电脑上需要安装哪些前置环境与启动命令**。  
> **双臂握手接口规范另见**：[DUAL_RM65_HANDOVER_PROTOCOL.md](DUAL_RM65_HANDOVER_PROTOCOL.md)

---

## 一、我们现在正在跑的是什么东西？

我们目前在 **MuJoCo 3.3.7 数字孪生环境** 中，正在跑通 **任务二（右臂 `RM65-B` 自主找瓶盖并拧开）** 的全套虚拟模仿学习闭环（代码位于 `digital_twin/sim_il/`）：

1. **场景构型（1:1 对齐实验室方案）**：
   - 左臂 **`RM65-A`**（搭档负责，挂载无触觉 Revo 2 左手 + 1 路腕部相机）与右臂 **`RM65-B`**（我方负责，挂载无触觉 Revo 2 右手，**无腕部相机**），双臂间距 `1.20 m`、竖直零位启动；
   - **2 路外置 Orbbec Astra Pro**（前斜高位俯视 + 侧向平视约 `80°` 交叉视角，纯 RGB，其中前斜相机为双方共用）；
   - **1 台宇树 Unitree 4D LiDAR L2**（加载真实开源 STL 外壳，基于 `mj_ray` 模拟 `360°×96°` 3D 点云与手-瓶距离）；
   - 桌面交接区随机摆放矿泉水瓶（每次位置随机变化）。
2. **数据与算法**：
   - 使用官方 SDK `RM65AlgoSolver` IK 在仿真中自动生成 **50 条（2,250 帧）** 标准 **HuggingFace LeRobot** 格式专家示范数据：
     - 输入：`cam_front` RGB（`240×320`）+ `cam_side` RGB（`240×320`）+ 9 维状态 `[RM65-B 6轴角, L2 手-瓶相对 XYZ]`；
     - 输出：6 维动作 `[RM65-B 目标 6 轴角]`。
   - 在本机 GPU 上用 **`lerobot-train` 训练 `ACT_AlignCap`（Action Chunking with Transformers）** 策略网络（`chunk_size=25`, `n_action_steps=8`, 开启混合精度 `AMP`）。
3. **闭环推理 + 混合拧盖原语**：
   - 训练完成后，在未见过的随机水瓶位姿上运行 `eval_act_sim.py`：`ACT` 负责把 `RM65-B` 送到瓶盖正上方 `1.5 cm` 垂直就绪位 → **Unitree L2 距离门控校验**（防半空误触发）→ 触发 **Hybrid IL 确定性 3 轮 J6 棘轮拧盖原语**（`捏紧 → J6 +120° → 松手 → 回转` × 3 轮 → 轻抬脱离）。

---

## 二、现在跑这个虚拟模仿学习有什么用？

先明确一点：**纯仿真数据训出来的模型不会直接零样本拿去控真机**（存在视觉域差异 `Sim-to-Real Gap`）。它有 **4 个极其关键的工程价值**：
1. **提前把整套训练 & 推理代码 100% 跑通排雷**：提前解决 Windows 下 `PyTorch CUDA`、`LeRobot 0.4.4`、多进程读图加速、张量归一化等所有环境坑；真机数据一采完，**同一套代码零改动直接训真机模型**！
2. **零成本暴露致命几何/运动学真机隐患**：例如我们刚刚在仿真里用官方 SDK IK 提前实测发现——**`RM65-B` 严格垂直朝下（`-Z`）俯抓瓶盖的最大舒适半径仅约 `0.245 ~ 0.355 m`**，且瓶盖举太高会让 `J5` 撞到 `±125°` 软限位（这些重要约束已同步写入 [DUAL_RM65_HANDOVER_PROTOCOL.md](DUAL_RM65_HANDOVER_PROTOCOL.md)）。
3. **摸清最佳超参数与硬件耗时**：提前验证 `ACT` 的 `chunk_size`、`AMP` 混合精度、`num_workers=4` 加速、显存占用以及未见瓶位的毫米级对准精度。
4. **后续进阶底座**：真机少样本阶段可作为仿真预训练/混合训练（Co-training）底座。

---

## 三、仓库里哪些文件是你跑起来必需的？

拉取（`git clone` / `git pull`）本仓库后，你**只需要关注下面这些文件**（根目录的其他 `nexarm_*.py` 属于真机 NexArm 遥操作稳定版，**请不要修改它们**）：

| 目录 / 文件 | 作用 | 是否必需 |
| :--- | :--- | :---: |
| `digital_twin/sim_il/sim_env.py` | MuJoCo 双外置相机 + 虚拟 L2 + RM65-B 仿真环境与棘轮拧盖原语 | ✅ 必需 |
| `digital_twin/sim_il/generate_dataset.py` | 自动生成 50 条标准 LeRobot 格式仿真数据集脚本 | ✅ 必需 |
| `digital_twin/sim_il/eval_act_sim.py` | 加载训练好的 ACT 权重跑定量评测或打开 3D 窗口可视化观看 | ✅ 必需 |
| `digital_twin/build_dual_rm65_scene.py` | 构建「双 RM65 + 双 Revo 2 + 双 Astra Pro + Unitree L2」场景 XML（支持 `--view` 预览） | ✅ 必需 |
| `digital_twin/setup_assets.py` | 一键自动拉取官方 RM65-B、BrainCo Revo 2、Unitree L2 开源 3D 模型资产 | ✅ 必需 |
| `rm65_ik_solver.py`、`nexarm_kinematics.py` | 根目录只读复用的官方 SDK Algo 逆解器与旋转矩阵工具 | ✅ 必需 |
| `digital_twin/DUAL_RM65_HANDOVER_PROTOCOL.md` | 双臂 TCP JSON 握手协议（`BOTTLE_READY` / `CAP_DONE` / `ESTOP`）与搭档侧参考代码 | ✅ 对接必看 |
| `digital_twin/test_dual_astra_pro.py` | 真机双路 Orbbec Astra Pro 并发测速与同屏预览锁曝光工具 | 🟡 上真机相机时用 |

> **说明**：`il_env/`（虚拟环境，数 GB）与 `digital_twin/sim_il/outputs/`（训练权重）不会随 Git 上传，你按下面步骤在本地 5 分钟就能建好环境和跑出数据。

---

## 四、搭档电脑需要下载的前置环境（Windows 10/11 + NVIDIA GPU）

### 1. 基础软件
- **Python 3.10 或 Python 3.11（64 位）**：推荐 `Python 3.11.9`（官网安装时勾选 `Add Python to PATH`）；
- **Git**：用于拉取仓库；
- **NVIDIA 最新显卡驱动**：终端执行 `nvidia-smi` 能正常看到显卡型号即可（建议显存 **≥ 8 GB**，RTX 3060 12 GB / 4060 / 5070 均可流畅训练 ACT）。

### 2. 一键创建隔离虚拟环境并安装 Python 依赖（照抄即可）

打开 PowerShell，进入你 clone 下来的仓库目录（假设为 `rm65`）：

```powershell
# 1. 创建独立虚拟环境（不污染系统 Python）
python -m venv il_env
.\il_env\Scripts\Activate.ps1

# 2. 安装 LeRobot、MuJoCo、睿尔曼官方 SDK 与 OpenCV
pip install lerobot==0.4.4 mujoco==3.3.7 robotic-arm opencv-python pyserial

# 3. 【重要避坑！】强制覆盖装回 CUDA GPU 版 PyTorch
#    原因：pip 安装 lerobot==0.4.4 时默认会把 PyTorch 装成 CPU 版！
#    - 若你的显卡是 RTX 30 / 40 系（如 3060 / 4060 / 4090），用 cu124：
pip install --force-reinstall --no-deps torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu124
#    - 若你的显卡是 RTX 50 系（Blackwell，如 5070 / 5080 / 5090），把上面末尾的 cu124 改成 cu128！

# 4. 验证 GPU 与核心库是否全部就绪（看到 CUDA: True 即成功！）
python -c "import torch, lerobot, mujoco, cv2; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

---

## 五、怎么跑起来？（4 条命令走完全流程）

激活虚拟环境 `.\il_env\Scripts\Activate.ps1` 后，依次运行：

```powershell
# 步骤 0（首次克隆后只需跑一次）：一键拉取 RM65-B、BrainCo Revo 2、Unitree L2 官方 3D 模型
python digital_twin\setup_assets.py

# 步骤 1（可选）：预览双 RM65 + 双 Revo 2 + 双 Astra Pro + Unitree L2 场景（按 [ / ] 切 4 路相机）
python digital_twin\build_dual_rm65_scene.py --view

# 步骤 2：在本地自动生成 50 条（2,250 帧）标准 LeRobot 仿真数据集（约 1.5 分钟）
python digital_twin\sim_il\generate_dataset.py --episodes 50

# 步骤 3：在 GPU 上训练 ACT_AlignCap 模型（开启 AMP 混合精度 + 4 线程读图，约 4~6 分钟）
lerobot-train `
  --dataset.repo_id=local/rm65_b_align_cap `
  --dataset.root=".\digital_twin\sim_il\datasets\rm65_b_align_cap" `
  --policy.type=act --policy.chunk_size=25 --policy.n_action_steps=8 `
  --policy.device=cuda --policy.use_amp=true `
  --policy.optimizer_lr=1e-4 --policy.optimizer_lr_backbone=2e-5 `
  --policy.push_to_hub=false `
  --output_dir=".\digital_twin\sim_il\outputs\act_align_cap" `
  --batch_size=16 --steps=1200 --save_freq=1200 --log_freq=200 `
  --num_workers=4 --wandb.enable=false

# 步骤 4：打开 MuJoCo 3D 窗口，观看训练好的 ACT 自主找随机水瓶盖并执行 3 轮 J6 棘轮拧盖！
python digital_twin\sim_il\eval_act_sim.py --view --episodes 5
```

> **常见小坑提醒**：
> - 若报错提示 `output_dir` 已存在，删除 `digital_twin\sim_il\outputs\act_align_cap` 文件夹后重跑步骤 3 即可；
> - 若显存不足（OOM），将 `--batch_size=16` 调小为 `--batch_size=8` 即可稳跑；
> - 若你的 CPU 核心较少导致 `--num_workers=4` 卡顿，可改为 `--num_workers=2`（**切勿设为 `0`**，否则单线程读图会拖慢 5 倍！）。
