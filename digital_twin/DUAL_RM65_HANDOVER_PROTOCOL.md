# 双 RM65-B + 双 BrainCo Revo 2 协作握手与共享相机通信协议（v1.0）

> **文档用途**：供 **`RM65-A`（持瓶侧，搭档 / 另一智能体）** 与 **`RM65-B`（拧盖侧，我方）** 双方开发者及 AI 智能体直接对齐接口、编写协同代码。  
> **更新日期**：2026-12-27  
> **核心原则**：**严格时间解耦（任意时刻只允许一条臂运动）+ TCP JSON Lines 零丢包握手 + 双向最高优先级急停（`ESTOP`）**。

---

## 一、物理分工与空间约定

| 角色 | 归属 | 硬件与传感器 | 底座参考坐标（世界系） | 职责 |
| :--- | :--- | :--- | :--- | :--- |
| **`RM65-A`（左臂 / 客户端）** | **搭档负责** | RM65-B + BrainCo Revo 2（无触觉左手）+ **1 路腕部相机** + 共用 1 号外置 Astra Pro | `(-0.60, 0.00, 0.00)` m | 找桌面水瓶 → 抓稳移入指定交接区 → **保持姿态完全锁死不归位（抗扭台钳）** → 发 `BOTTLE_READY` → 收到 `CAP_DONE` 后放瓶归位 |
| **`RM65-B`（右臂 / 服务端）** | **我方负责** | RM65-B + BrainCo Revo 2（无触觉右手，**无腕部相机**）+ **2 路外置 Astra Pro** + **Unitree 4D LiDAR L2** | `(+0.60, 0.00, 0.00)` m | 等待 `BOTTLE_READY` → L2 净空复检 → `ACT_AlignCap` 从瓶盖正上方切入 → 电流闭环 + J6 棘轮循环拧盖 → **完全退回竖直安全位** → 发 `CAP_DONE` |

### 交接区摆放硬要求（写给 `RM65-A` 的核心准备清单 — 已经官方 SDK IK 实测校验！）
1. **双臂间距与 `RM65-B` 垂直俯抓可达半径（极重要实测结论！）**：
   - 经官方 SDK `RM65AlgoSolver` 实测校验：`RM65-B` 末端法兰（`0.144 m`）+ Revo 2 掌心（`0.110 m`）垂直朝下（`-Z`）俯抓桌面瓶盖时，受连杆几何与 `J5 ±125°` 软限位约束，**`RM65-B` 垂直俯抓的舒适水平可达半径仅为距 `RM65-B` 底座 `0.245 ~ 0.355 m`**（超过 `0.38 m` 会 IK 无解或撞 `J5` 限位）！
   - **联调前必须与搭档现场核实**：
     - 若两台 RM65 底座实测相距 **`1.20 m`**，中点距两边各 `0.60 m`，`RM65-B` 无法在中点保持纯垂直 `-Z` 姿态；**强烈建议将双臂实机底座间距微调至 `0.85 ~ 0.95 m`**（此时 `RM65-A` 侧握水平伸展 `~0.55–0.60 m` 即可把水瓶送入距 `RM65-B` 底座 `0.28–0.35 m` 的纯垂直黄金交接区！）；
     - 若物理底座无法移动，则须提前标定 `RM65-A` 能送达的最靠右位置，并验证是否允许 `RM65-B` 以小倾角（如 `25°–35°`）斜抓。
2. **持瓶高度与防撞走廊**：
   - **瓶盖顶面高度建议控制在 `z ≈ 0.22 ~ 0.26 m`**（即贴近或轻放于桌面高度，**切勿举得过高**，否则 `RM65-B` 预抓下压时 `J5` 会顶到 `125°` 软限位！）；
   - 瓶身尽量保持竖直（倾角 `≤ ±5°`）；**手掌抓握在瓶身中下部，严禁手指遮挡瓶盖及瓶肩以上 `25 mm` 区域**，为 `RM65-B` 留出干净的正上方垂直进入走廊。
3. **抗扭锁死与硬件防滑**：
   - 给 `RM65-A` 的 Revo 2 拇/食/中指加装**薄硅胶防滑指套**，增大瓶身抗扭摩擦力；
   - 发送 `BOTTLE_READY` 前，`RM65-A` 必须确认机械臂已完全静止且灵巧手已可靠夹紧（能抵抗逆时针拧盖反作用力矩）；在收到 `CAP_DONE` 前 **严禁移动任何关节或松开手指**。
4. **软件与相机前置准备（发送 `BOTTLE_READY` 前逐项确认）**：
   - 读取此刻 `RM65-A` 真实 6 轴关节角写入 `rm65_a_joints_deg`（供我方实时生成静态防撞禁区与 Unitree L2 点云分割）；
   - 若同机共用 1 号外置 Astra Pro，必须先调用 `cap.release()` 释放相机再置 `cam_front_released: true`。

---

## 二、协同状态机与时序流程

```mermaid
sequenceDiagram
    participant A as RM65-A (持瓶侧/搭档)
    participant B as RM65-B (拧盖侧/我方)

    Note over A,B: 初始状态：双臂均在竖直零位 [0,0,0,0,0,0]，通信已建立
    A->>A: 1. 抓起水瓶移入指定交接区
    A->>A: 2. 确认停稳锁死，释放共用1号相机(同机模式)
    A->>B: BOTTLE_READY (附带 rm65_a_joints_deg 6轴角)
    B->>B: 3. 用 rm65_a_joints_deg 更新静态禁区 + Unitree L2 复检
    B-->>A: ACK (status="OK")

    Note over A: RM65-A 保持静止锁死当抗扭台钳，禁止移动！
    B->>B: 4. 双 Astra Pro + L2 引导 ACT_AlignCap 移至瓶盖正上方 2 cm
    B->>B: 5. Revo 2 限流闭合(位置滞后+电流判咬合) + J6 棘轮循环拧开
    B->>B: 6. 确认拧开，RM65-B 完全退回竖直安全位 [0,0,0,0,0,0]

    B->>A: CAP_DONE (success=true, rm65_b_retracted=true)
    A-->>B: ACK (status="OK")
    A->>A: 7. RM65-A 放瓶并退回竖直安全位
    A->>B: CYCLE_DONE (可选，通知准备下一轮)

    rect rgb(255, 235, 235)
        Note over A,B: 任意时刻若任一方触发碰撞预警/电流超限/人工急停：<br/>立即广播 ESTOP 并本地执行 set_arm_stop！
    end
```

---

## 三、网络通信协议规范（TCP + JSON Lines）

### 1. 连接参数
- **协议**：标准 **TCP**（可靠不丢包），字符集 **UTF-8**，帧格式 **JSON Lines**（每条消息为单行 JSON，末尾必须带 `\n`）。
- **服务端 / 客户端角色**：
  - **`RM65-B`（我方）作为 TCP Server**，默认监听 `0.0.0.0:9527`（端口可配）；
  - **`RM65-A`（搭档）作为 TCP Client**，连接 `<RM65_B_HOST>:9527`（同机运行填 `127.0.0.1`，双机局域网互联填我方电脑固定 IP，如 `192.168.31.100`）。

### 2. 全部 6 种标准消息定义

#### (1) `BOTTLE_READY`（`RM65-A → RM65-B`，核心触发消息）
`RM65-A` 持瓶到位且完全静止锁死后发送：
```json
{
  "event": "BOTTLE_READY",
  "seq": 1,
  "timestamp": 1735298000.123,
  "task_id": "trial_001",
  "bottle_locked": true,
  "cam_front_released": true,
  "rm65_a_joints_deg": [-35.2, 22.5, 68.4, 0.0, 45.1, 0.0],
  "rm65_a_pose_m_rad": [-0.05, 0.14, 0.16, 0.0, 1.57, 0.0]
}
```
- `seq`（int，必填）：递增消息序号，用于匹配 `ACK`。
- `bottle_locked`（bool，必填）：必须为 `true`，表示 `RM65-A` 已停止运动且灵巧手夹紧锁死。
- `cam_front_released`（bool，必填）：同机共用 1 号 Astra Pro 时，必须先 `cap.release()` 再置 `true`；若采用局域网 MJPEG 推流共享则固定填 `true`。
- **`rm65_a_joints_deg`**（float[6]，**强烈必填**）：此刻 `RM65-A` 真实 6 轴关节角（度）。我方用它做正运动学（FK），将 `RM65-A` 机身与持瓶手精确写入静态禁区，并辅助 Unitree L2 点云防撞分割！
- `rm65_a_pose_m_rad`（float[6]，可选）：此刻 `RM65-A` 末端位姿 `[x, y, z, rx, ry, rz]`（米、弧度）。

#### (2) `ACK`（双向回执，收到关键消息后 200 ms 内必回）
```json
{
  "event": "ACK",
  "ack_seq": 1,
  "ack_event": "BOTTLE_READY",
  "status": "OK",
  "message": "RM65-B accepted and starting alignment"
}
```
- 若 `RM65-B` 检测到故障、激光雷达净空检查异常或 `bottle_locked != true`，返回 `"status": "REJECTED"` 及 `"message"` 原因，不启动运动。

#### (3) `CAP_DONE`（`RM65-B → RM65-A`，放行信号）
`RM65-B` 完成拧盖（或安全中止）并**完全退回竖直安全位**后发送：
```json
{
  "event": "CAP_DONE",
  "seq": 2,
  "timestamp": 1735298028.456,
  "task_id": "trial_001",
  "success": true,
  "rm65_b_retracted": true,
  "rm65_b_joints_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "reason": "unscrewed_ok"
}
```
- **`rm65_b_retracted`**（bool，必填）：只有为 `true` 时，`RM65-A` 才允许移动或放瓶！
- `success`（bool，必填）：`true` 表示确认拧开；`false` 表示中途安全放弃（如打滑超次/扭矩超限，但 `RM65-B` 已安全撤回）。

#### (4) `CYCLE_DONE`（`RM65-A → RM65-B`，可选）
`RM65-A` 放下水瓶并退回安全位后发送，标志着本轮协作彻底结束：
```json
{
  "event": "CYCLE_DONE",
  "seq": 3,
  "timestamp": 1735298035.000,
  "task_id": "trial_001"
}
```

#### (5) `ESTOP`（**双向最高优先级！任意时刻可发**）
任一方检测到急停按键、碰撞预警、L2 闯入物、电机过流或通信异常时立刻发送：
```json
{
  "event": "ESTOP",
  "seq": 99,
  "timestamp": 1735298015.500,
  "sender": "RM65_A",
  "reason": "operator_keyboard_estop"
}
```
- **硬规定**：收到 `ESTOP` 后，必须在 **50 ms 内** 立即向本侧机械臂下发 `set_arm_stop` 停止运动，并锁定状态直至人工复位！

#### (6) `HEARTBEAT`（可选，每 1.0 s 一次）
```json
{
  "event": "HEARTBEAT",
  "sender": "RM65_A",
  "state": "HOLDING_LOCKED",
  "timestamp": 1735298010.000
}
```

---

## 四、共用 1 号外置 Orbbec Astra Pro 相机协同规范

两台外置 **Orbbec Astra Pro**（`640×480 @ 30 FPS MJPG`，纯 RGB、禁用双机深度、手动锁定曝光）的分配如下：
- **1 号相机（前斜高位俯视，共用）**：视野同时覆盖桌面水瓶区与中间交接区；支架固定后双方均不得挪动。
- **2 号相机（右侧平视交接区，专供 `RM65-B`）**：避开左侧静止的 `RM65-A`，专看瓶盖高度与抬升。

根据部署电脑数量二选一：
1. **同机运行（最简零开销）**：
   - Windows 禁止两个进程同时 `cv2.VideoCapture` 抢同一 USB 相机；
   - `RM65-A` 在发送 `BOTTLE_READY` **之前**必须调用 `cap.release()` 并置 `"cam_front_released": true`；收到 `CAP_DONE` 后才可重新打开 1 号相机。
2. **双机局域网运行（互不抢占）**：
   - 两台 Astra Pro 均插在 `RM65-B` 电脑的不同 USB 根端口；
   - `RM65-B` 电脑开启本地 MJPEG HTTP 服务（如 `http://<RM65_B_IP>:8088/cam_front`），`RM65-A` 电脑直接用 OpenCV 拉取该 URL 实时流，无需释放句柄。

---

## 五、异常与超时兜底策略

| 异常场景 | 强制安全动作 |
| :--- | :--- |
| 发送 `BOTTLE_READY` 后 2 秒未收到 `ACK` | 重发最多 3 次；仍无应答则提示通信失败，`RM65-A` 保持安全或由人工接管，**严禁假设对方已启动**。 |
| `RM65-B` 拧盖超过 60–90 秒未收到 `CAP_DONE` | `RM65-A` **禁止擅自松手摔瓶或盲目移臂**！原地保持锁死并报警提示人工检查，或发送 `ESTOP`。 |
| TCP 意外断开连接 | 双方立即停止新动作：`RM65-B` 立刻 `set_arm_stop`，`RM65-A` 保持原地不动等待人工处理。 |

---

## 六、搭档侧（`RM65-A`）零依赖 Python 对接示例

搭档（或对方智能体）可直接复制以下纯标准库代码（无需额外 `pip install`），即可与我方 `RM65-B` 服务端完成握手：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RM65-A（搭档持瓶侧）标准握手客户端示例（零外部依赖）"""

import json
import socket
import time
from typing import List, Optional, Tuple


class RM65AHandoverClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 9527, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self._rfile = None
        self._seq = 0

    def connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._rfile = self.sock.makefile("r", encoding="utf-8", newline="\n")

    def close(self):
        try:
            if self._rfile:
                self._rfile.close()
        finally:
            if self.sock:
                self.sock.close()
            self.sock = None
            self._rfile = None

    def _send(self, payload: dict):
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        self.sock.sendall(line.encode("utf-8"))

    def _recv_one(self, timeout_s: float) -> Optional[dict]:
        self.sock.settimeout(timeout_s)
        try:
            line = self._rfile.readline()
            if not line:
                raise ConnectionError("TCP 连接已被对端关闭")
            return json.loads(line.strip())
        except socket.timeout:
            return None

    def send_bottle_ready(
        self,
        rm65_a_joints_deg: List[float],
        task_id: str = "trial_001",
        cam_front_released: bool = True,
        rm65_a_pose_m_rad: Optional[List[float]] = None,
    ) -> Tuple[bool, str]:
        """确认 RM65-A 已停稳锁死（且同机时已释放共用1号相机）后调用。"""
        self._seq += 1
        msg = {
            "event": "BOTTLE_READY",
            "seq": self._seq,
            "timestamp": time.time(),
            "task_id": task_id,
            "bottle_locked": True,
            "cam_front_released": bool(cam_front_released),
            "rm65_a_joints_deg": [round(float(v), 3) for v in rm65_a_joints_deg[:6]],
        }
        if rm65_a_pose_m_rad is not None:
            msg["rm65_a_pose_m_rad"] = [round(float(v), 4) for v in rm65_a_pose_m_rad[:6]]

        for _ in range(3):
            self._send(msg)
            resp = self._recv_one(timeout_s=2.0)
            if resp and resp.get("event") == "ACK" and resp.get("ack_seq") == self._seq:
                ok = resp.get("status") == "OK"
                return ok, str(resp.get("message", ""))
            if resp and resp.get("event") == "ESTOP":
                return False, f"收到对端急停: {resp.get('reason')}"
        return False, "等待 RM65-B ACK 超时"

    def wait_cap_done(self, timeout_s: float = 90.0) -> Tuple[bool, dict]:
        """阻塞等待 RM65-B 拧盖完成并撤回安全位（期间 RM65-A 严禁移动）。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rem = min(1.0, max(0.1, deadline - time.monotonic()))
            msg = self._recv_one(timeout_s=rem)
            if not msg:
                continue
            ev = msg.get("event")
            if ev == "ESTOP":
                return False, msg
            if ev == "CAP_DONE":
                self._send({
                    "event": "ACK",
                    "ack_seq": msg.get("seq"),
                    "ack_event": "CAP_DONE",
                    "status": "OK",
                })
                safe_to_move = bool(msg.get("rm65_b_retracted", False))
                return safe_to_move and bool(msg.get("success", False)), msg
        return False, {"event": "TIMEOUT", "reason": "等待 CAP_DONE 超时，请保持锁死并人工检查"}

    def send_cycle_done(self, task_id: str = "trial_001"):
        self._seq += 1
        self._send({
            "event": "CYCLE_DONE",
            "seq": self._seq,
            "timestamp": time.time(),
            "task_id": task_id,
        })

    def send_estop(self, reason: str = "rm65_a_estop"):
        self._seq += 1
        self._send({
            "event": "ESTOP",
            "seq": self._seq,
            "timestamp": time.time(),
            "sender": "RM65_A",
            "reason": reason,
        })
```
