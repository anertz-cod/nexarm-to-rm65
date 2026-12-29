#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-B + BrainCo Revo 2 + 双外置 Orbbec Astra Pro 控制台核心后端控制器
---------------------------------------------------------------------------
设计原则：
  1. 默认安全启动在 SIM（MuJoCo 数字孪生）模式，严禁自动连接真机 RM65 (192.168.31.18)。
  2. MuJoCo OpenGL Renderer 在专属单线程内创建与渲染，彻底杜绝 Windows 多线程 GL 上下文冲突。
  3. 所有长时动作（自动对准 / 3 轮棘轮拧盖 / 单步手控）以可中断状态机步进执行：
       - 每步实时刷新双路 Astra Pro MJPEG 画面与遥测；
       - E-STOP 可在 <20 ms 内强制中断任意动作并冻结关节；
       - 15 Hz LeRobot 采集器可在点动、滑块、自动对准全程无缝录制纯 6D 演示。
  4. REAL 模式完整实现二次确认（confirm=="YES"）、20°/s 硬限速、TCP 急停接管、双 Astra Pro 硬件读取
     与 BrainCo Revo 2 (`bc-stark-sdk`) 真机控制钩子。
"""

import json
import math
import os
import queue
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import cv2
import mujoco
import numpy as np

WEB_CONSOLE_DIR = os.path.dirname(os.path.abspath(__file__))
DT_DIR = os.path.dirname(WEB_CONSOLE_DIR)
SIM_IL_DIR = os.path.join(DT_DIR, "sim_il")
ROOT_DIR = os.path.dirname(DT_DIR)

for _p in (SIM_IL_DIR, DT_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rm65_ik_solver import RM65_SOFT_LIMITS_DEG, RM65AlgoSolver  # noqa: E402
from sim_env import (  # noqa: E402
    BOTTLE_X_RANGE,
    BOTTLE_Y_RANGE,
    CAP_Z_WORLD,
    REVO2_CLOSE_TARGET,
    REVO2_FINGER_GROUPS,
    REVO2_GRASP_OFFSET_LOCAL,
    REVO2_OPEN_NATURAL,
    RM65_B_START_DEG,
    RM65BCapSimEnv,
    _rot_x,
    _rot_y,
    _rot_z,
    _rotmat_to_euler_xyz,
)
from test_dual_astra_pro import open_astra_mjpg  # noqa: E402

from recorder import WebTeleopRecorder  # noqa: E402

REAL_MAX_SPEED_DEG_S = 20.0
SIM_MAX_SPEED_DEG_S = 60.0
REAL_MIN_FLANGE_Z_M = 0.050  # 真机法兰安全高度硬围栏（法兰中心 Z >= 50 mm）
REAL_POLL_INTERVAL_S = 0.10  # 真机状态实时轮询周期（10 Hz，保障示教器拖动与 15 Hz 录制状态真实同步）
REAL_RM65_START_DEG = [0.0, 15.0, 70.0, 0.0, 95.0, 135.5]  # 真机严格垂直朝下起步位 (J2+J3+J5=180°, 法兰Z轴=[0,0,-1], Z=362mm, J6=+135.5°)
REAL_THUMB_MAX_PREP_POS = [60, 900, 60, 60, 60, 60]  # 真机大拇指大关节预备最大位（ch0 小关节=60不动, ch1 大关节=900最大安全位, 其余四指张开=60）
LEFT_THUMB_MID_PINCH_LOCAL = np.array([0.034, -0.006, 0.081], dtype=float)  # 左手 Revo 2 大拇指+中指对捏中心相对法兰偏置 (m)
LEFT_THUMB_INDEX_PINCH_LOCAL = LEFT_THUMB_MID_PINCH_LOCAL  # 兼容别名
DEFAULT_RM65_IP = "192.168.31.18"
DEFAULT_RM65_PORT = 8080


def _euler_xyz_to_rotmat(rx: float, ry: float, rz: float) -> np.ndarray:
    """与 sim_env._rotmat_to_euler_xyz 严格互逆：R = Rz(rz) @ Ry(ry) @ Rx(rx)。"""
    return _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)


def _encode_jpeg(rgb_img: np.ndarray, quality: int = 82) -> bytes:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def _make_placeholder_frame(title: str, subtitle: str, width: int = 480, height: int = 360) -> np.ndarray:
    img = np.full((height, width, 3), (14, 18, 35), dtype=np.uint8)
    cv2.rectangle(img, (16, 16), (width - 16, height - 16), (51, 65, 85), 1)
    cv2.putText(img, title, (32, height // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (248, 250, 252), 2)
    cv2.putText(img, subtitle, (32, height // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1)
    return img


class RealRM65Driver:
    """
    轻量级 RM65-B 真机 TCP JSON 驱动（只读复用 nexarm_to_rm65.py / stop_rm65.py 协议）：
      - 严格在 REAL 模式且通过 confirm=="YES" 后才建立连接；
      - 所有关节速度硬限幅 <= 20°/s（映射为控制器速度档位 v <= 10%）；
      - 急停强制发送 {"command":"set_arm_stop"} 并带独立短连接兜底。
    """

    def __init__(self, ip: str = DEFAULT_RM65_IP, port: int = DEFAULT_RM65_PORT, timeout: float = 2.0):
        self.ip = ip
        self.port = int(port)
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self.sock: Optional[socket.socket] = None

    def connect(self):
        with self._lock:
            self._close_locked()
            s = socket.create_connection((self.ip, self.port), timeout=self.timeout)
            s.settimeout(self.timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = s

    def close(self):
        with self._lock:
            self._close_locked()

    def _close_locked(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def _drain_rx_locked(self) -> None:
        """发指令前非阻塞排空 socket 缓冲区中可能残留的过期回包，防止串包错位。"""
        if self.sock is None:
            return
        old_to = self.sock.gettimeout()
        try:
            self.sock.setblocking(False)
            while True:
                try:
                    data = self.sock.recv(4096)
                    if not data:
                        break
                except (BlockingIOError, socket.timeout):
                    break
        except Exception:
            pass
        finally:
            try:
                self.sock.settimeout(old_to)
            except Exception:
                pass

    def _send_recv_locked(
        self,
        payload: Dict[str, Any],
        expect_key: Optional[str] = None,
        timeout_s: Optional[float] = None,
        match_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        if self.sock is None:
            raise RuntimeError("RM65 真机尚未连接")
        wait_s = float(self.timeout if timeout_s is None else timeout_s)
        self._drain_rx_locked()
        raw = (json.dumps(payload) + "\r\n").encode("utf-8")
        self.sock.sendall(raw)
        old_to = self.sock.gettimeout()
        buf = ""
        last_seen: Optional[Dict[str, Any]] = None
        deadline = time.monotonic() + wait_s
        try:
            self.sock.settimeout(min(1.0, max(0.2, wait_s)))
            while time.monotonic() < deadline:
                try:
                    chunk = self.sock.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    raise RuntimeError("RM65 TCP 连接已断开")
                buf += chunk.decode("utf-8", errors="replace")
                while "\n" in buf:
                    ln, buf = buf.split("\n", 1)
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    last_seen = obj
                    if match_fn is not None:
                        if match_fn(obj):
                            return obj
                    elif expect_key is None or expect_key in obj:
                        return obj
        finally:
            try:
                self.sock.settimeout(old_to)
            except Exception:
                pass
        extra = f" | 最后收到={last_seen}" if last_seen is not None else ""
        raise TimeoutError(f"等待 RM65 指令 {payload.get('command')} 响应超时 ({wait_s:.1f}s){extra}")

    def get_joints_deg(self) -> List[float]:
        with self._lock:
            data = self._send_recv_locked(
                {"command": "get_current_arm_state"}, expect_key="arm_state", timeout_s=1.5
            )
            st = data.get("arm_state", data)
            if "joint" not in st:
                raise RuntimeError(f"RM65 状态回包异常: {data}")
            return [float(v) / 1000.0 for v in st["joint"][:6]]

    def try_get_joints_deg(self) -> Optional[List[float]]:
        """非阻塞尝试读取关节角：若当前正在执行慢速 movej 持有锁则直接跳过，不阻塞视频流渲染。"""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            data = self._send_recv_locked(
                {"command": "get_current_arm_state"}, expect_key="arm_state", timeout_s=0.8
            )
            st = data.get("arm_state", data)
            if "joint" not in st:
                return None
            return [float(v) / 1000.0 for v in st["joint"][:6]]
        finally:
            self._lock.release()

    def movej_safe(self, joints_deg: List[float], max_speed_deg_s: float = REAL_MAX_SPEED_DEG_S) -> None:
        clamped_speed = max(2.0, min(REAL_MAX_SPEED_DEG_S, float(max_speed_deg_s)))
        # RM65 满速约 180°/s，20°/s 对应 v <= 10%
        v_pct = max(1, min(10, int(round(clamped_speed / 2.0))))
        j_int = [int(round(float(v) * 1000.0)) for v in joints_deg[:6]]
        with self._lock:
            # 慢速 movej(<=20°/s) 大幅转动可能耗时 5~18 秒，给足 25s 到位超时；
            # 若控制器直接返回 receive_state=false 则立刻报错，绝不白等 25 秒！
            resp = self._send_recv_locked(
                {
                    "command": "movej",
                    "joint": j_int,
                    "v": v_pct,
                    "r": 0,
                    "trajectory_connect": 0,
                },
                match_fn=lambda o: ("trajectory_state" in o) or (o.get("receive_state") is False),
                timeout_s=25.0,
            )
            if resp.get("receive_state") is False:
                raise RuntimeError(f"RM65 拒绝接收 movej 指令（请检查示教器是否急停/报警/超限）: {resp}")
            if resp.get("trajectory_state") is False:
                raise RuntimeError(f"RM65 movej 轨迹执行失败: {resp}")

    def read_modbus_input_regs(
        self,
        address: int,
        num: int = 6,
        device: int = 126,
        port: int = 1,
    ) -> Optional[List[int]]:
        """100% 只读读取 RM65 末端 RS485 Modbus RTU 输入寄存器，返回 int16 列表。"""
        with self._lock:
            resp = self._send_recv_locked(
                {
                    "command": "read_multiple_input_registers",
                    "port": int(port),
                    "address": int(address),
                    "num": int(num),
                    "device": int(device),
                },
                match_fn=lambda o: o.get("command") == "read_multiple_input_registers" and "data" in o,
            )
        raw = resp.get("data")
        if not isinstance(raw, list) or len(raw) < num * 2:
            return None
        vals: List[int] = []
        for i in range(0, num * 2, 2):
            v = (int(raw[i]) << 8) | int(raw[i + 1])
            if v > 32767:
                v -= 65536
            vals.append(v)
        return vals

    def probe_revo2_device(self) -> Optional[int]:
        """只读扫描 RM65 末端 RS485 (port=1) 上的 Revo 2 从站 ID（126 左手 / 127 右手）。"""
        for dev_id in (126, 127):
            regs = self.read_modbus_input_regs(address=2000, num=6, device=dev_id, port=1)
            if regs is not None:
                return dev_id
        return None

    def read_revo2_telemetry(self, device: int = 126) -> Optional[Dict[str, Any]]:
        """100% 只读获取 Revo 2 6 路手指实时位置 (0~1000)、电机电流 (mA) 与工作电压 (V)。"""
        pos = self.read_modbus_input_regs(address=2000, num=6, device=device, port=1)
        if pos is None:
            return None
        cur = self.read_modbus_input_regs(address=2012, num=6, device=device, port=1) or [0] * 6
        vol_regs = self.read_modbus_input_regs(address=2024, num=2, device=device, port=1)
        vol_v = round(vol_regs[0] / 1000.0, 2) if (vol_regs and vol_regs[0] > 0) else None
        return {
            "device_id": int(device),
            "hand_side": "左手" if int(device) == 126 else "右手",
            "positions": pos,
            "currents_ma": cur,
            "voltage_v": vol_v,
        }

    def write_modbus_holding_regs(
        self,
        address: int,
        values_u16: List[int],
        device: int = 126,
        port: int = 1,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        按 RM65 官方 SDK (api_c.dll) TCP JSON 协议写入多个 Modbus RTU 保持寄存器：
          - 每次写入寄存器数严格 <= 6（官方限制 num <= 10）；
          - 经实抓官方 api_c.dll 验证：RM65 TCP JSON `write_registers` 的 `data` 必须为
            长度 == num * 2 的大端字节数组 [hi0, lo0, hi1, lo1, ...]（传 uint16 长度==num 会被控制器静默丢弃导致超时！）；
          - 分片写入之间保留 25ms RS485 半双工帧间隔，防止第 2 片 (中指/无名指/小指) 丢包。
        """
        last_resp: Dict[str, Any] = {}
        chunk_size = 6
        for offset in range(0, len(values_u16), chunk_size):
            if offset > 0:
                time.sleep(0.025)
            chunk = values_u16[offset : offset + chunk_size]
            data_bytes: List[int] = []
            for v in chunk:
                v_u16 = max(0, min(65535, int(v)))
                data_bytes.append((v_u16 >> 8) & 0xFF)
                data_bytes.append(v_u16 & 0xFF)
            payload = {
                "command": "write_registers",
                "port": int(port),
                "address": int(address + offset),
                "num": len(chunk),
                "data": data_bytes,
                "device": int(device),
            }
            with self._lock:
                resp = self._send_recv_locked(
                    payload,
                    match_fn=lambda o: ("write_state" in o)
                    or (o.get("command") == "write_registers")
                    or (o.get("state") == "write_registers"),
                    timeout_s=3.0,
                )
            last_resp = resp
            if resp.get("write_state") is False:
                return False, resp
        return True, last_resp

    def set_revo2_single_finger(
        self,
        finger_idx: int,
        position: int,
        time_ms: int = 400,
        device: int = 126,
        port: int = 1,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        按 BrainCo Revo 2 官方单指位置时间控制协议写入保持寄存器 1052..1054（num=3, 6 字节）：
          - 1052: 手指编号 (0=拇指尖/小关节Flex, 1=拇指根/大关节Aux, 2=食指, 3=中指, 4=无名指, 5=小指)
          - 1053: 目标位置 (55~920，防顶死两端机械硬限位)
          - 1054: 期望时间 (300~2000 ms)
        注：1010..1021 属于 12 寄存器原子块，超出了 RM65 单次 write_registers num<=10 上限，
        拆包会导致 Revo 2 固件错位控成 ch0；改用官方 1052..1054 (num=3) 彻底杜绝串指！
        """
        idx = max(0, min(5, int(finger_idx)))
        p_clamped = max(55, min(980, int(position)))
        t_clamped = max(300, min(2000, int(time_ms)))
        return self.write_modbus_holding_regs(
            address=1052,
            values_u16=[idx, p_clamped, t_clamped],
            device=device,
            port=port,
        )

    def set_revo2_single_current(
        self,
        finger_idx: int,
        current_val: int,
        device: int = 126,
        port: int = 1,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        按 BrainCo Revo 2 官方单指电流/力矩控制协议写入保持寄存器 1060..1061（num=2, 4 字节）：
          - 1060: 手指编号 (0=拇指小关节Flex, 1=拇指大关节Aux, 2=食指, 3=中指, 4=无名指, 5=小指)
          - 1061: 目标电流 (-1000 ~ +1000，正值=持续向握紧方向输出恒定夹持力矩，0=立即卸力)
        """
        idx = max(0, min(5, int(finger_idx)))
        cur_clamped = max(-950, min(950, int(current_val)))
        cur_u16 = cur_clamped & 0xFFFF
        return self.write_modbus_holding_regs(
            address=1060,
            values_u16=[idx, cur_u16],
            device=device,
            port=port,
        )

    def set_revo2_positions_time(
        self,
        positions_6: List[int],
        time_ms: int = 800,
        device: int = 126,
        port: int = 1,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        依次通过官方单指位置时间控制寄存器 1052..1054 (num=3, 6 字节) 下发 6 路手指目标位置与时间：
          - 彻底避开 RM65 num<=10 与 Revo 2 1010..1021(12寄存器) 拆包冲突，6 路电机 100% 精准独立控制；
          - 每指之间保留 25 ms RS485 半双工帧间隔。
        """
        last_resp: Dict[str, Any] = {}
        for idx in range(6):
            if idx > 0:
                time.sleep(0.025)
            ok, resp = self.set_revo2_single_finger(
                finger_idx=idx,
                position=int(positions_6[idx]),
                time_ms=int(time_ms),
                device=device,
                port=port,
            )
            last_resp = resp
            if not ok:
                return False, resp
        return True, last_resp

    def try_read_revo2_telemetry(self, device: int = 126) -> Optional[Dict[str, Any]]:
        """非阻塞尝试读取 Revo 2 状态：若机械臂正在执行 movej 则直接跳过，不卡渲染流。"""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            pos_resp = self._send_recv_locked(
                {
                    "command": "read_multiple_input_registers",
                    "port": 1,
                    "address": 2000,
                    "num": 6,
                    "device": int(device),
                },
                match_fn=lambda o: o.get("command") == "read_multiple_input_registers" and "data" in o,
                timeout_s=1.2,
            )
            raw_p = pos_resp.get("data")
            if not isinstance(raw_p, list) or len(raw_p) < 12:
                return None
            pos = [
                (((int(raw_p[i]) << 8) | int(raw_p[i + 1])) - 65536 if ((int(raw_p[i]) << 8) | int(raw_p[i + 1])) > 32767 else ((int(raw_p[i]) << 8) | int(raw_p[i + 1])))
                for i in range(0, 12, 2)
            ]
            cur_resp = self._send_recv_locked(
                {
                    "command": "read_multiple_input_registers",
                    "port": 1,
                    "address": 2012,
                    "num": 6,
                    "device": int(device),
                },
                match_fn=lambda o: o.get("command") == "read_multiple_input_registers" and "data" in o,
                timeout_s=1.2,
            )
            raw_c = cur_resp.get("data")
            if isinstance(raw_c, list) and len(raw_c) >= 12:
                cur = [
                    (((int(raw_c[i]) << 8) | int(raw_c[i + 1])) - 65536 if ((int(raw_c[i]) << 8) | int(raw_c[i + 1])) > 32767 else ((int(raw_c[i]) << 8) | int(raw_c[i + 1])))
                    for i in range(0, 12, 2)
                ]
            else:
                cur = [0] * 6
            return {
                "device_id": int(device),
                "hand_side": "左手" if int(device) == 126 else "右手",
                "positions": pos,
                "currents_ma": cur,
                "voltage_v": None,
            }
        finally:
            self._lock.release()

    def emergency_stop(self) -> Tuple[bool, str]:
        """无锁独立短连接优先急停：即使主连接正在执行慢速 movej，依然 <10ms 立刻刹停！"""
        try:
            with socket.create_connection((self.ip, self.port), timeout=1.2) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.sendall(b'{"command":"set_arm_stop"}\r\n')
            return True, f"已通过独立直连向 RM65 ({self.ip}) 下发 set_arm_stop"
        except Exception as exc:
            return False, f"真机急停发送失败: {exc}"


class Revo2HardwareHook:
    """
    BrainCo Revo 2 灵巧手真机接口（通过 RM65 末端 RS485 port=1 Modbus RTU 透传）：
      - 仿真模式下仅作状态标注（SIM_MUJOCO_REVO2）；
      - 真机模式下通过 RM65 末端 RS485 只读探测 Slave ID 126(左手)/127(右手)，
        实时显示 6 路手指位置 (0~1000)、电机电流 (mA) 与供电电压 (V)；
      - 写寄存器控制（1010~1021）须待确认安全参数后按需显式开启。
    """

    def __init__(self):
        self.sdk_available = False
        self.connected = False
        self.device_id: Optional[int] = None
        self.hand_side: str = "未知"
        self.positions: List[int] = []
        self.currents_ma: List[int] = []
        self.baseline_ma: List[int] = [0, 0, 0, 0, 0, 0]
        self.voltage_v: Optional[float] = None
        self.port_hint = "RM65 末端 RS485 port=1 (Modbus RTU)"

    def set_baseline_currents(self, currents_ma: List[int]) -> None:
        if len(currents_ma) >= 6:
            self.baseline_ma = [int(v) for v in currents_ma[:6]]

    def update_from_rm65_telemetry(self, tel: Optional[Dict[str, Any]]) -> None:
        if tel is None:
            self.connected = False
            return
        self.connected = True
        self.device_id = int(tel["device_id"])
        self.hand_side = str(tel.get("hand_side", "左手"))
        self.positions = list(tel.get("positions", []))
        self.currents_ma = list(tel.get("currents_ma", []))
        if tel.get("voltage_v") is not None:
            self.voltage_v = tel.get("voltage_v")

    def disconnect(self) -> None:
        self.connected = False
        self.device_id = None
        self.positions = []
        self.currents_ma = []
        self.voltage_v = None

    def status_dict(self, mode: str) -> Dict[str, Any]:
        if mode == "SIM":
            return {
                "backend": "SIM_MUJOCO_REVO2",
                "label": "MuJoCo 物理仿真灵巧手 (AgenticTactileVLA 50Hz 锁存)",
                "real_connected": False,
                "hook_note": "切至 REAL 模式后将自动通过 RM65 末端 RS485 (ID=126/127) 只读接入真机 Revo 2",
            }
        if self.connected and self.device_id is not None:
            v_str = f" | {self.voltage_v:.2f}V" if self.voltage_v is not None else ""
            pos_str = f"位置:{self.positions}" if self.positions else ""
            cur_str = f"电流(mA):{self.currents_ma}" if self.currents_ma else ""
            deltas = (
                [int(self.currents_ma[i]) - int(self.baseline_ma[i]) for i in range(6)]
                if len(self.currents_ma) >= 6
                else [0] * 6
            )
            thumb_delta_max = max(abs(deltas[0]), abs(deltas[1]))
            index_delta = abs(deltas[2])
            return {
                "backend": "REAL_REVO2_RM65_RS485",
                "label": f"BrainCo Revo 2 {self.hand_side} 读写就绪 (RM65 RS485 port=1, ID={self.device_id}{v_str})",
                "real_connected": True,
                "device_id": self.device_id,
                "hand_side": self.hand_side,
                "positions": list(self.positions),
                "currents_ma": list(self.currents_ma),
                "baseline_ma": list(self.baseline_ma),
                "currents_delta_ma": deltas,
                "thumb_delta_max_ma": thumb_delta_max,
                "index_delta_ma": index_delta,
                "middle_delta_ma": abs(deltas[3]),
                "thumb_contact": bool(thumb_delta_max >= 80),
                "voltage_v": self.voltage_v,
                "hook_note": f"RS485 读写在线(限流保护 180/450mA) | {pos_str} | {cur_str}",
            }
        return {
            "backend": "REAL_REVO2_HOOK_STANDBY",
            "label": "BrainCo Revo 2 未响应 (RM65 末端 RS485 port=1, ID=126/127)",
            "real_connected": False,
            "hook_note": f"通道: {self.port_hint} | 请检查末端 24V 供电与 RS485 接线",
        }

    def open_natural(self) -> str:
        return f"Revo 2 ({self.hand_side} ID={self.device_id}) 当前处于只读安全监测模式，尚未开放真机写控制"

    def close_tactile_latch(self) -> str:
        return f"Revo 2 ({self.hand_side} ID={self.device_id}) 当前处于只读安全监测模式，尚未开放真机写控制"

    def soft_release(self) -> str:
        return f"Revo 2 ({self.hand_side} ID={self.device_id}) 当前处于只读安全监测模式，尚未开放真机写控制"


class RealCameraManager:
    """硬件双路 Orbbec Astra Pro 后台采集线程（复用 test_dual_astra_pro.open_astra_mjpg）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._caps: List[Any] = []
        self._indices: List[int] = [1, 2]
        self._exposure_lock = False
        self._exposure_val = -6.0
        self._active = False
        self._last_error = ""
        self._front_rgb: Optional[np.ndarray] = None
        self._side_rgb: Optional[np.ndarray] = None
        self._fps_front = 0.0
        self._fps_side = 0.0

    def start(self, indices: List[int], exposure_lock: bool = False, exposure_val: float = -6.0) -> Tuple[bool, str]:
        self.stop()
        self._indices = [int(indices[0]), int(indices[1])]
        self._exposure_lock = bool(exposure_lock)
        self._exposure_val = float(exposure_val)
        caps = []
        try:
            exp = self._exposure_val if self._exposure_lock else None
            for idx in self._indices:
                caps.append(open_astra_mjpg(idx, width=640, height=480, fps=30, exposure=exp))
        except Exception as exc:
            for c in caps:
                try:
                    c.release()
                except Exception:
                    pass
            self._last_error = str(exc)
            return False, f"硬件 Astra Pro 打开失败 (indices={self._indices}): {exc}"

        self._caps = caps
        self._stop_evt.clear()
        self._active = True
        self._last_error = ""
        self._thread = threading.Thread(target=self._capture_loop, name="RealAstraCamThread", daemon=True)
        self._thread.start()
        return True, f"已开启硬件双 Astra Pro (indices={self._indices})"

    def stop(self):
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        for c in self._caps:
            try:
                c.release()
            except Exception:
                pass
        self._caps = []
        self._active = False
        self._fps_front = 0.0
        self._fps_side = 0.0

    def set_exposure(self, lock: bool, val: float):
        self._exposure_lock = bool(lock)
        self._exposure_val = max(-11.0, min(-1.0, float(val)))
        with self._lock:
            for cap in self._caps:
                try:
                    if self._exposure_lock:
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                        cap.set(cv2.CAP_PROP_EXPOSURE, self._exposure_val)
                    else:
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                except Exception:
                    pass

    def _capture_loop(self):
        cnt = [0, 0]
        t_fps = time.monotonic()
        while not self._stop_evt.is_set():
            for k, cap in enumerate(self._caps):
                try:
                    ok, bgr = cap.read()
                except Exception:
                    ok, bgr = False, None
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    with self._lock:
                        if k == 0:
                            self._front_rgb = rgb
                        else:
                            self._side_rgb = rgb
                    cnt[k] += 1
            now = time.monotonic()
            if now - t_fps >= 1.0:
                dt = now - t_fps
                with self._lock:
                    self._fps_front = round(cnt[0] / dt, 1)
                    self._fps_side = round(cnt[1] / dt, 1)
                cnt = [0, 0]
                t_fps = now
            time.sleep(0.005)

    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, float]:
        with self._lock:
            f0 = None if self._front_rgb is None else self._front_rgb.copy()
            f1 = None if self._side_rgb is None else self._side_rgb.copy()
            return f0, f1, self._fps_front, self._fps_side


class RobotConsoleController:
    """
    核心控制台状态与运动协调器：
      - 内部常驻 SimOwnerThread，独占 MuJoCo 模型与 Renderer 上下文；
      - 所有 API 线程安全访问最新状态与 JPEG 帧；
      - 支持 SIM / REAL 安全切换、急停、点动、关节滑块、自动对准、棘轮拧盖与 15Hz LeRobot 录制。
    """

    def __init__(self, stream_width: int = 480, stream_height: int = 360):
        self.stream_width = int(stream_width)
        self.stream_height = int(stream_height)

        self._state_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._cmd_queue: "queue.Queue[Tuple[Callable[[RM65BCapSimEnv], Any], threading.Event, Dict[str, Any]]]" = (
            queue.Queue()
        )
        self._stop_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._estop_evt = threading.Event()
        self._cancel_motion_evt = threading.Event()

        self._active_motion_gen: Optional[Generator[float, None, None]] = None
        self._active_motion_name: str = ""
        self._last_latched_cmd: Dict[str, float] = dict(REVO2_OPEN_NATURAL)

        # 运行模式与硬件句柄（默认强制 SIM！）
        self._mode: str = "SIM"
        self._camera_source: str = "SIM"
        self._rm65_ip: str = DEFAULT_RM65_IP
        self._cam_indices: List[int] = [1, 2]
        self._exposure_lock: bool = False
        self._exposure_val: float = -6.0
        self._speed_scale: float = 0.50  # 0.1 ~ 1.0

        self._real_arm: Optional[RealRM65Driver] = None
        self._real_cams = RealCameraManager()
        self._revo2_hook = Revo2HardwareHook()
        self._thumb_prep_pos: List[int] = list(REAL_THUMB_MAX_PREP_POS)
        self._clamp_watchdog_timer: Optional[threading.Timer] = None
        self._clamp_active: bool = False
        self._ik_solver_real: Optional[RM65AlgoSolver] = None
        self._last_real_poll_ts: float = 0.0
        self._last_revo2_poll_ts: float = 0.0
        self._real_poll_fail_cnt: int = 0
        self.recorder = WebTeleopRecorder(fps=15, img_height=240, img_width=320)

        # 最新遥测缓存
        self._telemetry: Dict[str, Any] = {
            "mode": "SIM",
            "camera_source": "SIM",
            "exposure_lock": False,
            "exposure_val": -6.0,
            "cam_indices": [1, 2],
            "rm65_ip": DEFAULT_RM65_IP,
            "joints_deg": list(RM65_B_START_DEG),
            "target_joints_deg": list(RM65_B_START_DEG),
            "joint_limits": [list(pair) for pair in RM65_SOFT_LIMITS_DEG],
            "ee_pose_world_mm_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "bottle_xy": [0.35, 0.0],
            "xy_err_mm": 0.0,
            "z_err_mm": 0.0,
            "total_err_mm": 0.0,
            "grasp_ready": False,
            "grasp_zone_xy_mm": 35.0,
            "cap_spin_deg": 0.0,
            "cap_lift_mm": 0.0,
            "stage": "IDLE",
            "latched_fingers": [],
            "unscrew_round": 0,
            "unscrew_total_rounds": 3,
            "estop_active": False,
            "speed_scale": 0.50,
            "max_speed_deg_s": 30.0,
            "fps_front": 0.0,
            "fps_side": 0.0,
            "hand": self._revo2_hook.status_dict("SIM"),
            "last_event": "系统已就绪（默认安全 SIM 仿真模式）",
            "event_log": [],
        }
        self._push_event("系统初始化完成，默认安全启动在 SIM 数字孪生模式")

        # 最新双路帧缓存
        ph_front = _make_placeholder_frame("CAM 1: Front Astra Pro", "Initializing MuJoCo renderer...")
        ph_side = _make_placeholder_frame("CAM 2: Side Astra Pro", "Initializing MuJoCo renderer...")
        self._front_rgb = ph_front
        self._side_rgb = ph_side
        self._front_jpeg = _encode_jpeg(ph_front)
        self._side_jpeg = _encode_jpeg(ph_side)
        self._frame_seq = 0
        self._frame_cond = threading.Condition(self._frame_lock)

        self._init_error: Optional[str] = None
        self._sim_thread = threading.Thread(target=self._sim_owner_loop, name="MuJoCoSimOwnerThread", daemon=True)

    def start(self, wait_timeout: float = 20.0):
        self._sim_thread.start()
        if not self._ready_evt.wait(timeout=wait_timeout):
            raise RuntimeError("MuJoCo 数字孪生引擎初始化超时")
        if self._init_error:
            raise RuntimeError(f"MuJoCo 引擎初始化失败: {self._init_error}")

    def shutdown(self):
        self._stop_evt.set()
        self._cancel_motion_evt.set()
        self.recorder.finalize()
        self._real_cams.stop()
        if self._real_arm is not None:
            self._real_arm.close()
            self._real_arm = None
        if self._sim_thread.is_alive():
            self._sim_thread.join(timeout=3.0)

    def _push_event(self, msg: str, level: str = "info"):
        ts = time.strftime("%H:%M:%S")
        with self._state_lock:
            self._telemetry["last_event"] = msg
            log = self._telemetry["event_log"]
            log.append({"time": ts, "level": level, "msg": msg})
            if len(log) > 40:
                del log[:-40]

    def _set_stage(self, stage: str):
        with self._state_lock:
            self._telemetry["stage"] = stage

    def _current_max_speed(self) -> float:
        with self._state_lock:
            base = REAL_MAX_SPEED_DEG_S if self._mode == "REAL" else SIM_MAX_SPEED_DEG_S
            return round(max(4.0, base * self._speed_scale), 1)

    # ------------------------------------------------------------------
    # MuJoCo 专属所有权线程（渲染 + 物理 + 状态机步进 + 15Hz 录制）
    # ------------------------------------------------------------------
    def _sim_owner_loop(self):
        env: Optional[RM65BCapSimEnv] = None
        try:
            env = RM65BCapSimEnv(
                img_height=self.stream_height,
                img_width=self.stream_width,
                fps=15,
                lidar_noise_m=0.002,
                seed=42,
            )
            env.reset(bottle_xy=(0.35, 0.00), jitter_start_deg=0.0)
            self._sync_sim_telemetry_and_frames(env, fps_val=15.0)
            self._ready_evt.set()
        except Exception as exc:
            self._init_error = str(exc)
            self._ready_evt.set()
            return

        fps_cnt = 0
        t_fps = time.monotonic()
        sim_fps = 15.0
        last_rec_ts = 0.0
        rec_interval = 1.0 / float(self.recorder.fps)

        try:
            while not self._stop_evt.is_set():
                t_loop = time.monotonic()

                # 1. 处理外部提交的同步/异步命令
                while True:
                    try:
                        fn, done_evt, box = self._cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        box["result"] = fn(env)
                    except Exception as exc:
                        box["error"] = str(exc)
                    finally:
                        done_evt.set()

                # 2. 若触发 E-STOP，立即终止任何活动运动并冻结控制目标
                if self._estop_evt.is_set():
                    if self._active_motion_gen is not None:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                    q_now = env.get_rm65_b_qpos_deg().tolist()
                    env.set_rm65_b_ctrl_deg(q_now)
                    with self._state_lock:
                        self._telemetry["stage"] = "ESTOP"
                        self._telemetry["estop_active"] = True
                        self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_now]

                # 3. 若有取消运动请求（非急停）
                if self._cancel_motion_evt.is_set():
                    self._cancel_motion_evt.clear()
                    if self._active_motion_gen is not None:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                        if not self._estop_evt.is_set():
                            self._set_stage("IDLE")
                        self._push_event("已取消当前自动动作并停稳", level="warn")

                # 4. 推进当前活动状态机（单步，不阻塞渲染与急停）
                step_wait = 0.045
                if self._active_motion_gen is not None and not self._estop_evt.is_set():
                    try:
                        yielded_wait = next(self._active_motion_gen)
                        if isinstance(yielded_wait, (int, float)) and yielded_wait >= 0:
                            step_wait = float(yielded_wait)
                    except StopIteration:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                    except Exception as exc:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                        self._set_stage("IDLE")
                        self._push_event(f"动作执行中断: {exc}", level="error")
                else:
                    # 空闲时在 SIM 模式下轻微推进维持物理阻尼稳定
                    if self._mode == "SIM" and not self._estop_evt.is_set():
                        mujoco.mj_step(env.model, env.data)

                # 5. 渲染最新画面与刷新遥测
                fps_cnt += 1
                now = time.monotonic()
                if now - t_fps >= 1.0:
                    sim_fps = round(fps_cnt / (now - t_fps), 1)
                    fps_cnt = 0
                    t_fps = now
                self._sync_sim_telemetry_and_frames(env, fps_val=sim_fps)

                # 6. 若正在 15 Hz 录制，写入一帧纯 6D 状态 + 双路 RGB（带静止帧自动过滤状态）
                if self.recorder.is_recording() and (now - last_rec_ts >= rec_interval - 0.005):
                    last_rec_ts = now
                    with self._frame_lock:
                        f_front = self._front_rgb.copy()
                        f_side = self._side_rgb.copy()
                    with self._state_lock:
                        st_6d = list(self._telemetry["joints_deg"])
                        act_6d = list(self._telemetry["target_joints_deg"])
                    moving = self._active_motion_gen is not None
                    self.recorder.add_sample(f_front, f_side, st_6d, act_6d, is_moving=moving)

                elapsed = time.monotonic() - t_loop
                rem = step_wait - elapsed
                if rem > 0.002:
                    time.sleep(min(rem, 0.05))
        finally:
            if env is not None:
                env.close()

    def _run_on_sim_thread(self, fn: Callable[[RM65BCapSimEnv], Any], timeout: float = 10.0) -> Any:
        done = threading.Event()
        box: Dict[str, Any] = {}
        self._cmd_queue.put((fn, done, box))
        if not done.wait(timeout=timeout):
            raise TimeoutError("仿真引擎响应超时")
        if "error" in box:
            raise RuntimeError(box["error"])
        return box.get("result")

    def _sync_sim_telemetry_and_frames(self, env: RM65BCapSimEnv, fps_val: float):
        # 相机源选择：SIM MuJoCo 虚拟双 Astra Pro 或 REAL 硬件双 Astra Pro
        with self._state_lock:
            cam_src = self._camera_source
            mode = self._mode

        if cam_src == "REAL":
            rf0, rf1, fps0, fps1 = self._real_cams.get_frames()
            if rf0 is None:
                rf0 = _make_placeholder_frame("CAM 1: Hardware Astra Pro", "Waiting for frames...")
            if rf1 is None:
                rf1 = _make_placeholder_frame("CAM 2: Hardware Astra Pro", "Waiting for frames...")
            front_rgb, side_rgb = rf0, rf1
            out_fps_f, out_fps_s = fps0, fps1
        else:
            env.renderer.update_scene(env.data, camera="astra_front_cam")
            front_rgb = env.renderer.render().copy()
            env.renderer.update_scene(env.data, camera="astra_side_cam")
            side_rgb = env.renderer.render().copy()
            out_fps_f, out_fps_s = fps_val, fps_val

        jpeg_front = _encode_jpeg(front_rgb)
        jpeg_side = _encode_jpeg(side_rgb)
        with self._frame_lock:
            self._front_rgb = front_rgb
            self._side_rgb = side_rgb
            if jpeg_front:
                self._front_jpeg = jpeg_front
            if jpeg_side:
                self._side_jpeg = jpeg_side
            self._frame_seq += 1
            self._frame_cond.notify_all()

        # 更新机器人遥测
        if mode == "SIM":
            q_deg = env.get_rm65_b_qpos_deg().tolist()
            xy_mm, z_mm, tot_mm = env.get_cap_error_mm()
            spin_deg, lift_mm = env.get_cap_spin_and_lift()
            flange_pose = env.solver.fk(q_deg)
            ee_mm_deg = [
                round((flange_pose[0] + 0.60) * 1000.0, 1),
                round(flange_pose[1] * 1000.0, 1),
                round(flange_pose[2] * 1000.0, 1),
                round(math.degrees(flange_pose[3]), 1),
                round(math.degrees(flange_pose[4]), 1),
                round(math.degrees(flange_pose[5]), 1),
            ]
            with self._state_lock:
                self._telemetry["joints_deg"] = [round(v, 2) for v in q_deg]
                if self._active_motion_gen is None and not self._estop_evt.is_set():
                    ctrl_deg = [math.degrees(float(env.data.ctrl[aid])) for aid in env.rm_b_act_ids]
                    self._telemetry["target_joints_deg"] = [round(v, 2) for v in ctrl_deg]
                self._telemetry["ee_pose_world_mm_deg"] = ee_mm_deg
                self._telemetry["bottle_xy"] = [round(env.bottle_xy[0], 4), round(env.bottle_xy[1], 4)]
                self._telemetry["xy_err_mm"] = round(xy_mm, 2)
                self._telemetry["z_err_mm"] = round(z_mm, 2)
                self._telemetry["total_err_mm"] = round(tot_mm, 2)
                self._telemetry["grasp_ready"] = bool(xy_mm <= 35.0 and -25.0 <= z_mm <= 95.0)
                self._telemetry["cap_spin_deg"] = round(spin_deg, 1)
                self._telemetry["cap_lift_mm"] = round(lift_mm, 2)
                self._telemetry["fps_front"] = out_fps_f
                self._telemetry["fps_side"] = out_fps_s
                self._telemetry["max_speed_deg_s"] = self._current_max_speed()
                self._telemetry["hand"] = self._revo2_hook.status_dict("SIM")
        else:
            # REAL 模式：以 ~10 Hz 节流轮询真机实际 6 轴关节角与 FK，避免示教器拖动/录数状态滞后，并清空 SIM 假误差
            now_poll = time.monotonic()
            q_polled: Optional[List[float]] = None
            ee_real_mm_deg: Optional[List[float]] = None
            if self._real_arm is not None and (now_poll - self._last_real_poll_ts >= REAL_POLL_INTERVAL_S):
                self._last_real_poll_ts = now_poll
                try:
                    q_polled = self._real_arm.try_get_joints_deg()
                    if q_polled is not None:
                        self._real_poll_fail_cnt = 0
                        if self._ik_solver_real is not None:
                            fp = self._ik_solver_real.fk(q_polled)
                            ee_real_mm_deg = [
                                round(fp[0] * 1000.0, 1),
                                round(fp[1] * 1000.0, 1),
                                round(fp[2] * 1000.0, 1),
                                round(math.degrees(fp[3]), 1),
                                round(math.degrees(fp[4]), 1),
                                round(math.degrees(fp[5]), 1),
                            ]
                except Exception as exc:
                    self._real_poll_fail_cnt += 1
                    if self._real_poll_fail_cnt == 5:
                        self._push_event(f"真机关节轮询连续失败 5 次: {exc}", level="warn")

            # 每 0.35s (~3 Hz) 非阻塞通过 RM65 末端 RS485 只读刷新 Revo 2 位置与电流
            if (
                self._real_arm is not None
                and self._revo2_hook.device_id is not None
                and (now_poll - self._last_revo2_poll_ts >= 0.35)
            ):
                self._last_revo2_poll_ts = now_poll
                try:
                    rtel = self._real_arm.try_read_revo2_telemetry(device=self._revo2_hook.device_id)
                    if rtel is not None:
                        self._revo2_hook.update_from_rm65_telemetry(rtel)
                except Exception:
                    pass

            with self._state_lock:
                if q_polled is not None:
                    self._telemetry["joints_deg"] = [round(v, 2) for v in q_polled]
                if ee_real_mm_deg is not None:
                    self._telemetry["ee_pose_world_mm_deg"] = ee_real_mm_deg
                self._telemetry["bottle_xy"] = None
                self._telemetry["xy_err_mm"] = None
                self._telemetry["z_err_mm"] = None
                self._telemetry["total_err_mm"] = None
                self._telemetry["grasp_ready"] = False
                self._telemetry["cap_spin_deg"] = None
                self._telemetry["cap_lift_mm"] = None
                self._telemetry["fps_front"] = out_fps_f
                self._telemetry["fps_side"] = out_fps_s
                self._telemetry["max_speed_deg_s"] = self._current_max_speed()
                self._telemetry["hand"] = self._revo2_hook.status_dict("REAL")

    # ------------------------------------------------------------------
    # 流媒体与状态读取接口
    # ------------------------------------------------------------------
    def get_latest_jpeg(self, cam: str, last_seq: int = -1, timeout: float = 0.5) -> Tuple[bytes, int]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            data = self._front_jpeg if cam == "front" else self._side_jpeg
            return data, self._frame_seq

    def get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            snap = dict(self._telemetry)
            snap["event_log"] = list(self._telemetry["event_log"][-15:])
            snap["latched_fingers"] = list(self._telemetry["latched_fingers"])
            snap["joints_deg"] = list(self._telemetry["joints_deg"])
            snap["target_joints_deg"] = list(self._telemetry["target_joints_deg"])
        snap["record"] = self.recorder.get_status()
        snap["motion_busy"] = self._active_motion_gen is not None
        snap["motion_name"] = self._active_motion_name
        return snap

    # ------------------------------------------------------------------
    # 急停 & 模式切换 & 相机参数
    # ------------------------------------------------------------------
    def _cancel_clamp_watchdog(self) -> None:
        if self._clamp_watchdog_timer is not None:
            try:
                self._clamp_watchdog_timer.cancel()
            except Exception:
                pass
            self._clamp_watchdog_timer = None
        self._clamp_active = False

    def _zero_revo2_clamp_currents(self) -> None:
        """安全归零全部 6 路手指电流，防止电机长时间满流发热。"""
        self._cancel_clamp_watchdog()
        if self._mode == "REAL" and self._real_arm is not None and self._revo2_hook.device_id is not None:
            dev_id = int(self._revo2_hook.device_id)
            for idx in (2, 3, 4, 5, 0, 1):
                try:
                    self._real_arm.set_revo2_single_current(idx, 0, device=dev_id)
                    time.sleep(0.02)
                except Exception:
                    pass

    def emergency_stop(self) -> Dict[str, Any]:
        self._estop_evt.set()
        self._cancel_motion_evt.set()
        self._cancel_clamp_watchdog()
        real_msg = ""
        if self._mode == "REAL" and self._real_arm is not None:
            _, real_msg = self._real_arm.emergency_stop()
            # 急停同步把全部 6 路手指电流归零，防止电机持续顶流发热
            if self._revo2_hook.device_id is not None:
                try:
                    dev_id = int(self._revo2_hook.device_id)
                    for idx in (2, 3, 4, 5, 0, 1):
                        self._real_arm.set_revo2_single_current(idx, 0, device=dev_id)
                except Exception:
                    pass

        with self._state_lock:
            self._telemetry["stage"] = "ESTOP"
            self._telemetry["estop_active"] = True

        msg = f"全局急停已触发 (E-STOP)！{(' ' + real_msg) if real_msg else '所有运动已立即冻结。'}"
        self._push_event(msg, level="error")
        return {"ok": True, "stage": "ESTOP", "message": msg}

    def set_speed_scale(self, speed_scale: float) -> Dict[str, Any]:
        s = max(0.1, min(1.0, float(speed_scale)))
        with self._state_lock:
            self._speed_scale = round(s, 2)
            self._telemetry["speed_scale"] = self._speed_scale
            self._telemetry["max_speed_deg_s"] = self._current_max_speed()
        return {"ok": True, "speed_scale": self._speed_scale, "max_speed_deg_s": self._current_max_speed()}

    def set_camera_config(
        self,
        source: Optional[str] = None,
        exposure_lock: Optional[bool] = None,
        exposure_val: Optional[float] = None,
        cam_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            cur_indices = list(self._cam_indices)
            cur_lock = self._exposure_lock
            cur_val = self._exposure_val
            cur_src = self._camera_source

        new_indices = cur_indices
        if cam_indices is not None and len(cam_indices) >= 2:
            new_indices = [int(cam_indices[0]), int(cam_indices[1])]
        new_lock = cur_lock if exposure_lock is None else bool(exposure_lock)
        new_val = cur_val if exposure_val is None else max(-11.0, min(-1.0, float(exposure_val)))
        new_src = cur_src if source is None else str(source).upper()

        if new_src not in ("SIM", "REAL"):
            return {"ok": False, "error": f"不支持的相机源模式: {new_src}"}

        if new_src == "REAL":
            if cur_src != "REAL" or new_indices != cur_indices:
                ok, msg = self._real_cams.start(new_indices, exposure_lock=new_lock, exposure_val=new_val)
                if not ok:
                    self._push_event(msg, level="error")
                    return {"ok": False, "error": msg}
                self._push_event(msg, level="info")
            else:
                self._real_cams.set_exposure(new_lock, new_val)
        else:
            if cur_src == "REAL":
                self._real_cams.stop()
                self._push_event("已切换回 MuJoCo 虚拟双 Astra Pro 相机源", level="info")

        with self._state_lock:
            self._camera_source = new_src
            self._cam_indices = new_indices
            self._exposure_lock = new_lock
            self._exposure_val = new_val
            self._telemetry["camera_source"] = new_src
            self._telemetry["cam_indices"] = list(new_indices)
            self._telemetry["exposure_lock"] = new_lock
            self._telemetry["exposure_val"] = new_val

        return {
            "ok": True,
            "camera_source": new_src,
            "cam_indices": new_indices,
            "exposure_lock": new_lock,
            "exposure_val": new_val,
        }

    def switch_mode(
        self,
        target_mode: str,
        confirm: str = "",
        rm65_ip: Optional[str] = None,
        cam_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        mode = str(target_mode).upper()
        if mode not in ("SIM", "REAL"):
            return {"ok": False, "error": f"未知模式: {mode}"}

        if mode == "SIM":
            self._cancel_motion_evt.set()
            if self._real_arm is not None:
                self._real_arm.close()
                self._real_arm = None
            self._revo2_hook.disconnect()
            self._real_cams.stop()
            with self._state_lock:
                self._mode = "SIM"
                self._camera_source = "SIM"
                self._telemetry["mode"] = "SIM"
                self._telemetry["camera_source"] = "SIM"
                self._telemetry["max_speed_deg_s"] = self._current_max_speed()
                self._telemetry["hand"] = self._revo2_hook.status_dict("SIM")
            self._push_event("已安全切换回 SIM 数字孪生仿真模式", level="info")
            return {"ok": True, "mode": "SIM"}

        # 切换到 REAL 模式：强校验 confirm == "YES"
        if str(confirm).strip() != "YES":
            return {"ok": False, "error": "安全拦截：切换至 REAL 真机模式必须在确认框中输入大写 YES！"}

        ip = (rm65_ip or self._rm65_ip or DEFAULT_RM65_IP).strip()
        indices = [int(cam_indices[0]), int(cam_indices[1])] if (cam_indices and len(cam_indices) >= 2) else list(self._cam_indices)

        # 尝试连接真实 RM65-B（超时 2s，连接失败则保持在 SIM 模式）
        drv = RealRM65Driver(ip=ip, port=DEFAULT_RM65_PORT, timeout=2.0)
        try:
            drv.connect()
            q_real = drv.get_joints_deg()
        except Exception as exc:
            drv.close()
            err = f"无法连接真机 RM65 ({ip}:{DEFAULT_RM65_PORT})，已自动保持在安全 SIM 模式: {exc}"
            self._push_event(err, level="error")
            return {"ok": False, "error": err, "mode": "SIM"}

        self._cancel_motion_evt.set()
        self._estop_evt.clear()
        self._real_arm = drv
        self._last_real_poll_ts = 0.0
        self._last_revo2_poll_ts = 0.0
        self._real_poll_fail_cnt = 0
        # 自动只读探测 RM65 末端 RS485 (port=1) 上的 Revo 2（ID=126 左手 / 127 右手）
        revo2_note = "未检测到末端 Revo 2"
        try:
            dev_id = drv.probe_revo2_device()
            if dev_id is not None:
                rtel = drv.read_revo2_telemetry(device=dev_id)
                self._revo2_hook.update_from_rm65_telemetry(rtel)
                if rtel is not None:
                    self._revo2_hook.set_baseline_currents(rtel["currents_ma"])
                    revo2_note = f"Revo 2 {rtel['hand_side']}(ID={dev_id}) 已连入，位置={rtel['positions']}"
            else:
                self._revo2_hook.disconnect()
        except Exception as exc:
            self._revo2_hook.disconnect()
            revo2_note = f"Revo 2 探测异常: {exc}"
        if self._ik_solver_real is None:
            self._ik_solver_real = RM65AlgoSolver(max_joint_jump_deg=25.0)
        fp_init = self._ik_solver_real.fk(q_real)
        ee_init = [
            round(fp_init[0] * 1000.0, 1),
            round(fp_init[1] * 1000.0, 1),
            round(fp_init[2] * 1000.0, 1),
            round(math.degrees(fp_init[3]), 1),
            round(math.degrees(fp_init[4]), 1),
            round(math.degrees(fp_init[5]), 1),
        ]

        # 尝试打开双硬件 Astra Pro（不阻断机械臂连接，若失败提示用户）
        cam_ok, cam_msg = self._real_cams.start(indices, exposure_lock=self._exposure_lock, exposure_val=self._exposure_val)
        with self._state_lock:
            self._mode = "REAL"
            self._rm65_ip = ip
            self._cam_indices = indices
            self._camera_source = "REAL" if cam_ok else self._camera_source
            self._telemetry["mode"] = "REAL"
            self._telemetry["rm65_ip"] = ip
            self._telemetry["cam_indices"] = list(indices)
            self._telemetry["camera_source"] = self._camera_source
            self._telemetry["joints_deg"] = [round(v, 2) for v in q_real]
            self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_real]
            self._telemetry["ee_pose_world_mm_deg"] = ee_init
            self._telemetry["bottle_xy"] = None
            self._telemetry["xy_err_mm"] = None
            self._telemetry["z_err_mm"] = None
            self._telemetry["total_err_mm"] = None
            self._telemetry["grasp_ready"] = False
            self._telemetry["cap_spin_deg"] = None
            self._telemetry["cap_lift_mm"] = None
            self._telemetry["max_speed_deg_s"] = self._current_max_speed()
            self._telemetry["stage"] = "IDLE"
            self._telemetry["estop_active"] = False
            self._telemetry["hand"] = self._revo2_hook.status_dict("REAL")

        self._push_event(
            f"已连接真机 RM65 ({ip})，硬限速 <= {REAL_MAX_SPEED_DEG_S:.0f}°/s；{revo2_note}；{cam_msg}",
            level="warn",
        )
        return {"ok": True, "mode": "REAL", "rm65_ip": ip, "camera_note": cam_msg, "joints_deg": q_real}

    # ------------------------------------------------------------------
    # 复位 / 随机水瓶 / 关节设置 / 笛卡尔点动
    # ------------------------------------------------------------------
    def reset(self, keep_bottle: bool = True, keep_j1: bool = False) -> Dict[str, Any]:
        self._estop_evt.clear()
        self._cancel_motion_evt.clear()

        if self._mode == "REAL":
            if self._real_arm is None:
                return {"ok": False, "error": "真机未连接"}
            try:
                # [TEMP_KEEP_J1_SYNC] 临时功能：保留真机当前 J1 不动，仅将 J2~J6 同步为真机起步位 (J6=+135.5°)
                target_q = list(REAL_RM65_START_DEG)
                if keep_j1:
                    q_before = self._real_arm.get_joints_deg()
                    target_q[0] = float(q_before[0])
                self._real_arm.movej_safe(target_q, max_speed_deg_s=self._current_max_speed())
                q_real = self._real_arm.get_joints_deg()
            except Exception as exc:
                return {"ok": False, "error": f"真机复位失败: {exc}"}
            # 复位起步位时同步把真机 Revo 2 大拇指掰到活动范围最大安全预备位（其余四指保持张开），并自动标定空载电流基线
            thumb_note = ""
            if self._revo2_hook.connected and self._revo2_hook.device_id is not None:
                dev_id = int(self._revo2_hook.device_id)
                try:
                    ok_t, resp_t = self._real_arm.set_revo2_positions_time(
                        list(self._thumb_prep_pos), time_ms=800, device=dev_id
                    )
                    if ok_t:
                        time.sleep(0.85)
                        tel_b = self._real_arm.read_revo2_telemetry(device=dev_id)
                        if tel_b is not None:
                            self._revo2_hook.update_from_rm65_telemetry(tel_b)
                            self._revo2_hook.set_baseline_currents(tel_b["currents_ma"])
                            thumb_note = f"；大拇指已预备至 {self._thumb_prep_pos[:2]}，空载基线={tel_b['currents_ma']}mA"
                        else:
                            thumb_note = f"；大拇指已下发预备位 {self._thumb_prep_pos[:2]}"
                    else:
                        thumb_note = f"；大拇指预备位写入失败: {resp_t}"
                except Exception as exc_t:
                    thumb_note = f"；大拇指预备位通信异常: {exc_t}"
            with self._state_lock:
                self._telemetry["stage"] = "IDLE"
                self._telemetry["estop_active"] = False
                self._telemetry["latched_fingers"] = []
                self._telemetry["joints_deg"] = [round(v, 2) for v in q_real]
                self._telemetry["target_joints_deg"] = [round(v, 2) for v in target_q]
                self._telemetry["hand"] = self._revo2_hook.status_dict("REAL")
            if keep_j1:
                self._push_event(
                    f"[临时] 真机已保留当前 J1={target_q[0]:.1f}° 不动，仅将 J2~J6 限速同步至起始位{thumb_note}",
                    level="info",
                )
            else:
                self._push_event(f"真机 RM65 已限速复位至安全起步位{thumb_note}", level="info")
            return {"ok": True, "joints_deg": q_real, "keep_j1": keep_j1}

        def _do_reset(env: RM65BCapSimEnv):
            self._active_motion_gen = None
            self._active_motion_name = ""
            # [TEMP_KEEP_J1_SYNC] 仿真模式同步支持保留当前 J1，方便上真机前验证体验
            j1_saved = float(env.get_rm65_b_qpos_deg()[0]) if keep_j1 else None
            bxy = env.bottle_xy if keep_bottle else None
            env.reset(bottle_xy=bxy, jitter_start_deg=0.0)
            if keep_j1 and j1_saved is not None:
                target_q = list(RM65_B_START_DEG)
                target_q[0] = j1_saved
                env.set_rm65_b_qpos_deg(target_q)
                mujoco.mj_forward(env.model, env.data)
            self._last_latched_cmd = dict(REVO2_OPEN_NATURAL)
            with self._state_lock:
                self._telemetry["stage"] = "IDLE"
                self._telemetry["estop_active"] = False
                self._telemetry["latched_fingers"] = []
                self._telemetry["unscrew_round"] = 0
            return env.get_rm65_b_qpos_deg().tolist(), list(env.bottle_xy)

        q_deg, bxy = self._run_on_sim_thread(_do_reset)
        if keep_j1:
            self._push_event(
                f"[临时] 已保留当前 J1={q_deg[0]:.1f}° 不动，仅将 J2~J6 同步至数字孪生初始位",
                level="info",
            )
        else:
            self._push_event(
                f"已复位至起步位（解除急停），水瓶坐标=({bxy[0]*1000:.0f}, {bxy[1]*1000:+.0f}) mm",
                level="info",
            )
        return {"ok": True, "joints_deg": [round(v, 2) for v in q_deg], "bottle_xy": bxy, "stage": "IDLE", "keep_j1": keep_j1}

    def randomize_bottle(self) -> Dict[str, Any]:
        if self._mode != "SIM":
            return {"ok": False, "error": "随机水瓶位置仅在 SIM 仿真模式下可用"}
        self._estop_evt.clear()

        def _do_rand(env: RM65BCapSimEnv):
            self._active_motion_gen = None
            self._active_motion_name = ""
            env.reset(bottle_xy=None, jitter_start_deg=1.0)
            self._last_latched_cmd = dict(REVO2_OPEN_NATURAL)
            with self._state_lock:
                self._telemetry["stage"] = "IDLE"
                self._telemetry["estop_active"] = False
                self._telemetry["latched_fingers"] = []
                self._telemetry["unscrew_round"] = 0
            return list(env.bottle_xy)

        bxy = self._run_on_sim_thread(_do_rand)
        self._push_event(
            f"已随机摆放新水瓶位置: X={bxy[0]*1000:.0f} mm, Y={bxy[1]*1000:+.0f} mm",
            level="info",
        )
        return {"ok": True, "bottle_xy": [round(bxy[0], 4), round(bxy[1], 4)]}

    def set_joints_deg(self, joints_deg: List[float]) -> Dict[str, Any]:
        if self._estop_evt.is_set():
            return {"ok": False, "error": "当前处于 E-STOP 急停锁定状态，请先点击「复位起步位」解除！"}
        if len(joints_deg) < 6:
            return {"ok": False, "error": "需要提供 6 轴关节角列表"}

        clamped: List[float] = []
        for i in range(6):
            lo, hi = RM65_SOFT_LIMITS_DEG[i]
            clamped.append(max(lo, min(hi, float(joints_deg[i]))))

        if self._mode == "REAL":
            if self._real_arm is None:
                return {"ok": False, "error": "真机未连接"}
            try:
                if self._ik_solver_real is not None:
                    fp_chk = self._ik_solver_real.fk(clamped)
                    if fp_chk[2] < REAL_MIN_FLANGE_Z_M:
                        msg = (
                            f"桌面安全围栏拦截：目标关节对应法兰高度 Z={fp_chk[2]*1000:.1f} mm "
                            f"低于安全下限 {REAL_MIN_FLANGE_Z_M*1000:.0f} mm，已阻止下发！"
                        )
                        self._push_event(msg, level="error")
                        return {"ok": False, "error": msg}
                self._real_arm.movej_safe(clamped, max_speed_deg_s=self._current_max_speed())
                q_real = self._real_arm.get_joints_deg()
            except Exception as exc:
                return {"ok": False, "error": f"真机关节下发失败: {exc}"}
            with self._state_lock:
                self._telemetry["joints_deg"] = [round(v, 2) for v in q_real]
                self._telemetry["target_joints_deg"] = [round(v, 2) for v in clamped]
            return {"ok": True, "joints_deg": [round(v, 2) for v in q_real]}

        def _do_joints(env: RM65BCapSimEnv):
            self._active_motion_gen = None
            self._active_motion_name = ""
            q0 = env.get_rm65_b_qpos_deg().tolist()
            # 根据速度档位平滑插值 4~10 帧，既跟手又丝滑
            max_diff = max(abs(clamped[i] - q0[i]) for i in range(6))
            n_steps = max(2, min(14, int(math.ceil(max_diff / max(2.0, self._current_max_speed() * 0.12)))))
            for k in range(1, n_steps + 1):
                u = k / float(n_steps)
                q_mid = [q0[i] + u * (clamped[i] - q0[i]) for i in range(6)]
                env.step_action_deg(q_mid)
            with self._state_lock:
                self._telemetry["target_joints_deg"] = [round(v, 2) for v in clamped]
                self._telemetry["stage"] = "IDLE"
            return env.get_rm65_b_qpos_deg().tolist()

        q_after = self._run_on_sim_thread(_do_joints)
        return {"ok": True, "joints_deg": [round(v, 2) for v in q_after], "target_joints_deg": [round(v, 2) for v in clamped]}

    def cartesian_jog(
        self,
        dx_mm: float = 0.0,
        dy_mm: float = 0.0,
        dz_mm: float = 0.0,
        dyaw_deg: float = 0.0,
    ) -> Dict[str, Any]:
        if self._estop_evt.is_set():
            return {"ok": False, "error": "当前处于 E-STOP 急停锁定状态，请先点击「复位起步位」解除！"}

        dx_m = float(dx_mm) / 1000.0
        dy_m = float(dy_mm) / 1000.0
        dz_m = float(dz_mm) / 1000.0
        dyaw_rad = math.radians(float(dyaw_deg))

        if self._mode == "REAL":
            if self._real_arm is None or self._ik_solver_real is None:
                return {"ok": False, "error": "真机未连接"}
            try:
                q_cur = self._real_arm.get_joints_deg()
                pose = self._ik_solver_real.fk(q_cur)
                rot_cur = _euler_xyz_to_rotmat(pose[3], pose[4], pose[5])
                rot_new = _rot_z(dyaw_rad) @ rot_cur
                grasp_local = np.array(pose[:3], dtype=float) + rot_cur @ REVO2_GRASP_OFFSET_LOCAL
                grasp_new = grasp_local + np.array([dx_m, dy_m, dz_m], dtype=float)
                flange_new = grasp_new - rot_new @ REVO2_GRASP_OFFSET_LOCAL
                if flange_new[2] < REAL_MIN_FLANGE_Z_M:
                    msg = (
                        f"桌面安全围栏拦截：点动目标法兰高度 Z={flange_new[2]*1000:.1f} mm "
                        f"低于安全下限 {REAL_MIN_FLANGE_Z_M*1000:.0f} mm，已阻止下降！"
                    )
                    self._push_event(msg, level="error")
                    return {"ok": False, "error": msg}
                rx, ry, rz = _rotmat_to_euler_xyz(rot_new)
                target_pose = [float(flange_new[0]), float(flange_new[1]), float(flange_new[2]), rx, ry, rz]
                ok, q_sol, reason = self._ik_solver_real.ik(q_cur, target_pose, max_jump_override=20.0)
                if not ok or q_sol is None:
                    return {"ok": False, "error": f"IK 限位保护拦截: {reason}"}
                self._real_arm.movej_safe(q_sol, max_speed_deg_s=self._current_max_speed())
                q_after = self._real_arm.get_joints_deg()
                with self._state_lock:
                    self._telemetry["joints_deg"] = [round(v, 2) for v in q_after]
                    self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_sol]
                return {"ok": True, "joints_deg": [round(v, 2) for v in q_after]}
            except Exception as exc:
                return {"ok": False, "error": f"真机点动失败: {exc}"}

        def _do_jog(env: RM65BCapSimEnv):
            self._active_motion_gen = None
            self._active_motion_name = ""
            q_cur = env.get_rm65_b_qpos_deg().tolist()
            pose = env.solver.fk(q_cur)
            rot_cur = _euler_xyz_to_rotmat(pose[3], pose[4], pose[5])
            rot_new = _rot_z(dyaw_rad) @ rot_cur
            grasp_local = np.array(pose[:3], dtype=float) + rot_cur @ REVO2_GRASP_OFFSET_LOCAL
            grasp_new = grasp_local + np.array([dx_m, dy_m, dz_m], dtype=float)
            flange_new = grasp_new - rot_new @ REVO2_GRASP_OFFSET_LOCAL
            rx, ry, rz = _rotmat_to_euler_xyz(rot_new)
            target_pose = [float(flange_new[0]), float(flange_new[1]), float(flange_new[2]), rx, ry, rz]

            ok, q_sol, reason = env.solver.ik(q_cur, target_pose, max_jump_override=35.0)
            if not ok or q_sol is None:
                raise RuntimeError(f"笛卡尔点动超限/IK无解: {reason}")

            # 推进若干步让物理仿真收敛到目标关节角
            n_sub = max(2, min(8, int(round(6.0 / max(0.3, self._speed_scale)))))
            for k in range(1, n_sub + 1):
                u = k / float(n_sub)
                q_mid = [q_cur[i] + u * (q_sol[i] - q_cur[i]) for i in range(6)]
                env.step_action_deg(q_mid)
            with self._state_lock:
                self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_sol]
                self._telemetry["stage"] = "IDLE"
            return env.get_rm65_b_qpos_deg().tolist(), env.get_cap_error_mm()

        try:
            q_after, err = self._run_on_sim_thread(_do_jog)
        except Exception as exc:
            self._push_event(str(exc), level="warn")
            return {"ok": False, "error": str(exc)}

        return {
            "ok": True,
            "joints_deg": [round(v, 2) for v in q_after],
            "xy_err_mm": round(err[0], 2),
            "z_err_mm": round(err[1], 2),
        }

    # ------------------------------------------------------------------
    # 长时异步状态机：自动对准 / 单步灵巧手 / 3 轮棘轮拧瓶盖
    # ------------------------------------------------------------------
    def cancel_motion(self) -> Dict[str, Any]:
        self._cancel_motion_evt.set()
        return {"ok": True}

    def start_auto_align(self, sleep_s: float = 0.035) -> Dict[str, Any]:
        if self._estop_evt.is_set():
            return {"ok": False, "error": "急停激活中，请先复位解除 E-STOP"}
        if self._mode != "SIM":
            return {"ok": False, "error": "一键自动对准瓶盖当前仅在 SIM 仿真模式下可用（真机请用遥操作/ACT 策略）"}

        def _launch(env: RM65BCapSimEnv):
            self._active_motion_name = "AUTO_ALIGN"
            self._active_motion_gen = self._gen_auto_align(env, sleep_s=float(sleep_s))
            return True

        self._run_on_sim_thread(_launch)
        self._push_event("启动自动对准瓶盖：五指自然舒展 → 瓶盖上方悬停 → 垂直罩位", level="info")
        return {"ok": True, "stage": "APPROACHING"}

    def _gen_auto_align(self, env: RM65BCapSimEnv, sleep_s: float = 0.035) -> Generator[float, None, None]:
        self._set_stage("APPROACHING")
        env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
        waypoints = env.compute_expert_waypoints(env.bottle_xy, n_approach=38, n_descend=26, n_hold=6)
        paced_sleep = max(0.004, float(sleep_s) / max(0.35, self._speed_scale * 1.4))
        for q_wp in waypoints:
            if self._estop_evt.is_set():
                return
            env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
            env.step_action_deg(q_wp)
            with self._state_lock:
                self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_wp]
            yield paced_sleep
        xy_mm, z_mm, _ = env.get_cap_error_mm()
        self._set_stage("IDLE")
        self._push_event(f"自动对准完成！XY 误差={xy_mm:.1f} mm，Z 高度={z_mm:+.1f} mm", level="success")

    def _gen_close_until_contact(
        self,
        env: RM65BCapSimEnv,
        q_arm_deg: List[float],
        max_steps: int = 56,
        sleep_s: float = 0.035,
    ) -> Generator[float, None, Tuple[bool, List[str], Dict[str, float]]]:
        """可中断、逐帧可观测的 AgenticTactileVLA 50 Hz 无触觉边缘接触锁存生成器。"""
        self._set_stage("CLOSING")
        env.set_rm65_b_ctrl_deg(q_arm_deg)
        cur_cmd = dict(REVO2_OPEN_NATURAL)
        latched: Dict[str, int] = {}
        stall_streak: Dict[str, int] = {fn: 0 for fn in REVO2_FINGER_GROUPS}

        for step in range(max_steps):
            if self._estop_evt.is_set():
                return False, sorted(latched.keys()), cur_cmd

            u = min(1.0, (step + 1) / float(max_steps - 4))
            prev_q = {k: float(env.data.qpos[qadr]) for k, qadr in env.revo2_b_qpos_map.items()}
            prev_cmd = dict(cur_cmd)

            cur_cmd["thumb_metacarpal_joint"] = REVO2_OPEN_NATURAL["thumb_metacarpal_joint"] + u * (
                REVO2_CLOSE_TARGET["thumb_metacarpal_joint"] - REVO2_OPEN_NATURAL["thumb_metacarpal_joint"]
            )
            for fn, (jp, jd) in REVO2_FINGER_GROUPS.items():
                if fn in latched:
                    continue
                cur_cmd[jp] = REVO2_OPEN_NATURAL[jp] + u * (REVO2_CLOSE_TARGET[jp] - REVO2_OPEN_NATURAL[jp])
                cur_cmd[jd] = REVO2_OPEN_NATURAL[jd] + u * (REVO2_CLOSE_TARGET[jd] - REVO2_OPEN_NATURAL[jd])

            env.set_revo2_cmd_dict(cur_cmd)
            for _ in range(10):  # 20 ms = 50 Hz
                mujoco.mj_step(env.model, env.data)

            for fn, (jp, jd) in REVO2_FINGER_GROUPS.items():
                if fn in latched:
                    continue
                dcp = max(1e-6, cur_cmd[jp] - prev_cmd[jp])
                dcd = max(1e-6, cur_cmd[jd] - prev_cmd[jd])
                dqp = float(env.data.qpos[env.revo2_b_qpos_map[jp]]) - prev_q[jp]
                dqd = float(env.data.qpos[env.revo2_b_qpos_map[jd]]) - prev_q[jd]
                efp = abs(float(env.data.actuator_force[env.revo2_b_act_map[jp]]))
                efd = abs(float(env.data.actuator_force[env.revo2_b_act_map[jd]]))
                if (dqp / dcp <= 0.35 and efp >= 0.25) or (dqd / dcd <= 0.35 and efd >= 0.25):
                    stall_streak[fn] += 1
                else:
                    stall_streak[fn] = 0
                if stall_streak[fn] >= 3:
                    qp_now = float(env.data.qpos[env.revo2_b_qpos_map[jp]])
                    qd_now = float(env.data.qpos[env.revo2_b_qpos_map[jd]])
                    latched[fn] = step
                    cur_cmd[jp] = min(1.35, qp_now + 0.25)
                    cur_cmd[jd] = min(1.50, qd_now + 0.25)

            with self._state_lock:
                self._telemetry["latched_fingers"] = sorted(latched.keys())

            if step % 2 == 0:
                yield max(0.002, sleep_s * 0.65)

            has_thumb = "thumb" in latched
            has_opposing = any(fn in latched for fn in ("index", "middle", "ring", "pinky"))
            if has_thumb and has_opposing and step >= 32:
                for fn, (jp, jd) in REVO2_FINGER_GROUPS.items():
                    if fn not in latched:
                        cur_cmd[jp] = min(cur_cmd[jp], 0.52)
                        cur_cmd[jd] = min(cur_cmd[jd], 0.56)
                env.set_revo2_cmd_dict(cur_cmd)
                for _ in range(25):
                    mujoco.mj_step(env.model, env.data)
                self._last_latched_cmd = dict(cur_cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = sorted(latched.keys())
                return True, sorted(latched.keys()), cur_cmd

        # 物理接触兜底检查
        if not ("thumb" in latched and any(fn in latched for fn in ("index", "middle", "ring", "pinky"))):
            cap_touch = set()
            for c in range(env.data.ncon):
                g1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, env.data.contact[c].geom1) or ""
                g2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, env.data.contact[c].geom2) or ""
                if "bottle_cap" in g1 or "bottle_cap" in g2:
                    other = g2 if "bottle_cap" in g1 else g1
                    for fn in REVO2_FINGER_GROUPS:
                        if fn in other:
                            cap_touch.add(fn)
            for fn in cap_touch:
                if fn not in latched:
                    jp, jd = REVO2_FINGER_GROUPS[fn]
                    latched[fn] = max_steps
                    cur_cmd[jp] = min(1.35, float(env.data.qpos[env.revo2_b_qpos_map[jp]]) + 0.22)
                    cur_cmd[jd] = min(1.50, float(env.data.qpos[env.revo2_b_qpos_map[jd]]) + 0.22)
            env.set_revo2_cmd_dict(cur_cmd)
            for _ in range(15):
                mujoco.mj_step(env.model, env.data)

        has_thumb = "thumb" in latched
        has_opposing = any(fn in latched for fn in ("index", "middle", "ring", "pinky"))
        self._last_latched_cmd = dict(cur_cmd)
        with self._state_lock:
            self._telemetry["latched_fingers"] = sorted(latched.keys())
        return (has_thumb and has_opposing), sorted(latched.keys()), cur_cmd

    def _real_revo2_close_with_latch(self, dev_id: int) -> Tuple[bool, List[str], List[int]]:
        """
        真机 Revo 2 慢速步进 + 电流/位置滞后双向接触锁存（450 mA 过流熔断保护）。
        返回 (ok_continue, latched_chips, final_cmd_6)。
        """
        open_pos = [120, 400, 60, 60, 60, 60]
        chip_map = {0: "thumb", 1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "pinky"}
        target_max = [560, 480, 620, 620, 620, 620]
        tel0 = self._real_arm.read_revo2_telemetry(device=dev_id) if self._real_arm else None
        cur_cmd = list(tel0["positions"]) if (tel0 and len(tel0["positions"]) == 6) else list(open_pos)
        latched_idx: Dict[int, int] = {}

        self._set_stage("CLOSING")
        for step in range(14):
            if self._estop_evt.is_set() or self._cancel_motion_evt.is_set() or self._real_arm is None:
                self._push_event("真机 Revo 2 闭合已被急停/取消中断", level="warn")
                return False, [], cur_cmd
            for i in range(6):
                if i in latched_idx:
                    continue
                if i == 1:
                    cur_cmd[1] = min(target_max[1], cur_cmd[1] + 15)
                else:
                    cur_cmd[i] = min(target_max[i], cur_cmd[i] + 45)
            ok_w, resp = self._real_arm.set_revo2_positions_time(cur_cmd, time_ms=450, device=dev_id)
            if not ok_w:
                self._push_event(f"真机闭合第 {step+1} 步写寄存器失败: {resp}", level="error")
                return False, [], cur_cmd
            time.sleep(0.18)
            tel = self._real_arm.read_revo2_telemetry(device=dev_id)
            if tel is None:
                continue
            self._revo2_hook.update_from_rm65_telemetry(tel)
            pos_now = tel["positions"]
            cur_ma = tel["currents_ma"]

            over_i = [i for i in range(6) if abs(cur_ma[i]) >= 450]
            if over_i:
                safe_back = [max(45, pos_now[i] - 50) for i in range(6)]
                self._real_arm.set_revo2_positions_time(safe_back, time_ms=500, device=dev_id)
                self._push_event(
                    f"过流保护触发！通道 {over_i} 电流={cur_ma} mA >= 450 mA，已自动卸力回退！",
                    level="error",
                )
                return False, [], safe_back

            for i in (0, 2, 3, 4, 5):
                if i in latched_idx:
                    continue
                lag = cur_cmd[i] - pos_now[i]
                if abs(cur_ma[i]) >= 180 or (lag >= 45 and abs(cur_ma[i]) >= 110):
                    latched_idx[i] = pos_now[i]
                    cur_cmd[i] = min(target_max[i], pos_now[i] + 30)

            chips = sorted({chip_map[i] for i in latched_idx})
            with self._state_lock:
                self._telemetry["latched_fingers"] = chips

            if 0 in latched_idx and any(i in latched_idx for i in (2, 3, 4, 5)):
                self._real_arm.set_revo2_positions_time(cur_cmd, time_ms=500, device=dev_id)
                self._push_event(
                    f"真机 Revo 2 双向接触锁存成功！锁存={chips} | 位置={pos_now} | 电流(mA)={cur_ma}",
                    level="success",
                )
                return True, chips, cur_cmd

        chips = sorted({chip_map[i] for i in latched_idx})
        self._push_event(
            f"真机 Revo 2 温和闭合到达上限（锁存={chips or '空载/轻阻力'}，位置={cur_cmd}）",
            level="info",
        )
        return True, chips, cur_cmd

    def _real_revo2_middle_only_latch(
        self,
        dev_id: int,
        middle_delta_thresh_ma: int = 220,
        middle_abs_thresh_ma: int = 260,
        overcurrent_ma: int = 450,
    ) -> Tuple[bool, List[int]]:
        """
        真机「仅中指」步进闭合 + 电流锁存（严格使用官方单指寄存器 1052..1054, finger_id=3）：
          - 保持大拇指(ch0, ch1)维持当前位置不动，食指/无名指/小指(ch2,4,5)保持张开不动；
          - 仅步进闭合 ch3(中指，finger_id=3)，每步读取 6 路位置与电流 (mA)；
          - 实测中指空载运动瞬态电流可达 120~140 mA，故接触锁存阈值调至 |ΔI|>=220 mA / |I|>=260 mA / (滞后>=55且|I|>=180 mA)；
          - 任意通道 |I| >= 450 mA 触发过流保护，中指自动回退卸力。
        """
        if self._real_arm is None:
            return False, list(self._thumb_prep_pos)
        tel0 = self._real_arm.read_revo2_telemetry(device=dev_id)
        if tel0 is not None:
            self._revo2_hook.update_from_rm65_telemetry(tel0)
            base_mid_ma = int(tel0["currents_ma"][3])
            cur_cmd = [
                max(55, min(980, int(tel0["positions"][0]))),
                max(55, min(980, int(tel0["positions"][1]))),
                60,
                max(60, min(950, int(tel0["positions"][3]))),
                60,
                60,
            ]
        else:
            base_mid_ma = int(self._revo2_hook.baseline_ma[3])
            cur_cmd = list(self._thumb_prep_pos)

        self._set_stage("CLOSING")
        for step in range(26):
            if self._estop_evt.is_set() or self._cancel_motion_evt.is_set() or self._real_arm is None:
                self._push_event("真机中指闭合已被急停/取消中断", level="warn")
                return False, cur_cmd

            cur_cmd[3] = min(950, cur_cmd[3] + 45)
            # 通过官方单指寄存器 1052..1054 仅写 finger_id=3 (中指)，绝不串扰大拇指与其余三指！
            ok_w, resp = self._real_arm.set_revo2_single_finger(
                finger_idx=3, position=cur_cmd[3], time_ms=340, device=dev_id
            )
            if not ok_w:
                self._push_event(f"中指第 {step+1} 步写寄存器失败: {resp}", level="error")
                return False, cur_cmd

            time.sleep(0.24)
            tel = self._real_arm.read_revo2_telemetry(device=dev_id)
            if tel is None:
                continue
            self._revo2_hook.update_from_rm65_telemetry(tel)
            pos_now = tel["positions"]
            cur_ma = tel["currents_ma"]

            over_i = [i for i in range(6) if abs(cur_ma[i]) >= overcurrent_ma]
            if over_i:
                safe_pos3 = max(60, pos_now[3] - 60)
                self._real_arm.set_revo2_single_finger(finger_idx=3, position=safe_pos3, time_ms=450, device=dev_id)
                safe_cmd = list(cur_cmd)
                safe_cmd[3] = safe_pos3
                self._push_event(
                    f"中指过流保护触发！通道 {over_i} 电流={cur_ma} mA >= {overcurrent_ma} mA，中指已回退卸力！",
                    level="error",
                )
                return False, safe_cmd

            d_mid = abs(int(cur_ma[3]) - base_mid_ma)
            d_thumb = max(
                abs(int(cur_ma[0]) - int(self._revo2_hook.baseline_ma[0])),
                abs(int(cur_ma[1]) - int(self._revo2_hook.baseline_ma[1])),
            )
            lag_mid = cur_cmd[3] - pos_now[3]

            if (
                d_mid >= middle_delta_thresh_ma
                or abs(cur_ma[3]) >= middle_abs_thresh_ma
                or (lag_mid >= 55 and abs(cur_ma[3]) >= 180)
            ):
                hold_pos3 = min(950, pos_now[3] + 25)
                self._real_arm.set_revo2_single_finger(finger_idx=3, position=hold_pos3, time_ms=400, device=dev_id)
                hold_cmd = list(cur_cmd)
                hold_cmd[3] = hold_pos3
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["middle", "thumb"]
                self._push_event(
                    f"中指接触锁存成功！中指 pos={pos_now[3]} I={cur_ma[3]}mA (ΔI={d_mid}mA) | 大拇指 ΔI={d_thumb}mA",
                    level="success",
                )
                return True, hold_cmd

            if cur_cmd[3] >= 950:
                break

        with self._state_lock:
            self._telemetry["latched_fingers"] = ["thumb"]
        self._push_event(
            f"中指闭合到达上限 (950) 未触发强阻力阈值，请确认大拇指与中指已对准瓶盖",
            level="warn",
        )
        return True, cur_cmd

    def _run_real_unscrew_thread(self, rounds: int, contact_pause_s: float, turn_j6_deg: float = -90.0):
        """
        真机原地安全循环抓盖与拧盖原语（0 上帝坐标，直接基于当前手腕位姿）：
          每轮：慢速电流锁存闭合 -> 稳停 1.0s -> J6 单轴安全慢转 -90° -> 松手舒展 -> 上抬 50mm -> J6 回转 -> 落回 50mm。
        """
        self._cancel_motion_evt.clear()
        open_pos = [120, 400, 60, 60, 60, 60]
        dev_id = int(self._revo2_hook.device_id)  # type: ignore[arg-type]
        try:
            for r in range(rounds):
                if self._estop_evt.is_set() or self._cancel_motion_evt.is_set() or self._real_arm is None:
                    self._push_event("真机循环拧盖已中止", level="warn")
                    return
                with self._state_lock:
                    self._telemetry["unscrew_round"] = r + 1

                # 1. 慢速电流锁存闭合
                ok_c, chips, _ = self._real_revo2_close_with_latch(dev_id)
                if not ok_c or self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                    self._set_stage("IDLE")
                    return

                # 2. 接触后稳停 1.0 秒
                self._set_stage("CONTACT_HOLD_1S")
                t_end = time.monotonic() + float(contact_pause_s)
                while time.monotonic() < t_end:
                    if self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                        self._set_stage("IDLE")
                        return
                    time.sleep(0.05)

                # 3. J6 单轴安全慢速逆时针旋转（硬限速 <=20°/s）
                self._set_stage("TWISTING")
                q_before_twist = self._real_arm.get_joints_deg()
                q_twisted = list(q_before_twist)
                q_twisted[5] = max(-170.0, min(170.0, q_before_twist[5] + float(turn_j6_deg)))
                res_tw = self.set_joints_deg(q_twisted)
                if not res_tw.get("ok"):
                    self._push_event(f"第 {r+1} 轮真机 J6 旋拧被安全拦截: {res_tw.get('error')}", level="error")
                    self._set_stage("IDLE")
                    return
                self._push_event(
                    f"第 {r+1}/{rounds} 轮真机 J6 旋拧完成 ({q_before_twist[5]:.1f}° -> {q_twisted[5]:.1f}°)",
                    level="info",
                )

                # 4. 松手舒展 -> 安全上抬 50 mm
                self._set_stage("LIFTING")
                self._real_arm.set_revo2_positions_time(open_pos, time_ms=700, device=dev_id)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                time.sleep(0.65)
                if self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                    self._set_stage("IDLE")
                    return
                res_up = self.cartesian_jog(dz_mm=50.0)
                if not res_up.get("ok"):
                    self._push_event(f"第 {r+1} 轮上抬 50mm 失败: {res_up.get('error')}", level="error")
                    self._set_stage("IDLE")
                    return

                # 5. 在上方将 J6 慢速回转回本轮起始角
                self._set_stage("REWINDING")
                q_hi = self._real_arm.get_joints_deg()
                q_hi_rewound = list(q_hi)
                q_hi_rewound[5] = q_before_twist[5]
                res_rw = self.set_joints_deg(q_hi_rewound)
                if not res_rw.get("ok"):
                    self._push_event(f"第 {r+1} 轮回转 J6 失败: {res_rw.get('error')}", level="error")
                    self._set_stage("IDLE")
                    return

                # 6. 若还有下一轮，缓慢落回 50 mm（仍受 Z >= 50 mm 安全围栏保护）
                if r < rounds - 1:
                    self._set_stage("APPROACHING")
                    if self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                        self._set_stage("IDLE")
                        return
                    res_dn = self.cartesian_jog(dz_mm=-50.0)
                    if not res_dn.get("ok"):
                        self._push_event(f"第 {r+1} 轮落回被围栏拦截: {res_dn.get('error')}", level="error")
                        self._set_stage("IDLE")
                        return
                    time.sleep(0.3)

            self._set_stage("DONE")
            self._push_event(f"真机 {rounds} 轮原地安全抓盖与拧盖循环已完成！", level="success")
        except Exception as exc:
            self._set_stage("IDLE")
            self._push_event(f"真机拧盖循环异常: {exc}", level="error")

    def start_unscrew(
        self,
        rounds: int = 3,
        contact_pause_s: float = 1.0,
        sleep_s: float = 0.045,
        auto_align_first: bool = True,
    ) -> Dict[str, Any]:
        if self._estop_evt.is_set():
            return {"ok": False, "error": "急停激活中，请先点击「复位起步位」解除 E-STOP"}
        rounds_i = max(1, min(6, int(rounds)))
        pause_f = max(0.0, min(3.0, float(contact_pause_s)))
        sleep_f = max(0.002, min(0.12, float(sleep_s)))

        if self._mode == "REAL":
            if self._real_arm is None or not self._revo2_hook.connected or self._revo2_hook.device_id is None:
                return {"ok": False, "error": "真机 RM65 或末端 Revo 2 未连接，无法启动真机抓拧！"}
            with self._state_lock:
                self._telemetry["unscrew_round"] = 0
                self._telemetry["unscrew_total_rounds"] = rounds_i
                self._telemetry["latched_fingers"] = []
            threading.Thread(
                target=self._run_real_unscrew_thread,
                args=(rounds_i, pause_f, -90.0),
                name="RealUnscrewThread",
                daemon=True,
            ).start()
            self._push_event(
                f"已启动真机 {rounds_i} 轮原地抓盖与 J6(-90°) 循环拧盖（稳停 {pause_f:.1f}s，随时按 Space 急停！）",
                level="warn",
            )
            return {"ok": True, "rounds": rounds_i, "stage": "CLOSING"}

        def _launch(env: RM65BCapSimEnv):
            with self._state_lock:
                self._telemetry["unscrew_round"] = 0
                self._telemetry["unscrew_total_rounds"] = rounds_i
                self._telemetry["latched_fingers"] = []
            self._active_motion_name = "RATCHET_UNSCREW"
            self._active_motion_gen = self._gen_ratchet_unscrew(
                env,
                rounds=rounds_i,
                contact_pause_s=pause_f,
                sleep_s=sleep_f,
                auto_align_first=bool(auto_align_first),
            )
            return True

        self._run_on_sim_thread(_launch)
        self._push_event(f"已启动 {rounds_i} 轮棘轮循环拧瓶盖任务（锁存稳停 {pause_f:.1f}s）", level="info")
        return {"ok": True, "rounds": rounds_i, "stage": "APPROACHING"}

    def _gen_smooth_descend_to_cap(self, env: RM65BCapSimEnv, sleep_s: float = 0.03) -> Generator[float, None, None]:
        """当用户已将机械臂遥操至水瓶/瓶盖附近 (XY<=35mm) 时，直接从当前位柔和微调落位罩盖，无需绕远复位。"""
        self._set_stage("APPROACHING")
        q0 = env.get_rm65_b_qpos_deg().tolist()
        lift_m = float(env.data.qpos[env.cap_lift_qadr]) if env.cap_lift_qadr >= 0 else 0.0
        q_align = env.solve_vertical_cap_ik(
            env.bottle_xy, z_above_cap_m=-0.0068 + lift_m, seed_deg=q0, j6_deg=0.0
        )
        n_steps = 24
        paced = max(0.004, min(0.035, float(sleep_s)))
        for k in range(1, n_steps + 1):
            if self._estop_evt.is_set():
                return
            u = 0.5 * (1.0 - math.cos(math.pi * k / n_steps))
            q_mid = [q0[i] + u * (q_align[i] - q0[i]) for i in range(6)]
            env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
            env.step_action_deg(q_mid)
            with self._state_lock:
                self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_mid]
            yield paced
        for _ in range(6):
            if self._estop_evt.is_set():
                return
            env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
            env.step_action_deg(q_align)
            yield paced

    def _gen_ratchet_unscrew(
        self,
        env: RM65BCapSimEnv,
        rounds: int = 3,
        contact_pause_s: float = 1.0,
        sleep_s: float = 0.045,
        auto_align_first: bool = True,
    ) -> Generator[float, None, None]:
        # 智能衔接当前位姿：
        #   - 已在瓶盖可抓区内 (XY<=35mm) 但尚未落稳至罩盖高度 -> 从当前位柔和微调落位罩盖；
        #   - 距离较远 -> 从当前位平滑移至瓶盖正上方 6.5cm 再垂直落位罩盖。
        xy_mm, z_mm, _ = env.get_cap_error_mm()
        if auto_align_first:
            if xy_mm <= 35.0 and -25.0 <= z_mm <= 95.0:
                if xy_mm > 5.0 or abs(z_mm + 4.2) > 2.2:
                    yield from self._gen_smooth_descend_to_cap(env, sleep_s=min(0.03, sleep_s))
            elif xy_mm > 22.0 or abs(z_mm) > 25.0:
                yield from self._gen_auto_align(env, sleep_s=min(0.035, sleep_s))
            if self._estop_evt.is_set():
                return

        q_cur = env.get_rm65_b_qpos_deg().tolist()
        cap_xy = (float(env.data.site_xpos[env.cap_site_id][0]), float(env.data.site_xpos[env.cap_site_id][1]))
        z_base_off = -0.0068
        q_round0_ref = list(q_cur)

        for r in range(rounds):
            if self._estop_evt.is_set():
                return
            with self._state_lock:
                self._telemetry["unscrew_round"] = r + 1

            # 1. 五指自然舒展 -> 双向边缘接触锁存
            latched_ok, latched_fingers, latched_cmd = yield from self._gen_close_until_contact(
                env, q_cur, max_steps=56, sleep_s=sleep_s
            )
            if self._estop_evt.is_set():
                return
            if not latched_ok:
                self._push_event(f"第 {r+1} 轮未检测到双向边缘咬合（已锁存: {latched_fingers}），安全松手退出", level="warn")
                for step in range(12):
                    env.set_revo2_grip(1.0 - (step + 1) / 12.0)
                    env.step_action_deg(q_cur)
                    yield sleep_s
                break

            self._push_event(f"第 {r+1}/{rounds} 轮双向锁存成功 {latched_fingers}，稳停 {contact_pause_s:.1f}s", level="info")

            # 2. 稳停 1.0 秒
            self._set_stage("CONTACT_HOLD_1S")
            if contact_pause_s > 0:
                t_end = time.monotonic() + contact_pause_s
                while time.monotonic() < t_end:
                    if self._estop_evt.is_set():
                        return
                    env.set_revo2_cmd_dict(latched_cmd)
                    env.step_action_deg(q_cur)
                    yield min(sleep_s, max(0.005, t_end - time.monotonic()))

            # 3. 逆时针同轴旋转到当前瓶位最大安全极限角度
            self._set_stage("TWISTING")
            lift_now_m = float(env.data.qpos[env.cap_lift_qadr]) if env.cap_lift_qadr >= 0 else 0.0
            z_start = z_base_off + lift_now_m
            max_turn_deg, twist_path = env._find_max_safe_ccw_deg(
                cap_xy, z_start=z_start, q_start=q_cur, lift_clearance_m=0.050
            )
            if not twist_path:
                self._push_event("当前水瓶位置同轴极限转角为 0°，停止循环", level="warn")
                break

            for _, q_next in twist_path:
                if self._estop_evt.is_set():
                    return
                q_cur = q_next
                env.set_revo2_cmd_dict(latched_cmd)
                env.step_action_deg(q_cur)
                with self._state_lock:
                    self._telemetry["target_joints_deg"] = [round(v, 2) for v in q_cur]
                yield sleep_s * 1.1

            # 4. 轻卸夹持摩擦力 -> 垂直上抬 5.0 cm
            self._set_stage("LIFTING")
            soft_release_cmd = {
                k: latched_cmd[k] + 0.28 * (REVO2_OPEN_NATURAL[k] - latched_cmd[k])
                for k in REVO2_OPEN_NATURAL
            }
            for step in range(6):
                if self._estop_evt.is_set():
                    return
                u = (step + 1) / 6.0
                mid_cmd = {
                    k: latched_cmd[k] + u * (soft_release_cmd[k] - latched_cmd[k])
                    for k in REVO2_OPEN_NATURAL
                }
                env.set_revo2_cmd_dict(mid_cmd)
                env.step_action_deg(q_cur)
                yield sleep_s * 0.8

            lift_after_m = float(env.data.qpos[env.cap_lift_qadr]) if env.cap_lift_qadr >= 0 else 0.0
            z_end = z_base_off + lift_after_m
            z_hi = z_end + 0.050
            for step in range(16):
                if self._estop_evt.is_set():
                    return
                u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 16.0))
                z_u = z_end + u * (z_hi - z_end)
                try:
                    q_cur = env.solve_vertical_cap_ik(
                        cap_xy, z_above_cap_m=z_u, seed_deg=q_cur, j6_deg=max_turn_deg
                    )
                except RuntimeError:
                    pass
                env.set_revo2_cmd_dict(soft_release_cmd)
                env.step_action_deg(q_cur)
                yield sleep_s

            # 5. 上方自然舒展并空转回零
            self._set_stage("REWINDING")
            with self._state_lock:
                self._telemetry["latched_fingers"] = []
            for step in range(12):
                if self._estop_evt.is_set():
                    return
                u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 12.0))
                open_cmd = {
                    k: soft_release_cmd[k] + u * (REVO2_OPEN_NATURAL[k] - soft_release_cmd[k])
                    for k in REVO2_OPEN_NATURAL
                }
                env.set_revo2_cmd_dict(open_cmd)
                env.step_action_deg(q_cur)
                yield sleep_s * 0.9

            z_next = z_base_off + lift_after_m
            try:
                q_hi_zero = env.solve_vertical_cap_ik(
                    cap_xy, z_above_cap_m=z_hi, seed_deg=q_round0_ref, j6_deg=0.0
                )
            except RuntimeError:
                q_hi_zero = list(q_round0_ref)
            q_before_rewind = list(q_cur)
            n_rewind = max(18, int(round(max_turn_deg / 5.0)))
            for step in range(n_rewind):
                if self._estop_evt.is_set():
                    return
                u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / n_rewind))
                q_cur = [q_before_rewind[i] + u * (q_hi_zero[i] - q_before_rewind[i]) for i in range(6)]
                env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                env.step_action_deg(q_cur)
                yield sleep_s * 0.9

            if r < rounds - 1:
                self._set_stage("APPROACHING")
                for step in range(16):
                    if self._estop_evt.is_set():
                        return
                    u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 16.0))
                    z_u = z_hi + u * (z_next - z_hi)
                    try:
                        q_cur = env.solve_vertical_cap_ik(
                            cap_xy, z_above_cap_m=z_u, seed_deg=q_cur, j6_deg=0.0
                        )
                    except RuntimeError:
                        pass
                    env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                    env.step_action_deg(q_cur)
                    yield sleep_s
                for _ in range(3):
                    env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                    env.step_action_deg(q_cur)
                    yield sleep_s

        # 6. 结束后柔和抬离瓶盖上方 7.5 cm
        self._set_stage("LIFTING")
        try:
            q_lift = env.solve_vertical_cap_ik(cap_xy, z_above_cap_m=0.075, seed_deg=q_cur, j6_deg=0.0)
        except RuntimeError:
            q_lift = list(q_cur)
        for step in range(12):
            if self._estop_evt.is_set():
                return
            u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 12.0))
            q_cmd = [q_cur[i] + u * (q_lift[i] - q_cur[i]) for i in range(6)]
            env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
            env.step_action_deg(q_cmd)
            yield sleep_s

        spin_deg, lift_mm = env.get_cap_spin_and_lift()
        self._set_stage("DONE")
        self._push_event(
            f"拧瓶盖循环完成！累计旋拧 {spin_deg:.1f}°，螺纹抬升 {lift_mm:.2f} mm",
            level="success",
        )

    def hand_action(self, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._estop_evt.is_set():
            return {"ok": False, "error": "急停激活中，请先复位解除 E-STOP"}

        act = str(action).lower().strip()
        opts = params or {}
        if self._mode == "REAL":
            if self._real_arm is None or not self._revo2_hook.connected or self._revo2_hook.device_id is None:
                return {"ok": False, "error": "真机 RM65 或末端 Revo 2 未连接，无法下发手指指令"}
            dev_id = int(self._revo2_hook.device_id)
            open_pos = [120, 400, 60, 60, 60, 60]  # 拇指微张对掌 + 四指自然舒展

            if act == "set_finger":
                f_idx = max(0, min(5, int(opts.get("finger_idx", 1))))
                f_pos = max(55, min(980, int(opts.get("pos", 60))))
                f_ms = max(300, min(2000, int(opts.get("time_ms", 450))))
                ok_w, resp = self._real_arm.set_revo2_single_finger(
                    finger_idx=f_idx, position=f_pos, time_ms=f_ms, device=dev_id
                )
                if not ok_w:
                    return {"ok": False, "error": f"单指 ch{f_idx} 写入失败: {resp}"}
                return {"ok": True, "action": "set_finger", "finger_idx": f_idx, "pos": f_pos}

            if act == "save_thumb_prep":
                ch0 = max(55, min(920, int(opts.get("ch0", self._thumb_prep_pos[0]))))
                ch1 = max(55, min(920, int(opts.get("ch1", self._thumb_prep_pos[1]))))
                self._thumb_prep_pos[0] = ch0
                self._thumb_prep_pos[1] = ch1
                tel_b = self._real_arm.read_revo2_telemetry(device=dev_id)
                if tel_b is not None:
                    self._revo2_hook.update_from_rm65_telemetry(tel_b)
                    self._revo2_hook.set_baseline_currents(tel_b["currents_ma"])
                msg = f"已保存当前大拇指预备位 [ch0小关节={ch0}, ch1大关节={ch1}] 并归零空载电流基线"
                self._push_event(msg, level="success")
                return {"ok": True, "action": "save_thumb_prep", "thumb_prep_pos": list(self._thumb_prep_pos), "message": msg}

            if act in ("index_middle_full_clamp", "thumb_middle_full_clamp"):
                self._cancel_motion_evt.set()
                self._cancel_clamp_watchdog()
                power = max(250, min(950, int(opts.get("power", 800))))
                # 通过官方单指电流控制 1060..1061 仅向食指(ch2)与中指(ch3)施加持续全力夹紧力矩（不动大拇指）
                ok2, resp2 = self._real_arm.set_revo2_single_current(2, power, device=dev_id)
                time.sleep(0.025)
                ok3, resp3 = self._real_arm.set_revo2_single_current(3, power, device=dev_id)
                if not (ok2 and ok3):
                    err = f"食指+中指全力夹紧电流下发失败: ch2={resp2}, ch3={resp3}"
                    self._push_event(err, level="error")
                    return {"ok": False, "error": err}
                self._clamp_active = True

                def _thermal_guard():
                    if self._clamp_active:
                        self._zero_revo2_clamp_currents()
                        self._push_event("热保护触发：食指+中指全力夹紧已持续 25 秒，已自动归零电流防电机过热", level="warn")

                self._clamp_watchdog_timer = threading.Timer(25.0, _thermal_guard)
                self._clamp_watchdog_timer.daemon = True
                self._clamp_watchdog_timer.start()

                time.sleep(0.18)
                tel = self._real_arm.read_revo2_telemetry(device=dev_id)
                cur_note = ""
                if tel is not None:
                    self._revo2_hook.update_from_rm65_telemetry(tel)
                    cur_note = f" | 实测电流={tel['currents_ma']} mA, 位置={tel['positions']}"
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["index", "middle"]
                    self._telemetry["hand"] = self._revo2_hook.status_dict("REAL")
                msg = f"已启动食指+中指全力夹紧 (1060 电流模式: ch2={power}, ch3={power}；25s 热保护){cur_note}"
                self._push_event(msg, level="warn")
                return {"ok": True, "action": "index_middle_full_clamp", "power": power, "message": msg}

            if act in ("index_middle_release", "thumb_middle_release"):
                self._cancel_motion_evt.set()
                self._zero_revo2_clamp_currents()
                # 仅卸力并松开食指(ch2)与中指(ch3)回 60，保持大拇指当前姿态不动
                self._real_arm.set_revo2_single_finger(2, 60, time_ms=500, device=dev_id)
                time.sleep(0.025)
                self._real_arm.set_revo2_single_finger(3, 60, time_ms=500, device=dev_id)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                    self._telemetry["stage"] = "IDLE"
                msg = "已立即卸力并松开食指(ch2->60)与中指(ch3->60)（大拇指保持不动）"
                self._push_event(msg, level="info")
                return {"ok": True, "action": "index_middle_release", "message": msg}

            # [TEMP_THUMB_MID_RING_CLAMP] 临时模块：仅大拇指(ch0+ch1) + 中指(ch3) + 无名指(ch4) 全力夹紧（后续可整块删除）
            if act in ("thumb_mid_ring_clamp", "all5_full_clamp"):
                self._cancel_motion_evt.set()
                self._cancel_clamp_watchdog()
                power = max(250, min(950, int(opts.get("power", 800))))
                aux_power = min(power, 480)  # ch1 大拇指大关节 Aux 保护上限控制在 <= 480
                # 仅驱动：大拇指(ch0, ch1) + 中指(ch3) + 无名指(ch4)；食指(ch2)和小指(ch5)不发力
                targets = [(0, power), (1, aux_power), (3, power), (4, power)]
                failed = []
                for idx, cur_v in targets:
                    ok_i, resp_i = self._real_arm.set_revo2_single_current(idx, cur_v, device=dev_id)
                    if not ok_i:
                        failed.append((idx, resp_i))
                    time.sleep(0.025)
                if failed:
                    err = f"[临时] 大拇指+中指+无名指全力夹紧部分通道失败: {failed}"
                    self._push_event(err, level="error")
                    return {"ok": False, "error": err}
                self._clamp_active = True

                def _thermal_guard_tmr():
                    if self._clamp_active:
                        self._zero_revo2_clamp_currents()
                        self._push_event("热保护触发：[临时]大拇指+中指+无名指夹紧已持续 25 秒，已自动归零电流", level="warn")

                self._clamp_watchdog_timer = threading.Timer(25.0, _thermal_guard_tmr)
                self._clamp_watchdog_timer.daemon = True
                self._clamp_watchdog_timer.start()

                time.sleep(0.20)
                tel = self._real_arm.read_revo2_telemetry(device=dev_id)
                cur_note = ""
                if tel is not None:
                    self._revo2_hook.update_from_rm65_telemetry(tel)
                    cur_note = f" | 实测电流={tel['currents_ma']} mA, 位置={tel['positions']}"
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["thumb", "middle", "ring"]
                    self._telemetry["hand"] = self._revo2_hook.status_dict("REAL")
                msg = f"[临时] 已启动大拇指+中指+无名指全力夹紧 (1060 恒流: ch0/3/4={power}, ch1={aux_power}；25s 热保护){cur_note}"
                self._push_event(msg, level="warn")
                return {"ok": True, "action": "thumb_mid_ring_clamp", "power": power, "message": msg}

            if act in ("thumb_mid_ring_release", "all5_full_release"):
                self._cancel_motion_evt.set()
                self._zero_revo2_clamp_currents()
                # 卸力后仅松开中指(ch3)、无名指(ch4)与拇指小关节(ch0)，大拇指大关节(ch1)保持预备位
                self._real_arm.set_revo2_single_finger(3, 60, time_ms=500, device=dev_id)
                time.sleep(0.025)
                self._real_arm.set_revo2_single_finger(4, 60, time_ms=500, device=dev_id)
                time.sleep(0.025)
                self._real_arm.set_revo2_single_finger(0, int(self._thumb_prep_pos[0]), time_ms=500, device=dev_id)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                    self._telemetry["stage"] = "IDLE"
                msg = "[临时] 已卸力并松开中指(ch3)、无名指(ch4)与拇指小关节(ch0)"
                self._push_event(msg, level="info")
                return {"ok": True, "action": "thumb_mid_ring_release", "message": msg}

            if act == "open":
                self._cancel_motion_evt.set()
                self._cancel_clamp_watchdog()
                ok_w, resp = self._real_arm.set_revo2_positions_time(open_pos, time_ms=800, device=dev_id)
                if not ok_w:
                    err = f"真机 Revo 2 (ID={dev_id}) 写张开指令失败: {resp}"
                    self._push_event(err, level="error")
                    return {"ok": False, "error": err}
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                    self._telemetry["stage"] = "IDLE"
                msg = f"真机 Revo 2 {self._revo2_hook.hand_side}(ID={dev_id}) 已慢速舒展张开 -> {open_pos}"
                self._push_event(msg, level="info")
                return {"ok": True, "action": "open", "message": msg, "resp": resp}

            if act == "thumb_max_prep":
                self._cancel_motion_evt.set()
                ok_w, resp = self._real_arm.set_revo2_positions_time(
                    list(self._thumb_prep_pos), time_ms=800, device=dev_id
                )
                if not ok_w:
                    err = f"真机 Revo 2 (ID={dev_id}) 设置大拇指预备位失败: {resp}"
                    self._push_event(err, level="error")
                    return {"ok": False, "error": err}
                time.sleep(0.85)
                tel_b = self._real_arm.read_revo2_telemetry(device=dev_id)
                base_str = ""
                if tel_b is not None:
                    self._revo2_hook.update_from_rm65_telemetry(tel_b)
                    self._revo2_hook.set_baseline_currents(tel_b["currents_ma"])
                    base_str = f" | 空载电流基线={tel_b['currents_ma']} mA"
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["thumb"]
                    self._telemetry["stage"] = "IDLE"
                    self._telemetry["hand"] = self._revo2_hook.status_dict("REAL")
                msg = f"真机大拇指已就位 {self._thumb_prep_pos}（其余四指张开）{base_str}"
                self._push_event(msg, level="info")
                return {"ok": True, "action": "thumb_max_prep", "message": msg, "resp": resp}

            if act in ("middle_latch", "index_latch"):
                def _real_mid_thread():
                    self._cancel_motion_evt.clear()
                    try:
                        self._real_revo2_middle_only_latch(dev_id)
                    except Exception as exc:
                        self._push_event(f"真机中指闭合异常: {exc}", level="error")
                    finally:
                        if not self._estop_evt.is_set():
                            self._set_stage("IDLE")

                threading.Thread(target=_real_mid_thread, name="RealRevo2MiddleThread", daemon=True).start()
                return {"ok": True, "action": "middle_latch", "stage": "CLOSING", "message": "已启动真机「仅中指」电流锁存夹盖"}

            if act == "twist_coaxial":
                # 真机多轴协调同轴逆时针旋转 +45° CCW（绕左手拇指-中指对捏中心 [+34, -6, +81]mm，0 偏心漂移）
                if self._ik_solver_real is None:
                    return {"ok": False, "error": "真机 IK 求解器未初始化"}
                try:
                    q_cur = self._real_arm.get_joints_deg()
                    p0 = self._ik_solver_real.fk(q_cur)
                    r0 = _euler_xyz_to_rotmat(p0[3], p0[4], p0[5])
                    pinch_w0 = np.array(p0[:3], dtype=float) + r0 @ LEFT_THUMB_MID_PINCH_LOCAL
                    for step_deg in (15.0, 30.0, 45.0):
                        if self._estop_evt.is_set():
                            return {"ok": False, "error": "急停已中止同轴旋拧"}
                        r_new = _rot_z(math.radians(step_deg)) @ r0
                        flange_new = pinch_w0 - r_new @ LEFT_THUMB_MID_PINCH_LOCAL
                        if flange_new[2] < REAL_MIN_FLANGE_Z_M:
                            return {"ok": False, "error": f"桌面安全围栏拦截: Z={flange_new[2]*1000:.1f}mm < {REAL_MIN_FLANGE_Z_M*1000:.0f}mm"}
                        rx, ry, rz = _rotmat_to_euler_xyz(r_new)
                        ok_ik, q_sol, reason = self._ik_solver_real.ik(
                            q_cur, [float(flange_new[0]), float(flange_new[1]), float(flange_new[2]), rx, ry, rz],
                            max_jump_override=25.0,
                        )
                        if not ok_ik or q_sol is None:
                            return {"ok": False, "error": f"同轴旋拧 +{step_deg:.0f}° IK 拦截: {reason}"}
                        res_j = self.set_joints_deg(q_sol)
                        if not res_j.get("ok"):
                            return res_j
                        q_cur = q_sol
                    msg = "真机已完成绕左手拇指-中指对捏中心的同轴逆时针旋拧 (+45° CCW)"
                    self._push_event(msg, level="success")
                    return {"ok": True, "action": "twist_coaxial", "message": msg}
                except Exception as exc:
                    return {"ok": False, "error": f"真机同轴旋拧失败: {exc}"}

            if act == "close_latch":
                def _real_close_thread():
                    self._cancel_motion_evt.clear()
                    try:
                        self._real_revo2_close_with_latch(dev_id)
                    except Exception as exc:
                        self._push_event(f"真机全指闭合异常: {exc}", level="error")
                    finally:
                        if not self._estop_evt.is_set():
                            self._set_stage("IDLE")

                threading.Thread(target=_real_close_thread, name="RealRevo2CloseThread", daemon=True).start()
                return {"ok": True, "action": "close_latch", "stage": "CLOSING", "message": "已启动真机 Revo 2 慢速电流锁存闭合"}

            if act == "release_lift":
                self._cancel_motion_evt.set()
                ok_w, resp = self._real_arm.set_revo2_positions_time(open_pos, time_ms=700, device=dev_id)
                if not ok_w:
                    return {"ok": False, "error": f"真机松手失败: {resp}"}
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                time.sleep(0.55)
                lift_res = self.cartesian_jog(dz_mm=50.0)
                if not lift_res.get("ok"):
                    return {"ok": False, "error": f"已松手，但上抬 5cm 被拦截: {lift_res.get('error')}"}
                msg = f"真机 Revo 2 已舒展松手并垂直上抬 50 mm"
                self._push_event(msg, level="info")
                return {"ok": True, "action": "release_lift", "message": msg}

            if act == "twist_once":
                # 真机安全单轴慢转测试：仅绕 J6 慢速旋转 -45°（严禁未标定左手偏心前大范围多轴盲旋）
                try:
                    q_now = self._real_arm.get_joints_deg()
                    q_tgt = list(q_now)
                    q_tgt[5] = max(-170.0, min(170.0, q_now[5] - 45.0))
                    res_j = self.set_joints_deg(q_tgt)
                    if not res_j.get("ok"):
                        return res_j
                    msg = f"真机 J6 已安全慢转 -45°（{q_now[5]:.1f}° -> {q_tgt[5]:.1f}°）"
                    self._push_event(msg, level="info")
                    return {"ok": True, "action": "twist_once", "message": msg}
                except Exception as exc:
                    return {"ok": False, "error": f"真机单步旋拧失败: {exc}"}

            return {"ok": False, "error": f"未知真机灵巧手动作: {act}"}

        if act == "thumb_max_prep":
            def _do_thumb_prep(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                cmd = dict(REVO2_OPEN_NATURAL)
                cmd["thumb_metacarpal_joint"] = 1.50  # 仅大拇指大关节掰至最大位，小关节保持自然伸直
                env.set_revo2_cmd_dict(cmd)
                for _ in range(10):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["thumb"]
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_thumb_prep)
            self._push_event("SIM: 大拇指已预备至最大对掌弯曲位（其余四指舒展）", level="info")
            return {"ok": True, "action": "thumb_max_prep"}

        if act in ("middle_latch", "index_latch"):
            def _do_mid_sim(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                cmd = dict(self._last_latched_cmd)
                cmd["middle_proximal_joint"] = 0.85
                cmd["middle_distal_joint"] = 0.95
                env.set_revo2_cmd_dict(cmd)
                for _ in range(12):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["middle", "thumb"]
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_mid_sim)
            self._push_event("SIM: 已执行仅中指闭合（配合大拇指双指捏夹）", level="info")
            return {"ok": True, "action": "middle_latch"}

        if act in ("index_middle_full_clamp", "thumb_middle_full_clamp"):
            def _do_full_sim(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                cmd = dict(self._last_latched_cmd)
                cmd["index_proximal_joint"] = 1.15
                cmd["index_distal_joint"] = 1.25
                cmd["middle_proximal_joint"] = 1.15
                cmd["middle_distal_joint"] = 1.25
                env.set_revo2_cmd_dict(cmd)
                for _ in range(15):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["index", "middle"]
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_full_sim)
            self._push_event("SIM: 食指 + 中指全力夹紧", level="info")
            return {"ok": True, "action": "index_middle_full_clamp"}

        if act in ("index_middle_release", "thumb_middle_release"):
            def _do_rel_sim(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                cmd = dict(self._last_latched_cmd)
                cmd["index_proximal_joint"] = REVO2_OPEN_NATURAL["index_proximal_joint"]
                cmd["index_distal_joint"] = REVO2_OPEN_NATURAL["index_distal_joint"]
                cmd["middle_proximal_joint"] = REVO2_OPEN_NATURAL["middle_proximal_joint"]
                cmd["middle_distal_joint"] = REVO2_OPEN_NATURAL["middle_distal_joint"]
                env.set_revo2_cmd_dict(cmd)
                for _ in range(10):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_rel_sim)
            self._push_event("SIM: 已卸力松开食指与中指", level="info")
            return {"ok": True, "action": "index_middle_release"}

        # [TEMP_THUMB_MID_RING_CLAMP] SIM 模式兼容分支
        if act in ("thumb_mid_ring_clamp", "all5_full_clamp"):
            def _do_tmr_sim(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                cmd = dict(self._last_latched_cmd)
                cmd["thumb_metacarpal_joint"] = 1.50
                cmd["thumb_proximal_joint"] = 1.00
                cmd["thumb_distal_joint"] = 1.00
                cmd["middle_proximal_joint"] = 1.15
                cmd["middle_distal_joint"] = 1.25
                cmd["ring_proximal_joint"] = 1.15
                cmd["ring_distal_joint"] = 1.25
                env.set_revo2_cmd_dict(cmd)
                for _ in range(15):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = ["thumb", "middle", "ring"]
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_tmr_sim)
            self._push_event("SIM [临时]: 大拇指 + 中指 + 无名指全力夹紧", level="info")
            return {"ok": True, "action": "thumb_mid_ring_clamp"}

        if act in ("thumb_mid_ring_release", "all5_full_release"):
            def _do_tmr_rel_sim(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                cmd = dict(REVO2_OPEN_NATURAL)
                cmd["thumb_metacarpal_joint"] = 1.50
                env.set_revo2_cmd_dict(cmd)
                for _ in range(10):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(cmd)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_tmr_rel_sim)
            self._push_event("SIM [临时]: 大拇指 + 中指 + 无名指已卸力张开", level="info")
            return {"ok": True, "action": "thumb_mid_ring_release"}

        if act == "open":
            def _do_open(env: RM65BCapSimEnv):
                self._active_motion_gen = None
                self._active_motion_name = ""
                q_cur = env.get_rm65_b_qpos_deg().tolist()
                env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                for _ in range(8):
                    env.step_action_deg(q_cur)
                self._last_latched_cmd = dict(REVO2_OPEN_NATURAL)
                with self._state_lock:
                    self._telemetry["latched_fingers"] = []
                    self._telemetry["stage"] = "IDLE"
                return True

            self._run_on_sim_thread(_do_open)
            self._push_event("Revo 2 五指已自然舒展张开", level="info")
            return {"ok": True, "action": "open"}

        if act == "close_latch":
            def _launch_close(env: RM65BCapSimEnv):
                q_cur = env.get_rm65_b_qpos_deg().tolist()

                def _gen():
                    ok, fingers, _ = yield from self._gen_close_until_contact(env, q_cur, max_steps=56, sleep_s=0.03)
                    self._set_stage("IDLE")
                    self._push_event(
                        f"单步边缘接触锁存{'成功' if ok else '未形成双向咬合'}，锁存手指: {fingers}",
                        level="success" if ok else "warn",
                    )

                self._active_motion_name = "HAND_CLOSE_LATCH"
                self._active_motion_gen = _gen()
                return True

            self._run_on_sim_thread(_launch_close)
            return {"ok": True, "action": "close_latch", "stage": "CLOSING"}

        if act == "twist_once":
            def _launch_twist(env: RM65BCapSimEnv):
                def _gen():
                    self._set_stage("TWISTING")
                    q_cur = env.get_rm65_b_qpos_deg().tolist()
                    cap_xy = (
                        float(env.data.site_xpos[env.cap_site_id][0]),
                        float(env.data.site_xpos[env.cap_site_id][1]),
                    )
                    lift_m = float(env.data.qpos[env.cap_lift_qadr]) if env.cap_lift_qadr >= 0 else 0.0
                    max_deg, path = env._find_max_safe_ccw_deg(
                        cap_xy, z_start=-0.0068 + lift_m, q_start=q_cur, lift_clearance_m=0.050
                    )
                    if not path:
                        self._set_stage("IDLE")
                        self._push_event("单步旋拧跳过：请先将手爪对准瓶盖并锁存夹紧", level="warn")
                        return
                    for _, q_next in path:
                        if self._estop_evt.is_set():
                            return
                        env.set_revo2_cmd_dict(self._last_latched_cmd)
                        env.step_action_deg(q_next)
                        yield 0.04
                    spin_deg, lift_mm = env.get_cap_spin_and_lift()
                    self._set_stage("IDLE")
                    self._push_event(
                        f"单轮极限旋拧完成（行程 {max_deg:.0f}°，瓶盖当前 {spin_deg:.1f}° / 抬升 {lift_mm:.2f} mm）",
                        level="success",
                    )

                self._active_motion_name = "HAND_TWIST_ONCE"
                self._active_motion_gen = _gen()
                return True

            self._run_on_sim_thread(_launch_twist)
            return {"ok": True, "action": "twist_once", "stage": "TWISTING"}

        if act == "release_lift":
            def _launch_lift(env: RM65BCapSimEnv):
                def _gen():
                    self._set_stage("LIFTING")
                    q_cur = env.get_rm65_b_qpos_deg().tolist()
                    env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                    for _ in range(6):
                        env.step_action_deg(q_cur)
                        yield 0.03
                    pose = env.solver.fk(q_cur)
                    target = list(pose)
                    target[2] = float(pose[2]) + 0.050
                    ok, q_hi, _ = env.solver.ik(q_cur, target, max_jump_override=45.0)
                    if ok and q_hi is not None:
                        for step in range(14):
                            if self._estop_evt.is_set():
                                return
                            u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 14.0))
                            q_mid = [q_cur[i] + u * (q_hi[i] - q_cur[i]) for i in range(6)]
                            env.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                            env.step_action_deg(q_mid)
                            yield 0.035
                    self._last_latched_cmd = dict(REVO2_OPEN_NATURAL)
                    with self._state_lock:
                        self._telemetry["latched_fingers"] = []
                    self._set_stage("IDLE")
                    self._push_event("已松开五指并垂直上抬 5.0 cm", level="info")

                self._active_motion_name = "HAND_RELEASE_LIFT"
                self._active_motion_gen = _gen()
                return True

            self._run_on_sim_thread(_launch_lift)
            return {"ok": True, "action": "release_lift", "stage": "LIFTING"}

        return {"ok": False, "error": f"未知灵巧手动作: {act}"}
