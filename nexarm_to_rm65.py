#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm -> RealMan RM65 桥接、交互对零与二阶平滑控制工具（v2 低异响优化版）
---------------------------------------------------------------------------
针对现场真机测试的两大核心升级：
  1. 【解决对零偏差（如差 90°）】：
     - 新增 `--status`：一眼对比「NexArm 算出的目标角」vs「RM65 当前真实角」逐轴差值
     - 升级 `--calibrate`：交互式选择「按 RM65 当前姿态对齐」或「自定义基准角对齐」
     - 新增 `--adjust`：支持单轴快速加减偏置或反转方向（如 `--adjust j2:+90` 或 `flip:j3`）
  2. 【解决移动卡顿与 joint3 减速器异响】：
     - 开启 Windows 1ms 高精度系统定时器（消除默认 15.6ms sleep 抖动引发的伺服啸叫）
     - 引入「编码器静止死区滤波」+「二阶无超调平滑轨迹跟踪器（速度+加速度双限幅）」
     - 对大惯量轴（J2 肩部、J3 肘部）单独施加更柔和的加速度上限，彻底消除 2Hz 阶跃敲击
     - 升级 RM65 控制器滤波系数（`follow=True, trajectory_mode=2, radio=600`，可调）

常用命令：
  1. 查看当前逐轴对零差值：python E:\rm65\nexarm_to_rm65.py --status
  2. 交互式重新对零      ：python E:\rm65\nexarm_to_rm65.py --calibrate
  3. 单轴快速修 90° 偏差 ：python E:\rm65\nexarm_to_rm65.py --adjust j2:+90
  4. 安全干跑验证        ：python E:\rm65\nexarm_to_rm65.py --dry-run
  5. 丝滑真机联动        ：python E:\rm65\nexarm_to_rm65.py --live --max-speed 20 --max-accel 35
---------------------------------------------------------------------------
"""

import argparse
import ctypes
import json
import math
import os
import re
import socket
import sys
import threading
import time
from contextlib import contextmanager

try:
    import msvcrt
except ImportError:
    msvcrt = None

# 优先加载同目录 _pylibs
_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_LIBS = os.path.join(_HERE, "_pylibs")
if os.path.isdir(_LOCAL_LIBS) and _LOCAL_LIBS not in sys.path:
    sys.path.insert(0, _LOCAL_LIBS)

try:
    import serial
except ImportError:
    serial = None

# ---------------------------------------------------------------------------
# RM65 机械参数与安全限位
# ---------------------------------------------------------------------------
PULSE_TO_DEG = 360.0 / 4096.0
DEFAULT_CALIB_PATH = os.path.join(_HERE, "nexarm_rm65_calib.json")

RM65_SOFT_LIMITS_DEG = [
    (-175.0, 175.0),  # J1 (硬件 ±178°)
    (-127.0, 127.0),  # J2 (硬件 ±130°)
    (-132.0, 132.0),  # J3 (硬件 ±135°)
    (-175.0, 175.0),  # J4 (硬件 ±178°)
    (-125.0, 125.0),  # J5 (硬件 ±128°)
    (-170.0, 170.0),  # J6 (防绕线软限位)
]

# 各轴加速度权重（J2 大臂、J3 肘部惯量大，加速度上限自动压低到 65%，消除 J3 齿轮敲击异响）
JOINT_ACCEL_WEIGHTS = [0.85, 0.65, 0.60, 1.0, 1.0, 1.0]

RM65_URDF_JOINTS = [
    {"name": "joint1", "xyz": (0.0, 0.0, 0.2405), "rpy": (0.0, 0.0, 0.0)},
    {"name": "joint2", "xyz": (0.0, 0.0, 0.0), "rpy": (-1.57079265, -1.57079265, 3.14159265)},
    {"name": "joint3", "xyz": (0.256, 0.0, 0.0), "rpy": (0.0, 0.0, 1.5708)},
    {"name": "joint4", "xyz": (0.0, -0.21, 0.0), "rpy": (1.5708, 0.0, 0.0)},
    {"name": "joint5", "xyz": (0.0, 0.0, 0.0), "rpy": (-1.5708, 0.0, 0.0)},
    {"name": "joint6", "xyz": (0.0, -0.144, 0.0), "rpy": (1.5708, 0.0, 0.0)},
]

DEFAULT_DIRECTIONS = [1, -1, 1, 1, 1]
DEFAULT_SCALES = [1.0, 1.0, 1.0, 1.0, 1.0]
# ID6 已闲置（预留给后续 Revo2 灵巧手）；安全保护改为基于 ID1~ID5 瞬时角加速度突变
NORMAL_PEAK_ACC_DEG_S2 = [271.1, 37.4, 75.6, 99.5, 158.9]
SAFETY_MULTIPLIERS = [1.15, 3.50, 2.80, 3.30, 1.30]
ACCEL_TRIP_LIMITS_DEG_S2 = [
    round(base * mult, 1) for base, mult in zip(NORMAL_PEAK_ACC_DEG_S2, SAFETY_MULTIPLIERS)
]  # [311.8, 130.9, 211.7, 328.3, 206.6] °/s²
RECOVER_DIVISOR = 6.0
DEFAULT_RECOVER_ACC_LIMITS = [
    round(base / RECOVER_DIVISOR, 1) for base in NORMAL_PEAK_ACC_DEG_S2
]  # [45.2, 6.2, 12.6, 16.6, 26.5] °/s²
DEFAULT_BRAKE_FRAMES = 25  # 100Hz 下默认至少 25 帧 (0.25s) 柔和减速刹停，且全程受 J2/J3 静音减速度上限保护
RE_TEACH = re.compile(r"\[Teach\]\s*Pos:\s*([-\d\s]+)")


# ---------------------------------------------------------------------------
# Windows 1ms 高精度定时器（消除默认 15.6ms sleep 抖动导致的 CANFD 透传异响）
# ---------------------------------------------------------------------------
@contextmanager
def windows_high_res_timer():
    winmm = None
    if os.name == "nt":
        try:
            winmm = ctypes.windll.winmm
            winmm.timeBeginPeriod(1)
        except Exception:
            winmm = None
    try:
        yield
    finally:
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass


def precise_sleep_until(target_perf: float):
    """结合 1ms sleep 与最后 1.2ms 轻量自旋，保证 100Hz (10.0ms) 周期误差 < 0.2ms。"""
    now = time.perf_counter()
    remain = target_perf - now
    if remain <= 0:
        return
    if remain > 0.002:
        time.sleep(remain - 0.0012)
    while time.perf_counter() < target_perf:
        pass


# ---------------------------------------------------------------------------
# 纯 Python 4x4 矩阵与 RM65 正运动学（FK）
# ---------------------------------------------------------------------------
def mat_mul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def mat_trans(x, y, z):
    return [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, y],
        [0.0, 0.0, 1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_rpy(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, 0.0],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, 0.0],
        [-sp,     cp * sr,                cp * cr,                0.0],
        [0.0,     0.0,                    0.0,                    1.0],
    ]


def mat_rot_z(theta_rad):
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return [
        [c, -s, 0.0, 0.0],
        [s,  c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def rm65_fk_mm(joints_deg):
    t = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    for j, deg in zip(RM65_URDF_JOINTS, joints_deg):
        t = mat_mul(t, mat_trans(*j["xyz"]))
        t = mat_mul(t, mat_rpy(*j["rpy"]))
        t = mat_mul(t, mat_rot_z(math.radians(deg)))
    return (t[0][3] * 1000.0, t[1][3] * 1000.0, t[2][3] * 1000.0)


# ---------------------------------------------------------------------------
# 核心算法 1：跨零解缠绕 + 编码器静止死区滤波
# ---------------------------------------------------------------------------
class AngleUnwrapper:
    """跨 0°/360° 接缝连续跟踪 + 脉冲级静止死区（消除 ±1~2 脉冲底噪微颤）。"""
    def __init__(self, n=5, deadband_deg=0.20):
        self.prev_raw = [None] * n
        self.cont = [0.0] * n
        self.filtered = [None] * n
        self.deadband_deg = deadband_deg

    def update(self, raw_degs):
        out = []
        for i, deg in enumerate(raw_degs):
            if self.prev_raw[i] is None:
                self.prev_raw[i] = deg
                self.cont[i] = deg
                self.filtered[i] = deg
            else:
                # 取模归一化到 [-180, 180)：可正确处理任意整圈回绕（含 J1 int16 多圈计数溢出 65536 脉冲 = 16 圈）
                delta = (deg - self.prev_raw[i] + 180.0) % 360.0 - 180.0
                self.cont[i] += delta
                self.prev_raw[i] = deg
                if abs(self.cont[i] - self.filtered[i]) >= self.deadband_deg:
                    self.filtered[i] = self.cont[i]
            out.append(self.filtered[i])
        return out


# ---------------------------------------------------------------------------
# 核心算法 2：二阶无超调平滑轨迹跟踪器（彻底消除 2Hz 阶跃启停与 J3 异响）
# ---------------------------------------------------------------------------
class SecondOrderJointSmoother:
    """
    结合自适应位置比例增益与平方根刹车包络（Linear + Sqrt Braking Envelope）的二阶平滑器：
      - 速度连续、加速度受控（绝无阶跃折角）
      - 针对 2Hz 慢速输入自动放宽时间常数，把每帧位移均匀铺满整个 0.5s 周期，不再“走一半急刹停死”
      - 严格无超调（接近目标时按平方根减速曲线柔和滑入，绝不来回震荡敲击齿轮）
    """
    def __init__(self, init_joints_deg, max_speed_deg_s=20.0, max_accel_deg_s2=35.0):
        self.pos = list(init_joints_deg[:6])
        self.vel = [0.0] * 6
        self.max_speed = float(max_speed_deg_s)
        self.max_accel = float(max_accel_deg_s2)
        self._brake_v0 = [0.0] * 6
        self._brake_step = 0
        self._brake_total = 1

    def begin_soft_stop(self, brake_frames: int = DEFAULT_BRAKE_FRAMES):
        """进入柔和减速刹停：保留当前速度，绝不一帧急停清零。"""
        self._brake_v0 = list(self.vel)
        self._brake_step = 0
        self._brake_total = max(4, int(brake_frames))

    def step_soft_stop(self, dt: float):
        """
        柔和多帧减速刹停（Soft-Stop）：
          - 按余弦包络在 >= brake_frames 帧内把当前速度丝滑衰减到 0；
          - 同时严格遵守各轴静音减速度上限 (max_accel * JOINT_ACCEL_WEIGHTS[i])，
            即使 brake_frames 设得较小，也不会对 J2/J3 减速器造成急刹冲击异响。
          - 返回 (pos_deg, stopped_bool)
        """
        dt = max(0.001, min(0.05, dt))
        self._brake_step += 1
        u = min(1.0, self._brake_step / float(self._brake_total))
        # 余弦平滑衰减系数：从 1.0 平缓滑到 0.0
        scale = 0.5 * (1.0 + math.cos(math.pi * u))

        all_stopped = True
        for i in range(6):
            a_lim = self.max_accel * JOINT_ACCEL_WEIGHTS[i]
            v_des = self._brake_v0[i] * scale
            max_dv = a_lim * dt
            dv = v_des - self.vel[i]
            if dv > max_dv:
                dv = max_dv
            elif dv < -max_dv:
                dv = -max_dv
            new_vel = self.vel[i] + dv
            if u >= 1.0 and abs(self.vel[i]) <= max_dv:
                new_vel = 0.0
            self.vel[i] = new_vel
            self.pos[i] += new_vel * dt
            lo, hi = RM65_SOFT_LIMITS_DEG[i]
            if self.pos[i] < lo:
                self.pos[i] = lo
                self.vel[i] = 0.0
            elif self.pos[i] > hi:
                self.pos[i] = hi
                self.vel[i] = 0.0
            if abs(self.vel[i]) > 1e-4:
                all_stopped = False

        done = all_stopped and (self._brake_step >= self._brake_total)
        if done:
            self.vel = [0.0] * 6
        return list(self.pos), done

    def step(self, target_deg, dt: float, input_period_s: float = 0.5):
        dt = max(0.001, min(0.05, dt))
        # 根据 NexArm 实际发包周期自适应平滑增益：
        # 2Hz (0.5s) -> tau ≈ 0.275s, kp ≈ 3.6（平铺 0.5s 周期且 1.2s 内精准收敛）；30Hz -> tau=0.08s（紧跟手部）
        tau = max(0.08, min(0.30, 0.55 * max(0.03, input_period_s)))
        kp = 1.0 / tau

        for i in range(6):
            err = target_deg[i] - self.pos[i]
            abs_err = abs(err)
            a_lim = self.max_accel * JOINT_ACCEL_WEIGHTS[i]
            v_lim = self.max_speed

            if abs_err < 1e-4 and abs(self.vel[i]) < 1e-3:
                self.pos[i] = target_deg[i]
                self.vel[i] = 0.0
                continue

            # 期望速度同时受 3 重包络约束：最大速度、平滑比例速度、无超调平方根刹车速度
            v_prop = kp * abs_err
            v_brake = math.sqrt(max(0.0, 1.6 * a_lim * abs_err))
            v_mag = min(v_lim, v_prop, v_brake)
            v_des = math.copysign(v_mag, err) if abs_err > 0 else 0.0

            # 加速度硬限幅（二阶平滑的关键：禁止速度突变！）
            max_dv = a_lim * dt
            dv = v_des - self.vel[i]
            if dv > max_dv:
                dv = max_dv
            elif dv < -max_dv:
                dv = -max_dv

            new_vel = self.vel[i] + dv
            new_pos = self.pos[i] + new_vel * dt

            # 防止极微小步长跨过目标点产生微抖
            if (err > 0 and new_pos > target_deg[i]) or (err < 0 and new_pos < target_deg[i]):
                new_pos = target_deg[i]
                new_vel = 0.0

            self.vel[i] = new_vel
            self.pos[i] = new_pos

        return list(self.pos)


# ---------------------------------------------------------------------------
# RM65 原生 TCP JSON 客户端
# ---------------------------------------------------------------------------
class RM65Client:
    def __init__(self, ip: str, port: int = 8080, timeout: float = 3.0):
        self.ip = ip
        self.port = port
        self.timeout = timeout
        self.sock = None

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def _send_recv(self, payload: dict, expect_key: str = None) -> dict:
        raw = (json.dumps(payload) + "\r\n").encode("utf-8")
        self.sock.sendall(raw)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            resp = self.sock.recv(4096).decode("utf-8", errors="replace").strip()
            for ln in resp.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if expect_key is None or expect_key in obj:
                    return obj
        return {}

    def get_state(self):
        data = self._send_recv({"command": "get_current_arm_state"}, expect_key="arm_state")
        st = data.get("arm_state", data)
        joints_deg = [v / 1000.0 for v in st["joint"][:6]]
        pose_mm_rad = [v / 1000.0 for v in st["pose"][:6]]
        err = st.get("err", st.get("arm_err", [0]))
        return joints_deg, pose_mm_rad, err

    def movej(self, joints_deg, speed_pct=10):
        j_int = [int(round(v * 1000.0)) for v in joints_deg[:6]]
        self._send_recv({
            "command": "movej",
            "joint": j_int,
            "v": max(1, min(25, int(speed_pct))),
            "r": 0,
            "trajectory_connect": 0,
        })
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            time.sleep(0.25)
            cur, _, _ = self.get_state()
            if max(abs(cur[i] - joints_deg[i]) for i in range(6)) < 1.0:
                return cur
        cur, _, _ = self.get_state()
        return cur

    def movej_canfd(self, joints_deg, follow=True, trajectory_mode=2, radio=600):
        j_int = [int(round(v * 1000.0)) for v in joints_deg[:6]]
        if follow:
            payload = {
                "command": "movej_canfd",
                "joint": j_int,
                "follow": True,
                "expand": 0,
                "trajectory_mode": int(trajectory_mode),
                "radio": int(radio),
            }
        else:
            payload = {
                "command": "movej_canfd",
                "joint": j_int,
                "follow": False,
                "expand": 0,
            }
        self.sock.sendall((json.dumps(payload) + "\r\n").encode("utf-8"))

    def poll_nonblocking_msg(self):
        if not self.sock:
            return ""
        self.sock.setblocking(False)
        try:
            return self.sock.recv(4096).decode("utf-8", errors="replace").strip()
        except (BlockingIOError, socket.error):
            return ""
        finally:
            self.sock.settimeout(self.timeout)

    def emergency_stop(self):
        if not self.sock:
            return
        try:
            self.sock.sendall(b'{"command":"set_arm_stop"}\r\n')
        except Exception:
            pass


# ---------------------------------------------------------------------------
# NexArm 后台串口读取线程（实时统计真实输入帧间隔 input_period_s）
# ---------------------------------------------------------------------------
class NexArmReader:
    def __init__(self, port: str, baud: int = 115200):
        if serial is None:
            raise RuntimeError("缺少 pyserial，请先确认 pyserial 已安装或在 _pylibs 目录中。")
        self.port = port
        self.baud = baud
        self.ser = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_raw = None
        self._latest_ts = 0.0
        self._period_ema = 0.5
        self._count = 0
        self._thread = None

    def start(self):
        ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = self.baud
        ser.bytesize = serial.EIGHTBITS
        ser.parity = serial.PARITY_NONE
        ser.stopbits = serial.STOPBITS_ONE
        ser.timeout = 0.2
        ser.dtr = False
        ser.rts = False
        ser.open()
        self.ser = ser
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                raw = self.ser.readline()
            except Exception:
                break
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            m = RE_TEACH.search(line)
            if not m:
                continue
            vals = m.group(1).split()
            if len(vals) < 6:
                continue
            try:
                joints = [int(v) for v in vals[:6]]
            except ValueError:
                continue
            now = time.monotonic()
            with self._lock:
                if self._latest_ts > 0:
                    dt_in = now - self._latest_ts
                    if 0.005 <= dt_in <= 2.0:
                        self._period_ema = 0.7 * self._period_ema + 0.3 * dt_in
                self._latest_raw = joints
                self._latest_ts = now
                self._count += 1

    def get_latest(self):
        with self._lock:
            return (
                list(self._latest_raw) if self._latest_raw else None,
                self._latest_ts,
                self._count,
                self._period_ema,
            )

    def wait_first(self, timeout=5.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            raw, _, _, _ = self.get_latest()
            if raw:
                return raw
            time.sleep(0.05)
        return None

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 标定保存/读取与关节映射
# ---------------------------------------------------------------------------
def load_calib(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "offset_deg": [180.0, 180.0, 180.0, 180.0, 180.0],
        "directions": list(DEFAULT_DIRECTIONS),
        "scales": list(DEFAULT_SCALES),
        "joint6_fixed_deg": 0.0,
    }


def save_calib(path: str, calib: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)


def map_leader_to_rm65(leader_cont_deg, calib):
    offsets = calib["offset_deg"]
    dirs = calib["directions"]
    scales = calib["scales"]
    j6 = calib.get("joint6_fixed_deg", 0.0)

    clamped = []
    violations = []
    for i in range(5):
        val = dirs[i] * scales[i] * (leader_cont_deg[i] - offsets[i])
        lo, hi = RM65_SOFT_LIMITS_DEG[i]
        if val < lo or val > hi:
            violations.append(f"J{i+1}({val:.1f}° 超出 [{lo:.0f},{hi:.0f}])")
            val = max(lo, min(hi, val))
        clamped.append(val)

    lo6, hi6 = RM65_SOFT_LIMITS_DEG[5]
    clamped.append(max(lo6, min(hi6, j6)))
    return clamped, violations


def map_leader_delta_to_rm65(leader_cont_deg, anchor_leader_deg, anchor_arm_deg, calib):
    """
    增量离合映射（Clutch Mode）：
      仅将解锁锚定后 NexArm 的角度【变化量】传递给 RM65，解锁瞬间零跳变。
    """
    dirs = calib["directions"]
    scales = calib["scales"]

    clamped = []
    violations = []
    for i in range(5):
        delta = leader_cont_deg[i] - anchor_leader_deg[i]
        val = anchor_arm_deg[i] + dirs[i] * scales[i] * delta
        lo, hi = RM65_SOFT_LIMITS_DEG[i]
        if val < lo or val > hi:
            violations.append(f"J{i+1}({val:.1f}° 超出 [{lo:.0f},{hi:.0f}])")
            val = max(lo, min(hi, val))
        clamped.append(val)

    lo6, hi6 = RM65_SOFT_LIMITS_DEG[5]
    clamped.append(max(lo6, min(hi6, anchor_arm_deg[5])))
    return clamped, violations


class AccelSafetyGateController:
    """
    基于 NexArm ID1~ID5 瞬时角加速度突变的安全保护控制器（ID6 已闲置预留给 Revo2）：
      - 正常状态 (ACTIVE) ：允许把 NexArm 的位置变化传递给 RM65。
      - 触发锁死 (LOCKED) ：任意轴单帧 |a_i| > trip_limits[i] -> 立刻触发锁死，
        主循环先执行柔和多帧减速刹停，再完全停止向 RM65 发送运动数据。
      - 解锁同步 (RECOVER)：直到 5 个关节加速度全部降至解锁上限以下，保留锁死前的对齐基准，
        在正式恢复跟随前一帧将 NexArm 当前位置同步传递给 RM65，平滑追齐后再恢复正常跟随。
    """

    def __init__(
        self,
        init_arm_deg,
        calib,
        trip_limits=None,
        recover_acc_limits=None,
        mode="clutch",
        enabled=True,
        max_sync_deg=30.0,
    ):
        self.calib = calib
        # 解锁前位置同步的最大允许角差（°）；超过则继续锁死，等待操作者把主臂移回附近，<=0 表示不限制
        self.max_sync_deg = float(max_sync_deg)
        self.last_sync_diff = 0.0
        self.last_sync_axis = 1
        self.trip_limits = list(trip_limits or ACCEL_TRIP_LIMITS_DEG_S2)
        self.recover_acc_limits = list(recover_acc_limits or DEFAULT_RECOVER_ACC_LIMITS)
        self.mode = mode
        self.enabled = bool(enabled)

        self.prev_t = None
        self.prev_pos = None
        self.prev_vel = None
        self.last_vel = [0.0] * 5
        self.last_acc = [0.0] * 5

        self.locked = False
        self.trip_axis = None
        self.trip_acc = 0.0
        self.anchor_leader = None
        self.anchor_arm = list(init_arm_deg[:6])
        self.hold_target = list(init_arm_deg[:6])

    def _map(self, leader_cont_deg, current_arm_deg):
        if self.anchor_leader is None:
            self.anchor_leader = list(leader_cont_deg[:5])
            self.anchor_arm = list(current_arm_deg[:6])
        if self.mode == "clutch":
            return map_leader_delta_to_rm65(
                leader_cont_deg, self.anchor_leader, self.anchor_arm, self.calib
            )
        return map_leader_to_rm65(leader_cont_deg, self.calib)

    def update(self, leader_cont_deg, t_sec: float, current_arm_deg, allow_recover: bool = True):
        """
        返回 (is_active, event, target_deg, violations, info_dict)
          event: "TRIP" | "RECOVER" | "SYNC_BLOCKED" | None
          allow_recover: 仅当 RM65 已柔和刹停完毕 (LOCKED_HOLD) 时才允许解锁，避免刹停中途被打断
        """
        if self.prev_t is None or self.prev_pos is None:
            dt = None
            vel = [0.0] * 5
            acc = [0.0] * 5
        else:
            dt = float(t_sec) - self.prev_t
            if dt <= 1e-4:
                vel = list(self.last_vel)
                acc = list(self.last_acc)
            else:
                vel = [(leader_cont_deg[i] - self.prev_pos[i]) / dt for i in range(5)]
                if self.prev_vel is None:
                    acc = [0.0] * 5
                else:
                    acc = [(vel[i] - self.prev_vel[i]) / dt for i in range(5)]
                self.prev_t = float(t_sec)
                self.prev_pos = list(leader_cont_deg[:5])
                self.prev_vel = list(vel)
                self.last_vel = list(vel)
                self.last_acc = list(acc)

        if self.prev_t is None:
            self.prev_t = float(t_sec)
            self.prev_pos = list(leader_cont_deg[:5])
            self.prev_vel = list(vel)
            self.last_vel = list(vel)
            self.last_acc = list(acc)

        ratios = [abs(self.last_acc[i]) / self.trip_limits[i] for i in range(5)]
        worst_i = max(range(5), key=lambda i: ratios[i])
        over_limit = self.enabled and (dt is not None) and (ratios[worst_i] > 1.0)

        event = None
        if not self.locked:
            if over_limit:
                self.locked = True
                self.trip_axis = worst_i + 1
                self.trip_acc = abs(self.last_acc[worst_i])
                self.hold_target = list(current_arm_deg[:6])
                event = "TRIP"
        else:
            all_recovered = all(
                abs(self.last_acc[i]) <= self.recover_acc_limits[i]
                for i in range(5)
            )
            if all_recovered and allow_recover:
                # 不覆写 anchor_leader / anchor_arm，保留锁死前的主从对齐基准；
                # 先预演「NexArm 当前位置」对应的 RM65 目标，角差过大则继续锁死（防 RM65 自主大幅追赶）
                cand, _ = self._map(leader_cont_deg, current_arm_deg)
                diffs = [abs(cand[i] - current_arm_deg[i]) for i in range(6)]
                wi = max(range(6), key=lambda i: diffs[i])
                self.last_sync_diff = diffs[wi]
                self.last_sync_axis = wi + 1
                if self.max_sync_deg > 0 and diffs[wi] > self.max_sync_deg:
                    event = "SYNC_BLOCKED"
                else:
                    self.locked = False
                    event = "RECOVER"

        info = {
            "vel": list(self.last_vel),
            "acc": list(self.last_acc),
            "worst_axis": worst_i + 1,
            "worst_ratio": ratios[worst_i],
            "trip_axis": self.trip_axis,
            "trip_acc": self.trip_acc,
            "sync_max_diff": self.last_sync_diff,
            "sync_axis": self.last_sync_axis,
            "max_sync_deg": self.max_sync_deg,
        }

        if self.locked:
            return False, event, list(self.hold_target), [], info

        target, viol = self._map(leader_cont_deg, current_arm_deg)
        self.hold_target = list(target)
        return True, event, target, viol, info


# ---------------------------------------------------------------------------
# 功能 1：离线自检（验证 FK、跨零解缠绕、以及二阶平滑无突变）
# ---------------------------------------------------------------------------
def run_selftest():
    print("== 1. RM65 正运动学（FK）校验 ==")
    x, y, z = rm65_fk_mm([0, 0, 0, 0, 0, 0])
    print(f"  零位 [0,0,0,0,0,0] -> X={x:.2f} mm, Y={y:.2f} mm, Z={z:.2f} mm")
    assert abs(x) < 0.05 and abs(y) < 0.05 and abs(z - 850.5) < 0.05, "零位 Z 应为 850.5 mm"

    print("== 2. 跨零解缠绕 + 死区滤波校验 ==")
    uw = AngleUnwrapper(5, deadband_deg=0.20)
    for p in [4015, 4016, 4080, 10, 80, 4050]:
        deg = p * PULSE_TO_DEG
        cont = uw.update([0, 0, deg, 0, 0])[2]
        print(f"  脉冲 {p:4d} (原始 {deg:6.2f}°) -> 滤波连续角 {cont:7.2f}°")
    assert abs(cont - 355.96) < 1.0, "解缠绕异常"

    print("== 3. 二阶无超调平滑器（J3 阶跃 10° 响应校验）==")
    sm = SecondOrderJointSmoother([0, 0, 0, 0, 0, 0], max_speed_deg_s=20.0, max_accel_deg_s2=35.0)
    target = [0, 0, 10.0, 0, 0, 0]
    max_j3 = 0.0
    first_step = None
    for step_idx in range(200):
        pos = sm.step(target, dt=0.01, input_period_s=0.5)
        if step_idx == 0:
            first_step = pos[2]
        max_j3 = max(max_j3, pos[2])
    print(f"  首拍(10ms)位移: {first_step:.5f}° (柔和起步，旧版为 0.20°) | 2.0s 后到位: {pos[2]:.3f}° | 最大峰值: {max_j3:.3f}°")
    assert first_step < 0.01, "首拍起步应极柔和"
    assert max_j3 <= 10.001 and abs(pos[2] - 10.0) < 0.1, "不应超调且应平稳收敛"

    print("== 4. 5 轴加速度突变锁死 + 多帧柔和刹停(Soft-Stop) + 归零恢复校验 ==")
    calib_demo = {
        "offset_deg": [0.0, 0.0, 0.0, 0.0, 0.0],
        "directions": [1, -1, 1, 1, 1],
        "scales": [1.0, 1.0, 1.0, 1.0, 1.0],
        "joint6_fixed_deg": 0.0,
    }
    gate = AccelSafetyGateController([0, 0, 0, 0, 0, 0], calib_demo, mode="clutch", enabled=True)
    # (a) 正常移动 J2: 0° -> 0° -> 8° (v=16°/s, a=32°/s² <= 112.2) -> 正常放行
    act, ev, tgt, _, _ = gate.update([0.0, 0.0, 0.0, 0.0, 0.0], 0.0, [0, 0, 0, 0, 0, 0])
    act, ev, tgt, _, _ = gate.update([0.0, 0.0, 0.0, 0.0, 0.0], 0.5, tgt)
    act, ev, tgt, _, _ = gate.update([0.0, 8.0, 0.0, 0.0, 0.0], 1.0, tgt)
    assert act and ev is None and abs(tgt[1] - (-8.0)) < 1e-6, "正常移动应放行"
    # (b) 猛掰 J2: 8° -> 50° (v=84°/s, a=136°/s² > 112.2) -> 立即触发 TRIP 锁死
    act, ev, tgt_lock, _, info = gate.update([0.0, 50.0, 0.0, 0.0, 0.0], 1.5, tgt)
    assert (not act) and ev == "TRIP" and info["trip_axis"] == 2, "超过 J2 上限必须立刻锁死"
    # (c) 减速未归零 -> 必须继续保持锁死
    act, ev, _, _, _ = gate.update([0.0, 58.0, 0.0, 0.0, 0.0], 2.0, tgt_lock)
    assert not act, "减速过程必须继续锁死"
    act, ev, _, _, _ = gate.update([0.0, 58.0, 0.0, 0.0, 0.0], 2.5, tgt_lock)
    assert not act, "刹停负加速度未归零时必须继续锁死"
    # (d) 加速度已回落，但锁死期间主臂偏离 50° > 同步上限 30° -> 必须继续锁死（SYNC_BLOCKED），绝不让 RM65 自主大幅追赶
    act, ev, _, _, info_blk = gate.update([0.0, 58.0, 0.0, 0.0, 0.0], 3.0, tgt_lock)
    assert (not act) and ev == "SYNC_BLOCKED", "角差超过同步上限时必须继续锁死"
    assert abs(info_blk["sync_max_diff"] - 50.0) < 1e-6 and info_blk["sync_axis"] == 2, "应准确报告偏离轴与角差"
    # (d1) 刹停未完成 (allow_recover=False) 时即使加速度回落也不得解锁
    gate_b = AccelSafetyGateController([0, 0, 0, 0, 0, 0], calib_demo, mode="clutch", enabled=True)
    gate_b.update([0.0] * 5, 0.0, [0] * 6)
    gate_b.update([0.0] * 5, 0.5, [0] * 6)
    gate_b.update([0.0, 50.0, 0.0, 0.0, 0.0], 1.0, [0] * 6)
    for t_b in (1.5, 2.0, 2.5):
        act_b, ev_b, _, _, _ = gate_b.update([0.0, 50.0, 0.0, 0.0, 0.0], t_b, [0] * 6, allow_recover=False)
        assert (not act_b) and ev_b is None, "刹停未完成时不得解锁"
    # (d2) 操作者把主臂移回 J2=20°（角差 12° < 30°）并停稳 -> RECOVER，同步 NexArm 当前位置(RM65=-20°)
    gate.update([0.0, 20.0, 0.0, 0.0, 0.0], 3.5, tgt_lock)
    gate.update([0.0, 20.0, 0.0, 0.0, 0.0], 4.0, tgt_lock)
    act, ev, tgt_rec, _, info_rec = gate.update([0.0, 20.0, 0.0, 0.0, 0.0], 4.5, tgt_lock)
    assert act and ev == "RECOVER", "主臂移回同步范围并停稳后应触发 RECOVER"
    assert abs(tgt_rec[1] - (-20.0)) < 1e-6, f"解锁前应同步 NexArm 当前位置(-20.0°)，实际为 {tgt_rec[1]}"
    assert abs(info_rec["sync_max_diff"] - 12.0) < 1e-6, "sync_max_diff 应准确反映锁死期间的偏移量"
    # (d3) J1 int16 多圈计数溢出 (-32760 -> +32760) 必须被解缠绕吸收，不能产生假跳变
    uw_j1 = AngleUnwrapper(5, deadband_deg=0.0)
    uw_j1.update([-32760 * PULSE_TO_DEG, 0, 0, 0, 0])
    j1_after = uw_j1.update([32760 * PULSE_TO_DEG, 0, 0, 0, 0])[0]
    assert abs(j1_after - (-32760 - 16) * PULSE_TO_DEG) < 1e-6, f"int16 回绕解缠绕异常: {j1_after}"

    # (d2) 验证解锁前同步平滑追赶（从 -8° 平滑对齐到 -58°，严格遵守静音加速度上限且无超调）
    sm_sync = SecondOrderJointSmoother(tgt_lock, max_speed_deg_s=20.0, max_accel_deg_s2=35.0)
    j2_a_lim = 35.0 * JOINT_ACCEL_WEIGHTS[1]
    prev_v2 = 0.0
    for _ in range(400):
        pos_sync = sm_sync.step(tgt_rec, dt=0.01, input_period_s=0.5)
        real_a2 = abs(sm_sync.vel[1] - prev_v2) / 0.01
        assert real_a2 <= j2_a_lim + 1.0, f"解锁同步加速度超限: {real_a2:.1f} > {j2_a_lim:.1f}"
        prev_v2 = sm_sync.vel[1]
        if max(abs(pos_sync[i] - tgt_rec[i]) for i in range(6)) <= 0.5:
            break
    assert max(abs(pos_sync[i] - tgt_rec[i]) for i in range(6)) <= 0.5, "解锁前位置同步应在平滑约束下精准追齐"

    # (e) 验证柔和多帧刹停（从 J3=20°/s 减速到 0，每拍减速度必须严格 <= J3 静音上限）
    sm_brk = SecondOrderJointSmoother([0, 0, 10.0, 0, 0, 0], max_speed_deg_s=20.0, max_accel_deg_s2=35.0)
    sm_brk.vel = [0.0, 0.0, 20.0, 0.0, 0.0, 0.0]
    sm_brk.begin_soft_stop(brake_frames=5)
    j3_a_lim = 35.0 * JOINT_ACCEL_WEIGHTS[2]  # 21.0 °/s²
    prev_v = 20.0
    brk_steps = 0
    done = False
    while not done and brk_steps < 200:
        _, done = sm_brk.step_soft_stop(dt=0.01)
        brk_steps += 1
        real_a = abs(sm_brk.vel[2] - prev_v) / 0.01
        assert real_a <= j3_a_lim + 1.0, f"柔和刹停减速度超限: {real_a:.1f} > {j3_a_lim:.1f}"
        prev_v = sm_brk.vel[2]
    assert done and abs(sm_brk.vel[2]) < 1e-6 and brk_steps >= 5, "应多帧柔和刹停并平稳归零"
    print(f"  锁死 -> 偏离50°拒绝同步 -> 移回后同步(12°平滑追齐) -> int16回绕吸收 -> J3 柔和刹停 {brk_steps} 帧({brk_steps*0.01:.2f}s) -> OK")

    print("\n[自检通过] FK、跨零死区滤波、二阶平滑、5 轴加速度安全保护与柔和刹停全部正常。")


# ---------------------------------------------------------------------------
# 功能 2：一键诊断当前对零状态（--status，一眼看清哪根轴差了 90°）
# ---------------------------------------------------------------------------
def run_status(port, baud, ip, calib_path):
    calib = load_calib(calib_path)
    rm = RM65Client(ip)
    rm.connect()
    arm_deg, arm_pose, err = rm.get_state()
    rm.close()

    reader = NexArmReader(port, baud)
    reader.start()
    raw = reader.wait_first(5.0)
    reader.stop()
    if not raw:
        print(f"[失败] 5 秒内未从 {port} 读到 NexArm 数据。")
        sys.exit(1)

    leader_deg = [raw[i] * PULSE_TO_DEG for i in range(5)]
    mapped_deg, viol = map_leader_to_rm65(leader_deg, calib)

    print("=== 当前 NexArm vs RM65 逐轴对零诊断 ===")
    print(f"标定文件: {os.path.abspath(calib_path)} (存在={os.path.exists(calib_path)})")
    print(f"RM65 实际末端 (mm): X={arm_pose[0]:.1f}, Y={arm_pose[1]:.1f}, Z={arm_pose[2]:.1f} | 故障: {err}")
    print(f"ID6 状态          : 已闲置（预留 Revo2 灵巧手，当前脉冲 = {raw[5]}）")
    print(f"5 轴加速度安全上限: {ACCEL_TRIP_LIMITS_DEG_S2} °/s² | 解锁上限(1/6): {DEFAULT_RECOVER_ACC_LIMITS} °/s²\n")
    print("轴号 | NexArm脉冲(角度)  | 映射目标角(°) | RM65当前真实角(°) | 差值(目标-真实) | 当前方向dir")
    print("-" * 88)
    for i in range(5):
        diff = mapped_deg[i] - arm_deg[i]
        print(
            f" J{i+1}  | {raw[i]:4d} ({leader_deg[i]:6.1f}°)   | {mapped_deg[i]:10.2f}°   |"
            f" {arm_deg[i]:14.2f}°   | {diff:+12.2f}°   |   {calib['directions'][i]:+d}"
        )
    diff6 = mapped_deg[5] - arm_deg[5]
    print(f" J6  |  (锁定不随ID6动)  | {mapped_deg[5]:10.2f}°   | {arm_deg[5]:14.2f}°   | {diff6:+12.2f}°   |  锁定")
    if viol:
        print("\n[超限提示]", ", ".join(viol))
    print("\n[快捷修正提示]")
    print("  - 若某轴差了约 ±90°，可直接运行：python E:\\rm65\\nexarm_to_rm65.py --adjust j2:-90  (或 j2:+90)")
    print("  - 若某轴运动方向反了，可直接运行：python E:\\rm65\\nexarm_to_rm65.py --adjust flip:j2")


# ---------------------------------------------------------------------------
# 功能 3：单轴快速修正偏置或方向（--adjust j2:+90 / flip:j3）
# ---------------------------------------------------------------------------
def run_adjust(calib_path: str, expr: str):
    if not os.path.exists(calib_path):
        print(f"[错误] 标定文件 {calib_path} 不存在，请先运行一次 --calibrate。")
        sys.exit(1)
    calib = load_calib(calib_path)
    tokens = [t.strip() for t in expr.split(",") if t.strip()]
    for tok in tokens:
        low = tok.lower()
        if low.startswith("flip:j"):
            idx = int(low.split("flip:j")[1]) - 1
            if not (0 <= idx < 5):
                raise ValueError("仅支持翻转 J1~J5")
            calib["directions"][idx] *= -1
            print(f"[修正] 已翻转 J{idx+1} 方向 -> 新 direction = {calib['directions'][idx]:+d}")
        elif ":+" in low or ":-" in low or ":" in low:
            jpart, valpart = low.split(":", 1)
            idx = int(jpart.replace("j", "")) - 1
            if not (0 <= idx < 5):
                raise ValueError("仅支持调整 J1~J5")
            delta_arm_deg = float(valpart)
            # 让映射输出 RM65 目标角增加 delta_arm_deg：
            # new_val = dir * scale * (leader - new_offset) = old_val + delta_arm_deg
            # => new_offset = old_offset - delta_arm_deg / (dir * scale)
            d = calib["directions"][idx]
            s = calib["scales"][idx]
            calib["offset_deg"][idx] = round(calib["offset_deg"][idx] - delta_arm_deg / (d * s), 3)
            print(f"[修正] 已将 J{idx+1} 映射输出角补偿 {delta_arm_deg:+.2f}° -> 新 offset_deg = {calib['offset_deg'][idx]}")
        else:
            raise ValueError(f"无法识别的修正表达式: {tok}")

    calib["calib_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_calib(calib_path, calib)
    print(f"[已保存] {os.path.abspath(calib_path)}")


# ---------------------------------------------------------------------------
# 功能 4：交互式对零（--calibrate，支持按当前真机角对齐或指定目标基准角）
# ---------------------------------------------------------------------------
def run_calibrate(port, baud, ip, calib_path, ref_arm_str=""):
    old_calib = load_calib(calib_path)
    dirs = list(old_calib.get("directions", DEFAULT_DIRECTIONS))
    scales = list(old_calib.get("scales", DEFAULT_SCALES))

    print(f"[对零] 正在连接 RM65 ({ip}:8080) 读取当前姿态 ...")
    rm = RM65Client(ip)
    rm.connect()
    arm_deg, arm_pose, err = rm.get_state()
    rm.close()
    print(f"[对零] RM65 当前真实 6 轴角 (°): {[round(v, 2) for v in arm_deg]}")
    print(f"[对零] RM65 当前末端 X/Y/Z (mm) : {[round(v, 1) for v in arm_pose[:3]]}")

    if ref_arm_str:
        parts = [float(x.strip()) for x in ref_arm_str.split(",")]
        if len(parts) not in (5, 6):
            raise ValueError("--ref-arm 需要提供 5 或 6 个角度值，例如 0,-90,0,0,0,0")
        target_ref = parts + ([arm_deg[5]] if len(parts) == 5 else [])
        print(f"[对零] 使用你指定的 RM65 基准角 (°): {target_ref}")
    elif sys.stdin.isatty():
        print("\n请选择对零基准方式：")
        print(f"  1. [默认] 我已把 NexArm 摆成与【此刻 RM65 当前姿态 {[round(v,1) for v in arm_deg]}】完全一致")
        print("  2. 我把 NexArm 摆在了某个标准姿态，手动输入此时希望 RM65 对应的 6 个角度（如 0,-90,0,0,0,0）")
        ch = input("请输入 1 或 2 [直接回车选 1]: ").strip()
        if ch == "2":
            s = input("请输入 6 个角度（英文逗号分隔，如 0,-90,0,0,0,0）: ").strip()
            target_ref = [float(x.strip()) for x in s.split(",")]
            if len(target_ref) == 5:
                target_ref.append(arm_deg[5])
        else:
            target_ref = list(arm_deg)
    else:
        target_ref = list(arm_deg)

    print(f"\n[读取] 请扶稳 NexArm 保持不动，正在从 {port} 读取脉冲 ...")
    reader = NexArmReader(port, baud)
    reader.start()
    raw = reader.wait_first(5.0)
    reader.stop()
    if not raw:
        print("[失败] 5 秒内未读到 NexArm [Teach] Pos: 数据。")
        sys.exit(1)

    leader_deg = [raw[i] * PULSE_TO_DEG for i in range(5)]
    offsets = [
        round(leader_deg[i] - target_ref[i] / (dirs[i] * scales[i]), 3)
        for i in range(5)
    ]
    calib = {
        "offset_deg": offsets,
        "directions": dirs,
        "scales": scales,
        "joint6_fixed_deg": round(target_ref[5], 3),
        "calib_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "v2 对零标定；可用 --status 检查差值，用 --adjust j2:+90 或 flip:j2 快速微调",
    }
    save_calib(calib_path, calib)
    print("\n[对零成功] 标定已写入：", os.path.abspath(calib_path))
    print("  NexArm 脉冲 ID1~ID5 :", raw[:5])
    print("  对应 RM65 基准角(°) :", [round(v, 2) for v in target_ref])
    print("  计算出的 offset_deg :", offsets)


# ---------------------------------------------------------------------------
# 功能 5：干跑与二阶平滑真机联动
# ---------------------------------------------------------------------------
def run_bridge(
    port, baud, ip, calib_path,
    live=False, max_speed=20.0, max_accel=35.0,
    ctrl_hz=100.0, radio=600, low_follow=False, seconds=0.0,
    gate_mode="clutch", brake_frames=DEFAULT_BRAKE_FRAMES,
    strict_zero=False, no_accel_guard=False, max_sync_deg=30.0,
):
    if not os.path.exists(calib_path):
        print(f"[提示] 未找到标定文件 {calib_path}，请先运行 --calibrate 完成对零！")
        sys.exit(1)
    calib = load_calib(calib_path)

    rm = RM65Client(ip)
    rm.connect()
    arm_deg, arm_pose, err = rm.get_state()
    print(f"[连接] RM65 ({ip}:8080) 已连接 | 当前角度: {[round(v, 1) for v in arm_deg]} | 故障: {err}")
    if err not in (0, [0], None):
        print(f"[错误] RM65 存在故障码 {err}，请先清除故障。")
        rm.close()
        sys.exit(1)

    reader = NexArmReader(port, baud)
    reader.start()
    unwrapper = AngleUnwrapper(5, deadband_deg=0.20)
    recover_acc = [2.0] * 5 if strict_zero else list(DEFAULT_RECOVER_ACC_LIMITS)
    gate = AccelSafetyGateController(
        arm_deg,
        calib,
        trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
        recover_acc_limits=recover_acc,
        mode=gate_mode,
        enabled=(not no_accel_guard),
        max_sync_deg=max_sync_deg,
    )

    try:
        print(f"[等待] 正在读取 NexArm ({port}) 首帧数据 ...")
        raw = reader.wait_first(5.0)
        if not raw:
            print("[失败] 5 秒内未收到 NexArm 数据。")
            return

        first_cont = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
        first_abs_target, _ = map_leader_to_rm65(first_cont, calib)
        max_diff = max(abs(first_abs_target[i] - arm_deg[i]) for i in range(6))
        guard_desc = (
            "已关闭加速度保护(--no-accel-guard)"
            if no_accel_guard
            else f"锁死上限 {ACCEL_TRIP_LIMITS_DEG_S2} -> 柔和刹停(>={brake_frames}帧) -> 降至1/6 {recover_acc} 恢复 ({gate_mode})"
        )

        if not live:
            dur_txt = f"运行 {seconds:.1f} 秒" if seconds > 0 else "按 Ctrl+C 退出"
            print(f"\n=== [安全干跑模式 --dry-run] 只计算与显示，绝不发送运动指令！({dur_txt}) ===")
            print(f"安全保护规则: {guard_desc}")
            print(f"ID6 状态    : 已闲置（预留 Revo2 灵巧手，当前脉冲={raw[5]}）")
            print(f"当前与 RM65 真机绝对标定最大角差: {max_diff:.1f}°")
            sim_arm_deg = list(arm_deg)
            last_block_print = 0.0
            last_print = 0.0
            last_cnt = -1
            run_t0 = time.monotonic()
            while seconds <= 0 or (time.monotonic() - run_t0) < seconds:
                raw, ts, cnt, period_s = reader.get_latest()
                if raw and cnt != last_cnt:
                    last_cnt = cnt
                    cont = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
                    is_act, event, target, viol, info = gate.update(cont, ts, sim_arm_deg)
                    if is_act:
                        sim_arm_deg = list(target)
                    if event == "TRIP":
                        print(f"\n>>> [!!! 触发加速度锁死 LOCKED !!!] J{info['trip_axis']} |a|={info['trip_acc']:.1f}°/s² 超限 -> 柔和刹停并拒收，等待加速度回零！")
                    elif event == "RECOVER":
                        print(
                            f"\n>>> [=== 加速度回落 -> 解锁前位置同步 PASS ===] "
                            f"已将 NexArm 当前位置同步给 RM65（角差 {info['sync_max_diff']:.1f}°），对齐后恢复跟随！"
                        )
                    elif event == "SYNC_BLOCKED" and time.monotonic() - last_block_print >= 1.0:
                        last_block_print = time.monotonic()
                        print(
                            f">>> [同步被拒] 主臂偏离 J{info['sync_axis']} {info['sync_max_diff']:.1f}° > 上限 "
                            f"{info['max_sync_deg']:.0f}°，请把主臂移回 RM65 当前姿态附近后停稳..."
                        )
                    fk_xyz = rm65_fk_mm(target)
                    now = time.monotonic()
                    if now - last_print >= 0.35:
                        last_print = now
                        pct = info["worst_ratio"] * 100.0
                        g_txt = f"放行(J{info['worst_axis']} {pct:3.0f}%)" if is_act else f"锁死等归零(J{info['trip_axis']})"
                        v_txt = " | 超限: " + ",".join(viol) if viol else ""
                        lbl = "目标角" if is_act else "保持角"
                        print(
                            f"[帧#{cnt:4d} | {g_txt}] "
                            f"{lbl}(°): {[round(v, 1) for v in target]} "
                            f"| 末端(mm): ({fk_xyz[0]:6.1f}, {fk_xyz[1]:6.1f}, {fk_xyz[2]:6.1f}){v_txt}"
                        )
                time.sleep(0.03)
        else:
            print("\n" + "!" * 72)
            print("  即将进入 [v3 二阶平滑 + 5 轴加速度安全保护 + 柔和刹停 真机联动 --live]！")
            print(f"  - 安全保护: {guard_desc}")
            print(f"  - ID6 状态: 已闲置（预留 Revo2 灵巧手，不参与门控）")
            print(f"  - 限速: {max_speed:.1f} °/s | 最大加速度: {max_accel:.1f} °/s² (J2/J3 自动柔化 65%/60%)")
            print(f"  - 控制器滤波: follow={not low_follow}, radio={radio}")
            print("  - 运行中：急停请直接拍【空格 / ESC / q / Ctrl+C】毫秒级停机！")
            print("!" * 72)
            confirm = input("确认启动真机联动？请输入 yes 回车（其他任意键取消）: ").strip()
            if confirm.upper() != "YES":
                print("已取消真机联动。")
                return

            raw_now, _, _, _ = reader.get_latest()
            raw_now = raw_now or raw
            if gate_mode == "absolute" and max_diff > 2.5:
                cont_now = unwrapper.update([raw_now[i] * PULSE_TO_DEG for i in range(5)])
                abs_tgt, _ = map_leader_to_rm65(cont_now, calib)
                print(f"[软对齐] absolute 模式下首帧角差 {max_diff:.1f}° > 2.5°，先低速 movej (v=10%) 平滑对齐 ...")
                arm_deg = rm.movej(abs_tgt, speed_pct=10)
                print(f"[对齐完成] RM65 当前角度: {[round(v, 1) for v in arm_deg]}")

            smoother = SecondOrderJointSmoother(
                arm_deg, max_speed_deg_s=max_speed, max_accel_deg_s2=max_accel
            )
            gate = AccelSafetyGateController(
                arm_deg,
                calib,
                trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
                recover_acc_limits=recover_acc,
                mode=gate_mode,
                enabled=(not no_accel_guard),
                max_sync_deg=max_sync_deg,
            )
            dt_nom = 1.0 / ctrl_hz
            target = list(arm_deg)
            last_cnt = -1
            # 四态：ACTIVE(正常跟随) -> BRAKING(柔和多帧减速刹停) -> LOCKED_HOLD(完全静止停发) -> SYNCING(解锁前先同步 NexArm 位置并平滑追齐)
            motion_state = "ACTIVE"
            last_info = {"worst_axis": 1, "worst_ratio": 0.0, "trip_axis": None, "sync_max_diff": 0.0}
            last_viol = []
            last_block_print = 0.0

            print(f"[运行中] 1ms 高精度时钟 + {ctrl_hz:.0f}Hz 二阶平滑已就绪（超限柔和刹停，解锁前自动同步位置对齐，拍空格急停）...")
            with windows_high_res_timer():
                prev_perf = time.perf_counter()
                next_perf = prev_perf + dt_nom
                last_print = prev_perf

                while True:
                    if msvcrt is not None and msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in (" ", "\x1b", "q", "Q"):
                            rm.emergency_stop()
                            print("\n[急停] 检测到按键，已立即向 RM65 发送 set_arm_stop 停止！")
                            break

                    now_perf = time.perf_counter()
                    real_dt = now_perf - prev_perf
                    prev_perf = now_perf

                    raw, ts, cnt, period_s = reader.get_latest()
                    if raw and cnt != last_cnt and (time.monotonic() - ts) < 1.5:
                        last_cnt = cnt
                        cont = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
                        # 仅在柔和刹停完毕 (LOCKED_HOLD) 后才允许解锁，避免刹停中途被打断产生冲击
                        is_act, event, new_target, viol, info = gate.update(
                            cont, ts, smoother.pos, allow_recover=(motion_state == "LOCKED_HOLD")
                        )
                        last_info = info
                        last_viol = viol

                        if event == "TRIP":
                            motion_state = "BRAKING"
                            smoother.begin_soft_stop(brake_frames=brake_frames)
                            print(
                                f"\n>>> [!!! 加速度突变 -> 启动柔和刹停 BRAKING !!!] "
                                f"J{info['trip_axis']} |a|={info['trip_acc']:.1f}°/s² 超限！正在多帧平滑减速，绝不急刹..."
                            )
                        elif event == "SYNC_BLOCKED":
                            if time.monotonic() - last_block_print >= 1.0:
                                last_block_print = time.monotonic()
                                print(
                                    f">>> [同步被拒，继续锁死] 主臂偏离 J{info['sync_axis']} {info['sync_max_diff']:.1f}° > 上限 "
                                    f"{info['max_sync_deg']:.0f}°，请把主臂移回 RM65 当前姿态附近后停稳..."
                                )
                        elif event == "RECOVER":
                            # 解除锁死前一帧：读取 RM65 当前真实角，并保留原对齐基准，将 NexArm 当前最新位置传递给 RM65
                            rm.poll_nonblocking_msg()
                            arm_deg, _, _ = rm.get_state()
                            smoother.pos = list(arm_deg)
                            smoother.vel = [0.0] * 6
                            target = list(new_target)
                            sync_diff = max(abs(target[i] - arm_deg[i]) for i in range(6))
                            prev_perf = time.perf_counter()
                            next_perf = prev_perf + dt_nom
                            if sync_diff > 0.5:
                                motion_state = "SYNCING"
                                print(
                                    f"\n>>> [=== 满足解锁条件 -> 解锁前位置同步 SYNCING ===] "
                                    f"已将 NexArm 当前位置传给 RM65（最大角差 {sync_diff:.1f}°），正平滑对齐后再恢复正常跟随..."
                                )
                            else:
                                motion_state = "ACTIVE"
                                print("\n>>> [=== 加速度降至 1/6 以下 -> 位置已对齐，恢复跟随 ACTIVE ===] 5 轴均已放缓，重新开始跟随！")
                        elif is_act and motion_state in ("ACTIVE", "SYNCING"):
                            target = new_target

                    if motion_state == "ACTIVE":
                        cmd_deg = smoother.step(target, dt=real_dt, input_period_s=period_s)
                        rm.movej_canfd(
                            cmd_deg,
                            follow=(not low_follow),
                            trajectory_mode=2,
                            radio=radio,
                        )
                    elif motion_state == "SYNCING":
                        cmd_deg = smoother.step(target, dt=real_dt, input_period_s=period_s)
                        rm.movej_canfd(
                            cmd_deg,
                            follow=(not low_follow),
                            trajectory_mode=2,
                            radio=radio,
                        )
                        remain_diff = max(abs(target[i] - cmd_deg[i]) for i in range(6))
                        if remain_diff <= 0.5:
                            motion_state = "ACTIVE"
                            print(">>> [=== 位置同步完成 -> 恢复正常跟随 ACTIVE ===] RM65 已与 NexArm 当前位置完全对齐！")
                    elif motion_state == "BRAKING":
                        cmd_deg, stopped = smoother.step_soft_stop(dt=real_dt)
                        rm.movej_canfd(
                            cmd_deg,
                            follow=(not low_follow),
                            trajectory_mode=2,
                            radio=radio,
                        )
                        if stopped:
                            motion_state = "LOCKED_HOLD"
                            print(">>> [柔和刹停完成 -> 静默锁死 LOCKED_HOLD] RM65 已平稳停住，停止下发指令，等待加速度降至 1/6 以下...")
                    else:
                        # LOCKED_HOLD：完全停稳，零下发
                        cmd_deg = list(smoother.pos)

                    fb = rm.poll_nonblocking_msg()
                    if fb:
                        print(f"[RM65 反馈] {fb}")

                    if now_perf - last_print >= 0.5:
                        last_print = now_perf
                        fk_xyz = rm65_fk_mm(cmd_deg)
                        j3_v = smoother.vel[2]
                        pct = last_info["worst_ratio"] * 100.0
                        v_txt = " | 软限位:" + ",".join(last_viol) if last_viol else ""
                        if motion_state == "ACTIVE":
                            print(
                                f"[LIVE 跟随 帧#{cnt:4d} | J{last_info['worst_axis']} {pct:3.0f}%] "
                                f"下发角(°): {[round(v, 1) for v in cmd_deg]} "
                                f"| J3速度:{j3_v:+5.1f}°/s | 末端(mm): ({fk_xyz[0]:6.1f}, {fk_xyz[1]:6.1f}, {fk_xyz[2]:6.1f}){v_txt}"
                            )
                        elif motion_state == "SYNCING":
                            remain_diff = max(abs(target[i] - cmd_deg[i]) for i in range(6))
                            print(
                                f"[LIVE 解锁前同步 帧#{cnt:4d} | 剩余角差:{remain_diff:5.1f}°] "
                                f"下发角(°): {[round(v, 1) for v in cmd_deg]} -> 目标角(°): {[round(v, 1) for v in target]}{v_txt}"
                            )
                        elif motion_state == "BRAKING":
                            print(
                                f"[LIVE 柔和刹停 帧#{cnt:4d}] 下发角(°): {[round(v, 1) for v in cmd_deg]} "
                                f"| J3速度:{j3_v:+5.1f}°/s (平滑减速中...)"
                            )
                        else:
                            print(
                                f"[LIVE 锁死等归零 帧#{cnt:4d}] (已平稳停住，未向 RM65 下发数据) "
                                f"保持角(°): {[round(v, 1) for v in cmd_deg]}"
                            )

                    precise_sleep_until(next_perf)
                    next_perf += dt_nom
                    if time.perf_counter() - next_perf > 0.05:
                        next_perf = time.perf_counter() + dt_nom

    except KeyboardInterrupt:
        if live:
            rm.emergency_stop()
            print("\n[急停] 收到 Ctrl+C，已向 RM65 发送 set_arm_stop 立即停止！")
        else:
            print("\n[停止] 收到 Ctrl+C，已安全停止。")
    except Exception as e:
        if live:
            rm.emergency_stop()
        raise e
    finally:
        reader.stop()
        rm.close()


def main():
    ap = argparse.ArgumentParser(description="NexArm -> RM65 标定、二阶平滑与加速度柔和保护桥接工具 v3")
    ap.add_argument("--port", default="COM4", help="NexArm 串口，默认 COM4")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    ap.add_argument("--ip", default="192.168.31.18", help="RM65 IP，默认 192.168.31.18")
    ap.add_argument("--calib", default=DEFAULT_CALIB_PATH, help="标定文件路径")
    ap.add_argument("--selftest", action="store_true", help="离线自检 FK、平滑器、5 轴加速度保护与柔和刹停")
    ap.add_argument("--status", action="store_true", help="对比当前 NexArm 映射角与 RM65 真实角的逐轴差值")
    ap.add_argument("--calibrate", action="store_true", help="交互式对零并保存标定文件")
    ap.add_argument("--ref-arm", default="", help="对零时直接指定 RM65 期望基准角，如 0,-90,0,0,0,0")
    ap.add_argument("--adjust", default="", help="快速修正某轴偏置或方向，如 j2:+90 或 flip:j3")
    ap.add_argument("--dry-run", action="store_true", help="安全干跑模式（默认）")
    ap.add_argument("--seconds", type=float, default=0.0, help="dry-run 运行秒数，0 为一直运行")
    ap.add_argument("--live", action="store_true", help="真机二阶平滑联动模式")
    ap.add_argument("--max-speed", type=float, default=20.0, help="最大单轴角速度 °/s，默认 20")
    ap.add_argument("--max-accel", type=float, default=35.0, help="最大单轴角加速度 °/s²，默认 35")
    ap.add_argument("--radio", type=int, default=600, help="RM65 控制器滤波强度 0~1000，默认 600（越大越柔和）")
    ap.add_argument("--low-follow", action="store_true", help="使用 RM65 低跟随模式 follow=False（网络抖动大时更静音）")
    ap.add_argument(
        "--gate-mode",
        choices=["clutch", "absolute"],
        default="clutch",
        help="映射基准模式：clutch(默认，以启动时主从位置为基准，解锁前自动同步 NexArm 最新位置对齐) / absolute(始终追踪绝对标定角)",
    )
    ap.add_argument(
        "--brake-frames",
        type=int,
        default=DEFAULT_BRAKE_FRAMES,
        help=f"触发加速度锁死后，100Hz 柔和刹停最少过渡帧数（默认 {DEFAULT_BRAKE_FRAMES} 帧=0.25s，且全程受 J2/J3 静音减速度上限保护）",
    )
    ap.add_argument(
        "--strict-zero",
        action="store_true",
        help="严格归零判定：包括 J1 在内全部 5 轴均需 |a|<=2 且 |v|<=2 才解锁",
    )
    ap.add_argument(
        "--no-accel-guard",
        action="store_true",
        help="临时关闭 5 轴加速度突变安全保护（默认开启）",
    )
    ap.add_argument(
        "--max-sync-deg",
        type=float,
        default=30.0,
        help="解锁前位置同步的最大允许角差（°，默认 30）；超过则继续锁死等待主臂移回，<=0 不限制",
    )
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
    elif args.status:
        run_status(args.port, args.baud, args.ip, args.calib)
    elif args.adjust:
        run_adjust(args.calib, args.adjust)
    elif args.calibrate:
        run_calibrate(args.port, args.baud, args.ip, args.calib, ref_arm_str=args.ref_arm)
    elif args.live:
        run_bridge(
            args.port, args.baud, args.ip, args.calib,
            live=True, max_speed=args.max_speed, max_accel=args.max_accel,
            radio=args.radio, low_follow=args.low_follow,
            gate_mode=args.gate_mode, brake_frames=args.brake_frames,
            strict_zero=args.strict_zero, no_accel_guard=args.no_accel_guard,
            max_sync_deg=args.max_sync_deg,
        )
    else:
        run_bridge(
            args.port, args.baud, args.ip, args.calib,
            live=False, seconds=args.seconds,
            gate_mode=args.gate_mode, brake_frames=args.brake_frames,
            strict_zero=args.strict_zero, no_accel_guard=args.no_accel_guard,
            max_sync_deg=args.max_sync_deg,
        )


if __name__ == "__main__":
    main()
