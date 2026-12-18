#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D 6-DOF 空间增量映射、安全围栏与柔和轨迹平滑器
---------------------------------------------------------------------------
职责：
  1. WorkspaceFence：桌面虚拟墙 (z >= z_min) + 兼容竖直零位 (Z=0.8505m, R=0.610m) 的可达球壳保护
  2. LeaderAngleSmoother：针对 2Hz 主臂输入的 5 轴二阶无超调平滑器，把离散帧还原为 100Hz 连续主臂轨迹，
     避免在球面边界上走“直线割圆弦”引发的虚假肘部弯折，确保 6-DOF FK -> IK 极致柔和
  3. CartesianSecondOrderSmoother：pos 模式下使用的 3D 笛卡尔位置二阶无超调平滑器
  4. CartesianTeleopMapper：
     - 支持 `pose` 模式（默认，方案 A：6-DOF 位置 + 全姿态增量同步映射，彻底消除 J4/J5 反向死拧）
     - 保留 `pos` 模式（3D 位置跟随 + 锁定末端初始姿态）
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from nexarm_kinematics import euler_to_rot, rot_to_euler, rot_z


@dataclass
class WorkspaceFence:
    """RM65 笛卡尔空间安全围栏（单位：米），默认完全兼容竖直零位 Z=0.8505m / R=0.610m。"""
    z_min: float = 0.15       # 桌面虚拟墙最低高度（防撞桌面）
    z_max: float = 0.852      # 顶部限高（兼容竖直零位 0.8505 m，启动不被压迫）
    r_min_xy: float = 0.10    # 低空距底座立柱最小水平半径（防自撞）
    r_max_3d: float = 0.612   # 距肩部中心 (0,0,0.2405) 最大可达球半径（兼容伸直 0.610 m）
    shoulder_z: float = 0.2405

    def clamp(self, pos_m: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        p = np.array(pos_m, dtype=float).copy()
        notes: List[str] = []

        # 1. 桌面虚拟墙 & 顶部限高
        if p[2] < self.z_min:
            notes.append(f"Z<{self.z_min*1000:.0f}mm(桌面墙)")
            p[2] = self.z_min
        elif p[2] > self.z_max:
            notes.append(f"Z>{self.z_max*1000:.0f}mm(顶墙)")
            p[2] = self.z_max

        # 2. 低空防撞立柱圆柱保护（仅当末端低于肩部 +0.18m 时生效，绝不影响高空竖直位）
        if p[2] < self.shoulder_z + 0.18:
            r_xy = math.hypot(p[0], p[1])
            if 1e-6 < r_xy < self.r_min_xy:
                scale = self.r_min_xy / r_xy
                p[0] *= scale
                p[1] *= scale
                notes.append(f"Rxy<{self.r_min_xy*1000:.0f}mm(防自撞)")

        # 3. 肩部球壳可达半径保护
        shoulder = np.array([0.0, 0.0, self.shoulder_z], dtype=float)
        vec = p - shoulder
        dist = float(np.linalg.norm(vec))
        if dist > self.r_max_3d and dist > 1e-6:
            p = shoulder + vec * (self.r_max_3d / dist)
            notes.append(f"R>{self.r_max_3d*1000:.0f}mm(可达球壳)")
            if p[2] < self.z_min:
                p[2] = self.z_min

        return p, notes


class LeaderAngleSmoother:
    """
    主臂 5 轴二阶无超调平滑插补器（用于 pose 模式 100Hz 真实流形轨迹生成）：
      - 把 2Hz 离散主臂读数均匀平滑展开到 100Hz，再经 NexArmFK -> 6-DOF 空间映射 -> 官方 IK，
        既保持 100% 真实 6-DOF 空间映射与端点解算，又彻底消除直线割圆弦导致的虚假弯肘。
    """

    def __init__(
        self,
        init_deg_5: List[float],
        max_speed_deg_s: float = 35.0,
        max_accel_deg_s2: float = 65.0,
    ):
        self.pos = [float(v) for v in init_deg_5[:5]]
        self.vel = [0.0] * 5
        self.max_speed = float(max_speed_deg_s)
        self.max_accel = float(max_accel_deg_s2)

    def reset(self, deg_5: List[float]):
        self.pos = [float(v) for v in deg_5[:5]]
        self.vel = [0.0] * 5

    def step(
        self,
        target_deg_5: List[float],
        dt: float,
        input_period_s: float = 0.5,
    ) -> List[float]:
        dt = max(0.001, min(0.05, float(dt)))
        tau = max(0.08, min(0.30, 0.55 * max(0.03, float(input_period_s))))
        kp = 1.0 / tau

        for i in range(5):
            err = float(target_deg_5[i]) - self.pos[i]
            abs_err = abs(err)
            if abs_err < 1e-4 and abs(self.vel[i]) < 1e-3:
                self.pos[i] = float(target_deg_5[i])
                self.vel[i] = 0.0
                continue

            v_prop = kp * abs_err
            v_brake = math.sqrt(max(0.0, 1.6 * self.max_accel * abs_err))
            v_mag = min(self.max_speed, v_prop, v_brake)
            v_des = math.copysign(v_mag, err) if abs_err > 0 else 0.0

            max_dv = self.max_accel * dt
            dv = max(-max_dv, min(max_dv, v_des - self.vel[i]))
            new_vel = self.vel[i] + dv
            new_pos = self.pos[i] + new_vel * dt

            if (err > 0 and new_pos > target_deg_5[i]) or (err < 0 and new_pos < target_deg_5[i]):
                new_pos = float(target_deg_5[i])
                new_vel = 0.0

            self.vel[i] = new_vel
            self.pos[i] = new_pos

        return list(self.pos)


class CartesianSecondOrderSmoother:
    """
    3D 笛卡尔位置二阶无超调平滑器（Linear + Sqrt Braking Envelope，用于 pos 模式）。
    """

    def __init__(
        self,
        init_pos_m: np.ndarray,
        max_lin_vel: float = 0.12,
        max_lin_acc: float = 0.35,
    ):
        self.pos = np.array(init_pos_m, dtype=float).copy()
        self.vel = np.zeros(3, dtype=float)
        self.max_vel = float(max_lin_vel)
        self.max_acc = float(max_lin_acc)

    def reset(self, pos_m: np.ndarray):
        self.pos = np.array(pos_m, dtype=float).copy()
        self.vel = np.zeros(3, dtype=float)

    def step(
        self,
        target_pos_m: np.ndarray,
        dt: float,
        input_period_s: float = 0.5,
    ) -> np.ndarray:
        dt = max(0.001, min(0.05, float(dt)))
        tau = max(0.08, min(0.30, 0.55 * max(0.03, float(input_period_s))))
        kp = 1.0 / tau

        err = np.array(target_pos_m, dtype=float) - self.pos
        dist = float(np.linalg.norm(err))
        speed = float(np.linalg.norm(self.vel))

        if dist < 1e-5 and speed < 1e-4:
            self.pos = np.array(target_pos_m, dtype=float).copy()
            self.vel[:] = 0.0
            return self.pos.copy()

        if dist > 1e-9:
            dir_u = err / dist
            v_prop = kp * dist
            v_brake = math.sqrt(max(0.0, 1.6 * self.max_acc * dist))
            v_mag = min(self.max_vel, v_prop, v_brake)
            v_des = dir_u * v_mag
        else:
            v_des = np.zeros(3, dtype=float)

        dv = v_des - self.vel
        dv_norm = float(np.linalg.norm(dv))
        max_dv = self.max_acc * dt
        if dv_norm > max_dv and dv_norm > 1e-9:
            dv = dv * (max_dv / dv_norm)

        new_vel = self.vel + dv
        new_pos = self.pos + new_vel * dt

        new_err = np.array(target_pos_m, dtype=float) - new_pos
        if dist > 1e-9 and float(np.dot(err, new_err)) < 0.0 and float(np.linalg.norm(new_vel)) * dt >= dist:
            new_pos = np.array(target_pos_m, dtype=float).copy()
            new_vel = np.zeros(3, dtype=float)

        self.vel = new_vel
        self.pos = new_pos
        return self.pos.copy()


class CartesianTeleopMapper:
    """
    6-DOF 空间增量映射器：
      - 位置：p_slave_target = clamp(p_slave0 + pos_scale * R_align @ (p_master - p_master0))
      - 姿态：
          mode == "pose"（默认，方案 A）：
            R_delta = R_align @ (R_master @ R_master0^T) @ R_align^T
            R_target = R_delta @ R_slave0 -> 转为官方 SDK 欧拉角 [rx, ry, rz]
          mode == "pos"：
            锁定 RM65 锚定时的末端姿态 [rx0, ry0, rz0]
    """

    def __init__(
        self,
        pos_scale: float = 2.0,
        base_yaw_deg: float = 0.0,
        mode: str = "pose",
        fence: Optional[WorkspaceFence] = None,
    ):
        self.pos_scale = float(pos_scale)
        self.base_yaw_deg = float(base_yaw_deg)
        self.r_align = rot_z(math.radians(self.base_yaw_deg))
        self.mode = mode
        self.fence = fence or WorkspaceFence()

        self.master_p0: Optional[np.ndarray] = None
        self.master_r0: Optional[np.ndarray] = None
        self.slave_p0: Optional[np.ndarray] = None
        self.slave_rpy0: Optional[List[float]] = None
        self.slave_r0: Optional[np.ndarray] = None

    def set_anchor(
        self,
        master_pos_m: np.ndarray,
        master_rot: np.ndarray,
        slave_pose: List[float],
    ):
        """在启动瞬间记录主从 6-DOF 初始锚点（锁死恢复时不覆写，保证对齐手感不变）。"""
        self.master_p0 = np.array(master_pos_m, dtype=float).copy()
        self.master_r0 = np.array(master_rot, dtype=float).copy()
        self.slave_p0 = np.array(slave_pose[:3], dtype=float).copy()
        self.slave_rpy0 = [float(v) for v in slave_pose[3:6]]
        self.slave_r0 = euler_to_rot(self.slave_rpy0)

    def map_target_pose(
        self,
        master_pos_m: np.ndarray,
        master_rot: np.ndarray,
    ) -> Tuple[List[float], np.ndarray, List[str]]:
        """
        将主臂当前末端 6-DOF 位姿映射为 RM65 目标 6-DOF 位姿 [x, y, z, rx, ry, rz]。
        返回 (target_pose_6, delta_slave_m, fence_notes)
        """
        if self.master_p0 is None or self.slave_p0 is None or self.slave_r0 is None:
            raise RuntimeError("CartesianTeleopMapper 尚未调用 set_anchor() 初始化锚点。")

        dp_master = np.array(master_pos_m, dtype=float) - self.master_p0
        dp_slave = self.pos_scale * (self.r_align @ dp_master)
        raw_target_p = self.slave_p0 + dp_slave
        clamped_p, fence_notes = self.fence.clamp(raw_target_p)

        if self.mode == "pose":
            r_delta_master = np.array(master_rot, dtype=float) @ self.master_r0.T
            r_delta_slave = self.r_align @ r_delta_master @ self.r_align.T
            r_target = r_delta_slave @ self.slave_r0
            target_rpy = rot_to_euler(r_target)
        else:
            target_rpy = list(self.slave_rpy0)

        target_pose = [
            float(clamped_p[0]),
            float(clamped_p[1]),
            float(clamped_p[2]),
            float(target_rpy[0]),
            float(target_rpy[1]),
            float(target_rpy[2]),
        ]
        return target_pose, dp_slave, fence_notes
