#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm 5 自由度正运动学（FK）模块（与 RM65-BI 官方 SDK 坐标系严格对齐）
---------------------------------------------------------------------------
职责：
  - 将 NexArm ID1~ID5 逻辑关节角（度）转换为 3D 空间 6-DOF 末端位姿 (pos_m, rot_mat)
  - 旋转轴与正方向与 RM65-BI 官方 SDK 完全一致（经 Algo FK 实测校验）：
      J1: 绕 +Z 旋转
      J2: 绕 -Y 旋转（正转时末端向 -X 倾）
      J3: 绕 -Y 旋转（正转时末端向 -X 倾）
      J4: 绕 +Z 自转
      J5: 绕 -Y 旋转（正转时末端向 -X 倾）
  - 默认采用 0.5× RM65 等比 0.425 m 级连杆参数（支持 JSON 按实测尺寸微调）
"""

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class NexArmLinkConfig:
    """
    NexArm 5 轴连杆几何参数（单位：米）。
    默认采用 RM65 (0.2405 / 0.256 / 0.210 / 0.144 m) 的 0.5× 等比缩小版（总高 0.42525 m，约 0.4 m 级），
    配合 pos_scale=2.0 可在竖直零位与全空间实现与 RM65 几何同构的丝滑 6-DOF 映射。
    """
    base_z: float = 0.12025     # 底座到 J2 肩关节轴心高度 (m)
    upper_arm: float = 0.128    # J2 -> J3 大臂连杆长度 (m)
    forearm: float = 0.105      # J3 -> J5 小臂总长（含 J4 旋转节）(m)
    wrist_tip: float = 0.072    # J5 腕关节到操作末端中心长度 (m)
    # 与阶段一实测一致的 5 轴逻辑方向（+1/-1）
    joint_dirs: Tuple[int, int, int, int, int] = (1, -1, 1, 1, 1)
    # 逻辑零位偏置（度）
    zero_offsets_deg: Tuple[float, float, float, float, float] = (180.0, 180.0, 180.0, 180.0, 180.0)

    def total_height_m(self) -> float:
        return self.base_z + self.upper_arm + self.forearm + self.wrist_tip

    def save(self, path: str):
        data = asdict(self)
        data["joint_dirs"] = list(self.joint_dirs)
        data["zero_offsets_deg"] = list(self.zero_offsets_deg)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str, calib_path: str = None) -> "NexArmLinkConfig":
        cfg = cls()
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            cfg.base_z = float(raw.get("base_z", cfg.base_z))
            cfg.upper_arm = float(raw.get("upper_arm", cfg.upper_arm))
            cfg.forearm = float(raw.get("forearm", cfg.forearm))
            cfg.wrist_tip = float(raw.get("wrist_tip", cfg.wrist_tip))
            if "joint_dirs" in raw and len(raw["joint_dirs"]) >= 5:
                cfg.joint_dirs = tuple(int(x) for x in raw["joint_dirs"][:5])
            if "zero_offsets_deg" in raw and len(raw["zero_offsets_deg"]) >= 5:
                cfg.zero_offsets_deg = tuple(float(x) for x in raw["zero_offsets_deg"][:5])
        elif calib_path and os.path.exists(calib_path):
            with open(calib_path, "r", encoding="utf-8") as f:
                c = json.load(f)
            if "directions" in c and len(c["directions"]) >= 5:
                cfg.joint_dirs = tuple(int(x) for x in c["directions"][:5])
            if "offset_deg" in c and len(c["offset_deg"]) >= 5:
                cfg.zero_offsets_deg = tuple(float(x) for x in c["offset_deg"][:5])
        return cfg


def rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def euler_to_rot(rpy_rad: List[float]) -> np.ndarray:
    """与 RM65 官方 SDK `rm_algo_euler2matrix` 严格一致的欧拉角 -> 旋转矩阵 (Rz @ Ry @ Rx)。"""
    rx, ry, rz = float(rpy_rad[0]), float(rpy_rad[1]), float(rpy_rad[2])
    return rot_z(rz) @ rot_y(ry) @ rot_x(rx)


def rot_to_euler(rot: np.ndarray) -> List[float]:
    """与 RM65 官方 SDK 严格一致的旋转矩阵 -> 欧拉角 [rx, ry, rz] (弧度)。"""
    sy = max(-1.0, min(1.0, float(-rot[2, 0])))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        yaw = 0.0
    return [roll, pitch, yaw]


def tf_matrix(rot: np.ndarray, trans: Tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4, dtype=float)
    t[:3, :3] = rot
    t[:3, 3] = trans
    return t


class NexArmFK:
    """
    NexArm 5 轴正运动学求解器（与 RM65 官方 SDK 关节旋转轴完全一致）：
      - J1: 绕 +Z 旋转
      - J2: 绕 -Y 俯仰（正转时向 -X 倾斜，与 RM65 J2 严格一致）
      - J3: 绕 -Y 俯仰（与 RM65 J3 严格一致）
      - J4: 绕 +Z 自转（与 RM65 J4 严格一致）
      - J5: 绕 -Y 俯仰（与 RM65 J5 严格一致）
    """

    def __init__(self, config: NexArmLinkConfig = None):
        self.config = config or NexArmLinkConfig()

    def raw_to_logical_deg(
        self,
        cont_deg_5: List[float],
        ref_raw_deg_5: List[float] = None,
        ref_logical_deg_5: List[float] = None,
    ) -> List[float]:
        """
        将解缠绕后的原始连续角转为逻辑零位角（度）：
          - 若提供了启动锚定 (ref_raw_deg_5, ref_logical_deg_5)，则以启动瞬间的 RM65 角度对齐零位，
            彻底免疫 J1 多圈计数偏差且保证竖直零位启动 100% 几何对齐；
          - 否则使用配置文件中的绝对 zero_offsets_deg。
        """
        dirs = self.config.joint_dirs
        if ref_raw_deg_5 is not None and ref_logical_deg_5 is not None:
            return [
                float(ref_logical_deg_5[i]) + dirs[i] * (float(cont_deg_5[i]) - float(ref_raw_deg_5[i]))
                for i in range(5)
            ]
        offs = self.config.zero_offsets_deg
        return [dirs[i] * (float(cont_deg_5[i]) - offs[i]) for i in range(5)]

    def fk_from_logical_deg(
        self, q_deg_5: List[float], include_tip: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        输入逻辑 5 轴角度（度），返回 (pos_m[3], rot_mat[3x3])。
        include_tip=False 时返回腕心（J4/J5 交点）位置，供 pos 模式防手腕平移。
        """
        q = [math.radians(float(v)) for v in q_deg_5[:5]]
        c = self.config

        t = np.eye(4, dtype=float)
        # J1: 底座绕 +Z 旋转 + 沿 +Z 上升至肩部
        t = t @ tf_matrix(rot_z(q[0]), (0.0, 0.0, c.base_z))
        # J2: 肩部绕 -Y 俯仰 + 沿局部 +Z 延伸大臂
        t = t @ tf_matrix(rot_y(-q[1]), (0.0, 0.0, 0.0))
        t = t @ tf_matrix(np.eye(3), (0.0, 0.0, c.upper_arm))
        # J3: 肘部绕 -Y 俯仰 + 沿局部 +Z 延伸小臂
        t = t @ tf_matrix(rot_y(-q[2]), (0.0, 0.0, 0.0))
        t = t @ tf_matrix(np.eye(3), (0.0, 0.0, c.forearm))
        # J4: 小臂绕局部 +Z 自转
        t = t @ tf_matrix(rot_z(q[3]), (0.0, 0.0, 0.0))
        # J5: 腕部绕局部 -Y 俯仰 + 沿局部 +Z 到末端操作点
        t = t @ tf_matrix(rot_y(-q[4]), (0.0, 0.0, 0.0))
        if include_tip:
            t = t @ tf_matrix(np.eye(3), (0.0, 0.0, c.wrist_tip))

        return t[:3, 3].copy(), t[:3, :3].copy()

    def fk_from_raw_deg(self, cont_deg_5: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        """输入串口解缠绕后的 5 轴原始连续角（度），返回 (pos_m[3], rot_mat[3x3])。"""
        return self.fk_from_logical_deg(self.raw_to_logical_deg(cont_deg_5), include_tip=True)

    def fk_track_from_raw_deg(
        self,
        cont_deg_5: List[float],
        track_point: str = "tip",
        ref_raw_deg_5: List[float] = None,
        ref_logical_deg_5: List[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """按跟踪点计算主臂位姿：pose 模式用 'tip'（末端点），pos 模式可用 'wrist'（腕心）。"""
        logical = self.raw_to_logical_deg(cont_deg_5, ref_raw_deg_5, ref_logical_deg_5)
        return self.fk_from_logical_deg(logical, include_tip=(track_point == "tip"))
