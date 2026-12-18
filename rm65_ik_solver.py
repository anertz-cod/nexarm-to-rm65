#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI 官方 SDK Algo 正/逆运动学求解器封装（路线 A，支持竖直零位防翻肘选解）
---------------------------------------------------------------------------
职责：
  - 封装 `Robotic_Arm.rm_robot_interface.Algo(RM_MODEL_RM_65_E, RM_MODEL_RM_B_E)`
  - 优先使用官方 `rm_algo_inverse_kinematics_all` 获取全部解析分支：
      1. 过滤超出 RM65 软限位的解
      2. 过滤单拍跳变超过 `max_joint_jump_deg` 的解（防奇异点甩臂）
      3. 以「距上一拍最近（连续性）」为主权重 + 「贴合主臂构型（奇异点破平局）」为微权重选出最优分支，
         彻底消除竖直零位 (J3=0°) 起步时的肘部翻反问题
  - 若 `all` 接口返回 0 解，自动回退到单解接口 `rm_algo_inverse_kinematics`
"""

import math
from typing import List, Optional, Tuple

import numpy as np
from Robotic_Arm.rm_robot_interface import (
    Algo,
    rm_force_type_e,
    rm_inverse_kinematics_params_t,
    rm_robot_arm_model_e,
)

from nexarm_kinematics import euler_to_rot

# 与阶段一保持一致的 RM65 安全软限位（度）
RM65_SOFT_LIMITS_DEG: List[Tuple[float, float]] = [
    (-175.0, 175.0),  # J1 (硬件 ±178°)
    (-127.0, 127.0),  # J2 (硬件 ±130°)
    (-132.0, 132.0),  # J3 (硬件 ±135°)
    (-175.0, 175.0),  # J4 (硬件 ±178°)
    (-125.0, 125.0),  # J5 (硬件 ±128°)
    (-170.0, 170.0),  # J6 (防绕线软限位)
]


class RM65AlgoSolver:
    """基于官方 V2 SDK Algo 的 RM65-BI 端点运动学求解器。"""

    def __init__(self, max_joint_jump_deg: float = 35.0):
        self.algo = Algo(
            rm_robot_arm_model_e.RM_MODEL_RM_65_E,
            rm_force_type_e.RM_MODEL_RM_B_E,
        )
        self.max_joint_jump_deg = float(max_joint_jump_deg)

    def fk(self, joints_deg: List[float]) -> List[float]:
        """正运动学：输入 6 轴关节角（度），返回官方位姿 [x, y, z, rx, ry, rz]（米、弧度）。"""
        q = [float(v) for v in joints_deg[:6]]
        pose = self.algo.rm_algo_forward_kinematics(q, 1)
        return [float(v) for v in pose[:6]]

    @staticmethod
    def _within_soft_limits(q: List[float]) -> Tuple[bool, str]:
        for i, (lo, hi) in enumerate(RM65_SOFT_LIMITS_DEG):
            if q[i] < lo or q[i] > hi:
                return False, f"J{i+1}={q[i]:.1f}° 超出软限位 [{lo:.0f}, {hi:.0f}]"
        return True, "OK"

    def ik(
        self,
        seed_joints_deg: List[float],
        target_pose: List[float],
        max_jump_override: Optional[float] = None,
        hint_joints_deg: Optional[List[float]] = None,
    ) -> Tuple[bool, Optional[List[float]], str]:
        """
        逆运动学端点解算（全解析分支择优 + 软限位 + 防甩臂跳变拦截）：
          - seed_joints_deg: 上一拍/当前 6 轴角（度），保证连续选解
          - target_pose    : 目标 6-DOF 位姿 [x, y, z, rx, ry, rz]（米、弧度）
          - hint_joints_deg: 可选的主臂当前逻辑角（5 轴或 6 轴，度），用于在竖直零位等奇异点破除肘部/腕部平局
          - 返回 (ok, q_sol_deg, reason)
        """
        seed = [float(v) for v in seed_joints_deg[:6]]
        pose = [float(v) for v in target_pose[:6]]
        jump_lim = (
            self.max_joint_jump_deg
            if max_jump_override is None
            else float(max_jump_override)
        )
        params = rm_inverse_kinematics_params_t(seed, pose, 1)

        candidates: List[List[float]] = []
        # 1. 收集全解析分支解（覆盖所有肘部/肩部分支，防竖直零位翻肘）
        try:
            all_res = self.algo.rm_algo_inverse_kinematics_all(params)
            if all_res is not None and getattr(all_res, "result", -1) == 0:
                num = int(getattr(all_res, "num", 0))
                for idx in range(num):
                    candidates.append([float(all_res.q_solve[idx][j]) for j in range(6)])
        except Exception:
            pass

        # 2. 同时加入官方单解接口的结果（其在 J5≈0° 腕部奇异处自带 J4/J6 连续稳定处理）
        ret, q_raw = self.algo.rm_algo_inverse_kinematics(params)
        if ret == 0 and q_raw is not None and len(q_raw) >= 6:
            candidates.append([float(v) for v in q_raw[:6]])

        if not candidates:
            return False, None, f"IK 无解 (ret={ret})"

        best_q: Optional[List[float]] = None
        best_cost = float("inf")
        last_reject = "IK 无合法候选解"
        target_pos = np.array(pose[:3], dtype=float)
        target_rot = euler_to_rot(pose[3:6])

        for raw_cand in candidates:
            # 周期等价归一：将每个关节角调整整数圈以最靠近 seed[i]
            q_cand = [
                seed[i] + ((raw_cand[i] - seed[i] + 180.0) % 360.0 - 180.0)
                for i in range(6)
            ]
            # 腕部共轴奇异精确修正：|J5| < 0.5° 时 J4 与 J6 共轴，
            # SDK 在此偶发 atan2(0,0) 算错 J4/J6；直接用 FK(J4=0,J6=0) 与目标旋转矩阵精确求出真实总转角
            if abs(q_cand[4]) < 0.5:
                pose_z = self.fk([q_cand[0], q_cand[1], q_cand[2], 0.0, q_cand[4], 0.0])
                if float(np.linalg.norm(np.array(pose_z[:3]) - target_pos)) < 0.002:
                    r_z = euler_to_rot(pose_z[3:6])
                    r_err = r_z.T @ target_rot
                    # 若 r_err 是绕局部 Z 轴的纯旋转，则精确恢复 total_roll = J4 + J6
                    if abs(r_err[2, 2] - 1.0) < 0.02:
                        total_roll = math.degrees(math.atan2(float(r_err[1, 0]), float(r_err[0, 0])))
                        # 归一化到最靠近 seed[3] + seed[5] 的周期
                        seed_sum = seed[3] + seed[5]
                        total_roll = seed_sum + ((total_roll - seed_sum + 180.0) % 360.0 - 180.0)
                        j6_hold = seed[5]
                        j4_new = total_roll - j6_hold
                        lo4, hi4 = RM65_SOFT_LIMITS_DEG[3]
                        if lo4 <= j4_new <= hi4:
                            q_cand[3] = j4_new
                            q_cand[5] = j6_hold
                        else:
                            q_cand[3] = max(lo4, min(hi4, j4_new))
                            q_cand[5] = total_roll - q_cand[3]

            ok_lim, lim_msg = self._within_soft_limits(q_cand)
            if not ok_lim:
                last_reject = lim_msg
                continue

            diffs = [abs(q_cand[i] - seed[i]) for i in range(6)]
            worst_i = max(range(6), key=lambda idx: diffs[idx])
            if diffs[worst_i] > jump_lim:
                last_reject = f"J{worst_i+1} 单步跳变 {diffs[worst_i]:.1f}° > {jump_lim:.1f}° (防甩臂拦截)"
                continue

            # 主代价：距上一拍关节角平方和（保证全程连续丝滑）
            cost = sum((q_cand[i] - seed[i]) ** 2 for i in range(6))
            # 奇异破平局微权重：在竖直零位 J3≈0° 时自然倾向与主臂同向弯曲，避免反肘
            if hint_joints_deg is not None:
                n_hint = min(5, len(hint_joints_deg))
                cost += 0.08 * sum((q_cand[i] - float(hint_joints_deg[i])) ** 2 for i in range(n_hint))

            if cost < best_cost:
                best_cost = cost
                best_q = q_cand

        if best_q is None:
            return False, None, last_reject
        return True, best_q, "OK"
