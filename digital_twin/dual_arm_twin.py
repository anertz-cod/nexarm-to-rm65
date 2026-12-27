#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm + RM65-B 双臂 MuJoCo 数字孪生联动主控脚本
---------------------------------------------------------------------------
说明：
  - 完全位于独立目录 E:\rm65\digital_twin\，只读复用根目录的阶段二运动学与 IK 算法，
    绝不修改根目录任何真机遥操作文件，也绝不连接/驱动真机硬件。
  - 核心闭环：
      读取 MuJoCo 中虚拟 NexArm 的 5 轴关节角 (data.qpos)
        -> NexArmFK -> CartesianTeleopMapper (6-DOF 空间映射 + 安全围栏)
        -> RM65AlgoSolver (官方 SDK Algo IK) -> SecondOrderJointSmoother
        -> 实时驱动 MuJoCo 中的虚拟 RM65-B 6 个关节！
  - 同时实时暴露双臂各关节角度、末端 3D 位置/姿态、以及 RM65 末端到水瓶瓶盖的实时距离。

常用命令：
  1. 离线全链路自检（无窗口）    : python E:\rm65\digital_twin\dual_arm_twin.py --selftest
  2. 自动演示双臂联动（有窗口）  : python E:\rm65\digital_twin\dual_arm_twin.py --mode demo
  3. 手动拖滑条联动（有窗口）    : python E:\rm65\digital_twin\dual_arm_twin.py --mode interactive
  4. 回放真机 CSV 轨迹（有窗口） : python E:\rm65\digital_twin\dual_arm_twin.py --mode replay
"""

import argparse
import csv
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np

DT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(DT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    import msvcrt
except ImportError:
    msvcrt = None

from build_scene import (  # noqa: E402
    DEFAULT_ACTIVE_LIMITS_PATH,
    SCENE_XML_PATH,
    build_dual_arm_scene,
    load_nexarm_j6_mapping,
    load_nexarm_limits_config,
)
from cartesian_mapper import (  # noqa: E402
    CartesianTeleopMapper,
    LeaderAngleSmoother,
    WorkspaceFence,
)
from nexarm_cartesian_teleop import (  # noqa: E402
    AccelMonitor5Axis,
    _is_same_blocked_target,
    clamp_logical_soft_limits,
)
from nexarm_kinematics import NexArmFK, NexArmLinkConfig  # noqa: E402
from nexarm_to_rm65 import (  # noqa: E402
    ACCEL_TRIP_LIMITS_DEG_S2,
    DEFAULT_BRAKE_FRAMES,
    DEFAULT_RECOVER_ACC_LIMITS,
    RM65_SOFT_LIMITS_DEG,
    RM65Client,
    SecondOrderJointSmoother,
    precise_sleep_until,
    windows_high_res_timer,
)
from rm65_ik_solver import RM65AlgoSolver  # noqa: E402

NEXARM_JOINT_NAMES = [
    "nexarm_joint1",
    "nexarm_joint2",
    "nexarm_joint3",
    "nexarm_joint4",
    "nexarm_joint5",
]
NEXARM_ACT_NAMES = [
    "nexarm_act_joint1",
    "nexarm_act_joint2",
    "nexarm_act_joint3",
    "nexarm_act_joint4",
    "nexarm_act_joint5",
]
NEXARM_J6_JOINT_NAME = "nexarm_gripper_base_joint"
NEXARM_J6_ACT_NAME = "nexarm_act_joint6"
RM65_JOINT_NAMES = [
    "rm65_joint_1",
    "rm65_joint_2",
    "rm65_joint_3",
    "rm65_joint_4",
    "rm65_joint_5",
    "rm65_joint_6",
]
RM65_ACT_NAMES = [
    "rm65_act_joint_1",
    "rm65_act_joint_2",
    "rm65_act_joint_3",
    "rm65_act_joint_4",
    "rm65_act_joint_5",
    "rm65_act_joint_6",
]

# 默认将 nexarm.urdf 局部关节角映射为与 RM65 逻辑坐标同向的 5 轴角符号（可在 config JSON 中覆盖）
NEXARM_URDF_TO_LOGICAL_SIGNS = (-1.0, -1.0, -1.0, 1.0, -1.0)


def clamp_5axis_soft_limits(q_deg_5: List[float], margin_deg: float = 0.5) -> List[float]:
    out = []
    for i in range(5):
        lo, hi = RM65_SOFT_LIMITS_DEG[i]
        out.append(max(lo + margin_deg, min(hi - margin_deg, float(q_deg_5[i]))))
    return out


class DualArmDigitalTwin:
    """封装 MuJoCo 双臂（含 RM65 顶端 BrainCo Revo 2 灵巧手）场景句柄、状态读取与 6-DOF 联动控制器。"""

    def __init__(
        self,
        xml_path: str = SCENE_XML_PATH,
        pos_scale: float = 2.0,
        hand_side: str = "right",
        max_speed_deg_s: float = 50.0,
        max_accel_deg_s2: float = 90.0,
        limits_config_path: str = DEFAULT_ACTIVE_LIMITS_PATH,
        enable_accel_guard: bool = True,
        brake_frames: int = DEFAULT_BRAKE_FRAMES,
        accel_sample_dt: float = 0.20,
    ):
        if not os.path.exists(xml_path):
            build_dual_arm_scene(xml_path, hand_side=hand_side, limits_config_path=limits_config_path)
        self.xml_path = xml_path
        self.hand_side = "left" if str(hand_side).lower() == "left" else "right"
        _, z_off, s_pose, signs = load_nexarm_limits_config(limits_config_path)
        self.nexarm_zero_offset_deg = [
            float(z_off.get(f"joint{i+1}", 0.0)) for i in range(5)
        ]
        self.nexarm_start_pose_deg = [
            float(s_pose.get(f"joint{i+1}", self.nexarm_zero_offset_deg[i])) for i in range(5)
        ]
        self.nexarm_j6_zero_deg = float(z_off.get("joint6", z_off.get("gripper_base_joint", 0.0)))
        self.nexarm_j6_start_deg = float(
            s_pose.get("joint6", s_pose.get("gripper_base_joint", self.nexarm_j6_zero_deg))
        )
        self.j6_sign, self.j6_scale, self.j6_rm65_limits = load_nexarm_j6_mapping(limits_config_path)
        self.joint_signs = [float(signs[i]) for i in range(5)] if len(signs) >= 5 else list(NEXARM_URDF_TO_LOGICAL_SIGNS)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # 缓存关节 qpos 地址、执行器 ID 与末端 site ID
        self.nex_qpos_ids = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in NEXARM_JOINT_NAMES
        ]
        self.nex_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in NEXARM_ACT_NAMES
        ]
        j6_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, NEXARM_J6_JOINT_NAME)
        self.nex_j6_qpos_id = int(self.model.jnt_qposadr[j6_jid]) if j6_jid >= 0 else -1
        self.nex_j6_act_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, NEXARM_J6_ACT_NAME)
        )
        self.rm_qpos_ids = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in RM65_JOINT_NAMES
        ]
        self.rm_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in RM65_ACT_NAMES
        ]
        # 缓存 BrainCo Revo 2 灵巧手 11 个执行器（名称前缀 rm65_revo2_act_{side}_...）
        s = self.hand_side
        self.revo2_act_map = {}
        for suffix in (
            "thumb_metacarpal_joint",
            "thumb_proximal_joint",
            "thumb_distal_joint",
            "index_proximal_joint",
            "index_distal_joint",
            "middle_proximal_joint",
            "middle_distal_joint",
            "ring_proximal_joint",
            "ring_distal_joint",
            "pinky_proximal_joint",
            "pinky_distal_joint",
        ):
            act_name = f"rm65_revo2_act_{s}_{suffix}"
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if aid >= 0:
                self.revo2_act_map[suffix] = aid

        self.nex_ee_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "nexarm_ee_site")
        self.rm_ee_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rm65_ee_site")
        self.grasp_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rm65_revo2_grasp_site")
        self.cap_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_cap_site")

        # 复用阶段二运动学、空间映射、安全围栏与官方 SDK IK
        self.fk = NexArmFK(NexArmLinkConfig())
        self.solver = RM65AlgoSolver(max_joint_jump_deg=35.0)
        self.fence = WorkspaceFence()
        self.mapper = CartesianTeleopMapper(
            pos_scale=pos_scale,
            base_yaw_deg=0.0,
            mode="pose",
            fence=self.fence,
        )

        # 初始归零并将虚拟 NexArm 直接初始化到自定义启动姿势 start_pose_deg
        mujoco.mj_resetData(self.model, self.data)
        for i in range(5):
            rad = math.radians(self.nexarm_start_pose_deg[i])
            self.data.qpos[self.nex_qpos_ids[i]] = rad
            self.data.ctrl[self.nex_act_ids[i]] = rad
        if self.nex_j6_qpos_id >= 0:
            j6_rad = math.radians(self.nexarm_j6_start_deg)
            self.data.qpos[self.nex_j6_qpos_id] = j6_rad
            if self.nex_j6_act_id >= 0:
                self.data.ctrl[self.nex_j6_act_id] = j6_rad
        mujoco.mj_forward(self.model, self.data)

        p_m0, r_m0 = self.fk.fk_from_logical_deg([0.0] * 5, include_tip=True)
        init_rm_pose = self.solver.fk([0.0] * 6)
        self.mapper.set_anchor(p_m0, r_m0, init_rm_pose)

        self.leader_sm = LeaderAngleSmoother(
            [0.0] * 5,
            max_speed_deg_s=max(max_speed_deg_s * 1.2, 30.0),
            max_accel_deg_s2=max(max_accel_deg_s2 * 1.3, 50.0),
        )
        self.joint_sm = SecondOrderJointSmoother(
            [0.0] * 6,
            max_speed_deg_s=max_speed_deg_s,
            max_accel_deg_s2=max_accel_deg_s2,
        )
        self.seed_q = [0.0] * 6
        self.last_ik_note = "OK"
        self.last_fence_notes: List[str] = []
        self.last_valid_q_log = [0.0] * 5
        self.blocked_target = None

        # 复用阶段二 5 轴瞬时角加速度安全锁死系统（ACTIVE / BRAKING / LOCKED_HOLD / SYNCING）
        self.enable_accel_guard = bool(enable_accel_guard)
        self.brake_frames = max(4, int(brake_frames))
        self.accel_sample_dt = max(0.05, float(accel_sample_dt))
        self.monitor = AccelMonitor5Axis(
            trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
            recover_acc_limits=DEFAULT_RECOVER_ACC_LIMITS,
            enabled=self.enable_accel_guard,
        )
        self.motion_state = "ACTIVE"
        self.last_accel_info = {"worst_axis": 1, "worst_ratio": 0.0, "trip_axis": None, "trip_acc": 0.0}
        self._sim_time = 0.0
        self._last_accel_sample_t = -1.0
        self._last_cmd_rm_deg = [0.0] * 6
        self._last_rm_target_6 = [0.0] * 6
        # 以两帧静止状态预热加速度监测器（prev_vel=0），确保启动后第一下猛拨也能立刻被捕获
        self.monitor.update([0.0] * 5, -self.accel_sample_dt, allow_recover=False)
        self.monitor.update([0.0] * 5, 0.0, allow_recover=False)
        self._last_accel_sample_t = 0.0

    def sync_from_real_rm65(self, arm_deg: List[float], init_sync: bool = True) -> bool:
        """
        真机桥接启动前对齐：
          - 将虚拟 RM65 与二阶平滑器起点严格对齐到真机 RM65 当前真实 6 轴角（0 跳变起步）；
          - 若 init_sync=True，进入 SYNCING 柔和追齐到当前虚拟 NexArm 姿态；
          - 若 init_sync=False，将虚拟 NexArm 当前姿态原地重锚到真机当前姿态（原地静止起步）。
        返回是否进入 SYNCING 状态。
        """
        arm6 = [float(v) for v in arm_deg[:6]]
        for i in range(6):
            rad = math.radians(arm6[i])
            self.data.qpos[self.rm_qpos_ids[i]] = rad
            self.data.ctrl[self.rm_act_ids[i]] = rad
        mujoco.mj_forward(self.model, self.data)

        self.seed_q = list(arm6)
        self.joint_sm.pos = list(arm6)
        self.joint_sm.vel = [0.0] * 6
        self.leader_sm.reset(arm6[:5])
        self.last_valid_q_log = list(arm6[:5])
        self.blocked_target = None
        self._last_cmd_rm_deg = list(arm6)
        self._last_rm_target_6 = list(arm6)

        nex_urdf_deg = self.read_nexarm_qpos_deg()
        if not init_sync:
            # 原地相对锚定：将当前虚拟 NexArm 位置对齐到真机当前角
            for i in range(5):
                self.nexarm_zero_offset_deg[i] = nex_urdf_deg[i] - arm6[i] / self.joint_signs[i]
            self.nexarm_j6_zero_deg = self.read_nexarm_j6_deg()
            p_m0, r_m0 = self.fk.fk_from_logical_deg(arm6[:5], include_tip=True)
            self.mapper.set_anchor(p_m0, r_m0, self.solver.fk(arm6))

        q_log_now = [
            self.joint_signs[i] * (nex_urdf_deg[i] - self.nexarm_zero_offset_deg[i])
            for i in range(5)
        ]
        self.monitor = AccelMonitor5Axis(
            trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
            recover_acc_limits=DEFAULT_RECOVER_ACC_LIMITS,
            enabled=self.enable_accel_guard,
        )
        self._sim_time = 0.0
        self._last_accel_sample_t = 0.0
        self.monitor.update(q_log_now, -self.accel_sample_dt, allow_recover=False)
        self.monitor.update(q_log_now, 0.0, allow_recover=False)

        if init_sync:
            q_clamped, _ = clamp_logical_soft_limits(q_log_now, margin_deg=0.5)
            max_diff = max(abs(q_clamped[i] - arm6[i]) for i in range(5))
            if max_diff > 1.0:
                self.motion_state = "SYNCING"
                return True
        self.motion_state = "ACTIVE"
        return False

    def read_nexarm_qpos_deg(self) -> List[float]:
        """直接从 MuJoCo data.qpos 读取虚拟 NexArm 5 轴实时角度（度）。"""
        return [math.degrees(float(self.data.qpos[idx])) for idx in self.nex_qpos_ids]

    def read_nexarm_j6_deg(self) -> float:
        """直接从 MuJoCo data.qpos 读取虚拟 NexArm J6（gripper_base_joint）实时角度（度）。"""
        if self.nex_j6_qpos_id < 0:
            return 0.0
        return math.degrees(float(self.data.qpos[self.nex_j6_qpos_id]))

    def set_nexarm_j6_ctrl_deg(self, deg: float):
        """设置虚拟 NexArm J6 执行器目标角度（度）。"""
        if self.nex_j6_act_id >= 0:
            self.data.ctrl[self.nex_j6_act_id] = math.radians(float(deg))

    def read_rm65_qpos_deg(self) -> List[float]:
        """直接从 MuJoCo data.qpos 读取虚拟 RM65 6 轴实时角度（度）。"""
        return [math.degrees(float(self.data.qpos[idx])) for idx in self.rm_qpos_ids]

    def set_nexarm_ctrl_deg(self, deg_5: List[float]):
        """设置虚拟 NexArm 5 个执行器目标角度（度）。"""
        for i, act_id in enumerate(self.nex_act_ids):
            self.data.ctrl[act_id] = math.radians(float(deg_5[i]))

    def set_rm65_ctrl_deg(self, deg_6: List[float]):
        """设置虚拟 RM65 6 个执行器目标角度（度）。"""
        for i, act_id in enumerate(self.rm_act_ids):
            self.data.ctrl[act_id] = math.radians(float(deg_6[i]))

    def set_revo2_grip(self, grip_ratio: float):
        """
        控制 BrainCo Revo 2 灵巧手开合（grip_ratio ∈ [0.0 张开, 1.0 抓握]），
        自动按官方 URDF mimic 耦合倍率（拇指 1.0，四指 1.155）协同驱动全部 11 关节。
        """
        g = max(0.0, min(1.0, float(grip_ratio)))
        targets = {
            "thumb_metacarpal_joint": 1.15 * g,
            "thumb_proximal_joint": 0.78 * g,
            "thumb_distal_joint": 0.78 * g * 1.0,
            "index_proximal_joint": 1.15 * g,
            "index_distal_joint": 1.15 * g * 1.155,
            "middle_proximal_joint": 1.15 * g,
            "middle_distal_joint": 1.15 * g * 1.155,
            "ring_proximal_joint": 1.15 * g,
            "ring_distal_joint": 1.15 * g * 1.155,
            "pinky_proximal_joint": 1.15 * g,
            "pinky_distal_joint": 1.15 * g * 1.155,
        }
        for name, val in targets.items():
            aid = self.revo2_act_map.get(name)
            if aid is not None:
                self.data.ctrl[aid] = val

    def get_state_snapshot(self) -> Dict[str, object]:
        """读取双臂完整状态（关节角、末端/抓握点 3D 位置、水瓶瓶盖位置与距离），可直接供模仿学习录制。"""
        nex_deg = self.read_nexarm_qpos_deg()
        rm_deg = self.read_rm65_qpos_deg()
        nex_ee = self.data.site_xpos[self.nex_ee_site].copy()
        rm_ee = self.data.site_xpos[self.rm_ee_site].copy()
        ref_site = self.grasp_site if self.grasp_site >= 0 else self.rm_ee_site
        grasp_pos = self.data.site_xpos[ref_site].copy()
        cap_pos = self.data.site_xpos[self.cap_site].copy()
        dist_cap_mm = float(np.linalg.norm(grasp_pos - cap_pos)) * 1000.0
        return {
            "nexarm_deg": nex_deg,
            "nexarm_j6_deg": self.read_nexarm_j6_deg(),
            "rm65_deg": rm_deg,
            "nexarm_ee_xyz": nex_ee,
            "rm65_ee_xyz": rm_ee,
            "revo2_grasp_xyz": grasp_pos,
            "bottle_cap_xyz": cap_pos,
            "rm65_to_cap_mm": dist_cap_mm,
            "ik_note": self.last_ik_note,
            "fence_notes": list(self.last_fence_notes),
            "motion_state": self.motion_state,
            "accel_info": dict(self.last_accel_info),
        }

    def step_teleop_coupling(self, dt: float = 0.01) -> Tuple[List[float], bool]:
        """
        单步联动更新（含 5 轴瞬时角加速度 4 态安全锁死保护）：
          1. 从 MuJoCo 读取虚拟 NexArm 实时 5+1 轴关节角；
          2. 固定 5Hz 采样窗口执行 AccelMonitor5Axis 监测：
             - ACTIVE -> 超限 TRIP -> BRAKING (柔和多帧减速刹停) -> LOCKED_HOLD (静默锁死)
             - 停稳后 5 轴加速度回落至 1/6 以下 -> RECOVER -> SYNCING (柔和追齐) -> ACTIVE
          3. 经 NexArmFK -> 6-DOF 空间映射 -> 官方 SDK IK + J6 法兰叠加 -> 二阶静音平滑
             -> 驱动虚拟 RM65，并返回 (cmd_rm_deg, should_send_canfd) 供真机安全桥接使用。
        """
        self._sim_time += dt
        nex_urdf_deg = self.read_nexarm_qpos_deg()
        q_log_raw = [
            self.joint_signs[i] * (nex_urdf_deg[i] - self.nexarm_zero_offset_deg[i])
            for i in range(5)
        ]

        # 固定节拍采样 5 轴角加速度（避免 100Hz 数值微分噪声误触发）
        if (self._sim_time - self._last_accel_sample_t) >= (self.accel_sample_dt - 1e-6):
            self._last_accel_sample_t = self._sim_time
            _, event, info = self.monitor.update(
                q_log_raw,
                self._sim_time,
                allow_recover=(self.motion_state == "LOCKED_HOLD"),
            )
            self.last_accel_info = info
            if event == "TRIP":
                self.motion_state = "BRAKING"
                self.joint_sm.begin_soft_stop(brake_frames=self.brake_frames)
                print(
                    f"\n>>> [!!! 加速度突变 -> 柔和刹停 BRAKING !!!] "
                    f"虚NexArm J{info['trip_axis']} |a|={info['trip_acc']:.1f}°/s² 超限！正平滑减速..."
                )
            elif event == "RECOVER":
                self.seed_q = list(self.joint_sm.pos)
                self.joint_sm.vel = [0.0] * 6
                self.leader_sm.reset(self.seed_q[:5])
                self.last_valid_q_log = list(self.seed_q[:5])
                self.blocked_target = None
                q_c, _ = clamp_logical_soft_limits(q_log_raw, margin_deg=0.5)
                max_diff = max(abs(q_c[i] - self.seed_q[i]) for i in range(5))
                if max_diff > 1.0:
                    self.motion_state = "SYNCING"
                    print(
                        f"\n>>> [=== 满足解锁条件 -> 柔和位置同步 SYNCING ===] "
                        f"最大轴差 {max_diff:.1f}°，正按低速柔和追齐..."
                    )
                else:
                    self.motion_state = "ACTIVE"
                    print("\n>>> [=== 加速度回落 -> 位置已对齐，恢复跟随 ACTIVE ===]")

        should_send_canfd = False
        if self.motion_state in ("ACTIVE", "SYNCING"):
            q_log_target, lim_notes = clamp_logical_soft_limits(q_log_raw, margin_deg=0.5)
            p_m_chk, r_m_chk = self.fk.fk_from_logical_deg(q_log_target, include_tip=True)
            chk_pose, _, _ = self.mapper.map_target_pose(p_m_chk, r_m_chk)
            ik_blocked = _is_same_blocked_target(self.blocked_target, chk_pose, q_log_target)

            if not ik_blocked:
                self.blocked_target = None
                qm_mid = self.leader_sm.step(q_log_target, dt=dt, input_period_s=0.05)
                pm_mid, rm_mid = self.fk.fk_from_logical_deg(qm_mid, include_tip=True)
                mid_pose, _, fence_notes = self.mapper.map_target_pose(pm_mid, rm_mid)
                self.last_fence_notes = list(fence_notes) + lim_notes

                ok, q_sol, reason = self.solver.ik(self.seed_q, mid_pose, hint_joints_deg=qm_mid)
                if ok and q_sol is not None:
                    self.seed_q = q_sol
                    self.last_valid_q_log = list(qm_mid)
                    self.last_ik_note = "OK"
                else:
                    self.leader_sm.reset(self.last_valid_q_log)
                    self.blocked_target = (list(chk_pose[:3]), list(q_log_target))
                    self.last_ik_note = reason
            else:
                self.last_fence_notes = list(lim_notes)

            # 将虚拟 NexArm J6（主臂扳机）叠加映射到 RM65 J6（顶端法兰旋转轴），
            # 不污染 5 轴 IK 种子，且受 RM65 防绕线软限位与二阶平滑保护
            rm_target_6 = list(self.seed_q)
            nex_j6_deg = self.read_nexarm_j6_deg()
            j6_delta_deg = self.j6_sign * self.j6_scale * (nex_j6_deg - self.nexarm_j6_zero_deg)
            lo6, hi6 = self.j6_rm65_limits
            rm_target_6[5] = max(lo6, min(hi6, self.seed_q[5] + j6_delta_deg))
            self._last_rm_target_6 = rm_target_6

            cmd_rm_deg = self.joint_sm.step(rm_target_6, dt=dt, input_period_s=0.02)
            should_send_canfd = True

            if self.motion_state == "SYNCING":
                rem_deg = max(abs(rm_target_6[i] - cmd_rm_deg[i]) for i in range(6))
                if rem_deg <= 0.8 and max(abs(q_log_target[i] - self.last_valid_q_log[i]) for i in range(5)) <= 1.0:
                    self.motion_state = "ACTIVE"
                    print(">>> [=== 6-DOF 位置同步完成 -> 恢复正常跟随 ACTIVE ===]")
                elif self.blocked_target is not None and rem_deg <= 0.8:
                    self.motion_state = "ACTIVE"
                    print(f">>> [=== 同步目标到达边界 -> 恢复跟随 ACTIVE ===] ({self.last_ik_note})")

        elif self.motion_state == "BRAKING":
            cmd_rm_deg, stopped = self.joint_sm.step_soft_stop(dt=dt)
            should_send_canfd = True
            if stopped:
                self.motion_state = "LOCKED_HOLD"
                self.seed_q = list(cmd_rm_deg)
                self.leader_sm.reset(cmd_rm_deg[:5])
                self.last_valid_q_log = list(cmd_rm_deg[:5])
                print(">>> [柔和刹停完成 -> 静默锁死 LOCKED_HOLD] RM65 已平稳停住，松开滑条停稳后自动柔和恢复...")
        else:
            # LOCKED_HOLD：静默锁死，不再向真机下发移动指令
            cmd_rm_deg = list(self.joint_sm.pos)
            should_send_canfd = False

        self._last_cmd_rm_deg = list(cmd_rm_deg)
        self.set_rm65_ctrl_deg(cmd_rm_deg)

        # 按 MuJoCo 步长推进物理引擎
        n_sub = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(n_sub):
            mujoco.mj_step(self.model, self.data)
        return cmd_rm_deg, should_send_canfd


def demo_nexarm_trajectory(t_sec: float) -> List[float]:
    """生成一段优雅平滑的虚拟 NexArm 5 轴演示轨迹（度），展示全轴同步联动与靠近水瓶效果。"""
    phase = t_sec % 16.0
    if phase < 4.0:
        # 阶段 1：底座转向 + 大臂前倾 + 小臂弯曲，伸向水瓶上方
        u = 0.5 * (1.0 - math.cos(math.pi * phase / 4.0))
        return [-22.0 * u, -32.0 * u, 42.0 * u, 15.0 * u, -20.0 * u]
    elif phase < 8.0:
        # 阶段 2：在水瓶附近做小幅姿态扫描（验证 6-DOF 姿态同步）
        s = math.sin(math.pi * (phase - 4.0) / 2.0)
        return [-22.0 + 18.0 * s, -32.0 + 8.0 * s, 42.0 + 10.0 * s, 15.0 + 25.0 * s, -20.0 + 15.0 * s]
    elif phase < 12.0:
        # 阶段 3：转向另一侧展示大范围 5 轴联动
        u = 0.5 * (1.0 - math.cos(math.pi * (phase - 8.0) / 4.0))
        return [-22.0 + 55.0 * u, -32.0 + 12.0 * u, 42.0 - 20.0 * u, 15.0 - 30.0 * u, -20.0 + 35.0 * u]
    else:
        # 阶段 4：柔和回到竖直零位
        u = 0.5 * (1.0 - math.cos(math.pi * (phase - 12.0) / 4.0))
        return [33.0 * (1.0 - u), -20.0 * (1.0 - u), 22.0 * (1.0 - u), -15.0 * (1.0 - u), 15.0 * (1.0 - u)]


def load_replay_csv(csv_path: str) -> List[Tuple[float, List[float]]]:
    """加载历史 CSV 轨迹，提取前 5 轴相对起始帧的角度变化。"""
    rows: List[Tuple[float, List[float]]] = []
    if not os.path.exists(csv_path):
        return rows
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        base_deg = None
        t0 = None
        for r in reader:
            try:
                t = float(r.get("t_sec", r.get("time", 0.0)))
                degs = [float(r[f"j{i+1}_deg"]) for i in range(5)]
            except (KeyError, ValueError, TypeError):
                continue
            if base_deg is None:
                base_deg = degs
                t0 = t
            rel = [max(-85.0, min(85.0, degs[i] - base_deg[i])) for i in range(5)]
            rows.append((t - t0, rel))
    return rows


def run_selftest(hand_side: str = "right"):
    print(f"== 1. 构建并加载 NexArm + RM65-B + BrainCo Revo 2 ({hand_side}) 双臂 MuJoCo 场景 ==")
    xml_path = build_dual_arm_scene(SCENE_XML_PATH, hand_side=hand_side)
    twin = DualArmDigitalTwin(xml_path, hand_side=hand_side, enable_accel_guard=False)
    assert len(twin.revo2_act_map) == 11, f"Revo 2 执行器数量异常: {len(twin.revo2_act_map)}"

    print("== 2. 验证『移动虚拟 NexArm -> 驱动虚拟 RM65 + Revo 2 抓握』闭环与实时状态读取 ==")
    snap0 = twin.get_state_snapshot()
    print(
        f"  初始状态 | NexArm={np.round(snap0['nexarm_deg'], 1).tolist()}° "
        f"| RM65={np.round(snap0['rm65_deg'], 1).tolist()}° "
        f"| Revo2掌心距瓶盖={snap0['rm65_to_cap_mm']:.1f} mm"
    )

    # 给虚拟 NexArm 下发相对启动位置的增量目标角度 + J6 法兰旋转 + Revo 2 抓握，运行 2.5 秒仿真
    delta_nex = [-25.0, -30.0, -35.0, 20.0, -15.0]
    target_nex = [twin.nexarm_start_pose_deg[i] + delta_nex[i] for i in range(5)]
    twin.set_nexarm_ctrl_deg(target_nex)
    # 自适应读取当前已校准的 J6 范围，向可用行程更大的一侧移动 50%
    j6_lo_rad, j6_hi_rad = twin.model.jnt_range[
        mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_JOINT, NEXARM_J6_JOINT_NAME)
    ]
    j6_lo, j6_hi = math.degrees(float(j6_lo_rad)), math.degrees(float(j6_hi_rad))
    up_room = j6_hi - twin.nexarm_j6_start_deg
    dn_room = twin.nexarm_j6_start_deg - j6_lo
    delta_j6 = 0.5 * up_room if up_room >= dn_room else -0.5 * dn_room
    twin.set_nexarm_j6_ctrl_deg(twin.nexarm_j6_start_deg + delta_j6)
    twin.set_revo2_grip(0.85)
    for _ in range(250):
        twin.step_teleop_coupling(dt=0.01)

    snap1 = twin.get_state_snapshot()
    expected_rm_j6 = max(
        twin.j6_rm65_limits[0],
        min(twin.j6_rm65_limits[1], twin.j6_sign * twin.j6_scale * delta_j6),
    )
    print(
        f"  联动 2.5s | NexArm={np.round(snap1['nexarm_deg'], 1).tolist()}° (J6={snap1['nexarm_j6_deg']:.1f}°) "
        f"| RM65={np.round(snap1['rm65_deg'], 1).tolist()}° "
        f"| Revo2掌心={np.round(snap1['revo2_grasp_xyz']*1000, 1).tolist()} mm "
        f"| 距瓶盖={snap1['rm65_to_cap_mm']:.1f} mm | IK={snap1['ik_note']}"
    )
    assert abs((snap1["nexarm_deg"][0] - twin.nexarm_start_pose_deg[0]) - (-25.0)) < 2.0, "虚拟 NexArm 未正常运动"
    assert abs((snap1["nexarm_j6_deg"] - twin.nexarm_j6_start_deg) - delta_j6) < 2.0, "虚拟 NexArm J6 未正常运动"
    assert abs(snap1["rm65_deg"][0] - 25.0) < 3.0, "虚拟 RM65 J1 未随虚拟 NexArm 联动"
    assert abs(snap1["rm65_deg"][1] - 30.0) < 3.0, "虚拟 RM65 J2 未随虚拟 NexArm 联动"
    assert abs(snap1["rm65_deg"][2] - 35.0) < 3.0, "虚拟 RM65 J3 未随虚拟 NexArm 联动"
    assert abs(snap1["rm65_deg"][5] - expected_rm_j6) < 4.0, (
        f"虚拟 RM65 J6 未随虚拟 NexArm J6 联动: {snap1['rm65_deg'][5]:.1f}° vs 期望 {expected_rm_j6:.1f}°"
    )

    print("== 3. 验证 5 轴瞬时角加速度 4 态安全锁死系统 (ACTIVE->BRAKING->LOCKED_HOLD->SYNCING->ACTIVE) ==")
    twin_safe = DualArmDigitalTwin(
        xml_path,
        hand_side=hand_side,
        max_speed_deg_s=20.0,
        max_accel_deg_s2=30.0,
        enable_accel_guard=True,
    )
    # 模拟突然猛拨 J2 滑条 +45° -> 必须触发 BRAKING -> LOCKED_HOLD
    seen_states = {twin_safe.motion_state}
    seen_hold_silent = False
    flick_target = list(twin_safe.nexarm_start_pose_deg)
    flick_target[1] -= 45.0
    twin_safe.set_nexarm_ctrl_deg(flick_target)
    for _ in range(500):
        _, send_flag = twin_safe.step_teleop_coupling(dt=0.01)
        seen_states.add(twin_safe.motion_state)
        if twin_safe.motion_state == "LOCKED_HOLD" and (not send_flag):
            seen_hold_silent = True
    assert "BRAKING" in seen_states, f"猛拨滑条未触发 BRAKING: {seen_states}"
    assert "LOCKED_HOLD" in seen_states and seen_hold_silent, f"未进入静默锁死 LOCKED_HOLD: {seen_states}"
    assert "SYNCING" in seen_states, f"停稳后未进入柔和同步 SYNCING: {seen_states}"
    assert twin_safe.motion_state == "ACTIVE", f"同步完成后应恢复 ACTIVE，当前={twin_safe.motion_state}"
    print(f"  4 态安全锁死闭环验证 OK: 历经状态={sorted(seen_states)}, 最终状态={twin_safe.motion_state}")

    print("== 4. 验证 3 个虚拟相机（全局 / 桌面第三视角 / 腕部）离屏渲染 ==")
    renderer = mujoco.Renderer(twin.model, height=240, width=320)
    for cam_name in ("overview_cam", "rm65_table_cam", "rm65_wrist_cam"):
        renderer.update_scene(twin.data, camera=cam_name)
        rgb = renderer.render()
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8 and rgb.std() > 5.0
        print(f"  相机 {cam_name:16s} 渲染 OK: shape={rgb.shape}, mean={rgb.mean():.1f}")
    renderer.close()

    print("\n[双臂 + Revo 2 + 安全锁死桥接自检全部通过] 一切就绪！")


def run_viewer(
    mode: str,
    csv_path: str,
    hand_side: str = "right",
    max_speed: Optional[float] = None,
    max_accel: Optional[float] = None,
    limits_config: str = DEFAULT_ACTIVE_LIMITS_PATH,
    enable_accel_guard: bool = True,
    brake_frames: int = DEFAULT_BRAKE_FRAMES,
    bridge_live: bool = False,
    rm65_ip: str = "192.168.31.18",
    init_sync: bool = True,
    radio: int = 600,
):
    # 真机安全桥接强制默认低速 (20°/s, 30°/s²) 且仅允许手动交互模式
    if bridge_live:
        if mode != "interactive":
            print("[安全提示] --bridge-live 真机桥接仅允许在 interactive 模式下运行，已自动切换为 interactive。")
            mode = "interactive"
        eff_speed = 20.0 if max_speed is None else float(max_speed)
        eff_accel = 30.0 if max_accel is None else float(max_accel)
    else:
        eff_speed = 50.0 if max_speed is None else float(max_speed)
        eff_accel = 90.0 if max_accel is None else float(max_accel)

    xml_path = build_dual_arm_scene(
        SCENE_XML_PATH, hand_side=hand_side, limits_config_path=limits_config
    )
    twin = DualArmDigitalTwin(
        xml_path,
        hand_side=hand_side,
        max_speed_deg_s=eff_speed,
        max_accel_deg_s2=eff_accel,
        limits_config_path=limits_config,
        enable_accel_guard=enable_accel_guard,
        brake_frames=brake_frames,
    )
    replay_rows = load_replay_csv(csv_path) if mode == "replay" else []
    if mode == "replay" and not replay_rows:
        print(f"[提示] 未在 {csv_path} 解析到可用轨迹，自动切换为 demo 演示模式。")
        mode = "demo"

    rm: Optional[RM65Client] = None
    if bridge_live:
        rm = RM65Client(rm65_ip)
        rm.connect()
        arm_deg, _, err = rm.get_state()
        if err not in (0, [0], None):
            print(f"[错误] 真机 RM65 ({rm65_ip}) 存在故障码 {err}，已拒绝启动！请先清除故障。")
            rm.close()
            return

        print("\n" + "!" * 78)
        print(f"  即将启动【虚拟 NexArm (MuJoCo) -> 真机 RM65 ({rm65_ip}:8080)】安全桥接！")
        print(f"  - 真机 RM65 当前真实 6 轴(°): {[round(v, 2) for v in arm_deg]}")
        print(f"  - 初始同步策略 : {'柔和对齐到虚拟 NexArm 初始姿势 (SYNCING)' if init_sync else '原地锚定 (0 初始位移)'}")
        print(f"  - 低速静音限幅 : 最大角速度 {eff_speed:.1f} °/s | 最大角加速度 {eff_accel:.1f} °/s² (J2/J3 柔化 65%/60%)")
        print(f"  - 5 轴加速度锁 : {'已开启 (猛拖滑条自动柔和刹停 -> 静默锁死 -> 停稳自动同步恢复)' if enable_accel_guard else '已关闭'}")
        print(f"  - 空间安全围栏 : 桌面墙 Z>=150mm | 球壳限制 | 软限位保护 | J6 防绕线 ±170°")
        print(f"  - 毫秒级急停   : 终端拍【空格 / ESC / q / Ctrl+C】或直接关闭 MuJoCo 窗口立即停机！")
        print("!" * 78)
        confirm = input("确认真机 RM65 周围已净空并启动真机安全桥接？请输入 yes 回车: ").strip()
        if confirm.upper() != "YES":
            print("已取消真机安全桥接。")
            rm.close()
            return

        # 按下 yes 回车瞬间再次刷新真机状态，确保 0 跳变起步
        arm_deg, _, err = rm.get_state()
        if err not in (0, [0], None):
            print(f"[错误] 启动前复检发现真机故障码 {err}，已中止。")
            rm.close()
            return
        syncing = twin.sync_from_real_rm65(arm_deg, init_sync=init_sync)
        if syncing:
            print("[初始同步] 已捕获真机当前位置，正以低速柔和同步到虚拟 NexArm 启动姿态（随时可拍空格急停）...")
        else:
            print("[就绪] 真机 RM65 已与虚拟双臂对齐，直接进入安全跟随！")

    print("\n" + "=" * 76)
    title_tag = f"【真机安全桥接 -> {rm65_ip}】" if bridge_live else "【纯离线 MuJoCo 数字孪生】"
    print(f"  NexArm + RM65-B 双臂系统已启动 {title_tag} | 模式: {mode}")
    print(f"  - 限速: {eff_speed:.1f}°/s, 限加: {eff_accel:.1f}°/s² | 5轴加速度锁死: {'开启' if enable_accel_guard else '关闭'}")
    if mode == "interactive":
        print("  - 操作方法 : 展开右侧【Control】面板，拖动 nexarm_act_joint1~6 滑条，")
        print("               其中 1~5 控制 6-DOF 空间跟随，6 控制 RM65 J6 顶端法兰旋转！")
    elif mode == "demo":
        print("  - 操作方法 : 自动演示虚拟 NexArm 带动虚拟 RM65 同步 6-DOF 联动；")
        print("               按空格可暂停，鼠标左/右键旋转缩放视角，按 [ / ] 切换虚拟相机视角！")
    else:
        print(f"  - 操作方法 : 正在循环回放 {os.path.basename(csv_path)} ({len(replay_rows)} 帧) 驱动双臂！")
    if bridge_live:
        print("  - 随时急停 : 终端拍【空格 / ESC / q / Ctrl+C】或直接关闭 MuJoCo 窗口！")
    print("=" * 76 + "\n")

    dt = 0.01
    t0 = time.monotonic()
    last_print = 0.0
    step_idx = 0

    try:
        with windows_high_res_timer():
            with mujoco.viewer.launch_passive(twin.model, twin.data) as viewer:
                viewer.cam.lookat[:] = [-0.08, 0.02, 0.34]
                viewer.cam.distance = 1.65
                viewer.cam.elevation = -22.0
                viewer.cam.azimuth = 90.0

                next_perf = time.perf_counter() + dt
                while viewer.is_running():
                    if bridge_live and msvcrt is not None and msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in (" ", "\x1b", "q", "Q"):
                            if rm is not None:
                                rm.emergency_stop()
                            print("\n[急停] 检测到按键，已立即向真机 RM65 发送 set_arm_stop 停止！")
                            break

                    elapsed = time.monotonic() - t0
                    if mode == "demo":
                        rel_demo = demo_nexarm_trajectory(elapsed)
                        twin.set_nexarm_ctrl_deg([
                            twin.nexarm_start_pose_deg[i] + rel_demo[i] for i in range(5)
                        ])
                        phase = elapsed % 16.0
                        if 4.0 <= phase < 8.0:
                            grip = 0.5 * (1.0 - math.cos(math.pi * (phase - 4.0) / 2.0))
                            j6_demo = 45.0 * math.sin(math.pi * (phase - 4.0) / 2.0)
                        else:
                            grip = 0.0
                            j6_demo = 0.0
                        twin.set_nexarm_j6_ctrl_deg(twin.nexarm_j6_start_deg + j6_demo)
                        twin.set_revo2_grip(grip)
                    elif mode == "replay":
                        dur = max(0.5, replay_rows[-1][0])
                        t_mod = elapsed % dur
                        idx = 0
                        for k, (tk, _) in enumerate(replay_rows):
                            if tk <= t_mod:
                                idx = k
                            else:
                                break
                        twin.set_nexarm_ctrl_deg(replay_rows[idx][1])

                    cmd_rm_deg, should_send = twin.step_teleop_coupling(dt=dt)
                    if bridge_live and rm is not None and should_send:
                        rm.movej_canfd(cmd_rm_deg, follow=True, trajectory_mode=2, radio=radio)

                    step_idx += 1
                    # 真机桥接时每 2 拍 (50Hz) 刷新一次窗口渲染，保证 100Hz CANFD 透传零卡顿
                    if (not bridge_live) or (step_idx % 2 == 0):
                        viewer.sync()

                    if bridge_live and rm is not None and (step_idx % 25 == 0):
                        fb = rm.poll_nonblocking_msg()
                        if fb:
                            print(f"[RM65 反馈] {fb}")

                    now = time.monotonic()
                    if now - last_print >= 0.6:
                        last_print = now
                        snap = twin.get_state_snapshot()
                        nex6 = [round(v, 1) for v in snap["nexarm_deg"]] + [round(snap["nexarm_j6_deg"], 1)]
                        pct = snap["accel_info"]["worst_ratio"] * 100.0
                        ax_w = snap["accel_info"]["worst_axis"]
                        tag = "LIVE真机桥接" if bridge_live else "双臂孪生"
                        print(
                            f"[{tag} t={elapsed:5.1f}s | {snap['motion_state']} | J{ax_w} {pct:3.0f}% | IK={snap['ik_note']}] "
                            f"虚NexArm(°):{nex6} -> "
                            f"RM65(°):{[round(v, 1) for v in snap['rm65_deg']]} | "
                            f"距瓶盖:{snap['rm65_to_cap_mm']:5.1f}mm"
                        )

                    precise_sleep_until(next_perf)
                    next_perf += dt
                    now_p = time.perf_counter()
                    if next_perf < now_p - 0.05:
                        next_perf = now_p + dt
    except KeyboardInterrupt:
        print("\n[停止] 检测到 Ctrl+C，正在安全停机...")
    finally:
        if rm is not None:
            rm.emergency_stop()
            rm.close()
            print("[安全断开] 已向真机 RM65 发送急停并关闭连接。")


def main():
    ap = argparse.ArgumentParser(description="NexArm + RM65-B 双臂 MuJoCo 数字孪生与真机安全桥接")
    ap.add_argument(
        "--mode",
        choices=["demo", "interactive", "replay"],
        default="demo",
        help="运行模式：demo(自动演示) / interactive(右侧滑条手拖NexArm) / replay(回放CSV)",
    )
    ap.add_argument(
        "--csv",
        default=os.path.join(ROOT_DIR, "nexarm_accel_log.csv"),
        help="replay 模式使用的历史 CSV 文件路径",
    )
    ap.add_argument(
        "--hand",
        choices=["right", "left"],
        default="right",
        help="安装到 RM65 顶端的 BrainCo Revo 2 灵巧手左右手版本，默认 right",
    )
    ap.add_argument("--max-speed", type=float, default=None, help="RM65 最大角速度 (°/s)，离线默认 50，真机桥接默认 20")
    ap.add_argument("--max-accel", type=float, default=None, help="RM65 最大角加速度 (°/s²)，离线默认 90，真机桥接默认 30")
    ap.add_argument(
        "--limits-config",
        default=DEFAULT_ACTIVE_LIMITS_PATH,
        help="NexArm 关节限位配置文件（默认 active；可传入 nexarm_limits_original_backup.json 还原官方备份）",
    )
    ap.add_argument("--no-accel-guard", action="store_true", help="关闭 5 轴瞬时角加速度安全锁死（默认开启）")
    ap.add_argument("--brake-frames", type=int, default=DEFAULT_BRAKE_FRAMES, help="触发锁死后的柔和刹停帧数（100Hz 默认 25 帧）")
    ap.add_argument("--bridge-live", action="store_true", help="开启【虚拟 NexArm -> 真机 RM65】安全桥接（需输入 yes 确认）")
    ap.add_argument("--ip", default="192.168.31.18", help="真机 RM65 IP 地址，默认 192.168.31.18")
    ap.add_argument("--no-init-sync", action="store_true", help="真机桥接时关闭初始姿态同步，改为原地相对锚定")
    ap.add_argument("--radio", type=int, default=600, help="RM65 movej_canfd 滤波系数，默认 600")
    ap.add_argument("--selftest", action="store_true", help="运行离线全链路、4 态安全锁死与虚拟相机自检（无窗口，不连真机）")
    args = ap.parse_args()

    if args.selftest:
        run_selftest(hand_side=args.hand)
    else:
        run_viewer(
            args.mode,
            args.csv,
            hand_side=args.hand,
            max_speed=args.max_speed,
            max_accel=args.max_accel,
            limits_config=args.limits_config,
            enable_accel_guard=(not args.no_accel_guard),
            brake_frames=args.brake_frames,
            bridge_live=args.bridge_live,
            rm65_ip=args.ip,
            init_sync=(not args.no_init_sync),
            radio=args.radio,
        )


if __name__ == "__main__":
    main()
