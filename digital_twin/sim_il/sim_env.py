#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-B（无腕部相机）双外置 Astra Pro + Unitree L2 虚拟模仿学习仿真环境
---------------------------------------------------------------------------
说明：
  - 完全隔离在 E:\rm65\digital_twin\sim_il\，只读加载
    scene_dual_rm65_revo2_l2.xml 与根目录 RM65AlgoSolver，绝不修改任何旧文件。
  - 模拟定版任务二流程：
      1. 交接区内随机摆放水瓶（10 cm × 14 cm 范围，位于 RM65-B 正上方垂直可达区）；
      2. 仅控制与观测右臂 RM65-B（6 轴）+ Revo 2 右手；
      3. 观测严格对齐真机方案：
           - observation.images.cam_front : 前斜高位 Astra Pro 纯 RGB (240x320)
           - observation.images.cam_side  : 侧向平视 Astra Pro 纯 RGB (240x320)
           - observation.state            : 9 维 = [RM65-B 6轴角(°), L2 雷达手-瓶相对 XYZ(m)]
           - action                       : 6 维 = [RM65-B 目标 6轴角(°)]
      4. 到位并通过 L2 距离门控后，触发 Hybrid IL 确定性棘轮拧盖原语（3 轮 J6 +120°/Z微抬）。
"""

import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

SIM_IL_DIR = os.path.dirname(os.path.abspath(__file__))
DT_DIR = os.path.dirname(SIM_IL_DIR)
ROOT_DIR = os.path.dirname(DT_DIR)
for p in (DT_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_dual_rm65_scene import (  # noqa: E402
    RM65_B_BASE_POS,
    SCENE_XML_PATH,
    _look_at_quat,
    build_dual_rm65_scene,
    simulate_l2_lidar_scan,
)
from rm65_ik_solver import RM65AlgoSolver  # noqa: E402

RM65_B_JOINT_NAMES = [f"rm65_b_joint_{i}" for i in range(1, 7)]
RM65_B_ACT_NAMES = [f"rm65_b_act_joint_{i}" for i in range(1, 7)]

# RM65-B 交接区垂直俯抓可达范围（相对世界系；RM65-B 底座位于 +0.60, 0.0, 0.0）
# 法兰相对底座水平距离约 0.245~0.330 m，100% 保证全区间 link_6 垂直朝下 (-Z) 无奇异且远离 J5 限位
BOTTLE_X_RANGE = (0.31, 0.39)
BOTTLE_Y_RANGE = (-0.06, 0.06)
BOTTLE_ZONE_CENTER = (0.35, 0.00, 0.225)
CAP_Z_WORLD = 0.236

# RM65-B 起步安全预备姿态（度）：面向交接区上方，无奇异，平滑展开即可垂直下压对准瓶盖
RM65_B_START_DEG = [0.0, 18.0, 48.0, 0.0, 72.0, 0.0]

# Revo 2 右手相对 link_6 法兰的掌心抓握偏置（与 build_dual_rm65_scene.py 一致）
REVO2_GRASP_OFFSET_LOCAL = np.array([0.035, 0.0, 0.110], dtype=float)


class RM65BCapSimEnv:
    """RM65-B 虚拟模仿学习与闭环评测环境。"""

    def __init__(
        self,
        img_height: int = 240,
        img_width: int = 320,
        fps: int = 15,
        lidar_noise_m: float = 0.004,
        seed: int = 42,
    ):
        if not os.path.exists(SCENE_XML_PATH):
            build_dual_rm65_scene(SCENE_XML_PATH)

        self.model = mujoco.MjModel.from_xml_path(SCENE_XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.fps = int(fps)
        self.dt = 1.0 / float(self.fps)
        self.lidar_noise_m = float(lidar_noise_m)
        self.rng = np.random.default_rng(seed)

        # 动态将双外置 Astra Pro、Unitree L2 与交接垫板对准 RM65-B 垂直可达交接区中心
        self._align_sensors_to_rm65_b_zone()

        self.solver = RM65AlgoSolver(max_joint_jump_deg=90.0)
        self.renderer = mujoco.Renderer(self.model, height=self.img_height, width=self.img_width)

        # 缓存句柄
        self.rm_b_qpos_ids = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in RM65_B_JOINT_NAMES
        ]
        self.rm_b_act_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n))
            for n in RM65_B_ACT_NAMES
        ]
        self.revo2_b_act_map = {}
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
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rm65_b_revo2_act_right_{suffix}")
            if aid >= 0:
                self.revo2_b_act_map[suffix] = int(aid)

        self.bottle_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_bottle"))
        self.cap_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_cap_site"))
        self.grasp_site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rm65_b_revo2_grasp_site")
        )
        self.bottle_xy = (BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1])

    def _align_sensors_to_rm65_b_zone(self):
        """将双外置 Astra Pro 相机与 Unitree L2 精准瞄准 RM65-B 垂直交接区，无遮挡且呈交叉视角。"""
        cx, cy, cz = BOTTLE_ZONE_CENTER
        front_pos = [cx - 0.02, cy - 0.44, 0.58]   # 前斜高位俯视（俯角 ~39°, 距瓶盖 0.56 m）
        side_pos = [cx + 0.36, cy + 0.36, 0.28]    # 右侧斜前平视（交叉角 ~78°, 距瓶盖 0.51 m，避开 RM65-B 底座）

        for bname, pos in (("astra_front_body", front_pos), ("astra_side_body", side_pos)):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self.model.body_pos[bid] = pos
                self.model.body_quat[bid] = _look_at_quat(pos, [cx, cy, cz])

        # Unitree L2 放在交接区前侧 0.38 m，前倾 25° 覆盖整个 RM65-B 与水瓶
        l2_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "unitree_l2_body")
        if l2_bid >= 0:
            self.model.body_pos[l2_bid] = [cx, cy - 0.38, 0.03]

        # 将交接垫板移到新交接区中心，方便肉眼和相机确认边界
        mat_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "handover_zone_mat")
        if mat_gid >= 0:
            self.model.geom_pos[mat_gid] = [cx, cy, 0.001]
        for side_tag, dx, dy in (
            ("north", 0.0, 0.116),
            ("south", 0.0, -0.116),
            ("east", 0.156, 0.0),
            ("west", -0.156, 0.0),
        ):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"handover_line_{side_tag}")
            if gid >= 0:
                self.model.geom_pos[gid] = [cx + dx, cy + dy, 0.0022]

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def set_revo2_grip(self, grip_ratio: float):
        g = max(0.0, min(1.0, float(grip_ratio)))
        targets = {
            "thumb_metacarpal_joint": 1.15 * g,
            "thumb_proximal_joint": 0.78 * g,
            "thumb_distal_joint": 0.78 * g,
            "index_proximal_joint": 1.15 * g,
            "index_distal_joint": 1.15 * g * 1.155,
            "middle_proximal_joint": 1.15 * g,
            "middle_distal_joint": 1.15 * g * 1.155,
            "ring_proximal_joint": 1.15 * g,
            "ring_distal_joint": 1.15 * g * 1.155,
            "pinky_proximal_joint": 1.15 * g,
            "pinky_distal_joint": 1.15 * g * 1.155,
        }
        for k, v in targets.items():
            aid = self.revo2_b_act_map.get(k)
            if aid is not None:
                self.data.ctrl[aid] = v

    def set_rm65_b_qpos_deg(self, deg_6: List[float]):
        for i in range(6):
            rad = math.radians(float(deg_6[i]))
            self.data.qpos[self.rm_b_qpos_ids[i]] = rad
            self.data.ctrl[self.rm_b_act_ids[i]] = rad

    def set_rm65_b_ctrl_deg(self, deg_6: List[float]):
        for i in range(6):
            self.data.ctrl[self.rm_b_act_ids[i]] = math.radians(float(deg_6[i]))

    def get_rm65_b_qpos_deg(self) -> np.ndarray:
        return np.array(
            [math.degrees(float(self.data.qpos[idx])) for idx in self.rm_b_qpos_ids],
            dtype=np.float32,
        )

    def reset(
        self,
        bottle_xy: Optional[Tuple[float, float]] = None,
        jitter_start_deg: float = 2.0,
    ) -> Dict[str, np.ndarray]:
        """重置仿真场景并随机摆放水瓶，RM65-B 回到安全起步姿态。"""
        mujoco.mj_resetData(self.model, self.data)
        if bottle_xy is None:
            bx = float(self.rng.uniform(*BOTTLE_X_RANGE))
            by = float(self.rng.uniform(*BOTTLE_Y_RANGE))
        else:
            bx, by = float(bottle_xy[0]), float(bottle_xy[1])
        self.bottle_xy = (bx, by)
        self.model.body_pos[self.bottle_bid] = [bx, by, 0.0]

        start_q = [
            RM65_B_START_DEG[i] + (float(self.rng.uniform(-jitter_start_deg, jitter_start_deg)) if i < 5 else 0.0)
            for i in range(6)
        ]
        self.set_rm65_b_qpos_deg(start_q)
        self.set_revo2_grip(0.0)
        mujoco.mj_forward(self.model, self.data)
        return self.get_observation()

    def step_action_deg(self, target_deg_6: List[float], viewer=None) -> Dict[str, np.ndarray]:
        """向 RM65-B 下发 6 轴目标角度（度）并推进 1/fps 秒物理仿真。"""
        self.set_rm65_b_ctrl_deg(target_deg_6)
        n_sub = max(1, int(round(self.dt / self.model.opt.timestep)))
        for _ in range(n_sub):
            mujoco.mj_step(self.model, self.data)
        if viewer is not None and viewer.is_running():
            viewer.sync()
        return self.get_observation()

    def get_cap_error_mm(self) -> Tuple[float, float, float]:
        """返回 Revo 2 掌心到瓶盖顶心的 (xy_err_mm, z_diff_mm, total_3d_mm)。"""
        grasp_p = self.data.site_xpos[self.grasp_site_id]
        cap_p = self.data.site_xpos[self.cap_site_id]
        diff = grasp_p - cap_p
        xy_mm = float(np.linalg.norm(diff[:2])) * 1000.0
        z_mm = float(diff[2]) * 1000.0
        tot_mm = float(np.linalg.norm(diff)) * 1000.0
        return xy_mm, z_mm, tot_mm

    def get_observation(self) -> Dict[str, np.ndarray]:
        """读取双路外置 Astra Pro RGB 图像 + 9 维低维状态（6 轴角 + 模拟 L2 手-瓶相对 XYZ）。"""
        self.renderer.update_scene(self.data, camera="astra_front_cam")
        cam_front = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="astra_side_cam")
        cam_side = self.renderer.render().copy()

        q_deg = self.get_rm65_b_qpos_deg()
        grasp_p = self.data.site_xpos[self.grasp_site_id]
        cap_p = self.data.site_xpos[self.cap_site_id]
        # 模拟 Unitree L2 多帧聚类得到的手-瓶相对 3D 向量（叠加 ±4 mm 高斯测距噪声）
        noise = self.rng.normal(0.0, self.lidar_noise_m, size=3) if self.lidar_noise_m > 0 else np.zeros(3)
        rel_xyz = (cap_p - grasp_p + noise).astype(np.float32)
        state = np.concatenate([q_deg, rel_xyz], axis=0).astype(np.float32)
        return {
            "cam_front": cam_front,
            "cam_side": cam_side,
            "state": state,
        }

    def solve_vertical_cap_ik(
        self,
        bottle_xy: Tuple[float, float],
        z_above_cap_m: float,
        seed_deg: List[float],
        j6_deg: float = 0.0,
    ) -> List[float]:
        """
        求解 RM65-B 正上方垂直俯抓（link_6 朝向 -Z）逆解，使 Revo 2 掌心精准对准瓶盖正上方。
        在 rpy=[pi, 0, 0] 时：link_6 局部 +X=+X_w, +Z=-Z_w，故掌心相对法兰偏移为 (+0.035, 0, -0.110)。
        """
        bx, by = float(bottle_xy[0]), float(bottle_xy[1])
        gz = CAP_Z_WORLD + float(z_above_cap_m)
        flange_world = np.array(
            [bx - REVO2_GRASP_OFFSET_LOCAL[0], by, gz + REVO2_GRASP_OFFSET_LOCAL[2]],
            dtype=float,
        )
        flange_local = flange_world - np.array(RM65_B_BASE_POS, dtype=float)
        target_pose = [
            float(flange_local[0]),
            float(flange_local[1]),
            float(flange_local[2]),
            math.pi,
            0.0,
            0.0,
        ]
        ok, q_sol, reason = self.solver.ik(seed_deg, target_pose)
        if not ok or q_sol is None:
            raise RuntimeError(f"RM65-B 垂直俯抓 IK 求解失败 (bottle={bottle_xy}, z_off={z_above_cap_m}): {reason}")
        q_out = list(q_sol)
        q_out[5] = float(j6_deg)
        return q_out

    def compute_expert_waypoints(
        self,
        bottle_xy: Tuple[float, float],
        n_approach: int = 24,
        n_descend: int = 16,
        n_hold: int = 5,
    ) -> List[List[float]]:
        """生成两段式最小加加速度（余弦缓入缓出）专家轨迹：起步 -> 瓶盖上方 11cm 预抓位 -> 瓶盖上方 1.5cm 对准位。"""
        q0 = self.get_rm65_b_qpos_deg().tolist()
        q_pre = self.solve_vertical_cap_ik(bottle_xy, z_above_cap_m=0.055, seed_deg=q0, j6_deg=0.0)
        q_align = self.solve_vertical_cap_ik(bottle_xy, z_above_cap_m=0.015, seed_deg=q_pre, j6_deg=0.0)

        traj: List[List[float]] = []
        # 阶段 1：起步 -> 瓶盖正上方 11 cm（安全防侧撞瓶身）
        for k in range(1, n_approach + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / n_approach))
            traj.append([q0[i] + u * (q_pre[i] - q0[i]) for i in range(6)])
        # 阶段 2：垂直直线下降 -> 瓶盖上方 1.5 cm 就绪位
        for k in range(1, n_descend + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / n_descend))
            traj.append([q_pre[i] + u * (q_align[i] - q_pre[i]) for i in range(6)])
        # 阶段 3：短暂停稳等待门控触发
        for _ in range(n_hold):
            traj.append(list(q_align))
        return traj

    def check_l2_gate(self, max_xy_mm: float = 25.0, max_z_mm: float = 35.0) -> Tuple[bool, dict]:
        """用 Unitree L2 虚拟射线扫描 + 掌心相对距离执行拧盖前门控校验。"""
        scan = simulate_l2_lidar_scan(self.model, self.data, n_az=72, n_el=14)
        xy_mm, z_mm, tot_mm = self.get_cap_error_mm()
        l2_saw_bottle = scan["hit_counts"].get("bottle", 0) > 0
        passed = l2_saw_bottle and (xy_mm <= max_xy_mm) and (-10.0 <= z_mm <= max_z_mm)
        return passed, {
            "l2_bottle_hits": scan["hit_counts"].get("bottle", 0),
            "l2_min_hand_b_bottle_m": scan["min_hand_b_to_bottle_m"],
            "xy_err_mm": xy_mm,
            "z_above_cap_mm": z_mm,
            "total_3d_mm": tot_mm,
        }

    def run_ratchet_unscrew_primitive(self, rounds: int = 3, viewer=None, sleep_s: float = 0.0):
        """
        Hybrid IL 确定性棘轮循环拧盖原语（适配无触觉 Revo 2 + J6 ±170° 软限位）：
          每轮：限流闭合捏紧 -> J6 逆时针转 +120° -> 张开松手 -> J6 空转回 0° -> 末轮轻抬 4 cm 脱离！
        """
        q_base = self.get_rm65_b_qpos_deg().tolist()
        for r in range(rounds):
            # 1. 限流捏紧瓶盖
            for step in range(8):
                self.set_revo2_grip((step + 1) / 8.0 * 0.78)
                self.step_action_deg(q_base, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s)
            # 2. J6 逆时针旋转 +120°
            for step in range(12):
                u = (step + 1) / 12.0
                q_cmd = list(q_base)
                q_cmd[5] = q_base[5] + 120.0 * u
                self.step_action_deg(q_cmd, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s)
            # 3. 张开手指脱离瓶盖
            for step in range(6):
                self.set_revo2_grip(0.78 * (1.0 - (step + 1) / 6.0))
                q_cmd = list(q_base)
                q_cmd[5] = q_base[5] + 120.0
                self.step_action_deg(q_cmd, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s)
            # 4. J6 空转回位（最后一轮保持轻抬撤离）
            if r < rounds - 1:
                for step in range(10):
                    u = 1.0 - (step + 1) / 10.0
                    q_cmd = list(q_base)
                    q_cmd[5] = q_base[5] + 120.0 * u
                    self.step_action_deg(q_cmd, viewer=viewer)
                    if sleep_s > 0:
                        time.sleep(sleep_s)

        # 5. 拧开后轻抬 5 cm 脱离并回正 J6
        q_lift = list(q_base)
        q_lift[1] -= 6.0
        q_lift[2] -= 8.0
        q_lift[5] = 0.0
        for step in range(12):
            u = (step + 1) / 12.0
            q_cmd = [q_base[i] + u * (q_lift[i] - q_base[i]) for i in range(6)]
            self.step_action_deg(q_cmd, viewer=viewer)
            if sleep_s > 0:
                time.sleep(sleep_s)
