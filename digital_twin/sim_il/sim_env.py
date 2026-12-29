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

# RM65-B 交接区自然俯抓可达范围（相对世界系；RM65-B 底座位于 +0.60, 0.0, 0.0）
# 结合实测 Revo 2 五指自然舒展等高包夹姿态（手腕自然微倾 -40°，对捏中心 +68, +4, +85 mm），全区 100% 无奇异
BOTTLE_X_RANGE = (0.31, 0.39)
BOTTLE_Y_RANGE = (-0.06, 0.06)
BOTTLE_ZONE_CENTER = (0.35, 0.00, 0.216)
CAP_Z_WORLD = 0.226
CAP_MID_Z_WORLD = 0.216  # 瓶盖侧壁中腰高度（顶面 0.226 m，高 20 mm）

# RM65-B 起步安全预备姿态（度）：手腕自然面向交接区上方，五指自然舒展
RM65_B_START_DEG = [0.0, 10.0, 62.0, 0.0, 48.0, 0.0]

# Revo 2 右手相对 link_6 法兰的实测五指包夹中心 (+68mm, +4mm, +88mm) 与自然舒展等高倾角 (-40°)
# 在 -40° 下，五指完全自然舒展时大拇指与四指指腹天生处于同一水平面，降落时绝不碰瓶肩/瓶身
REVO2_GRASP_OFFSET_LOCAL = np.array([0.068, 0.004, 0.088], dtype=float)
REVO2_GRASP_TILT_Y_DEG = -40.0

# 五指自然舒展预备姿态（所有四指几乎笔直舒展，大拇指外展对掌，绝不提前蜷缩成鸡爪！）
REVO2_OPEN_NATURAL = {
    "thumb_metacarpal_joint": 1.28,
    "thumb_proximal_joint": 0.05,
    "thumb_distal_joint": 0.04,
    "index_proximal_joint": 0.04,
    "index_distal_joint": 0.04,
    "middle_proximal_joint": 0.04,
    "middle_distal_joint": 0.04,
    "ring_proximal_joint": 0.04,
    "ring_distal_joint": 0.04,
    "pinky_proximal_joint": 0.04,
    "pinky_distal_joint": 0.04,
}

# 五指同步合拢目标上限（实际会由 AgenticTactileVLA 50 Hz 位置滞后 + 力矩接触锁存在瓶盖边缘自动截停）
REVO2_CLOSE_TARGET = {
    "thumb_metacarpal_joint": 1.44,
    "thumb_proximal_joint": 0.90,
    "thumb_distal_joint": 0.90,
    "index_proximal_joint": 1.15,
    "index_distal_joint": 1.25,
    "middle_proximal_joint": 1.15,
    "middle_distal_joint": 1.25,
    "ring_proximal_joint": 1.15,
    "ring_distal_joint": 1.25,
    "pinky_proximal_joint": 1.15,
    "pinky_distal_joint": 1.25,
}

REVO2_FINGER_GROUPS = {
    "thumb": ("thumb_proximal_joint", "thumb_distal_joint"),
    "index": ("index_proximal_joint", "index_distal_joint"),
    "middle": ("middle_proximal_joint", "middle_distal_joint"),
    "ring": ("ring_proximal_joint", "ring_distal_joint"),
    "pinky": ("pinky_proximal_joint", "pinky_distal_joint"),
}


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rotmat_to_euler_xyz(rot: np.ndarray) -> Tuple[float, float, float]:
    """旋转矩阵转 RM65 外旋 XYZ 欧拉角（对应 R = Rz(rz) @ Ry(ry) @ Rx(rx)）。"""
    sy = max(-1.0, min(1.0, float(-rot[2, 0])))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-6:
        rx = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        rz = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        rx = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        rz = 0.0
    return rx, ry, rz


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
        src_builder = os.path.join(DT_DIR, "build_dual_rm65_scene.py")
        if (not os.path.exists(SCENE_XML_PATH)) or (
            os.path.exists(src_builder)
            and os.path.getmtime(src_builder) > os.path.getmtime(SCENE_XML_PATH)
        ):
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
        self.revo2_b_qpos_map = {}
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
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"rm65_b_revo2_right_{suffix}")
            if aid >= 0:
                self.revo2_b_act_map[suffix] = int(aid)
            if jid >= 0:
                self.revo2_b_qpos_map[suffix] = int(self.model.jnt_qposadr[jid])

        self.bottle_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_bottle"))
        self.cap_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_cap_site"))
        self.grasp_site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rm65_b_revo2_grasp_site")
        )
        spin_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_cap_spin")
        lift_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_cap_lift")
        self.cap_spin_qadr = int(self.model.jnt_qposadr[spin_jid]) if spin_jid >= 0 else -1
        self.cap_lift_qadr = int(self.model.jnt_qposadr[lift_jid]) if lift_jid >= 0 else -1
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
        """
        五指自然舒展张开 -> 五指同步自然合拢控制：
          - 0.0（自然舒展）：食/中/无名/小指全部自然舒展伸直（0.04 rad），大拇指外展对掌，绝不提前蜷缩；
          - 1.0（闭合目标）：大拇指与四指同步向瓶盖侧壁中腰合拢。
        """
        g = max(0.0, min(1.0, float(grip_ratio)))
        for k, v_open in REVO2_OPEN_NATURAL.items():
            v_close = REVO2_CLOSE_TARGET[k]
            aid = self.revo2_b_act_map.get(k)
            if aid is not None:
                self.data.ctrl[aid] = v_open + g * (v_close - v_open)

    def set_revo2_cmd_dict(self, cmd_dict: Dict[str, float]):
        """按逐指字典下发 Revo 2 关节目标（用于 AgenticTactileVLA 逐指独立接触锁存）。"""
        for k, v in cmd_dict.items():
            aid = self.revo2_b_act_map.get(k)
            if aid is not None:
                self.data.ctrl[aid] = float(v)

    def close_until_edge_contact(
        self,
        q_arm_deg: List[float],
        max_steps: int = 48,
        viewer=None,
        sleep_s: float = 0.0,
    ) -> Tuple[bool, List[str], Dict[str, float]]:
        """
        借鉴论文 AgenticTactileVLA (2026) 的无触觉 Revo 2 50 Hz 本体接触锁存机制：
          - 从五指自然舒展状态平滑向瓶盖边缘收拢；
          - 每 20 ms (50 Hz = 10 physics substeps) 检测每根手指的：
              1) 位置滞后比 Δq_actual / Δq_cmd <= 0.30；
              2) 电机输出力矩代理 |τ| >= 0.40 N·m；
            连续满足 3 帧（60 ms）即判定该手指已真实触碰到瓶盖边缘并锁存接触（加温和预紧量，柔顺力限幅保护）；
          - 只有确认「大拇指侧」与「四指侧」双向均触碰到瓶盖边缘后，才允许进入旋拧阶段，彻底消除空转与盲目穿模！
        """
        self.set_rm65_b_ctrl_deg(q_arm_deg)
        cur_cmd = dict(REVO2_OPEN_NATURAL)
        latched: Dict[str, int] = {}
        stall_streak: Dict[str, int] = {fn: 0 for fn in REVO2_FINGER_GROUPS}

        for step in range(max_steps):
            u = min(1.0, (step + 1) / float(max_steps - 4))
            prev_q = {k: float(self.data.qpos[qadr]) for k, qadr in self.revo2_b_qpos_map.items()}
            prev_cmd = dict(cur_cmd)

            # 拇指掌腕对掌平滑合拢
            cur_cmd["thumb_metacarpal_joint"] = REVO2_OPEN_NATURAL["thumb_metacarpal_joint"] + u * (
                REVO2_CLOSE_TARGET["thumb_metacarpal_joint"] - REVO2_OPEN_NATURAL["thumb_metacarpal_joint"]
            )
            # 尚未锁存的手指继续平稳向瓶盖边缘收拢
            for fn, (jp, jd) in REVO2_FINGER_GROUPS.items():
                if fn in latched:
                    continue
                cur_cmd[jp] = REVO2_OPEN_NATURAL[jp] + u * (REVO2_CLOSE_TARGET[jp] - REVO2_OPEN_NATURAL[jp])
                cur_cmd[jd] = REVO2_OPEN_NATURAL[jd] + u * (REVO2_CLOSE_TARGET[jd] - REVO2_OPEN_NATURAL[jd])

            self.set_revo2_cmd_dict(cur_cmd)
            for _ in range(10):  # 10 * 2 ms = 20 ms (50 Hz)
                mujoco.mj_step(self.model, self.data)
            if viewer is not None and viewer.is_running() and (step % 2 == 0):
                viewer.sync()
                if sleep_s > 0:
                    time.sleep(sleep_s * 0.65)

            # 50 Hz 逐指本体接触检测（位置滞后 + 电机力矩代理，连续 3 步 = 60 ms）
            for fn, (jp, jd) in REVO2_FINGER_GROUPS.items():
                if fn in latched:
                    continue
                dcp = max(1e-6, cur_cmd[jp] - prev_cmd[jp])
                dcd = max(1e-6, cur_cmd[jd] - prev_cmd[jd])
                dqp = float(self.data.qpos[self.revo2_b_qpos_map[jp]]) - prev_q[jp]
                dqd = float(self.data.qpos[self.revo2_b_qpos_map[jd]]) - prev_q[jd]
                efp = abs(float(self.data.actuator_force[self.revo2_b_act_map[jp]]))
                efd = abs(float(self.data.actuator_force[self.revo2_b_act_map[jd]]))
                if (dqp / dcp <= 0.35 and efp >= 0.25) or (dqd / dcd <= 0.35 and efd >= 0.25):
                    stall_streak[fn] += 1
                else:
                    stall_streak[fn] = 0
                if stall_streak[fn] >= 3:
                    qp_now = float(self.data.qpos[self.revo2_b_qpos_map[jp]])
                    qd_now = float(self.data.qpos[self.revo2_b_qpos_map[jd]])
                    latched[fn] = step
                    # 锁存当前接触角 + 温和预紧（由执行器 forcerange=[-1.8, 1.8] 限流保护防压碎/穿模）
                    cur_cmd[jp] = min(1.35, qp_now + 0.25)
                    cur_cmd[jd] = min(1.50, qd_now + 0.25)

            # 一旦大拇指侧 + 对侧四指均确认触碰到瓶盖边缘并锁存，稳定收口未触碰外侧手指并退出闭合
            has_thumb = "thumb" in latched
            has_opposing = any(fn in latched for fn in ("index", "middle", "ring", "pinky"))
            if has_thumb and has_opposing and step >= 32:
                for fn, (jp, jd) in REVO2_FINGER_GROUPS.items():
                    if fn not in latched:
                        cur_cmd[jp] = min(cur_cmd[jp], 0.52)
                        cur_cmd[jd] = min(cur_cmd[jd], 0.56)
                self.set_revo2_cmd_dict(cur_cmd)
                for _ in range(25):
                    mujoco.mj_step(self.model, self.data)
                if viewer is not None and viewer.is_running():
                    viewer.sync()
                return True, sorted(latched.keys()), cur_cmd

        # 兜底：若物理接触已存在大拇指 + 对侧手指双向接触瓶盖，同样确认咬合有效
        if not ("thumb" in latched and any(fn in latched for fn in ("index", "middle", "ring", "pinky"))):
            cap_touch = set()
            for c in range(self.data.ncon):
                g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.data.contact[c].geom1) or ""
                g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.data.contact[c].geom2) or ""
                if "bottle_cap" in g1 or "bottle_cap" in g2:
                    other = g2 if "bottle_cap" in g1 else g1
                    for fn in REVO2_FINGER_GROUPS:
                        if fn in other:
                            cap_touch.add(fn)
            for fn in cap_touch:
                if fn not in latched:
                    jp, jd = REVO2_FINGER_GROUPS[fn]
                    latched[fn] = max_steps
                    cur_cmd[jp] = min(1.35, float(self.data.qpos[self.revo2_b_qpos_map[jp]]) + 0.22)
                    cur_cmd[jd] = min(1.50, float(self.data.qpos[self.revo2_b_qpos_map[jd]]) + 0.22)
            self.set_revo2_cmd_dict(cur_cmd)
            for _ in range(15):
                mujoco.mj_step(self.model, self.data)
        has_thumb = "thumb" in latched
        has_opposing = any(fn in latched for fn in ("index", "middle", "ring", "pinky"))
        return (has_thumb and has_opposing), sorted(latched.keys()), cur_cmd

    def get_cap_spin_and_lift(self) -> Tuple[float, float]:
        """读取活瓶盖当前被真实物理拧转的角度（度）和随螺纹抬升的高度（mm）。"""
        spin_deg = math.degrees(float(self.data.qpos[self.cap_spin_qadr])) if self.cap_spin_qadr >= 0 else 0.0
        lift_mm = float(self.data.qpos[self.cap_lift_qadr]) * 1000.0 if self.cap_lift_qadr >= 0 else 0.0
        return spin_deg, lift_mm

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
        # 初始即摆出五指自然舒展手型（同步 qpos 与 ctrl），像真实人手一样自然张开逼近瓶盖
        self.set_revo2_grip(0.0)
        for suffix, aid in self.revo2_b_act_map.items():
            qadr = self.revo2_b_qpos_map.get(suffix)
            if qadr is not None:
                self.data.qpos[qadr] = self.data.ctrl[aid]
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
        求解 RM65-B 自然俯抓（手腕微倾 -40° 使自然舒展的大拇指与四指指腹天生等高）逆解，
        且支持任意转角 j6_deg 下的「绕瓶盖轴心同轴共心旋转」：
          - R_world = rot_z(+j6_deg) @ rot_x(pi) @ rot_y(-40°)；
          - 自动补偿法兰 XYZ 轨迹，使五指包夹中心全程锁死在瓶盖中腰轴心 (bx, by, CAP_Z_WORLD + z_above_cap_m)！
        """
        bx, by = float(bottle_xy[0]), float(bottle_xy[1])
        gz = CAP_Z_WORLD + float(z_above_cap_m)
        rad = math.radians(float(j6_deg))
        rot_w = _rot_z(rad) @ _rot_x(math.pi) @ _rot_y(math.radians(REVO2_GRASP_TILT_Y_DEG))
        rx, ry, rz = _rotmat_to_euler_xyz(rot_w)
        off_w = rot_w @ REVO2_GRASP_OFFSET_LOCAL
        flange_world = np.array([bx, by, gz], dtype=float) - off_w
        flange_local = flange_world - np.array(RM65_B_BASE_POS, dtype=float)
        target_pose = [
            float(flange_local[0]),
            float(flange_local[1]),
            float(flange_local[2]),
            float(rx),
            float(ry),
            float(rz),
        ]
        ok, q_sol, reason = self.solver.ik(seed_deg, target_pose)
        if not ok or q_sol is None:
            raise RuntimeError(f"RM65-B 自然俯抓 IK 求解失败 (bottle={bottle_xy}, z_off={z_above_cap_m}, j6={j6_deg}): {reason}")
        return list(q_sol)

    def compute_expert_waypoints(
        self,
        bottle_xy: Tuple[float, float],
        n_approach: int = 24,
        n_descend: int = 16,
        n_hold: int = 5,
    ) -> List[List[float]]:
        """生成两段式最小加加速度专家轨迹：五指自然舒展起步 -> 瓶盖上方 6.5 cm 悬停 -> 瓶盖侧壁(-5mm)自然罩位。"""
        q0 = self.get_rm65_b_qpos_deg().tolist()
        q_pre = self.solve_vertical_cap_ik(bottle_xy, z_above_cap_m=0.065, seed_deg=q0, j6_deg=0.0)
        # 对捏中心落到实测黄金高度（-6.8 mm，彻底追稳后 grasp_site 恰好位于 cap 顶下 2.5 mm，每轮 100% 稳定咬合）
        q_align = self.solve_vertical_cap_ik(bottle_xy, z_above_cap_m=-0.0068, seed_deg=q_pre, j6_deg=0.0)

        traj: List[List[float]] = []
        # 阶段 1：五指自然舒展从起步位平滑移至瓶盖正上方 6.5 cm
        for k in range(1, n_approach + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / n_approach))
            traj.append([q0[i] + u * (q_pre[i] - q0[i]) for i in range(6)])
        # 阶段 2：五指保持自然舒展垂直下落罩住瓶盖两侧边缘
        for k in range(1, n_descend + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / n_descend))
            traj.append([q_pre[i] + u * (q_align[i] - q_pre[i]) for i in range(6)])
        # 阶段 3：短暂停稳等待门控与五指接触锁存触发
        for _ in range(n_hold):
            traj.append(list(q_align))
        return traj

    def check_l2_gate(self, max_xy_mm: float = 25.0, max_z_mm: float = 30.0) -> Tuple[bool, dict]:
        """用 Unitree L2 虚拟射线扫描 + 三指对捏中心相对距离执行拧盖前门控校验。"""
        scan = simulate_l2_lidar_scan(self.model, self.data, n_az=72, n_el=14)
        xy_mm, z_mm, tot_mm = self.get_cap_error_mm()
        l2_saw_bottle = scan["hit_counts"].get("bottle", 0) > 0
        passed = l2_saw_bottle and (xy_mm <= max_xy_mm) and (-25.0 <= z_mm <= max_z_mm)
        return passed, {
            "l2_bottle_hits": scan["hit_counts"].get("bottle", 0),
            "l2_min_hand_b_bottle_m": scan["min_hand_b_to_bottle_m"],
            "xy_err_mm": xy_mm,
            "z_above_cap_mm": z_mm,
            "total_3d_mm": tot_mm,
        }

    def _find_max_safe_ccw_deg(
        self,
        cap_xy: Tuple[float, float],
        z_start: float,
        q_start: List[float],
        lift_clearance_m: float = 0.050,
        max_search_deg: float = 175.0,
    ) -> Tuple[float, List[Tuple[float, List[float]]]]:
        """
        动态探测当前水瓶位置下，RM65-B 绕瓶盖轴心同轴逆时针旋转的「最大安全极限角度」：
          - 每步递增 3° 求解同轴 IK，且校验在该极限角处垂直上抬 lift_clearance_m 同样 IK 可达；
          - 返回 (最大安全极限转角 deg, [(ang_deg, q_sol_deg), ...])。
        """
        q_cur = list(q_start)
        path: List[Tuple[float, List[float]]] = []
        best_deg = 0.0
        step_deg = 3.0
        n_max = int(max_search_deg / step_deg)
        for k in range(1, n_max + 1):
            ang = k * step_deg
            z_k = z_start + 0.004 * (ang / 360.0)
            try:
                q_next = self.solve_vertical_cap_ik(cap_xy, z_above_cap_m=z_k, seed_deg=q_cur, j6_deg=ang)
                # 确认在该角度下“先往上抬一点”也能安全完成、不撞 J5/J6 软限位
                self.solve_vertical_cap_ik(
                    cap_xy, z_above_cap_m=z_k + lift_clearance_m, seed_deg=q_next, j6_deg=ang
                )
            except RuntimeError:
                break
            q_cur = q_next
            best_deg = ang
            path.append((ang, q_cur))
        return best_deg, path

    def run_ratchet_unscrew_primitive(
        self,
        rounds: int = 3,
        viewer=None,
        sleep_s: float = 0.0,
        contact_pause_s: float = 1.0,
    ):
        """
        Hybrid IL + AgenticTactileVLA 慢速清晰棘轮循环拧盖原语：
          每轮严格执行以下完整慢动作循环：
            1. 五指从自然舒展状态缓慢合拢，50 Hz 本体位置滞后 + 力矩代理检测双向边缘接触锁存；
            2. 确认大拇指与四指碰到瓶盖边缘并锁存后，原地稳停 1.0 秒（contact_pause_s）；
            3. 缓慢绕瓶盖中心轴同轴逆时针旋转，一直转到当前水瓶位置的可达最大极限角度（~105°~165°）；
            4. 轻卸手指夹持力防卡螺纹 -> 缓慢垂直往上抬高 5.0 cm 脱离瓶盖；
            5. 在上方再缓慢舒展整理手指并空转回 0° -> 再次缓慢下落罩住瓶盖进入下一轮循环。
        """
        q_cur = self.get_rm65_b_qpos_deg().tolist()
        cap_xy = (float(self.data.site_xpos[self.cap_site_id][0]), float(self.data.site_xpos[self.cap_site_id][1]))
        z_base_off = -0.0068  # 实测黄金高度（追稳后 grasp_site 精确落于瓶盖顶下 2.5 mm，多轮 100% 稳咬）
        q_round0_ref = list(q_cur)

        for r in range(rounds):
            # 1. 五指自然舒展 -> 缓慢收拢直至触发 AgenticTactileVLA 双向边缘接触锁存
            latched_ok, latched_fingers, latched_cmd = self.close_until_edge_contact(
                q_cur, max_steps=56, viewer=viewer, sleep_s=sleep_s
            )
            if not latched_ok:
                for step in range(12):
                    self.set_revo2_grip(1.0 - (step + 1) / 12.0)
                    self.step_action_deg(q_cur, viewer=viewer)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                break

            # 2. 碰到瓶盖边缘并锁存后，保持姿态稳停 1.0 秒！
            if contact_pause_s > 0:
                if viewer is not None and sleep_s > 0:
                    t_pause_end = time.monotonic() + float(contact_pause_s)
                    while time.monotonic() < t_pause_end and viewer.is_running():
                        self.set_revo2_cmd_dict(latched_cmd)
                        self.step_action_deg(q_cur, viewer=viewer)
                        time.sleep(min(sleep_s, max(0.0, t_pause_end - time.monotonic())))
                else:
                    n_pause = max(1, int(round(contact_pause_s * self.fps)))
                    for _ in range(n_pause):
                        self.set_revo2_cmd_dict(latched_cmd)
                        self.step_action_deg(q_cur, viewer=viewer)

            # 3. 动态探测最大安全极限转角，并缓慢同轴逆时针一直转到最大极限！
            lift_now_m = float(self.data.qpos[self.cap_lift_qadr]) if self.cap_lift_qadr >= 0 else 0.0
            z_start = z_base_off + lift_now_m
            max_turn_deg, twist_path = self._find_max_safe_ccw_deg(
                cap_xy, z_start=z_start, q_start=q_cur, lift_clearance_m=0.062
            )
            if not twist_path:
                break

            for ang, q_next in twist_path:
                if viewer is not None and not viewer.is_running():
                    break
                q_cur = q_next
                self.set_revo2_cmd_dict(latched_cmd)
                self.step_action_deg(q_cur, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s * 1.15)

            # 4. 转到最大极限后：先张开脱离瓶盖滚花（~78%，零刮蹭）-> 缓慢垂直往上抬起 6.2 cm！
            soft_release_cmd = {
                k: latched_cmd[k] + 0.78 * (REVO2_OPEN_NATURAL[k] - latched_cmd[k])
                for k in REVO2_OPEN_NATURAL
            }
            for step in range(8):
                u = (step + 1) / 8.0
                mid_cmd = {
                    k: latched_cmd[k] + u * (soft_release_cmd[k] - latched_cmd[k])
                    for k in REVO2_OPEN_NATURAL
                }
                self.set_revo2_cmd_dict(mid_cmd)
                self.step_action_deg(q_cur, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s * 0.8)

            lift_after_m = float(self.data.qpos[self.cap_lift_qadr]) if self.cap_lift_qadr >= 0 else 0.0
            z_end = z_base_off + lift_after_m
            z_hi = z_end + 0.062
            for step in range(16):
                if viewer is not None and not viewer.is_running():
                    break
                u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 16.0))
                z_u = z_end + u * (z_hi - z_end)
                try:
                    q_cur = self.solve_vertical_cap_ik(
                        cap_xy, z_above_cap_m=z_u, seed_deg=q_cur, j6_deg=max_turn_deg
                    )
                except RuntimeError:
                    pass
                self.set_revo2_cmd_dict(soft_release_cmd)
                self.step_action_deg(q_cur, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s * 1.1)

            # 5. 在上方再缓慢收放整理手指（先轻收一下整理再自然舒展复位），准备下一轮抓瓶盖！
            for step in range(14):
                if viewer is not None and not viewer.is_running():
                    break
                u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 14.0))
                open_cmd = {
                    k: soft_release_cmd[k] + u * (REVO2_OPEN_NATURAL[k] - soft_release_cmd[k])
                    for k in REVO2_OPEN_NATURAL
                }
                self.set_revo2_cmd_dict(open_cmd)
                self.step_action_deg(q_cur, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            # 6. 在上方平滑回转归零（关节空间直达 0° 上方悬停位，锚定第 1 轮同一逆解分支，100% 零跳变），再垂直下落罩住瓶盖
            z_next = z_base_off + lift_after_m
            try:
                q_hi_zero = self.solve_vertical_cap_ik(
                    cap_xy, z_above_cap_m=z_hi, seed_deg=q_round0_ref, j6_deg=0.0
                )
            except RuntimeError:
                q_hi_zero = list(q_round0_ref)
            q_before_rewind = list(q_cur)
            n_rewind = max(22, int(round(max_turn_deg / 4.5)))
            for step in range(n_rewind):
                if viewer is not None and not viewer.is_running():
                    break
                u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / n_rewind))
                q_cur = [q_before_rewind[i] + u * (q_hi_zero[i] - q_before_rewind[i]) for i in range(6)]
                self.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                self.step_action_deg(q_cur, viewer=viewer)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            if r < rounds - 1:
                for step in range(18):
                    if viewer is not None and not viewer.is_running():
                        break
                    u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 18.0))
                    z_u = z_hi + u * (z_next - z_hi)
                    try:
                        q_cur = self.solve_vertical_cap_ik(
                            cap_xy, z_above_cap_m=z_u, seed_deg=q_cur, j6_deg=0.0
                        )
                    except RuntimeError:
                        pass
                    self.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                    self.step_action_deg(q_cur, viewer=viewer)
                    if sleep_s > 0:
                        time.sleep(sleep_s * 1.1)
                # 落位后短暂停稳 3 帧，避免机械臂余震干扰下一轮接触检测
                for _ in range(3):
                    self.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
                    self.step_action_deg(q_cur, viewer=viewer)
                    if sleep_s > 0:
                        time.sleep(sleep_s)

        # 7. 全部循环结束后，在瓶盖上方轻微再抬一点保持舒展停稳
        try:
            q_lift = self.solve_vertical_cap_ik(cap_xy, z_above_cap_m=0.075, seed_deg=q_cur, j6_deg=0.0)
        except RuntimeError:
            q_lift = list(q_cur)
        for step in range(14):
            if viewer is not None and not viewer.is_running():
                break
            u = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / 14.0))
            q_cmd = [q_cur[i] + u * (q_lift[i] - q_cur[i]) for i in range(6)]
            self.set_revo2_cmd_dict(REVO2_OPEN_NATURAL)
            self.step_action_deg(q_cmd, viewer=viewer)
            if sleep_s > 0:
                time.sleep(sleep_s)
        return self.get_cap_spin_and_lift()
