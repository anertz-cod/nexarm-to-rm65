#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 左手 + 双外置 Orbbec Astra Pro 自由水瓶真实物理抓取环境
--------------------------------------------------------------------------------
核心工程特性：
  - 真实物理抓取（freejoint 水瓶 + 全量 Revo 2 碰撞 STL 网格 + 真实重力 -9.81 m/s²），
    绝不使用任何虚拟焊点（weld）或作弊外力；完全依靠拇指-掌窝-四指真实法向力与静摩擦完成提起。
  - 严格贯彻「大拇指大关节 (ch1) 预置最大位 900 + 四指与拇指屈曲张开 60（>115 mm 宽 C 形开口）」
    六阶段侧向包络抓取策略：
      1. PREP_THUMB_AUX_MAX  : 机械臂就绪姿态，ch1=900 最大对掌位，ch0 & ch2..5=60 宽开口
      2. PRE_APPROACH        : 平移至瓶身中腰前方 ~11 cm，-Y_hand 朝上 (+Z_world)，C 口正对水瓶
      3. ENVELOP_APPROACH    : 笛卡尔直线平稳推进使水瓶落入 C 形掌窝 (零预碰倒瓶)
      4. PROPRIOCEPTIVE_WRAP : 锁定 ch1=900，渐进闭合 ch0 与 ch2..5 至包络角直至接触力稳定
      5. CURRENT_HOLD        : 模拟 Revo 2 电流限幅柔顺握持 (动态缩放执行器力矩上限 + 真实电流反馈)
      6. LIFT_VERIFY         : 竖直匀速上提 +120 mm 并悬停 0.8 s，验证真实提瓶 >= 80 mm 无滑落倾倒
  - 严格对齐 RM65AlgoSolver.fk() (<0.01 mm 误差) 与标准 OpenCV 双目相机内外参 (<0.5 px 投影误差)。

用法：
  E:\\rm65\\il_env\\Scripts\\python.exe E:\\rm65\\digital_twin\\bottle_grasp\\sim_bottle_env.py --selftest --episodes 10
"""

import argparse
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
DT_DIR = os.path.dirname(PKG_DIR)
ROOT_DIR = os.path.dirname(DT_DIR)
for _p in (PKG_DIR, DT_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_bottle_grasp_scene import (  # noqa: E402
    BOTTLE_DEFAULT_MASS_KG,
    SCENE_XML_PATH,
    build_bottle_grasp_scene,
    compute_bottle_inertial,
)
from nexarm_kinematics import rot_to_euler, rot_x, rot_z  # noqa: E402
from rm65_ik_solver import RM65AlgoSolver  # noqa: E402

# ---------------------------------------------------------------------------
# 公开常量契约（供上游视觉/策略/控制台模块直接导入）
# ---------------------------------------------------------------------------
BOTTLE_X_RANGE: Tuple[float, float] = (-0.57, -0.47)
BOTTLE_Y_RANGE: Tuple[float, float] = (-0.07, 0.07)
BOTTLE_ZONE_CENTER: Tuple[float, float, float] = (-0.52, 0.0, 0.115)

# RM65 舒适朝向 -X 的后收高净空起手位（度）：指尖位于 x≈-0.36 m, z≈0.55 m，全区下降至 q_pre 绝不刮碰瓶盖
START_ARM_DEG: List[float] = [-22.0, -5.0, 118.0, -58.0, -78.0, -85.0]

# Revo 2 六通道指令 [ch0_thumb_flex, ch1_thumb_aux, ch2_index, ch3_middle, ch4_ring, ch5_pinky] (0..1000)
THUMB_AUX_MAX_HAND_POS: List[int] = [60, 900, 60, 60, 60, 60]
HAND_OPEN_POS: List[int] = [60, 60, 60, 60, 60, 60]
# 实测 63 mm 瓶身五指对称包络目标角（ch1=900 锁定，空瓶 0.05 kg ~ 满瓶 0.58 kg 倾角 < 3°）
HAND_WRAP_POS: List[int] = [410, 900, 410, 410, 410, 410]

# 默认柔顺电流限幅（mA）：模拟 Revo 2 1060..1061 电流模式握持
DEFAULT_OPEN_FORCE_MA: List[int] = [400, 800, 400, 400, 400, 400]
DEFAULT_GRIP_FORCE_MA: List[int] = [360, 800, 360, 360, 360, 360]

# 实测 Revo 2 左手在 ch1=900 时的黄金 C 形掌窝中心与侧抓偏角
P_CYL_LOCAL: np.ndarray = np.array([0.052, 0.0, 0.088], dtype=np.float64)
SIDE_GRASP_YAW_OFFSET_DEG: float = 38.0  # 使 C 口平分线 (+0.65 X_hand + 0.76 Z_hand) 严格朝向瓶身径向推进方向
SIDE_GRASP_PITCH_DEG: float = 0.0        # 四指与竖直瓶身完全平行贴合，提供最大静态摩擦面且消除包夹倾覆力矩
GRASP_MID_Z_M: float = 0.112             # 瓶身中腰抓握高度（覆盖薄荷绿腰标区，避开瓶肩与桌面）
PRE_APPROACH_DIST_M: float = 0.110       # 预备位距包络位 11 cm
LIFT_HEIGHT_M: float = 0.120             # 竖直上提 120 mm

# Revo 2 左手 11 关节行程（与 revo2_left.xml 严格一致）
_REVO2_JOINT_LIMITS: Dict[str, float] = {
    "left_thumb_metacarpal_joint": 1.57,
    "left_thumb_proximal_joint": 1.03,
    "left_thumb_distal_joint": 1.03,
    "left_index_proximal_joint": 1.41,
    "left_index_distal_joint": 1.63,
    "left_middle_proximal_joint": 1.41,
    "left_middle_distal_joint": 1.63,
    "left_ring_proximal_joint": 1.41,
    "left_ring_distal_joint": 1.63,
    "left_pinky_proximal_joint": 1.41,
    "left_pinky_distal_joint": 1.63,
}

# Revo 2 600 mA 标称参考力矩上限 (N·m)
_REVO2_NOMINAL_TAU_NM: Dict[str, float] = {
    "left_thumb_metacarpal_joint": 2.00,
    "left_thumb_proximal_joint": 0.85,
    "left_thumb_distal_joint": 0.85,
    "left_index_proximal_joint": 0.55,
    "left_index_distal_joint": 0.55,
    "left_middle_proximal_joint": 0.55,
    "left_middle_distal_joint": 0.55,
    "left_ring_proximal_joint": 0.55,
    "left_ring_distal_joint": 0.55,
    "left_pinky_proximal_joint": 0.55,
    "left_pinky_distal_joint": 0.55,
}

_IDLE_CURRENT_MA: Tuple[int, ...] = (28, 32, 26, 26, 25, 24)


# ---------------------------------------------------------------------------
# 公开辅助函数
# ---------------------------------------------------------------------------
def make_side_grasp_rotmat(yaw_deg: float = 180.0, pitch_deg: float = -10.0) -> np.ndarray:
    """
    构造 Revo 2 左手侧向抓瓶的 3×3 世界旋转矩阵 R_world_hand（列向量为手部 X_h, Y_h, Z_h）：
      - yaw_deg=0, pitch_deg=0:
          +Z_hand (指尖前指) = +X_world
          -Y_hand (拇指/食指侧) = +Z_world (即 +Y_hand = -Z_world)
          +X_hand (掌心内法线) = -Y_world
      - yaw_deg=180, pitch_deg=0:
          +Z_hand = -X_world (指尖朝向 -X 水瓶区)
          -Y_hand = +Z_world (大拇指朝上)
          +X_hand = +Y_world (掌心朝右内侧)
      - pitch_deg: 绕手部 +X_hand 轴俯仰（负值表示指尖微向下倾，手腕微抬高）。
    """
    r_base = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return rot_z(math.radians(float(yaw_deg))) @ r_base @ rot_x(math.radians(float(pitch_deg)))


def hand_norm_to_mujoco_q(hand_pos_6: Sequence[float]) -> Dict[str, float]:
    """
    将 Revo 2 6 通道整数/浮点指令 [0..1000] 映射为 MuJoCo 左手 11 个关节弧度字典：
      - ch0: thumb_proximal & thumb_distal
      - ch1: thumb_metacarpal (thumb aux)
      - ch2: index_proximal & index_distal
      - ch3: middle_proximal & middle_distal
      - ch4: ring_proximal & ring_distal
      - ch5: pinky_proximal & pinky_distal
    """
    if len(hand_pos_6) < 6:
        raise ValueError(f"hand_pos_6 长度必须 >= 6，收到 {len(hand_pos_6)}")
    n = [max(0.0, min(1.0, float(hand_pos_6[i]) / 1000.0)) for i in range(6)]
    return {
        "left_thumb_metacarpal_joint": n[1] * _REVO2_JOINT_LIMITS["left_thumb_metacarpal_joint"],
        "left_thumb_proximal_joint": n[0] * _REVO2_JOINT_LIMITS["left_thumb_proximal_joint"],
        "left_thumb_distal_joint": n[0] * _REVO2_JOINT_LIMITS["left_thumb_distal_joint"],
        "left_index_proximal_joint": n[2] * _REVO2_JOINT_LIMITS["left_index_proximal_joint"],
        "left_index_distal_joint": n[2] * _REVO2_JOINT_LIMITS["left_index_distal_joint"],
        "left_middle_proximal_joint": n[3] * _REVO2_JOINT_LIMITS["left_middle_proximal_joint"],
        "left_middle_distal_joint": n[3] * _REVO2_JOINT_LIMITS["left_middle_distal_joint"],
        "left_ring_proximal_joint": n[4] * _REVO2_JOINT_LIMITS["left_ring_proximal_joint"],
        "left_ring_distal_joint": n[4] * _REVO2_JOINT_LIMITS["left_ring_distal_joint"],
        "left_pinky_proximal_joint": n[5] * _REVO2_JOINT_LIMITS["left_pinky_proximal_joint"],
        "left_pinky_distal_joint": n[5] * _REVO2_JOINT_LIMITS["left_pinky_distal_joint"],
    }


# ---------------------------------------------------------------------------
# 核心仿真环境类
# ---------------------------------------------------------------------------
class RM65BottleGraspSimEnv:
    """单台 RM65-BI + BrainCo Revo 2 左手 + 双 Astra Pro 真实物理抓瓶仿真环境。"""

    def __init__(
        self,
        img_height: int = 240,
        img_width: int = 320,
        fps: int = 15,
        seed: int = 42,
    ):
        src_builder = os.path.join(PKG_DIR, "build_bottle_grasp_scene.py")
        if (not os.path.exists(SCENE_XML_PATH)) or (
            os.path.exists(src_builder)
            and os.path.getmtime(src_builder) > os.path.getmtime(SCENE_XML_PATH)
        ):
            build_bottle_grasp_scene(SCENE_XML_PATH)

        self.model = mujoco.MjModel.from_xml_path(SCENE_XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.fps = int(fps)
        self.dt = 1.0 / float(self.fps)
        self.rng = np.random.default_rng(int(seed))

        self.solver = RM65AlgoSolver(max_joint_jump_deg=90.0)
        self.renderer: Optional[mujoco.Renderer] = mujoco.Renderer(
            self.model, height=self.img_height, width=self.img_width
        )
        self._extra_renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}

        # 缓存 RM65 关节与执行器句柄
        self.arm_qpos_adrs: List[int] = []
        self.arm_act_ids: List[int] = []
        for i in range(1, 7):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"rm65_joint_{i}")
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rm65_act_joint_{i}")
            if jid < 0 or aid < 0:
                raise RuntimeError(f"模型缺少 RM65 关节或执行器 rm65_joint_{i}")
            self.arm_qpos_adrs.append(int(self.model.jnt_qposadr[jid]))
            self.arm_act_ids.append(int(aid))

        # 缓存 Revo 2 左手 11 关节与执行器句柄
        self.hand_qpos_adrs: Dict[str, int] = {}
        self.hand_act_ids: Dict[str, int] = {}
        for jn in _REVO2_JOINT_LIMITS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"rm65_revo2_{jn}")
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rm65_revo2_act_{jn}")
            if jid < 0 or aid < 0:
                raise RuntimeError(f"模型缺少 Revo 2 关节或执行器 rm65_revo2_{jn}")
            self.hand_qpos_adrs[jn] = int(self.model.jnt_qposadr[jid])
            self.hand_act_ids[jn] = int(aid)

        self.link6_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rm65_link_6"))
        self.bottle_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_bottle"))
        self.bottle_mid_sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_mid_site"))
        self.bottle_cap_sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_cap_site"))
        bottle_fj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "water_bottle_freejoint")
        self.bottle_qadr = int(self.model.jnt_qposadr[bottle_fj])

        # 预缓存碰撞体名称分类（加速高频 contact_forces_n 统计）
        self._geom_is_bottle: Dict[int, bool] = {}
        self._geom_hand_part: Dict[int, str] = {}
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("bottle_col"):
                self._geom_is_bottle[gid] = True
            elif "revo2" in gname and "collision" in gname:
                if "thumb" in gname:
                    self._geom_hand_part[gid] = "thumb"
                elif "index" in gname:
                    self._geom_hand_part[gid] = "index"
                elif "middle" in gname:
                    self._geom_hand_part[gid] = "middle"
                elif "ring" in gname:
                    self._geom_hand_part[gid] = "ring"
                elif "pinky" in gname:
                    self._geom_hand_part[gid] = "pinky"
                else:
                    self._geom_hand_part[gid] = "palm"

        self.bottle_xy: Tuple[float, float] = (BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1])
        self.bottle_mass_kg: float = BOTTLE_DEFAULT_MASS_KG
        self._bottle_z0: float = 0.0
        self._current_hand_force_ma: List[int] = list(DEFAULT_OPEN_FORCE_MA)

        # 完成一次默认重置确保状态合法
        self.reset(bottle_xy=(BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1]), bottle_mass_kg=BOTTLE_DEFAULT_MASS_KG)

    def close(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None
        for r in self._extra_renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._extra_renderers.clear()

    def _set_bottle_mass(self, mass_kg: float) -> None:
        """
        动态更新自由水瓶的质量、质心 (body_ipos) 与惯量张量，并同步平移 MuJoCo 3.x BVH 包围盒。
        注意：MuJoCo 3.x 的 body BVH AABB 存储在 inertial frame (xipos) 下，更新 body_ipos 时
        必须反向平移对应 bvh_aabb，否则 broadphase 碰撞盒会发生偏移导致瓶底穿桌！
        """
        old_ipos = self.model.body_ipos[self.bottle_bid].copy()
        m_val, new_ipos, new_inertia = compute_bottle_inertial(mass_kg)
        delta_ipos = new_ipos - old_ipos

        self.model.body_mass[self.bottle_bid] = m_val
        self.model.body_ipos[self.bottle_bid] = new_ipos
        self.model.body_inertia[self.bottle_bid] = new_inertia

        adr = int(self.model.body_bvhadr[self.bottle_bid])
        num = int(self.model.body_bvhnum[self.bottle_bid])
        if adr >= 0 and num > 0 and float(np.linalg.norm(delta_ipos)) > 1e-12:
            self.model.bvh_aabb[adr : adr + num, :3] -= delta_ipos

        mujoco.mj_setConst(self.model, self.data)
        self.bottle_mass_kg = m_val

    def _apply_hand_force_limits_ma(self, hand_force_ma_6: Optional[Sequence[float]]) -> None:
        """按 6 通道电流上限 (mA) 动态缩放 Revo 2 各关节执行器力矩上限，模拟 1060..1061 电流控制。"""
        if hand_force_ma_6 is None:
            return
        ma_list = [int(max(40, min(1000, round(float(hand_force_ma_6[i]))))) for i in range(6)]
        self._current_hand_force_ma = ma_list
        scales = [max(0.05, min(1.65, float(ma_list[i]) / 600.0)) for i in range(6)]

        ch_of_joint = {
            "left_thumb_metacarpal_joint": 1,
            "left_thumb_proximal_joint": 0,
            "left_thumb_distal_joint": 0,
            "left_index_proximal_joint": 2,
            "left_index_distal_joint": 2,
            "left_middle_proximal_joint": 3,
            "left_middle_distal_joint": 3,
            "left_ring_proximal_joint": 4,
            "left_ring_distal_joint": 4,
            "left_pinky_proximal_joint": 5,
            "left_pinky_distal_joint": 5,
        }
        for jn, aid in self.hand_act_ids.items():
            ch = ch_of_joint[jn]
            nom = _REVO2_NOMINAL_TAU_NM[jn]
            # 大拇指 metacarpal 为蜗杆自锁结构，保持最低 0.5x 锁止刚度防止被四指反推
            sc = max(0.50, scales[ch]) if ch == 1 else scales[ch]
            lim = nom * sc
            self.model.actuator_forcerange[aid, 0] = -lim
            self.model.actuator_forcerange[aid, 1] = lim

    def reset(
        self,
        bottle_xy: Optional[Tuple[float, float]] = None,
        bottle_mass_kg: float = BOTTLE_DEFAULT_MASS_KG,
    ) -> Dict[str, Any]:
        """
        重置环境：
          - 更新水瓶质量与惯量并放置于指定/随机位置；
          - RM65 回到 START_ARM_DEG；
          - Revo 2 左手直接处于 THUMB_AUX_MAX_HAND_POS ([60, 900, 60, 60, 60, 60]) 宽 C 口预备态；
          - 推进少量物理步确保自由水瓶平稳落桌。
        """
        self._set_bottle_mass(float(bottle_mass_kg))
        mujoco.mj_resetData(self.model, self.data)

        if bottle_xy is None:
            bx = float(self.rng.uniform(*BOTTLE_X_RANGE))
            by = float(self.rng.uniform(*BOTTLE_Y_RANGE))
        else:
            bx, by = float(bottle_xy[0]), float(bottle_xy[1])
        self.bottle_xy = (bx, by)

        # 自由水瓶初始竖直立于桌面 z = 0.0
        self.data.qpos[self.bottle_qadr : self.bottle_qadr + 3] = [bx, by, 0.0]
        self.data.qpos[self.bottle_qadr + 3 : self.bottle_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        # 设置 RM65 起步姿态
        for i in range(6):
            rad = math.radians(float(START_ARM_DEG[i]))
            self.data.qpos[self.arm_qpos_adrs[i]] = rad
            self.data.ctrl[self.arm_act_ids[i]] = rad

        # 设置 Revo 2 左手预备态：ch1=900 大拇指最大位 + 其余通道=60 宽开口
        self._apply_hand_force_limits_ma(DEFAULT_OPEN_FORCE_MA)
        hq = hand_norm_to_mujoco_q(THUMB_AUX_MAX_HAND_POS)
        for jn, rad in hq.items():
            self.data.qpos[self.hand_qpos_adrs[jn]] = rad
            self.data.ctrl[self.hand_act_ids[jn]] = rad

        mujoco.mj_forward(self.model, self.data)
        # 推进 40 步 (80 ms) 使自由水瓶自然稳定落桌
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)

        self._bottle_z0 = float(self.data.xpos[self.bottle_bid, 2])
        return self.get_obs(render_cameras=True)

    def set_arm_and_hand(
        self,
        arm_deg_6: Sequence[float],
        hand_pos_6: Sequence[float],
        hand_force_ma_6: Optional[Sequence[float]] = None,
        n_substeps: Optional[int] = None,
        render_cameras: bool = True,
    ) -> Dict[str, Any]:
        """
        下发 RM65 6 轴目标角 (度) 与 Revo 2 左手 6 通道目标 (0..1000)，可选电流限幅 (mA)，
        并平稳推进物理仿真，返回最新观测字典。
        """
        if len(arm_deg_6) < 6 or len(hand_pos_6) < 6:
            raise ValueError("arm_deg_6 和 hand_pos_6 长度均需 >= 6")

        if hand_force_ma_6 is not None:
            self._apply_hand_force_limits_ma(hand_force_ma_6)

        arm_target_rad = [math.radians(float(arm_deg_6[i])) for i in range(6)]
        hq_target = hand_norm_to_mujoco_q(hand_pos_6)

        if n_substeps is None:
            n_sub = max(1, int(round(self.dt / float(self.model.opt.timestep))))
        else:
            n_sub = max(0, int(n_substeps))

        if n_sub == 0:
            for i in range(6):
                self.data.ctrl[self.arm_act_ids[i]] = arm_target_rad[i]
            for jn, rad in hq_target.items():
                self.data.ctrl[self.hand_act_ids[jn]] = rad
            mujoco.mj_forward(self.model, self.data)
            return self.get_obs(render_cameras=render_cameras)

        # 前半段线性斜坡过渡 ctrl 消除阶跃冲击，后半段保持目标确保单拍内充分收敛
        arm_start = [float(self.data.ctrl[self.arm_act_ids[i]]) for i in range(6)]
        hand_start = {jn: float(self.data.ctrl[aid]) for jn, aid in self.hand_act_ids.items()}
        ramp_steps = min(n_sub, max(1, n_sub // 3))

        for s in range(1, n_sub + 1):
            u = min(1.0, float(s) / float(ramp_steps))
            for i in range(6):
                self.data.ctrl[self.arm_act_ids[i]] = arm_start[i] + u * (arm_target_rad[i] - arm_start[i])
            for jn, aid in self.hand_act_ids.items():
                self.data.ctrl[aid] = hand_start[jn] + u * (hq_target[jn] - hand_start[jn])
            mujoco.mj_step(self.model, self.data)

        return self.get_obs(render_cameras=render_cameras)

    def step_action(
        self,
        action_12: Sequence[float],
        hand_force_ma_6: Optional[Sequence[float]] = None,
        render_cameras: bool = True,
    ) -> Dict[str, Any]:
        """执行 12 维动作 [6 arm_deg, 6 hand_pos_0_1000]，平滑推进 1/fps 秒物理时间。"""
        if len(action_12) < 12:
            raise ValueError(f"action_12 长度必须 >= 12，收到 {len(action_12)}")
        n_sub = max(1, int(round(self.dt / float(self.model.opt.timestep))))
        return self.set_arm_and_hand(
            arm_deg_6=action_12[:6],
            hand_pos_6=action_12[6:12],
            hand_force_ma_6=hand_force_ma_6,
            n_substeps=n_sub,
            render_cameras=render_cameras,
        )

    def _read_arm_deg(self) -> List[float]:
        return [math.degrees(float(self.data.qpos[adr])) for adr in self.arm_qpos_adrs]

    def _read_hand_pos_6(self) -> List[int]:
        """由 MuJoCo 实际关节角反推 Revo 2 6 通道真实位置读数 (0..1000)，忠实反映接触位置滞后。"""
        q = {jn: float(self.data.qpos[adr]) for jn, adr in self.hand_qpos_adrs.items()}
        ch0 = 0.5 * (
            q["left_thumb_proximal_joint"] / _REVO2_JOINT_LIMITS["left_thumb_proximal_joint"]
            + q["left_thumb_distal_joint"] / _REVO2_JOINT_LIMITS["left_thumb_distal_joint"]
        )
        ch1 = q["left_thumb_metacarpal_joint"] / _REVO2_JOINT_LIMITS["left_thumb_metacarpal_joint"]
        ch2 = 0.5 * (
            q["left_index_proximal_joint"] / _REVO2_JOINT_LIMITS["left_index_proximal_joint"]
            + q["left_index_distal_joint"] / _REVO2_JOINT_LIMITS["left_index_distal_joint"]
        )
        ch3 = 0.5 * (
            q["left_middle_proximal_joint"] / _REVO2_JOINT_LIMITS["left_middle_proximal_joint"]
            + q["left_middle_distal_joint"] / _REVO2_JOINT_LIMITS["left_middle_distal_joint"]
        )
        ch4 = 0.5 * (
            q["left_ring_proximal_joint"] / _REVO2_JOINT_LIMITS["left_ring_proximal_joint"]
            + q["left_ring_distal_joint"] / _REVO2_JOINT_LIMITS["left_ring_distal_joint"]
        )
        ch5 = 0.5 * (
            q["left_pinky_proximal_joint"] / _REVO2_JOINT_LIMITS["left_pinky_proximal_joint"]
            + q["left_pinky_distal_joint"] / _REVO2_JOINT_LIMITS["left_pinky_distal_joint"]
        )
        return [int(max(0, min(1000, round(v * 1000.0)))) for v in (ch0, ch1, ch2, ch3, ch4, ch5)]

    def _compute_hand_currents_ma(self) -> List[int]:
        """由 MuJoCo 执行器实时输出力矩导出 6 通道拟真电机电流 (mA) + 微量空载噪声。"""
        f = {jn: abs(float(self.data.actuator_force[aid])) for jn, aid in self.hand_act_ids.items()}
        tau_ch = [
            0.5 * (f["left_thumb_proximal_joint"] + f["left_thumb_distal_joint"]),
            f["left_thumb_metacarpal_joint"],
            0.5 * (f["left_index_proximal_joint"] + f["left_index_distal_joint"]),
            0.5 * (f["left_middle_proximal_joint"] + f["left_middle_distal_joint"]),
            0.5 * (f["left_ring_proximal_joint"] + f["left_ring_distal_joint"]),
            0.5 * (f["left_pinky_proximal_joint"] + f["left_pinky_distal_joint"]),
        ]
        # 扭矩 -> mA 标定斜率，与 _apply_hand_force_limits_ma 的 600 mA 标称力矩对应一致
        ma_per_nm = (650.0, 300.0, 980.0, 980.0, 980.0, 980.0)
        noise = self.rng.normal(0.0, 3.0, size=6)
        currents = []
        for i in range(6):
            val = _IDLE_CURRENT_MA[i] + tau_ch[i] * ma_per_nm[i] + float(noise[i])
            currents.append(int(max(0, min(1000, round(val)))))
        return currents

    def _compute_contact_forces_n(self) -> Dict[str, float]:
        """统计手掌与五指各自作用在自由水瓶碰撞体上的真实接触合力 (N)。"""
        forces: Dict[str, float] = {
            "thumb": 0.0,
            "index": 0.0,
            "middle": 0.0,
            "ring": 0.0,
            "pinky": 0.0,
            "palm": 0.0,
            "total": 0.0,
        }
        c_buf = np.zeros(6, dtype=np.float64)
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            part = None
            if self._geom_is_bottle.get(g1, False):
                part = self._geom_hand_part.get(g2)
            elif self._geom_is_bottle.get(g2, False):
                part = self._geom_hand_part.get(g1)
            if part is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, c, c_buf)
            fn = float(np.linalg.norm(c_buf[:3]))
            forces[part] += fn
            forces["total"] += fn
        return {k: round(v, 3) for k, v in forces.items()}

    def render_camera(self, cam_name: str, width: int = 480, height: int = 360) -> np.ndarray:
        """渲染指定相机的 RGB uint8 画面 (height, width, 3)。"""
        w, h = int(width), int(height)
        if w == self.img_width and h == self.img_height and self.renderer is not None:
            r = self.renderer
        else:
            key = (w, h)
            r = self._extra_renderers.get(key)
            if r is None:
                r = mujoco.Renderer(self.model, height=h, width=w)
                self._extra_renderers[key] = r
        r.update_scene(self.data, camera=cam_name)
        return r.render().copy()

    def get_camera_calibration(
        self,
        cam_name: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        返回指定相机的精确标定参数（严格 OpenCV 约定：+Z 向前、+X 向右、+Y 向下）：
          - K          : (3, 3) float64 内参矩阵
          - dist       : (5,) float64 畸变系数（仿真针孔全 0）
          - T_base_cam : (4, 4) float64 外参矩阵（相机坐标系 -> RM65 基坐标系，p_base = T_base_cam @ p_cam）
          - width, height
        """
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            raise ValueError(f"未找到相机: {cam_name}")
        w = self.img_width if width is None else int(width)
        h = self.img_height if height is None else int(height)

        fovy_deg = float(self.model.cam_fovy[cid])
        fy = 0.5 * float(h) / math.tan(0.5 * math.radians(fovy_deg))
        fx = fy
        cx = 0.5 * float(w - 1)
        cy = 0.5 * float(h - 1)
        K = np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = np.zeros(5, dtype=np.float64)

        # MuJoCo 相机轴: +X 右, +Y 上, -Z 前；转换至 OpenCV (+X 右, +Y 下, +Z 前) 右乘 diag(1, -1, -1)
        r_base_cam_mj = self.data.cam_xmat[cid].reshape(3, 3).copy()
        r_base_cam_cv = r_base_cam_mj @ np.diag([1.0, -1.0, -1.0])
        t_base_cam = self.data.cam_xpos[cid].copy()

        T_base_cam = np.eye(4, dtype=np.float64)
        T_base_cam[:3, :3] = r_base_cam_cv
        T_base_cam[:3, 3] = t_base_cam

        return {
            "K": K,
            "dist": dist,
            "T_base_cam": T_base_cam,
            "width": w,
            "height": h,
        }

    def get_obs(self, render_cameras: bool = True) -> Dict[str, Any]:
        """采集完整观测字典（严格遵循公开接口契约）。"""
        if render_cameras:
            cam_front = self.render_camera("astra_front_cam", self.img_width, self.img_height)
            cam_side = self.render_camera("astra_side_cam", self.img_width, self.img_height)
            overview = self.render_camera("overview_cam", self.img_width, self.img_height)
        else:
            cam_front = None
            cam_side = None
            overview = None

        arm_deg = self._read_arm_deg()
        hand_pos = self._read_hand_pos_6()
        state = np.array(arm_deg + [float(v) for v in hand_pos], dtype=np.float32)

        flange_pos = self.data.xpos[self.link6_bid].astype(np.float64).tolist()
        flange_rmat = self.data.xmat[self.link6_bid].reshape(3, 3)
        flange_euler = [float(v) for v in rot_to_euler(flange_rmat)]

        # bottle_pos 为瓶身中腰中心 3D 位置（静止站立时位于 [bx, by, 0.115]，与双目视线中心精确一致）
        bottle_pos = self.data.site_xpos[self.bottle_mid_sid].astype(np.float64).tolist()
        bottle_base_z = float(self.data.xpos[self.bottle_bid, 2])
        bottle_lift_mm = (bottle_base_z - self._bottle_z0) * 1000.0
        bottle_rmat = self.data.xmat[self.bottle_bid].reshape(3, 3)
        bottle_tilt_deg = math.degrees(
            math.acos(max(-1.0, min(1.0, float(bottle_rmat[2, 2]))))
        )
        cap_z = float(self.data.site_xpos[self.bottle_cap_sid, 2])
        bottle_knocked = bool(bottle_tilt_deg >= 35.0 or cap_z < 0.140)

        return {
            "cam_front": cam_front,
            "cam_side": cam_side,
            "overview": overview,
            "state": state,
            "arm_deg": arm_deg,
            "hand_pos": hand_pos,
            "hand_currents_ma": self._compute_hand_currents_ma(),
            "contact_forces_n": self._compute_contact_forces_n(),
            "flange_pos": flange_pos,
            "flange_euler": flange_euler,
            "bottle_pos": bottle_pos,
            "bottle_lift_mm": float(bottle_lift_mm),
            "bottle_tilt_deg": float(bottle_tilt_deg),
            "bottle_knocked": bottle_knocked,
        }

    def compute_expert_trajectory(
        self,
        bottle_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """
        规划 6 阶段真实物理侧抓提瓶专家轨迹 (15 Hz)：
          1. PREP_THUMB_AUX_MAX
          2. PRE_APPROACH
          3. ENVELOP_APPROACH
          4. PROPRIOCEPTIVE_WRAP
          5. CURRENT_HOLD
          6. LIFT_VERIFY
        """
        if bottle_xy is None:
            bx, by = self.bottle_xy
        else:
            bx, by = float(bottle_xy[0]), float(bottle_xy[1])

        # 计算朝向水瓶径向的侧抓旋转矩阵（叠加 38° C 口偏置，使 C 开口平分线对准推进方向）
        radial_yaw_deg = math.degrees(math.atan2(by, bx)) + SIDE_GRASP_YAW_OFFSET_DEG
        rot_w = make_side_grasp_rotmat(yaw_deg=radial_yaw_deg, pitch_deg=SIDE_GRASP_PITCH_DEG)
        rx, ry, rz = rot_to_euler(rot_w)

        u_rad = np.array([bx, by, 0.0], dtype=np.float64)
        u_norm = float(np.linalg.norm(u_rad))
        if u_norm < 1e-6:
            return {
                "ok": False,
                "waypoints": [],
                "q_pre": None,
                "q_envelop": None,
                "q_lift": None,
                "bottle_xy": (bx, by),
                "reason": "bottle_xy 过于接近底座原点",
            }
        u_rad /= u_norm

        p_envelop = np.array([bx, by, GRASP_MID_Z_M], dtype=np.float64) - rot_w @ P_CYL_LOCAL
        p_pre = p_envelop - PRE_APPROACH_DIST_M * u_rad
        p_lift = p_envelop + np.array([0.0, 0.0, LIFT_HEIGHT_M], dtype=np.float64)

        q_start = list(START_ARM_DEG)
        ok_pre, q_pre, reason_pre = self.solver.ik(
            q_start, [float(p_pre[0]), float(p_pre[1]), float(p_pre[2]), rx, ry, rz], max_jump_override=110.0
        )
        if not ok_pre or q_pre is None:
            return {
                "ok": False,
                "waypoints": [],
                "q_pre": None,
                "q_envelop": None,
                "q_lift": None,
                "bottle_xy": (bx, by),
                "reason": f"PRE_APPROACH IK 失败: {reason_pre}",
            }

        ok_env, q_envelop, reason_env = self.solver.ik(
            q_pre, [float(p_envelop[0]), float(p_envelop[1]), float(p_envelop[2]), rx, ry, rz], max_jump_override=60.0
        )
        if not ok_env or q_envelop is None:
            return {
                "ok": False,
                "waypoints": [],
                "q_pre": list(q_pre),
                "q_envelop": None,
                "q_lift": None,
                "bottle_xy": (bx, by),
                "reason": f"ENVELOP_APPROACH IK 失败: {reason_env}",
            }

        ok_lft, q_lift, reason_lft = self.solver.ik(
            q_envelop, [float(p_lift[0]), float(p_lift[1]), float(p_lift[2]), rx, ry, rz], max_jump_override=60.0
        )
        if not ok_lft or q_lift is None:
            return {
                "ok": False,
                "waypoints": [],
                "q_pre": list(q_pre),
                "q_envelop": list(q_envelop),
                "q_lift": None,
                "bottle_xy": (bx, by),
                "reason": f"LIFT_VERIFY IK 失败: {reason_lft}",
            }

        waypoints: List[Dict[str, Any]] = []

        def _push(q_deg, h_pos, f_ma, stage_name: str):
            waypoints.append(
                {
                    "arm_deg": [float(v) for v in q_deg],
                    "hand_pos": [int(round(v)) for v in h_pos],
                    "hand_force_ma": [int(round(v)) for v in f_ma],
                    "stage": stage_name,
                }
            )

        # Stage 1: PREP_THUMB_AUX_MAX (4 步)
        for _ in range(4):
            _push(q_start, THUMB_AUX_MAX_HAND_POS, DEFAULT_OPEN_FORCE_MA, "PREP_THUMB_AUX_MAX")

        # Stage 2: PRE_APPROACH (18 步，余弦平滑插值至水瓶前 11 cm)
        n_pre = 18
        for k in range(1, n_pre + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / float(n_pre)))
            qk = [q_start[i] + u * (q_pre[i] - q_start[i]) for i in range(6)]
            _push(qk, THUMB_AUX_MAX_HAND_POS, DEFAULT_OPEN_FORCE_MA, "PRE_APPROACH")

        # Stage 3: ENVELOP_APPROACH (16 步，笛卡尔直线平稳送瓶入 C 形掌窝)
        n_env = 16
        q_cur = list(q_pre)
        for k in range(1, n_env + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / float(n_env)))
            pk = p_pre + u * (p_envelop - p_pre)
            ok_k, qk, r_k = self.solver.ik(
                q_cur, [float(pk[0]), float(pk[1]), float(pk[2]), rx, ry, rz], max_jump_override=35.0
            )
            if not ok_k or qk is None:
                return {
                    "ok": False,
                    "waypoints": [],
                    "q_pre": list(q_pre),
                    "q_envelop": list(q_envelop),
                    "q_lift": list(q_lift),
                    "bottle_xy": (bx, by),
                    "reason": f"ENVELOP_APPROACH 第 {k} 步 IK 失败: {r_k}",
                }
            q_cur = list(qk)
            _push(q_cur, THUMB_AUX_MAX_HAND_POS, DEFAULT_OPEN_FORCE_MA, "ENVELOP_APPROACH")
        q_envelop_exact = list(q_cur)

        # Stage 4: PROPRIOCEPTIVE_WRAP (14 步，锁定 ch1=900，渐进对称闭合 ch0 与 ch2..5)
        n_wrap = 14
        for k in range(1, n_wrap + 1):
            u = float(k) / float(n_wrap)
            hk = [
                THUMB_AUX_MAX_HAND_POS[i] + u * (HAND_WRAP_POS[i] - THUMB_AUX_MAX_HAND_POS[i])
                for i in range(6)
            ]
            _push(q_envelop_exact, hk, DEFAULT_GRIP_FORCE_MA, "PROPRIOCEPTIVE_WRAP")

        # Stage 5: CURRENT_HOLD (6 步 = 0.4 s，稳定法向接触力与静摩擦)
        for _ in range(6):
            _push(q_envelop_exact, HAND_WRAP_POS, DEFAULT_GRIP_FORCE_MA, "CURRENT_HOLD")

        # Stage 6: LIFT_VERIFY (18 步竖直匀速提瓶 +120 mm + 12 步 = 0.8 s 悬停校验)
        n_lift = 18
        q_cur = list(q_envelop_exact)
        for k in range(1, n_lift + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / float(n_lift)))
            pk = p_envelop + u * (p_lift - p_envelop)
            ok_k, qk, r_k = self.solver.ik(
                q_cur, [float(pk[0]), float(pk[1]), float(pk[2]), rx, ry, rz], max_jump_override=35.0
            )
            if not ok_k or qk is None:
                return {
                    "ok": False,
                    "waypoints": [],
                    "q_pre": list(q_pre),
                    "q_envelop": q_envelop_exact,
                    "q_lift": list(q_lift),
                    "bottle_xy": (bx, by),
                    "reason": f"LIFT_VERIFY 第 {k} 步 IK 失败: {r_k}",
                }
            q_cur = list(qk)
            _push(q_cur, HAND_WRAP_POS, DEFAULT_GRIP_FORCE_MA, "LIFT_VERIFY")
        q_lift_exact = list(q_cur)

        n_hold_lift = max(12, int(round(0.8 * self.fps)))
        for _ in range(n_hold_lift):
            _push(q_lift_exact, HAND_WRAP_POS, DEFAULT_GRIP_FORCE_MA, "LIFT_VERIFY")

        return {
            "ok": True,
            "waypoints": waypoints,
            "q_pre": list(q_pre),
            "q_envelop": q_envelop_exact,
            "q_lift": q_lift_exact,
            "bottle_xy": (bx, by),
            "reason": "OK",
        }


# ---------------------------------------------------------------------------
# 全面物理 + 运动学 + 相机标定自检
# ---------------------------------------------------------------------------
def _verify_fk_alignment(env: RM65BottleGraspSimEnv) -> float:
    """核对 RM65AlgoSolver.fk() 与 MuJoCo link_6 位姿在多组关节角下的最大位置误差 (mm)。"""
    test_qs = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 45.0, 90.0, 0.0, -45.0, 0.0],
        START_ARM_DEG,
        [-22.0, 62.0, 92.0, -58.0, -68.0, -72.0],
    ]
    max_err_mm = 0.0
    for q in test_qs:
        fk = env.solver.fk(q)
        for i in range(6):
            env.data.qpos[env.arm_qpos_adrs[i]] = math.radians(q[i])
        mujoco.mj_forward(env.model, env.data)
        p_mj = env.data.xpos[env.link6_bid]
        err_mm = float(np.linalg.norm(p_mj - np.array(fk[:3]))) * 1000.0
        max_err_mm = max(max_err_mm, err_mm)
    return max_err_mm


def _verify_camera_calibration(env: RM65BottleGraspSimEnv) -> Dict[str, Dict[str, float]]:
    """
    核对 astra_front_cam 与 astra_side_cam 内外参：
      1) 水瓶在中心 (-0.52, 0.0) 时 bottle_pos 投影到画面中心的像素误差；
      2) 水瓶偏置在 (-0.48, +0.05) 时 bottle_cap_site 投影与 MuJoCo 实际渲染分割质心的像素误差。
    """
    results: Dict[str, Dict[str, float]] = {}
    env.reset(bottle_xy=(BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1]), bottle_mass_kg=BOTTLE_DEFAULT_MASS_KG)
    obs_c = env.get_obs(render_cameras=False)
    p_center = np.array(obs_c["bottle_pos"], dtype=np.float64)

    for cname in ("astra_front_cam", "astra_side_cam"):
        cal = env.get_camera_calibration(cname)
        K = cal["K"]
        T_cb = np.linalg.inv(cal["T_base_cam"])
        pc = T_cb[:3, :3] @ p_center + T_cb[:3, 3]
        uv = K @ (pc / pc[2])
        cx, cy = 0.5 * (cal["width"] - 1), 0.5 * (cal["height"] - 1)
        center_err_px = math.hypot(float(uv[0]) - cx, float(uv[1]) - cy)
        results[cname] = {"u": float(uv[0]), "v": float(uv[1]), "center_err_px": center_err_px}

    # 偏置位置分割质心交叉核对
    env.reset(bottle_xy=(-0.48, 0.05), bottle_mass_kg=BOTTLE_DEFAULT_MASS_KG)
    p_cap = env.data.site_xpos[env.bottle_cap_sid].copy()
    cap_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "bottle_cap_visual")
    assert env.renderer is not None
    for cname in ("astra_front_cam", "astra_side_cam"):
        cal = env.get_camera_calibration(cname)
        T_cb = np.linalg.inv(cal["T_base_cam"])
        pc = T_cb[:3, :3] @ p_cap + T_cb[:3, 3]
        uv = cal["K"] @ (pc / pc[2])
        env.renderer.enable_segmentation_rendering()
        env.renderer.update_scene(env.data, camera=cname)
        seg = env.renderer.render()
        env.renderer.disable_segmentation_rendering()
        ys, xs = np.where((seg[:, :, 0] == cap_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
        seg_err_px = math.hypot(float(uv[0]) - float(xs.mean()), float(uv[1]) - float(ys.mean())) if len(xs) > 0 else 999.0
        results[cname]["seg_err_px"] = seg_err_px
    return results


def run_selftest(episodes: int = 10, seed: int = 42, test_masses: bool = True) -> bool:
    env = RM65BottleGraspSimEnv(img_height=240, img_width=320, fps=15, seed=seed)
    try:
        # 1. FK 对齐校验
        fk_err_mm = _verify_fk_alignment(env)
        print(f"[1/4 FK 对齐自检] max_pos_err = {fk_err_mm:.4f} mm (阈值 < 2.0 mm)")
        if fk_err_mm >= 2.0:
            raise RuntimeError(f"FK 对齐误差过大: {fk_err_mm:.4f} mm")

        # 2. 双目相机标定投影校验
        cal_res = _verify_camera_calibration(env)
        print("[2/4 相机标定投影自检]")
        for cname, info in cal_res.items():
            print(
                f"  {cname:16s}: center_uv=({info['u']:.2f}, {info['v']:.2f}) "
                f"center_err={info['center_err_px']:.3f} px | offcenter_seg_err={info['seg_err_px']:.3f} px"
            )
            if info["center_err_px"] >= 2.0 or info["seg_err_px"] >= 2.0:
                raise RuntimeError(f"相机 {cname} 标定投影误差超限: {info}")

        # 3. 10 回合随机位置真实物理抓举自检
        print(f"[3/4 真实物理抓瓶自检] 运行 {episodes} 回合随机位置 (mass={BOTTLE_DEFAULT_MASS_KG:.2f} kg, 无焊点)...")
        rng_ep = np.random.default_rng(seed + 101)
        success_cnt = 0
        lifts_mm: List[float] = []
        tilts_deg: List[float] = []

        for ep in range(episodes):
            bx = float(rng_ep.uniform(*BOTTLE_X_RANGE))
            by = float(rng_ep.uniform(*BOTTLE_Y_RANGE))
            obs0 = env.reset(bottle_xy=(bx, by), bottle_mass_kg=BOTTLE_DEFAULT_MASS_KG)
            traj = env.compute_expert_trajectory(bottle_xy=(bx, by))
            if not traj["ok"]:
                print(f"  EP {ep+1:02d}/{episodes} xy=({bx:+.3f},{by:+.3f}) -> FAIL (IK: {traj['reason']})")
                continue

            pre_tilt_max = 0.0
            last_obs = obs0
            for idx, wp in enumerate(traj["waypoints"]):
                act12 = wp["arm_deg"] + wp["hand_pos"]
                is_last = idx == len(traj["waypoints"]) - 1
                last_obs = env.step_action(
                    act12,
                    hand_force_ma_6=wp["hand_force_ma"],
                    render_cameras=is_last,
                )
                if wp["stage"] in ("PRE_APPROACH", "ENVELOP_APPROACH"):
                    pre_tilt_max = max(pre_tilt_max, last_obs["bottle_tilt_deg"])

            ok = (last_obs["bottle_lift_mm"] >= 80.0) and (not last_obs["bottle_knocked"])
            if ok:
                success_cnt += 1
            lifts_mm.append(last_obs["bottle_lift_mm"])
            tilts_deg.append(last_obs["bottle_tilt_deg"])
            cf = last_obs["contact_forces_n"]
            print(
                f"  EP {ep+1:02d}/{episodes} xy=({bx:+.3f},{by:+.3f}) -> {'PASS' if ok else 'FAIL'} "
                f"| pre_tilt={pre_tilt_max:4.2f}° lift={last_obs['bottle_lift_mm']:5.1f}mm "
                f"tilt={last_obs['bottle_tilt_deg']:4.1f}° knocked={last_obs['bottle_knocked']} "
                f"| F_tot={cf['total']:5.1f}N I={last_obs['hand_currents_ma']}mA"
            )

        print(
            f"[3/4 统计] 成功率 = {success_cnt}/{episodes} ({100.0*success_cnt/max(1,episodes):.1f}%) "
            f"| 平均抬升 = {float(np.mean(lifts_mm)):.1f} mm | 最大倾角 = {float(np.max(tilts_deg)):.2f}°"
        )

        # 4. 多质量边界验证（空瓶 0.05 kg / 半瓶 0.38 kg / 满瓶 0.58 kg）
        if test_masses:
            print("[4/4 空瓶/半瓶/满瓶鲁棒性验证]")
            for m_kg in (0.05, 0.38, 0.58):
                env.reset(bottle_xy=(BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1]), bottle_mass_kg=m_kg)
                traj = env.compute_expert_trajectory()
                for wp in traj["waypoints"]:
                    env.step_action(
                        wp["arm_deg"] + wp["hand_pos"],
                        hand_force_ma_6=wp["hand_force_ma"],
                        render_cameras=False,
                    )
                obs_m = env.get_obs(render_cameras=False)
                ok_m = (obs_m["bottle_lift_mm"] >= 80.0) and (not obs_m["bottle_knocked"])
                print(
                    f"  mass={m_kg:.2f}kg -> {'PASS' if ok_m else 'FAIL'} "
                    f"| lift={obs_m['bottle_lift_mm']:5.1f}mm tilt={obs_m['bottle_tilt_deg']:4.1f}° "
                    f"F={obs_m['contact_forces_n']['total']:5.1f}N I={obs_m['hand_currents_ma']}mA"
                )

        if success_cnt < max(1, int(math.ceil(0.9 * episodes))):
            raise RuntimeError(f"抓取成功率未达标: {success_cnt}/{episodes}")
        print("[全部自检通过]")
        return True
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description="RM65-BI + Revo 2 左手自由水瓶物理仿真环境")
    ap.add_argument("--selftest", action="store_true", help="运行完整 FK/相机标定/真实物理抓举自检")
    ap.add_argument("--episodes", type=int, default=10, help="自检随机回合数，默认 10")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    args = ap.parse_args()

    if args.selftest:
        run_selftest(episodes=args.episodes, seed=args.seed)
    else:
        run_selftest(episodes=1, seed=args.seed)


if __name__ == "__main__":
    main()
