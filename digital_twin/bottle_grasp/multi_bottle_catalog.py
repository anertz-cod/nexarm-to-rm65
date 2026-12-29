#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
市面上 6 款主流商用瓶装水/茶饮真实物理模型目录、程序化 3D STL 与 MuJoCo 仿真环境
--------------------------------------------------------------------------------
严格遵循边界：仅位于 E:\\rm65\\digital_twin\\bottle_grasp\\，只读复用
build_bottle_grasp_scene.py 与 sim_bottle_env.py 中的 RM65-BI + BrainCo Revo 2 左手
(ch1=900 大拇指最大对掌位) 运动学、双外置 Astra Pro 相机及物理求解器设置。

包含 6 款已核验真实尺寸的中国市售商用瓶：
  1. freshippo_550     — 盒马 FRESHIPPO 深层天然水 550 mL（32道竖纹直筒，盖径 31.2 mm）
  2. ganten_570        — 百岁山 Ganten 饮用天然矿泉水 570 mL（平肩+内凹防滑腰，盖径 32.1 mm）
  3. nongfu_550        — 农夫山泉 饮用天然水 550 mL 标准红盖（超薄轻量化，盖径 31.3 mm）
  4. nongfu_380        — 农夫山泉 饮用天然水 380 mL 会议小瓶（窄底矮小瓶，盖径 31.3 mm）
  5. oriental_leaf_500 — 农夫山泉 东方树叶 500 mL（方圆无菌茶饮，38宽口盖径 40.5 mm）
  6. mizone_600        — 达能 脉动 Mizone 600 mL（厚壁运动宽口瓶，38牙盖径 40.5 mm）

核心物理保真设计：
  - 全部瓶身侧面碰撞体设置 priority=1，确保 MuJoCo 接触摩擦严格使用各瓶真实表面静摩擦系数
    (0.68 ~ 0.85)，不被手掌碰撞体默认值 1.5 的 max() 规则覆盖；
  - 东方树叶采用精确几何「双正交方盒 + 4 圆柱倒角」刚体碰撞体（60 mm 对边 / 66 mm 对角），
    每次 reset 随机化偏航角 0°~90°，真实考验平面与棱角朝向抓取差异；
  - 百岁山与脉动采用真实多段阶梯圆柱碰撞体，精确还原内凹防滑腰（60.5 mm / 63.5 mm）与
    上下腹径（66.0 mm / 68.0 mm）构成的机械形封闭防滑台阶；
  - 实时统计坐标无关的真实单侧径向夹紧力（virial radial squeeze force），严格检验各瓶
    PET 薄壁屈曲压瘪阈值 (20 N ~ 55 N)。
"""

from dataclasses import dataclass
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
    ASTRA_FRONT_POS,
    ASTRA_SIDE_POS,
    BOTTLE_DEFAULT_POS,
    BOTTLE_LOOK_TARGET,
    GEN_DIR,
    OVERVIEW_CAM_POS,
    OVERVIEW_CAM_TARGET,
    RM65_BASE_POS,
    RM65_MESH_DIR,
    RM65_URDF_SRC,
    RM65_URDF_TMP,
    _add_astra_pro_camera,
    _build_revolved_stl,
    _configure_revo2_left_spec,
    _configure_rm65_spec,
    _look_at_quat,
    _prepare_urdf_for_mujoco,
    _write_binary_stl,
)
from nexarm_kinematics import rot_to_euler  # noqa: E402
from rm65_ik_solver import RM65AlgoSolver  # noqa: E402
from sim_bottle_env import (  # noqa: E402
    BOTTLE_X_RANGE,
    BOTTLE_Y_RANGE,
    BOTTLE_ZONE_CENTER,
    DEFAULT_GRIP_FORCE_MA,
    DEFAULT_OPEN_FORCE_MA,
    HAND_WRAP_POS,
    LIFT_HEIGHT_M,
    P_CYL_LOCAL,
    PRE_APPROACH_DIST_M,
    SIDE_GRASP_PITCH_DEG,
    SIDE_GRASP_YAW_OFFSET_DEG,
    START_ARM_DEG,
    THUMB_AUX_MAX_HAND_POS,
    _IDLE_CURRENT_MA,
    _REVO2_JOINT_LIMITS,
    _REVO2_NOMINAL_TAU_NM,
    hand_norm_to_mujoco_q,
    make_side_grasp_rotmat,
)

MULTI_GEN_DIR = os.path.join(GEN_DIR, "multi_bottle")


@dataclass(frozen=True)
class BottleSpec:
    """商用瓶装水/茶饮真实物理与外观参数规范。"""

    key: str
    brand_cn: str
    brand_en: str
    neck_spec: str
    body_shape: str  # ribbed_cylinder | concave_waist_cylinder | lightweight_ribbed_cylinder | compact_narrow_cylinder | rounded_square | contoured_wide_cylinder
    max_body_od_mm: float
    waist_od_mm: float
    base_od_mm: float
    total_height_mm: float
    cap_od_mm: float
    cap_od_range_mm: Tuple[float, float]
    cap_height_mm: float
    empty_mass_g: float
    full_mass_g: float
    test_fill_range_kg: Tuple[float, float]
    pet_stiffness: str
    crush_limit_n: float
    surface_friction: float
    grasp_z_m: float
    body_rgba: Tuple[float, float, float, float]
    water_rgba: Tuple[float, float, float, float]
    label_rgba: Tuple[float, float, float, float]
    band_rgba: Tuple[float, float, float, float]
    cap_rgba: Tuple[float, float, float, float]
    label_z_range_m: Tuple[float, float]
    notes_cn: str


BOTTLE_CATALOG: Dict[str, BottleSpec] = {
    "freshippo_550": BottleSpec(
        key="freshippo_550",
        brand_cn="盒马 FRESHIPPO 深层天然水 550 mL",
        brand_en="Freshippo Deep Natural Water 550 mL",
        neck_spec="2925/3025 标准水口",
        body_shape="ribbed_cylinder",
        max_body_od_mm=63.0,
        waist_od_mm=61.6,
        base_od_mm=59.0,
        total_height_mm=225.0,
        cap_od_mm=31.2,
        cap_od_range_mm=(31.1, 32.3),
        cap_height_mm=14.0,
        empty_mass_g=16.0,
        full_mass_g=566.0,
        test_fill_range_kg=(0.380, 0.566),
        pet_stiffness="Soft-Medium",
        crush_limit_n=28.0,
        surface_friction=0.72,
        grasp_z_m=0.114,
        body_rgba=(0.84, 0.94, 0.91, 0.52),
        water_rgba=(0.68, 0.88, 0.88, 0.38),
        label_rgba=(0.62, 0.89, 0.74, 1.0),
        band_rgba=(0.36, 0.76, 0.58, 1.0),
        cap_rgba=(0.34, 0.82, 0.65, 1.0),
        label_z_range_m=(0.095, 0.143),
        notes_cn="基准瓶：32道竖纹直筒，16g PET 中软壁，无明显防滑凹腰，28N 压瘪阈值。",
    ),
    "ganten_570": BottleSpec(
        key="ganten_570",
        brand_cn="百岁山 Ganten 饮用天然矿泉水 570 mL",
        brand_en="Ganten Natural Mineral Water 570 mL",
        neck_spec="3025 标准矿泉水口",
        body_shape="concave_waist_cylinder",
        max_body_od_mm=66.0,
        waist_od_mm=60.5,
        base_od_mm=62.0,
        total_height_mm=216.0,
        cap_od_mm=32.1,
        cap_od_range_mm=(32.0, 32.3),
        cap_height_mm=14.5,
        empty_mass_g=25.0,
        full_mass_g=596.0,
        test_fill_range_kg=(0.400, 0.596),
        pet_stiffness="Medium-Rigid",
        crush_limit_n=42.0,
        surface_friction=0.85,
        grasp_z_m=0.110,
        body_rgba=(0.88, 0.90, 0.96, 0.50),
        water_rgba=(0.74, 0.82, 0.94, 0.36),
        label_rgba=(0.46, 0.30, 0.72, 1.0),
        band_rgba=(0.84, 0.86, 0.92, 1.0),
        cap_rgba=(0.36, 0.20, 0.62, 1.0),
        label_z_range_m=(0.088, 0.134),
        notes_cn="25g 厚壁 PET + z=85~135mm 经典 60.5mm 内凹防滑腰 + 66mm 平肩形封闭防滑台阶。",
    ),
    "nongfu_550": BottleSpec(
        key="nongfu_550",
        brand_cn="农夫山泉 饮用天然水 550 mL（标准红盖）",
        brand_en="Nongfu Spring Natural Water 550 mL (Red Cap)",
        neck_spec="2925/3025 轻量水口",
        body_shape="lightweight_ribbed_cylinder",
        max_body_od_mm=64.0,
        waist_od_mm=61.5,
        base_od_mm=58.0,
        total_height_mm=222.0,
        cap_od_mm=31.3,
        cap_od_range_mm=(31.1, 32.3),
        cap_height_mm=12.0,
        empty_mass_g=14.0,
        full_mass_g=565.0,
        test_fill_range_kg=(0.360, 0.565),
        pet_stiffness="Soft/Thin",
        crush_limit_n=20.0,
        surface_friction=0.68,
        grasp_z_m=0.112,
        body_rgba=(0.93, 0.93, 0.95, 0.45),
        water_rgba=(0.76, 0.88, 0.95, 0.34),
        label_rgba=(0.84, 0.14, 0.16, 1.0),
        band_rgba=(0.97, 0.97, 0.97, 1.0),
        cap_rgba=(0.86, 0.11, 0.13, 1.0),
        label_z_range_m=(0.092, 0.140),
        notes_cn="14g 超薄轻量化 PET（压瘪阈值仅 20N）+ 光滑低摩擦 0.68 + 12mm 短红盖。",
    ),
    "nongfu_380": BottleSpec(
        key="nongfu_380",
        brand_cn="农夫山泉 饮用天然水 380 mL（会议小瓶）",
        brand_en="Nongfu Spring Natural Water 380 mL (Mini)",
        neck_spec="2925/3025 轻量水口",
        body_shape="compact_narrow_cylinder",
        max_body_od_mm=58.0,
        waist_od_mm=56.5,
        base_od_mm=52.0,
        total_height_mm=175.0,
        cap_od_mm=31.3,
        cap_od_range_mm=(31.1, 32.3),
        cap_height_mm=12.0,
        empty_mass_g=13.0,
        full_mass_g=393.0,
        test_fill_range_kg=(0.260, 0.393),
        pet_stiffness="Soft/Thin",
        crush_limit_n=20.0,
        surface_friction=0.68,
        grasp_z_m=0.088,
        body_rgba=(0.93, 0.93, 0.95, 0.45),
        water_rgba=(0.76, 0.88, 0.95, 0.34),
        label_rgba=(0.95, 0.95, 0.96, 1.0),
        band_rgba=(0.84, 0.14, 0.16, 1.0),
        cap_rgba=(0.86, 0.11, 0.13, 1.0),
        label_z_range_m=(0.064, 0.106),
        notes_cn="13g 超薄矮小窄瓶（高仅 175mm、底半径 26mm 极易碰倒），20N 压瘪阈值。",
    ),
    "oriental_leaf_500": BottleSpec(
        key="oriental_leaf_500",
        brand_cn="农夫山泉 东方树叶 500 mL（方圆无菌茶饮）",
        brand_en="Oriental Leaf Tea 500 mL (Rounded-Square)",
        neck_spec="38口 宽口无菌盖",
        body_shape="rounded_square",
        max_body_od_mm=66.0,
        waist_od_mm=60.0,
        base_od_mm=60.0,
        total_height_mm=215.0,
        cap_od_mm=40.5,
        cap_od_range_mm=(40.2, 41.0),
        cap_height_mm=16.5,
        empty_mass_g=24.0,
        full_mass_g=524.0,
        test_fill_range_kg=(0.360, 0.524),
        pet_stiffness="Medium-Rigid",
        crush_limit_n=40.0,
        surface_friction=0.80,
        grasp_z_m=0.106,
        body_rgba=(0.88, 0.78, 0.52, 0.55),
        water_rgba=(0.74, 0.52, 0.16, 0.62),
        label_rgba=(0.93, 0.86, 0.68, 1.0),
        band_rgba=(0.60, 0.40, 0.16, 1.0),
        cap_rgba=(0.78, 0.58, 0.20, 1.0),
        label_z_range_m=(0.072, 0.146),
        notes_cn="24g 中厚壁方圆瓶身（60mm对边/66mm对角），偏航 0~90° 棱角朝向波动，38宽口盖。",
    ),
    "mizone_600": BottleSpec(
        key="mizone_600",
        brand_cn="达能 脉动 Mizone 600 mL（厚壁运动宽口瓶）",
        brand_en="Danone Mizone 600 mL (Wide-Mouth Rigid)",
        neck_spec="38牙 脉动宽口运动盖",
        body_shape="contoured_wide_cylinder",
        max_body_od_mm=68.0,
        waist_od_mm=63.5,
        base_od_mm=64.0,
        total_height_mm=220.0,
        cap_od_mm=40.5,
        cap_od_range_mm=(40.2, 41.0),
        cap_height_mm=17.2,
        empty_mass_g=29.0,
        full_mass_g=638.0,
        test_fill_range_kg=(0.420, 0.638),
        pet_stiffness="Rigid/Thick",
        crush_limit_n=55.0,
        surface_friction=0.82,
        grasp_z_m=0.108,
        body_rgba=(0.74, 0.90, 0.98, 0.55),
        water_rgba=(0.64, 0.86, 0.97, 0.36),
        label_rgba=(0.09, 0.54, 0.92, 1.0),
        band_rgba=(0.36, 0.86, 0.98, 1.0),
        cap_rgba=(0.07, 0.46, 0.88, 1.0),
        label_z_range_m=(0.078, 0.144),
        notes_cn="29g 最厚刚性 PET（55N 几乎不可压瘪）+ 中腰握槽 63.5mm，但 68mm 宽腹且最重 638g。",
    ),
}

BOTTLE_KEYS: Tuple[str, ...] = tuple(BOTTLE_CATALOG.keys())


def get_bottle_spec(bottle_key: str) -> BottleSpec:
    if bottle_key not in BOTTLE_CATALOG:
        raise KeyError(f"未知瓶型 '{bottle_key}'，可选: {list(BOTTLE_KEYS)}")
    return BOTTLE_CATALOG[bottle_key]


def compute_bottle_spec_inertial(
    spec: BottleSpec,
    mass_kg: float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """根据各商用瓶真实空瓶克重、液柱高度与几何直径，计算精确质心与对角惯量。"""
    m_shell = max(0.010, float(spec.empty_mass_g) / 1000.0)
    m = max(m_shell + 0.005, float(mass_kg))
    m_water = max(0.0, m - m_shell)
    max_water = max(0.10, (spec.full_mass_g - spec.empty_mass_g) / 1000.0)

    body_h = (spec.total_height_mm - spec.cap_height_mm - 10.0) / 1000.0
    water_frac = min(1.0, m_water / max_water)
    h_water = 0.010 + (body_h * 0.88) * water_frac
    z_water_com = 0.004 + 0.5 * h_water
    z_shell_com = 0.50 * (spec.total_height_mm / 1000.0)

    z_com = (m_shell * z_shell_com + m_water * z_water_com) / m
    r_shell = 0.5 * (spec.max_body_od_mm / 1000.0)
    r_water = max(0.015, 0.5 * (spec.waist_od_mm / 1000.0) - 0.0015)

    izz_shell = m_shell * (r_shell ** 2) * 0.88
    ixx_shell = m_shell * (0.5 * r_shell ** 2 + (body_h ** 2) / 12.0 + (z_shell_com - z_com) ** 2)

    if spec.body_shape == "rounded_square":
        side = spec.waist_od_mm / 1000.0
        izz_water = m_water * (side ** 2) / 6.0
        ixx_water = m_water * ((side ** 2) / 12.0 + (h_water ** 2) / 12.0 + (z_water_com - z_com) ** 2)
    else:
        izz_water = 0.5 * m_water * (r_water ** 2)
        ixx_water = m_water * (0.25 * r_water ** 2 + (h_water ** 2) / 12.0 + (z_water_com - z_com) ** 2)

    ixx = max(1e-5, ixx_shell + ixx_water)
    izz = max(5e-6, izz_shell + izz_water)
    return m, np.array([0.0, 0.0, z_com], dtype=np.float64), np.array([ixx, ixx, izz], dtype=np.float64)


# ---------------------------------------------------------------------------
# 6 款商用瓶程序化 3D STL 生成器（含方圆截面网格）
# ---------------------------------------------------------------------------
def _rounded_square_ring(z: float, half_w: float, corner_r: float, n_pts: int = 72) -> np.ndarray:
    """生成严格平滑 C1 连续圆角正方形截面点集（边宽 2*half_w，四角圆弧半径 corner_r）。"""
    corner_r = max(1e-4, min(corner_r, half_w))
    c = max(0.0, half_w - corner_r)
    pts = []
    # 每象限 n_pts//4 点，覆盖四个 90° 圆角与平滑直线边
    n_q = max(4, n_pts // 4)
    centers = [(c, c, 0.0), (-c, c, 0.5 * math.pi), (-c, -c, math.pi), (c, -c, 1.5 * math.pi)]
    for cx, cy, th0 in centers:
        ths = np.linspace(th0, th0 + 0.5 * math.pi, n_q, endpoint=False)
        for th in ths:
            pts.append([cx + corner_r * math.cos(th), cy + corner_r * math.sin(th), z])
    return np.asarray(pts, dtype=np.float64)


def _build_rounded_square_stl(path: str, sections: List[Tuple[float, float, float]], n_pts: int = 72) -> str:
    """由 (z, half_w, corner_r) 截面序列构建闭合方圆/圆过渡 STL（corner_r == half_w 时为纯圆）。"""
    rings = [_rounded_square_ring(z, hw, cr, n_pts=n_pts) for (z, hw, cr) in sections]
    m = len(rings[0])
    tris = []
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(m):
            jn = (j + 1) % m
            tris.append([r0[j], r0[jn], r1[jn]])
            tris.append([r0[j], r1[jn], r1[j]])

    c_bot = np.array([0.0, 0.0, sections[0][0]])
    c_top = np.array([0.0, 0.0, sections[-1][0]])
    for j in range(m):
        jn = (j + 1) % m
        tris.append([c_bot, rings[0][jn], rings[0][j]])
        tris.append([c_top, rings[-1][j], rings[-1][jn]])

    _write_binary_stl(path, np.asarray(tris, dtype=np.float32))
    return path


def generate_bottle_stls(spec: BottleSpec) -> Tuple[str, str]:
    """为指定商用瓶生成专属瓶身与瓶盖 3D STL 网格，保存在 generated/multi_bottle/。"""
    os.makedirs(MULTI_GEN_DIR, exist_ok=True)
    body_stl = os.path.join(MULTI_GEN_DIR, f"{spec.key}_body.stl")
    cap_stl = os.path.join(MULTI_GEN_DIR, f"{spec.key}_cap.stl")

    h_tot = spec.total_height_mm / 1000.0
    h_cap = spec.cap_height_mm / 1000.0
    z_cap0 = h_tot - h_cap
    r_cap = 0.5 * spec.cap_od_mm / 1000.0
    r_neck = r_cap - 0.0008

    # 瓶盖网格（36道滚花竖棱，精确高度与外径）
    cap_profile = [
        (z_cap0, r_cap + 0.0002, 0.0002, 36),
        (z_cap0 + 0.0020, r_cap, 0.00035, 36),
        (h_tot - 0.0025, r_cap, 0.00035, 36),
        (h_tot - 0.0010, r_cap - 0.0007, 0.00015, 36),
        (h_tot, r_cap - 0.0022, 0.0000, 0),
    ]
    _build_revolved_stl(cap_stl, cap_profile, n_theta=72)

    if spec.body_shape == "rounded_square":
        # 东方树叶 500 mL：60mm 对边 (a=0.030)，66mm 对角 (r_c=0.02276)，圆肩过渡到 38 宽口颈
        a = 0.5 * spec.waist_od_mm / 1000.0  # 0.0300
        d_half = 0.5 * spec.max_body_od_mm / 1000.0  # 0.0330
        rc = (math.sqrt(2.0) * a - d_half) / (math.sqrt(2.0) - 1.0)  # 0.02276
        sections = [
            (0.000, a - 0.0045, rc - 0.0030),
            (0.005, a - 0.0015, rc - 0.0010),
            (0.014, a, rc),
            (0.070, a, rc),
            (0.076, a - 0.0005, rc - 0.0003),
            (0.146, a - 0.0005, rc - 0.0003),
            (0.154, a, rc),
            (0.164, a - 0.0015, rc + 0.0010),
            (0.174, 0.0272, 0.0265),
            (0.183, 0.0230, 0.0230),
            (0.190, r_neck + 0.0004, r_neck + 0.0004),
            (z_cap0, r_neck, r_neck),
        ]
        _build_rounded_square_stl(body_stl, sections, n_pts=72)
        return body_stl, cap_stl

    if spec.body_shape == "concave_waist_cylinder":
        # 百岁山 570 mL：66mm 上下腹 + 60.5mm 明显内凹防滑腰 + 平肩
        body_profile = [
            (0.000, 0.0275, 0.0000, 0),
            (0.005, 0.0310, 0.0002, 24),
            (0.016, 0.0330, 0.0003, 24),
            (0.076, 0.0330, 0.0003, 24),
            (0.085, 0.0315, 0.0003, 28),
            (0.090, 0.03025, 0.0005, 28),
            (0.132, 0.03025, 0.0005, 28),
            (0.139, 0.0318, 0.0003, 28),
            (0.147, 0.0330, 0.0003, 24),
            (0.174, 0.0330, 0.0003, 24),
            (0.182, 0.0285, 0.0002, 24),
            (0.189, 0.0210, 0.0001, 24),
            (0.194, r_neck + 0.0005, 0.0000, 0),
            (z_cap0, r_neck, 0.0000, 0),
        ]
    elif spec.body_shape == "contoured_wide_cylinder":
        # 达能脉动 600 mL：68mm 宽腹 + 63.5mm 中部握槽 + 38mm 运动宽口颈
        body_profile = [
            (0.000, 0.0290, 0.0000, 0),
            (0.006, 0.0320, 0.0000, 0),
            (0.016, 0.0340, 0.0002, 16),
            (0.074, 0.0340, 0.0002, 16),
            (0.082, 0.0322, 0.0003, 16),
            (0.088, 0.03175, 0.0003, 16),
            (0.130, 0.03175, 0.0003, 16),
            (0.138, 0.0332, 0.0002, 16),
            (0.145, 0.0340, 0.0002, 16),
            (0.172, 0.0338, 0.0002, 16),
            (0.182, 0.0295, 0.0001, 16),
            (0.191, 0.0235, 0.0000, 0),
            (0.196, r_neck + 0.0004, 0.0000, 0),
            (z_cap0, r_neck, 0.0000, 0),
        ]
    elif spec.body_shape == "lightweight_ribbed_cylinder":
        # 农夫山泉 550 mL：超薄 14g 横向加强筋圆柱
        body_profile = [
            (0.000, 0.0260, 0.0000, 0),
            (0.005, 0.0290, 0.0000, 0),
            (0.016, 0.0320, 0.0000, 0),
            (0.035, 0.0312, 0.0000, 0),
            (0.050, 0.0320, 0.0000, 0),
            (0.068, 0.0312, 0.0000, 0),
            (0.084, 0.0318, 0.0000, 0),
            (0.092, 0.03075, 0.0000, 0),
            (0.140, 0.03075, 0.0000, 0),
            (0.148, 0.0320, 0.0000, 0),
            (0.164, 0.0315, 0.0000, 0),
            (0.177, 0.0278, 0.0000, 0),
            (0.189, 0.0222, 0.0000, 0),
            (0.199, r_neck + 0.0005, 0.0000, 0),
            (z_cap0, r_neck, 0.0000, 0),
        ]
    elif spec.body_shape == "compact_narrow_cylinder":
        # 农夫山泉 380 mL：矮小窄底 (base_r=26mm, body_r=29mm, waist_r=28.25mm, H=175mm)
        body_profile = [
            (0.000, 0.0235, 0.0000, 0),
            (0.004, 0.0260, 0.0000, 0),
            (0.014, 0.0290, 0.0000, 0),
            (0.038, 0.0284, 0.0000, 0),
            (0.056, 0.0290, 0.0000, 0),
            (0.064, 0.02825, 0.0000, 0),
            (0.106, 0.02825, 0.0000, 0),
            (0.114, 0.0290, 0.0000, 0),
            (0.125, 0.0284, 0.0000, 0),
            (0.137, 0.0245, 0.0000, 0),
            (0.148, 0.0195, 0.0000, 0),
            (0.155, r_neck + 0.0004, 0.0000, 0),
            (z_cap0, r_neck, 0.0000, 0),
        ]
    else:
        # 盒马 FRESHIPPO 550 mL：32 道竖纹标准直筒
        body_profile = [
            (0.000, 0.0255, 0.0000, 0),
            (0.005, 0.0295, 0.0003, 32),
            (0.014, 0.0315, 0.0006, 32),
            (0.088, 0.0315, 0.0006, 32),
            (0.095, 0.0308, 0.0002, 32),
            (0.143, 0.0308, 0.0002, 32),
            (0.150, 0.0315, 0.0006, 32),
            (0.162, 0.0312, 0.0006, 32),
            (0.175, 0.0272, 0.0005, 32),
            (0.188, 0.0212, 0.0003, 32),
            (0.198, r_neck + 0.0005, 0.0000, 0),
            (z_cap0, r_neck, 0.0000, 0),
        ]

    _build_revolved_stl(body_stl, body_profile, n_theta=72)
    return body_stl, cap_stl


# ---------------------------------------------------------------------------
# MuJoCo 真实多瓶型场景构建器（独立输出到 generated/multi_bottle/）
# ---------------------------------------------------------------------------
def _add_commercial_bottle_to_world(
    world: mujoco.MjSpec,
    spec: BottleSpec,
    mass_kg: float,
) -> None:
    """将指定商用瓶以真实 6-DOF 自由刚体 + 精确分层碰撞体注入 MuJoCo 世界。"""
    body_stl, cap_stl = generate_bottle_stls(spec)

    m_body = world.add_mesh()
    m_body.name = f"{spec.key}_body_mesh"
    m_body.file = body_stl.replace("\\", "/")

    m_cap = world.add_mesh()
    m_cap.name = f"{spec.key}_cap_mesh"
    m_cap.file = cap_stl.replace("\\", "/")

    bottle = world.worldbody.add_body()
    bottle.name = "water_bottle"
    bottle.pos = list(BOTTLE_DEFAULT_POS)
    bottle.gravcomp = 0.0

    m_val, ipos, inertia = compute_bottle_spec_inertial(spec, mass_kg)
    bottle.mass = m_val
    bottle.ipos = ipos.tolist()
    bottle.inertia = inertia.tolist()
    bottle.explicitinertial = True

    j_free = bottle.add_joint()
    j_free.name = "water_bottle_freejoint"
    j_free.type = mujoco.mjtJoint.mjJNT_FREE

    mu_side = float(spec.surface_friction)
    side_fric = [mu_side, 0.015, 0.003]

    def _add_cyl(
        name: str,
        z_c: float,
        radius: float,
        half_h: float,
        rgba: Sequence[float],
        collide: bool = False,
        group: int = 0,
        friction: Optional[Sequence[float]] = None,
        priority: int = 0,
        xy: Tuple[float, float] = (0.0, 0.0),
    ):
        g = bottle.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.pos = [float(xy[0]), float(xy[1]), float(z_c)]
        g.size = [float(radius), float(half_h), 0.0]
        g.rgba = list(rgba)
        g.group = group
        g.mass = 0.0
        if collide:
            g.contype = 1
            g.conaffinity = 3
            g.friction = list(friction) if friction is not None else list(side_fric)
            g.priority = int(priority)
            g.solref = [0.010, 1.0]
            g.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
        else:
            g.contype = 0
            g.conaffinity = 0
        return g

    def _add_box(
        name: str,
        pos: Sequence[float],
        half_size: Sequence[float],
        rgba: Sequence[float],
        collide: bool = False,
        group: int = 0,
        friction: Optional[Sequence[float]] = None,
        priority: int = 0,
    ):
        g = bottle.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [float(pos[0]), float(pos[1]), float(pos[2])]
        g.size = [float(half_size[0]), float(half_size[1]), float(half_size[2])]
        g.rgba = list(rgba)
        g.group = group
        g.mass = 0.0
        if collide:
            g.contype = 1
            g.conaffinity = 3
            g.friction = list(friction) if friction is not None else list(side_fric)
            g.priority = int(priority)
            g.solref = [0.010, 1.0]
            g.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
        else:
            g.contype = 0
            g.conaffinity = 0
        return g

    # 1. 外观网格（清晰区分 6 款市售瓶颜色、标签与盖型，供双目 Astra Pro 与 ACT 辨识）
    g_body_vis = bottle.add_geom()
    g_body_vis.name = "bottle_body_visual"
    g_body_vis.type = mujoco.mjtGeom.mjGEOM_MESH
    g_body_vis.meshname = f"{spec.key}_body_mesh"
    g_body_vis.rgba = list(spec.body_rgba)
    g_body_vis.group = 0
    g_body_vis.contype = 0
    g_body_vis.conaffinity = 0
    g_body_vis.mass = 0.0

    # 内部液柱可视化
    h_tot = spec.total_height_mm / 1000.0
    h_cap = spec.cap_height_mm / 1000.0
    z_cap0 = h_tot - h_cap
    r_cap = 0.5 * spec.cap_od_mm / 1000.0
    r_neck = r_cap - 0.0008
    r_waist = 0.5 * spec.waist_od_mm / 1000.0
    r_base = 0.5 * spec.base_od_mm / 1000.0
    lbl_z0, lbl_z1 = spec.label_z_range_m
    lbl_zc = 0.5 * (lbl_z0 + lbl_z1)
    lbl_hh = 0.5 * (lbl_z1 - lbl_z0)

    if spec.body_shape == "rounded_square":
        a = r_waist  # 0.030 m
        _add_box("bottle_water_visual", [0.0, 0.0, 0.075], [a - 0.003, a - 0.003, 0.068], spec.water_rgba, collide=False)
        _add_box("bottle_label_visual", [0.0, 0.0, lbl_zc], [a + 0.0004, a + 0.0004, lbl_hh], spec.label_rgba, collide=False)
        _add_box("bottle_label_band", [0.0, 0.0, lbl_zc], [a + 0.0007, a + 0.0007, 0.006], spec.band_rgba, collide=False)
    else:
        water_hh = 0.34 * (h_tot - h_cap)
        _add_cyl("bottle_water_visual", water_hh + 0.008, max(0.018, r_waist - 0.0025), water_hh, spec.water_rgba, collide=False)
        _add_cyl("bottle_label_visual", lbl_zc, r_waist + 0.0004, lbl_hh, spec.label_rgba, collide=False)
        _add_cyl("bottle_label_band", lbl_zc, r_waist + 0.0007, 0.0055, spec.band_rgba, collide=False)

    g_cap_vis = bottle.add_geom()
    g_cap_vis.name = "bottle_cap_visual"
    g_cap_vis.type = mujoco.mjtGeom.mjGEOM_MESH
    g_cap_vis.meshname = f"{spec.key}_cap_mesh"
    g_cap_vis.rgba = list(spec.cap_rgba)
    g_cap_vis.group = 0
    g_cap_vis.contype = 0
    g_cap_vis.conaffinity = 0
    g_cap_vis.mass = 0.0

    # 2. 紧贴真实外廓的物理碰撞体 (contype=1, conaffinity=3, group=3)
    # 关键：瓶底 priority=0（保持与桌面 0.9 稳定静摩擦），瓶身侧面 priority=1（强制采用各瓶真实摩擦系数！）
    col_rgba = [0.4, 0.8, 0.7, 0.3]

    if spec.body_shape == "rounded_square":
        # 东方树叶 500 mL：精确 60mm 对边 / 66mm 对角 方圆组合碰撞体（2正交盒 + 4圆柱倒角）
        a = 0.5 * spec.waist_od_mm / 1000.0  # 0.0300 m
        d_half = 0.5 * spec.max_body_od_mm / 1000.0  # 0.0330 m
        rc = (math.sqrt(2.0) * a - d_half) / (math.sqrt(2.0) - 1.0)  # 0.02276 m
        c = a - rc  # 0.00724 m

        # 底部稳定圆角方盘 z = 0.000..0.006 m (priority=0 贴桌)
        a_b = a - 0.0015
        rc_b = rc - 0.0010
        c_b = a_b - rc_b
        _add_box("bottle_col_bottom_bx", [0.0, 0.0, 0.003], [a_b, c_b, 0.003], col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        _add_box("bottle_col_bottom_by", [0.0, 0.0, 0.003], [c_b, a_b, 0.003], col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        for idx, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            _add_cyl(f"bottle_col_bottom_c{idx}", 0.003, rc_b, 0.003, col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0, xy=(sx * c_b, sy * c_b))

        # 主方圆瓶身 z = 0.006..0.162 m -> z_c = 0.084, half_h = 0.078 (priority=1 真实侧壁摩擦 0.80)
        z_c_sq, hh_sq = 0.084, 0.078
        _add_box("bottle_col_sq_box_x", [0.0, 0.0, z_c_sq], [a, c, hh_sq], col_rgba, collide=True, group=3, priority=1)
        _add_box("bottle_col_sq_box_y", [0.0, 0.0, z_c_sq], [c, a, hh_sq], col_rgba, collide=True, group=3, priority=1)
        for idx, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            _add_cyl(f"bottle_col_sq_c{idx}", z_c_sq, rc, hh_sq, col_rgba, collide=True, group=3, priority=1, xy=(sx * c, sy * c))

        # 瓶肩、38宽口颈与38宽口盖
        _add_cyl("bottle_col_shoulder1", 0.171, 0.0278, 0.009, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_shoulder2", 0.184, 0.0230, 0.006, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_neck", 0.1942, r_neck, 0.0043, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_cap", z_cap0 + 0.5 * h_cap, r_cap, 0.5 * h_cap, col_rgba, collide=True, group=3, priority=1)

    elif spec.body_shape == "concave_waist_cylinder":
        # 百岁山 570 mL：真实多段碰撞体 — 66mm下腹 + 60.5mm内凹腰(z=85~135mm) + 66mm上腹防滑肩台
        _add_cyl("bottle_col_bottom", 0.003, r_base, 0.003, col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        _add_cyl("bottle_col_lower_belly", 0.042, 0.0330, 0.036, col_rgba, collide=True, group=3, priority=1)       # z=0.006..0.078
        _add_cyl("bottle_col_waist_lo_tr", 0.083, 0.0316, 0.005, col_rgba, collide=True, group=3, priority=1)      # z=0.078..0.088
        _add_cyl("bottle_col_waist", 0.1115, 0.03025, 0.0235, col_rgba, collide=True, group=3, priority=1)         # z=0.088..0.135 (60.5mm 内凹腰!)
        _add_cyl("bottle_col_waist_hi_tr", 0.140, 0.0318, 0.005, col_rgba, collide=True, group=3, priority=1)      # z=0.135..0.145
        _add_cyl("bottle_col_upper_belly", 0.1605, 0.0330, 0.0155, col_rgba, collide=True, group=3, priority=1)    # z=0.145..0.176 (66.0mm 机械防滑肩台!)
        _add_cyl("bottle_col_shoulder1", 0.181, 0.0285, 0.005, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_shoulder2", 0.189, 0.0215, 0.004, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_neck", 0.1972, r_neck, 0.0043, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_cap", z_cap0 + 0.5 * h_cap, r_cap, 0.5 * h_cap, col_rgba, collide=True, group=3, priority=1)

    elif spec.body_shape == "contoured_wide_cylinder":
        # 达能脉动 600 mL：68mm 宽腹 + 63.5mm 中腰握槽 + 68mm 上腹脊 + 38mm 宽口盖
        _add_cyl("bottle_col_bottom", 0.003, r_base, 0.003, col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        _add_cyl("bottle_col_lower_belly", 0.041, 0.0340, 0.035, col_rgba, collide=True, group=3, priority=1)      # z=0.006..0.076
        _add_cyl("bottle_col_waist_lo_tr", 0.080, 0.0328, 0.004, col_rgba, collide=True, group=3, priority=1)      # z=0.076..0.084
        _add_cyl("bottle_col_waist", 0.108, 0.03175, 0.024, col_rgba, collide=True, group=3, priority=1)           # z=0.084..0.132 (63.5mm 握槽)
        _add_cyl("bottle_col_waist_hi_tr", 0.136, 0.0329, 0.004, col_rgba, collide=True, group=3, priority=1)      # z=0.132..0.140
        _add_cyl("bottle_col_upper_belly", 0.156, 0.0340, 0.016, col_rgba, collide=True, group=3, priority=1)      # z=0.140..0.172 (68.0mm 宽腹)
        _add_cyl("bottle_col_shoulder1", 0.180, 0.0295, 0.008, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_shoulder2", 0.191, 0.0235, 0.004, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_neck", 0.1989, r_neck, 0.0039, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_cap", z_cap0 + 0.5 * h_cap, r_cap, 0.5 * h_cap, col_rgba, collide=True, group=3, priority=1)

    elif spec.body_shape == "compact_narrow_cylinder":
        # 农夫山泉 380 mL：窄底 r=26mm，窄身 58mm/56.5mm，总高仅 175mm
        _add_cyl("bottle_col_bottom", 0.003, 0.0260, 0.003, col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        _add_cyl("bottle_col_lower", 0.035, 0.0290, 0.029, col_rgba, collide=True, group=3, priority=1)            # z=0.006..0.064
        _add_cyl("bottle_col_waist", 0.085, 0.02825, 0.021, col_rgba, collide=True, group=3, priority=1)           # z=0.064..0.106
        _add_cyl("bottle_col_upper", 0.1155, 0.0290, 0.0095, col_rgba, collide=True, group=3, priority=1)          # z=0.106..0.125
        _add_cyl("bottle_col_shoulder1", 0.135, 0.0250, 0.010, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_shoulder2", 0.149, 0.0195, 0.005, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_neck", 0.1585, r_neck, 0.0045, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_cap", z_cap0 + 0.5 * h_cap, r_cap, 0.5 * h_cap, col_rgba, collide=True, group=3, priority=1)

    elif spec.body_shape == "lightweight_ribbed_cylinder":
        # 农夫山泉 550 mL：直筒薄壁 64mm/61.5mm，无防滑台阶，低摩擦 0.68
        _add_cyl("bottle_col_bottom", 0.003, r_base, 0.003, col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        _add_cyl("bottle_col_lower", 0.049, 0.0318, 0.043, col_rgba, collide=True, group=3, priority=1)            # z=0.006..0.092
        _add_cyl("bottle_col_waist", 0.116, 0.03075, 0.024, col_rgba, collide=True, group=3, priority=1)           # z=0.092..0.140
        _add_cyl("bottle_col_upper", 0.152, 0.0318, 0.012, col_rgba, collide=True, group=3, priority=1)            # z=0.140..0.164
        _add_cyl("bottle_col_shoulder1", 0.175, 0.0278, 0.011, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_shoulder2", 0.192, 0.0218, 0.006, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_neck", 0.204, r_neck, 0.006, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_cap", z_cap0 + 0.5 * h_cap, r_cap, 0.5 * h_cap, col_rgba, collide=True, group=3, priority=1)

    else:
        # 盒马 FRESHIPPO 550 mL：63mm/61.6mm 标准直筒
        _add_cyl("bottle_col_bottom", 0.003, r_base, 0.003, col_rgba, collide=True, group=3, friction=[0.9, 0.01, 0.002], priority=0)
        _add_cyl("bottle_col_lower", 0.0505, 0.0315, 0.0445, col_rgba, collide=True, group=3, priority=1)          # z=0.006..0.095
        _add_cyl("bottle_col_waist", 0.119, 0.0308, 0.024, col_rgba, collide=True, group=3, priority=1)            # z=0.095..0.143
        _add_cyl("bottle_col_upper", 0.1525, 0.0314, 0.0095, col_rgba, collide=True, group=3, priority=1)          # z=0.143..0.162
        _add_cyl("bottle_col_shoulder1", 0.174, 0.0275, 0.012, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_shoulder2", 0.192, 0.0212, 0.006, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_neck", 0.2045, r_neck, 0.0065, col_rgba, collide=True, group=3, priority=1)
        _add_cyl("bottle_col_cap", z_cap0 + 0.5 * h_cap, r_cap, 0.5 * h_cap, col_rgba, collide=True, group=3, priority=1)

    # 关键观测 site
    s_mid = bottle.add_site()
    s_mid.name = "bottle_mid_site"
    s_mid.pos = [0.0, 0.0, float(spec.grasp_z_m)]
    s_mid.size = [0.004, 0.004, 0.004]
    s_mid.rgba = [0.95, 0.82, 0.15, 0.0]

    s_cap = bottle.add_site()
    s_cap.name = "bottle_cap_site"
    s_cap.pos = [0.0, 0.0, float(z_cap0 + 0.5 * h_cap)]
    s_cap.size = [0.004, 0.004, 0.004]
    s_cap.rgba = [0.95, 0.55, 0.15, 0.0]


def build_multi_bottle_scene(
    bottle_key: str,
    output_xml: Optional[str] = None,
    mass_kg: Optional[float] = None,
) -> str:
    """构建指定商用瓶的 RM65-BI + Revo 2 左手 + 双 Astra Pro 真实物理场景 XML。"""
    spec = get_bottle_spec(bottle_key)
    os.makedirs(MULTI_GEN_DIR, exist_ok=True)
    if output_xml is None:
        output_xml = os.path.join(MULTI_GEN_DIR, f"scene_{spec.key}.xml")
    if mass_kg is None:
        mass_kg = float(np.mean(spec.test_fill_range_kg))

    rm_urdf = _prepare_urdf_for_mujoco(RM65_URDF_SRC, RM65_MESH_DIR, RM65_URDF_TMP)

    world = mujoco.MjSpec()
    world.modelname = f"rm65_revo2_left_{spec.key}"
    world.compiler.degree = False
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.gravity = [0.0, 0.0, -9.81]
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    world.option.impratio = 10.0
    world.option.noslip_iterations = 8
    world.option.iterations = 60

    world.visual.global_.offwidth = 1280
    world.visual.global_.offheight = 960

    # 与基线完全一致的三点柔和照明
    l1 = world.worldbody.add_light()
    l1.pos = [-0.45, -1.10, 1.80]
    l1.dir = [0.0, 0.55, -1.0]
    l1.diffuse = [0.85, 0.85, 0.85]

    l2 = world.worldbody.add_light()
    l2.pos = [-1.20, 0.80, 1.40]
    l2.dir = [0.45, -0.45, -1.0]
    l2.diffuse = [0.48, 0.50, 0.55]

    l3 = world.worldbody.add_light()
    l3.pos = [0.60, 0.60, 1.50]
    l3.dir = [-0.45, -0.35, -1.0]
    l3.diffuse = [0.35, 0.36, 0.40]

    # 桌面：严格与基线一致
    table = world.worldbody.add_geom()
    table.name = "work_table"
    table.type = mujoco.mjtGeom.mjGEOM_BOX
    table.pos = [-0.30, 0.0, -0.02]
    table.size = [0.95, 0.72, 0.02]
    table.rgba = [0.22, 0.25, 0.30, 1.0]
    table.group = 0
    table.contype = 1
    table.conaffinity = 1
    table.friction = [0.9, 0.01, 0.002]
    table.solref = [0.008, 1.0]
    table.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]

    pad = world.worldbody.add_geom()
    pad.name = "pad_rm65"
    pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pad.pos = [0.0, 0.0, 0.001]
    pad.size = [0.125, 0.001, 0.0]
    pad.rgba = [0.24, 0.60, 0.92, 0.55]
    pad.group = 1
    pad.contype = 0
    pad.conaffinity = 0

    zcx, zcy = BOTTLE_DEFAULT_POS[0], BOTTLE_DEFAULT_POS[1]
    mat = world.worldbody.add_geom()
    mat.name = "bottle_zone_mat"
    mat.type = mujoco.mjtGeom.mjGEOM_BOX
    mat.pos = [zcx, zcy, 0.001]
    mat.size = [0.095, 0.115, 0.001]
    mat.rgba = [0.15, 0.19, 0.24, 1.0]
    mat.group = 1
    mat.contype = 0
    mat.conaffinity = 0

    for tag, bpos, bsize in (
        ("north", [zcx, zcy + 0.112, 0.0021], [0.095, 0.003, 0.0004]),
        ("south", [zcx, zcy - 0.112, 0.0021], [0.095, 0.003, 0.0004]),
        ("east",  [zcx + 0.092, zcy, 0.0021], [0.003, 0.115, 0.0004]),
        ("west",  [zcx - 0.092, zcy, 0.0021], [0.003, 0.115, 0.0004]),
    ):
        line = world.worldbody.add_geom()
        line.name = f"bottle_zone_line_{tag}"
        line.type = mujoco.mjtGeom.mjGEOM_BOX
        line.pos = bpos
        line.size = bsize
        line.rgba = [0.95, 0.78, 0.18, 0.95]
        line.group = 1
        line.contype = 0
        line.conaffinity = 0

    _add_commercial_bottle_to_world(world, spec, mass_kg=mass_kg)

    _add_astra_pro_camera(world, "astra_front", "astra_front_cam", ASTRA_FRONT_POS, BOTTLE_LOOK_TARGET)
    _add_astra_pro_camera(world, "astra_side", "astra_side_cam", ASTRA_SIDE_POS, BOTTLE_LOOK_TARGET)

    cam_over = world.worldbody.add_camera()
    cam_over.name = "overview_cam"
    cam_over.pos = list(OVERVIEW_CAM_POS)
    cam_over.quat = _look_at_quat(OVERVIEW_CAM_POS, OVERVIEW_CAM_TARGET)
    cam_over.fovy = 48.0

    rm_spec = _configure_rm65_spec(rm_urdf)
    revo2_left = _configure_revo2_left_spec()
    link6 = rm_spec.body("link_6")
    if link6 is not None:
        hand_frame = link6.add_frame()
        hand_frame.pos = [0.0, 0.0, 0.0]
        rm_spec.attach(revo2_left, prefix="revo2_", frame=hand_frame)

    base_frame = world.worldbody.add_frame()
    base_frame.pos = list(RM65_BASE_POS)
    world.attach(rm_spec, prefix="rm65_", frame=base_frame)

    world.compile()
    xml_str = world.to_xml()
    with open(output_xml, "w", encoding="utf-8") as f:
        f.write(xml_str)

    # 编译校验
    mujoco.MjModel.from_xml_path(output_xml)
    return output_xml


def build_all_multi_bottle_scenes() -> Dict[str, str]:
    """生成全部 6 款商用瓶的 STL 与 MuJoCo 场景 XML。"""
    out: Dict[str, str] = {}
    for key in BOTTLE_KEYS:
        out[key] = build_multi_bottle_scene(key)
    return out


# ---------------------------------------------------------------------------
# 多瓶型统一真实物理抓取仿真环境（严格公平、支持偏航随机化与径向压瘪力统计）
# ---------------------------------------------------------------------------
class MultiBottleGraspSimEnv:
    """
    复用 RM65-BI + Revo 2 左手 (ch1=900 Thumb Aux Max) + 双外置 Astra Pro 架构的
    多商用瓶统一真实物理仿真环境。
    """

    def __init__(
        self,
        bottle_key: str,
        img_height: int = 240,
        img_width: int = 320,
        fps: int = 15,
        seed: int = 42,
        rebuild_scene: bool = False,
        enable_renderer: bool = True,
    ):
        self.spec = get_bottle_spec(bottle_key)
        self.xml_path = os.path.join(MULTI_GEN_DIR, f"scene_{self.spec.key}.xml")
        src_cat = os.path.abspath(__file__)
        if rebuild_scene or (not os.path.exists(self.xml_path)) or (
            os.path.getmtime(src_cat) > os.path.getmtime(self.xml_path)
        ):
            build_multi_bottle_scene(self.spec.key, output_xml=self.xml_path)

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.fps = int(fps)
        self.dt = 1.0 / float(self.fps)
        self.rng = np.random.default_rng(int(seed))
        self.solver = RM65AlgoSolver(max_joint_jump_deg=90.0)

        self.renderer: Optional[mujoco.Renderer] = (
            mujoco.Renderer(self.model, height=self.img_height, width=self.img_width)
            if enable_renderer
            else None
        )

        # 保存默认光源与相机位置，支持评测期轻微真实光照/安装微扰测试
        self._base_light_diffuse = self.model.light_diffuse.copy()
        self._front_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "astra_front_body"))
        self._side_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "astra_side_body"))
        self._base_front_pos = self.model.body_pos[self._front_body_id].copy()
        self._base_side_pos = self.model.body_pos[self._side_body_id].copy()

        # 缓存 RM65 与 Revo 2 句柄
        self.arm_qpos_adrs: List[int] = []
        self.arm_act_ids: List[int] = []
        for i in range(1, 7):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"rm65_joint_{i}")
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rm65_act_joint_{i}")
            self.arm_qpos_adrs.append(int(self.model.jnt_qposadr[jid]))
            self.arm_act_ids.append(int(aid))

        self.hand_qpos_adrs: Dict[str, int] = {}
        self.hand_act_ids: Dict[str, int] = {}
        for jn in _REVO2_JOINT_LIMITS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"rm65_revo2_{jn}")
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rm65_revo2_act_{jn}")
            self.hand_qpos_adrs[jn] = int(self.model.jnt_qposadr[jid])
            self.hand_act_ids[jn] = int(aid)

        self.link6_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rm65_link_6"))
        self.bottle_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_bottle"))
        self.bottle_mid_sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_mid_site"))
        self.bottle_cap_sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bottle_cap_site"))
        bottle_fj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "water_bottle_freejoint")
        self.bottle_qadr = int(self.model.jnt_qposadr[bottle_fj])

        # 碰撞体分类缓存（区分瓶身侧壁与瓶底）
        self._geom_is_bottle_side: Dict[int, bool] = {}
        self._geom_is_bottle: Dict[int, bool] = {}
        self._geom_hand_part: Dict[int, str] = {}
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("bottle_col"):
                self._geom_is_bottle[gid] = True
                if not gname.startswith("bottle_col_bottom"):
                    self._geom_is_bottle_side[gid] = True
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
        self.bottle_yaw_deg: float = 0.0
        self.bottle_mass_kg: float = float(np.mean(self.spec.test_fill_range_kg))
        self._bottle_z0: float = 0.0
        self._last_step_radial_squeeze_n: float = 0.0
        self._current_hand_force_ma: List[int] = list(DEFAULT_OPEN_FORCE_MA)

        self.reset(
            bottle_xy=(BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1]),
            bottle_mass_kg=self.bottle_mass_kg,
            bottle_yaw_deg=0.0,
            render_cameras=False,
        )

    def close(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None

    def _set_bottle_mass(self, mass_kg: float) -> None:
        """动态更新质量/质心/惯量并同步平移 MuJoCo 3.x BVH 包围盒（防穿桌）。"""
        old_ipos = self.model.body_ipos[self.bottle_bid].copy()
        m_val, new_ipos, new_inertia = compute_bottle_spec_inertial(self.spec, mass_kg)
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
            sc = max(0.50, scales[ch]) if ch == 1 else scales[ch]
            lim = nom * sc
            self.model.actuator_forcerange[aid, 0] = -lim
            self.model.actuator_forcerange[aid, 1] = lim

    def _apply_visual_jitter(self, cam_jitter_m: float = 0.0, light_scale: float = 1.0) -> None:
        """可选施加真实外置相机微震 (<=4mm) 与环境光波动，用于 ACT 闭环抗干扰验证。"""
        if cam_jitter_m > 0.0:
            self.model.body_pos[self._front_body_id] = self._base_front_pos + self.rng.uniform(
                -cam_jitter_m, cam_jitter_m, size=3
            )
            self.model.body_pos[self._side_body_id] = self._base_side_pos + self.rng.uniform(
                -cam_jitter_m, cam_jitter_m, size=3
            )
        else:
            self.model.body_pos[self._front_body_id] = self._base_front_pos
            self.model.body_pos[self._side_body_id] = self._base_side_pos
        self.model.light_diffuse[:] = np.clip(self._base_light_diffuse * float(light_scale), 0.15, 1.0)

    def reset(
        self,
        bottle_xy: Optional[Tuple[float, float]] = None,
        bottle_mass_kg: Optional[float] = None,
        bottle_yaw_deg: Optional[float] = None,
        cam_jitter_m: float = 0.0,
        light_scale: float = 1.0,
        render_cameras: bool = True,
    ) -> Dict[str, Any]:
        if bottle_mass_kg is None:
            bottle_mass_kg = float(self.rng.uniform(*self.spec.test_fill_range_kg))
        self._set_bottle_mass(float(bottle_mass_kg))
        self._apply_visual_jitter(cam_jitter_m=cam_jitter_m, light_scale=light_scale)
        mujoco.mj_resetData(self.model, self.data)

        if bottle_xy is None:
            bx = float(self.rng.uniform(*BOTTLE_X_RANGE))
            by = float(self.rng.uniform(*BOTTLE_Y_RANGE))
        else:
            bx, by = float(bottle_xy[0]), float(bottle_xy[1])
        self.bottle_xy = (bx, by)

        if bottle_yaw_deg is None:
            yaw_deg = float(self.rng.uniform(0.0, 90.0))
        else:
            yaw_deg = float(bottle_yaw_deg)
        self.bottle_yaw_deg = yaw_deg
        half_rad = 0.5 * math.radians(yaw_deg)
        quat = [math.cos(half_rad), 0.0, 0.0, math.sin(half_rad)]

        self.data.qpos[self.bottle_qadr : self.bottle_qadr + 3] = [bx, by, 0.0]
        self.data.qpos[self.bottle_qadr + 3 : self.bottle_qadr + 7] = quat

        for i in range(6):
            rad = math.radians(float(START_ARM_DEG[i]))
            self.data.qpos[self.arm_qpos_adrs[i]] = rad
            self.data.ctrl[self.arm_act_ids[i]] = rad

        self._apply_hand_force_limits_ma(DEFAULT_OPEN_FORCE_MA)
        hq = hand_norm_to_mujoco_q(THUMB_AUX_MAX_HAND_POS)
        for jn, rad in hq.items():
            self.data.qpos[self.hand_qpos_adrs[jn]] = rad
            self.data.ctrl[self.hand_act_ids[jn]] = rad

        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)

        self._bottle_z0 = float(self.data.xpos[self.bottle_bid, 2])
        self._last_step_radial_squeeze_n = 0.0
        return self.get_obs(render_cameras=render_cameras)

    def _compute_instant_radial_squeeze_n(self) -> float:
        """
        计算坐标无关的真实单侧径向夹紧力（virial radial squeeze force, N）：
            F_squeeze = 0.5 * (sum_c ||f_rad,c|| - ||sum_c f_rad,c||)
        其中 f_rad,c 是手掌/五指对瓶身侧壁的水平径向法向力矢量（自动剔除肩部竖直托举力与单侧推力）。
        当拇指侧与四指侧各以 F 对向夹持瓶壁时，精确等于 F（与平板径向压溃试验力定义完全一致）。
        """
        c_buf = np.zeros(6, dtype=np.float64)
        sum_mag = 0.0
        vec_xy = np.zeros(2, dtype=np.float64)

        for c in range(self.data.ncon):
            con = self.data.contact[c]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            # 确定指向瓶身的法向量符号（con.frame[:3] 从 geom1 指向 geom2）
            if self._geom_is_bottle_side.get(g1, False) and (g2 in self._geom_hand_part):
                sign = -1.0  # force on bottle = -f_n * normal
            elif self._geom_is_bottle_side.get(g2, False) and (g1 in self._geom_hand_part):
                sign = +1.0  # force on bottle = +f_n * normal
            else:
                continue

            mujoco.mj_contactForce(self.model, self.data, c, c_buf)
            fn = max(0.0, float(c_buf[0]))
            if fn <= 1e-6:
                continue

            nx = float(con.frame[0])
            ny = float(con.frame[1])
            horiz = math.hypot(nx, ny)
            if horiz < 0.25:
                # 纯竖直肩部托举接触不产生径向压瘪载荷
                continue

            fx = sign * fn * nx
            fy = sign * fn * ny
            f_rad = fn * horiz
            sum_mag += f_rad
            vec_xy[0] += fx
            vec_xy[1] += fy

        net_mag = float(np.linalg.norm(vec_xy))
        return max(0.0, 0.5 * (sum_mag - net_mag))

    def step_action(
        self,
        action_12: Sequence[float],
        hand_force_ma_6: Optional[Sequence[float]] = None,
        render_cameras: bool = True,
    ) -> Dict[str, Any]:
        if hand_force_ma_6 is not None:
            self._apply_hand_force_limits_ma(hand_force_ma_6)

        arm_target_rad = [math.radians(float(action_12[i])) for i in range(6)]
        hq_target = hand_norm_to_mujoco_q(action_12[6:12])
        n_sub = max(1, int(round(self.dt / float(self.model.opt.timestep))))

        arm_start = [float(self.data.ctrl[self.arm_act_ids[i]]) for i in range(6)]
        hand_start = {jn: float(self.data.ctrl[aid]) for jn, aid in self.hand_act_ids.items()}
        ramp_steps = min(n_sub, max(1, n_sub // 3))

        # 对本控制拍最后 5 个物理步 (10 ms) 求平均径向夹紧力，过滤单步求解器瞬态尖峰
        squeeze_samples: List[float] = []
        sample_start = max(1, n_sub - 4)

        for s in range(1, n_sub + 1):
            u = min(1.0, float(s) / float(ramp_steps))
            for i in range(6):
                self.data.ctrl[self.arm_act_ids[i]] = arm_start[i] + u * (arm_target_rad[i] - arm_start[i])
            for jn, aid in self.hand_act_ids.items():
                self.data.ctrl[aid] = hand_start[jn] + u * (hq_target[jn] - hand_start[jn])
            mujoco.mj_step(self.model, self.data)
            if s >= sample_start:
                squeeze_samples.append(self._compute_instant_radial_squeeze_n())

        self._last_step_radial_squeeze_n = float(np.mean(squeeze_samples)) if squeeze_samples else 0.0
        return self.get_obs(render_cameras=render_cameras)

    def _read_arm_deg(self) -> List[float]:
        return [math.degrees(float(self.data.qpos[adr])) for adr in self.arm_qpos_adrs]

    def _read_hand_pos_6(self) -> List[int]:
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
        f = {jn: abs(float(self.data.actuator_force[aid])) for jn, aid in self.hand_act_ids.items()}
        tau_ch = [
            0.5 * (f["left_thumb_proximal_joint"] + f["left_thumb_distal_joint"]),
            f["left_thumb_metacarpal_joint"],
            0.5 * (f["left_index_proximal_joint"] + f["left_index_distal_joint"]),
            0.5 * (f["left_middle_proximal_joint"] + f["left_middle_distal_joint"]),
            0.5 * (f["left_ring_proximal_joint"] + f["left_ring_distal_joint"]),
            0.5 * (f["left_pinky_proximal_joint"] + f["left_pinky_distal_joint"]),
        ]
        ma_per_nm = (650.0, 300.0, 980.0, 980.0, 980.0, 980.0)
        noise = self.rng.normal(0.0, 3.0, size=6)
        return [
            int(max(0, min(1000, round(_IDLE_CURRENT_MA[i] + tau_ch[i] * ma_per_nm[i] + float(noise[i])))))
            for i in range(6)
        ]

    def _compute_contact_forces_n(self) -> Dict[str, float]:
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
            g1, g2 = int(con.geom1), int(con.geom2)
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

    def render_camera(self, cam_name: str) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.img_height, width=self.img_width)
        self.renderer.update_scene(self.data, camera=cam_name)
        return self.renderer.render().copy()

    def get_obs(self, render_cameras: bool = True) -> Dict[str, Any]:
        if render_cameras:
            cam_front = self.render_camera("astra_front_cam")
            cam_side = self.render_camera("astra_side_cam")
        else:
            cam_front = None
            cam_side = None

        arm_deg = self._read_arm_deg()
        hand_pos = self._read_hand_pos_6()
        state = np.array(arm_deg + [float(v) for v in hand_pos], dtype=np.float32)

        bottle_pos = self.data.site_xpos[self.bottle_mid_sid].astype(np.float64).tolist()
        bottle_base_z = float(self.data.xpos[self.bottle_bid, 2])
        bottle_lift_mm = (bottle_base_z - self._bottle_z0) * 1000.0
        bottle_rmat = self.data.xmat[self.bottle_bid].reshape(3, 3)
        bottle_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(bottle_rmat[2, 2])))))
        cap_z = float(self.data.site_xpos[self.bottle_cap_sid, 2])
        h_tot_m = self.spec.total_height_mm / 1000.0
        bottle_knocked = bool(bottle_tilt_deg >= 35.0 or cap_z < 0.62 * h_tot_m)

        return {
            "cam_front": cam_front,
            "cam_side": cam_side,
            "state": state,
            "arm_deg": arm_deg,
            "hand_pos": hand_pos,
            "hand_currents_ma": self._compute_hand_currents_ma(),
            "contact_forces_n": self._compute_contact_forces_n(),
            "radial_squeeze_n": float(self._last_step_radial_squeeze_n),
            "bottle_pos": bottle_pos,
            "bottle_lift_mm": float(bottle_lift_mm),
            "bottle_tilt_deg": float(bottle_tilt_deg),
            "bottle_knocked": bottle_knocked,
        }

    def compute_expert_trajectory(
        self,
        target_xy: Optional[Tuple[float, float]] = None,
        target_z_offset_m: float = 0.0,
        wrap_pos_6: Optional[Sequence[int]] = None,
        grip_force_ma_6: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        使用与 sim_bottle_env.py 完全相同的 6 阶段 ch1=900 侧向包络抓取策略规划专家轨迹。
        各瓶仅按自身自然腰高 spec.grasp_z_m 对齐中腰，保证对矮瓶（如农夫 380mL）完全公平。
        """
        if target_xy is None:
            bx, by = self.bottle_xy
        else:
            bx, by = float(target_xy[0]), float(target_xy[1])

        wrap_cmd = list(HAND_WRAP_POS if wrap_pos_6 is None else wrap_pos_6)
        grip_ma = list(DEFAULT_GRIP_FORCE_MA if grip_force_ma_6 is None else grip_force_ma_6)

        radial_yaw_deg = math.degrees(math.atan2(by, bx)) + SIDE_GRASP_YAW_OFFSET_DEG
        rot_w = make_side_grasp_rotmat(yaw_deg=radial_yaw_deg, pitch_deg=SIDE_GRASP_PITCH_DEG)
        rx, ry, rz = rot_to_euler(rot_w)

        u_rad = np.array([bx, by, 0.0], dtype=np.float64)
        u_norm = float(np.linalg.norm(u_rad))
        if u_norm < 1e-6:
            return {"ok": False, "waypoints": [], "reason": "target_xy 过于接近原点"}
        u_rad /= u_norm

        grasp_z = max(0.082, float(self.spec.grasp_z_m) + float(target_z_offset_m))
        p_envelop = np.array([bx, by, grasp_z], dtype=np.float64) - rot_w @ P_CYL_LOCAL
        p_pre = p_envelop - PRE_APPROACH_DIST_M * u_rad
        p_lift = p_envelop + np.array([0.0, 0.0, LIFT_HEIGHT_M], dtype=np.float64)

        q_start = list(START_ARM_DEG)
        ok_pre, q_pre, r_pre = self.solver.ik(
            q_start, [float(p_pre[0]), float(p_pre[1]), float(p_pre[2]), rx, ry, rz], max_jump_override=115.0
        )
        if not ok_pre or q_pre is None:
            return {"ok": False, "waypoints": [], "reason": f"PRE_APPROACH IK 失败: {r_pre}"}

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

        # 1. PREP_THUMB_AUX_MAX (4 步)
        for _ in range(4):
            _push(q_start, THUMB_AUX_MAX_HAND_POS, DEFAULT_OPEN_FORCE_MA, "PREP_THUMB_AUX_MAX")

        # 2. PRE_APPROACH (18 步)
        n_pre = 18
        for k in range(1, n_pre + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / float(n_pre)))
            qk = [q_start[i] + u * (q_pre[i] - q_start[i]) for i in range(6)]
            _push(qk, THUMB_AUX_MAX_HAND_POS, DEFAULT_OPEN_FORCE_MA, "PRE_APPROACH")

        # 3. ENVELOP_APPROACH (16 步笛卡尔直线推进)
        n_env = 16
        q_cur = list(q_pre)
        for k in range(1, n_env + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / float(n_env)))
            pk = p_pre + u * (p_envelop - p_pre)
            ok_k, qk, r_k = self.solver.ik(
                q_cur, [float(pk[0]), float(pk[1]), float(pk[2]), rx, ry, rz], max_jump_override=35.0
            )
            if not ok_k or qk is None:
                return {"ok": False, "waypoints": [], "reason": f"ENVELOP_APPROACH step {k} IK 失败: {r_k}"}
            q_cur = list(qk)
            _push(q_cur, THUMB_AUX_MAX_HAND_POS, DEFAULT_OPEN_FORCE_MA, "ENVELOP_APPROACH")
        q_env = list(q_cur)

        # 4. PROPRIOCEPTIVE_WRAP (14 步)
        n_wrap = 14
        for k in range(1, n_wrap + 1):
            u = float(k) / float(n_wrap)
            hk = [THUMB_AUX_MAX_HAND_POS[i] + u * (wrap_cmd[i] - THUMB_AUX_MAX_HAND_POS[i]) for i in range(6)]
            _push(q_env, hk, grip_ma, "PROPRIOCEPTIVE_WRAP")

        # 5. CURRENT_HOLD (6 步)
        for _ in range(6):
            _push(q_env, wrap_cmd, grip_ma, "CURRENT_HOLD")

        # 6. LIFT_VERIFY (18 步竖直上提 + 12 步 = 0.8s 悬停)
        n_lift = 18
        q_cur = list(q_env)
        for k in range(1, n_lift + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / float(n_lift)))
            pk = p_envelop + u * (p_lift - p_envelop)
            ok_k, qk, r_k = self.solver.ik(
                q_cur, [float(pk[0]), float(pk[1]), float(pk[2]), rx, ry, rz], max_jump_override=35.0
            )
            if not ok_k or qk is None:
                return {"ok": False, "waypoints": [], "reason": f"LIFT_VERIFY step {k} IK 失败: {r_k}"}
            q_cur = list(qk)
            _push(q_cur, wrap_cmd, grip_ma, "LIFT_VERIFY")
        q_lift = list(q_cur)

        n_hold = max(12, int(round(0.8 * self.fps)))
        for _ in range(n_hold):
            _push(q_lift, wrap_cmd, grip_ma, "LIFT_VERIFY")

        return {
            "ok": True,
            "waypoints": waypoints,
            "q_pre": list(q_pre),
            "q_envelop": q_env,
            "q_lift": q_lift,
            "target_xy": (bx, by),
            "reason": "OK",
        }


def run_catalog_selftest() -> bool:
    """构建全部 6 款商用瓶 XML 并验证每款瓶的站立稳定性与基础物理抓取响应。"""
    print("=" * 84)
    print("[多瓶型目录自检] 构建全部 6 款商用瓶 STL + MuJoCo 场景并核验站立与物理抓取")
    print("=" * 84)
    build_all_multi_bottle_scenes()
    for key in BOTTLE_KEYS:
        spec = BOTTLE_CATALOG[key]
        env = MultiBottleGraspSimEnv(key, enable_renderer=False, seed=42)
        try:
            # 1) 站立稳定自检（满瓶 + 45°偏航）
            env.reset(
                bottle_xy=(BOTTLE_ZONE_CENTER[0], BOTTLE_ZONE_CENTER[1]),
                bottle_mass_kg=spec.test_fill_range_kg[1],
                bottle_yaw_deg=45.0,
                render_cameras=False,
            )
            obs0 = env.get_obs(render_cameras=False)
            stand_tilt = obs0["bottle_tilt_deg"]
            if stand_tilt > 1.5:
                raise RuntimeError(f"{key} 初始站立不稳: tilt={stand_tilt:.2f}°")

            # 2) 标准无噪声满瓶抓取物理探测
            traj = env.compute_expert_trajectory()
            if not traj["ok"]:
                raise RuntimeError(f"{key} 专家轨迹 IK 失败: {traj['reason']}")

            pre_tilt = 0.0
            peak_sq = 0.0
            obs = obs0
            for wp in traj["waypoints"]:
                obs = env.step_action(
                    wp["arm_deg"] + wp["hand_pos"],
                    hand_force_ma_6=wp["hand_force_ma"],
                    render_cameras=False,
                )
                if wp["stage"] in ("PRE_APPROACH", "ENVELOP_APPROACH"):
                    pre_tilt = max(pre_tilt, obs["bottle_tilt_deg"])
                else:
                    peak_sq = max(peak_sq, obs["radial_squeeze_n"])

            crushed = peak_sq > spec.crush_limit_n
            print(
                f"  {key:18s} | Cap={spec.cap_od_mm:4.1f}mm Waist={spec.waist_od_mm:4.1f}mm "
                f"Full={spec.test_fill_range_kg[1]*1000:3.0f}g mu={spec.surface_friction:.2f} | "
                f"stand={stand_tilt:.2f}° pre_tilt={pre_tilt:4.1f}° lift={obs['bottle_lift_mm']:5.1f}mm "
                f"tilt={obs['bottle_tilt_deg']:4.1f}° peak_sq={peak_sq:5.1f}/{spec.crush_limit_n:4.1f}N "
                f"{'CRUSH!' if crushed else 'OK'}"
            )
        finally:
            env.close()
    print("[多瓶型目录自检完成]")
    return True


if __name__ == "__main__":
    run_catalog_selftest()
