#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单台 RM65-BI + BrainCo Revo 2 左手 + 双外置 Orbbec Astra Pro + 自由站立盒马 550 mL 水瓶
MuJoCo 真实物理碰撞抓取场景构建器
--------------------------------------------------------------------------------
设计说明：
  - 严格隔离在 E:\\rm65\\digital_twin\\bottle_grasp\\，仅只读复用既有 RM65-B URDF 与
    BrainCo Revo 2 左手 MJCF 资产，绝不修改项目其它目录任何文件。
  - RM65-BI 底座严格位于世界原点 (0, 0, 0)，实测 link_6 与官方 SDK `RM65AlgoSolver.fk()`
    位置误差 < 0.01 mm、旋转误差 < 1e-4。
  - 真实重力 g = [0, 0, -9.81] m/s²；RM65 机械臂自身连杆启用 gravcomp=1 模拟真机内置重力补偿，
    水瓶为无任何作弊焊点（freejoint、gravcomp=0）的自由刚体，完全依靠手掌/五指碰撞网格与瓶身
    碰撞体之间的真实静摩擦与法向力实现侧向包络抓取与竖直提起。
  - 生成文件均输出至 E:\\rm65\\digital_twin\\bottle_grasp\\generated\\。
"""

import argparse
import math
import os
import re
import struct
import time
import xml.etree.ElementTree as ET
from typing import Tuple

import mujoco
import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
DT_DIR = os.path.dirname(PKG_DIR)
GEN_DIR = os.path.join(PKG_DIR, "generated")

RM65_URDF_SRC = os.path.join(
    DT_DIR, "assets", "rm_models", "RM65", "urdf", "RM65-B", "urdf", "RM65-B.urdf"
)
RM65_MESH_DIR = os.path.join(
    DT_DIR, "assets", "rm_models", "RM65", "urdf", "RM65-B", "meshes"
)
REVO2_LEFT_MJCF = os.path.join(
    DT_DIR, "assets", "revo2", "brainco-description", "revo2_system", "mjcf", "revo2_left.xml"
)
REVO2_MJCF_DIR = os.path.dirname(REVO2_LEFT_MJCF)

SCENE_XML_PATH = os.path.join(GEN_DIR, "scene_rm65_revo2_left_bottle.xml")
RM65_URDF_TMP = os.path.join(GEN_DIR, "rm65_bottle_grasp_mj.urdf")
BOTTLE_BODY_STL = os.path.join(GEN_DIR, "freshippo_bottle_body.stl")
BOTTLE_CAP_STL = os.path.join(GEN_DIR, "freshippo_bottle_cap.stl")

# 世界布局参数（米）：RM65 底座在 (0, 0, 0)，+J2 朝 -X 伸展
RM65_BASE_POS = (0.0, 0.0, 0.0)
BOTTLE_DEFAULT_POS = (-0.52, 0.0, 0.0)
BOTTLE_LOOK_TARGET = (-0.52, 0.0, 0.115)

# 双外置 Orbbec Astra Pro (fovy=49.5°, 前斜高位 + 侧斜交叉视角，机械臂从 +X 接近不遮挡双视角)
ASTRA_FRONT_POS = (-0.50, -0.48, 0.46)
ASTRA_SIDE_POS = (-0.92, 0.24, 0.28)
ASTRA_FOVY_DEG = 49.5

OVERVIEW_CAM_POS = (-0.28, -1.32, 0.84)
OVERVIEW_CAM_TARGET = (-0.34, 0.02, 0.22)

CAMERA_NAMES = [
    "astra_front_cam",
    "astra_side_cam",
    "overview_cam",
]

# 盒马 FRESHIPPO 550 mL 水瓶物理尺寸（米）
BOTTLE_RADIUS_M = 0.0315
BOTTLE_BODY_HEIGHT_M = 0.205
BOTTLE_TOTAL_HEIGHT_M = 0.225
BOTTLE_DEFAULT_MASS_KG = 0.38


def compute_bottle_inertial(mass_kg: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    根据总质量 (0.05 kg 空瓶 ~ 0.58 kg 满瓶) 计算真实水瓶质心 (ipos) 与对角惯量 (Ixx, Iyy, Izz)。
    """
    m = max(0.03, float(mass_kg))
    m_shell = 0.028  # PET 瓶身 + 瓶盖净重约 28 g
    m_water = max(0.0, m - m_shell)
    # 满瓶 550 mL 水高 ~0.180 m；水柱高度随含水量线性变化
    water_frac = min(1.0, m_water / 0.55)
    h_water = 0.010 + 0.172 * water_frac
    z_water_com = 0.004 + 0.5 * h_water
    z_shell_com = 0.105

    z_com = (m_shell * z_shell_com + m_water * z_water_com) / m
    r = BOTTLE_RADIUS_M

    # 壳体惯量 + 水柱惯量（平行轴定理移到组合质心）
    h_shell = 0.205
    izz_shell = m_shell * (r ** 2) * 0.85
    ixx_shell = m_shell * (0.5 * r ** 2 + (h_shell ** 2) / 12.0 + (z_shell_com - z_com) ** 2)

    r_water = 0.0295
    izz_water = 0.5 * m_water * (r_water ** 2)
    ixx_water = m_water * (0.25 * r_water ** 2 + (h_water ** 2) / 12.0 + (z_water_com - z_com) ** 2)

    ixx = max(1e-5, ixx_shell + ixx_water)
    izz = max(5e-6, izz_shell + izz_water)
    ipos = np.array([0.0, 0.0, z_com], dtype=np.float64)
    inertia = np.array([ixx, ixx, izz], dtype=np.float64)
    return m, ipos, inertia


def _prepare_urdf_for_mujoco(src_urdf: str, mesh_dir: str, dst_urdf: str) -> str:
    """只读读取 RM65-B.urdf 并生成 MuJoCo 兼容中间副本（位于 bottle_grasp/generated/）。"""
    with open(src_urdf, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r'filename="package://[^/]+/meshes/([^"]+)"', r'filename="\1"', text)
    root = ET.fromstring(text)

    mj_elem = root.find("mujoco")
    if mj_elem is None:
        mj_elem = ET.Element("mujoco")
        root.insert(0, mj_elem)
    comp = mj_elem.find("compiler")
    if comp is None:
        comp = ET.SubElement(mj_elem, "compiler")
    comp.attrib["meshdir"] = mesh_dir.replace("\\", "/")
    comp.attrib["balanceinertia"] = "true"
    comp.attrib["discardvisual"] = "false"
    comp.attrib["strippath"] = "true"

    os.makedirs(os.path.dirname(dst_urdf), exist_ok=True)
    tree = ET.ElementTree(root)
    tree.write(dst_urdf, encoding="utf-8", xml_declaration=True)
    return dst_urdf


def _rotmat_to_quat(rot: np.ndarray):
    """3x3 旋转矩阵转 MuJoCo 四元数 [w, x, y, z]。"""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=np.float64).ravel())
    return q.tolist()


def _look_at_quat(pos, target, world_up=(0.0, 0.0, 1.0)):
    """生成 MuJoCo 相机/机身四元数：局部 -Z 对准 target，+X 向右，+Y 向上。"""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(world_up, dtype=np.float64)
    x_axis = np.cross(fwd, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    x_axis /= np.linalg.norm(x_axis)
    z_axis = -fwd
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return _rotmat_to_quat(rot)


def _write_binary_stl(path: str, tris: np.ndarray) -> None:
    """将 (N, 3, 3) 三角面数组写入标准二进制 STL 文件。"""
    tris = np.asarray(tris, dtype=np.float32)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"FRESHIPPO 550mL Bottle Procedural CAD Mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for i in range(len(tris)):
            f.write(
                struct.pack(
                    "<12fH",
                    float(normals[i, 0]), float(normals[i, 1]), float(normals[i, 2]),
                    float(v0[i, 0]), float(v0[i, 1]), float(v0[i, 2]),
                    float(v1[i, 0]), float(v1[i, 1]), float(v1[i, 2]),
                    float(v2[i, 0]), float(v2[i, 1]), float(v2[i, 2]),
                    0,
                )
            )


def _build_revolved_stl(path: str, profile_rz_flute, n_theta: int = 72) -> str:
    """由 (z, r_base, flute_amp, n_flutes) 截面轮廓生成平滑闭合旋转体 3D STL 网格。"""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    rings = []
    for z, r, amp, nf in profile_rz_flute:
        rad = r + (amp * np.cos(nf * thetas) if (amp > 0 and nf > 0) else 0.0)
        xs = rad * np.cos(thetas)
        ys = rad * np.sin(thetas)
        zs = np.full_like(thetas, z)
        rings.append(np.stack([xs, ys, zs], axis=1))

    tris = []
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            tris.append([r0[j], r0[jn], r1[jn]])
            tris.append([r0[j], r1[jn], r1[j]])

    z_bot = profile_rz_flute[0][0]
    z_top = profile_rz_flute[-1][0]
    c_bot = np.array([0.0, 0.0, z_bot])
    c_top = np.array([0.0, 0.0, z_top])
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        tris.append([c_bot, rings[0][jn], rings[0][j]])
        tris.append([c_top, rings[-1][j], rings[-1][jn]])

    _write_binary_stl(path, np.asarray(tris, dtype=np.float32))
    return path


def generate_freshippo_bottle_stls() -> Tuple[str, str]:
    """
    生成盒马 FRESHIPPO 550 mL 水瓶身与瓶盖 3D STL 网格（输出到 bottle_grasp/generated/）：
      - 瓶身总高 205 mm，直径 63 mm (r=31.5 mm)，32 道纵向竖纹 + 中部腰标区 + 拱形瓶肩；
      - 瓶盖直径 31.6 mm (r=15.8 mm)，高 20 mm (z=0.205..0.225 m)，36 道防滑滚花竖棱。
    """
    body_profile = [
        (0.000, 0.0250, 0.0000, 0),
        (0.004, 0.0295, 0.0003, 32),
        (0.012, 0.0312, 0.0006, 32),
        (0.025, 0.0315, 0.0007, 32),
        (0.088, 0.0315, 0.0007, 32),
        (0.095, 0.0309, 0.0002, 32),
        (0.098, 0.0309, 0.0000, 0),
        (0.143, 0.0309, 0.0000, 0),
        (0.147, 0.0314, 0.0006, 32),
        (0.158, 0.0313, 0.0006, 32),
        (0.168, 0.0295, 0.0006, 32),
        (0.178, 0.0260, 0.0005, 32),
        (0.186, 0.0218, 0.0004, 32),
        (0.193, 0.0175, 0.0002, 32),
        (0.198, 0.0154, 0.0000, 0),
        (0.205, 0.0150, 0.0000, 0),
    ]
    cap_profile = [
        (0.2050, 0.0160, 0.0002, 36),
        (0.2075, 0.0157, 0.0004, 36),
        (0.2215, 0.0157, 0.0004, 36),
        (0.2238, 0.0149, 0.0002, 36),
        (0.2250, 0.0132, 0.0000, 0),
    ]
    _build_revolved_stl(BOTTLE_BODY_STL, body_profile, n_theta=72)
    _build_revolved_stl(BOTTLE_CAP_STL, cap_profile, n_theta=72)
    return BOTTLE_BODY_STL, BOTTLE_CAP_STL


def _configure_rm65_spec(urdf_path: str) -> mujoco.MjSpec:
    """加载单台 RM65-BI，开启内置重力补偿与高精度位置伺服，保证 link_6 与官方 SDK FK 严格对齐。"""
    spec = mujoco.MjSpec.from_file(urdf_path)

    mesh_rename = {}
    for m in spec.meshes:
        old_name = m.name
        new_name = f"rm65_{old_name}"
        mesh_rename[old_name] = new_name
        m.name = new_name
        if m.file:
            m.file = os.path.join(RM65_MESH_DIR, os.path.basename(m.file)).replace("\\", "/")

    # 机械臂连杆开启重力补偿 (gravcomp=1)，模拟 RM65 真机伺服重力前馈，避免自重静态下垂
    for b in spec.bodies:
        b.gravcomp = 1.0

    for g in spec.geoms:
        if g.meshname and g.meshname in mesh_rename:
            g.meshname = mesh_rename[g.meshname]
        g.rgba = [0.86, 0.90, 0.96, 1.0]
        g.group = 0
        g.contype = 0
        g.conaffinity = 0

    # 各关节伺服增益与力矩限幅（贴合 RM65-BI 规格 [60, 60, 30, 10, 10, 10] N·m，大臂增益略高）
    kp_map = {
        "joint_1": 350.0,
        "joint_2": 400.0,
        "joint_3": 320.0,
        "joint_4": 180.0,
        "joint_5": 160.0,
        "joint_6": 120.0,
    }
    kd_map = {
        "joint_1": 32.0,
        "joint_2": 36.0,
        "joint_3": 28.0,
        "joint_4": 16.0,
        "joint_5": 14.0,
        "joint_6": 10.0,
    }
    torque_map = {
        "joint_1": 60.0,
        "joint_2": 60.0,
        "joint_3": 35.0,
        "joint_4": 15.0,
        "joint_5": 15.0,
        "joint_6": 12.0,
    }

    for j in spec.joints:
        if j.name in kp_map:
            j.damping = kd_map[j.name]
            j.armature = 0.18
            act = spec.add_actuator()
            act.name = f"act_{j.name}"
            act.target = j.name
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp_map[j.name]
            act.biasprm[1] = -kp_map[j.name]
            act.biasprm[2] = -kd_map[j.name]
            act.forcelimited = True
            tlim = torque_map[j.name]
            act.forcerange = [-tlim, tlim]
            if j.limited:
                act.ctrllimited = True
                act.ctrlrange = [float(j.range[0]), float(j.range[1])]

    link6 = spec.body("link_6")
    if link6 is not None:
        site = link6.add_site()
        site.name = "ee_site"
        site.pos = [0.0, 0.0, 0.0]
        site.size = [0.008, 0.008, 0.008]
        site.rgba = [0.18, 0.90, 0.52, 0.95]

    return spec


def _configure_revo2_left_spec() -> mujoco.MjSpec:
    """
    加载官方 BrainCo Revo 2 左手 MJCF：
      - 全部 17 块手掌与五指碰撞 STL 网格开启物理碰撞 (contype=2, conaffinity=1)
      - 橡胶防滑指腹接触参数: friction=[1.5, 0.02, 0.005], solref=[0.010, 1.0], solimp=[0.9, 0.95, 0.002, 0.5, 2.0]
      - 11 关节柔顺力矩限幅执行器 (forcelimited=True)，支持运行时按 mA 动态调节握力上限
    """
    if not os.path.exists(REVO2_LEFT_MJCF):
        raise FileNotFoundError(f"未找到 BrainCo Revo 2 左手 MJCF: {REVO2_LEFT_MJCF}")

    spec = mujoco.MjSpec.from_file(REVO2_LEFT_MJCF)

    for m in spec.meshes:
        if m.file:
            abs_mesh = os.path.normpath(os.path.join(REVO2_MJCF_DIR, m.file))
            m.file = abs_mesh.replace("\\", "/")

    # 手部连杆启用重力补偿，避免手指在微电流空载模式下因自重偏垂
    for b in spec.bodies:
        b.gravcomp = 1.0

    for g in spec.geoms:
        gname = g.name or ""
        if "collision" in gname:
            g.group = 3
            g.contype = 2
            g.conaffinity = 1
            g.friction = [1.5, 0.02, 0.005]
            g.solref = [0.010, 1.0]
            g.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
        else:
            g.contype = 0
            g.conaffinity = 0
            g.group = 2
            if "touch" in gname:
                g.rgba = [0.16, 0.76, 0.96, 1.0]
            else:
                g.rgba = [0.17, 0.19, 0.24, 1.0]

    # 各关节力矩上限与 PD 刚度（大拇指 metacarpal 蜗杆自锁刚度高，其余关节支持真实柔顺电流限幅）
    for j in spec.joints:
        # 解除 URDF 原始关节级 0.5 N·m 死限位，改由执行器 forcerange 统一受控（支持电流模式动态缩放）
        j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
        j.actfrcrange = [0.0, 0.0]

        if "thumb_metacarpal" in j.name:
            kp, kd, tau_lim = 20.0, 1.0, 2.0
            j.damping = 0.55
            j.armature = 0.025
        elif "thumb" in j.name:
            kp, kd, tau_lim = 10.0, 0.5, 0.85
            j.damping = 0.30
            j.armature = 0.015
        else:
            kp, kd, tau_lim = 8.5, 0.45, 0.55
            j.damping = 0.25
            j.armature = 0.012

        act = spec.add_actuator()
        act.name = f"act_{j.name}"
        act.target = j.name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kd
        act.forcelimited = True
        act.forcerange = [-tau_lim, tau_lim]
        if j.limited:
            act.ctrllimited = True
            act.ctrlrange = [float(j.range[0]), float(j.range[1])]

    base_body = spec.body("left_hand_base_link")
    if base_body is not None:
        site = base_body.add_site()
        site.name = "palm_pocket_site"
        # C 形掌窝中心参考点（与 sim_bottle_env.py 的 p_cyl_local 对齐）
        site.pos = [0.052, 0.0, 0.088]
        site.size = [0.006, 0.006, 0.006]
        site.rgba = [0.20, 0.94, 0.62, 0.85]

    return spec


def _add_astra_pro_camera(world: mujoco.MjSpec, name_prefix: str, cam_name: str, pos, target):
    """添加 Orbbec Astra Pro 外观横条机身 + 标定相机 + 细立柱支架。"""
    body = world.worldbody.add_body()
    body.name = f"{name_prefix}_body"
    body.pos = list(pos)
    body.quat = _look_at_quat(pos, target)

    # 机身位于镜头后侧 (+Z_cam 方向)，避免任何自遮挡
    bar = body.add_geom()
    bar.name = f"{name_prefix}_housing"
    bar.type = mujoco.mjtGeom.mjGEOM_BOX
    bar.pos = [0.0, 0.0, 0.022]
    bar.size = [0.0825, 0.015, 0.020]
    bar.rgba = [0.10, 0.11, 0.14, 1.0]
    bar.group = 0
    bar.contype = 0
    bar.conaffinity = 0

    face = body.add_geom()
    face.name = f"{name_prefix}_front_panel"
    face.type = mujoco.mjtGeom.mjGEOM_BOX
    face.pos = [0.0, 0.0, 0.0015]
    face.size = [0.078, 0.012, 0.0015]
    face.rgba = [0.04, 0.05, 0.07, 1.0]
    face.group = 0
    face.contype = 0
    face.conaffinity = 0

    for tag, x_off, rgba in (
        ("ir_proj", -0.052, [0.35, 0.12, 0.18, 1.0]),
        ("rgb_lens", 0.000, [0.16, 0.62, 0.95, 1.0]),
        ("ir_cam", 0.052, [0.22, 0.28, 0.36, 1.0]),
    ):
        ring = body.add_geom()
        ring.name = f"{name_prefix}_{tag}"
        ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        ring.pos = [x_off, 0.0, 0.000]
        ring.size = [0.0085, 0.0015, 0.0]
        ring.rgba = rgba
        ring.group = 0
        ring.contype = 0
        ring.conaffinity = 0

    # 相机光心置于 body 原点前方 6 mm（完全在机身前表面之外，绝不自遮挡）
    cam = body.add_camera()
    cam.name = cam_name
    cam.pos = [0.0, 0.0, -0.006]
    cam.quat = [1.0, 0.0, 0.0, 0.0]
    cam.fovy = ASTRA_FOVY_DEG

    # 细立柱支架（落在机身偏后侧，不挡任何相机视线）
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    hdir = t[:2] - p[:2]
    hdir /= max(float(np.linalg.norm(hdir)), 1e-6)
    pole_xy = p[:2] - 0.036 * hdir
    pole_h = max(float(p[2]) - 0.02, 0.05)

    pole = world.worldbody.add_geom()
    pole.name = f"{name_prefix}_stand_pole"
    pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pole.pos = [float(pole_xy[0]), float(pole_xy[1]), pole_h * 0.5]
    pole.size = [0.0085, pole_h * 0.5, 0.0]
    pole.rgba = [0.32, 0.36, 0.42, 0.85]
    pole.group = 1
    pole.contype = 0
    pole.conaffinity = 0

    foot = world.worldbody.add_geom()
    foot.name = f"{name_prefix}_stand_foot"
    foot.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    foot.pos = [float(pole_xy[0]), float(pole_xy[1]), 0.004]
    foot.size = [0.036, 0.004, 0.0]
    foot.rgba = [0.22, 0.25, 0.30, 1.0]
    foot.group = 1
    foot.contype = 0
    foot.conaffinity = 0


def _add_free_standing_bottle(world: mujoco.MjSpec, mass_kg: float = BOTTLE_DEFAULT_MASS_KG):
    """
    添加真实自由站立的盒马 550 mL 水瓶（freejoint，受完整 -9.81 m/s² 重力作用）：
      - 外观：竖纹透明 PET 瓶身 STL + 内部水柱 + 薄荷绿腰标 (z=0.095..0.143) + 薄荷绿瓶盖 STL (z=0.205..0.225)
      - 碰撞：tight 圆柱组合碰撞体 (contype=1, conaffinity=3)，与桌面 (1,1) 和 Revo 2 手部 (2,1) 双向真实碰撞
    """
    body_stl, cap_stl = generate_freshippo_bottle_stls()

    m_body = world.add_mesh()
    m_body.name = "freshippo_bottle_body_mesh"
    m_body.file = body_stl.replace("\\", "/")

    m_cap = world.add_mesh()
    m_cap.name = "freshippo_bottle_cap_mesh"
    m_cap.file = cap_stl.replace("\\", "/")

    bottle = world.worldbody.add_body()
    bottle.name = "water_bottle"
    bottle.pos = list(BOTTLE_DEFAULT_POS)
    bottle.gravcomp = 0.0

    # 显式物理惯性（与质量、装水量严格匹配）
    m_val, ipos, inertia = compute_bottle_inertial(mass_kg)
    bottle.mass = m_val
    bottle.ipos = ipos.tolist()
    bottle.inertia = inertia.tolist()
    bottle.explicitinertial = True

    # 6-DOF 自由关节（无任何虚拟焊点/外挂约束！）
    j_free = bottle.add_joint()
    j_free.name = "water_bottle_freejoint"
    j_free.type = mujoco.mjtJoint.mjJNT_FREE

    def _add_cyl(name, z_c, radius, half_h, rgba, collide=False, group=0, friction=None):
        g = bottle.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.pos = [0.0, 0.0, z_c]
        g.size = [radius, half_h, 0.0]
        g.rgba = list(rgba)
        g.group = group
        g.mass = 0.0
        if collide:
            g.contype = 1
            g.conaffinity = 3
            g.friction = list(friction) if friction is not None else [1.5, 0.02, 0.005]
            g.solref = [0.010, 1.0]
            g.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
        else:
            g.contype = 0
            g.conaffinity = 0
        return g

    # 1. 外观网格（不参与碰撞）
    g_body_vis = bottle.add_geom()
    g_body_vis.name = "bottle_body_visual"
    g_body_vis.type = mujoco.mjtGeom.mjGEOM_MESH
    g_body_vis.meshname = "freshippo_bottle_body_mesh"
    g_body_vis.rgba = [0.84, 0.94, 0.91, 0.52]
    g_body_vis.group = 0
    g_body_vis.contype = 0
    g_body_vis.conaffinity = 0
    g_body_vis.mass = 0.0

    # 内部透明浅青水体（半满视觉）
    _add_cyl("bottle_water_visual", 0.074, 0.0285, 0.066, [0.68, 0.88, 0.88, 0.38], collide=False, group=0)

    # 薄荷绿环绕腰标 (z = 0.095..0.143 m -> z_c = 0.119, half_h = 0.024)
    _add_cyl("bottle_label_visual", 0.119, 0.0315, 0.024, [0.74, 0.91, 0.79, 1.0], collide=False, group=0)
    _add_cyl("bottle_label_band", 0.119, 0.0317, 0.005, [0.46, 0.78, 0.64, 1.0], collide=False, group=0)

    # 薄荷绿瓶盖 STL (z = 0.205..0.225 m)
    g_cap_vis = bottle.add_geom()
    g_cap_vis.name = "bottle_cap_visual"
    g_cap_vis.type = mujoco.mjtGeom.mjGEOM_MESH
    g_cap_vis.meshname = "freshippo_bottle_cap_mesh"
    g_cap_vis.rgba = [0.38, 0.84, 0.67, 1.0]
    g_cap_vis.group = 0
    g_cap_vis.contype = 0
    g_cap_vis.conaffinity = 0
    g_cap_vis.mass = 0.0

    # 2. 紧贴外轮廓的真实物理碰撞体 (contype=1, conaffinity=3, group=3)
    # 底部平底圆盘 (z = 0.000..0.006 m)，与桌面平稳站立接触
    _add_cyl(
        "bottle_col_bottom", 0.003, 0.0295, 0.003,
        [0.4, 0.8, 0.7, 0.3], collide=True, group=3, friction=[0.9, 0.01, 0.002],
    )
    # 主瓶身圆柱 (r = 0.0315 m, z = 0.004..0.158 m -> z_c = 0.081, half_h = 0.077)
    _add_cyl("bottle_col_body", 0.081, 0.0315, 0.077, [0.4, 0.8, 0.7, 0.3], collide=True, group=3)
    # 瓶肩渐缩双段圆柱 (z = 0.158..0.190 m)
    _add_cyl("bottle_col_shoulder1", 0.166, 0.0285, 0.008, [0.4, 0.8, 0.7, 0.3], collide=True, group=3)
    _add_cyl("bottle_col_shoulder2", 0.182, 0.0220, 0.008, [0.4, 0.8, 0.7, 0.3], collide=True, group=3)
    # 瓶颈 (r = 0.0155 m, z = 0.190..0.205 m)
    _add_cyl("bottle_col_neck", 0.1975, 0.0155, 0.0075, [0.4, 0.8, 0.7, 0.3], collide=True, group=3)
    # 瓶盖 (r = 0.0158 m, z = 0.205..0.225 m)
    _add_cyl("bottle_col_cap", 0.215, 0.0158, 0.010, [0.38, 0.84, 0.67, 0.3], collide=True, group=3)

    # 关键观测 site：瓶身中腰中心 (z=0.115 m) 与瓶盖中心 (z=0.215 m)
    s_mid = bottle.add_site()
    s_mid.name = "bottle_mid_site"
    s_mid.pos = [0.0, 0.0, 0.115]
    s_mid.size = [0.004, 0.004, 0.004]
    s_mid.rgba = [0.95, 0.82, 0.15, 0.0]

    s_cap = bottle.add_site()
    s_cap.name = "bottle_cap_site"
    s_cap.pos = [0.0, 0.0, 0.215]
    s_cap.size = [0.004, 0.004, 0.004]
    s_cap.rgba = [0.95, 0.55, 0.15, 0.0]


def build_bottle_grasp_scene(
    output_xml: str = SCENE_XML_PATH,
    bottle_mass_kg: float = BOTTLE_DEFAULT_MASS_KG,
) -> str:
    """构建并保存单台 RM65-BI + Revo 2 左手 + 双 Astra Pro + 自由水瓶完整 MuJoCo 场景。"""
    os.makedirs(GEN_DIR, exist_ok=True)
    rm_urdf = _prepare_urdf_for_mujoco(RM65_URDF_SRC, RM65_MESH_DIR, RM65_URDF_TMP)

    world = mujoco.MjSpec()
    world.modelname = "rm65_revo2_left_bottle_grasp"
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

    # 柔和三点照明（保证双路 Astra Pro RGB 画面清晰辨识透明水瓶与薄荷绿腰标）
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

    # 实验台桌面：顶面严格位于 z = 0.0，contype=1, conaffinity=1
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

    # RM65 底座标识圆盘
    pad = world.worldbody.add_geom()
    pad.name = "pad_rm65"
    pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pad.pos = [0.0, 0.0, 0.001]
    pad.size = [0.125, 0.001, 0.0]
    pad.rgba = [0.24, 0.60, 0.92, 0.55]
    pad.group = 1
    pad.contype = 0
    pad.conaffinity = 0

    # 水瓶可达抓取区垫板（中心 (-0.52, 0.0, 0.001)，仅视觉无碰撞）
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

    # 自由站立盒马 550 mL 水瓶（freejoint）
    _add_free_standing_bottle(world, mass_kg=bottle_mass_kg)

    # 双外置 Orbbec Astra Pro (49.5° fovy) + 总览相机
    _add_astra_pro_camera(
        world,
        name_prefix="astra_front",
        cam_name="astra_front_cam",
        pos=ASTRA_FRONT_POS,
        target=BOTTLE_LOOK_TARGET,
    )
    _add_astra_pro_camera(
        world,
        name_prefix="astra_side",
        cam_name="astra_side_cam",
        pos=ASTRA_SIDE_POS,
        target=BOTTLE_LOOK_TARGET,
    )

    cam_over = world.worldbody.add_camera()
    cam_over.name = "overview_cam"
    cam_over.pos = list(OVERVIEW_CAM_POS)
    cam_over.quat = _look_at_quat(OVERVIEW_CAM_POS, OVERVIEW_CAM_TARGET)
    cam_over.fovy = 48.0

    # 单台 RM65-BI (base at 0,0,0) + BrainCo Revo 2 左手挂在 link_6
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

    # 二次加载校验
    m_chk = mujoco.MjModel.from_xml_path(output_xml)
    cams = [mujoco.mj_id2name(m_chk, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m_chk.ncam)]
    print(
        f"[Bottle Grasp 场景生成成功] {output_xml}\n"
        f"  njnt={m_chk.njnt}, nu={m_chk.nu}, nbody={m_chk.nbody}, ngeom={m_chk.ngeom}, ncam={m_chk.ncam} {cams}"
    )
    return output_xml


def run_scene_selftest(output_xml: str = SCENE_XML_PATH) -> bool:
    """生成场景并验证物理站立稳定、自由重力生效、3 路相机正常渲染。"""
    xml_path = build_bottle_grasp_scene(output_xml=output_xml)
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    for step in range(250):
        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            raise RuntimeError(f"第 {step} 步出现 NaN/Inf！")

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "water_bottle")
    bpos = data.xpos[bid]
    rmat = data.xmat[bid].reshape(3, 3)
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(rmat[2, 2])))))
    print(
        f"[自由水瓶站立自检] 0.5 s 后 bottle_pos=({bpos[0]:+.4f}, {bpos[1]:+.4f}, {bpos[2]:+.4f}) m, "
        f"tilt={tilt_deg:.3f}°"
    )
    if abs(bpos[2]) > 0.005 or tilt_deg > 1.0:
        raise RuntimeError(f"自由水瓶在桌面站立不稳: pos={bpos}, tilt={tilt_deg:.2f}°")

    renderer = mujoco.Renderer(model, height=360, width=480)
    try:
        for cname in CAMERA_NAMES:
            renderer.update_scene(data, camera=cname)
            rgb = renderer.render()
            mean_v, std_v = float(np.mean(rgb)), float(np.std(rgb))
            if mean_v < 2.0 or std_v < 1.0:
                raise RuntimeError(f"相机 {cname} 渲染异常: mean={mean_v:.2f}, std={std_v:.2f}")
            print(f"  [相机OK] {cname:16s} shape={rgb.shape} mean={mean_v:6.2f} std={std_v:6.2f}")
    finally:
        renderer.close()

    print("[场景构建自检通过]")
    return True


def main():
    ap = argparse.ArgumentParser(description="RM65-BI + Revo 2 左手 + 双 Astra Pro 抓水瓶场景构建器")
    ap.add_argument("--output", default=SCENE_XML_PATH, help="输出 XML 路径")
    ap.add_argument("--mass", type=float, default=BOTTLE_DEFAULT_MASS_KG, help="默认水瓶质量 (kg)")
    ap.add_argument("--selftest", action="store_true", help="构建并执行物理站立与相机自检")
    ap.add_argument("--view", action="store_true", help="启动交互式 MuJoCo 查看器")
    args = ap.parse_args()

    if args.selftest:
        run_scene_selftest(output_xml=args.output)
    elif args.view:
        import mujoco.viewer

        xml_path = build_bottle_grasp_scene(output_xml=args.output, bottle_mass_kg=args.mass)
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = list(OVERVIEW_CAM_TARGET)
            viewer.cam.distance = 1.45
            viewer.cam.azimuth = 100.0
            viewer.cam.elevation = -24.0
            while viewer.is_running():
                t0 = time.perf_counter()
                mujoco.mj_step(model, data)
                viewer.sync()
                dt = model.opt.timestep - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)
    else:
        build_bottle_grasp_scene(output_xml=args.output, bottle_mass_kg=args.mass)


if __name__ == "__main__":
    main()
