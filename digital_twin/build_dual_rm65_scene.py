#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双 RM65-B + 双 BrainCo Revo 2 + 1 腕部相机 + 双外置 Orbbec Astra Pro
+ Unitree 4D LiDAR L2 MuJoCo 数字孪生场景构建与自检脚本
---------------------------------------------------------------------------
说明：
  - 独立新建场景，绝不修改根目录文件、build_scene.py 或 dual_arm_twin.py。
  - 左臂 RM65-A (prefix="rm65_a_") 位于 (-0.60, 0.0, 0.0)，挂载 Revo 2 左手 + 腕部相机 rm65_a_wrist_cam；
  - 右臂 RM65-B (prefix="rm65_b_") 位于 (+0.60, 0.0, 0.0)，挂载 Revo 2 右手（无腕部相机）；双臂中心间距 1.20 m，初始均为竖直零位 [0,0,0,0,0,0]；
  - 双外置 Orbbec Astra Pro (astra_front_cam / astra_side_cam) 按 FILIC 交叉视角布置，fovy=49.5°；
  - Unitree 4D LiDAR L2 使用开源真实 STL 外壳 (assets/unitree_l2/meshes/l2_lidar.stl)，
    并提供基于 mujoco.mj_ray 的 360°×(-6°~+90°) 半球虚拟激光雷达扫描函数。

用法：
  python E:\rm65\digital_twin\build_dual_rm65_scene.py --selftest
  python E:\rm65\digital_twin\build_dual_rm65_scene.py --view
"""

import argparse
import math
import os
import re
import struct
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

DT_DIR = os.path.dirname(os.path.abspath(__file__))
GEN_DIR = os.path.join(DT_DIR, "generated")

RM65_URDF_SRC = os.path.join(
    DT_DIR, "assets", "rm_models", "RM65", "urdf", "RM65-B", "urdf", "RM65-B.urdf"
)
RM65_MESH_DIR = os.path.join(
    DT_DIR, "assets", "rm_models", "RM65", "urdf", "RM65-B", "meshes"
)
REVO2_MJCF_DIR = os.path.join(
    DT_DIR, "assets", "revo2", "brainco-description", "revo2_system", "mjcf"
)
UNITREE_L2_STL = os.path.join(
    DT_DIR, "assets", "unitree_l2", "meshes", "l2_lidar.stl"
)

SCENE_XML_PATH = os.path.join(GEN_DIR, "scene_dual_rm65_revo2_l2.xml")
RM65_DUAL_URDF_TMP = os.path.join(GEN_DIR, "rm65_dual_mj.urdf")

# 世界坐标系关键布局参数（米）
RM65_A_BASE_POS = (-0.60, 0.0, 0.0)   # 左臂（持瓶侧，Revo 2 左手 + 腕部相机）；双臂中心间距 1.20 m
RM65_B_BASE_POS = (0.60, 0.0, 0.0)    # 右臂（拧盖侧，Revo 2 右手，无腕部相机）
BOTTLE_POS = (0.0, 0.22, 0.0)         # 交接区固定水瓶位置
BOTTLE_CAP_WORLD = (0.0, 0.22, 0.225) # 瓶盖目标中心

# 双外置 Orbbec Astra Pro (60° x 49.5° FOV, 交叉角 ~78°, 距瓶盖 ~0.58-0.64 m，避开 1.2m 间距的 RM65-B 底座)
ASTRA_FRONT_POS = (0.0, -0.30, 0.62)  # 前斜高位俯视（俯角 ~37°, 距离 ~0.65 m）
ASTRA_SIDE_POS = (0.56, 0.34, 0.28)   # 侧斜平视（距 RM65-B 底座 34cm 净空，距瓶盖 ~0.58 m）
ASTRA_FOVY_DEG = 49.5

# Unitree 4D LiDAR L2（台面前中底座，距水瓶 ~0.44 m，避开 5 cm 盲区，前倾 25° 覆盖双臂与水瓶）
L2_MOUNT_POS = (0.0, -0.22, 0.03)
L2_TILT_DEG = 25.0  # 绕 -X 倾斜，使 L2 +Z 扫描半球朝 +Y 倾斜覆盖双臂与水瓶

# 默认双臂初始姿态（弧度）：与真机 RM65 一致的竖直零位 [0, 0, 0, 0, 0, 0]
DEFAULT_READY_QPOS = {
    "rm65_a_joint_1": 0.00,
    "rm65_a_joint_2": 0.00,
    "rm65_a_joint_3": 0.00,
    "rm65_a_joint_4": 0.00,
    "rm65_a_joint_5": 0.00,
    "rm65_a_joint_6": 0.00,
    "rm65_b_joint_1": 0.00,
    "rm65_b_joint_2": 0.00,
    "rm65_b_joint_3": 0.00,
    "rm65_b_joint_4": 0.00,
    "rm65_b_joint_5": 0.00,
    "rm65_b_joint_6": 0.00,
}

CAMERA_NAMES = [
    "overview_cam",
    "rm65_a_wrist_cam",
    "astra_front_cam",
    "astra_side_cam",
]


def _prepare_urdf_for_mujoco(src_urdf: str, mesh_dir: str, dst_urdf: str) -> str:
    """只读读取 RM65-B.urdf 并生成 MuJoCo 兼容中间副本（不修改原始文件）。"""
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
    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).ravel())
    return q.tolist()


def _look_at_quat(pos, target, world_up=(0.0, 0.0, 1.0)):
    """生成 MuJoCo 相机/机身四元数，使局部 -Z 对准 target，+X 向右，+Y 向上。"""
    p = np.asarray(pos, dtype=float)
    t = np.asarray(target, dtype=float)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(world_up, dtype=float)
    x_axis = np.cross(fwd, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    x_axis /= np.linalg.norm(x_axis)
    z_axis = -fwd
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return _rotmat_to_quat(rot)


def _euler_x_quat(deg: float):
    """绕局部 X 轴旋转 deg 度的 MuJoCo 四元数 [w, x, y, z]。"""
    half = math.radians(deg) * 0.5
    return [math.cos(half), math.sin(half), 0.0, 0.0]


def _configure_rm65_spec(
    urdf_path: str,
    mesh_dir: str,
    mesh_prefix: str,
    color_rgba,
    ee_site_rgba,
    add_wrist_cam: bool = False,
    kp: float = 60.0,
    damping: float = 10.0,
    armature: float = 0.15,
) -> mujoco.MjSpec:
    """加载单台 RM65-B 为 MjSpec，配置稳定参数、配色、末端 site 及可选腕部相机。"""
    spec = mujoco.MjSpec.from_file(urdf_path)

    mesh_rename = {}
    for m in spec.meshes:
        old_name = m.name
        new_name = f"{mesh_prefix}{old_name}"
        mesh_rename[old_name] = new_name
        m.name = new_name
        if m.file:
            m.file = os.path.join(mesh_dir, os.path.basename(m.file)).replace("\\", "/")

    for g in spec.geoms:
        if g.meshname and g.meshname in mesh_rename:
            g.meshname = mesh_rename[g.meshname]
        g.rgba = list(color_rgba)
        g.group = 0
        g.contype = 0
        g.conaffinity = 0

    arm_joints = {"joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"}
    for j in spec.joints:
        j.damping = damping
        j.armature = armature
        if j.name in arm_joints:
            act = spec.add_actuator()
            act.name = f"act_{j.name}"
            act.target = j.name
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[1] = -kp
            act.biasprm[2] = -damping
            if j.limited:
                act.ctrllimited = True
                act.ctrlrange = [float(j.range[0]), float(j.range[1])]

    link6 = spec.body("link_6")
    if link6 is not None:
        site = link6.add_site()
        site.name = "ee_site"
        site.pos = [0.0, 0.0, 0.0]
        site.size = [0.011, 0.011, 0.011]
        site.rgba = list(ee_site_rgba)

        if add_wrist_cam:
            # 腕部相机挂载支架与小型外壳（位于法兰侧 +X 处，随 link_6 一起运动）
            bracket = link6.add_geom()
            bracket.name = "wrist_cam_bracket"
            bracket.type = mujoco.mjtGeom.mjGEOM_BOX
            bracket.pos = [0.036, 0.0, 0.004]
            bracket.size = [0.018, 0.012, 0.005]
            bracket.rgba = [0.22, 0.25, 0.30, 1.0]
            bracket.group = 0
            bracket.contype = 0
            bracket.conaffinity = 0

            housing = link6.add_geom()
            housing.name = "wrist_cam_housing"
            housing.type = mujoco.mjtGeom.mjGEOM_BOX
            housing.pos = [0.056, 0.0, 0.014]
            housing.size = [0.012, 0.022, 0.011]
            housing.rgba = [0.12, 0.14, 0.18, 1.0]
            housing.group = 0
            housing.contype = 0
            housing.conaffinity = 0

            lens = link6.add_geom()
            lens.name = "wrist_cam_lens"
            lens.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            lens.pos = [0.056, 0.0, 0.027]
            lens.size = [0.0075, 0.0035, 0.0]
            lens.rgba = [0.12, 0.55, 0.92, 1.0]
            lens.group = 0
            lens.contype = 0
            lens.conaffinity = 0

            # 腕部相机：位于镜头前侧，朝 +Z（灵巧手指尖与水瓶方向）微内倾观测抓取区域
            cam = link6.add_camera()
            cam.name = "wrist_cam"
            cam.pos = [0.058, 0.0, 0.036]
            cam.quat = _look_at_quat([0.058, 0.0, 0.036], [0.02, 0.0, 0.24], world_up=[1.0, 0.0, 0.0])
            cam.fovy = 58.0

    return spec


def _configure_revo2_spec(side: str) -> mujoco.MjSpec:
    """加载官方 BrainCo Revo 2 左/右手 MJCF 并配置 11 关节稳定执行器。"""
    side = "left" if str(side).lower() == "left" else "right"
    mjcf_path = os.path.join(REVO2_MJCF_DIR, f"revo2_{side}.xml")
    if not os.path.exists(mjcf_path):
        raise FileNotFoundError(f"未找到 BrainCo Revo 2 MJCF 文件: {mjcf_path}")

    spec = mujoco.MjSpec.from_file(mjcf_path)

    for m in spec.meshes:
        if m.file:
            abs_mesh = os.path.normpath(os.path.join(REVO2_MJCF_DIR, m.file))
            m.file = abs_mesh.replace("\\", "/")

    for g in spec.geoms:
        if "collision" in (g.name or ""):
            g.group = 3
            # 仅开启 Revo 2 手指/掌部碰撞网格（通道 2）与水瓶/瓶盖（通道 1）的物理接触，
            # 互不自碰撞，杜绝穿模且保持 100% 稳定零抖动
            g.contype = 2
            g.conaffinity = 1
            g.friction = [1.4, 0.015, 0.005]
            g.solref = [0.012, 1.0]
            g.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
        else:
            g.contype = 0
            g.conaffinity = 0
            g.group = 2
            if "touch" in (g.name or ""):
                g.rgba = [0.16, 0.72, 0.96, 1.0] if side == "left" else [0.96, 0.52, 0.18, 1.0]
            else:
                g.rgba = [0.18, 0.20, 0.25, 1.0]

    for j in spec.joints:
        j.damping = 0.4
        j.armature = 0.015
        act = spec.add_actuator()
        act.name = f"act_{j.name}"
        act.target = j.name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = 6.0
        act.biasprm[1] = -6.0
        act.biasprm[2] = -0.5
        # 柔顺力矩限幅（模拟 AgenticTactileVLA 电流限幅 PD，紧握 31.2mm 瓶盖不打滑且零穿模）
        act.forcelimited = True
        act.forcerange = [-1.8, 1.8]
        if j.limited:
            act.ctrllimited = True
            act.ctrlrange = [float(j.range[0]), float(j.range[1])]

    base_body = spec.body(f"{side}_hand_base_link")
    if base_body is not None:
        site = base_body.add_site()
        site.name = "grasp_site"
        # 按实测五指自然舒展等高包夹瓶盖中腰中心标定 (+68mm, ±4mm, +88mm)
        site.pos = [0.068, -0.004 if side == "left" else 0.004, 0.088]
        site.size = [0.007, 0.007, 0.007]
        site.rgba = [0.20, 0.92, 0.62, 0.95] if side == "left" else [1.0, 0.55, 0.15, 0.95]

    return spec


def _add_astra_pro_camera(world: mujoco.MjSpec, name_prefix: str, cam_name: str, pos, target):
    """在世界坐标系中放置 Orbbec Astra Pro 横条机身外观 + 标定视角相机 + 细立柱支架。"""
    body = world.worldbody.add_body()
    body.name = f"{name_prefix}_body"
    body.pos = list(pos)
    body.quat = _look_at_quat(pos, target)

    # Orbbec Astra Pro 主机横条：约 165 x 30 x 40 mm（位于镜头后侧避免遮挡相机视角）
    bar = body.add_geom()
    bar.name = f"{name_prefix}_housing"
    bar.type = mujoco.mjtGeom.mjGEOM_BOX
    bar.pos = [0.0, 0.0, 0.020]
    bar.size = [0.0825, 0.015, 0.020]
    bar.rgba = [0.10, 0.11, 0.14, 1.0]
    bar.group = 0
    bar.contype = 0
    bar.conaffinity = 0

    # 前面板暗玻璃饰条
    face = body.add_geom()
    face.name = f"{name_prefix}_front_panel"
    face.type = mujoco.mjtGeom.mjGEOM_BOX
    face.pos = [0.0, 0.0, -0.0005]
    face.size = [0.078, 0.012, 0.0015]
    face.rgba = [0.04, 0.05, 0.07, 1.0]
    face.group = 0
    face.contype = 0
    face.conaffinity = 0

    # 三枚镜头环（左 IR 投射、中 RGB、右 IR 深度）
    lens_specs = [
        ("ir_proj", -0.052, [0.35, 0.12, 0.18, 1.0]),
        ("rgb_lens", 0.000, [0.16, 0.62, 0.95, 1.0]),
        ("ir_cam", 0.052, [0.22, 0.28, 0.36, 1.0]),
    ]
    for tag, x_off, rgba in lens_specs:
        ring = body.add_geom()
        ring.name = f"{name_prefix}_{tag}"
        ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        ring.pos = [x_off, 0.0, -0.002]
        ring.size = [0.0085, 0.002, 0.0]
        ring.rgba = rgba
        ring.group = 0
        ring.contype = 0
        ring.conaffinity = 0

    # 相机节点（位于前表面前方 6 mm 处，确保绝不自遮挡）
    cam = body.add_camera()
    cam.name = cam_name
    cam.pos = [0.0, 0.0, -0.008]
    cam.quat = [1.0, 0.0, 0.0, 0.0]
    cam.fovy = ASTRA_FOVY_DEG

    # 世界系中的轻量细立柱支架（落在机身正下方偏后侧，不挡光路）
    p = np.asarray(pos, dtype=float)
    t = np.asarray(target, dtype=float)
    hdir = t[:2] - p[:2]
    hdir /= max(np.linalg.norm(hdir), 1e-6)
    pole_xy = p[:2] - 0.035 * hdir
    pole_h = max(float(p[2]) - 0.02, 0.05)

    pole = world.worldbody.add_geom()
    pole.name = f"{name_prefix}_stand_pole"
    pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pole.pos = [float(pole_xy[0]), float(pole_xy[1]), pole_h * 0.5]
    pole.size = [0.009, pole_h * 0.5, 0.0]
    pole.rgba = [0.32, 0.36, 0.42, 0.85]
    pole.group = 1
    pole.contype = 0
    pole.conaffinity = 0

    foot = world.worldbody.add_geom()
    foot.name = f"{name_prefix}_stand_foot"
    foot.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    foot.pos = [float(pole_xy[0]), float(pole_xy[1]), 0.004]
    foot.size = [0.038, 0.004, 0.0]
    foot.rgba = [0.22, 0.25, 0.30, 1.0]
    foot.group = 1
    foot.contype = 0
    foot.conaffinity = 0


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
    """
    由 (z, r_base, flute_amp, n_flutes) 截面轮廓生成平滑闭合旋转体 3D STL 网格。
    支持真实矿泉水瓶纵向竖纹（flutes）与瓶盖防滑滚花竖棱。
    """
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

    # 底盖与顶盖封口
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


def _generate_freshippo_bottle_stls() -> tuple:
    """
    按实拍「盒马 FRESHIPPO 550 mL 深层天然水」尺寸比例生成高精细 3D 网格：
      - 瓶身总高 ~204 mm，直径 63 mm，上下带 32 道竖向加强筋，中上光滑腰标区，圆弧拱形瓶肩；
      - 瓶盖直径 31.2 mm（半径 15.6 mm），高 19.5 mm，带 36 道真实防滑竖棱与顶面圆角。
    """
    body_stl = os.path.join(GEN_DIR, "freshippo_bottle_body.stl")
    cap_stl = os.path.join(GEN_DIR, "freshippo_bottle_cap.stl")

    # 瓶身轮廓 (z_m, r_m, flute_amp_m, n_flutes)
    body_profile = [
        (0.000, 0.0240, 0.0000, 0),
        (0.004, 0.0285, 0.0004, 32),
        (0.012, 0.0312, 0.0007, 32),
        (0.025, 0.0315, 0.0008, 32),
        (0.088, 0.0315, 0.0008, 32),
        (0.095, 0.0308, 0.0002, 32),  # 腰标下沿微收腰
        (0.098, 0.0308, 0.0000, 0),
        (0.143, 0.0308, 0.0000, 0),   # 腰标上沿
        (0.147, 0.0314, 0.0006, 32),
        (0.156, 0.0312, 0.0007, 32),
        (0.166, 0.0298, 0.0007, 32),  # 拱形圆弧瓶肩
        (0.175, 0.0272, 0.0006, 32),
        (0.184, 0.0232, 0.0005, 32),
        (0.192, 0.0185, 0.0003, 32),
        (0.198, 0.0152, 0.0000, 0),   # 瓶颈
        (0.205, 0.0148, 0.0000, 0),
    ]
    # 瓶盖轮廓（以瓶盖自身中心 z=0 为原点，总高 20 mm，外径 31.2 mm）
    cap_profile = [
        (-0.0100, 0.0160, 0.0002, 36),  # 防盗底裙
        (-0.0075, 0.0155, 0.0004, 36),
        (0.0065,  0.0155, 0.0004, 36),  # 防滑滚花主体
        (0.0085,  0.0148, 0.0002, 36),  # 顶部圆角
        (0.0098,  0.0132, 0.0000, 0),
    ]
    _build_revolved_stl(body_stl, body_profile, n_theta=72)
    _build_revolved_stl(cap_stl, cap_profile, n_theta=72)
    return body_stl, cap_stl


def _add_unitree_l2(world: mujoco.MjSpec):
    """挂载 Unitree 4D LiDAR L2 真实开源 STL 模型、底座与扫描原点 site。"""
    if not os.path.exists(UNITREE_L2_STL):
        raise FileNotFoundError(
            f"未找到 Unitree L2 STL 模型: {UNITREE_L2_STL}\n"
            "请确认已克隆 https://github.com/markgol/l2lidar_node 到 assets/unitree_l2/"
        )

    # 注册 STL 网格（已核实原文件单位为米：74.9 x 74.9 x 63.5 mm，无需缩放）
    l2_mesh = world.add_mesh()
    l2_mesh.name = "unitree_l2_mesh"
    l2_mesh.file = UNITREE_L2_STL.replace("\\", "/")

    # L2 桌面倾斜安装座
    pedestal = world.worldbody.add_geom()
    pedestal.name = "unitree_l2_pedestal"
    pedestal.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pedestal.pos = [L2_MOUNT_POS[0], L2_MOUNT_POS[1], L2_MOUNT_POS[2] * 0.5]
    pedestal.size = [0.044, L2_MOUNT_POS[2] * 0.5, 0.0]
    pedestal.rgba = [0.24, 0.28, 0.34, 1.0]
    pedestal.group = 1
    pedestal.contype = 0
    pedestal.conaffinity = 0

    # Unitree L2 机身（绕 -X 倾斜 25°，使 +Z 扫描半球朝 +Y 覆盖水瓶与双臂）
    l2_body = world.worldbody.add_body()
    l2_body.name = "unitree_l2_body"
    l2_body.pos = list(L2_MOUNT_POS)
    l2_body.quat = _euler_x_quat(-L2_TILT_DEG)

    l2_geom = l2_body.add_geom()
    l2_geom.name = "unitree_l2_housing"
    l2_geom.type = mujoco.mjtGeom.mjGEOM_MESH
    l2_geom.meshname = "unitree_l2_mesh"
    l2_geom.rgba = [0.16, 0.18, 0.22, 1.0]
    l2_geom.group = 0
    l2_geom.contype = 0
    l2_geom.conaffinity = 0

    # 顶部光学窗口发光提示环（便于在三维视口一眼辨认雷达位置）
    l2_accent = l2_body.add_geom()
    l2_accent.name = "unitree_l2_accent_ring"
    l2_accent.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    l2_accent.pos = [0.0, 0.0, 0.036]
    l2_accent.size = [0.0365, 0.0025, 0.0]
    l2_accent.rgba = [0.10, 0.85, 0.65, 1.0]
    l2_accent.group = 0
    l2_accent.contype = 0
    l2_accent.conaffinity = 0

    # 激光雷达虚拟发射原点（位于 L2 球顶光学中心 z = 45 mm）
    l2_site = l2_body.add_site()
    l2_site.name = "unitree_l2_site"
    l2_site.pos = [0.0, 0.0, 0.045]
    l2_site.size = [0.008, 0.008, 0.008]
    l2_site.rgba = [0.10, 0.95, 0.55, 0.95]


def apply_ready_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """将双臂设置到面向交接区水瓶的预备协作姿态，并同步执行器控制目标。"""
    mujoco.mj_resetData(model, data)
    for jname, qval in DEFAULT_READY_QPOS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = model.jnt_qposadr[jid]
            data.qpos[qadr] = float(qval)
            # 同步对应执行器 ctrl（如 rm65_a_joint_1 -> rm65_a_act_joint_1）
            parts = jname.split("_joint_")
            if len(parts) == 2:
                aname = f"{parts[0]}_act_joint_{parts[1]}"
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid >= 0:
                    data.ctrl[aid] = float(qval)
    mujoco.mj_forward(model, data)


def build_dual_rm65_scene(output_xml: str = SCENE_XML_PATH) -> str:
    """构建并保存双 RM65-B + 双 Revo 2 + 双 Astra Pro + Unitree L2 完整 MuJoCo 场景。"""
    os.makedirs(GEN_DIR, exist_ok=True)
    rm_urdf = _prepare_urdf_for_mujoco(RM65_URDF_SRC, RM65_MESH_DIR, RM65_DUAL_URDF_TMP)

    world = mujoco.MjSpec()
    world.modelname = "dual_rm65_revo2_astra_l2"
    world.compiler.degree = False
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.gravity = [0.0, 0.0, 0.0]

    # 确保离屏渲染缓冲足够容纳 640x480 及更高分辨率
    world.visual.global_.offwidth = 1280
    world.visual.global_.offheight = 960

    # 灯光布置
    light1 = world.worldbody.add_light()
    light1.pos = [0.0, -1.2, 1.9]
    light1.dir = [0.0, 0.6, -1.0]
    light1.diffuse = [0.85, 0.85, 0.85]

    light2 = world.worldbody.add_light()
    light2.pos = [0.8, 1.0, 1.6]
    light2.dir = [-0.4, -0.5, -1.0]
    light2.diffuse = [0.45, 0.48, 0.52]

    light3 = world.worldbody.add_light()
    light3.pos = [-0.8, 0.6, 1.4]
    light3.dir = [0.4, -0.3, -1.0]
    light3.diffuse = [0.35, 0.35, 0.40]

    # 实验台桌面 (Z = 0，宽 2.10 m 适配 1.20 m 双臂间距)
    table = world.worldbody.add_geom()
    table.name = "work_table"
    table.type = mujoco.mjtGeom.mjGEOM_BOX
    table.pos = [0.0, 0.10, -0.02]
    table.size = [1.05, 0.65, 0.02]
    table.rgba = [0.22, 0.25, 0.30, 1.0]
    table.group = 0

    # 双臂底座标识圆盘
    pad_a = world.worldbody.add_geom()
    pad_a.name = "pad_rm65_a"
    pad_a.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pad_a.pos = [RM65_A_BASE_POS[0], RM65_A_BASE_POS[1], 0.001]
    pad_a.size = [0.135, 0.001, 0.0]
    pad_a.rgba = [0.20, 0.78, 0.62, 0.55]
    pad_a.group = 1
    pad_a.contype = 0
    pad_a.conaffinity = 0

    pad_b = world.worldbody.add_geom()
    pad_b.name = "pad_rm65_b"
    pad_b.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pad_b.pos = [RM65_B_BASE_POS[0], RM65_B_BASE_POS[1], 0.001]
    pad_b.size = [0.135, 0.001, 0.0]
    pad_b.rgba = [0.30, 0.58, 0.94, 0.55]
    pad_b.group = 1
    pad_b.contype = 0
    pad_b.conaffinity = 0

    # 交接区标线垫板（位于双臂中间偏前 (0.0, 0.22, 0.0)）
    mat_bg = world.worldbody.add_geom()
    mat_bg.name = "handover_zone_mat"
    mat_bg.type = mujoco.mjtGeom.mjGEOM_BOX
    mat_bg.pos = [BOTTLE_POS[0], BOTTLE_POS[1], 0.001]
    mat_bg.size = [0.16, 0.12, 0.001]
    mat_bg.rgba = [0.16, 0.19, 0.24, 1.0]
    mat_bg.group = 1
    mat_bg.contype = 0
    mat_bg.conaffinity = 0

    # 交接区四边亮黄标线
    border_specs = [
        ("north", [BOTTLE_POS[0], BOTTLE_POS[1] + 0.116, 0.0022], [0.16, 0.004, 0.0005]),
        ("south", [BOTTLE_POS[0], BOTTLE_POS[1] - 0.116, 0.0022], [0.16, 0.004, 0.0005]),
        ("east",  [BOTTLE_POS[0] + 0.156, BOTTLE_POS[1], 0.0022], [0.004, 0.12, 0.0005]),
        ("west",  [BOTTLE_POS[0] - 0.156, BOTTLE_POS[1], 0.0022], [0.004, 0.12, 0.0005]),
    ]
    for side_tag, bpos, bsize in border_specs:
        strip = world.worldbody.add_geom()
        strip.name = f"handover_line_{side_tag}"
        strip.type = mujoco.mjtGeom.mjGEOM_BOX
        strip.pos = bpos
        strip.size = bsize
        strip.rgba = [0.95, 0.78, 0.16, 0.95]
        strip.group = 1
        strip.contype = 0
        strip.conaffinity = 0

    # 按实拍「盒马 FRESHIPPO 550 mL 深层天然水」生成的 3D 网格 + 真实碰撞体 + 可旋转活瓶盖
    bottle_body_stl, bottle_cap_stl = _generate_freshippo_bottle_stls()
    m_bbody = world.add_mesh()
    m_bbody.name = "freshippo_bottle_body_mesh"
    m_bbody.file = bottle_body_stl.replace("\\", "/")

    m_bcap = world.add_mesh()
    m_bcap.name = "freshippo_bottle_cap_mesh"
    m_bcap.file = bottle_cap_stl.replace("\\", "/")

    bottle = world.worldbody.add_body()
    bottle.name = "water_bottle"
    bottle.pos = list(BOTTLE_POS)

    def _add_bottle_cyl(parent, name, z_center, radius, half_h, rgba, collide=False, group=0):
        g = parent.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.pos = [0.0, 0.0, z_center]
        g.size = [radius, half_h, 0.0]
        g.rgba = list(rgba)
        g.group = group
        if collide:
            g.contype = 1
            g.conaffinity = 2
            g.friction = [1.5, 0.02, 0.008]
            g.solref = [0.012, 1.0]
            g.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
        else:
            g.contype = 0
            g.conaffinity = 0
        return g

    # 1. 盒马 550 mL 竖纹透明 PET 瓶身外观网格 + 内部水柱
    b_vis = bottle.add_geom()
    b_vis.name = "bottle_body"
    b_vis.type = mujoco.mjtGeom.mjGEOM_MESH
    b_vis.meshname = "freshippo_bottle_body_mesh"
    b_vis.rgba = [0.84, 0.94, 0.90, 0.52]  # 通透微青透明 PET 质感
    b_vis.group = 0
    b_vis.contype = 0
    b_vis.conaffinity = 0

    # 内部透明浅青水体（高约 15 cm）
    _add_bottle_cyl(bottle, "bottle_water_fill", 0.078, 0.0285, 0.068, [0.70, 0.88, 0.86, 0.35], collide=False)

    # 盒马 FRESHIPPO 淡薄荷绿不透明环绕腰标（z = 98~143 mm，兼顾视觉与 L2 漫反射！）
    _add_bottle_cyl(bottle, "bottle_label", 0.1205, 0.0314, 0.0225, [0.76, 0.90, 0.78, 1.0], collide=False)
    _add_bottle_cyl(bottle, "bottle_label_ring", 0.1205, 0.0317, 0.0045, [0.56, 0.78, 0.65, 1.0], collide=False)

    # 薄荷绿防盗颈圈
    _add_bottle_cyl(bottle, "bottle_collar", 0.203, 0.0162, 0.0022, [0.42, 0.84, 0.68, 1.0], collide=False)

    # 瓶身与瓶肩隐藏平滑碰撞体（group=3，与 Revo 2 手指碰撞通道 2 交互，零穿模）
    _add_bottle_cyl(bottle, "bottle_col_body", 0.080, 0.0315, 0.078, [0.5, 0.8, 0.7, 0.3], collide=True, group=3)
    _add_bottle_cyl(bottle, "bottle_col_shoulder1", 0.168, 0.0285, 0.011, [0.5, 0.8, 0.7, 0.3], collide=True, group=3)
    _add_bottle_cyl(bottle, "bottle_col_shoulder2", 0.186, 0.0215, 0.009, [0.5, 0.8, 0.7, 0.3], collide=True, group=3)
    _add_bottle_cyl(bottle, "bottle_col_neck", 0.200, 0.0150, 0.007, [0.5, 0.8, 0.7, 0.3], collide=True, group=3)

    # 2. 独立可旋转且随螺纹抬升的「薄荷绿活瓶盖」（直径 31.2 mm，高 20 mm，顶面 z=0.226 m）
    cap_body = bottle.add_body()
    cap_body.name = "bottle_cap_body"
    cap_body.pos = [0.0, 0.0, 0.216]

    j_spin = cap_body.add_joint()
    j_spin.name = "bottle_cap_spin"
    j_spin.type = mujoco.mjtJoint.mjJNT_HINGE
    j_spin.axis = [0.0, 0.0, 1.0]
    j_spin.limited = True
    j_spin.range = [0.0, 25.1327]  # 初始为拧紧状态（0°），仅允许逆时针拧开（0~4 圈）
    j_spin.damping = 0.0025
    j_spin.armature = 0.0003
    j_spin.frictionloss = 0.0018  # 适配 31.2mm 瓶盖力臂的真实轻螺纹阻尼：夹紧可顺畅旋拧，松手脱离不倒转回弹！

    j_lift = cap_body.add_joint()
    j_lift.name = "bottle_cap_lift"
    j_lift.type = mujoco.mjtJoint.mjJNT_SLIDE
    j_lift.axis = [0.0, 0.0, 1.0]
    j_lift.limited = True
    j_lift.range = [0.0, 0.015]
    j_lift.damping = 0.05
    j_lift.armature = 0.0005

    # 瓶盖滚花 3D 外观网格（薄荷青绿，与实拍盒马瓶盖一致！）
    c_vis = cap_body.add_geom()
    c_vis.name = "bottle_cap"
    c_vis.type = mujoco.mjtGeom.mjGEOM_MESH
    c_vis.meshname = "freshippo_bottle_cap_mesh"
    c_vis.rgba = [0.40, 0.84, 0.67, 1.0]
    c_vis.group = 0
    c_vis.contype = 0
    c_vis.conaffinity = 0
    c_vis.mass = 0.015

    # 瓶盖实体碰撞圆柱（group=3，与 Revo 2 手指碰撞通道 2 交互，高摩擦不打滑）
    _add_bottle_cyl(cap_body, "bottle_cap_col", 0.0, 0.0158, 0.0098, [0.4, 0.84, 0.67, 0.3], collide=True, group=3)

    # 瓶盖侧面醒目白色竖条（便于肉眼和侧视相机看清瓶盖真实旋转圈数）
    mark = cap_body.add_geom()
    mark.name = "bottle_cap_spin_marker"
    mark.type = mujoco.mjtGeom.mjGEOM_BOX
    mark.pos = [0.0158, 0.0, 0.0]
    mark.size = [0.0010, 0.0016, 0.0085]
    mark.rgba = [0.98, 0.98, 0.98, 1.0]
    mark.group = 0
    mark.contype = 0
    mark.conaffinity = 0

    cap_site = cap_body.add_site()
    cap_site.name = "bottle_cap_site"
    cap_site.pos = [0.0, 0.0, 0.010]
    cap_site.size = [0.005, 0.005, 0.005]
    cap_site.rgba = [1.0, 0.86, 0.12, 0.95]

    # 螺纹耦合约束：瓶盖每逆时针转 2π rad（1 圈），严格按螺纹沿 +Z 旋升 4.0 mm（不旋转无法硬拔！）
    eq_thread = world.add_equality()
    eq_thread.name = "bottle_cap_thread"
    eq_thread.type = mujoco.mjtEq.mjEQ_JOINT
    eq_thread.name1 = "bottle_cap_lift"
    eq_thread.name2 = "bottle_cap_spin"
    eq_thread.solref = [0.004, 1.0]
    eq_thread.solimp = [0.96, 0.995, 0.0005, 0.5, 2.0]
    eq_thread.data[0] = 0.0
    eq_thread.data[1] = 0.004 / (2.0 * math.pi)
    eq_thread.data[2] = 0.0
    eq_thread.data[3] = 0.0
    eq_thread.data[4] = 0.0

    # 全局总览相机（拉远以一眼看全 1.20 m 间距与竖直双臂全高）
    cam_over = world.worldbody.add_camera()
    cam_over.name = "overview_cam"
    cam_over.pos = [0.0, -1.85, 1.10]
    cam_over.quat = _look_at_quat([0.0, -1.85, 1.10], [0.0, 0.08, 0.42])
    cam_over.fovy = 50.0

    # 2 台外置 Orbbec Astra Pro（FILIC 交叉摆位 + 49.5° fovy + 外观机身）
    _add_astra_pro_camera(
        world,
        name_prefix="astra_front",
        cam_name="astra_front_cam",
        pos=ASTRA_FRONT_POS,
        target=BOTTLE_CAP_WORLD,
    )
    _add_astra_pro_camera(
        world,
        name_prefix="astra_side",
        cam_name="astra_side_cam",
        pos=ASTRA_SIDE_POS,
        target=BOTTLE_CAP_WORLD,
    )

    # Unitree 4D LiDAR L2 真实 STL 模型与扫描原点
    _add_unitree_l2(world)

    # 左臂 RM65-A（浅银灰，持瓶侧）+ Revo 2 左手 + 1 路腕部相机 rm65_a_wrist_cam
    rm_a_spec = _configure_rm65_spec(
        urdf_path=rm_urdf,
        mesh_dir=RM65_MESH_DIR,
        mesh_prefix="rm65_a_",
        color_rgba=[0.78, 0.81, 0.85, 1.0],
        ee_site_rgba=[0.18, 0.90, 0.52, 0.95],
        add_wrist_cam=True,
        kp=60.0,
        damping=10.0,
        armature=0.15,
    )
    revo2_left = _configure_revo2_spec(side="left")
    link6_a = rm_a_spec.body("link_6")
    if link6_a is not None:
        hand_frame_a = link6_a.add_frame()
        hand_frame_a.pos = [0.0, 0.0, 0.0]
        rm_a_spec.attach(revo2_left, prefix="revo2_", frame=hand_frame_a)

    frame_a = world.worldbody.add_frame()
    frame_a.pos = list(RM65_A_BASE_POS)
    world.attach(rm_a_spec, prefix="rm65_a_", frame=frame_a)

    # 右臂 RM65-B（珠光白蓝，拧盖侧）+ Revo 2 右手（不装腕部相机）
    rm_b_spec = _configure_rm65_spec(
        urdf_path=rm_urdf,
        mesh_dir=RM65_MESH_DIR,
        mesh_prefix="rm65_b_",
        color_rgba=[0.88, 0.93, 0.99, 1.0],
        ee_site_rgba=[0.25, 0.62, 1.0, 0.95],
        add_wrist_cam=False,
        kp=60.0,
        damping=10.0,
        armature=0.15,
    )
    revo2_right = _configure_revo2_spec(side="right")
    link6_b = rm_b_spec.body("link_6")
    if link6_b is not None:
        hand_frame_b = link6_b.add_frame()
        hand_frame_b.pos = [0.0, 0.0, 0.0]
        rm_b_spec.attach(revo2_right, prefix="revo2_", frame=hand_frame_b)

    frame_b = world.worldbody.add_frame()
    frame_b.pos = list(RM65_B_BASE_POS)
    world.attach(rm_b_spec, prefix="rm65_b_", frame=frame_b)

    # 编译并导出 XML
    world.compile()
    xml_str = world.to_xml()
    with open(output_xml, "w", encoding="utf-8") as f:
        f.write(xml_str)

    # 二次从文件加载验证
    model_check = mujoco.MjModel.from_xml_path(output_xml)
    cam_list = [
        mujoco.mj_id2name(model_check, mujoco.mjtObj.mjOBJ_CAMERA, i)
        for i in range(model_check.ncam)
    ]
    print(
        f"[双 RM65 场景生成成功] {output_xml}\n"
        f"  njnt={model_check.njnt}, nu={model_check.nu}, nbody={model_check.nbody}, "
        f"nsite={model_check.nsite}, ncam={model_check.ncam} {cam_list}"
    )
    return output_xml


def _classify_hit(gname: str, bname: str) -> str:
    """结合 geom 名与所属 body 名归类射线命中对象（兼容 URDF 无名视觉 geom）。"""
    g = gname or ""
    b = bname or ""
    if g.startswith("bottle_") or b in ("water_bottle", "bottle_cap_body"):
        return "bottle"
    if g.startswith("rm65_a_revo2_") or b.startswith("rm65_a_revo2_"):
        return "rm65_a_hand"
    if g.startswith("rm65_b_revo2_") or b.startswith("rm65_b_revo2_"):
        return "rm65_b_hand"
    if g.startswith("rm65_a_") or b.startswith("rm65_a_"):
        return "rm65_a_arm"
    if g.startswith("rm65_b_") or b.startswith("rm65_b_"):
        return "rm65_b_arm"
    if g == "work_table" or g.startswith("handover_") or g.startswith("pad_"):
        return "table"
    return "other"


def _min_cloud_distance(pts_a: np.ndarray, pts_b: np.ndarray):
    """计算两组 3D 点云间的最小欧氏距离（米）；若任一组为空返回 None。"""
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return None
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    return float(np.min(dists))


def simulate_l2_lidar_scan(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    n_az: int = 72,
    n_el: int = 16,
    min_range: float = 0.05,
    max_range: float = 30.0,
):
    """
    基于 mujoco.mj_ray 模拟 Unitree 4D LiDAR L2 半球扫描：
      - 水平视场：360° (n_az 线)
      - 垂直仰角：-6° ~ +90° (n_el 线)
      - 忽略 5 cm 盲区内回波与雷达自身壳体
    返回命中的 3D 点云（世界系）、分类统计，以及最小手-瓶与双臂间距。
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "unitree_l2_site")
    if site_id < 0:
        raise ValueError("模型中未找到 unitree_l2_site")
    l2_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "unitree_l2_body")

    origin = np.array(data.site_xpos[site_id], dtype=np.float64)
    rot = np.array(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)

    # 命中 group 0（臂/瓶/台面）和 group 2（Revo 2 视觉手部网格），跳过隐藏碰撞 group 3
    geomgroup = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
    geomid_out = np.zeros(1, dtype=np.int32)

    az_vals = np.linspace(0.0, 2.0 * math.pi, int(n_az), endpoint=False)
    el_vals = np.linspace(math.radians(-6.0), math.radians(90.0), int(n_el))

    points = []
    ranges = []
    geom_ids = []
    categories = []
    hit_counts = {
        "bottle": 0,
        "rm65_a_arm": 0,
        "rm65_a_hand": 0,
        "rm65_b_arm": 0,
        "rm65_b_hand": 0,
        "table": 0,
        "other": 0,
    }

    for el in el_vals:
        cos_el = math.cos(el)
        sin_el = math.sin(el)
        for az in az_vals:
            vec_local = np.array([cos_el * math.cos(az), cos_el * math.sin(az), sin_el], dtype=np.float64)
            vec_world = rot @ vec_local
            dist = mujoco.mj_ray(
                model,
                data,
                origin,
                vec_world,
                geomgroup,
                1,
                int(l2_body_id),
                geomid_out,
            )
            gid = int(geomid_out[0])
            if gid >= 0 and min_range <= dist <= max_range:
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                bid = int(model.geom_bodyid[gid])
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                cat = _classify_hit(gname, bname)
                points.append(origin + dist * vec_world)
                ranges.append(float(dist))
                geom_ids.append(gid)
                categories.append(cat)
                hit_counts[cat] = hit_counts.get(cat, 0) + 1

    pts_arr = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rng_arr = np.asarray(ranges, dtype=np.float64)
    gid_arr = np.asarray(geom_ids, dtype=np.int32)
    cats_arr = np.asarray(categories, dtype=object)

    bottle_pts = pts_arr[cats_arr == "bottle"] if len(pts_arr) else np.empty((0, 3))
    hand_a_pts = pts_arr[cats_arr == "rm65_a_hand"] if len(pts_arr) else np.empty((0, 3))
    hand_b_pts = pts_arr[cats_arr == "rm65_b_hand"] if len(pts_arr) else np.empty((0, 3))
    arm_a_all = (
        pts_arr[(cats_arr == "rm65_a_arm") | (cats_arr == "rm65_a_hand")]
        if len(pts_arr)
        else np.empty((0, 3))
    )
    arm_b_all = (
        pts_arr[(cats_arr == "rm65_b_arm") | (cats_arr == "rm65_b_hand")]
        if len(pts_arr)
        else np.empty((0, 3))
    )

    min_ha_bottle = _min_cloud_distance(hand_a_pts, bottle_pts)
    min_hb_bottle = _min_cloud_distance(hand_b_pts, bottle_pts)
    valid_hb = [d for d in (min_ha_bottle, min_hb_bottle) if d is not None]
    min_hand_bottle = min(valid_hb) if valid_hb else None
    min_arm_a_b = _min_cloud_distance(arm_a_all, arm_b_all)

    return {
        "origin_world": origin,
        "total_rays": int(n_az) * int(n_el),
        "points": pts_arr,
        "distances": rng_arr,
        "geom_ids": gid_arr,
        "categories": categories,
        "hit_counts": hit_counts,
        "min_hand_a_to_bottle_m": min_ha_bottle,
        "min_hand_b_to_bottle_m": min_hb_bottle,
        "min_hand_to_bottle_m": min_hand_bottle,
        "min_arm_a_to_arm_b_m": min_arm_a_b,
    }


def run_selftest(output_xml: str = SCENE_XML_PATH) -> bool:
    """生成场景、运行 100 步物理稳定测试、离屏渲染 4 路相机并验证 L2 射线扫描。"""
    xml_path = build_dual_rm65_scene(output_xml=output_xml)
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    apply_ready_pose(model, data)

    # 1. 100 步物理稳定测试
    for step in range(100):
        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            raise RuntimeError(f"第 {step} 步出现 NaN/Inf！")
    max_qvel = float(np.max(np.abs(data.qvel)))
    print(f"[物理稳定自检通过] 100 步无 NaN/Inf，max|qvel|={max_qvel:.5f} rad/s")

    # 2. 打印关键末端与传感器位置以便核对空间布局
    for sname in (
        "rm65_a_ee_site",
        "rm65_a_revo2_grasp_site",
        "rm65_b_ee_site",
        "rm65_b_revo2_grasp_site",
        "bottle_cap_site",
        "unitree_l2_site",
    ):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        if sid >= 0:
            p = data.site_xpos[sid]
            print(f"  site {sname:26s}: ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")

    # 3. 离屏渲染全部 4 路相机 (640x480) 确认非全黑
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        for cname in CAMERA_NAMES:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
            if cid < 0:
                raise RuntimeError(f"缺少相机: {cname}")
            renderer.update_scene(data, camera=cname)
            rgb = renderer.render()
            mean_val = float(np.mean(rgb))
            std_val = float(np.std(rgb))
            max_val = int(np.max(rgb))
            if max_val == 0 or mean_val < 2.0 or std_val < 1.0:
                raise RuntimeError(
                    f"相机 {cname} 画面异常（疑似全黑/纯色）：mean={mean_val:.2f}, std={std_val:.2f}, max={max_val}"
                )
            print(
                f"  [相机OK] {cname:18s} shape={rgb.shape} "
                f"mean={mean_val:6.2f} std={std_val:6.2f} max={max_val:3d}"
            )
    finally:
        renderer.close()

    # 4. Unitree L2 虚拟激光扫描自检
    scan = simulate_l2_lidar_scan(model, data, n_az=72, n_el=16)
    hc = scan["hit_counts"]
    print(
        f"[L2 虚拟扫描完成] total_rays={scan['total_rays']}, valid_hits={len(scan['points'])}, "
        f"hits={hc}"
    )
    print(
        f"  min_hand_a_to_bottle={scan['min_hand_a_to_bottle_m']}, "
        f"min_hand_b_to_bottle={scan['min_hand_b_to_bottle_m']}, "
        f"min_arm_a_to_arm_b={scan['min_arm_a_to_arm_b_m']}"
    )

    if hc["bottle"] == 0:
        raise RuntimeError("L2 虚拟激光未能命中水瓶！")
    if (hc["rm65_a_arm"] + hc["rm65_a_hand"]) == 0:
        raise RuntimeError("L2 虚拟激光未能命中左臂 RM65-A！")
    if (hc["rm65_b_arm"] + hc["rm65_b_hand"]) == 0:
        raise RuntimeError("L2 虚拟激光未能命中右臂 RM65-B！")

    print("[全部自检通过] 4 路相机非全黑 + 100 步物理稳定 + Unitree L2 命中水瓶与双臂！")
    return True


def launch_viewer(output_xml: str = SCENE_XML_PATH) -> None:
    """启动交互式 MuJoCo 预览窗口（按 [ / ] 切换 4 路相机视角）。"""
    import mujoco.viewer

    if not os.path.exists(output_xml):
        build_dual_rm65_scene(output_xml=output_xml)
    model = mujoco.MjModel.from_xml_path(output_xml)
    data = mujoco.MjData(model)
    apply_ready_pose(model, data)

    print("[交互预览启动] 按 '[' / ']' 切换相机：overview_cam / rm65_a_wrist_cam / astra_front_cam / astra_side_cam")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.08, 0.42]
        viewer.cam.distance = 2.25
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -22.0
        while viewer.is_running():
            t0 = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


def main():
    parser = argparse.ArgumentParser(
        description="双 RM65-B + 双 Revo 2 + 双 Astra Pro + Unitree L2 MuJoCo 场景构建器"
    )
    parser.add_argument("--output", default=SCENE_XML_PATH, help="输出 XML 路径")
    parser.add_argument("--selftest", action="store_true", help="构建场景并执行物理/渲染/L2 全链路自检")
    parser.add_argument("--view", action="store_true", help="启动交互式 MuJoCo 窗口查看场景")
    args = parser.parse_args()

    if args.selftest:
        run_selftest(output_xml=args.output)
    elif args.view:
        build_dual_rm65_scene(output_xml=args.output)
        launch_viewer(output_xml=args.output)
    else:
        build_dual_rm65_scene(output_xml=args.output)


if __name__ == "__main__":
    main()
