#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm + RM65-B 双臂 MuJoCo 数字孪生场景生成器
---------------------------------------------------------------------------
说明：
  - 完全只读读取根目录 nexarm_description/urdf/nexarm.urdf 与
    digital_twin/assets/rm_models/RM65/urdf/RM65-B/urdf/RM65-B.urdf，
    绝不修改任何原始文件。
  - 在 digital_twin/generated/ 中生成 MuJoCo 兼容的中间 URDF 与合并场景
    scene_dual_arm.xml（包含左侧 NexArm、右侧 RM65-B、桌面、带瓶盖水瓶、
    以及全局/桌面/腕部虚拟相机）。
"""

import json
import math
import os
import re
import xml.etree.ElementTree as ET

import mujoco

DT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(DT_DIR)
GEN_DIR = os.path.join(DT_DIR, "generated")
CONFIG_DIR = os.path.join(DT_DIR, "config")
DEFAULT_ACTIVE_LIMITS_PATH = os.path.join(CONFIG_DIR, "nexarm_limits_active.json")
ORIGINAL_BACKUP_LIMITS_PATH = os.path.join(CONFIG_DIR, "nexarm_limits_original_backup.json")

NEXARM_URDF_SRC = os.path.join(ROOT_DIR, "nexarm_description", "urdf", "nexarm.urdf")
NEXARM_MESH_DIR = os.path.join(ROOT_DIR, "nexarm_description", "meshes")

RM65_URDF_SRC = os.path.join(
    DT_DIR, "assets", "rm_models", "RM65", "urdf", "RM65-B", "urdf", "RM65-B.urdf"
)
RM65_MESH_DIR = os.path.join(
    DT_DIR, "assets", "rm_models", "RM65", "urdf", "RM65-B", "meshes"
)

REVO2_MJCF_DIR = os.path.join(
    DT_DIR, "assets", "revo2", "brainco-description", "revo2_system", "mjcf"
)

SCENE_XML_PATH = os.path.join(GEN_DIR, "scene_dual_arm.xml")

# 双臂在世界坐标系中的底座摆放位置（米）
NEXARM_BASE_POS = (-0.50, 0.0, 0.0)
RM65_BASE_POS = (0.25, 0.0, 0.0)
# 水瓶默认摆放在 RM65 底座前侧（RM65 J2/J3 正转时末端向 -X 倾斜，故放在 RM65 的 -X 方向）
BOTTLE_DEFAULT_POS = (RM65_BASE_POS[0] - 0.34, 0.14, 0.0)


def _prepare_urdf_for_mujoco(
    src_urdf: str,
    mesh_dir: str,
    dst_urdf: str,
    fix_zero_limit_prismatic: bool = False,
) -> str:
    """生成 MuJoCo 可直接解析的临时 URDF 副本（不改动任何原文件）。"""
    with open(src_urdf, "r", encoding="utf-8") as f:
        text = f.read()

    # 将 package://xxx/meshes/foo.STL 替换为裸文件名 foo.STL（配合 compiler meshdir）
    text = re.sub(r'filename="package://[^/]+/meshes/([^"]+)"', r'filename="\1"', text)

    root = ET.fromstring(text)

    if fix_zero_limit_prismatic:
        for joint in root.findall("joint"):
            if joint.attrib.get("type") == "prismatic":
                lim = joint.find("limit")
                if lim is not None:
                    lo = float(lim.attrib.get("lower", "0"))
                    hi = float(lim.attrib.get("upper", "0"))
                    if abs(hi - lo) < 1e-6:
                        joint.attrib["type"] = "fixed"

    # 注入 <mujoco><compiler .../></mujoco>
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


def _xyaxes_to_quat(x_axis, y_axis):
    """将相机 xyaxes (右轴 x, 上轴 y) 转为 MuJoCo 四元数 [w, x, y, z]。"""
    import numpy as np
    x = np.array(x_axis, dtype=float)
    x /= np.linalg.norm(x)
    y = np.array(y_axis, dtype=float)
    y = y - np.dot(y, x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    r = np.column_stack([x, y, z])
    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, r.ravel())
    return q.tolist()


def _configure_arm_spec(
    urdf_path: str,
    mesh_dir: str,
    joint_names,
    ee_body_name: str,
    ee_site_name: str,
    ee_site_rgba,
    mesh_prefix: str,
    color_rgba,
    add_wrist_cam: bool = False,
    kp: float = 20.0,
    damping: float = 3.0,
    armature: float = 0.05,
    joint_limits_deg=None,
    actuator_name_map=None,
    limit_alias_map=None,
) -> mujoco.MjSpec:
    """加载单臂 URDF 为 MjSpec，设置关节阻尼、位置执行器、末端 site 和配色。"""
    spec = mujoco.MjSpec.from_file(urdf_path)

    # 给 mesh 名称加前缀并转为绝对路径，避免两台机械臂的 STL 目录/名称冲突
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
        # 区分两台机械臂的视觉颜色，并保留轻微光泽
        g.rgba = list(color_rgba)
        # 仅保留视觉网格与必要碰撞，避免原始高面数 STL 自碰撞抖动
        g.contype = 0
        g.conaffinity = 0

    for j in spec.joints:
        j.damping = damping
        j.armature = armature
        lim_key = j.name
        if limit_alias_map and j.name in limit_alias_map:
            alias = limit_alias_map[j.name]
            if joint_limits_deg and alias in joint_limits_deg:
                lim_key = alias
        if joint_limits_deg and lim_key in joint_limits_deg:
            lo_d, hi_d = joint_limits_deg[lim_key]
            j.limited = True
            j.range = [math.radians(float(lo_d)), math.radians(float(hi_d))]
        if j.name in joint_names:
            act = spec.add_actuator()
            act.name = (
                actuator_name_map[j.name]
                if (actuator_name_map and j.name in actuator_name_map)
                else f"act_{j.name}"
            )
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

    ee_body = spec.body(ee_body_name)
    if ee_body is not None:
        site = ee_body.add_site()
        site.name = ee_site_name
        site.pos = [0.0, 0.0, 0.0]
        site.size = [0.012, 0.012, 0.012]
        site.rgba = list(ee_site_rgba)

        if add_wrist_cam:
            cam = ee_body.add_camera()
            cam.name = "wrist_cam"
            cam.pos = [0.05, 0.0, 0.03]
            cam.quat = _xyaxes_to_quat([0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
            cam.fovy = 58.0

    return spec


def _configure_revo2_spec(side: str = "right") -> mujoco.MjSpec:
    """加载 BrainCo Revo 2 官方 MJCF 灵巧手，修正绝对网格路径并配置 11 关节执行器。"""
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
        g.contype = 0
        g.conaffinity = 0
        if "collision" in (g.name or ""):
            g.group = 3
        else:
            g.group = 2
            if "touch" in (g.name or ""):
                g.rgba = [0.18, 0.68, 0.96, 1.0]  # 指尖触觉贴片：科技蓝
            else:
                g.rgba = [0.18, 0.20, 0.25, 1.0]  # 灵巧手主体：深钛灰黑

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
        act.gainprm[0] = 3.0
        act.biasprm[1] = -3.0
        act.biasprm[2] = -0.4
        if j.limited:
            act.ctrllimited = True
            act.ctrlrange = [float(j.range[0]), float(j.range[1])]

    base_body = spec.body(f"{side}_hand_base_link")
    if base_body is not None:
        site = base_body.add_site()
        site.name = "grasp_site"
        site.pos = [0.04, 0.0, 0.11]
        site.size = [0.009, 0.009, 0.009]
        site.rgba = [1.0, 0.55, 0.15, 0.95]

    return spec


def load_nexarm_limits_config(limits_path: str = DEFAULT_ACTIVE_LIMITS_PATH):
    """加载 NexArm 关节活动范围配置文件，返回 (joints_deg, zero_offset_deg, start_pose_deg, joint_signs)。"""
    if limits_path and os.path.exists(limits_path):
        with open(limits_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        z_off = raw.get("zero_offset_deg", {})
        s_pose = raw.get("start_pose_deg", z_off)
        signs = raw.get("joint_signs", [-1.0, -1.0, -1.0, 1.0, -1.0])
        return raw.get("joints_deg", {}), z_off, s_pose, signs
    return {}, {}, {}, [-1.0, -1.0, -1.0, 1.0, -1.0]


def load_nexarm_j6_mapping(limits_path: str = DEFAULT_ACTIVE_LIMITS_PATH):
    """加载 NexArm J6 -> RM65 J6 法兰旋转映射配置，返回 (sign, scale, rm65_soft_limit_deg)。"""
    default_lim = (-170.0, 170.0)
    if limits_path and os.path.exists(limits_path):
        with open(limits_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        j6m = raw.get("j6_mapping", {})
        sign = float(j6m.get("sign", 1.0))
        scale = float(j6m.get("scale", 1.0))
        lim = j6m.get("rm65_soft_limit_deg", list(default_lim))
        if isinstance(lim, (list, tuple)) and len(lim) >= 2:
            return sign, scale, (float(lim[0]), float(lim[1]))
        return sign, scale, default_lim
    return 1.0, 1.0, default_lim


def _replace_nexarm_tip_with_leader_handle(spec: mujoco.MjSpec) -> None:
    """
    将 NexArm 从臂 URDF 末端的摄像头/平行夹爪视觉替换为主臂（示教臂）的
    『HX-12H 舵机座 + 手枪式握把 + 可动 J6 扳机』外观，使拖动 J6 时
    能直观看到示教臂扳机摆动并与 RM65 J6 顶端法兰同步旋转。
    """
    hide_bodies = {
        "camera_link",
        "gripper_link",
        "gripper_base_link",
        "right_jaw_link",
        "left_jaw_link",
    }
    for bname in hide_bodies:
        b = spec.body(bname)
        if b is not None:
            for g in b.geoms:
                g.rgba = [0.0, 0.0, 0.0, 0.0]
                g.group = 4

    # 将原闲置旋转关节 gripper_base_joint 调整为位于握把前上方的 Y 轴扳机铰链
    for j in spec.joints:
        if j.name == "gripper_base_joint":
            j.pos = [0.016, 0.0, -0.018]
            j.axis = [0.0, 1.0, 0.0]

    # 1. 在 link5 上构建主臂末端 HX-12H 舵机座 + 手枪式示教握把（随 J5 一起腕部自转）
    link5 = spec.body("link5")
    if link5 is not None:
        # HX-12H 舵机座外壳
        housing = link5.add_geom()
        housing.name = "leader_j6_housing"
        housing.type = mujoco.mjtGeom.mjGEOM_BOX
        housing.pos = [0.030, 0.0, -0.004]
        housing.size = [0.026, 0.016, 0.019]
        housing.rgba = [0.16, 0.18, 0.22, 1.0]
        housing.contype = 0
        housing.conaffinity = 0

        # 舵机侧面金属装饰块（增强空间朝向辨识度）
        badge = link5.add_geom()
        badge.name = "leader_j6_badge"
        badge.type = mujoco.mjtGeom.mjGEOM_BOX
        badge.pos = [0.032, 0.0, -0.004]
        badge.size = [0.014, 0.0175, 0.010]
        badge.rgba = [0.35, 0.55, 0.90, 1.0]
        badge.contype = 0
        badge.conaffinity = 0

        # 手枪式示教握把主体（向 -Z 下垂并略微前倾，与官方主臂一致）
        grip = link5.add_geom()
        grip.name = "leader_grip_body"
        grip.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        grip.fromto = [0.020, 0.0, -0.022, 0.032, 0.0, -0.108]
        grip.size = [0.0155, 0.0, 0.0]
        grip.rgba = [0.14, 0.16, 0.20, 1.0]
        grip.contype = 0
        grip.conaffinity = 0

        # 握把防滑纹理环（3 道浅灰蓝装饰圈）
        for idx, frac in enumerate((0.28, 0.52, 0.76)):
            ring = link5.add_geom()
            ring.name = f"leader_grip_ring_{idx}"
            ring.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            x0 = 0.020 + (0.032 - 0.020) * frac
            z0 = -0.022 + (-0.108 - (-0.022)) * frac
            ring.fromto = [x0, 0.0, z0 + 0.002, x0 + 0.001, 0.0, z0 - 0.002]
            ring.size = [0.0168, 0.0, 0.0]
            ring.rgba = [0.28, 0.34, 0.45, 1.0]
            ring.contype = 0
            ring.conaffinity = 0

        # 握把底盖
        pommel = link5.add_geom()
        pommel.name = "leader_grip_pommel"
        pommel.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        pommel.pos = [0.033, 0.0, -0.118]
        pommel.size = [0.0185, 0.006, 0.0]
        pommel.rgba = [0.24, 0.28, 0.36, 1.0]
        pommel.contype = 0
        pommel.conaffinity = 0

    # 2. 在 gripper_base_link 上构建随 J6 实时摆动的高对比度扳机连杆
    trig_body = spec.body("gripper_base_link")
    if trig_body is not None:
        # 扳机转轴舵盘（银白色圆柱，绕 Y 轴转动）
        hub = trig_body.add_geom()
        hub.name = "leader_trigger_hub"
        hub.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        hub.fromto = [0.016, -0.019, -0.018, 0.016, 0.019, -0.018]
        hub.size = [0.0085, 0.0, 0.0]
        hub.rgba = [0.78, 0.84, 0.92, 1.0]
        hub.contype = 0
        hub.conaffinity = 0

        # 扳机主臂（亮橙红色，向下前方伸出，拖动 J6 时极其醒目）
        lever = trig_body.add_geom()
        lever.name = "leader_trigger_lever"
        lever.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        lever.fromto = [0.016, 0.0, -0.018, 0.044, 0.0, -0.056]
        lever.size = [0.0055, 0.0, 0.0]
        lever.rgba = [0.96, 0.40, 0.14, 1.0]
        lever.contype = 0
        lever.conaffinity = 0

        # 扳机指托横杠（方便从任意视角看清摆动幅度）
        pad = trig_body.add_geom()
        pad.name = "leader_trigger_pad"
        pad.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        pad.fromto = [0.044, -0.012, -0.056, 0.044, 0.012, -0.056]
        pad.size = [0.006, 0.0, 0.0]
        pad.rgba = [1.0, 0.58, 0.18, 1.0]
        pad.contype = 0
        pad.conaffinity = 0


def build_dual_arm_scene(
    output_xml: str = SCENE_XML_PATH,
    hand_side: str = "right",
    limits_config_path: str = DEFAULT_ACTIVE_LIMITS_PATH,
    nexarm_limits_override=None,
) -> str:
    """构建并保存 NexArm + RM65-B + 桌面水瓶 + 虚拟相机的完整 MuJoCo 场景。"""
    os.makedirs(GEN_DIR, exist_ok=True)
    if nexarm_limits_override is not None:
        nex_limits_deg = dict(nexarm_limits_override)
    else:
        nex_limits_deg, _, _, _ = load_nexarm_limits_config(limits_config_path)

    nex_urdf = _prepare_urdf_for_mujoco(
        NEXARM_URDF_SRC,
        NEXARM_MESH_DIR,
        os.path.join(GEN_DIR, "nexarm_mj.urdf"),
        fix_zero_limit_prismatic=True,
    )
    rm_urdf = _prepare_urdf_for_mujoco(
        RM65_URDF_SRC,
        RM65_MESH_DIR,
        os.path.join(GEN_DIR, "rm65_mj.urdf"),
        fix_zero_limit_prismatic=False,
    )

    world = mujoco.MjSpec()
    world.modelname = "nexarm_rm65_dual_twin"
    world.compiler.degree = False
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.gravity = [0.0, 0.0, 0.0]  # 运动学数字孪生阶段关闭重力下垂，保证零位精准

    # 灯光与环境
    light1 = world.worldbody.add_light()
    light1.pos = [0.0, -1.2, 1.8]
    light1.dir = [0.0, 0.6, -1.0]
    light1.diffuse = [0.85, 0.85, 0.85]

    light2 = world.worldbody.add_light()
    light2.pos = [0.5, 1.0, 1.5]
    light2.dir = [-0.2, -0.5, -1.0]
    light2.diffuse = [0.45, 0.45, 0.50]

    # 地面 / 实验台桌面 (Z = 0)
    floor = world.worldbody.add_geom()
    floor.name = "work_table"
    floor.type = mujoco.mjtGeom.mjGEOM_BOX
    floor.pos = [-0.10, 0.0, -0.02]
    floor.size = [0.95, 0.65, 0.02]
    floor.rgba = [0.22, 0.25, 0.30, 1.0]

    # 底座定位标识圆盘（左：NexArm 蓝紫，右：RM65 浅灰蓝）
    pad_nex = world.worldbody.add_geom()
    pad_nex.name = "pad_nexarm"
    pad_nex.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pad_nex.pos = [NEXARM_BASE_POS[0], NEXARM_BASE_POS[1], 0.001]
    pad_nex.size = [0.11, 0.001, 0.0]
    pad_nex.rgba = [0.35, 0.55, 0.90, 0.55]
    pad_nex.contype = 0
    pad_nex.conaffinity = 0

    pad_rm = world.worldbody.add_geom()
    pad_rm.name = "pad_rm65"
    pad_rm.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pad_rm.pos = [RM65_BASE_POS[0], RM65_BASE_POS[1], 0.001]
    pad_rm.size = [0.14, 0.001, 0.0]
    pad_rm.rgba = [0.25, 0.80, 0.60, 0.45]
    pad_rm.contype = 0
    pad_rm.conaffinity = 0

    # 桌面上的水瓶 + 瓶盖（给 RM65 视觉识别与模仿学习任务预留目标物体）
    bottle = world.worldbody.add_body()
    bottle.name = "water_bottle"
    bottle.pos = list(BOTTLE_DEFAULT_POS)
    # 瓶身（高 19 cm，半径 3.2 cm，透明浅蓝）
    b_geom = bottle.add_geom()
    b_geom.name = "bottle_body"
    b_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    b_geom.pos = [0.0, 0.0, 0.095]
    b_geom.size = [0.032, 0.095, 0.0]
    b_geom.rgba = [0.40, 0.78, 0.96, 0.75]
    b_geom.contype = 0
    b_geom.conaffinity = 0
    # 瓶颈（高 2.5 cm，半径 1.6 cm）
    n_geom = bottle.add_geom()
    n_geom.name = "bottle_neck"
    n_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    n_geom.pos = [0.0, 0.0, 0.202]
    n_geom.size = [0.016, 0.0125, 0.0]
    n_geom.rgba = [0.55, 0.85, 0.98, 0.85]
    n_geom.contype = 0
    n_geom.conaffinity = 0
    # 瓶盖（高 2.0 cm，半径 1.8 cm，醒目亮红色）
    c_geom = bottle.add_geom()
    c_geom.name = "bottle_cap"
    c_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    c_geom.pos = [0.0, 0.0, 0.224]
    c_geom.size = [0.018, 0.010, 0.0]
    c_geom.rgba = [0.95, 0.22, 0.22, 1.0]
    c_geom.contype = 0
    c_geom.conaffinity = 0
    # 瓶盖中心目标 site（供代码直接读取 3D 坐标与距离）
    cap_site = bottle.add_site()
    cap_site.name = "bottle_cap_site"
    cap_site.pos = [0.0, 0.0, 0.234]
    cap_site.size = [0.008, 0.008, 0.008]
    cap_site.rgba = [1.0, 0.85, 0.1, 0.95]

    # 虚拟相机 1：全局双臂总览视角
    cam_over = world.worldbody.add_camera()
    cam_over.name = "overview_cam"
    cam_over.pos = [-0.10, -1.35, 0.85]
    cam_over.quat = _xyaxes_to_quat([1.0, 0.0, 0.0], [0.0, 0.45, 0.89])
    cam_over.fovy = 50.0

    # 虚拟相机 2：RM65 + 水瓶瓶盖第三视角（模仿学习主视角）
    cam_table = world.worldbody.add_camera()
    cam_table.name = "rm65_table_cam"
    cam_table.pos = [0.05, -0.75, 0.58]
    cam_table.quat = _xyaxes_to_quat([1.0, 0.0, 0.0], [0.0, 0.48, 0.88])
    cam_table.fovy = 48.0

    # 挂载左侧 NexArm 主臂（含主臂手枪握把 + 可动 J6 扳机，映射为 nexarm_act_joint6）
    nex_spec = _configure_arm_spec(
        nex_urdf,
        NEXARM_MESH_DIR,
        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "gripper_base_joint"],
        ee_body_name="gripper_link",
        ee_site_name="ee_site",
        ee_site_rgba=[0.2, 0.65, 1.0, 0.95],
        mesh_prefix="nex_",
        color_rgba=[0.42, 0.52, 0.88, 1.0],
        add_wrist_cam=False,
        kp=12.0,
        damping=2.5,
        armature=0.08,
        joint_limits_deg=nex_limits_deg,
        actuator_name_map={"gripper_base_joint": "act_joint6"},
        limit_alias_map={"gripper_base_joint": "joint6"},
    )
    _replace_nexarm_tip_with_leader_handle(nex_spec)
    frame_nex = world.worldbody.add_frame()
    frame_nex.pos = list(NEXARM_BASE_POS)
    world.attach(nex_spec, prefix="nexarm_", frame=frame_nex)

    # 挂载右侧 RM65-B 从臂 + 顶端 BrainCo Revo 2 灵巧手
    rm_spec = _configure_arm_spec(
        rm_urdf,
        RM65_MESH_DIR,
        joint_names=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
        ee_body_name="link_6",
        ee_site_name="ee_site",
        ee_site_rgba=[0.15, 0.95, 0.45, 0.95],
        mesh_prefix="rm_",
        color_rgba=[0.90, 0.92, 0.95, 1.0],
        add_wrist_cam=True,
        kp=60.0,
        damping=10.0,
        armature=0.15,
    )
    revo2_spec = _configure_revo2_spec(side=hand_side)
    link6_body = rm_spec.body("link_6")
    if link6_body is not None:
        hand_frame = link6_body.add_frame()
        hand_frame.pos = [0.0, 0.0, 0.0]
        rm_spec.attach(revo2_spec, prefix="revo2_", frame=hand_frame)

    frame_rm = world.worldbody.add_frame()
    frame_rm.pos = list(RM65_BASE_POS)
    world.attach(rm_spec, prefix="rm65_", frame=frame_rm)

    # 编译验证并导出 XML
    model = world.compile()
    xml_str = world.to_xml()
    with open(output_xml, "w", encoding="utf-8") as f:
        f.write(xml_str)

    # 二次从文件加载验证
    model_check = mujoco.MjModel.from_xml_path(output_xml)
    print(
        f"[场景生成成功] {output_xml}\n"
        f"  njnt={model_check.njnt}, nu={model_check.nu}, nbody={model_check.nbody}, "
        f"nsite={model_check.nsite}, ncam={model_check.ncam}"
    )
    return output_xml


if __name__ == "__main__":
    build_dual_arm_scene()
