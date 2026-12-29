#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 左手 + 双外置 Orbbec Astra Pro 自由水瓶抓取仿真包
"""

from .build_bottle_grasp_scene import (
    ASTRA_FOVY_DEG,
    ASTRA_FRONT_POS,
    ASTRA_SIDE_POS,
    BOTTLE_DEFAULT_MASS_KG,
    CAMERA_NAMES,
    SCENE_XML_PATH,
    build_bottle_grasp_scene,
    compute_bottle_inertial,
)
from .sim_bottle_env import (
    BOTTLE_X_RANGE,
    BOTTLE_Y_RANGE,
    BOTTLE_ZONE_CENTER,
    HAND_OPEN_POS,
    HAND_WRAP_POS,
    RM65BottleGraspSimEnv,
    START_ARM_DEG,
    THUMB_AUX_MAX_HAND_POS,
    hand_norm_to_mujoco_q,
    make_side_grasp_rotmat,
)

__all__ = [
    "ASTRA_FOVY_DEG",
    "ASTRA_FRONT_POS",
    "ASTRA_SIDE_POS",
    "BOTTLE_DEFAULT_MASS_KG",
    "BOTTLE_X_RANGE",
    "BOTTLE_Y_RANGE",
    "BOTTLE_ZONE_CENTER",
    "CAMERA_NAMES",
    "HAND_OPEN_POS",
    "HAND_WRAP_POS",
    "RM65BottleGraspSimEnv",
    "SCENE_XML_PATH",
    "START_ARM_DEG",
    "THUMB_AUX_MAX_HAND_POS",
    "build_bottle_grasp_scene",
    "compute_bottle_inertial",
    "hand_norm_to_mujoco_q",
    "make_side_grasp_rotmat",
]
