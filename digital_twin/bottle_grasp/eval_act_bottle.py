#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 左手 自由水瓶抓举 ACT 闭环评测与真机风险主动审计脚本
--------------------------------------------------------------------------------
功能：
  1. 4 大诊断评测套件（共 26 回合），在触碰真机前主动暴露视觉模仿学习与灵巧手抓瓶的全部隐患：
     - Suite A（10 回合）：训练区内未见随机位置，0.38 kg 标称质量，seed=2026
     - Suite B（ 6 回合）：训练区外 ±25 mm 空间越界（协变量偏移审计），0.38 kg
     - Suite C（ 6 回合）：极端质量扰动（3× 0.05 kg 空瓶 + 3× 0.58 kg 满瓶）
     - Suite D（ 4 回合）：光面裸塑料指尖 (mu=0.30) vs 硅胶指套 (mu=1.50) 抓 0.58 kg 满瓶防滑审计
  2. 支持 `--view` 在 MuJoCo 3D 窗口实时观看训练好的 ACT 策略自主抓瓶提举。
  3. 自动导出结构化定量审计报告：`eval_act_bottle_report.json`。

运行命令（隔离环境 E:\\rm65\\il_env）：
  1. 完整 26 回合主动风险审计并输出 JSON 报告：
     E:\\rm65\\il_env\\Scripts\\python.exe E:\\rm65\\digital_twin\\bottle_grasp\\eval_act_bottle.py
  2. MuJoCo 3D 窗口实时观看 ACT 闭环抓瓶：
     E:\\rm65\\il_env\\Scripts\\python.exe E:\\rm65\\digital_twin\\bottle_grasp\\eval_act_bottle.py --view --suite A --episodes 5
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import mujoco.viewer
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from sim_bottle_env import (  # noqa: E402
    BOTTLE_DEFAULT_MASS_KG,
    BOTTLE_X_RANGE,
    BOTTLE_Y_RANGE,
    DEFAULT_GRIP_FORCE_MA,
    DEFAULT_OPEN_FORCE_MA,
    P_CYL_LOCAL,
    RM65BottleGraspSimEnv,
)

DEFAULT_CKPTS_ROOT = os.path.join(PKG_DIR, "outputs", "act_bottle_grasp", "checkpoints")
DEFAULT_MODEL_DIR = os.path.join(DEFAULT_CKPTS_ROOT, "last", "pretrained_model")
DEFAULT_REPORT_PATH = os.path.join(PKG_DIR, "eval_act_bottle_report.json")


def resolve_model_dir(model_dir: str) -> str:
    """若 Windows 未建 checkpoints/last 软链接，自动定位编号最新的 pretrained_model 目录。"""
    if os.path.isdir(model_dir):
        return model_dir
    ckpts_root = DEFAULT_CKPTS_ROOT
    if os.path.isdir(ckpts_root):
        subs = sorted(
            [
                d
                for d in os.listdir(ckpts_root)
                if d.isdigit()
                and os.path.isdir(os.path.join(ckpts_root, d, "pretrained_model"))
            ]
        )
        if subs:
            return os.path.join(ckpts_root, subs[-1], "pretrained_model")
    return model_dir


def obs_to_policy_batch(obs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """将环境观测转为 LeRobot 0.4.4 预处理管线期望的 CHW float32 [0,1] Tensor 字典。"""
    front = torch.from_numpy(obs["cam_front"]).permute(2, 0, 1).float() / 255.0
    side = torch.from_numpy(obs["cam_side"]).permute(2, 0, 1).float() / 255.0
    state = torch.from_numpy(obs["state"]).float()
    return {
        "observation.images.cam_front": front.unsqueeze(0),
        "observation.images.cam_side": side.unsqueeze(0),
        "observation.state": state.unsqueeze(0),
    }


def _get_palm_pocket_world(env: RM65BottleGraspSimEnv, pocket_sid: int) -> np.ndarray:
    """获取 C 形掌窝中心在世界坐标系下的精确 3D 坐标。"""
    if pocket_sid >= 0:
        return env.data.site_xpos[pocket_sid].astype(np.float64).copy()
    p_l6 = env.data.xpos[env.link6_bid].astype(np.float64)
    r_l6 = env.data.xmat[env.link6_bid].reshape(3, 3).astype(np.float64)
    return p_l6 + r_l6 @ P_CYL_LOCAL


def _classify_episode_outcome(
    final_lift_mm: float,
    max_lift_mm: float,
    max_upright_lift_mm: float,
    final_tilt_deg: float,
    final_knocked: bool,
    pre_tilt_deg: float,
    pre_xy_disp_mm: float,
    knocked_before_wrap: bool,
    wrap_start_step: Optional[int],
    min_pocket_xy_err_mm: float,
    pocket_xy_err_at_wrap_mm: Optional[float],
    max_contact_force_n: float,
    final_contact_force_n: float,
    hand_lift_above_wrap_mm: float,
    min_lift_threshold_mm: float = 80.0,
) -> Tuple[bool, str, str]:
    """
    判定回合成功与否并归类具体失效模式：
      - success      : final_lift_mm >= 80 mm 且未倾倒
      - pre_knock    : 闭合包络前已被撞倒/剧烈顶移导致倒瓶（排除瓶身倒地半径 31.5mm 造成的伪抬升）
      - miss_envelop : 掌窝未对准水瓶或空抓，未建立有效包络夹持
      - slip_drop    : 接触包络后上提阶段滑脱、坠落或在手指间打滑滞留桌面
      - low_lift     : 有效夹持未掉落且未倒，但因阶段停滞/打滑延迟导致抬升高度不足 80 mm
    """
    success = (final_lift_mm >= min_lift_threshold_mm) and (not final_knocked)
    if success:
        return (
            True,
            "success",
            (
                f"Lift verified {final_lift_mm:.1f}mm (tilt={final_tilt_deg:.1f}°, "
                f"pre_tilt={pre_tilt_deg:.1f}°, min_xy_err={min_pocket_xy_err_mm:.1f}mm)"
            ),
        )

    drop_mm = max(0.0, max_upright_lift_mm - (final_lift_mm if not final_knocked else 0.0))

    if knocked_before_wrap or (pre_tilt_deg >= 35.0):
        return (
            False,
            "pre_knock",
            (
                f"Bottle knocked prior to wrap (pre_tilt={pre_tilt_deg:.1f}°, "
                f"pre_disp={pre_xy_disp_mm:.1f}mm, min_xy_err={min_pocket_xy_err_mm:.1f}mm)"
            ),
        )

    if final_knocked and (hand_lift_above_wrap_mm < 20.0) and (
        pre_tilt_deg >= 15.0 or pre_xy_disp_mm >= 25.0
    ):
        return (
            False,
            "pre_knock",
            (
                f"Approach collision displaced & toppled bottle before lift "
                f"(pre_tilt={pre_tilt_deg:.1f}°, pre_disp={pre_xy_disp_mm:.1f}mm, "
                f"hand_lift={hand_lift_above_wrap_mm:.1f}mm, max_F={max_contact_force_n:.1f}N)"
            ),
        )

    wrap_err = pocket_xy_err_at_wrap_mm if pocket_xy_err_at_wrap_mm is not None else min_pocket_xy_err_mm
    if (
        (wrap_start_step is None)
        or (max_contact_force_n < 1.5)
        or (wrap_err > 35.0 and final_contact_force_n < 3.0 and max_upright_lift_mm < 20.0)
    ):
        return (
            False,
            "miss_envelop",
            (
                f"Failed to envelop bottle inside C-pocket (wrap_step={wrap_start_step}, "
                f"wrap_xy_err={wrap_err:.1f}mm, min_xy_err={min_pocket_xy_err_mm:.1f}mm, "
                f"final_F={final_contact_force_n:.2f}N)"
            ),
        )

    if final_knocked and (max_upright_lift_mm < 15.0) and (min_pocket_xy_err_mm > 22.0):
        return (
            False,
            "miss_envelop",
            (
                f"Off-center envelop pushed bottle over "
                f"(min_xy_err={min_pocket_xy_err_mm:.1f}mm, max_F={max_contact_force_n:.1f}N)"
            ),
        )

    if (
        (drop_mm >= 15.0)
        or (hand_lift_above_wrap_mm >= 55.0 and final_lift_mm < 45.0)
        or final_knocked
    ):
        return (
            False,
            "slip_drop",
            (
                f"Slipped/dropped during lift (max_upright_lift={max_upright_lift_mm:.1f}mm -> "
                f"final={final_lift_mm:.1f}mm, drop={drop_mm:.1f}mm, "
                f"hand_lift={hand_lift_above_wrap_mm:.1f}mm, max_F={max_contact_force_n:.1f}N, "
                f"knocked={final_knocked})"
            ),
        )

    return (
        False,
        "low_lift",
        (
            f"Grasped without knocking but lift below 80mm "
            f"(final_lift={final_lift_mm:.1f}mm, hand_lift={hand_lift_above_wrap_mm:.1f}mm, "
            f"final_F={final_contact_force_n:.1f}N — hold-phase stall or delayed lift)"
        ),
    )


def run_single_episode(
    env: RM65BottleGraspSimEnv,
    policy: ACTPolicy,
    preprocessor: Any,
    postprocessor: Any,
    bottle_xy: Tuple[float, float],
    bottle_mass_kg: float,
    max_steps: int = 96,
    viewer: Any = None,
    sleep_s: float = 0.0,
    tag: str = "",
    finger_mu: float = 1.5,
) -> Dict[str, Any]:
    """执行单回合 ACT 闭环抓取并采集全过程诊断指标。"""
    pocket_sid = int(
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "rm65_revo2_palm_pocket_site")
    )

    obs = env.reset(bottle_xy=bottle_xy, bottle_mass_kg=bottle_mass_kg)
    policy.reset()
    if viewer is not None:
        viewer.sync()

    init_bx, init_by = float(obs["bottle_pos"][0]), float(obs["bottle_pos"][1])

    wrap_start_step: Optional[int] = None
    pre_tilt_deg = 0.0
    pre_xy_disp_mm = 0.0
    knocked_before_wrap = False

    min_pocket_xy_err_mm = 999.0
    pocket_xy_err_at_wrap_mm: Optional[float] = None
    pocket_z_at_wrap_m: Optional[float] = None
    max_pocket_z_after_wrap_m = 0.0

    max_lift_mm = 0.0
    max_upright_lift_mm = 0.0
    max_contact_force_n = 0.0
    max_tilt_deg = 0.0
    min_thumb_aux_cmd = 1000.0
    min_thumb_aux_actual = 1000.0
    max_joint_step_deg = 0.0
    max_chunk_boundary_jump_deg = 0.0
    prev_arm_cmd: Optional[np.ndarray] = None
    chunk_period = int(getattr(policy.config, "n_action_steps", 8))

    t0 = time.monotonic()
    steps_executed = 0

    for step in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break

        batch = obs_to_policy_batch(obs)
        batch = preprocessor(batch)
        with torch.inference_mode():
            action_norm = policy.select_action(batch)
        action = postprocessor(action_norm)
        act12 = action.squeeze(0).detach().cpu().numpy().astype(np.float64)

        arm_cmd = act12[:6]
        hand_cmd = np.clip(act12[6:12], 0.0, 1000.0)

        if prev_arm_cmd is not None:
            j_step = float(np.max(np.abs(arm_cmd - prev_arm_cmd)))
            max_joint_step_deg = max(max_joint_step_deg, j_step)
            if chunk_period > 0 and (step % chunk_period == 0):
                max_chunk_boundary_jump_deg = max(max_chunk_boundary_jump_deg, j_step)
        prev_arm_cmd = arm_cmd.copy()

        min_thumb_aux_cmd = min(min_thumb_aux_cmd, float(hand_cmd[1]))

        finger_close_mean = float(
            np.mean([hand_cmd[0], hand_cmd[2], hand_cmd[3], hand_cmd[4], hand_cmd[5]])
        )
        if wrap_start_step is None and finger_close_mean >= 140.0:
            wrap_start_step = step
            p_pk = _get_palm_pocket_world(env, pocket_sid)
            b_pos_now = obs["bottle_pos"]
            pocket_xy_err_at_wrap_mm = (
                math.hypot(float(p_pk[0]) - float(b_pos_now[0]), float(p_pk[1]) - float(b_pos_now[1]))
                * 1000.0
            )
            pocket_z_at_wrap_m = float(p_pk[2])
            max_pocket_z_after_wrap_m = float(p_pk[2])

        force_ma = DEFAULT_GRIP_FORCE_MA if finger_close_mean > 120.0 else DEFAULT_OPEN_FORCE_MA
        need_render = (step < max_steps - 1) or (viewer is not None)
        obs = env.step_action(
            arm_cmd.tolist() + hand_cmd.tolist(),
            hand_force_ma_6=force_ma,
            render_cameras=need_render,
        )
        steps_executed = step + 1

        if viewer is not None:
            viewer.sync()
            if sleep_s > 0.0:
                time.sleep(sleep_s)

        p_pk = _get_palm_pocket_world(env, pocket_sid)
        b_pos = obs["bottle_pos"]
        xy_err_mm = math.hypot(float(p_pk[0]) - float(b_pos[0]), float(p_pk[1]) - float(b_pos[1])) * 1000.0
        min_pocket_xy_err_mm = min(min_pocket_xy_err_mm, xy_err_mm)

        b_disp_mm = math.hypot(float(b_pos[0]) - init_bx, float(b_pos[1]) - init_by) * 1000.0
        b_tilt = float(obs["bottle_tilt_deg"])
        b_lift = float(obs["bottle_lift_mm"])
        b_knocked = bool(obs["bottle_knocked"])
        f_tot = float(obs["contact_forces_n"]["total"])

        min_thumb_aux_actual = min(min_thumb_aux_actual, float(obs["hand_pos"][1]))
        max_lift_mm = max(max_lift_mm, b_lift)
        if not b_knocked:
            max_upright_lift_mm = max(max_upright_lift_mm, b_lift)
        max_contact_force_n = max(max_contact_force_n, f_tot)
        max_tilt_deg = max(max_tilt_deg, b_tilt)

        if wrap_start_step is None:
            pre_tilt_deg = max(pre_tilt_deg, b_tilt)
            pre_xy_disp_mm = max(pre_xy_disp_mm, b_disp_mm)
            if b_knocked:
                knocked_before_wrap = True
        else:
            max_pocket_z_after_wrap_m = max(max_pocket_z_after_wrap_m, float(p_pk[2]))

    elapsed_s = time.monotonic() - t0
    final_lift_mm = float(obs["bottle_lift_mm"])
    final_tilt_deg = float(obs["bottle_tilt_deg"])
    final_knocked = bool(obs["bottle_knocked"])
    final_force_n = float(obs["contact_forces_n"]["total"])
    final_currents_ma = [int(v) for v in obs["hand_currents_ma"]]
    hand_lift_above_wrap_mm = (
        max(0.0, (max_pocket_z_after_wrap_m - pocket_z_at_wrap_m) * 1000.0)
        if pocket_z_at_wrap_m is not None
        else 0.0
    )

    success, failure_mode, detail = _classify_episode_outcome(
        final_lift_mm=final_lift_mm,
        max_lift_mm=max_lift_mm,
        max_upright_lift_mm=max_upright_lift_mm,
        final_tilt_deg=final_tilt_deg,
        final_knocked=final_knocked,
        pre_tilt_deg=pre_tilt_deg,
        pre_xy_disp_mm=pre_xy_disp_mm,
        knocked_before_wrap=knocked_before_wrap,
        wrap_start_step=wrap_start_step,
        min_pocket_xy_err_mm=min_pocket_xy_err_mm,
        pocket_xy_err_at_wrap_mm=pocket_xy_err_at_wrap_mm,
        max_contact_force_n=max_contact_force_n,
        final_contact_force_n=final_force_n,
        hand_lift_above_wrap_mm=hand_lift_above_wrap_mm,
    )

    return {
        "tag": tag,
        "bottle_xy": [round(float(bottle_xy[0]), 4), round(float(bottle_xy[1]), 4)],
        "bottle_mass_kg": round(float(bottle_mass_kg), 3),
        "finger_mu": round(float(finger_mu), 3),
        "steps_executed": int(steps_executed),
        "success": bool(success),
        "failure_mode": failure_mode,
        "diagnosis_detail": detail,
        "final_lift_mm": round(final_lift_mm, 2),
        "max_lift_mm": round(max_lift_mm, 2),
        "max_upright_lift_mm": round(max_upright_lift_mm, 2),
        "drop_after_lift_mm": round(max(0.0, max_upright_lift_mm - (final_lift_mm if not final_knocked else 0.0)), 2),
        "final_tilt_deg": round(final_tilt_deg, 2),
        "max_tilt_deg": round(max_tilt_deg, 2),
        "final_knocked": bool(final_knocked),
        "pre_tilt_deg": round(pre_tilt_deg, 2),
        "pre_xy_disp_mm": round(pre_xy_disp_mm, 2),
        "knocked_before_wrap": bool(knocked_before_wrap),
        "wrap_start_step": wrap_start_step,
        "min_pocket_xy_err_mm": round(min_pocket_xy_err_mm, 2),
        "pocket_xy_err_at_wrap_mm": (
            round(pocket_xy_err_at_wrap_mm, 2) if pocket_xy_err_at_wrap_mm is not None else None
        ),
        "hand_lift_above_wrap_mm": round(hand_lift_above_wrap_mm, 2),
        "max_contact_force_n": round(max_contact_force_n, 2),
        "final_contact_force_n": round(final_force_n, 2),
        "final_currents_ma": final_currents_ma,
        "min_thumb_aux_cmd": round(min_thumb_aux_cmd, 1),
        "min_thumb_aux_actual": round(min_thumb_aux_actual, 1),
        "max_joint_step_deg": round(max_joint_step_deg, 2),
        "max_chunk_boundary_jump_deg": round(max_chunk_boundary_jump_deg, 2),
        "wall_time_sec": round(elapsed_s, 2),
    }


def _summarize_suite(name: str, description: str, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    n_ok = sum(1 for e in episodes if e["success"])
    breakdown = {"pre_knock": 0, "miss_envelop": 0, "slip_drop": 0, "low_lift": 0}
    for e in episodes:
        fm = e["failure_mode"]
        if fm in breakdown:
            breakdown[fm] += 1

    lifts = [e["final_lift_mm"] for e in episodes]
    max_lifts = [e["max_lift_mm"] for e in episodes]
    tilts = [e["final_tilt_deg"] for e in episodes]
    pre_tilts = [e["pre_tilt_deg"] for e in episodes]
    xy_errs = [e["min_pocket_xy_err_mm"] for e in episodes]
    wrap_xy_errs = [e["pocket_xy_err_at_wrap_mm"] for e in episodes if e["pocket_xy_err_at_wrap_mm"] is not None]
    drops = [e["drop_after_lift_mm"] for e in episodes]
    jumps = [e["max_chunk_boundary_jump_deg"] for e in episodes]

    return {
        "suite": name,
        "description": description,
        "total_episodes": n,
        "success_count": n_ok,
        "success_rate_pct": round(100.0 * n_ok / max(1, n), 1),
        "failure_breakdown": breakdown,
        "mean_final_lift_mm": round(float(np.mean(lifts)) if lifts else 0.0, 2),
        "mean_max_lift_mm": round(float(np.mean(max_lifts)) if max_lifts else 0.0, 2),
        "mean_drop_after_lift_mm": round(float(np.mean(drops)) if drops else 0.0, 2),
        "mean_final_tilt_deg": round(float(np.mean(tilts)) if tilts else 0.0, 2),
        "mean_pre_tilt_deg": round(float(np.mean(pre_tilts)) if pre_tilts else 0.0, 2),
        "max_pre_tilt_deg": round(float(np.max(pre_tilts)) if pre_tilts else 0.0, 2),
        "mean_min_pocket_xy_err_mm": round(float(np.mean(xy_errs)) if xy_errs else 0.0, 2),
        "mean_wrap_xy_err_mm": round(float(np.mean(wrap_xy_errs)) if wrap_xy_errs else 0.0, 2),
        "mean_chunk_boundary_jump_deg": round(float(np.mean(jumps)) if jumps else 0.0, 2),
        "episodes": episodes,
    }


def _set_hand_friction(
    env: RM65BottleGraspSimEnv,
    mu_slide: float,
    priority: int = 1,
) -> Dict[int, Tuple[np.ndarray, int]]:
    """
    临时修改 Revo 2 全部手掌/手指碰撞体摩擦系数与接触优先级，并返回原值用于精确还原。
    关键物理细节：MuJoCo 默认按两碰撞体摩擦取 max(mu1, mu2)；因瓶身默认 mu=1.5、priority=0，
    将手部碰撞体设为 priority=1 可使手-瓶接触精确采用手部 mu_slide（如 0.30 裸塑料指尖），
    同时保持瓶底-桌面接触 (priority=0 vs 0, mu=0.9) 完全不变！
    """
    saved: Dict[int, Tuple[np.ndarray, int]] = {}
    for gid in env._geom_hand_part.keys():
        saved[gid] = (env.model.geom_friction[gid].copy(), int(env.model.geom_priority[gid]))
        env.model.geom_friction[gid] = np.array([float(mu_slide), 0.005, 0.001], dtype=np.float64)
        env.model.geom_priority[gid] = int(priority)
    return saved


def _restore_hand_friction(
    env: RM65BottleGraspSimEnv, saved: Dict[int, Tuple[np.ndarray, int]]
) -> None:
    for gid, (fric, prio) in saved.items():
        env.model.geom_friction[gid] = fric
        env.model.geom_priority[gid] = prio


def build_suite_specs(seed: int = 2026) -> Dict[str, Dict[str, Any]]:
    """构造 4 大主动故障发现诊断套件（共 26 回合）。"""
    rng_a = np.random.default_rng(int(seed))
    suite_a_cases = [
        {
            "tag": f"A{i+1:02d}_in_dist",
            "xy": (
                float(rng_a.uniform(*BOTTLE_X_RANGE)),
                float(rng_a.uniform(*BOTTLE_Y_RANGE)),
            ),
            "mass_kg": BOTTLE_DEFAULT_MASS_KG,
            "finger_mu": 1.5,
        }
        for i in range(10)
    ]

    # Suite B: ±25 mm 超出训练盒 [-0.57, -0.47] × [-0.07, +0.07]
    x_min, x_max = BOTTLE_X_RANGE
    y_min, y_max = BOTTLE_Y_RANGE
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    ood = 0.025
    suite_b_cases = [
        {"tag": "B01_ood_far_x_-25mm", "xy": (x_min - ood, y_mid), "mass_kg": 0.38, "finger_mu": 1.5},
        {"tag": "B02_ood_near_x_+25mm", "xy": (x_max + ood, y_mid), "mass_kg": 0.38, "finger_mu": 1.5},
        {"tag": "B03_ood_pos_y_+25mm", "xy": (x_mid, y_max + ood), "mass_kg": 0.38, "finger_mu": 1.5},
        {"tag": "B04_ood_neg_y_-25mm", "xy": (x_mid, y_min - ood), "mass_kg": 0.38, "finger_mu": 1.5},
        {"tag": "B05_ood_corner_far_posY", "xy": (x_min - ood, y_max + ood), "mass_kg": 0.38, "finger_mu": 1.5},
        {"tag": "B06_ood_corner_near_negY", "xy": (x_max + ood, y_min - ood), "mass_kg": 0.38, "finger_mu": 1.5},
    ]

    # Suite C: 极端质量扰动（3 处典型位置分别配 0.05 kg 空瓶与 0.58 kg 满瓶对照）
    c_positions = [
        ("center", (-0.520, 0.000)),
        ("near_negY", (-0.485, -0.045)),
        ("far_posY", (-0.555, 0.045)),
    ]
    suite_c_cases = [
        {"tag": f"C{idx+1:02d}_empty_0.05kg_{lbl}", "xy": xy, "mass_kg": 0.05, "finger_mu": 1.5}
        for idx, (lbl, xy) in enumerate(c_positions)
    ] + [
        {"tag": f"C{idx+4:02d}_full_0.58kg_{lbl}", "xy": xy, "mass_kg": 0.58, "finger_mu": 1.5}
        for idx, (lbl, xy) in enumerate(c_positions)
    ]

    # Suite D: 裸塑料硬质指尖 (mu=0.30) 抓 0.58 kg 满瓶 vs 默认硅胶指套 (mu=1.50)
    d_positions = [
        ("center", (-0.520, 0.000)),
        ("near_negY", (-0.485, -0.045)),
        ("far_posY", (-0.555, 0.045)),
        ("mid_posY", (-0.505, 0.040)),
    ]
    suite_d_cases = [
        {"tag": f"D{idx+1:02d}_bare_mu0.30_0.58kg_{lbl}", "xy": xy, "mass_kg": 0.58, "finger_mu": 0.30}
        for idx, (lbl, xy) in enumerate(d_positions)
    ]

    return {
        "A": {
            "name": "Suite A — Standard Unseen Positions",
            "description": "10 unseen positions inside BOTTLE_X_RANGE x BOTTLE_Y_RANGE, 0.38 kg, seed=2026, silicone mu=1.50",
            "cases": suite_a_cases,
        },
        "B": {
            "name": "Suite B — Out-of-Distribution Spatial Boundary",
            "description": "6 positions +/-25 mm outside training box, 0.38 kg, silicone mu=1.50 (covariate shift)",
            "cases": suite_b_cases,
        },
        "C": {
            "name": "Suite C — Extreme Weight Perturbations",
            "description": "6 episodes: 3x empty 0.05 kg (topple sensitivity) + 3x full 0.58 kg (gravity slip), silicone mu=1.50",
            "cases": suite_c_cases,
        },
        "D": {
            "name": "Suite D — Bare Slippery PET vs Silicone Fingertips",
            "description": "4 episodes: finger friction lowered to mu=0.30 (bare rigid plastic fingertips) on 0.58 kg full bottle",
            "cases": suite_d_cases,
        },
    }


def run_expert_reference_checks(env: RM65BottleGraspSimEnv, suite_specs: Dict[str, Any]) -> Dict[str, Any]:
    """
    轻量级对照核查：
      1) Suite B 越界位点中，几何 IK 专家本身能否规划并成功提起（区分 ACT 协变量偏移 vs 机械臂可达极限）；
      2) Suite D 裸指尖 mu=0.30 + 0.58 kg 满瓶时，即便完美 IK 对准专家是否同样打滑（区分策略误差 vs 物理摩擦极限）。
    """
    ref: Dict[str, Any] = {"suite_b_expert_ik": [], "suite_d_expert_bare_mu030": []}

    # 1) Suite B 专家对照
    for c in suite_specs["B"]["cases"]:
        bx, by = c["xy"]
        env.reset(bottle_xy=(bx, by), bottle_mass_kg=c["mass_kg"])
        traj = env.compute_expert_trajectory(bottle_xy=(bx, by))
        if not traj["ok"]:
            ref["suite_b_expert_ik"].append(
                {"tag": c["tag"], "ik_ok": False, "expert_pass": False, "reason": traj["reason"]}
            )
            continue
        for wp in traj["waypoints"]:
            env.step_action(
                wp["arm_deg"] + wp["hand_pos"],
                hand_force_ma_6=wp["hand_force_ma"],
                render_cameras=False,
            )
        obs_end = env.get_obs(render_cameras=False)
        ok = (obs_end["bottle_lift_mm"] >= 80.0) and (not obs_end["bottle_knocked"])
        ref["suite_b_expert_ik"].append(
            {
                "tag": c["tag"],
                "ik_ok": True,
                "expert_pass": bool(ok),
                "lift_mm": round(float(obs_end["bottle_lift_mm"]), 2),
                "tilt_deg": round(float(obs_end["bottle_tilt_deg"]), 2),
            }
        )

    # 2) Suite D 专家裸指尖 mu=0.30 对照
    saved = _set_hand_friction(env, mu_slide=0.30, priority=1)
    try:
        for c in suite_specs["D"]["cases"]:
            bx, by = c["xy"]
            env.reset(bottle_xy=(bx, by), bottle_mass_kg=c["mass_kg"])
            traj = env.compute_expert_trajectory(bottle_xy=(bx, by))
            max_lift = 0.0
            for wp in traj["waypoints"]:
                obs_w = env.step_action(
                    wp["arm_deg"] + wp["hand_pos"],
                    hand_force_ma_6=wp["hand_force_ma"],
                    render_cameras=False,
                )
                max_lift = max(max_lift, float(obs_w["bottle_lift_mm"]))
            obs_end = env.get_obs(render_cameras=False)
            ok = (obs_end["bottle_lift_mm"] >= 80.0) and (not obs_end["bottle_knocked"])
            ref["suite_d_expert_bare_mu030"].append(
                {
                    "tag": c["tag"],
                    "expert_pass": bool(ok),
                    "max_lift_mm": round(max_lift, 2),
                    "final_lift_mm": round(float(obs_end["bottle_lift_mm"]), 2),
                    "tilt_deg": round(float(obs_end["bottle_tilt_deg"]), 2),
                    "final_force_n": round(float(obs_end["contact_forces_n"]["total"]), 2),
                }
            )
    finally:
        _restore_hand_friction(env, saved)

    return ref


def evaluate_all(
    model_dir: str = DEFAULT_MODEL_DIR,
    report_path: str = DEFAULT_REPORT_PATH,
    suites_to_run: Sequence[str] = ("A", "B", "C", "D"),
    max_steps: int = 96,
    max_episodes_per_suite: Optional[int] = None,
    view: bool = False,
    seed: int = 2026,
    device: str = "cuda",
) -> Dict[str, Any]:
    resolved_model_dir = resolve_model_dir(model_dir)
    if not os.path.isdir(resolved_model_dir):
        raise FileNotFoundError(f"未找到训练好的 ACT 模型目录: {resolved_model_dir}")

    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[加载 ACT 模型] {resolved_model_dir} -> device={use_device}")
    policy = ACTPolicy.from_pretrained(resolved_model_dir)
    policy.to(use_device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=resolved_model_dir,
    )

    env = RM65BottleGraspSimEnv(img_height=240, img_width=320, fps=15, seed=seed)
    suite_specs = build_suite_specs(seed=seed)
    suite_summaries: Dict[str, Any] = {}
    t_all = time.monotonic()

    def _run_suites(viewer=None):
        for s_key in suites_to_run:
            if viewer is not None and not viewer.is_running():
                break
            spec = suite_specs[s_key]
            cases = spec["cases"]
            if max_episodes_per_suite is not None:
                cases = cases[:max_episodes_per_suite]

            print("\n" + "-" * 82)
            print(f"[{spec['name']}] ({len(cases)} episodes)")
            print(f"  {spec['description']}")

            saved_fric = None
            if s_key == "D":
                saved_fric = _set_hand_friction(env, mu_slide=0.30, priority=1)

            ep_results: List[Dict[str, Any]] = []
            try:
                for idx, case in enumerate(cases):
                    if viewer is not None and not viewer.is_running():
                        break
                    res = run_single_episode(
                        env=env,
                        policy=policy,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        bottle_xy=case["xy"],
                        bottle_mass_kg=case["mass_kg"],
                        max_steps=max_steps,
                        viewer=viewer,
                        sleep_s=(0.03 if viewer is not None else 0.0),
                        tag=case["tag"],
                        finger_mu=case["finger_mu"],
                    )
                    ep_results.append(res)
                    status_str = "PASS" if res["success"] else f"FAIL({res['failure_mode']})"
                    print(
                        f"  [{idx+1:2d}/{len(cases)}] {res['tag']:30s} "
                        f"xy=({res['bottle_xy'][0]:+.3f},{res['bottle_xy'][1]:+.3f}) m={res['bottle_mass_kg']:.2f}kg "
                        f"mu={res['finger_mu']:.2f} -> {status_str:18s} "
                        f"| lift={res['final_lift_mm']:5.1f}mm (max={res['max_lift_mm']:5.1f}) "
                        f"pre_tilt={res['pre_tilt_deg']:4.1f}° tilt={res['final_tilt_deg']:4.1f}° "
                        f"xy_err={res['min_pocket_xy_err_mm']:4.1f}mm F={res['max_contact_force_n']:4.1f}N"
                    )
            finally:
                if saved_fric is not None:
                    _restore_hand_friction(env, saved_fric)

            summary = _summarize_suite(spec["name"], spec["description"], ep_results)
            if s_key == "C":
                c_empty = [e for e in ep_results if e["bottle_mass_kg"] <= 0.10]
                c_full = [e for e in ep_results if e["bottle_mass_kg"] >= 0.50]
                summary["subgroups"] = {
                    "empty_0.05kg": {
                        "total": len(c_empty),
                        "success": sum(1 for e in c_empty if e["success"]),
                        "success_rate_pct": round(
                            100.0 * sum(1 for e in c_empty if e["success"]) / max(1, len(c_empty)), 1
                        ),
                        "mean_pre_tilt_deg": round(
                            float(np.mean([e["pre_tilt_deg"] for e in c_empty])) if c_empty else 0.0, 2
                        ),
                        "mean_final_lift_mm": round(
                            float(np.mean([e["final_lift_mm"] for e in c_empty])) if c_empty else 0.0, 2
                        ),
                    },
                    "full_0.58kg": {
                        "total": len(c_full),
                        "success": sum(1 for e in c_full if e["success"]),
                        "success_rate_pct": round(
                            100.0 * sum(1 for e in c_full if e["success"]) / max(1, len(c_full)), 1
                        ),
                        "mean_drop_after_lift_mm": round(
                            float(np.mean([e["drop_after_lift_mm"] for e in c_full])) if c_full else 0.0, 2
                        ),
                        "mean_final_lift_mm": round(
                            float(np.mean([e["final_lift_mm"] for e in c_full])) if c_full else 0.0, 2
                        ),
                    },
                }

            suite_summaries[s_key] = summary
            print(
                f"  >> 汇总: {summary['success_count']}/{summary['total_episodes']} "
                f"({summary['success_rate_pct']:.1f}%) | "
                f"mean_lift={summary['mean_final_lift_mm']:.1f}mm | "
                f"mean_tilt={summary['mean_final_tilt_deg']:.1f}° | "
                f"mean_pre_tilt={summary['mean_pre_tilt_deg']:.1f}° | "
                f"failures={summary['failure_breakdown']}"
            )

    expert_refs: Dict[str, Any] = {}
    try:
        if view:
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                viewer.cam.lookat[:] = [-0.42, 0.00, 0.22]
                viewer.cam.distance = 1.15
                viewer.cam.azimuth = 128.0
                viewer.cam.elevation = -22.0
                _run_suites(viewer=viewer)
        else:
            _run_suites(viewer=None)
            if set(suites_to_run) >= {"B", "D"} and max_episodes_per_suite is None:
                print("\n[对照核查] 运行 Suite B (越界) 与 Suite D (裸指尖 mu=0.30) IK 专家基线对照...")
                expert_refs = run_expert_reference_checks(env, suite_specs)
    finally:
        env.close()

    total_eps = sum(s["total_episodes"] for s in suite_summaries.values())
    total_ok = sum(s["success_count"] for s in suite_summaries.values())
    total_breakdown = {"pre_knock": 0, "miss_envelop": 0, "slip_drop": 0, "low_lift": 0}
    for s in suite_summaries.values():
        for k, v in s["failure_breakdown"].items():
            total_breakdown[k] += v

    report = {
        "model_dir": resolved_model_dir,
        "device": use_device,
        "policy_config": {
            "type": "act",
            "chunk_size": int(getattr(policy.config, "chunk_size", 25)),
            "n_action_steps": int(getattr(policy.config, "n_action_steps", 8)),
        },
        "eval_params": {
            "max_steps": int(max_steps),
            "fps": 15,
            "seed": int(seed),
            "success_criteria": "bottle_lift_mm >= 80.0 and not bottle_knocked",
        },
        "overall": {
            "total_episodes": int(total_eps),
            "total_success": int(total_ok),
            "overall_success_rate_pct": round(100.0 * total_ok / max(1, total_eps), 1),
            "failure_breakdown": total_breakdown,
            "eval_wall_time_sec": round(time.monotonic() - t_all, 2),
        },
        "suites": suite_summaries,
        "expert_reference_checks": expert_refs,
    }

    if not view and report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n[定量审计报告已保存] {report_path}")

    print("\n" + "=" * 82)
    print("[ACT 自由水瓶抓举 4 套件闭环审计总览]")
    for k in suites_to_run:
        if k in suite_summaries:
            s = suite_summaries[k]
            print(
                f"  {s['suite']:48s}: {s['success_count']:2d}/{s['total_episodes']:2d} "
                f"({s['success_rate_pct']:5.1f}%) | lift={s['mean_final_lift_mm']:5.1f}mm "
                f"| fail={s['failure_breakdown']}"
            )
    print(
        f"  {'OVERALL':48s}: {total_ok:2d}/{total_eps:2d} "
        f"({report['overall']['overall_success_rate_pct']:5.1f}%) | "
        f"fail={total_breakdown} | time={report['overall']['eval_wall_time_sec']:.1f}s"
    )
    print("=" * 82)
    return report


def main():
    ap = argparse.ArgumentParser(description="评测训练好的 RM65-BI + Revo 2 自由水瓶抓举 ACT 策略")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="pretrained_model 路径")
    ap.add_argument("--report", default=DEFAULT_REPORT_PATH, help="审计 JSON 报告输出路径")
    ap.add_argument(
        "--suite",
        default="all",
        choices=["all", "A", "B", "C", "D"],
        help="运行指定评测套件，默认 all (26 回合)",
    )
    ap.add_argument("--episodes", type=int, default=None, help="每套件最大回合数（适合 --view 快速预览）")
    ap.add_argument("--max-steps", type=int, default=96, help="每回合 ACT 最大推理步数（默认 96 @ 15 Hz）")
    ap.add_argument("--view", action="store_true", help="打开 MuJoCo 3D 窗口观看 ACT 实时抓瓶")
    ap.add_argument("--seed", type=int, default=2026, help="Suite A 未见位置随机种子")
    ap.add_argument("--device", default="cuda", help="推理设备 cuda / cpu")
    args = ap.parse_args()

    suites = ("A", "B", "C", "D") if args.suite == "all" else (args.suite,)
    evaluate_all(
        model_dir=args.model_dir,
        report_path=args.report,
        suites_to_run=suites,
        max_steps=args.max_steps,
        max_episodes_per_suite=args.episodes,
        view=args.view,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
