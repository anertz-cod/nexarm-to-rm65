#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 左手 + 双外置 Orbbec Astra Pro 自由水瓶真实物理抓取
LeRobot 0.4.4 模仿学习 50-Ep 数据集生成器
--------------------------------------------------------------------------------
核心特性：
  - 真实物理抓取（freejoint 水瓶 + 全量 Revo 2 碰撞 STL 网格 + 真实重力 -9.81 m/s²），
    绝无虚拟焊点；仅保存真实物理提起 >= 80 mm 且未倾倒的验证回合。
  - 严格执行「大拇指大关节 ch1=900 最大位全程保持 -> PRE_APPROACH -> ENVELOP_APPROACH
    -> PROPRIOCEPTIVE_WRAP -> CURRENT_HOLD -> LIFT_VERIFY (+120 mm)」。
  - 在 BOTTLE_X_RANGE × BOTTLE_Y_RANGE 内采用分层抖动采样覆盖全区，
    水瓶质量均匀覆盖 [0.25, 0.50] kg（半瓶到接近满瓶）。

运行命令（隔离环境 E:\\rm65\\il_env）：
  E:\\rm65\\il_env\\Scripts\\python.exe E:\\rm65\\digital_twin\\bottle_grasp\\generate_bottle_dataset.py --episodes 50
"""

import argparse
import math
import os
import shutil
import sys
import time
from typing import List, Tuple

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from sim_bottle_env import (  # noqa: E402
    BOTTLE_X_RANGE,
    BOTTLE_Y_RANGE,
    RM65BottleGraspSimEnv,
)

DEFAULT_DATASET_ROOT = os.path.join(PKG_DIR, "datasets", "bottle_grasp_il")
DEFAULT_REPO_ID = "local/rm65_bottle_grasp_il"
DEFAULT_MASS_RANGE_KG: Tuple[float, float] = (0.25, 0.50)
TASK_DESCRIPTION = (
    "Grasp standing 550mL water bottle with RM65-BI and Revo 2 left hand "
    "(thumb aux ch1=900 max from start, side envelop, wrap, and lift +120mm)"
)


def _sample_stratified_targets(
    num_episodes: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    mass_range: Tuple[float, float],
    rng: np.random.Generator,
) -> List[Tuple[float, float, float]]:
    """
    生成分层抖动 (x, y, mass_kg) 采样点，确保 50 条示范均匀覆盖桌面矩形区域四角、边缘、
    中心以及 [0.25, 0.50] kg 质量区间，避免纯随机采样产生局部空白。
    """
    if num_episodes == 50:
        nx, ny = 5, 10
    else:
        nx = max(1, int(round(math.sqrt(float(num_episodes) * 0.7))))
        ny = max(1, int(math.ceil(float(num_episodes) / float(nx))))

    dx = (x_range[1] - x_range[0]) / float(nx)
    dy = (y_range[1] - y_range[0]) / float(ny)

    xy_cells: List[Tuple[float, float]] = []
    for ix in range(nx):
        for iy in range(ny):
            bx = x_range[0] + (ix + float(rng.uniform(0.08, 0.92))) * dx
            by = y_range[0] + (iy + float(rng.uniform(0.08, 0.92))) * dy
            xy_cells.append((bx, by))

    perm_xy = rng.permutation(len(xy_cells))
    chosen_xy = [xy_cells[int(i)] for i in perm_xy[:num_episodes]]

    # 质量同样分层抖动后随机打乱配对
    dm = (mass_range[1] - mass_range[0]) / float(max(1, num_episodes))
    masses = [
        mass_range[0] + (k + float(rng.uniform(0.05, 0.95))) * dm
        for k in range(num_episodes)
    ]
    perm_m = rng.permutation(num_episodes)

    return [
        (float(chosen_xy[i][0]), float(chosen_xy[i][1]), float(masses[int(perm_m[i])]))
        for i in range(num_episodes)
    ]


def generate_dataset(
    num_episodes: int = 50,
    fps: int = 15,
    img_height: int = 240,
    img_width: int = 320,
    dataset_root: str = DEFAULT_DATASET_ROOT,
    repo_id: str = DEFAULT_REPO_ID,
    seed: int = 42,
    mass_min_kg: float = DEFAULT_MASS_RANGE_KG[0],
    mass_max_kg: float = DEFAULT_MASS_RANGE_KG[1],
    min_lift_mm: float = 80.0,
) -> dict:
    if os.path.exists(dataset_root):
        shutil.rmtree(dataset_root)

    features = {
        "observation.images.cam_front": {
            "dtype": "image",
            "shape": (img_height, img_width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.cam_side": {
            "dtype": "image",
            "shape": (img_height, img_width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (12,),
            "names": [
                "rm65_j1_deg",
                "rm65_j2_deg",
                "rm65_j3_deg",
                "rm65_j4_deg",
                "rm65_j5_deg",
                "rm65_j6_deg",
                "hand_ch0_thumb_flex",
                "hand_ch1_thumb_aux",
                "hand_ch2_index",
                "hand_ch3_middle",
                "hand_ch4_ring",
                "hand_ch5_pinky",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (12,),
            "names": [
                "cmd_j1_deg",
                "cmd_j2_deg",
                "cmd_j3_deg",
                "cmd_j4_deg",
                "cmd_j5_deg",
                "cmd_j6_deg",
                "cmd_hand_ch0_thumb_flex",
                "cmd_hand_ch1_thumb_aux",
                "cmd_hand_ch2_index",
                "cmd_hand_ch3_middle",
                "cmd_hand_ch4_ring",
                "cmd_hand_ch5_pinky",
            ],
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=dataset_root,
        robot_type="rm65_bi_revo2_left",
        use_videos=False,
    )

    env = RM65BottleGraspSimEnv(img_height=img_height, img_width=img_width, fps=fps, seed=seed)
    sample_rng = np.random.default_rng(seed + 2026)
    planned_targets = _sample_stratified_targets(
        num_episodes=num_episodes,
        x_range=BOTTLE_X_RANGE,
        y_range=BOTTLE_Y_RANGE,
        mass_range=(mass_min_kg, mass_max_kg),
        rng=sample_rng,
    )

    t0 = time.monotonic()
    saved_episodes = 0
    attempts = 0
    rejected_ik = 0
    rejected_physics = 0
    lifts_mm: List[float] = []
    tilts_deg: List[float] = []
    pre_tilts_deg: List[float] = []
    forces_n: List[float] = []
    masses_saved: List[float] = []
    xs_saved: List[float] = []
    ys_saved: List[float] = []

    max_attempts = max(num_episodes * 3, num_episodes + 20)
    plan_idx = 0

    try:
        while saved_episodes < num_episodes and attempts < max_attempts:
            attempts += 1
            if plan_idx < len(planned_targets):
                bx, by, mass_kg = planned_targets[plan_idx]
                plan_idx += 1
            else:
                bx = float(sample_rng.uniform(*BOTTLE_X_RANGE))
                by = float(sample_rng.uniform(*BOTTLE_Y_RANGE))
                mass_kg = float(sample_rng.uniform(mass_min_kg, mass_max_kg))

            obs = env.reset(bottle_xy=(bx, by), bottle_mass_kg=mass_kg)
            traj = env.compute_expert_trajectory(bottle_xy=(bx, by))
            if not traj["ok"]:
                rejected_ik += 1
                print(
                    f"  [跳过 IK] attempt={attempts} xy=({bx:+.3f},{by:+.3f}) "
                    f"mass={mass_kg:.3f}kg | reason={traj['reason']}"
                )
                continue

            ep_frames = []
            pre_tilt_max = 0.0
            thumb_aux_ok = True
            waypoints = traj["waypoints"]

            for idx, wp in enumerate(waypoints):
                act12 = wp["arm_deg"] + wp["hand_pos"]
                if int(wp["hand_pos"][1]) != 900:
                    thumb_aux_ok = False
                act_arr = np.asarray(act12, dtype=np.float32)

                ep_frames.append(
                    {
                        "observation.images.cam_front": obs["cam_front"],
                        "observation.images.cam_side": obs["cam_side"],
                        "observation.state": obs["state"].copy(),
                        "action": act_arr,
                        "task": TASK_DESCRIPTION,
                    }
                )
                # 最后一步之后不再需要额外渲染给下一帧（但仍需检查物理状态）
                need_render = idx < (len(waypoints) - 1)
                obs = env.step_action(
                    act12,
                    hand_force_ma_6=wp["hand_force_ma"],
                    render_cameras=need_render,
                )
                if wp["stage"] in ("PRE_APPROACH", "ENVELOP_APPROACH"):
                    pre_tilt_max = max(pre_tilt_max, float(obs["bottle_tilt_deg"]))

            lift_mm = float(obs["bottle_lift_mm"])
            tilt_deg = float(obs["bottle_tilt_deg"])
            knocked = bool(obs["bottle_knocked"])
            f_tot = float(obs["contact_forces_n"]["total"])
            passed = (lift_mm >= min_lift_mm) and (not knocked) and thumb_aux_ok

            if not passed:
                rejected_physics += 1
                print(
                    f"  [丢弃物理未达标] attempt={attempts} xy=({bx:+.3f},{by:+.3f}) "
                    f"mass={mass_kg:.3f}kg | lift={lift_mm:5.1f}mm tilt={tilt_deg:4.1f}° "
                    f"knocked={knocked} thumb_aux_ok={thumb_aux_ok}"
                )
                continue

            for frame in ep_frames:
                dataset.add_frame(frame)
            dataset.save_episode()

            saved_episodes += 1
            lifts_mm.append(lift_mm)
            tilts_deg.append(tilt_deg)
            pre_tilts_deg.append(pre_tilt_max)
            forces_n.append(f_tot)
            masses_saved.append(mass_kg)
            xs_saved.append(bx)
            ys_saved.append(by)

            if saved_episodes == 1 or saved_episodes % 5 == 0 or saved_episodes == num_episodes:
                elapsed_so_far = time.monotonic() - t0
                print(
                    f"  [已保存 {saved_episodes:2d}/{num_episodes}] "
                    f"xy=({bx:+.3f},{by:+.3f}) mass={mass_kg:.2f}kg | "
                    f"frames={len(ep_frames)} | pre_tilt={pre_tilt_max:4.2f}° "
                    f"lift={lift_mm:5.1f}mm tilt={tilt_deg:4.2f}° F={f_tot:5.1f}N | "
                    f"t={elapsed_so_far:.1f}s"
                )
    finally:
        dataset.finalize()
        env.close()

    elapsed = time.monotonic() - t0
    if saved_episodes < num_episodes:
        raise RuntimeError(
            f"仅收集到 {saved_episodes}/{num_episodes} 条物理验证通过轨迹 "
            f"(attempts={attempts}, rejected_ik={rejected_ik}, rejected_physics={rejected_physics})"
        )

    summary = {
        "dataset_root": dataset_root,
        "repo_id": repo_id,
        "episodes_saved": int(saved_episodes),
        "attempts": int(attempts),
        "rejected_ik": int(rejected_ik),
        "rejected_physics": int(rejected_physics),
        "total_frames": int(len(dataset)),
        "frames_per_episode": int(len(dataset) // max(1, saved_episodes)),
        "fps": int(fps),
        "image_shape": [int(img_height), int(img_width), 3],
        "state_dim": 12,
        "action_dim": 12,
        "x_range_actual": [round(float(min(xs_saved)), 4), round(float(max(xs_saved)), 4)],
        "y_range_actual": [round(float(min(ys_saved)), 4), round(float(max(ys_saved)), 4)],
        "mass_range_kg_actual": [round(float(min(masses_saved)), 4), round(float(max(masses_saved)), 4)],
        "lift_mm_mean": round(float(np.mean(lifts_mm)), 2),
        "lift_mm_min": round(float(np.min(lifts_mm)), 2),
        "lift_mm_max": round(float(np.max(lifts_mm)), 2),
        "tilt_deg_mean": round(float(np.mean(tilts_deg)), 2),
        "tilt_deg_max": round(float(np.max(tilts_deg)), 2),
        "pre_tilt_deg_max": round(float(np.max(pre_tilts_deg)), 2),
        "contact_force_n_mean": round(float(np.mean(forces_n)), 2),
        "generation_time_sec": round(float(elapsed), 2),
    }

    print("\n" + "=" * 78)
    print(f"[LeRobot 真实物理抓瓶数据集生成完成] {dataset_root}")
    print(
        f"  保存回合数={summary['episodes_saved']} (尝试={attempts}, "
        f"IK跳过={rejected_ik}, 物理丢弃={rejected_physics}) | "
        f"总帧数={summary['total_frames']} ({summary['frames_per_episode']} 帧/回合 @ {fps} Hz)"
    )
    print(
        f"  位置范围 X=[{summary['x_range_actual'][0]:+.4f}, {summary['x_range_actual'][1]:+.4f}] m, "
        f"Y=[{summary['y_range_actual'][0]:+.4f}, {summary['y_range_actual'][1]:+.4f}] m | "
        f"质量=[{summary['mass_range_kg_actual'][0]:.3f}, {summary['mass_range_kg_actual'][1]:.3f}] kg"
    )
    print(
        f"  专家物理抬升均值={summary['lift_mm_mean']:.2f} mm "
        f"(min={summary['lift_mm_min']:.2f}, max={summary['lift_mm_max']:.2f}) | "
        f"最终倾角均值={summary['tilt_deg_mean']:.2f}° (max={summary['tilt_deg_max']:.2f}°) | "
        f"入窝前最大扰动={summary['pre_tilt_deg_max']:.2f}°"
    )
    print(f"  耗时={summary['generation_time_sec']:.2f} s")
    print("=" * 78)
    return summary


def main():
    ap = argparse.ArgumentParser(description="生成 RM65-BI + Revo 2 自由水瓶抓举 50-Ep LeRobot 数据集")
    ap.add_argument("--episodes", type=int, default=50, help="物理验证通过的示范回合数，默认 50")
    ap.add_argument("--fps", type=int, default=15, help="录制帧率，默认 15 Hz")
    ap.add_argument("--root", default=DEFAULT_DATASET_ROOT, help="数据集保存目录")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="LeRobot repo_id")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--mass-min", type=float, default=DEFAULT_MASS_RANGE_KG[0], help="水瓶最小质量 (kg)")
    ap.add_argument("--mass-max", type=float, default=DEFAULT_MASS_RANGE_KG[1], help="水瓶最大质量 (kg)")
    args = ap.parse_args()
    generate_dataset(
        num_episodes=args.episodes,
        fps=args.fps,
        dataset_root=args.root,
        repo_id=args.repo_id,
        seed=args.seed,
        mass_min_kg=args.mass_min,
        mass_max_kg=args.mass_max,
    )


if __name__ == "__main__":
    main()
