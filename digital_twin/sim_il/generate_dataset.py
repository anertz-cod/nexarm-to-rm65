#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MuJoCo 双外置 Astra Pro + Unitree L2 虚拟模仿学习数据集生成器（LeRobot 标准格式）
---------------------------------------------------------------------------
运行命令（使用隔离环境 E:\rm65\il_env）：
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\sim_il\generate_dataset.py --episodes 50
"""

import argparse
import os
import shutil
import time

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from sim_env import RM65BCapSimEnv

SIM_IL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SIM_IL_DIR, "datasets", "rm65_b_align_cap")
DEFAULT_REPO_ID = "local/rm65_b_align_cap"


def generate_dataset(
    num_episodes: int = 50,
    fps: int = 15,
    img_height: int = 240,
    img_width: int = 320,
    dataset_root: str = DEFAULT_DATASET_ROOT,
    repo_id: str = DEFAULT_REPO_ID,
    seed: int = 42,
):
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
            "shape": (9,),
            "names": [
                "rm65_b_j1_deg",
                "rm65_b_j2_deg",
                "rm65_b_j3_deg",
                "rm65_b_j4_deg",
                "rm65_b_j5_deg",
                "rm65_b_j6_deg",
                "lidar_rel_x_m",
                "lidar_rel_y_m",
                "lidar_rel_z_m",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": [
                "cmd_j1_deg",
                "cmd_j2_deg",
                "cmd_j3_deg",
                "cmd_j4_deg",
                "cmd_j5_deg",
                "cmd_j6_deg",
            ],
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=dataset_root,
        robot_type="rm65_b_revo2",
        use_videos=False,
    )

    env = RM65BCapSimEnv(img_height=img_height, img_width=img_width, fps=fps, seed=seed)
    t0 = time.monotonic()
    final_xy_errs = []
    final_z_errs = []

    try:
        for ep in range(num_episodes):
            obs = env.reset()
            waypoints = env.compute_expert_waypoints(env.bottle_xy)

            for act_deg in waypoints:
                act_arr = np.asarray(act_deg, dtype=np.float32)
                dataset.add_frame(
                    {
                        "observation.images.cam_front": obs["cam_front"],
                        "observation.images.cam_side": obs["cam_side"],
                        "observation.state": obs["state"],
                        "action": act_arr,
                        "task": "Align RM65-B Revo 2 directly above the water bottle cap for unscrewing",
                    }
                )
                obs = env.step_action_deg(act_deg)

            dataset.save_episode()
            xy_mm, z_mm, _ = env.get_cap_error_mm()
            final_xy_errs.append(xy_mm)
            final_z_errs.append(z_mm)
            if (ep + 1) % 10 == 0 or ep == 0:
                print(
                    f"  [已生成 {ep+1:3d}/{num_episodes}] 水瓶=({env.bottle_xy[0]:.3f},{env.bottle_xy[1]:+.3f}) "
                    f"| 帧数={len(waypoints)} | 终点误差 XY={xy_mm:4.1f}mm, Z相对瓶盖={z_mm:+5.1f}mm"
                )
    finally:
        dataset.finalize()
        env.close()

    elapsed = time.monotonic() - t0
    print("\n" + "=" * 74)
    print(f"[LeRobot 仿真数据集生成完成] {dataset_root}")
    print(f"  总轨迹数={num_episodes} | 总帧数={len(dataset)} | 耗时={elapsed:.1f}s")
    print(
        f"  专家终点精度 | XY均值={np.mean(final_xy_errs):.2f}mm (max={np.max(final_xy_errs):.2f}mm) "
        f"| Z相对瓶盖均值={np.mean(final_z_errs):+.2f}mm"
    )
    print("=" * 74)


def main():
    ap = argparse.ArgumentParser(description="生成 RM65-B 瓶盖对准 LeRobot 仿真数据集")
    ap.add_argument("--episodes", type=int, default=50, help="生成示范条数，默认 50")
    ap.add_argument("--fps", type=int, default=15, help="录制帧率，默认 15 Hz")
    ap.add_argument("--root", default=DEFAULT_DATASET_ROOT, help="数据集保存目录")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate_dataset(num_episodes=args.episodes, fps=args.fps, dataset_root=args.root, seed=args.seed)


if __name__ == "__main__":
    main()
