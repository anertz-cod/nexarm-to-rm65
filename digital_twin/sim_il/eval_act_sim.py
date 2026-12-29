#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-B 虚拟模仿学习（ACT_AlignCap + Unitree L2 门控 + 棘轮拧盖原语）闭环评测与演示脚本
---------------------------------------------------------------------------
运行命令（使用隔离环境 E:\rm65\il_env）：
  1. 无窗口定量评测 10 轮未见随机水瓶位姿：
     E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\sim_il\eval_act_sim.py --episodes 10
  2. 打开 MuJoCo 3D 窗口观看 ACT 神经网络自主找瓶盖并执行 3 轮 J6 棘轮拧盖：
     E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\sim_il\eval_act_sim.py --view --episodes 5
"""

import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from sim_env import RM65BCapSimEnv

SIM_IL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPTS_ROOT = os.path.join(SIM_IL_DIR, "outputs", "act_align_cap", "checkpoints")
DEFAULT_MODEL_DIR = os.path.join(DEFAULT_CKPTS_ROOT, "last", "pretrained_model")


def resolve_model_dir(model_dir: str) -> str:
    """若 Windows 未开启开发者模式导致 checkpoints/last 软链接未创建，自动定位最新编号 checkpoint。"""
    if os.path.isdir(model_dir):
        return model_dir
    if os.path.isdir(DEFAULT_CKPTS_ROOT):
        subs = sorted(
            [
                d for d in os.listdir(DEFAULT_CKPTS_ROOT)
                if d.isdigit() and os.path.isdir(os.path.join(DEFAULT_CKPTS_ROOT, d, "pretrained_model"))
            ]
        )
        if subs:
            return os.path.join(DEFAULT_CKPTS_ROOT, subs[-1], "pretrained_model")
    return model_dir


def obs_to_policy_batch(obs: dict) -> dict:
    """将环境观测转为 LeRobot 0.4.4 预处理管线期望的 Tensor 字典（CHW float32 [0,1]）。"""
    front = torch.from_numpy(obs["cam_front"]).permute(2, 0, 1).float() / 255.0
    side = torch.from_numpy(obs["cam_side"]).permute(2, 0, 1).float() / 255.0
    state = torch.from_numpy(obs["state"]).float()
    return {
        "observation.images.cam_front": front.unsqueeze(0),
        "observation.images.cam_side": side.unsqueeze(0),
        "observation.state": state.unsqueeze(0),
    }


def evaluate(
    model_dir: str = DEFAULT_MODEL_DIR,
    num_episodes: int = 10,
    max_steps: int = 55,
    view: bool = False,
    seed: int = 2026,
    device: str = "cuda",
):
    model_dir = resolve_model_dir(model_dir)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"未找到训练好的 ACT 模型目录: {model_dir}")

    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[加载模型] {model_dir} -> device={use_device}")
    policy = ACTPolicy.from_pretrained(model_dir)
    policy.to(use_device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=model_dir,
    )

    env = RM65BCapSimEnv(img_height=240, img_width=320, fps=15, seed=seed)
    xy_errs = []
    z_errs = []
    gate_pass_cnt = 0

    def _run_all(viewer=None):
        nonlocal gate_pass_cnt
        for ep in range(num_episodes):
            if viewer is not None and not viewer.is_running():
                break
            obs = env.reset()
            policy.reset()
            if viewer is not None:
                viewer.sync()

            for step in range(max_steps):
                if viewer is not None and not viewer.is_running():
                    break
                batch = obs_to_policy_batch(obs)
                batch = preprocessor(batch)
                with torch.inference_mode():
                    action_norm = policy.select_action(batch)
                action = postprocessor(action_norm)
                act_deg = action.squeeze(0).detach().cpu().numpy().tolist()

                obs = env.step_action_deg(act_deg, viewer=viewer)
                if viewer is not None:
                    time.sleep(0.03)

            passed, gate_info = env.check_l2_gate(max_xy_mm=25.0, max_z_mm=35.0)
            xy_errs.append(gate_info["xy_err_mm"])
            z_errs.append(gate_info["z_above_cap_mm"])
            if passed:
                gate_pass_cnt += 1
                spin_deg, lift_mm = env.run_ratchet_unscrew_primitive(
                    rounds=3,
                    viewer=viewer,
                    sleep_s=(0.055 if viewer is not None else 0.0),
                    contact_pause_s=1.0,
                )
                status = f"PASS -> 3轮拧盖 (瓶盖实转 {spin_deg:+.1f}°, 旋升 {lift_mm:+.2f}mm)"
            else:
                status = "MISS (L2门控拦截，防半空误触发)"

            print(
                f"  [评测 {ep+1:2d}/{num_episodes}] 未见水瓶=({env.bottle_xy[0]:.3f},{env.bottle_xy[1]:+.3f}) "
                f"| ACT 终点 XY误差={gate_info['xy_err_mm']:5.1f}mm, Z相对瓶盖={gate_info['z_above_cap_mm']:+5.1f}mm "
                f"| L2命中瓶={gate_info['l2_bottle_hits']} | {status}"
            )

    try:
        if view:
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                viewer.cam.lookat[:] = [0.34, 0.02, 0.30]
                viewer.cam.distance = 1.15
                viewer.cam.azimuth = 90.0
                viewer.cam.elevation = -24.0
                _run_all(viewer=viewer)
        else:
            _run_all(viewer=None)
    finally:
        env.close()

    n_done = len(xy_errs)
    if n_done > 0:
        sr = 100.0 * gate_pass_cnt / n_done
        print("\n" + "=" * 76)
        print(f"[ACT_AlignCap + L2 门控 + 棘轮拧盖 仿真闭环评测汇总]")
        print(f"  未见随机瓶位测试数 : {n_done}")
        print(f"  对准+门控+拧盖成功率: {gate_pass_cnt}/{n_done} ({sr:.1f}%)")
        print(f"  XY 对准误差均值     : {np.mean(xy_errs):.2f} mm (最大 {np.max(xy_errs):.2f} mm)")
        print(f"  Z 相对瓶盖高度均值  : {np.mean(z_errs):+.2f} mm (目标 +15.0 mm)")
        print("=" * 76)


def run_expert_preview(num_episodes: int = 3, seed: int = 7):
    """直接用官方 IK 专家轨迹在 MuJoCo 3D 窗口展示新水瓶模型 + 零穿模指尖碰撞 + 3 轮物理拧盖。"""
    env = RM65BCapSimEnv(img_height=240, img_width=320, fps=15, seed=seed)
    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = [0.35, 0.00, 0.23]
            viewer.cam.distance = 0.45
            viewer.cam.azimuth = 138.0
            viewer.cam.elevation = -18.0
            for ep in range(num_episodes):
                if not viewer.is_running():
                    break
                env.reset()
                viewer.sync()
                wps = env.compute_expert_waypoints(env.bottle_xy, n_approach=38, n_descend=26, n_hold=6)
                for w in wps:
                    if not viewer.is_running():
                        break
                    env.step_action_deg(w, viewer=viewer)
                    time.sleep(0.055)
                spin_deg, lift_mm = env.run_ratchet_unscrew_primitive(
                    rounds=3, viewer=viewer, sleep_s=0.055, contact_pause_s=1.0
                )
                print(
                    f"  [物理碰撞演示 {ep+1}/{num_episodes}] 水瓶=({env.bottle_xy[0]:.3f},{env.bottle_xy[1]:+.3f}) "
                    f"| 瓶盖真实物理旋拧={spin_deg:+.1f}°, 螺纹抬升={lift_mm:+.2f}mm"
                )
                time.sleep(1.2)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description="评测训练好的 RM65-B ACT_AlignCap 策略")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="pretrained_model 路径")
    ap.add_argument("--episodes", type=int, default=10, help="评测轮数（未见随机水瓶位姿）")
    ap.add_argument("--max-steps", type=int, default=55, help="每轮 ACT 最大步数")
    ap.add_argument("--view", action="store_true", help="打开 MuJoCo 3D 窗口可视化观看")
    ap.add_argument("--demo-expert", action="store_true", help="近景演示新版盒马水瓶 + 零穿模手指碰撞拧盖（不依赖旧权重）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.demo_expert:
        run_expert_preview(num_episodes=min(args.episodes, 5), seed=args.seed)
        return
    evaluate(
        model_dir=args.model_dir,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        view=args.view,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
