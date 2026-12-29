#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
市面上 6 款主流商用瓶装水/茶饮：真实物理碰撞压力测试 + LeRobot ACT 闭环训练与评测基准
--------------------------------------------------------------------------------
严格隔离在 E:\\rm65\\digital_twin\\bottle_grasp\\，绝不修改外部任何文件。

包含 4 个可分阶段执行（也可串联执行）的科学实验阶段：
  1. physics  : 6 款商用瓶 × 30 轮 = 180 轮真实 MuJoCo 物理碰撞 + 定位噪声 + 表面摩擦 + 压瘪压力测试
                （3 个真实工况 × 10 轮，所有瓶型面对完全相同的随机种子与扰动序列，零偏袒！）
  2. datasets : 为全部 6 款商用瓶生成独立 LeRobot 0.4.4 数据集（默认每瓶 30 条 15 Hz 双目示范）
                保存至 E:\\rm65\\digital_twin\\bottle_grasp\\datasets\\multi_bottle_<key>\\
  3. train    : 检测 GPU 显存安全共存（与并发子任务和平共享 RTX 5070 8GB），为全部 6 款商用瓶
                分别训练独立 LeRobot ACT 策略（700 steps, batch_size=8, AMP）
                保存至 E:\\rm65\\digital_twin\\bottle_grasp\\outputs\\act_multi_<key>\\
  4. eval     : 对全部 6 款训练好的 ACT 策略执行 12 轮未见随机位姿 + ±4 mm 相机微扰 + 满瓶负载
                全闭环真实物理评测，汇总排序并输出 multi_bottle_benchmark_report.json。

统一严格成功判定标准（全部 6 款瓶完全一致）：
  - 无抓前碰倒 : pre_tilt_deg < 12.0°
  - 真实提稳   : 悬停结束 bottle_lift_mm >= 80.0 mm 且 final_tilt_deg < 18.0°
  - 无 PET 压瘪: 抓取及上提全过程峰值单侧径向夹紧力 peak_radial_squeeze_n <= spec.crush_limit_n
"""

import argparse
from datetime import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from multi_bottle_catalog import (  # noqa: E402
    BOTTLE_CATALOG,
    BOTTLE_KEYS,
    BottleSpec,
    MultiBottleGraspSimEnv,
    build_all_multi_bottle_scenes,
    get_bottle_spec,
)
from sim_bottle_env import (  # noqa: E402
    BOTTLE_X_RANGE,
    BOTTLE_Y_RANGE,
    DEFAULT_OPEN_FORCE_MA,
)

DATASETS_ROOT = os.path.join(PKG_DIR, "datasets")
OUTPUTS_ROOT = os.path.join(PKG_DIR, "outputs")
REPORT_JSON_PATH = os.path.join(PKG_DIR, "multi_bottle_benchmark_report.json")
LEROBOT_TRAIN_EXE = r"E:\rm65\il_env\Scripts\lerobot-train.exe"

# 统一严格判定阈值（全部 6 款商用瓶零差别执行）
MAX_PRE_TILT_DEG = 12.0
MIN_LIFT_MM = 80.0
MAX_FINAL_TILT_DEG = 18.0

# 统一电流限幅柔顺包络目标（模拟真实 Revo 2 电流控制模式：目标角闭合至 435~440，靠电流上限柔性停位）
DEMO_WRAP_POS = [430, 900, 430, 430, 430, 430]
DEMO_GRIP_MA = [320, 800, 320, 320, 320, 320]


# ---------------------------------------------------------------------------
# 持久化报告读写工具
# ---------------------------------------------------------------------------
def load_report() -> Dict[str, Any]:
    if os.path.exists(REPORT_JSON_PATH):
        try:
            with open(REPORT_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "schema_version": "1.0",
        "updated_at": "",
        "criteria": {
            "max_pre_tilt_deg": MAX_PRE_TILT_DEG,
            "min_lift_mm": MIN_LIFT_MM,
            "max_final_tilt_deg": MAX_FINAL_TILT_DEG,
            "crush_rule": "peak_radial_squeeze_n <= spec.crush_limit_n",
        },
        "catalog": {},
        "physics_stress_benchmark": {},
        "datasets": {},
        "act_training": {},
        "act_closed_loop_eval": {},
        "ranking": [],
        "winner": {},
    }


def save_report(report: Dict[str, Any]) -> None:
    report["updated_at"] = datetime.now().isoformat(timespec="seconds")
    # 始终写入完整 6 款瓶规格字典
    for k in BOTTLE_KEYS:
        sp = BOTTLE_CATALOG[k]
        report["catalog"][k] = {
            "brand_cn": sp.brand_cn,
            "brand_en": sp.brand_en,
            "neck_spec": sp.neck_spec,
            "body_shape": sp.body_shape,
            "max_body_od_mm": sp.max_body_od_mm,
            "waist_od_mm": sp.waist_od_mm,
            "base_od_mm": sp.base_od_mm,
            "total_height_mm": sp.total_height_mm,
            "cap_od_mm": sp.cap_od_mm,
            "cap_od_range_mm": list(sp.cap_od_range_mm),
            "cap_height_mm": sp.cap_height_mm,
            "empty_mass_g": sp.empty_mass_g,
            "full_mass_g": sp.full_mass_g,
            "test_fill_range_kg": list(sp.test_fill_range_kg),
            "pet_stiffness": sp.pet_stiffness,
            "crush_limit_n": sp.crush_limit_n,
            "surface_friction": sp.surface_friction,
            "grasp_z_m": sp.grasp_z_m,
            "notes_cn": sp.notes_cn,
        }
    os.makedirs(os.path.dirname(REPORT_JSON_PATH), exist_ok=True)
    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _dominant_failure_mode(knocks: int, slips: int, crushes: int, total: int) -> str:
    if knocks == 0 and slips == 0 and crushes == 0:
        return "None (0 failures)"
    counts = [("PET Wall Crush", crushes), ("Slip / Tilt Out", slips), ("Pre-Grasp Knock", knocks)]
    counts.sort(key=lambda x: x[1], reverse=True)
    top_name, top_cnt = counts[0]
    if top_cnt == 0:
        return "None"
    parts = [f"{n} ({c}/{total})" for n, c in counts if c > 0]
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Phase 1A: 6 款商用瓶 × 30 轮真实物理 + 扰动压力基准测试
# ---------------------------------------------------------------------------
def _generate_common_stress_trials(n_trials: int = 30, seed: int = 202604) -> List[Dict[str, Any]]:
    """
    生成完全公平的 30 组共享扰动试次（3 个真实物理工况各占 1/3）：
      - dry_nominal_6mm     : 干燥标签标称摩擦 (1.0x mu) + ±6 mm 双目定位误差 + 340 mA 标准包络
      - bare_pet_slip_6mm   : 冰镇/光面裸 PET 低摩擦 (0.38x mu) + ±6 mm 误差 + 230 mA 防压瘪轻握
      - astra_depth_mixed   : 透明瓶深度误差 (±18 mm XY / ±6 mm Z) + 中等裸瓶摩擦 (0.55x mu) + 320 mA
    所有 6 款商用瓶按完全相同的归一化装水比例、XY 坐标、偏航角、定位噪声逐轮测试！
    """
    rng = np.random.default_rng(seed)
    regimes = [
        ("dry_nominal_6mm", 0.006, 0.004, 1.00, 440, 340),
        ("bare_pet_slip_6mm", 0.006, 0.004, 0.38, 440, 230),
        ("astra_depth_mixed", 0.018, 0.006, 0.55, 440, 320),
    ]
    trials: List[Dict[str, Any]] = []
    per_reg = n_trials // len(regimes)
    rem = n_trials - per_reg * len(regimes)
    for r_idx, (r_name, xy_n, z_n, mu_sc, wrap_v, ma_v) in enumerate(regimes):
        cnt = per_reg + (1 if r_idx < rem else 0)
        for k in range(cnt):
            bx = float(rng.uniform(*BOTTLE_X_RANGE))
            by = float(rng.uniform(*BOTTLE_Y_RANGE))
            # 一半为满瓶 (fill_frac=1.0)，一半覆盖半满~满瓶区间
            fill_frac = 1.0 if (k % 2 == 0) else float(rng.uniform(0.15, 0.95))
            yaw_deg = float(rng.uniform(0.0, 90.0))
            dx = float(rng.uniform(-xy_n, xy_n))
            dy = float(rng.uniform(-xy_n, xy_n))
            dz = float(rng.uniform(-z_n, z_n))
            trials.append(
                {
                    "trial_idx": len(trials),
                    "regime": r_name,
                    "bx": bx,
                    "by": by,
                    "fill_frac": fill_frac,
                    "yaw_deg": yaw_deg,
                    "dx": dx,
                    "dy": dy,
                    "dz": dz,
                    "mu_scale": mu_sc,
                    "wrap_v": wrap_v,
                    "ma_v": ma_v,
                }
            )
    return trials


def run_physics_stress_benchmark(
    bottle_keys: Sequence[str],
    n_trials: int = 30,
    seed: int = 202604,
) -> Dict[str, Any]:
    print("\n" + "=" * 92)
    print(f"[Phase 1A] 6 款商用瓶真实物理碰撞 + 扰动压力基准测试 ({n_trials} trials × {len(bottle_keys)} bottles)")
    print("=" * 92)
    build_all_multi_bottle_scenes()
    common_trials = _generate_common_stress_trials(n_trials=n_trials, seed=seed)
    results: Dict[str, Any] = {}

    for key in bottle_keys:
        spec = get_bottle_spec(key)
        t0 = time.monotonic()
        env = MultiBottleGraspSimEnv(key, enable_renderer=False, seed=seed)
        try:
            lift_ok = 0
            strict_ok = 0
            knocks = 0
            slips = 0
            crushes = 0
            ik_fails = 0
            lifts: List[float] = []
            pre_tilts: List[float] = []
            final_tilts: List[float] = []
            peak_sqs: List[float] = []
            regime_stats: Dict[str, Dict[str, int]] = {}
            trial_logs: List[Dict[str, Any]] = []

            for tr in common_trials:
                rname = tr["regime"]
                if rname not in regime_stats:
                    regime_stats[rname] = {"total": 0, "lift_ok": 0, "strict_ok": 0, "knock": 0, "slip": 0, "crush": 0}
                rs = regime_stats[rname]
                rs["total"] += 1

                # 动态应用当前试次对应的真实表面摩擦系数（干燥标签 vs 冰镇裸 PET）
                mu_eff = spec.surface_friction * float(tr["mu_scale"])
                for gid in env._geom_is_bottle_side:
                    env.model.geom_friction[gid, 0] = mu_eff

                m_lo, m_hi = spec.test_fill_range_kg
                mass_kg = m_lo + float(tr["fill_frac"]) * (m_hi - m_lo)

                env.reset(
                    bottle_xy=(tr["bx"], tr["by"]),
                    bottle_mass_kg=mass_kg,
                    bottle_yaw_deg=tr["yaw_deg"],
                    render_cameras=False,
                )
                wv = int(tr["wrap_v"])
                mv = int(tr["ma_v"])
                traj = env.compute_expert_trajectory(
                    target_xy=(tr["bx"] + tr["dx"], tr["by"] + tr["dy"]),
                    target_z_offset_m=tr["dz"],
                    wrap_pos_6=[wv, 900, wv, wv, wv, wv],
                    grip_force_ma_6=[mv, 800, mv, mv, mv, mv],
                )
                if not traj["ok"]:
                    ik_fails += 1
                    continue

                pre_tilt_max = 0.0
                peak_sq = 0.0
                last_lifts: List[float] = []
                obs = env.get_obs(render_cameras=False)
                n_wps = len(traj["waypoints"])
                for idx, wp in enumerate(traj["waypoints"]):
                    obs = env.step_action(
                        wp["arm_deg"] + wp["hand_pos"],
                        hand_force_ma_6=wp["hand_force_ma"],
                        render_cameras=False,
                    )
                    if wp["stage"] in ("PRE_APPROACH", "ENVELOP_APPROACH"):
                        pre_tilt_max = max(pre_tilt_max, obs["bottle_tilt_deg"])
                    else:
                        peak_sq = max(peak_sq, obs["radial_squeeze_n"])
                    if idx >= n_wps - 8:
                        last_lifts.append(obs["bottle_lift_mm"])

                final_lift = float(obs["bottle_lift_mm"])
                hold_min_lift = float(min(last_lifts)) if last_lifts else final_lift
                final_tilt = float(obs["bottle_tilt_deg"])

                knocked = bool(pre_tilt_max >= MAX_PRE_TILT_DEG)
                slipped = bool((not knocked) and (final_lift < MIN_LIFT_MM or hold_min_lift < (MIN_LIFT_MM - 5.0) or final_tilt >= MAX_FINAL_TILT_DEG))
                crushed = bool(peak_sq > spec.crush_limit_n)
                l_pass = (not knocked) and (not slipped)
                s_pass = l_pass and (not crushed)

                lift_ok += int(l_pass)
                strict_ok += int(s_pass)
                knocks += int(knocked)
                slips += int(slipped)
                crushes += int(crushed)
                rs["lift_ok"] += int(l_pass)
                rs["strict_ok"] += int(s_pass)
                rs["knock"] += int(knocked)
                rs["slip"] += int(slipped)
                rs["crush"] += int(crushed)

                lifts.append(final_lift)
                pre_tilts.append(pre_tilt_max)
                final_tilts.append(final_tilt)
                peak_sqs.append(peak_sq)
                trial_logs.append(
                    {
                        "trial": tr["trial_idx"],
                        "regime": rname,
                        "mass_g": round(mass_kg * 1000.0, 1),
                        "yaw_deg": round(tr["yaw_deg"], 1),
                        "xy_err_mm": round(float(np.hypot(tr["dx"], tr["dy"]) * 1000.0), 2),
                        "mu_eff": round(mu_eff, 3),
                        "pre_tilt_deg": round(pre_tilt_max, 2),
                        "lift_mm": round(final_lift, 1),
                        "final_tilt_deg": round(final_tilt, 2),
                        "peak_squeeze_n": round(peak_sq, 2),
                        "knocked": knocked,
                        "slipped": slipped,
                        "crushed": crushed,
                        "strict_pass": s_pass,
                    }
                )

            n_eff = max(1, len(trial_logs))
            elapsed = time.monotonic() - t0
            summary = {
                "n_trials": len(trial_logs),
                "ik_fails": ik_fails,
                "lift_success_count": lift_ok,
                "lift_success_rate": round(100.0 * lift_ok / n_eff, 2),
                "strict_success_count": strict_ok,
                "strict_success_rate": round(100.0 * strict_ok / n_eff, 2),
                "knock_count": knocks,
                "knock_rate": round(100.0 * knocks / n_eff, 2),
                "slip_count": slips,
                "slip_rate": round(100.0 * slips / n_eff, 2),
                "crush_count": crushes,
                "crush_rate": round(100.0 * crushes / n_eff, 2),
                "mean_lift_mm": round(float(np.mean(lifts)), 2) if lifts else 0.0,
                "mean_pre_tilt_deg": round(float(np.mean(pre_tilts)), 2) if pre_tilts else 0.0,
                "mean_final_tilt_deg": round(float(np.mean(final_tilts)), 2) if final_tilts else 0.0,
                "mean_peak_squeeze_n": round(float(np.mean(peak_sqs)), 2) if peak_sqs else 0.0,
                "max_peak_squeeze_n": round(float(np.max(peak_sqs)), 2) if peak_sqs else 0.0,
                "crush_safety_margin_n": round(spec.crush_limit_n - (float(np.mean(peak_sqs)) if peak_sqs else 0.0), 2),
                "dominant_failure_mode": _dominant_failure_mode(knocks, slips, crushes, n_eff),
                "per_regime": {
                    rn: {
                        **st,
                        "strict_sr_pct": round(100.0 * st["strict_ok"] / max(1, st["total"]), 1),
                        "lift_sr_pct": round(100.0 * st["lift_ok"] / max(1, st["total"]), 1),
                    }
                    for rn, st in regime_stats.items()
                },
                "elapsed_s": round(elapsed, 1),
                "trials": trial_logs,
            }
            results[key] = summary
            print(
                f"  {key:18s} | LiftSR={summary['lift_success_rate']:5.1f}% StrictSR={summary['strict_success_rate']:5.1f}% "
                f"| knock={knocks:2d} slip={slips:2d} crush={crushes:2d} "
                f"| lift={summary['mean_lift_mm']:5.1f}mm tilt={summary['mean_final_tilt_deg']:4.1f}° "
                f"sq={summary['mean_peak_squeeze_n']:4.1f}/{spec.crush_limit_n:.0f}N "
                f"| dry={summary['per_regime']['dry_nominal_6mm']['strict_sr_pct']:4.0f}% "
                f"bare={summary['per_regime']['bare_pet_slip_6mm']['strict_sr_pct']:4.0f}% "
                f"depth={summary['per_regime']['astra_depth_mixed']['strict_sr_pct']:4.0f}% ({elapsed:.1f}s)"
            )
        finally:
            env.close()

    report = load_report()
    report["physics_stress_benchmark"].update(results)
    save_report(report)
    return results


# ---------------------------------------------------------------------------
# Phase 1B: 全部 6 款商用瓶 LeRobot 数据集生成 (30 eps/瓶)
# ---------------------------------------------------------------------------
def generate_all_datasets(
    bottle_keys: Sequence[str],
    episodes_per_bottle: int = 30,
    fps: int = 15,
    img_height: int = 240,
    img_width: int = 320,
    seed: int = 42,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print("\n" + "=" * 92)
    print(f"[Phase 1B] 为 {len(bottle_keys)} 款商用瓶生成独立 LeRobot 数据集 ({episodes_per_bottle} eps/瓶, 15 Hz)")
    print("=" * 92)
    build_all_multi_bottle_scenes()
    os.makedirs(DATASETS_ROOT, exist_ok=True)
    ds_summary: Dict[str, Any] = {}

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
                "rm65_j1_deg", "rm65_j2_deg", "rm65_j3_deg",
                "rm65_j4_deg", "rm65_j5_deg", "rm65_j6_deg",
                "revo2_ch0_thumb_flex", "revo2_ch1_thumb_aux", "revo2_ch2_index",
                "revo2_ch3_middle", "revo2_ch4_ring", "revo2_ch5_pinky",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (12,),
            "names": [
                "cmd_j1_deg", "cmd_j2_deg", "cmd_j3_deg",
                "cmd_j4_deg", "cmd_j5_deg", "cmd_j6_deg",
                "cmd_ch0_thumb_flex", "cmd_ch1_thumb_aux", "cmd_ch2_index",
                "cmd_ch3_middle", "cmd_ch4_ring", "cmd_ch5_pinky",
            ],
        },
    }

    for b_idx, key in enumerate(bottle_keys):
        spec = get_bottle_spec(key)
        ds_root = os.path.join(DATASETS_ROOT, f"multi_bottle_{key}")
        repo_id = f"local/multi_bottle_{key}"
        info_path = os.path.join(ds_root, "meta", "info.json")

        if (not force_rebuild) and os.path.exists(info_path):
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            if int(info.get("total_episodes", 0)) >= episodes_per_bottle:
                print(f"  [跳过已存在] {key:18s} -> {ds_root} (eps={info.get('total_episodes')}, frames={info.get('total_frames')})")
                ds_summary[key] = {
                    "dataset_root": ds_root,
                    "repo_id": repo_id,
                    "episodes": int(info.get("total_episodes", 0)),
                    "total_frames": int(info.get("total_frames", 0)),
                    "reused": True,
                }
                continue

        if os.path.exists(ds_root):
            shutil.rmtree(ds_root)

        t0 = time.monotonic()
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            features=features,
            root=ds_root,
            robot_type="rm65_revo2_left",
            use_videos=False,
        )
        env = MultiBottleGraspSimEnv(
            key,
            img_height=img_height,
            img_width=img_width,
            fps=fps,
            seed=seed + 100 * b_idx,
            enable_renderer=True,
        )
        rng = np.random.default_rng(seed + 1000 + b_idx)
        saved_eps = 0
        attempts = 0
        lifts: List[float] = []
        task_str = f"Side-envelop grasp and lift {spec.brand_en} using RM65-BI and Revo 2 left hand (ch1=900)"

        try:
            while saved_eps < episodes_per_bottle and attempts < episodes_per_bottle * 2:
                attempts += 1
                bx = float(rng.uniform(*BOTTLE_X_RANGE))
                by = float(rng.uniform(*BOTTLE_Y_RANGE))
                mass_kg = float(rng.uniform(*spec.test_fill_range_kg))
                yaw_deg = float(rng.uniform(0.0, 90.0))

                obs = env.reset(
                    bottle_xy=(bx, by),
                    bottle_mass_kg=mass_kg,
                    bottle_yaw_deg=yaw_deg,
                    render_cameras=True,
                )
                traj = env.compute_expert_trajectory(
                    target_xy=(bx, by),
                    wrap_pos_6=DEMO_WRAP_POS,
                    grip_force_ma_6=DEMO_GRIP_MA,
                )
                if not traj["ok"]:
                    continue

                ep_frames = []
                for wp in traj["waypoints"]:
                    act12 = np.asarray(wp["arm_deg"] + [float(v) for v in wp["hand_pos"]], dtype=np.float32)
                    ep_frames.append(
                        {
                            "observation.images.cam_front": obs["cam_front"],
                            "observation.images.cam_side": obs["cam_side"],
                            "observation.state": obs["state"].copy(),
                            "action": act12,
                            "task": task_str,
                        }
                    )
                    obs = env.step_action(
                        wp["arm_deg"] + wp["hand_pos"],
                        hand_force_ma_6=wp["hand_force_ma"],
                        render_cameras=True,
                    )

                if obs["bottle_lift_mm"] >= MIN_LIFT_MM and (not obs["bottle_knocked"]):
                    for fr in ep_frames:
                        dataset.add_frame(fr)
                    dataset.save_episode()
                    saved_eps += 1
                    lifts.append(obs["bottle_lift_mm"])
        finally:
            dataset.finalize()
            env.close()

        elapsed = time.monotonic() - t0
        ds_summary[key] = {
            "dataset_root": ds_root,
            "repo_id": repo_id,
            "episodes": saved_eps,
            "attempts": attempts,
            "total_frames": int(len(dataset)),
            "demo_mean_lift_mm": round(float(np.mean(lifts)), 2) if lifts else 0.0,
            "elapsed_s": round(elapsed, 1),
            "reused": False,
        }
        print(
            f"  [数据集OK] {key:18s} | eps={saved_eps:2d}/{episodes_per_bottle} (attempts={attempts}) "
            f"| frames={len(dataset):4d} | demo_lift={ds_summary[key]['demo_mean_lift_mm']:5.1f}mm | {elapsed:.1f}s"
        )

    report = load_report()
    report["datasets"].update(ds_summary)
    save_report(report)
    return ds_summary


# ---------------------------------------------------------------------------
# Phase 2A: GPU 显存安全检查与全部 6 款商用瓶 LeRobot ACT 训练
# ---------------------------------------------------------------------------
def query_gpu_mem_mb() -> Tuple[int, int]:
    """查询 RTX 5070 当前显存占用 (used_mb, total_mb)。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        first = out.splitlines()[0]
        used_s, total_s = [x.strip() for x in first.split(",")[:2]]
        return int(used_s), int(total_s)
    except Exception:
        return 0, 8192


def wait_for_gpu_headroom(max_used_frac: float = 0.48, max_wait_s: int = 240) -> Tuple[int, int]:
    """若并发子任务正在高占用 GPU，礼貌等待显存回落，避免 OOM 冲突。"""
    t0 = time.monotonic()
    while True:
        used, total = query_gpu_mem_mb()
        frac = used / max(1.0, float(total))
        if frac <= max_used_frac or (time.monotonic() - t0) >= max_wait_s:
            return used, total
        print(
            f"  [GPU 共存等待] 当前显存 {used}/{total} MiB ({100.0*frac:.1f}% > {100.0*max_used_frac:.0f}%)，等待 20s..."
        )
        time.sleep(20)


def resolve_pretrained_model_dir(output_dir: str) -> Optional[str]:
    ckpts = os.path.join(output_dir, "checkpoints")
    last_dir = os.path.join(ckpts, "last", "pretrained_model")
    if os.path.isdir(last_dir):
        return last_dir
    if os.path.isdir(ckpts):
        subs = sorted(
            [
                d for d in os.listdir(ckpts)
                if d.isdigit() and os.path.isdir(os.path.join(ckpts, d, "pretrained_model"))
            ]
        )
        if subs:
            return os.path.join(ckpts, subs[-1], "pretrained_model")
    return None


def train_all_act_policies(
    bottle_keys: Sequence[str],
    steps: int = 700,
    batch_size: int = 8,
    num_workers: int = 2,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    print("\n" + "=" * 92)
    print(f"[Phase 2A] 训练全部 {len(bottle_keys)} 款商用瓶独立 LeRobot ACT 策略 (steps={steps}, bs={batch_size}, AMP)")
    print("=" * 92)
    os.makedirs(OUTPUTS_ROOT, exist_ok=True)
    train_summary: Dict[str, Any] = {}

    for key in bottle_keys:
        ds_root = os.path.join(DATASETS_ROOT, f"multi_bottle_{key}")
        repo_id = f"local/multi_bottle_{key}"
        out_dir = os.path.join(OUTPUTS_ROOT, f"act_multi_{key}")

        if not os.path.isdir(ds_root):
            raise FileNotFoundError(f"缺少 {key} 数据集: {ds_root}，请先运行 --phase datasets")

        existing = resolve_pretrained_model_dir(out_dir)
        if (not force_retrain) and existing is not None:
            print(f"  [跳过已训练] {key:18s} -> {existing}")
            train_summary[key] = {
                "output_dir": out_dir,
                "pretrained_model_dir": existing,
                "steps": steps,
                "batch_size": batch_size,
                "reused": True,
            }
            report = load_report()
            if key not in report.get("act_training", {}):
                report["act_training"][key] = train_summary[key]
                save_report(report)
            continue

        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)

        used_mb, total_mb = wait_for_gpu_headroom(max_used_frac=0.52, max_wait_s=240)
        eff_bs = batch_size if (used_mb / max(1.0, float(total_mb))) <= 0.45 else min(batch_size, 6)
        print(
            f"  [开始训练] {key:18s} | GPU显存={used_mb}/{total_mb} MiB | batch_size={eff_bs}, steps={steps}"
        )

        cmd = [
            LEROBOT_TRAIN_EXE,
            f"--dataset.repo_id={repo_id}",
            f"--dataset.root={ds_root}",
            f"--output_dir={out_dir}",
            "--policy.type=act",
            "--policy.chunk_size=25",
            "--policy.n_action_steps=8",
            "--policy.device=cuda",
            "--policy.use_amp=true",
            "--policy.push_to_hub=false",
            f"--batch_size={eff_bs}",
            f"--steps={steps}",
            f"--save_freq={steps}",
            "--log_freq=100",
            f"--num_workers={num_workers}",
            "--wandb.enable=false",
        ]

        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.monotonic() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")

        model_dir = resolve_pretrained_model_dir(out_dir)
        has_weights = model_dir is not None and os.path.isfile(os.path.join(model_dir, "model.safetensors"))
        is_win_symlink_err = ("WinError 1314" in combined) or ("symlink_to" in combined)
        if proc.returncode != 0 and not (has_weights and is_win_symlink_err):
            tail = "\n".join(combined.splitlines()[-30:])
            raise RuntimeError(f"ACT 训练失败 ({key}, exit={proc.returncode}):\n{tail}")

        # 提取最终 loss 日志
        losses = re.findall(r"loss:([0-9]+\.[0-9]+)", combined)
        final_loss = float(losses[-1]) if losses else None
        if model_dir is None or not has_weights:
            raise RuntimeError(f"训练结束但未找到 pretrained_model/model.safetensors: {out_dir}")

        train_summary[key] = {
            "output_dir": out_dir,
            "pretrained_model_dir": model_dir,
            "steps": steps,
            "batch_size": eff_bs,
            "final_loss": final_loss,
            "elapsed_s": round(elapsed, 1),
            "reused": False,
        }
        print(
            f"  [训练完成] {key:18s} | final_loss={final_loss} | elapsed={elapsed:.1f}s | {model_dir}"
        )

        # 每训完一瓶及时落盘，防止中途丢进度
        report = load_report()
        report["act_training"][key] = train_summary[key]
        save_report(report)

    return train_summary


# ---------------------------------------------------------------------------
# Phase 2B: 全部 6 款商用瓶 LeRobot ACT 闭环真实物理评测 (12 unseen trials/瓶)
# ---------------------------------------------------------------------------
def _obs_to_policy_batch(obs: Dict[str, Any]):
    import torch

    front = torch.from_numpy(obs["cam_front"]).permute(2, 0, 1).float() / 255.0
    side = torch.from_numpy(obs["cam_side"]).permute(2, 0, 1).float() / 255.0
    state = torch.from_numpy(obs["state"]).float()
    return {
        "observation.images.cam_front": front.unsqueeze(0),
        "observation.images.cam_side": side.unsqueeze(0),
        "observation.state": state.unsqueeze(0),
    }


def _generate_common_act_eval_trials(n_episodes: int = 12, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    为全部 6 款瓶生成完全一致的 12 轮未见闭环评测工况：
      - 前 6 轮: 干燥标称表面 (1.0x mu, 320 mA) + 满/重瓶 + ±4 mm 相机微扰 + 光照波动 + 随机 0~90° 偏航
      - 后 6 轮: 冰镇裸 PET 低摩擦 (0.42x mu, 260 mA) + 满/重瓶 + ±4 mm 相机微扰 + 光照波动 + 随机 0~90° 偏航
    """
    rng = np.random.default_rng(seed)
    trials: List[Dict[str, Any]] = []
    half = n_episodes // 2
    for ep in range(n_episodes):
        is_bare = ep >= half
        trials.append(
            {
                "ep": ep,
                "condition": "bare_pet_chilled" if is_bare else "dry_nominal",
                "bx": float(rng.uniform(*BOTTLE_X_RANGE)),
                "by": float(rng.uniform(*BOTTLE_Y_RANGE)),
                "fill_frac": float(rng.uniform(0.75, 1.0)) if (ep % 2 == 1) else 1.0,
                "yaw_deg": float(rng.uniform(0.0, 90.0)),
                "cam_jitter_m": 0.004,
                "light_scale": float(rng.uniform(0.88, 1.12)),
                "mu_scale": 0.42 if is_bare else 1.00,
                "grip_ma": 260 if is_bare else 320,
            }
        )
    return trials


def evaluate_all_act_policies(
    bottle_keys: Sequence[str],
    episodes_per_bottle: int = 12,
    max_steps: int = 92,
    seed: int = 2026,
    device: str = "cuda",
) -> Dict[str, Any]:
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    print("\n" + "=" * 92)
    print(f"[Phase 2B] 全部 {len(bottle_keys)} 款商用瓶 LeRobot ACT 全闭环未见位姿评测 ({episodes_per_bottle} trials/瓶)")
    print("=" * 92)
    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    common_trials = _generate_common_act_eval_trials(n_episodes=episodes_per_bottle, seed=seed)
    eval_summary: Dict[str, Any] = {}

    for key in bottle_keys:
        spec = get_bottle_spec(key)
        out_dir = os.path.join(OUTPUTS_ROOT, f"act_multi_{key}")
        model_dir = resolve_pretrained_model_dir(out_dir)
        if model_dir is None:
            raise FileNotFoundError(f"未找到 {key} 训练模型: {out_dir}")

        t0 = time.monotonic()
        policy = ACTPolicy.from_pretrained(model_dir)
        policy.to(use_device)
        policy.eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=model_dir,
        )

        env = MultiBottleGraspSimEnv(key, img_height=240, img_width=320, fps=15, seed=seed + 77, enable_renderer=True)
        try:
            lift_ok = 0
            strict_ok = 0
            knocks = 0
            slips = 0
            crushes = 0
            lifts: List[float] = []
            final_tilts: List[float] = []
            peak_sqs: List[float] = []
            cond_stats: Dict[str, Dict[str, int]] = {}
            ep_logs: List[Dict[str, Any]] = []

            for tr in common_trials:
                cname = tr["condition"]
                if cname not in cond_stats:
                    cond_stats[cname] = {"total": 0, "lift_ok": 0, "strict_ok": 0, "knock": 0, "slip": 0, "crush": 0}
                cs = cond_stats[cname]
                cs["total"] += 1

                mu_eff = spec.surface_friction * float(tr["mu_scale"])
                for gid in env._geom_is_bottle_side:
                    env.model.geom_friction[gid, 0] = mu_eff

                m_lo, m_hi = spec.test_fill_range_kg
                mass_kg = m_lo + float(tr["fill_frac"]) * (m_hi - m_lo)
                grip_ma_val = int(tr["grip_ma"])
                grip_ma_6 = [grip_ma_val, 800, grip_ma_val, grip_ma_val, grip_ma_val, grip_ma_val]

                obs = env.reset(
                    bottle_xy=(tr["bx"], tr["by"]),
                    bottle_mass_kg=mass_kg,
                    bottle_yaw_deg=tr["yaw_deg"],
                    cam_jitter_m=float(tr["cam_jitter_m"]),
                    light_scale=float(tr["light_scale"]),
                    render_cameras=True,
                )
                policy.reset()

                pre_tilt_max = 0.0
                peak_sq = 0.0
                last_lifts: List[float] = []
                grasp_started = False

                for step in range(max_steps):
                    batch = _obs_to_policy_batch(obs)
                    batch = preprocessor(batch)
                    with torch.inference_mode():
                        action_norm = policy.select_action(batch)
                    action = postprocessor(action_norm)
                    act_12 = action.squeeze(0).detach().cpu().numpy().tolist()

                    # 手指指令闭合过半前保持空载电流，闭合阶段切入 Revo 2 柔顺电流限幅
                    four_cmd_mean = float(np.mean(act_12[8:12]))
                    if four_cmd_mean >= 150.0:
                        grasp_started = True
                    f_ma = grip_ma_6 if grasp_started else DEFAULT_OPEN_FORCE_MA

                    obs = env.step_action(act_12, hand_force_ma_6=f_ma, render_cameras=True)
                    if not grasp_started:
                        pre_tilt_max = max(pre_tilt_max, obs["bottle_tilt_deg"])
                    else:
                        peak_sq = max(peak_sq, obs["radial_squeeze_n"])

                    if step >= max_steps - 8:
                        last_lifts.append(obs["bottle_lift_mm"])

                final_lift = float(obs["bottle_lift_mm"])
                hold_min_lift = float(min(last_lifts)) if last_lifts else final_lift
                final_tilt = float(obs["bottle_tilt_deg"])

                knocked = bool(pre_tilt_max >= MAX_PRE_TILT_DEG)
                slipped = bool((not knocked) and (final_lift < MIN_LIFT_MM or hold_min_lift < (MIN_LIFT_MM - 5.0) or final_tilt >= MAX_FINAL_TILT_DEG))
                crushed = bool(peak_sq > spec.crush_limit_n)
                l_pass = (not knocked) and (not slipped)
                s_pass = l_pass and (not crushed)

                lift_ok += int(l_pass)
                strict_ok += int(s_pass)
                knocks += int(knocked)
                slips += int(slipped)
                crushes += int(crushed)
                cs["lift_ok"] += int(l_pass)
                cs["strict_ok"] += int(s_pass)
                cs["knock"] += int(knocked)
                cs["slip"] += int(slipped)
                cs["crush"] += int(crushed)

                lifts.append(final_lift)
                final_tilts.append(final_tilt)
                peak_sqs.append(peak_sq)
                ep_logs.append(
                    {
                        "ep": tr["ep"],
                        "condition": cname,
                        "mass_g": round(mass_kg * 1000.0, 1),
                        "yaw_deg": round(tr["yaw_deg"], 1),
                        "pre_tilt_deg": round(pre_tilt_max, 2),
                        "lift_mm": round(final_lift, 1),
                        "final_tilt_deg": round(final_tilt, 2),
                        "peak_squeeze_n": round(peak_sq, 2),
                        "knocked": knocked,
                        "slipped": slipped,
                        "crushed": crushed,
                        "strict_pass": s_pass,
                    }
                )

            n_eff = max(1, len(ep_logs))
            elapsed = time.monotonic() - t0
            summary = {
                "model_dir": model_dir,
                "n_episodes": len(ep_logs),
                "lift_success_count": lift_ok,
                "lift_success_rate": round(100.0 * lift_ok / n_eff, 2),
                "strict_success_count": strict_ok,
                "strict_success_rate": round(100.0 * strict_ok / n_eff, 2),
                "knock_count": knocks,
                "knock_rate": round(100.0 * knocks / n_eff, 2),
                "slip_count": slips,
                "slip_rate": round(100.0 * slips / n_eff, 2),
                "crush_count": crushes,
                "crush_rate": round(100.0 * crushes / n_eff, 2),
                "mean_lift_mm": round(float(np.mean(lifts)), 2) if lifts else 0.0,
                "mean_final_tilt_deg": round(float(np.mean(final_tilts)), 2) if final_tilts else 0.0,
                "mean_peak_squeeze_n": round(float(np.mean(peak_sqs)), 2) if peak_sqs else 0.0,
                "max_peak_squeeze_n": round(float(np.max(peak_sqs)), 2) if peak_sqs else 0.0,
                "dominant_failure_mode": _dominant_failure_mode(knocks, slips, crushes, n_eff),
                "per_condition": {
                    cn: {
                        **st,
                        "strict_sr_pct": round(100.0 * st["strict_ok"] / max(1, st["total"]), 1),
                        "lift_sr_pct": round(100.0 * st["lift_ok"] / max(1, st["total"]), 1),
                    }
                    for cn, st in cond_stats.items()
                },
                "elapsed_s": round(elapsed, 1),
                "episodes": ep_logs,
            }
            eval_summary[key] = summary
            print(
                f"  [ACT评测] {key:18s} | LiftSR={summary['lift_success_rate']:5.1f}% StrictSR={summary['strict_success_rate']:5.1f}% "
                f"| kn={knocks:2d} sl={slips:2d} cr={crushes:2d} | lift={summary['mean_lift_mm']:5.1f}mm "
                f"tilt={summary['mean_final_tilt_deg']:4.1f}° sq={summary['mean_peak_squeeze_n']:4.1f}/{spec.crush_limit_n:.0f}N "
                f"| dry={summary['per_condition']['dry_nominal']['strict_sr_pct']:4.0f}% "
                f"bare={summary['per_condition']['bare_pet_chilled']['strict_sr_pct']:4.0f}% ({elapsed:.1f}s)"
            )
        finally:
            env.close()
            del policy
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        report = load_report()
        report["act_closed_loop_eval"][key] = eval_summary[key]
        save_report(report)

    return eval_summary


# ---------------------------------------------------------------------------
# 综合客观排序与 Markdown 排行榜输出
# ---------------------------------------------------------------------------
def compute_and_save_ranking() -> Dict[str, Any]:
    report = load_report()
    phys = report.get("physics_stress_benchmark", {})
    act = report.get("act_closed_loop_eval", {})

    rows: List[Dict[str, Any]] = []
    for key in BOTTLE_KEYS:
        sp = BOTTLE_CATALOG[key]
        p = phys.get(key, {})
        a = act.get(key, {})
        p_sr = float(p.get("strict_success_rate", 0.0))
        a_sr = float(a.get("strict_success_rate", 0.0))
        # 综合得分：ACT 闭环严格成功率 (50%) + 物理扰动压力测试严格成功率 (50%)
        # 平分决胜项：更小最终倾角、更高防压瘪安全裕度、更高平均提举高度
        combined_sr = 0.5 * p_sr + 0.5 * a_sr if (p and a) else (a_sr if a else p_sr)
        margin_n = sp.crush_limit_n - float(a.get("mean_peak_squeeze_n", p.get("mean_peak_squeeze_n", 0.0)))
        mean_tilt = float(a.get("mean_final_tilt_deg", p.get("mean_final_tilt_deg", 99.0)))
        mean_lift = float(a.get("mean_lift_mm", p.get("mean_lift_mm", 0.0)))

        # 合并主导失效模式
        fail_p = p.get("dominant_failure_mode", "N/A")
        fail_a = a.get("dominant_failure_mode", "N/A")
        if fail_p == "None (0 failures)" and fail_a == "None (0 failures)":
            dom_fail = "None (0 failures)"
        elif fail_a not in ("N/A", "None (0 failures)"):
            dom_fail = f"ACT: {fail_a}" + (f" | Phys: {fail_p}" if fail_p not in ("N/A", "None (0 failures)") else "")
        else:
            dom_fail = f"Phys: {fail_p}"

        rows.append(
            {
                "key": key,
                "brand_cn": sp.brand_cn,
                "brand_en": sp.brand_en,
                "neck_spec": sp.neck_spec,
                "max_body_od_mm": sp.max_body_od_mm,
                "waist_od_mm": sp.waist_od_mm,
                "cap_od_mm": sp.cap_od_mm,
                "cap_od_range_mm": list(sp.cap_od_range_mm),
                "crush_limit_n": sp.crush_limit_n,
                "physics_strict_sr_pct": round(p_sr, 2),
                "physics_lift_sr_pct": round(float(p.get("lift_success_rate", 0.0)), 2),
                "act_strict_sr_pct": round(a_sr, 2),
                "act_lift_sr_pct": round(float(a.get("lift_success_rate", 0.0)), 2),
                "combined_strict_sr_pct": round(combined_sr, 2),
                "mean_lift_mm": round(mean_lift, 2),
                "mean_final_tilt_deg": round(mean_tilt, 2),
                "crush_safety_margin_n": round(margin_n, 2),
                "dominant_failure_mode": dom_fail,
            }
        )

    rows.sort(
        key=lambda r: (
            r["combined_strict_sr_pct"],
            r["act_strict_sr_pct"],
            r["physics_strict_sr_pct"],
            -r["mean_final_tilt_deg"],
            r["crush_safety_margin_n"],
        ),
        reverse=True,
    )
    for idx, r in enumerate(rows, 1):
        r["rank"] = idx

    report["ranking"] = rows
    if rows:
        w = rows[0]
        report["winner"] = {
            "key": w["key"],
            "brand_cn": w["brand_cn"],
            "brand_en": w["brand_en"],
            "neck_spec": w["neck_spec"],
            "cap_od_mm": w["cap_od_mm"],
            "cap_od_range_mm": w["cap_od_range_mm"],
            "max_body_od_mm": w["max_body_od_mm"],
            "waist_od_mm": w["waist_od_mm"],
            "physics_strict_sr_pct": w["physics_strict_sr_pct"],
            "act_strict_sr_pct": w["act_strict_sr_pct"],
            "combined_strict_sr_pct": w["combined_strict_sr_pct"],
            "crush_safety_margin_n": w["crush_safety_margin_n"],
            "mean_final_tilt_deg": w["mean_final_tilt_deg"],
        }
    save_report(report)

    print("\n" + "=" * 108)
    print("[综合排行榜] 6 款中国市售商用瓶 RM65-BI + Revo 2 左手 + LeRobot ACT 真实物理抓取基准排名")
    print("=" * 108)
    print(
        f"{'Rank':<5} {'Bottle Key':<18} {'Cap OD(mm)':<11} {'Waist/Max(mm)':<14} "
        f"{'Phys SR':<9} {'ACT SR':<9} {'Combined':<9} {'Tilt':<7} {'Margin':<8} {'Dominant Failure'}"
    )
    print("-" * 108)
    for r in rows:
        print(
            f"#{r['rank']:<4} {r['key']:<18} {r['cap_od_mm']:<11.1f} "
            f"{r['waist_od_mm']:.1f}/{r['max_body_od_mm']:.1f}      "
            f"{r['physics_strict_sr_pct']:6.1f}%   {r['act_strict_sr_pct']:6.1f}%   "
            f"{r['combined_strict_sr_pct']:6.1f}%   {r['mean_final_tilt_deg']:5.1f}°  "
            f"{r['crush_safety_margin_n']:+6.1f}N  {r['dominant_failure_mode']}"
        )
    if rows:
        w = rows[0]
        print("-" * 108)
        print(
            f"🏆 WINNER: {w['brand_cn']} ({w['key']}) | 瓶口规格: {w['neck_spec']} | "
            f"瓶盖外径: {w['cap_od_mm']:.1f} mm (实测区间 {w['cap_od_range_mm'][0]:.1f}~{w['cap_od_range_mm'][1]:.1f} mm)"
        )
    print(f"[报告已保存] {REPORT_JSON_PATH}")
    return report


def main():
    ap = argparse.ArgumentParser(description="6 款商用瓶真实物理抓取与 LeRobot ACT 对比基准")
    ap.add_argument(
        "--phase",
        choices=["physics", "datasets", "train", "eval", "rank", "phase1", "phase2", "all"],
        default="all",
        help="执行阶段: physics | datasets | train | eval | rank | phase1(physics+datasets) | phase2(train+eval+rank) | all",
    )
    ap.add_argument("--bottles", nargs="*", default=list(BOTTLE_KEYS), help="指定测试瓶型 key 列表")
    ap.add_argument("--stress-trials", type=int, default=30, help="物理压力测试每瓶试次数，默认 30")
    ap.add_argument("--dataset-episodes", type=int, default=30, help="每瓶 LeRobot 数据集示范条数，默认 30")
    ap.add_argument("--train-steps", type=int, default=700, help="每瓶 ACT 训练步数，默认 700")
    ap.add_argument("--batch-size", type=int, default=8, help="ACT 训练 batch_size，默认 8")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers，默认 4")
    ap.add_argument("--eval-episodes", type=int, default=12, help="每瓶 ACT 闭环评测轮数，默认 12")
    ap.add_argument("--force", action="store_true", help="强制重建数据集或重训模型")
    args = ap.parse_args()

    keys = [k for k in args.bottles if k in BOTTLE_CATALOG]
    if not keys:
        raise ValueError(f"无有效瓶型: {args.bottles}")

    if args.phase in ("physics", "phase1", "all"):
        run_physics_stress_benchmark(keys, n_trials=args.stress_trials)
    if args.phase in ("datasets", "phase1", "all"):
        generate_all_datasets(keys, episodes_per_bottle=args.dataset_episodes, force_rebuild=args.force)
    if args.phase in ("train", "phase2", "all"):
        train_all_act_policies(
            keys,
            steps=args.train_steps,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            force_retrain=args.force,
        )
    if args.phase in ("eval", "phase2", "all"):
        evaluate_all_act_policies(keys, episodes_per_bottle=args.eval_episodes)
    if args.phase in ("rank", "phase2", "all"):
        compute_and_save_ranking()


if __name__ == "__main__":
    main()
