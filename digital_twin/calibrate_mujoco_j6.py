#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MuJoCo 虚拟 NexArm J6（主臂扳机）活动范围与零位交互校准脚本
---------------------------------------------------------------------------
用途：
  1. 以放宽后的 J6 范围 [-180°, +180°] 打开 MuJoCo 窗口（J1~J5 保持当前启动姿势）；
  2. 你在右侧【Control】面板拖动 nexarm_act_joint6 滑条，分别摆到：
       - J6 一端极限（如扳机完全松开）
       - J6 另一端极限（如扳机完全捏紧）
       - J6 默认启动/零位（直接回车默认取中位，或拖到你想要的位置再回车）
  3. 自动将校准结果写入 digital_twin/config/nexarm_limits_active.json
     （不改动 J1~J5 的限位与启动姿势，也不改动原始备份与根目录真机文件）。

运行命令：
  python E:\rm65\digital_twin\calibrate_mujoco_j6.py
"""

import json
import math
import os
import threading
import time
from datetime import datetime

import mujoco
import mujoco.viewer

from build_scene import (
    DEFAULT_ACTIVE_LIMITS_PATH,
    GEN_DIR,
    build_dual_arm_scene,
    load_nexarm_limits_config,
)

CALIB_J6_XML_PATH = os.path.join(GEN_DIR, "scene_calib_j6.xml")
J1_TO_5_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5"]


def main():
    # 读取现有 active 配置，仅临时放宽 joint6 限位到 [-180, 180]
    limits_deg, z_off, s_pose, signs = load_nexarm_limits_config(DEFAULT_ACTIVE_LIMITS_PATH)
    wide_limits = dict(limits_deg)
    wide_limits["joint6"] = [-180.0, 180.0]

    xml_path = build_dual_arm_scene(
        CALIB_J6_XML_PATH,
        nexarm_limits_override=wide_limits,
    )
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # J1~J5 初始化到用户已记录的启动姿势，方便清晰观察主臂握把和橙色扳机
    for jname in J1_TO_5_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"nexarm_{jname}")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"nexarm_act_{jname}")
        rad = math.radians(float(s_pose.get(jname, z_off.get(jname, 0.0))))
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = rad
        if aid >= 0:
            data.ctrl[aid] = rad

    j6_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "nexarm_gripper_base_joint")
    j6_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "nexarm_act_joint6")
    if j6_jid < 0 or j6_aid < 0:
        raise RuntimeError("未在场景中找到 nexarm_gripper_base_joint / nexarm_act_joint6")
    j6_qadr = int(model.jnt_qposadr[j6_jid])

    j6_init_rad = math.radians(float(s_pose.get("joint6", z_off.get("joint6", 0.0))))
    data.qpos[j6_qadr] = j6_init_rad
    data.ctrl[j6_aid] = j6_init_rad
    mujoco.mj_forward(model, data)

    def read_j6_deg() -> float:
        return round(math.degrees(float(data.qpos[j6_qadr])), 2)

    stop_evt = threading.Event()

    def _sim_loop(viewer):
        # 聚焦在左侧 NexArm 末端握把与橙色扳机附近
        viewer.cam.lookat[:] = [-0.46, 0.0, 0.44]
        viewer.cam.distance = 0.72
        viewer.cam.elevation = -14.0
        viewer.cam.azimuth = 82.0
        while viewer.is_running() and not stop_evt.is_set():
            for _ in range(5):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)
        stop_evt.set()

    print("=" * 74)
    print("  MuJoCo 虚拟 NexArm J6（主臂橙色扳机）范围与零位校准工具")
    print("=" * 74)
    print("操作说明：")
    print("  1. 镜头已自动拉近到左侧 NexArm 主臂握把与亮橙色扳机；")
    print("  2. 展开右侧【Control】面板，拖动最下方的 nexarm_act_joint6 滑条；")
    print("  3. 按终端提示依次记录『一端极限 -> 另一端极限 -> 默认零位』即可（随时输入 q 取消）。")
    print("=" * 74)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t = threading.Thread(target=_sim_loop, args=(viewer,), daemon=True)
        t.start()
        time.sleep(0.3)

        try:
            ans1 = input("\n[步骤 1/3] 拖动 nexarm_act_joint6 到【一端极限位置】，到位后按回车: ").strip().lower()
            if ans1 == "q" or stop_evt.is_set():
                print("[取消] 未修改任何配置。")
                return
            v1 = read_j6_deg()
            print(f"  -> 已记录极限 1: {v1:+.2f}°")

            ans2 = input("\n[步骤 2/3] 拖动 nexarm_act_joint6 到【另一端极限位置】，到位后按回车: ").strip().lower()
            if ans2 == "q" or stop_evt.is_set():
                print("[取消] 未修改任何配置。")
                return
            v2 = read_j6_deg()
            print(f"  -> 已记录极限 2: {v2:+.2f}°")

            lo, hi = (min(v1, v2), max(v1, v2))
            if hi - lo < 2.0:
                print(f"[警告] 两个极限太接近 ({lo:.2f}° ~ {hi:.2f}°)，已取消保存。")
                return
            mid = round(0.5 * (lo + hi), 2)

            ans3 = input(
                f"\n[步骤 3/3] 拖动 nexarm_act_joint6 到【默认零位/启动位置】后按回车\n"
                f"          （直接输入 m 则使用中位 {mid:+.2f}°，输入 q 取消）: "
            ).strip().lower()
            if ans3 == "q" or stop_evt.is_set():
                print("[取消] 未修改任何配置。")
                return
            zero_deg = mid if ans3 == "m" else max(lo, min(hi, read_j6_deg()))
            print(f"  -> 已记录零位/启动角: {zero_deg:+.2f}°")

            # 读取并更新 active JSON（完全保留 J1~J5 配置）
            if os.path.exists(DEFAULT_ACTIVE_LIMITS_PATH):
                with open(DEFAULT_ACTIVE_LIMITS_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            else:
                cfg = {
                    "name": "nexarm_mujoco_active",
                    "joints_deg": {},
                    "zero_offset_deg": {},
                    "start_pose_deg": {},
                    "joint_signs": list(signs),
                }

            cfg.setdefault("joints_deg", {})["joint6"] = [round(lo, 2), round(hi, 2)]
            cfg.setdefault("zero_offset_deg", {})["joint6"] = round(zero_deg, 2)
            cfg.setdefault("start_pose_deg", {})["joint6"] = round(zero_deg, 2)

            j6m = cfg.setdefault(
                "j6_mapping",
                {"sign": 1.0, "scale": 1.0, "rm65_soft_limit_deg": [-170.0, 170.0]},
            )
            half_span = max(abs(hi - zero_deg), abs(zero_deg - lo), 1.0)
            suggested_scale = round(170.0 / half_span, 2)
            cur_scale = float(j6m.get("scale", 1.0))

            ans_s = input(
                f"\n[可选] J6 总行程 {hi - lo:.2f}°（相对零位最大单侧 {half_span:.2f}°）：\n"
                f"  - 直接回车：保持当前倍率 scale={cur_scale}（1° 扳机 = {cur_scale}° RM65 法兰）\n"
                f"  - 输入 auto：自动放大至满行程对应 RM65 ±170°（scale={suggested_scale}）\n"
                f"  - 或直接输入自定义倍率数字（如 2.0）: "
            ).strip().lower()
            if ans_s == "auto":
                j6m["scale"] = suggested_scale
            elif ans_s and ans_s != "q":
                try:
                    val = float(ans_s)
                    if val > 0:
                        j6m["scale"] = round(val, 3)
                except ValueError:
                    print(f"  [提示] 无法解析 '{ans_s}'，保持当前 scale={cur_scale}。")

            cfg["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cfg["note"] = "已通过 calibrate_mujoco_j6.py 校准 J6 活动范围与零位"

            with open(DEFAULT_ACTIVE_LIMITS_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)

            print("\n" + "=" * 74)
            print(f"[已保存 J6 校准配置] {DEFAULT_ACTIVE_LIMITS_PATH}")
            print(f"  joint6 范围   : [{lo:+.2f}°, {hi:+.2f}°] (总行程 {hi - lo:.2f}°)")
            print(f"  joint6 零位   : {zero_deg:+.2f}°")
            print(f"  RM65 J6 映射  : sign={j6m['sign']}, scale={j6m['scale']}, 软限位={j6m['rm65_soft_limit_deg']}")
            print("=" * 74)
            print("现在直接运行 dual_arm_twin.py --mode interactive 就会立即生效啦！")
        except KeyboardInterrupt:
            print("\n[取消] 已中断校准。")
        finally:
            stop_evt.set()


if __name__ == "__main__":
    main()
