#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MuJoCo 虚拟 NexArm 关节活动范围手动交互校准工具
---------------------------------------------------------------------------
用途：
  1. 以宽裕区间 [-180°, +180°] 启动 MuJoCo 窗口，方便你直接拖动右侧 Control 面板的
     nexarm_act_joint1 ~ 5 滑条，肉眼观察连杆是否干涉/穿模；
  2. 在终端按提示逐轴记录每个关节的【最小角度 min】与【最大角度 max】，
     也可记录当前姿势作为自定义零位；
  3. 自动保存到 digital_twin/config/nexarm_limits_active.json（不影响原始备份
     nexarm_limits_original_backup.json，也绝不触碰根目录任何已有文件）。

运行命令：
  python E:\rm65\digital_twin\calibrate_mujoco_nexarm.py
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
    SCENE_XML_PATH,
    build_dual_arm_scene,
)

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5"]
MJ_JOINT_NAMES = [f"nexarm_{j}" for j in JOINT_NAMES]
WIDE_LIMITS = {
    "joint1": [-270.0, 270.0],
    "joint2": [-270.0, 270.0],
    "joint3": [-270.0, 360.0],
    "joint4": [-270.0, 270.0],
    "joint5": [-270.0, 270.0],
}


def main():
    # 先生成一份 ±180° 全放开的校准专用临时场景，避免滑条被旧限位卡住
    wide_xml = os.path.join(GEN_DIR, "scene_nexarm_calib_wide.xml")
    build_dual_arm_scene(output_xml=wide_xml, nexarm_limits_override=WIDE_LIMITS)

    model = mujoco.MjModel.from_xml_path(wide_xml)
    data = mujoco.MjData(model)
    qpos_ids = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in MJ_JOINT_NAMES
    ]

    # 加载当前 active 配置作为默认初值
    if os.path.exists(DEFAULT_ACTIVE_LIMITS_PATH):
        with open(DEFAULT_ACTIVE_LIMITS_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {
            "name": "nexarm_mujoco_active",
            "joints_deg": {j: [-120.0, 120.0] for j in JOINT_NAMES},
            "zero_offset_deg": {j: 0.0 for j in JOINT_NAMES},
        }

    def read_deg():
        return [round(math.degrees(float(data.qpos[idx])), 2) for idx in qpos_ids]

    stop_evt = threading.Event()

    def _sim_loop(viewer):
        viewer.cam.lookat[:] = [-0.50, 0.0, 0.22]
        viewer.cam.distance = 0.85
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 120.0
        while viewer.is_running() and not stop_evt.is_set():
            for _ in range(5):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)
        stop_evt.set()

    print("=" * 74)
    print("  MuJoCo 虚拟 NexArm 关节活动范围手动校准工具（J3 已放开至 -270°~+360°）")
    print("=" * 74)
    print("操作说明：")
    print("  1. 在弹出的 MuJoCo 窗口右侧展开【Control】面板，拖动 nexarm_act_joint1~5 滑条；")
    print("  2. 肉眼观察左侧蓝紫色 NexArm 连杆，摆到你满意的极限位置后，回到本终端按回车记录；")
    print("  3. 如果某轴不想改动，直接输入 s 回车跳过该轴；")
    print("  4. 原始 URDF 备份已永久保存在 digital_twin/config/nexarm_limits_original_backup.json。")
    print("=" * 74)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t = threading.Thread(target=_sim_loop, args=(viewer,), daemon=True)
        t.start()
        time.sleep(0.3)

        try:
            for idx, jname in enumerate(JOINT_NAMES):
                if stop_evt.is_set():
                    break
                cur_lo, cur_hi = cfg["joints_deg"].get(jname, [-120.0, 120.0])
                print(f"\n--- 校准 {jname}（当前配置: [{cur_lo:+.1f}°, {cur_hi:+.1f}°]）---")

                ans1 = input(
                    f"  1) 请拖动 nexarm_act_{jname} 到【最小极限】位置，摆好后按回车（输入 s 跳过本轴）: "
                ).strip().lower()
                if ans1 == "s":
                    print(f"  -> 跳过 {jname}，保持 [{cur_lo:+.1f}°, {cur_hi:+.1f}°]")
                    continue
                val1 = read_deg()[idx]
                print(f"     已记录位置 A = {val1:+.2f}°")

                input(f"  2) 请拖动 nexarm_act_{jname} 到【最大极限】位置，摆好后按回车: ")
                val2 = read_deg()[idx]
                print(f"     已记录位置 B = {val2:+.2f}°")

                lo, hi = (val1, val2) if val1 <= val2 else (val2, val1)
                if abs(hi - lo) < 5.0:
                    print(f"  [警告] 范围过小 ({hi - lo:.1f}°)，保留原配置 [{cur_lo:+.1f}°, {cur_hi:+.1f}°]")
                else:
                    cfg["joints_deg"][jname] = [round(lo, 2), round(hi, 2)]
                    print(f"  -> {jname} 新范围已暂存: [{lo:+.2f}°, {hi:+.2f}°] (总行程 {hi - lo:.1f}°)")

            if not stop_evt.is_set():
                ans_z = input(
                    "\n是否要把【此刻】MuJoCo 中 NexArm 的 5 轴姿势顺便记录为自定义逻辑零位？[y/N]: "
                ).strip().lower()
                if ans_z in ("y", "yes"):
                    z_now = read_deg()
                    for idx, jname in enumerate(JOINT_NAMES):
                        cfg["zero_offset_deg"][jname] = z_now[idx]
                    print(f"  -> 已记录自定义零位(°): {z_now}")

            cfg["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cfg["note"] = "通过 calibrate_mujoco_nexarm.py 在 MuJoCo 中手动校准生成"
            os.makedirs(os.path.dirname(DEFAULT_ACTIVE_LIMITS_PATH), exist_ok=True)
            with open(DEFAULT_ACTIVE_LIMITS_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)

            print("\n" + "=" * 74)
            print(f"[已保存] {DEFAULT_ACTIVE_LIMITS_PATH}")
            for jname in JOINT_NAMES:
                lo, hi = cfg["joints_deg"][jname]
                print(f"  {jname}: [{lo:+7.2f}°, {hi:+7.2f}°]  (行程 {hi - lo:5.1f}°)")
            print("=" * 74)

            # 立刻按新配置重建主场景 XML
            build_dual_arm_scene(SCENE_XML_PATH)
            print("[完成] 已按新配置更新双臂主场景！现在可以关闭窗口或直接运行 dual_arm_twin.py。")
        except KeyboardInterrupt:
            print("\n[取消] 已中断校准，未写入更改。")
        finally:
            stop_evt.set()


if __name__ == "__main__":
    main()
