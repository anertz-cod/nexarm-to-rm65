#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MuJoCo 虚拟 NexArm 初始启动位置（start_pose_deg / zero_offset_deg）手动记录脚本
---------------------------------------------------------------------------
用途：
  1. 以当前生效的关节活动范围打开 MuJoCo 窗口（同时展示左侧 NexArm 与右侧 RM65，方便对照摆姿势）；
  2. 你在右侧【Control】面板拖动 nexarm_act_joint1 ~ 5 滑条，把虚拟 NexArm 摆成
     你期望的初始启动姿势（例如展开成与 RM65 一致的竖直向上或自然工作姿态）；
  3. 回到终端按回车，脚本将此刻的 5 轴角度写入 digital_twin/config/nexarm_limits_active.json
     的 start_pose_deg 与 zero_offset_deg；
  4. 之后运行 dual_arm_twin.py 时，虚拟 NexArm 将直接从这个姿势启动，且对应 RM65 零位！

运行命令：
  python E:\rm65\digital_twin\calibrate_mujoco_start_pose.py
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
    SCENE_XML_PATH,
    build_dual_arm_scene,
)

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5"]
MJ_JOINT_NAMES = [f"nexarm_{j}" for j in JOINT_NAMES]
MJ_ACT_NAMES = [f"nexarm_act_{j}" for j in JOINT_NAMES]


def main():
    xml_path = build_dual_arm_scene(SCENE_XML_PATH)
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    qpos_ids = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in MJ_JOINT_NAMES
    ]
    act_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in MJ_ACT_NAMES
    ]

    if os.path.exists(DEFAULT_ACTIVE_LIMITS_PATH):
        with open(DEFAULT_ACTIVE_LIMITS_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {
            "name": "nexarm_mujoco_active",
            "joints_deg": {j: [-120.0, 120.0] for j in JOINT_NAMES},
            "zero_offset_deg": {j: 0.0 for j in JOINT_NAMES},
            "start_pose_deg": {j: 0.0 for j in JOINT_NAMES},
            "joint_signs": [-1.0, -1.0, -1.0, 1.0, -1.0],
        }

    # 如果之前已有 start_pose_deg，先按它初始化窗口位置，方便微调
    init_pose = cfg.get("start_pose_deg", cfg.get("zero_offset_deg", {}))
    for i, jname in enumerate(JOINT_NAMES):
        rad = math.radians(float(init_pose.get(jname, 0.0)))
        data.qpos[qpos_ids[i]] = rad
        data.ctrl[act_ids[i]] = rad
    mujoco.mj_forward(model, data)

    def read_deg():
        return [round(math.degrees(float(data.qpos[idx])), 2) for idx in qpos_ids]

    stop_evt = threading.Event()

    def _sim_loop(viewer):
        viewer.cam.lookat[:] = [-0.15, 0.0, 0.30]
        viewer.cam.distance = 1.45
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0
        while viewer.is_running() and not stop_evt.is_set():
            for _ in range(5):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)
        stop_evt.set()

    print("=" * 74)
    print("  MuJoCo 虚拟 NexArm 初始启动位置手动记录工具")
    print("=" * 74)
    print("操作说明：")
    print("  1. 在弹出的 MuJoCo 窗口右侧展开【Control】面板，拖动 nexarm_act_joint1~5 滑条；")
    print("  2. 把左侧蓝紫色 NexArm 摆成你期望的【启动初始姿势】（可对照右侧竖直的 RM65）；")
    print("  3. 摆稳后回到本终端，按回车即可保存为新的启动位置与逻辑零位！")
    print("=" * 74)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t = threading.Thread(target=_sim_loop, args=(viewer,), daemon=True)
        t.start()
        time.sleep(0.3)

        try:
            ans = input("\n摆好 NexArm 启动姿势后按回车记录（输入 q 取消）: ").strip().lower()
            if ans == "q" or stop_evt.is_set():
                print("[取消] 未修改启动位置配置。")
                return

            recorded = read_deg()
            cfg.setdefault("start_pose_deg", {})
            cfg.setdefault("zero_offset_deg", {})
            for i, jname in enumerate(JOINT_NAMES):
                cfg["start_pose_deg"][jname] = recorded[i]
                cfg["zero_offset_deg"][jname] = recorded[i]
            cfg["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cfg["note"] = "已通过 calibrate_mujoco_start_pose.py 记录自定义启动位置"

            with open(DEFAULT_ACTIVE_LIMITS_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)

            print("\n" + "=" * 74)
            print(f"[已保存启动位置] {DEFAULT_ACTIVE_LIMITS_PATH}")
            for i, jname in enumerate(JOINT_NAMES):
                print(f"  {jname}: {recorded[i]:+7.2f}°")
            print("=" * 74)
            print("下次运行 dual_arm_twin.py 时，虚拟 NexArm 会直接从这个姿势启动并对齐 RM65 零位！")
        except KeyboardInterrupt:
            print("\n[取消] 已中断记录。")
        finally:
            stop_evt.set()


if __name__ == "__main__":
    main()
