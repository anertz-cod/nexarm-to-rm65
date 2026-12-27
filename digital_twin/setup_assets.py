#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键拉取双 RM65 + BrainCo Revo 2 + Unitree L2 开源 3D 模型资产
---------------------------------------------------------------------------
说明：
  - 由于官方模型仓库总计约 1.4 GB，未直接提交至本项目 Git 仓库；
  - 克隆本仓库后运行一次本脚本，即可自动拉取所需开源模型并就位 MJCF 文件。

运行命令：
  python digital_twin\setup_assets.py
"""

import os
import shutil
import subprocess
import sys

DT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(DT_DIR, "assets")
REVO2_MJCF_BACKUP = os.path.join(DT_DIR, "config", "revo2_mjcf")

REPOS = [
    (
        "RealMan RM65-B 官方模型",
        "https://github.com/RealManRobot/rm_models.git",
        os.path.join(ASSETS_DIR, "rm_models"),
    ),
    (
        "BrainCo Revo 2 官方灵巧手模型",
        "https://github.com/BrainCoTech/brainco-description.git",
        os.path.join(ASSETS_DIR, "revo2", "brainco-description"),
    ),
    (
        "Unitree 4D LiDAR L2 开源 STL/URDF",
        "https://github.com/markgol/l2lidar_node.git",
        os.path.join(ASSETS_DIR, "unitree_l2"),
    ),
]


def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    for label, url, dst in REPOS:
        if os.path.isdir(dst) and os.listdir(dst):
            print(f"[已存在，跳过] {label}: {dst}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"[正在克隆] {label} <- {url}")
        ret = subprocess.run(["git", "clone", "--depth", "1", url, dst])
        if ret.returncode != 0:
            print(f"[失败] 克隆 {url} 失败，请检查网络连接或 Git 代理设置。")
            sys.exit(ret.returncode)

    # 同步本仓库预置的 Revo 2 MuJoCo MJCF 转换文件
    mjcf_dst = os.path.join(ASSETS_DIR, "revo2", "brainco-description", "revo2_system", "mjcf")
    if os.path.isdir(REVO2_MJCF_BACKUP):
        os.makedirs(mjcf_dst, exist_ok=True)
        for fname in os.listdir(REVO2_MJCF_BACKUP):
            if fname.endswith(".xml"):
                shutil.copy2(os.path.join(REVO2_MJCF_BACKUP, fname), os.path.join(mjcf_dst, fname))
        print(f"[已就位] BrainCo Revo 2 MJCF -> {mjcf_dst}")

    print("\n[全部 3D 模型资产就绪] 现在可以直接运行:")
    print(r"  python digital_twin\build_dual_rm65_scene.py --selftest")


if __name__ == "__main__":
    main()
