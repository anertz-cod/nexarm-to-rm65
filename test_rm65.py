#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65 只读连通性测试脚本（纯标准库，机械臂不会移动）
用法：
  python E:\rm65\test_rm65.py
  python E:\rm65\test_rm65.py --ip 192.168.31.19
"""

import argparse
import json
import socket
import sys


def main():
    ap = argparse.ArgumentParser(description="RM65 只读状态测试（不移动机械臂）")
    ap.add_argument("--ip", default="192.168.31.18", help="RM65 IP 地址，默认 192.168.31.18")
    ap.add_argument("--port", type=int, default=8080, help="TCP 端口，默认 8080")
    ap.add_argument("--timeout", type=float, default=3.0, help="超时时间（秒）")
    args = ap.parse_args()

    print(f"[1/2] 正在连接 RM65 ({args.ip}:{args.port}) ...")
    try:
        with socket.create_connection((args.ip, args.port), timeout=args.timeout) as sock:
            sock.settimeout(args.timeout)
            req = json.dumps({"command": "get_current_arm_state"}) + "\r\n"
            sock.sendall(req.encode("utf-8"))
            raw = sock.recv(4096).decode("utf-8", errors="replace").strip()
    except Exception as e:
        print(f"[失败] 无法连接或读取 RM65：{e}")
        sys.exit(1)

    print("[2/2] 连接成功！原始回包：")
    print(raw)

    try:
        data = json.loads(raw)
        state = data.get("arm_state", data)
        joints = state.get("joint")
        pose = state.get("pose")
        err = state.get("err", state.get("arm_err"))

        print("\n=== 解析结果（换算后）===")
        if isinstance(joints, list) and len(joints) >= 6:
            deg = [round(v / 1000.0, 3) for v in joints[:6]]
            print("6 轴关节角度 (度):", deg)
        if isinstance(pose, list) and len(pose) >= 6:
            xyz_mm = [round(v / 1000.0, 2) for v in pose[:3]]
            rpy_rad = [round(v / 1000.0, 4) for v in pose[3:6]]
            print("末端位置 X/Y/Z (mm):", xyz_mm)
            print("末端姿态 Rx/Ry/Rz (rad):", rpy_rad)
        print("故障状态:", err)
    except json.JSONDecodeError:
        print("\n[提示] 回包不是标准单行 JSON，请把上面的原始回包发给我核对。")


if __name__ == "__main__":
    main()
