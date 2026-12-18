#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RM65 零位移通信与使能状态诊断脚本（发送当前角度，机械臂不会移动）"""

import json
import socket
import time

IP = "192.168.31.18"
PORT = 8080


def send_and_read(sock, payload, wait=0.3):
    raw = (json.dumps(payload) + "\r\n").encode("utf-8")
    sock.sendall(raw)
    time.sleep(wait)
    sock.settimeout(0.5)
    try:
        resp = sock.recv(4096).decode("utf-8", errors="replace").strip()
    except socket.timeout:
        resp = "<无回包/超时>"
    return resp


def main():
    with socket.create_connection((IP, PORT), timeout=3.0) as s:
        print("1) get_arm_software_info:")
        print("  ", send_and_read(s, {"command": "get_arm_software_info"}))

        print("2) get_joint_en_state:")
        print("  ", send_and_read(s, {"command": "get_joint_en_state"}))

        print("3) get_current_arm_state:")
        st_raw = send_and_read(s, {"command": "get_current_arm_state"})
        print("  ", st_raw)
        st = json.loads(st_raw.splitlines()[-1])
        cur_joint = st["arm_state"]["joint"][:6]

        print("4) 测试 movej_canfd（仅发送当前角度，零位移）— 带 trajectory_mode=2, follow=false:")
        print("  ", send_and_read(s, {
            "command": "movej_canfd",
            "joint": cur_joint,
            "follow": False,
            "expand": 0,
            "trajectory_mode": 2,
            "radio": 500,
        }))

        print("5) 测试 movej_canfd（仅发送当前角度，零位移）— follow=false 精简格式:")
        print("  ", send_and_read(s, {
            "command": "movej_canfd",
            "joint": cur_joint,
            "follow": False,
            "expand": 0,
        }))

        print("6) 测试 movej_canfd（仅发送当前角度，零位移）— follow=true, trajectory_mode=0:")
        print("  ", send_and_read(s, {
            "command": "movej_canfd",
            "joint": cur_joint,
            "follow": True,
            "expand": 0,
            "trajectory_mode": 0,
            "radio": 0,
        }))


if __name__ == "__main__":
    main()
