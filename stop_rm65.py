#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65 独立一键软件急停脚本（可随时在另一个终端运行）
用法：
  python E:\rm65\stop_rm65.py
  python E:\rm65\stop_rm65.py --ip 192.168.31.19
"""

import argparse
import socket
import sys


def main():
    ap = argparse.ArgumentParser(description="立即向 RM65 发送 set_arm_stop 急停指令")
    ap.add_argument("--ip", default="192.168.31.18", help="RM65 IP，默认 192.168.31.18")
    ap.add_argument("--port", type=int, default=8080, help="端口，默认 8080")
    args = ap.parse_args()

    try:
        with socket.create_connection((args.ip, args.port), timeout=2.0) as s:
            s.sendall(b'{"command":"set_arm_stop"}\r\n')
            resp = s.recv(1024).decode("utf-8", errors="replace").strip()
            print(f"[急停已发送] RM65 ({args.ip}) 回包: {resp}")
    except Exception as e:
        print(f"[失败] 无法发送急停指令: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
