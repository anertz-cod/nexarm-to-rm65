#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-B + 末端 Revo 2 100% 只读快速状态探测脚本（防卡死版，全程 <= 6 秒）
---------------------------------------------------------------------------
安全红线：
  - 严禁发送任何机械臂运动、使能、清错或修改工具电压/RS485 配置的写指令！
  - 仅执行单次只读查询，带严格 socket timeout 与 flush=True 实时输出。
"""

import argparse
import json
import socket
import time
from typing import Any, Dict, List, Optional


def tcp_json_query(ip: str, port: int, payload: Dict[str, Any], timeout: float = 1.2) -> Optional[Dict[str, Any]]:
    try:
        with socket.create_connection((ip, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall((json.dumps(payload) + "\r\n").encode("utf-8"))
            buf = ""
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    break
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                for line in buf.splitlines():
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            return json.loads(line)
                        except json.JSONDecodeError:
                            continue
            return {"raw": buf.strip()} if buf.strip() else {"_timeout": True}
    except Exception as exc:
        return {"_error": str(exc)}


def main():
    ap = argparse.ArgumentParser(description="100% 只读快速探测 RM65 与末端 Revo 2 状态")
    ap.add_argument("--ip", default="192.168.31.18")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    print(f"=== 1. TCP JSON 只读快速查询 ({args.ip}:{args.port}) ===", flush=True)
    # 复用单条 TCP 连接逐条发只读查询，避免多次建连被控制器并发连接数限制拒绝
    try:
        sock = socket.create_connection((args.ip, args.port), timeout=2.0)
        sock.settimeout(1.2)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except Exception as exc:
        print(f"  [连接失败] 无法连接 {args.ip}:{args.port}: {exc}", flush=True)
        return

    queries: List[Dict[str, Any]] = [
        {"command": "get_current_arm_state"},
        {"command": "get_arm_software_version"},
        {"command": "get_tool_voltage"},
        {"command": "get_RS485_mode"},
        {"command": "get_tool_rs485_mode"},
        {"command": "get_controller_rs485_mode"},
        # 只读探测工具端 RS485 port=1 上 Slave 127(右手) / 126(左手) 的只读寄存器（单次1秒超时）
        {"command": "read_holding_registers", "port": 1, "address": 0, "num": 6, "device": 127},
        {"command": "read_input_registers", "port": 1, "address": 0, "num": 6, "device": 127},
        {"command": "read_holding_registers", "port": 1, "address": 0, "num": 6, "device": 126},
        {"command": "read_input_registers", "port": 1, "address": 0, "num": 6, "device": 126},
    ]

    try:
        for q in queries:
            tag = q["command"] + (f"(dev={q['device']})" if "device" in q else "")
            try:
                sock.sendall((json.dumps(q) + "\r\n").encode("utf-8"))
                buf = ""
                deadline = time.monotonic() + 1.0
                parsed = None
                while time.monotonic() < deadline:
                    try:
                        chunk = sock.recv(4096)
                    except socket.timeout:
                        break
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    for line in buf.splitlines():
                        line = line.strip()
                        if line.startswith("{") and line.endswith("}"):
                            try:
                                parsed = json.loads(line)
                                break
                            except json.JSONDecodeError:
                                continue
                    if parsed is not None:
                        break
                print(f"  {tag:36s} -> {parsed if parsed is not None else (buf.strip() or '<timeout>')}", flush=True)
            except Exception as exc:
                print(f"  {tag:36s} -> ERR: {exc}", flush=True)
    finally:
        sock.close()
    print("=== 探测结束 ===", flush=True)


if __name__ == "__main__":
    main()
