#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm 物理关节 <-> 串口数据槽位 (Pos[0..5]) 一键实测识别工具
------------------------------------------------------------------
用途：
  逐个掰动 NexArm 的 6 个物理关节（从下往上：底座 -> 肩 -> 肘 -> 腕1 -> 腕2 -> 扳机），
  自动检测 [Teach] Pos: 中哪一个数字变化最大，100% 确认真实节点编号与对应关系，
  并立即排查是否存在某个关节无信号/卡死导致 RM65 J3 不动。

用法：
  python E:\rm65\identify_nexarm_axes.py
"""

import argparse
import re
import sys
import time

try:
    import serial
except ImportError:
    print("[错误] 未安装 pyserial。")
    sys.exit(1)

RE_TEACH = re.compile(r"\[Teach\]\s*Pos:\s*([-\d\s]+)")
PULSE_TO_DEG = 360.0 / 4096.0


def read_latest_pos(ser, wait_s=1.2):
    """清空旧缓冲，读取一帧最新有效的 6 轴脉冲值。"""
    ser.reset_input_buffer()
    t0 = time.monotonic()
    latest = None
    while time.monotonic() - t0 < wait_s:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("ascii", errors="replace").strip()
        m = RE_TEACH.search(line)
        if not m:
            continue
        vals = m.group(1).split()
        if len(vals) >= 6:
            try:
                latest = [int(v) for v in vals[:6]]
            except ValueError:
                continue
            if time.monotonic() - t0 >= 0.55:
                break
    return latest


def circ_diff(a: int, b: int) -> int:
    """计算 0..4095 编码器的最短环形差值 (a - b)。"""
    d = a - b
    if d > 2048:
        d -= 4096
    elif d < -2048:
        d += 4096
    return d


def main():
    ap = argparse.ArgumentParser(description="NexArm 物理关节与串口槽位对应关系一键识别")
    ap.add_argument("--port", default="COM4", help="串口号，默认 COM4")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    args = ap.parse_args()

    ser = serial.Serial()
    ser.port = args.port
    ser.baudrate = args.baud
    ser.timeout = 0.2
    ser.dtr = False
    ser.rts = False
    ser.open()

    steps = [
        ("物理第 1 节（最底部底座旋转）", "RM65 J1 底座"),
        ("物理第 2 节（大臂肩部俯仰）", "RM65 J2 肩部"),
        ("物理第 3 节（中间肘部弯折）", "RM65 J3 肘部"),
        ("物理第 4 节（小臂/手腕第1个关节）", "RM65 J4 腕1"),
        ("物理第 5 节（手腕第2个关节）", "RM65 J5 腕2"),
        ("物理第 6 节（最末端扳机/夹爪）", "ID6 安全开关"),
    ]

    print("=" * 72)
    print("  NexArm 物理关节 <-> 串口 Pos[0..5] 真实对应关系实测工具（只读，RM65 不会动）")
    print("=" * 72)
    print(f"已连接 {args.port} @ {args.baud}。每次只需【单独大幅度掰动 1 个关节（至少 30°）】！\n")

    results = []
    try:
        for idx, (phys_name, rm_hint) in enumerate(steps, 1):
            print(f"\n--- [{idx}/6] 测试：{phys_name}（预期对应：{rm_hint}）---")
            input("  1) 先扶稳 NexArm 保持静止，按【回车】记录基准值...")
            base = read_latest_pos(ser, wait_s=1.5)
            if not base:
                print("  [警告] 未读到数据，请检查串口连接。")
                continue
            print(f"     基准 Pos[0..5] = {base}")

            input(f"  2) 现在请【只大幅度掰动 {phys_name}】并保持在新位置，按【回车】检测...")
            after = read_latest_pos(ser, wait_s=1.5)
            if not after:
                print("  [警告] 未读到数据。")
                continue

            diffs = [circ_diff(after[i], base[i]) for i in range(6)]
            abs_diffs = [abs(d) for d in diffs]
            best_slot = max(range(6), key=lambda i: abs_diffs[i])
            best_delta = diffs[best_slot]
            best_deg = best_delta * PULSE_TO_DEG

            print(f"     新值 Pos[0..5] = {after}")
            print(f"     差值 Delta     = {diffs}")
            if abs(best_delta) < 30:
                print(f"  >>> [异常！] 6 个数值几乎都没变化（最大仅 {best_delta:+d} 脉冲 / {best_deg:+.1f}°）！")
                print("      可能原因：该关节舵机没信号/排线松动/编码器无响应，或刚才掰动幅度太小。")
                results.append((phys_name, None, best_delta))
            else:
                print(
                    f"  >>> [识别结果] {phys_name}  ===>  串口第 {best_slot + 1} 个数 "
                    f"(Pos[{best_slot}] / 槽位ID{best_slot + 1})，变化 {best_delta:+d} 脉冲 ({best_deg:+.1f}°)"
                )
                results.append((phys_name, best_slot, best_delta))

        print("\n" + "=" * 72)
        print("  实测汇总结果（请把下面这几行直接发给哈基米！）")
        print("=" * 72)
        for phys_name, slot, delta in results:
            if slot is None:
                print(f"  {phys_name:<24} -> 未检测到变化 (max_delta={delta:+d})")
            else:
                print(f"  {phys_name:<24} -> Pos[{slot}] (第 {slot + 1} 个数, delta={delta:+d})")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
