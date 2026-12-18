#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm J1 (-180° ~ +180°) 交互式手动标定与实测验收脚本（不动 RM65）
---------------------------------------------------------------------------
用途：
  1. 只连接 NexArm 串口 (默认 COM4)，全程不驱动 RM65，绝对安全；
  2. 引导用户直接手动演示 J1 的 2 个极限位置（无需凭感觉估 0°）：
       - 负方向极限 -180°
       - 正方向极限 +180°
  3. 自动使用跨零解缠绕跟踪真实连续转角，自动判定 J1 方向 (+1/-1)，
     并以两极限的精确几何中点自动计算 0° 零点 offset_deg[0]；
  4. 确认后仅更新 nexarm_rm65_calib.json 中的 J1 标定（保留 J2~J5 不变），
     并立即进入实时校验模式，边转边看映射后的 J1 角度 (-180° ~ +180°)。

运行方式：
  python E:\rm65\calibrate_j1.py
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime

from nexarm_to_rm65 import (
    DEFAULT_CALIB_PATH,
    PULSE_TO_DEG,
    AngleUnwrapper,
    NexArmReader,
)


class LiveJ1Tracker:
    """后台线程持续读取 COM4 并做跨零解缠绕，保证快速转动不丢圈。"""

    def __init__(self, port: str, baud: int):
        self.reader = NexArmReader(port, baud)
        self.unwrapper = AngleUnwrapper(5, deadband_deg=0.0)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread = None
        self.raw_pulse = 0
        self.cont_deg = 0.0
        self.frame_cnt = 0
        self.ready = False

    def start(self) -> bool:
        self.reader.start()
        raw = self.reader.wait_first(5.0)
        if not raw:
            return False
        with self._lock:
            self.raw_pulse = raw[0]
            self.cont_deg = self.unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])[0]
            self.frame_cnt = 1
            self.ready = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self):
        last_cnt = -1
        while not self._stop_evt.is_set():
            raw, _, cnt, _ = self.reader.get_latest()
            if raw and cnt != last_cnt:
                last_cnt = cnt
                cont5 = self.unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
                with self._lock:
                    self.raw_pulse = raw[0]
                    self.cont_deg = cont5[0]
                    self.frame_cnt = cnt
            time.sleep(0.02)

    def get(self):
        with self._lock:
            return self.raw_pulse, self.cont_deg, self.frame_cnt

    def stop(self):
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        self.reader.stop()


def wait_enter_with_live_display(tracker: LiveJ1Tracker, prompt: str, ref_deg=None):
    """在等待用户按回车期间，同一行实时刷新当前 J1 脉冲与相对转角。"""
    print("\n" + prompt)
    done = threading.Event()

    def _wait_input():
        try:
            input()
        except EOFError:
            pass
        done.set()

    t = threading.Thread(target=_wait_input, daemon=True)
    t.start()

    while not done.is_set():
        pulse, cont_deg, cnt = tracker.get()
        if ref_deg is None:
            line = f"\r  [实时读数 帧#{cnt:4d}] ID1脉冲={pulse:7d} | 连续角={cont_deg:+8.2f}°  (摆好后按回车记录)   "
        else:
            rel = cont_deg - ref_deg
            line = (
                f"\r  [实时读数 帧#{cnt:4d}] ID1脉冲={pulse:7d} | 距-180°已转过={rel:+8.2f}°"
                f"  (转到+180°摆好后按回车记录)   "
            )
        sys.stdout.write(line)
        sys.stdout.flush()
        time.sleep(0.1)

    pulse, cont_deg, cnt = tracker.get()
    print()  # 换行
    return pulse, cont_deg


def main():
    ap = argparse.ArgumentParser(description="NexArm J1 (-180° ~ +180°) 手动交互标定脚本")
    ap.add_argument("--port", default="COM4", help="NexArm 串口，默认 COM4")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    ap.add_argument("--calib", default=DEFAULT_CALIB_PATH, help="标定文件路径，默认 nexarm_rm65_calib.json")
    args = ap.parse_args()

    print("=" * 72)
    print("  NexArm J1 (-180° ~ +180°) 手动标定向导（仅读串口，不驱动 RM65）")
    print("=" * 72)
    print(f"[连接] 正在连接 NexArm ({args.port}, {args.baud}) ...")

    tracker = LiveJ1Tracker(args.port, args.baud)
    if not tracker.start():
        print(f"[失败] 5 秒内未在 {args.port} 收到 NexArm 数据，请检查串口连接。")
        tracker.stop()
        sys.exit(1)

    try:
        # 步骤 1：记录 -180° 负极限
        p_neg, deg_neg = wait_enter_with_live_display(
            tracker,
            "【步骤 1 / 2】请将 NexArm J1 摆到你期望的【-180° 负方向极限】位置，摆稳后按回车：",
            ref_deg=None,
        )
        print(f"  -> 已记录 -180° 位置: ID1脉冲 = {p_neg}, 连续角 = {deg_neg:+.2f}°")

        # 步骤 2：直接一路转到 +180° 正极限
        p_pos, deg_pos = wait_enter_with_live_display(
            tracker,
            "【步骤 2 / 2】请将 NexArm J1 从 -180° 慢慢一路转到【+180° 正方向极限】位置，摆稳后按回车：",
            ref_deg=deg_neg,
        )
        span = deg_pos - deg_neg
        print(f"  -> 已记录 +180° 位置: ID1脉冲 = {p_pos}, 累计转过 = {span:+.2f}°")

        if abs(span) < 30.0:
            print(f"\n[警告] 两次记录夹角仅 {abs(span):.2f}°，可能未转动到位，已取消写入。")
            return

        # 自动判定方向并以两极限的精确几何中点作为 0° 基准
        j1_dir = 1 if span >= 0 else -1
        mid_deg = 0.5 * (deg_neg + deg_pos)
        chosen_offset = mid_deg % 360.0
        neg_mapped = j1_dir * (deg_neg - mid_deg)
        pos_mapped = j1_dir * (deg_pos - mid_deg)

        print("\n" + "=" * 72)
        print("  J1 实测标定结果汇总（自动以两极限几何中点作为 0°）")
        print("=" * 72)
        print(f"  实测总行程         : {abs(span):.2f}°  (理论 -180° ~ +180° 为 360.0°)")
        print(f"  自动判定方向 dir   : {j1_dir:+d}  ({'脉冲增大为正方向' if j1_dir == 1 else '脉冲减小为正方向'})")
        print(f"  自动算出 0° 基准   : offset_deg[0] = {chosen_offset:.3f}°")
        print(f"  对称映射区间       : [{neg_mapped:+.2f}°, {pos_mapped:+.2f}°]")
        print("=" * 72)

        confirm = input("\n确认将以上 J1 标定写入 nexarm_rm65_calib.json？[Y/n，直接回车确认]: ").strip().lower()
        if confirm in ("n", "no"):
            print("[跳过] 未修改标定文件。")
            return

        # 读取原有 calib，仅更新 J1（索引 0），完整保留 J2~J5
        if os.path.exists(args.calib):
            with open(args.calib, "r", encoding="utf-8") as f:
                calib = json.load(f)
        else:
            calib = {
                "offset_deg": [180.0, 180.0, 180.0, 180.0, 180.0],
                "directions": [1, -1, 1, 1, 1],
                "scales": [1.0, 1.0, 1.0, 1.0, 1.0],
                "joint6_fixed_deg": 0.0,
            }

        old_off = calib["offset_deg"][0]
        old_dir = calib["directions"][0]
        calib["offset_deg"][0] = round(float(chosen_offset), 3)
        calib["directions"][0] = int(j1_dir)
        calib["calib_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        calib["note"] = "J1 已通过 calibrate_j1.py 重新划定 -180°~+180° 标定"

        with open(args.calib, "w", encoding="utf-8") as f:
            json.dump(calib, f, ensure_ascii=False, indent=2)

        print(
            f"\n[已保存] {args.calib}\n"
            f"  J1 offset_deg: {old_off} -> {calib['offset_deg'][0]}°\n"
            f"  J1 direction : {old_dir:+d} -> {calib['directions'][0]:+d}\n"
            f"  (J2~J5 标定参数保持不变)"
        )

        # 实时验收模式：让用户边转边看映射后的 J1 角度
        print("\n[实时验收] 现在请慢慢从 -180° 转到 +180° 核对映射角度（按 Ctrl+C 退出）：")
        while True:
            pulse, cont_deg, cnt = tracker.get()
            raw_diff = (cont_deg - chosen_offset + 180.0) % 360.0 - 180.0
            mapped_j1 = j1_dir * raw_diff
            status = "安全区间内" if -174.5 <= mapped_j1 <= 174.5 else "接近/超出 RM65 ±174.5° 软限位"
            sys.stdout.write(
                f"\r  [验收 帧#{cnt:4d}] ID1脉冲={pulse:7d} | 映射后 J1 = {mapped_j1:+7.2f}° | {status}      "
            )
            sys.stdout.flush()
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\n[完成] J1 标定验收已退出。")
    finally:
        tracker.stop()


if __name__ == "__main__":
    main()
