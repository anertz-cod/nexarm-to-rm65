#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm J1~J5 逐关节加速度精细测算与交互引导工具（v2）
---------------------------------------------------------------------------
用途：
  - 默认进入【J1 -> J5 逐关节引导测算模式】：
      逐个测量 ID1(底座) -> ID2(肩) -> ID3(肘) -> ID4(腕1) -> ID5(腕2)，
      每个关节分两步引导实测：
        [阶段 1/2] 正常柔和移动（测出正常遥操作的最大速度与加速度上限）
        [阶段 2/2] 突然快速猛掰 + 立刻停稳（测出突发异常加速度峰值 & 归零恢复过程）
      ID6 已闲置（预留给后续 Revo2 灵巧手，不参与安全门控）。
  - 全部测完后自动输出《J1~J5 逐轴加速度对比与阈值推荐总表》，
    并把带阶段标签的逐帧明细保存至 CSV（默认 E:\\rm65\\nexarm_accel_log.csv）。
  - 也支持 `--free` 自由连续观测模式与 `--selftest` 离线算法自检。

常用命令：
  1. 逐关节精细引导实测（默认推荐）：
     python E:\\rm65\\nexarm_accel_probe.py
  2. 自定义每阶段采样时长（默认 6 秒）：
     python E:\\rm65\\nexarm_accel_probe.py --stage-sec 8
  3. 自由连续监测模式：
     python E:\\rm65\\nexarm_accel_probe.py --free --seconds 0
  4. 离线自检：
     python E:\\rm65\\nexarm_accel_probe.py --selftest
---------------------------------------------------------------------------
"""

import argparse
import csv
import math
import os
import re
import sys
import time

try:
    import serial
except ImportError:
    serial = None

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_PATH = os.path.join(_HERE, "nexarm_accel_log.csv")
PULSE_TO_DEG = 360.0 / 4096.0
RE_TEACH = re.compile(r"\[Teach\]\s*Pos:\s*([-\d\s]+)")

JOINT_INFOS = [
    (1, "J1 / ID1", "最底部底座水平旋转"),
    (2, "J2 / ID2", "大臂肩部前后俯仰"),
    (3, "J3 / ID3", "中间肘部屈伸弯折"),
    (4, "J4 / ID4", "小臂/手腕第 1 关节"),
    (5, "J5 / ID5", "手腕第 2 关节"),
]


class JointKinematicsTracker:
    """
    跟踪 ID1~ID5 连续角度、逐帧角速度 (°/s)、角加速度 (°/s²) 及加速度帧间变化 Δa。
    - 跨 0°/360° 接缝连续解缠绕，避免过零跳变算出虚假超大加速度。
    - 可选静止死区（默认 0.20° ≈ 2.3 脉冲），消除编码器 ±1~2 脉冲底噪。
    """

    def __init__(self, n=5, deadband_deg=0.20):
        self.n = n
        self.deadband_deg = float(deadband_deg)
        self.prev_raw_deg = [None] * n
        self.cont_deg = [0.0] * n
        self.filt_deg = [None] * n

        self.prev_t = None
        self.prev_pos = None
        self.prev_vel = None
        self.prev_acc = None
        self.frame_idx = 0

    def update(self, raw_pulses_5, t_sec: float):
        self.frame_idx += 1
        raw_degs = [p * PULSE_TO_DEG for p in raw_pulses_5[: self.n]]

        pos = []
        for i, deg in enumerate(raw_degs):
            if self.prev_raw_deg[i] is None:
                self.prev_raw_deg[i] = deg
                self.cont_deg[i] = deg
                self.filt_deg[i] = deg
            else:
                # 取模归一化到 [-180, 180)：可正确处理任意整圈回绕（含 J1 int16 多圈计数溢出 65536 脉冲 = 16 圈）
                delta = (deg - self.prev_raw_deg[i] + 180.0) % 360.0 - 180.0
                self.cont_deg[i] += delta
                self.prev_raw_deg[i] = deg
                if self.deadband_deg <= 0.0 or abs(self.cont_deg[i] - self.filt_deg[i]) >= self.deadband_deg:
                    self.filt_deg[i] = self.cont_deg[i]
            pos.append(self.filt_deg[i])

        if self.prev_t is None or self.prev_pos is None:
            dt = None
            vel = [0.0] * self.n
            acc = [0.0] * self.n
            d_acc = [0.0] * self.n
        else:
            dt = max(1e-4, float(t_sec) - self.prev_t)
            vel = [(pos[i] - self.prev_pos[i]) / dt for i in range(self.n)]
            if self.prev_vel is None:
                acc = [0.0] * self.n
                d_acc = [0.0] * self.n
            else:
                acc = [(vel[i] - self.prev_vel[i]) / dt for i in range(self.n)]
                if self.prev_acc is None:
                    d_acc = [0.0] * self.n
                else:
                    d_acc = [acc[i] - self.prev_acc[i] for i in range(self.n)]

        self.prev_t = float(t_sec)
        self.prev_pos = list(pos)
        self.prev_vel = list(vel)
        self.prev_acc = list(acc)

        max_v_idx = max(range(self.n), key=lambda i: abs(vel[i]))
        max_a_idx = max(range(self.n), key=lambda i: abs(acc[i]))

        return {
            "frame": self.frame_idx,
            "dt": dt,
            "pos_deg": pos,
            "vel_deg_s": vel,
            "acc_deg_s2": acc,
            "d_acc_deg_s2": d_acc,
            "max_abs_vel": abs(vel[max_v_idx]),
            "max_vel_axis": max_v_idx + 1,
            "max_abs_acc": abs(acc[max_a_idx]),
            "max_acc_axis": max_a_idx + 1,
        }


def percentile(sorted_vals, p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def recommend_axis_threshold(normal_peak: float, burst_peak: float):
    """
    根据单轴「正常移动峰值|a|」与「突发猛掰峰值|a|」计算建议保护阈值：
      - 若猛掰峰值明显高于正常峰值：取区间中值偏向正常值留足安全裕度；
      - 若两者接近或未测出猛掰：至少给正常峰值 × 1.35 的余量，避免正常操作误锁。
    返回 (recommended_trip, note)
    """
    if normal_peak <= 0.1 and burst_peak <= 0.1:
        return None, "无有效运动数据"
    if burst_peak > normal_peak * 1.25:
        # 落在 normal_peak * 1.2 与 burst_peak * 0.8 之间
        low = normal_peak * 1.20
        high = burst_peak * 0.80
        trip = (low + high) * 0.5 if high > low else (normal_peak + burst_peak) * 0.5
        return round(trip, 1), f"区分清晰 (猛掰/正常={burst_peak / max(normal_peak, 1e-3):.2f}x)"
    trip = max(normal_peak * 1.35, burst_peak * 0.90)
    return round(trip, 1), "正常与猛掰差距较小，建议放慢正常速度或加大猛掰对比"


def accel_bar(abs_a: float, scale: float = 150.0, width: int = 16) -> str:
    filled = int(round(min(1.0, abs_a / max(scale, 1.0)) * width))
    return "#" * filled + "-" * (width - filled)


def read_teach_frame(ser):
    raw = ser.readline()
    if not raw:
        return None
    line = raw.decode("ascii", errors="replace").strip()
    m = RE_TEACH.search(line)
    if not m:
        return None
    vals = m.group(1).split()
    if len(vals) < 6:
        return None
    try:
        return [int(v) for v in vals[:6]]
    except ValueError:
        return None


def sample_single_stage(
    ser,
    axis_idx: int,
    axis_label: str,
    phase_name: str,
    duration_s: float,
    deadband_deg: float,
    csv_writer=None,
    csv_file=None,
    global_t0: float = 0.0,
):
    """
    针对单个关节（axis_idx: 0..4）采集一个阶段的数据，实时打印该轴角度、速度、加速度与柱状条。
    """
    tracker = JointKinematicsTracker(n=5, deadband_deg=deadband_deg)
    ser.reset_input_buffer()
    stage_t0 = time.monotonic()

    pos_vals = []
    vel_abs = []
    acc_abs = []
    d_acc_abs = []
    acc_seq = []
    other_max_acc = 0.0
    dt_list = []
    base_deg = None

    print(f"\n  >>> 开始采集 [{axis_label} · {phase_name}]（持续 {duration_s:.0f} 秒，可按 Ctrl+C 提前结束本阶段）...")
    print("  帧号 | 时间  |  Δ角度(°) |  角速度(°/s) | 角加速度(°/s²) | 帧间Δa(°/s²) | 强度条             | 状态")
    print("  " + "-" * 96)

    try:
        while True:
            elapsed = time.monotonic() - stage_t0
            if elapsed >= duration_s:
                break
            pulses = read_teach_frame(ser)
            if not pulses:
                continue

            now = time.monotonic()
            res = tracker.update(pulses[:5], now)
            dt = res["dt"]
            pos_i = res["pos_deg"][axis_idx]
            vel_i = res["vel_deg_s"][axis_idx]
            acc_i = res["acc_deg_s2"][axis_idx]
            d_acc_i = res["d_acc_deg_s2"][axis_idx]

            if base_deg is None:
                base_deg = pos_i
            rel_deg = pos_i - base_deg
            pos_vals.append(pos_i)

            if dt is not None:
                dt_list.append(dt)
                vel_abs.append(abs(vel_i))
                acc_abs.append(abs(acc_i))
                d_acc_abs.append(abs(d_acc_i))
                acc_seq.append((now - stage_t0, acc_i, vel_i))
                for j in range(5):
                    if j != axis_idx:
                        other_max_acc = max(other_max_acc, abs(res["acc_deg_s2"][j]))

            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        f"J{axis_idx + 1}",
                        phase_name,
                        res["frame"],
                        round(now - global_t0, 3),
                        round(dt, 4) if dt is not None else "",
                    ]
                    + pulses
                    + [round(x, 3) for x in res["pos_deg"]]
                    + [round(x, 2) for x in res["vel_deg_s"]]
                    + [round(x, 2) for x in res["acc_deg_s2"]]
                    + [round(abs(acc_i), 2), f"J{axis_idx + 1}"]
                )
                if csv_file is not None:
                    csv_file.flush()

            abs_a = abs(acc_i)
            bar = accel_bar(abs_a, scale=150.0, width=16)
            if dt is None:
                st = "首帧基准"
            elif abs_a < 1.0 and abs(vel_i) < 1.0:
                st = "静止 (a=0)"
            elif abs_a < 1.0:
                st = "匀速/过零"
            elif vel_i * acc_i > 0:
                st = "加速中"
            else:
                st = "减速/刹车"

            print(
                f"  #{res['frame']:2d}  | {now - stage_t0:4.1f}s | {rel_deg:+8.2f}° | "
                f"{vel_i:+10.1f}  | {acc_i:+12.1f}  | {d_acc_i:+10.1f}  | [{bar}] | {st}"
            )
    except KeyboardInterrupt:
        print("  [提前结束本阶段采样]")

    span_deg = (max(pos_vals) - min(pos_vals)) if pos_vals else 0.0
    sv = sorted(vel_abs)
    sa = sorted(acc_abs)
    sda = sorted(d_acc_abs)
    max_v = sv[-1] if sv else 0.0
    max_a = sa[-1] if sa else 0.0
    p95_a = percentile(sa, 95)
    max_da = sda[-1] if sda else 0.0

    # 估算“出现峰值加速度后，经过几帧/几秒回到静止(a≈0且v≈0)”
    settle_frames = None
    settle_sec = None
    if acc_seq and max_a > 1.0:
        peak_idx = max(range(len(acc_seq)), key=lambda k: abs(acc_seq[k][1]))
        peak_t = acc_seq[peak_idx][0]
        for k in range(peak_idx + 1, len(acc_seq)):
            t_k, a_k, v_k = acc_seq[k]
            if abs(a_k) < 1.0 and abs(v_k) < 1.0:
                settle_frames = k - peak_idx
                settle_sec = t_k - peak_t
                break

    print(
        f"  [阶段小结] 角度摆幅={span_deg:.1f}° | 峰值|v|={max_v:.1f}°/s | "
        f"峰值|a|={max_a:.1f}°/s² (P95={p95_a:.1f}) | 最大帧间|Δa|={max_da:.1f}°/s²"
    )
    if settle_frames is not None:
        print(f"             峰值后回稳(a≈0且v≈0): {settle_frames} 帧 (约 {settle_sec:.2f} 秒)")
    if other_max_acc > 15.0:
        print(f"             [提醒] 本阶段有其他轴伴随晃动 (最大 |a|={other_max_acc:.1f}°/s²)，仅作参考。")

    return {
        "frames": tracker.frame_idx,
        "span_deg": span_deg,
        "max_v": max_v,
        "max_a": max_a,
        "p95_a": p95_a,
        "max_da": max_da,
        "settle_frames": settle_frames,
        "settle_sec": settle_sec,
        "avg_dt": (sum(dt_list) / len(dt_list)) if dt_list else 0.5,
    }


def open_serial(port: str, baud: int):
    if serial is None:
        print("[错误] 缺少 pyserial，请先安装 pyserial。")
        sys.exit(1)
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.bytesize = serial.EIGHTBITS
    ser.parity = serial.PARITY_NONE
    ser.stopbits = serial.STOPBITS_ONE
    ser.timeout = 0.2
    ser.dtr = False
    ser.rts = False
    ser.open()
    return ser


def run_guided(port: str, baud: int, stage_sec: float, deadband_deg: float, csv_path: str):
    ser = open_serial(port, baud)
    csv_file = None
    csv_writer = None
    if csv_path:
        csv_file = open(csv_path, "w", newline="", encoding="utf-8-sig")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "target_axis", "phase", "frame", "elapsed_s", "dt_s",
            "p1", "p2", "p3", "p4", "p5", "p6_idle",
            "deg1", "deg2", "deg3", "deg4", "deg5",
            "vel1", "vel2", "vel3", "vel4", "vel5",
            "acc1", "acc2", "acc3", "acc4", "acc5",
            "target_abs_acc", "axis_tag",
        ])

    print("=" * 98)
    print("  NexArm J1 -> J5 逐关节加速度精细测算向导（只读串口，RM65 不会动 | ID6 已闲置）")
    print("=" * 98)
    print(f"串口: {port} @ {baud} | 每阶段时长: {stage_sec:.0f} 秒 | 静止死区: {deadband_deg:.2f}°")
    if csv_path:
        print(f"逐帧记录: {os.path.abspath(csv_path)}")
    print("\n【测量流程说明】")
    print("  我们将从下往上依次测量 J1 -> J2 -> J3 -> J4 -> J5，每个关节只需做两步：")
    print("    第 1 步（正常柔和移动）：按你平时遥操作的正常速度来回掰动这一根轴；")
    print("    第 2 步（突然猛掰停稳）：先停 1 秒 -> 突然快速猛掰一下 -> 立刻停稳保持不动。")
    print("  全程不会动 RM65，放心大胆测！测完自动出各轴对比表和阈值建议。\n")

    global_t0 = time.monotonic()
    summary = {}

    try:
        for idx, label, desc in JOINT_INFOS:
            axis_i = idx - 1
            print("\n" + "=" * 98)
            print(f"  【{idx}/5】准备测量：{label}（{desc}）")
            print("=" * 98)
            cmd = input(f"  请扶住 {label} 准备（直接【回车】开始 | 输入 s 跳过此轴 | 输入 q 结束并看总表）: ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                print(f"  -> 已跳过 {label}。")
                continue

            print(f"\n  [步骤 {idx}.1 · 正常柔和移动] 请以平时正常、柔和的节奏来回掰动【{label}】（尽量不碰其他轴）。")
            input("  准备好后按【回车】立刻开始记录...")
            st_norm = sample_single_stage(
                ser, axis_i, label, "normal", stage_sec, deadband_deg, csv_writer, csv_file, global_t0
            )

            print(f"\n  [步骤 {idx}.2 · 突发猛掰 + 停稳] 请先静止 1 秒，再【突然快速猛掰一下 {label}】后立刻停稳不动！")
            cmd2 = input("  准备好后按【回车】开始记录（输入 r 重测正常阶段 / s 跳过猛掰阶段）: ").strip().lower()
            if cmd2 == "r":
                st_norm = sample_single_stage(
                    ser, axis_i, label, "normal", stage_sec, deadband_deg, csv_writer, csv_file, global_t0
                )
                input(f"  正常阶段已重测，现在按【回车】开始【{label} 突发猛掰 + 停稳】...")
                cmd2 = ""

            if cmd2 == "s":
                st_burst = {"max_v": 0.0, "max_a": 0.0, "p95_a": 0.0, "max_da": 0.0, "settle_frames": None, "settle_sec": None, "span_deg": 0.0}
            else:
                st_burst = sample_single_stage(
                    ser, axis_i, label, "burst", stage_sec, deadband_deg, csv_writer, csv_file, global_t0
                )

            rec_trip, rec_note = recommend_axis_threshold(st_norm["max_a"], st_burst["max_a"])
            summary[idx] = {
                "label": label,
                "desc": desc,
                "normal": st_norm,
                "burst": st_burst,
                "rec_trip": rec_trip,
                "rec_note": rec_note,
            }
            if rec_trip is not None:
                print(f"\n  ★ {label} 测算完成！正常峰值={st_norm['max_a']:.1f}°/s² vs 猛掰峰值={st_burst['max_a']:.1f}°/s² -> 建议阈值 ≈ {rec_trip:.1f}°/s² ({rec_note})")

    except KeyboardInterrupt:
        print("\n[停止] 收到 Ctrl+C，直接汇总已测关节数据...")
    finally:
        ser.close()
        if csv_file is not None:
            csv_file.close()

    if not summary:
        print("\n[提示] 尚未完成任何关节的测量。")
        return

    print("\n" + "=" * 106)
    print("  NexArm J1~J5 逐关节加速度精细测算总表（请把下面整张表复制发给哈基米！）")
    print("=" * 106)
    print("轴号     | 正常最大|v| | 正常峰值|a| | 猛掰最大|v| | 猛掰峰值|a| | 猛掰回稳 | 建议突变阈值 | 说明")
    print("-" * 106)
    trips = []
    for idx in sorted(summary.keys()):
        item = summary[idx]
        sn = item["normal"]
        sb = item["burst"]
        st_txt = f"{sb['settle_frames']}帧/{sb['settle_sec']:.1f}s" if sb.get("settle_frames") is not None else "未归零"
        tr_txt = f"{item['rec_trip']:6.1f}°/s²" if item["rec_trip"] is not None else "  —   "
        if item["rec_trip"] is not None:
            trips.append(item["rec_trip"])
        print(
            f"{item['label']:<8} | {sn['max_v']:8.1f}°/s | {sn['max_a']:8.1f}°/s² | "
            f"{sb['max_v']:8.1f}°/s | {sb['max_a']:8.1f}°/s² | {st_txt:^8} | {tr_txt:^12} | {item['rec_note']}"
        )
    print("-" * 106)
    if trips:
        print(f"综合参考：各轴建议阈值区间 = [{min(trips):.1f} ~ {max(trips):.1f}] °/s² | 回零静止判定建议 = |a| <= 2.0 °/s² 且 |v| <= 2.0 °/s")
    if csv_path:
        print(f"完整逐帧 CSV 已保存至: {os.path.abspath(csv_path)}")


def run_free(port: str, baud: int, seconds: float, deadband_deg: float, csv_path: str, warn_acc: float):
    ser = open_serial(port, baud)
    tracker = JointKinematicsTracker(n=5, deadband_deg=deadband_deg)
    dur_str = f"限时 {seconds:.1f} 秒" if seconds > 0 else "持续采样（按 Ctrl+C 停止）"
    print("=" * 92)
    print(f"  NexArm 5 轴自由监测模式 | {port} @ {baud} | {dur_str} | ID6: 已闲置")
    print("=" * 92)

    csv_file = None
    csv_writer = None
    if csv_path:
        csv_file = open(csv_path, "w", newline="", encoding="utf-8-sig")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "target_axis", "phase", "frame", "elapsed_s", "dt_s",
            "p1", "p2", "p3", "p4", "p5", "p6_idle",
            "deg1", "deg2", "deg3", "deg4", "deg5",
            "vel1", "vel2", "vel3", "vel4", "vel5",
            "acc1", "acc2", "acc3", "acc4", "acc5",
            "max_abs_acc", "max_acc_axis",
        ])

    t0 = time.monotonic()
    try:
        ser.reset_input_buffer()
        while True:
            if seconds > 0 and (time.monotonic() - t0) >= seconds:
                break
            pulses = read_teach_frame(ser)
            if not pulses:
                continue
            now = time.monotonic()
            res = tracker.update(pulses[:5], now)
            dt = res["dt"]
            vel = res["vel_deg_s"]
            acc = res["acc_deg_s2"]
            if csv_writer is not None:
                csv_writer.writerow(
                    ["ALL", "free", res["frame"], round(now - t0, 3), round(dt, 4) if dt is not None else ""]
                    + pulses
                    + [round(x, 3) for x in res["pos_deg"]]
                    + [round(x, 2) for x in vel]
                    + [round(x, 2) for x in acc]
                    + [round(res["max_abs_acc"], 2), f"J{res['max_acc_axis']}"]
                )
                csv_file.flush()
            dt_txt = f"{dt:4.2f}s" if dt is not None else "首帧 "
            acc_str = ", ".join(f"{x:+6.1f}" for x in acc)
            vel_str = ", ".join(f"{x:+5.1f}" for x in vel)
            tag = (
                f"<<< 突变! J{res['max_acc_axis']}={res['max_abs_acc']:.1f}"
                if res["max_abs_acc"] > warn_acc
                else ("静止(a≈0)" if res["max_abs_acc"] < 1.0 else f"max J{res['max_acc_axis']}={res['max_abs_acc']:.1f}")
            )
            print(f"[#{res['frame']:3d} {now - t0:5.1f}s dt={dt_txt}] v:[{vel_str}] | a:[{acc_str}] | {tag} | ID6(闲置)={pulses[5]}")
    except KeyboardInterrupt:
        print("\n[停止] 收到 Ctrl+C。")
    finally:
        ser.close()
        if csv_file is not None:
            csv_file.close()


def run_selftest():
    print("== 1. 跨零解缠绕 + 速度/加速度/帧间Δa 差分自检 ==")
    tr = JointKinematicsTracker(n=5, deadband_deg=0.0)
    seq = [
        (0.0, [4080, 2000, 2000, 2000, 2000]),
        (0.5, [4080, 2000, 2000, 2000, 2000]),
        (1.0, [102, 2000, 2000, 2000, 2000]),
        (1.5, [330, 2000, 2000, 2000, 2000]),
        (2.0, [330, 2000, 2000, 2000, 2000]),
        (2.5, [330, 2000, 2000, 2000, 2000]),
    ]
    outs = [tr.update(p, t_s) for t_s, p in seq]
    assert abs(outs[1]["acc_deg_s2"][0]) < 1e-6
    assert 38.0 < outs[2]["acc_deg_s2"][0] < 45.0
    assert outs[4]["acc_deg_s2"][0] < -75.0
    assert abs(outs[5]["acc_deg_s2"][0]) < 1e-6
    assert outs[4]["d_acc_deg_s2"][0] < -110.0
    print(f"  跨零加速={outs[2]['acc_deg_s2'][0]:+.1f}°/s² | 急停={outs[4]['acc_deg_s2'][0]:+.1f}°/s² | 帧间Δa={outs[4]['d_acc_deg_s2'][0]:+.1f}°/s² -> OK")

    print("== 2. 单轴阈值推荐算法自检 ==")
    trip1, note1 = recommend_axis_threshold(normal_peak=35.0, burst_peak=140.0)
    assert trip1 is not None and 42.0 <= trip1 <= 112.0, f"推荐阈值异常: {trip1}"
    print(f"  正常=35°/s² vs 猛掰=140°/s² -> 推荐阈值={trip1}°/s² ({note1}) -> OK")

    trip2, _ = recommend_axis_threshold(normal_peak=0.0, burst_peak=0.0)
    assert trip2 is None
    print("\n[自检通过] v2 逐关节精细测算与阈值推荐逻辑全部正常。")


def main():
    ap = argparse.ArgumentParser(description="NexArm J1~J5 逐关节加速度精细测算与引导工具 v2")
    ap.add_argument("--port", default="COM4", help="串口号，默认 COM4")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    ap.add_argument("--stage-sec", type=float, default=6.0, help="逐关节模式下每个小阶段采集秒数，默认 6 秒")
    ap.add_argument("--deadband", type=float, default=0.20, help="静止死区角度（°），默认 0.20°")
    ap.add_argument("--csv", default=DEFAULT_CSV_PATH, help="保存逐帧明细的 CSV 路径")
    ap.add_argument("--free", action="store_true", help="切换到 5 轴同时自由监测模式（默认是 J1->J5 逐关节引导模式）")
    ap.add_argument("--seconds", type=float, default=0.0, help="仅 --free 模式生效：采样秒数，0 为持续采样")
    ap.add_argument("--warn-acc", type=float, default=80.0, help="仅 --free 模式生效：高亮提示阈值")
    ap.add_argument("--selftest", action="store_true", help="运行离线算法自检")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
    elif args.free:
        run_free(args.port, args.baud, args.seconds, args.deadband, args.csv, args.warn_acc)
    else:
        run_guided(args.port, args.baud, args.stage_sec, args.deadband, args.csv)


if __name__ == "__main__":
    main()
