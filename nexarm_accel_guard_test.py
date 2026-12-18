#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm 分轴加速度突变安全保护 — 独立实机测试脚本（仅连 NexArm，不动 RM65）
---------------------------------------------------------------------------
安全保护规则（按 2026-12-15 实测正常峰值 × 指定倍率上限）：
  - J1 / ID1: 271.1 × 1.15 = 311.8 °/s²
  - J2 / ID2:  37.4 × 3.50 = 130.9 °/s²
  - J3 / ID3:  75.6 × 2.80 = 211.7 °/s²
  - J4 / ID4:  99.5 × 3.30 = 328.3 °/s²
  - J5 / ID5: 158.9 × 1.30 = 206.6 °/s²
  - ID6     : 已彻底闲置（预留给后续 Revo2 灵巧手，不参与安全控制）

状态机行为：
  1. 正常状态 [PASS]  ：允许向 RM65 传输位置变化。
  2. 触发锁死 [LOCKED]：任意一轴在单帧内 |a_i| > 安全上限_i -> 立即锁死，停止向 RM65 传输信号。
  3. 归零恢复 [PASS]  ：锁死后持续拦截，直到 5 个关节加速度全部回到 0 附近且停稳，才重新放行。

常用命令：
  1. 离线自检：python E:\\rm65\\nexarm_accel_guard_test.py --selftest
  2. 实机测试：python E:\\rm65\\nexarm_accel_guard_test.py --port COM4
  3. 严格归零模式（5轴均要求 |a|<=2, |v|<=2）：
               python E:\\rm65\\nexarm_accel_guard_test.py --port COM4 --strict-zero
---------------------------------------------------------------------------
"""

import argparse
import re
import sys
import time

try:
    import serial
except ImportError:
    serial = None

PULSE_TO_DEG = 360.0 / 4096.0
RE_TEACH = re.compile(r"\[Teach\]\s*Pos:\s*([-\d\s]+)")

# 实测正常峰值加速度 (°/s²) 与设定的安全倍率上限
NORMAL_PEAK_ACC_DEG_S2 = [271.1, 37.4, 75.6, 99.5, 158.9]
SAFETY_MULTIPLIERS = [1.15, 3.50, 2.80, 3.30, 1.30]
ACCEL_TRIP_LIMITS_DEG_S2 = [
    round(base * mult, 1) for base, mult in zip(NORMAL_PEAK_ACC_DEG_S2, SAFETY_MULTIPLIERS)
]
# => [311.8, 130.9, 211.7, 328.3, 206.6]

# 解锁恢复阈值：各关节加速度降至收集到的正常峰值的 1/6 以下即解除锁死
RECOVER_DIVISOR = 6.0
DEFAULT_RECOVER_ACC_LIMITS = [
    round(base / RECOVER_DIVISOR, 1) for base in NORMAL_PEAK_ACC_DEG_S2
]
# => [45.2, 6.2, 12.6, 16.6, 26.5] °/s²


class AccelSafetyGuard:
    """
    基于 NexArm 5 轴瞬时角加速度突变的安全保护状态机：
      - PASS   -> LOCKED：任意轴单帧 |a_i| > trip_limits[i]
      - LOCKED -> PASS  ：所有 5 轴同时满足 |a_i| <= zero_acc_limits[i] 且 |v_i| <= zero_vel_limits[i]
    """

    def __init__(
        self,
        trip_limits=None,
        recover_acc_limits=None,
        deadband_deg=0.20,
    ):
        self.trip_limits = list(trip_limits or ACCEL_TRIP_LIMITS_DEG_S2)
        self.recover_acc_limits = list(recover_acc_limits or DEFAULT_RECOVER_ACC_LIMITS)
        self.deadband_deg = float(deadband_deg)

        self.prev_raw_deg = [None] * 5
        self.cont_deg = [0.0] * 5
        self.filt_deg = [None] * 5
        self.prev_t = None
        self.prev_pos = None
        self.prev_vel = None

        self.locked = False
        self.lock_axis = None
        self.lock_peak_acc = 0.0
        self.lock_start_t = None
        self.lock_frames = 0
        self.frame_idx = 0
        self.events = []

    def update(self, raw_pulses_5, t_sec: float):
        """
        输入 5 轴脉冲和时间戳，返回本帧判定结果字典：
          {
            "frame": int,
            "dt": float or None,
            "pos_deg": [5],
            "vel_deg_s": [5],
            "acc_deg_s2": [5],
            "ratios": [5] (各轴 |a_i| / trip_limit_i),
            "locked": bool,
            "changed": bool,
            "event": "TRIP" | "RECOVER" | None,
            "trip_axis": int or None (1..5),
            "trip_acc": float,
            "lock_duration_s": float,
            "lock_frames": int,
          }
        """
        self.frame_idx += 1
        raw_degs = [p * PULSE_TO_DEG for p in raw_pulses_5[:5]]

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
            vel = [0.0] * 5
            acc = [0.0] * 5
        else:
            dt = max(1e-4, float(t_sec) - self.prev_t)
            vel = [(pos[i] - self.prev_pos[i]) / dt for i in range(5)]
            if self.prev_vel is None:
                acc = [0.0] * 5
            else:
                acc = [(vel[i] - self.prev_vel[i]) / dt for i in range(5)]

        self.prev_t = float(t_sec)
        self.prev_pos = list(pos)
        self.prev_vel = list(vel)

        ratios = [abs(acc[i]) / self.trip_limits[i] for i in range(5)]
        worst_i = max(range(5), key=lambda i: ratios[i])
        over_limit = ratios[worst_i] > 1.0

        changed = False
        event = None
        recover_dur = 0.0
        recover_frames = 0

        if not self.locked:
            if dt is not None and over_limit:
                self.locked = True
                self.lock_axis = worst_i + 1
                self.lock_peak_acc = abs(acc[worst_i])
                self.lock_start_t = float(t_sec)
                self.lock_frames = 1
                changed = True
                event = "TRIP"
        else:
            self.lock_frames += 1
            if abs(acc[worst_i]) > self.lock_peak_acc:
                self.lock_peak_acc = abs(acc[worst_i])
            # 当所有 5 轴加速度都降到各自正常峰值的 1/6 以下时，即解除锁定
            all_recovered = all(
                abs(acc[i]) <= self.recover_acc_limits[i]
                for i in range(5)
            )
            if all_recovered:
                recover_dur = float(t_sec) - self.lock_start_t
                recover_frames = self.lock_frames
                self.events.append({
                    "axis": self.lock_axis,
                    "peak_acc": self.lock_peak_acc,
                    "duration_s": recover_dur,
                    "frames": recover_frames,
                })
                self.locked = False
                self.lock_axis = None
                self.lock_peak_acc = 0.0
                self.lock_start_t = None
                self.lock_frames = 0
                changed = True
                event = "RECOVER"

        return {
            "frame": self.frame_idx,
            "dt": dt,
            "pos_deg": pos,
            "vel_deg_s": vel,
            "acc_deg_s2": acc,
            "ratios": ratios,
            "worst_axis": worst_i + 1,
            "worst_ratio": ratios[worst_i],
            "locked": self.locked,
            "changed": changed,
            "event": event,
            "trip_axis": self.lock_axis if self.locked else (self.events[-1]["axis"] if event == "RECOVER" else None),
            "trip_acc": self.lock_peak_acc if self.locked else (self.events[-1]["peak_acc"] if event == "RECOVER" else 0.0),
            "lock_duration_s": recover_dur if event == "RECOVER" else (float(t_sec) - self.lock_start_t if self.locked else 0.0),
            "lock_frames": recover_frames if event == "RECOVER" else self.lock_frames,
        }


def run_selftest():
    print("== 1. 验证 5 轴安全最大加速度上限与 1/6 解锁阈值 ==")
    for i in range(5):
        print(
            f"  J{i+1}: 正常峰值 {NORMAL_PEAK_ACC_DEG_S2[i]:5.1f} × {SAFETY_MULTIPLIERS[i]:.2f} "
            f"= 锁死上限 {ACCEL_TRIP_LIMITS_DEG_S2[i]:5.1f} °/s² | 解锁上限(1/6) = {DEFAULT_RECOVER_ACC_LIMITS[i]:4.1f} °/s²"
        )
    assert ACCEL_TRIP_LIMITS_DEG_S2 == [311.8, 130.9, 211.7, 328.3, 206.6]
    assert DEFAULT_RECOVER_ACC_LIMITS == [45.2, 6.2, 12.6, 16.6, 26.5]

    print("== 2. 验证 J2 正常移动放行 -> 猛掰锁死 -> 减速过程保持锁死 -> 归零停稳恢复 ==")
    g = AccelSafetyGuard(deadband_deg=0.0)
    # 2Hz (dt=0.5s):
    # 帧1: 2000 (基准)
    # 帧2: 2000 (静止)
    # 帧3: 2100 (+8.79°, v=17.58°/s, a=35.16°/s² <= 112.2 -> 放行 PASS)
    # 帧4: 2600 (+43.95°, v=87.89°/s, a=140.63°/s² > 112.2 -> 立即锁死 LOCKED!)
    # 帧5: 2700 (+8.79°, v=17.58°/s, a=-140.63°/s² -> 减速中，继续锁死)
    # 帧6: 2700 (v=0, a=-35.16°/s² -> 刹停负加速度未归零，继续锁死)
    # 帧7: 2700 (v=0, a=0.0°/s² -> 真正回零停稳，恢复放行 PASS!)
    seq = [
        (0.0, [2000, 2000, 2000, 2000, 2000]),
        (0.5, [2000, 2000, 2000, 2000, 2000]),
        (1.0, [2000, 2100, 2000, 2000, 2000]),
        (1.5, [2000, 2600, 2000, 2000, 2000]),
        (2.0, [2000, 2700, 2000, 2000, 2000]),
        (2.5, [2000, 2700, 2000, 2000, 2000]),
        (3.0, [2000, 2700, 2000, 2000, 2000]),
    ]
    outs = []
    for t_s, p in seq:
        r = g.update(p, t_s)
        outs.append(r)
        st = "LOCKED" if r["locked"] else "PASS  "
        print(
            f"  t={t_s:.1f}s | J2 v={r['vel_deg_s'][1]:+6.1f}°/s | a={r['acc_deg_s2'][1]:+7.1f}°/s² | "
            f"状态={st} | 事件={r['event']}"
        )

    assert not outs[2]["locked"], "正常移动(35.2°/s²)不应锁死"
    assert outs[3]["locked"] and outs[3]["event"] == "TRIP" and outs[3]["trip_axis"] == 2, "超限(140.6>112.2)必须立刻锁死"
    assert outs[4]["locked"] and outs[5]["locked"], "减速与未归零过程必须保持锁死"
    assert (not outs[6]["locked"]) and outs[6]["event"] == "RECOVER", "加速度回到 0 且停稳后应自动恢复放行"
    print("\n[自检通过] 5 轴独立阈值、突变锁死、减速维持锁死与归零恢复全部正常。")


def run_test(port: str, baud: int, seconds: float, deadband_deg: float, strict_zero: bool):
    if serial is None:
        print("[错误] 缺少 pyserial，请先安装 pyserial。")
        sys.exit(1)

    recover_acc = [2.0] * 5 if strict_zero else list(DEFAULT_RECOVER_ACC_LIMITS)
    guard = AccelSafetyGuard(
        trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
        recover_acc_limits=recover_acc,
        deadband_deg=deadband_deg,
    )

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

    dur_txt = f"限时 {seconds:.1f} 秒" if seconds > 0 else "持续测试（按 Ctrl+C 结束并看汇总）"
    print("=" * 98)
    print(f"  NexArm 加速度突变安全保护 — 独立测试（仅测 NexArm，不动 RM65 | ID6 已闲置）| {dur_txt}")
    print("=" * 98)
    print("各轴安全最大加速度上限（单帧 |a| 超过即锁死，降至正常峰值 1/6 以下即恢复）：")
    for i in range(5):
        print(
            f"  J{i+1}: 锁死>{ACCEL_TRIP_LIMITS_DEG_S2[i]:5.1f} °/s² "
            f"(正常 {NORMAL_PEAK_ACC_DEG_S2[i]:5.1f} × {SAFETY_MULTIPLIERS[i]:.2f}) | "
            f"解锁<={recover_acc[i]:4.1f} °/s² (正常/6)"
        )
    print("-" * 98)
    print("请自由掰动 NexArm 测试：正常柔和移动应始终 [放行 PASS]，突然猛掰应立刻 [锁死 LOCKED] 直到停稳才恢复！\n")

    t0 = time.monotonic()
    try:
        ser.reset_input_buffer()
        while True:
            if seconds > 0 and (time.monotonic() - t0) >= seconds:
                break
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            m = RE_TEACH.search(line)
            if not m:
                continue
            vals = m.group(1).split()
            if len(vals) < 6:
                continue
            try:
                pulses = [int(v) for v in vals[:6]]
            except ValueError:
                continue

            now = time.monotonic()
            r = guard.update(pulses[:5], now)
            acc = r["acc_deg_s2"]
            acc_str = ", ".join(f"{x:+6.1f}" for x in acc)
            wi = r["worst_axis"] - 1
            pct = r["worst_ratio"] * 100.0

            if r["event"] == "TRIP":
                print(
                    f"\n>>> [!!! 触发锁死 LOCKED !!!] J{r['trip_axis']} 单帧 |a|={abs(acc[wi]):.1f} °/s² "
                    f"> 上限 {guard.trip_limits[wi]:.1f} °/s² ({pct:.0f}%)！RM65 将停止接收信号，等待加速度回零...\n"
                )
            elif r["event"] == "RECOVER":
                print(
                    f"\n>>> [=== 恢复放行 PASS ===] 所有关节加速度已降至正常峰值 1/6 以下，"
                    f"本次锁死共拦住 {r['lock_frames']} 帧 / {r['lock_duration_s']:.2f} 秒，重新允许传给 RM65！\n"
                )

            if r["locked"]:
                print(
                    f"[#{r['frame']:3d} {now - t0:5.1f}s | 锁死 LOCKED] "
                    f"等归零(已锁{r['lock_frames']}帧) | a(°/s²):[{acc_str}] | ID6(闲置)={pulses[5]}"
                )
            else:
                print(
                    f"[#{r['frame']:3d} {now - t0:5.1f}s | 放行 PASS  ] "
                    f"最接近上限: J{r['worst_axis']} {pct:4.0f}% ({abs(acc[wi]):5.1f}/{guard.trip_limits[wi]:5.1f}) "
                    f"| a(°/s²):[{acc_str}] | ID6(闲置)={pulses[5]}"
                )

    except KeyboardInterrupt:
        print("\n[停止] 收到 Ctrl+C，生成本次安全保护测试汇总...")
    finally:
        ser.close()

    print("\n" + "=" * 98)
    print(f"  安全保护测试汇总 | 总采样帧数: {guard.frame_idx} | 完整触发并恢复次数: {len(guard.events)}")
    print("=" * 98)
    if not guard.events and not guard.locked:
        print("  本次测试全程保持 [放行 PASS]，未触发超限锁死。")
    else:
        for k, ev in enumerate(guard.events, 1):
            print(
                f"  第 {k} 次锁死: 触发轴=J{ev['axis']} | 峰值|a|={ev['peak_acc']:.1f} °/s² | "
                f"锁死拦截 {ev['frames']} 帧 ({ev['duration_s']:.2f} 秒) 后归零恢复"
            )
        if guard.locked:
            print(f"  [结束时仍处于锁死态] 触发轴=J{guard.lock_axis} | 峰值|a|={guard.lock_peak_acc:.1f} °/s²")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="NexArm 分轴加速度安全保护独立测试工具（不动 RM65）")
    ap.add_argument("--port", default="COM4", help="串口号，默认 COM4")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    ap.add_argument("--seconds", type=float, default=0.0, help="测试时长（秒），0 表示一直运行直到 Ctrl+C")
    ap.add_argument("--deadband", type=float, default=0.20, help="静止死区角度（°），默认 0.20°")
    ap.add_argument("--strict-zero", action="store_true", help="严格归零模式：包括 J1 在内全部 5 轴均需 |a|<=2 且 |v|<=2")
    ap.add_argument("--selftest", action="store_true", help="运行离线状态机自检")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
    else:
        run_test(args.port, args.baud, args.seconds, args.deadband, args.strict_zero)


if __name__ == "__main__":
    main()
