#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + Revo 2 左手「大拇指最大预备位 + 电流监测 + 单键食指夹盖」交互控制与数据采集脚本
---------------------------------------------------------------------------------------
功能与安全设计：
  1. 严格复用既有 RM65 TCP JSON 与末端 RS485 (port=1, Slave ID=126) 协议，不修改根目录任何旧脚本。
  2. 真机写操作前必须显式输入大写 YES 二次确认（也支持 --readonly 纯只读监测模式）。
  3. 多重硬安全护栏：
       - 关节速度硬限幅 <= 20°/s；
       - RM65 软限位保护 + 桌面法兰安全高度围栏 Z >= 50 mm；
       - Revo 2 单通道过流自动卸力保护 (默认 450 mA)；
       - 按 [Space] 或 Ctrl+C 通过独立无锁 TCP 短连接 <10ms 立即下发 set_arm_stop 急停！
  4. 贴合现场实验流程：
       - 启动/按 [R] 复位起步位（默认保留当前 J1，仅将 J2~J6 置为垂直朝下 [J1, 15, 70, 0, 95, 135.5]）
         并自动把 Revo 2 大拇指大关节掰到最大安全活动位 (ch0小关节=60不动, ch1大关节=900)，其余四指保持张开 (60)，自动标定空载电流基线；
       - 键盘点动控制 RM65 各个关节 (选轴 1~6 + +/-) 或末端 XYZ (W/S/A/D/U/J)，将大拇指慢慢贴到瓶盖侧壁；
       - 终端实时刷新大拇指 (ch0, ch1) 与食指 (ch2) 位置、电流 (mA) 与相对基线变化量 (ΔmA)；
       - 看到大拇指电流跳变（或手动确认已贴盖）后，按 [M] 键仅驱动「食指 (ch2)」步进闭合，
         依靠电流阈值 / 位置滞后自动检测碰到瓶盖并锁存停稳（也可按 [Z] 开启电流自动触发食指模式）；
       - 夹紧后可按 [K] 单轴 J6 逆时针测试 (-30°)，或按 [C] 绕左手拇指-食指对捏中心同轴逆时针旋拧 (-45°)；
       - 按 [V] 随时开启/停止 CSV 电流与关节角遥测日志，用于标定最佳电流阈值与分析数据。

启动方式（PowerShell）：
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\thumb_middle_cap_tool.py
  # 纯只读观察电流与关节（不发任何写指令）：
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\thumb_middle_cap_tool.py --readonly
"""

import argparse
import csv
import math
import msvcrt
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_CONSOLE_DIR = os.path.join(DT_DIR, "web_console")
SIM_IL_DIR = os.path.join(DT_DIR, "sim_il")
ROOT_DIR = os.path.dirname(DT_DIR)

for _p in (WEB_CONSOLE_DIR, SIM_IL_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rm65_ik_solver import RM65_SOFT_LIMITS_DEG, RM65AlgoSolver  # noqa: E402
from sim_env import _rot_z, _rotmat_to_euler_xyz  # noqa: E402
from robot_controller import (  # noqa: E402
    DEFAULT_RM65_IP,
    DEFAULT_RM65_PORT,
    LEFT_THUMB_MID_PINCH_LOCAL,
    REAL_MAX_SPEED_DEG_S,
    REAL_MIN_FLANGE_Z_M,
    REAL_RM65_START_DEG,
    REAL_THUMB_MAX_PREP_POS,
    RealRM65Driver,
    _euler_xyz_to_rotmat,
)

OPEN_ALL_POS = [120, 400, 60, 60, 60, 60]
RECORDINGS_DIR = os.path.join(DT_DIR, "recordings")


class ThumbMiddleCapTool:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.readonly: bool = bool(args.readonly)
        self.speed_deg_s: float = max(2.0, min(REAL_MAX_SPEED_DEG_S, float(args.speed)))
        self.thumb_prep_pos: List[int] = [
            max(55, min(920, int(args.thumb_flex))),
            max(55, min(920, int(args.thumb_aux))),
            60,
            60,
            60,
            60,
        ]
        self.thumb_thresh_ma: int = int(args.thumb_thresh)
        self.middle_delta_thresh_ma: int = int(args.middle_thresh)
        self.middle_abs_thresh_ma: int = int(args.middle_abs_thresh)
        self.overcurrent_ma: int = int(args.overcurrent)

        self.arm = RealRM65Driver(ip=args.ip, port=args.port, timeout=2.0)
        self.ik = RM65AlgoSolver(max_joint_jump_deg=20.0)
        self.dev_id: Optional[int] = None

        self.selected_joint: int = 0  # 0..5 -> J1..J6
        self.joint_steps = [1.0, 2.0, 5.0, 10.0]
        self.joint_step_idx = 1  # 默认 2.0°
        self.xyz_steps_mm = [2.0, 5.0, 10.0]
        self.xyz_step_idx = 1  # 默认 5.0 mm

        self.keep_j1_on_reset: bool = True
        self.auto_middle_enabled: bool = False
        self.middle_latched: bool = False
        self.thumb_contact_streak: int = 0

        self.joints_deg: List[float] = [0.0] * 6
        self.flange_mm: List[float] = [0.0, 0.0, 0.0]
        self.pos_6: List[int] = [0] * 6
        self.cur_6: List[int] = [0] * 6
        self.base_6: List[int] = [0] * 6
        self.voltage_v: Optional[float] = None
        self.last_msg: str = "初始化中..."

        self.csv_file = None
        self.csv_writer = None
        self.csv_path: str = ""
        self.csv_rows: int = 0

    def connect(self) -> None:
        print(f"[连接] 正在连接 RM65 ({self.args.ip}:{self.args.port})...", flush=True)
        self.arm.connect()
        self.joints_deg = self.arm.get_joints_deg()
        self._update_fk()
        print(f"[连接] RM65 在线 | 当前关节角={[round(v, 2) for v in self.joints_deg]} | 法兰 Z={self.flange_mm[2]:.1f} mm", flush=True)

        self.dev_id = self.arm.probe_revo2_device()
        if self.dev_id is None:
            raise RuntimeError("未在 RM65 末端 RS485 (port=1) 检测到 Revo 2 (ID=126/127)，请检查末端 24V 供电与接线！")
        tel = self.arm.read_revo2_telemetry(device=self.dev_id)
        if tel is None:
            raise RuntimeError(f"Revo 2 (ID={self.dev_id}) 遥测读取失败")
        self.pos_6 = list(tel["positions"])
        self.cur_6 = list(tel["currents_ma"])
        self.base_6 = list(tel["currents_ma"])
        self.voltage_v = tel.get("voltage_v")
        print(
            f"[连接] Revo 2 {tel['hand_side']}(ID={self.dev_id}, {self.voltage_v}V) 在线 | 位置={self.pos_6} | 电流={self.cur_6} mA",
            flush=True,
        )

    def close(self) -> None:
        self.stop_csv()
        self.arm.close()

    def _update_fk(self) -> None:
        fp = self.ik.fk(self.joints_deg)
        self.flange_mm = [fp[0] * 1000.0, fp[1] * 1000.0, fp[2] * 1000.0]

    def _poll_once(self) -> None:
        try:
            q = self.arm.get_joints_deg()
            self.joints_deg = q
            self._update_fk()
        except Exception as exc:
            self.last_msg = f"关节读取异常: {exc}"
        if self.dev_id is not None:
            try:
                tel = self.arm.read_revo2_telemetry(device=self.dev_id)
                if tel is not None:
                    self.pos_6 = list(tel["positions"])
                    self.cur_6 = list(tel["currents_ma"])
                    if tel.get("voltage_v") is not None:
                        self.voltage_v = tel["voltage_v"]
            except Exception as exc:
                self.last_msg = f"Revo2 读取异常: {exc}"
        self._log_csv_row("POLL")

    def calibrate_baseline(self, samples: int = 5) -> None:
        if self.dev_id is None:
            return
        acc = [0.0] * 6
        valid = 0
        for _ in range(samples):
            tel = self.arm.read_revo2_telemetry(device=self.dev_id)
            if tel is not None:
                for i in range(6):
                    acc[i] += float(tel["currents_ma"][i])
                valid += 1
            time.sleep(0.08)
        if valid > 0:
            self.base_6 = [int(round(v / valid)) for v in acc]

    def _check_writable(self) -> bool:
        if self.readonly:
            self.last_msg = "[只读模式拦截] 当前使用 --readonly 启动，不发送任何写指令"
            return False
        return True

    def emergency_stop(self) -> None:
        ok, msg = self.arm.emergency_stop()
        self.auto_middle_enabled = False
        self.last_msg = f"[E-STOP] {msg}"
        print(f"\n!!! {self.last_msg} !!!", flush=True)

    def move_joints_safe(self, target_q: List[float], desc: str = "") -> bool:
        if not self._check_writable():
            return False
        clamped: List[float] = []
        for i in range(6):
            lo, hi = RM65_SOFT_LIMITS_DEG[i]
            v = float(target_q[i])
            if v < lo or v > hi:
                self.last_msg = f"[限位拦截] J{i+1}={v:.1f}° 超出软限位 [{lo}, {hi}]"
                return False
            clamped.append(v)

        fp = self.ik.fk(clamped)
        if fp[2] < REAL_MIN_FLANGE_Z_M:
            self.last_msg = (
                f"[桌面围栏拦截] 目标法兰高度 Z={fp[2]*1000:.1f} mm < 安全下限 {REAL_MIN_FLANGE_Z_M*1000:.0f} mm"
            )
            return False

        try:
            self.arm.movej_safe(clamped, max_speed_deg_s=self.speed_deg_s)
            self.joints_deg = self.arm.get_joints_deg()
            self._update_fk()
            self.last_msg = desc or f"已运动至 {[round(v, 1) for v in self.joints_deg]}"
            self._log_csv_row("MOVEJ")
            return True
        except Exception as exc:
            self.last_msg = f"RM65 运动失败: {exc}"
            return False

    def cartesian_jog(self, dx_mm: float = 0.0, dy_mm: float = 0.0, dz_mm: float = 0.0) -> bool:
        if not self._check_writable():
            return False
        q_cur = self.arm.get_joints_deg()
        pose = self.ik.fk(q_cur)
        target_pose = [
            pose[0] + dx_mm / 1000.0,
            pose[1] + dy_mm / 1000.0,
            pose[2] + dz_mm / 1000.0,
            pose[3],
            pose[4],
            pose[5],
        ]
        if target_pose[2] < REAL_MIN_FLANGE_Z_M:
            self.last_msg = f"[桌面围栏拦截] 点动目标 Z={target_pose[2]*1000:.1f} mm < {REAL_MIN_FLANGE_Z_M*1000:.0f} mm"
            return False
        ok, q_sol, reason = self.ik.ik(q_cur, target_pose, max_jump_override=20.0)
        if not ok or q_sol is None:
            self.last_msg = f"[IK 拦截] {reason}"
            return False
        return self.move_joints_safe(
            q_sol,
            desc=f"笛卡尔点动 dXYZ=({dx_mm:+.1f},{dy_mm:+.1f},{dz_mm:+.1f}) mm -> Z={target_pose[2]*1000:.1f} mm",
        )

    def prep_thumb_max(self) -> bool:
        """仅把大拇指 (ch0, ch1) 掰到最大安全活动位，其余四指保持张开 (60)，并标定空载电流基线。"""
        if not self._check_writable() or self.dev_id is None:
            return False
        ok, resp = self.arm.set_revo2_positions_time(self.thumb_prep_pos, time_ms=800, device=self.dev_id)
        if not ok:
            self.last_msg = f"大拇指预备位写入失败: {resp}"
            return False
        self.middle_latched = False
        self.thumb_contact_streak = 0
        time.sleep(0.9)
        self.calibrate_baseline(samples=5)
        self._poll_once()
        self.last_msg = (
            f"大拇指已到位 {self.thumb_prep_pos[:2]} (四指张开=60) | 基线电流={self.base_6} mA"
        )
        self._log_csv_row("THUMB_MAX_PREP")
        return True

    def reset_start_pose_and_thumb(self) -> bool:
        """复位至垂直朝下起步位（默认保持当前 J1），随后把大拇指掰到最大安全活动位并校准电流基线。"""
        if not self._check_writable():
            return False
        target_q = list(REAL_RM65_START_DEG)
        if self.keep_j1_on_reset:
            q_now = self.arm.get_joints_deg()
            target_q[0] = float(q_now[0])
        ok_arm = self.move_joints_safe(
            target_q,
            desc=f"已复位至垂直起步位 (KeepJ1={self.keep_j1_on_reset}, J1={target_q[0]:.1f}°, J6={target_q[5]:.1f}°)",
        )
        if not ok_arm:
            return False
        return self.prep_thumb_max()

    def close_middle_with_current_latch(self) -> bool:
        """
        核心单键动作 [M]（官方单指寄存器 1052..1054, finger_id=3）：
          - 大拇指 (ch0, ch1) 维持当前位置不动，食指/无名指/小指 (ch2, 4, 5) 保持 60 不动；
          - 仅步进闭合中指 (ch3，finger_id=3)，实时监测中指电流与大拇指电流变化；
          - 一旦中指电流增量/绝对值/位置滞后达到接触阈值即停稳锁存；
          - 若任意通道电流 >= overcurrent_ma，中指立即回退卸力。
        """
        if not self._check_writable() or self.dev_id is None:
            return False
        tel0 = self.arm.read_revo2_telemetry(device=self.dev_id)
        if tel0 is None:
            self.last_msg = "无法读取 Revo 2 初始遥测，中止中指闭合"
            return False
        self.pos_6 = list(tel0["positions"])
        self.cur_6 = list(tel0["currents_ma"])
        base_mid_ma = int(tel0["currents_ma"][3])

        cmd = [
            max(55, min(920, int(self.pos_6[0]))),
            max(55, min(920, int(self.pos_6[1]))),
            60,
            max(60, min(820, int(self.pos_6[3]))),
            60,
            60,
        ]
        print(
            f"\n[中指闭合] 开始步进闭合 ch3 (起始 pos={cmd[3]}, 基线 I_mid={base_mid_ma} mA, 阈值 ΔI>={self.middle_delta_thresh_ma}mA / |I|>={self.middle_abs_thresh_ma}mA)...",
            flush=True,
        )

        for step in range(24):
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch == b" ":
                    self.emergency_stop()
                    return False
                if ch in (b"\x1b", b"x", b"X"):
                    self.last_msg = "手动中止中指闭合"
                    return False

            cmd[3] = min(820, cmd[3] + 35)
            ok_w, resp = self.arm.set_revo2_single_finger(
                finger_idx=3, position=cmd[3], time_ms=350, device=self.dev_id
            )
            if not ok_w:
                self.last_msg = f"中指第 {step+1} 步写入失败: {resp}"
                return False

            time.sleep(0.16)
            tel = self.arm.read_revo2_telemetry(device=self.dev_id)
            if tel is None:
                continue
            self.pos_6 = list(tel["positions"])
            self.cur_6 = list(tel["currents_ma"])
            self._log_csv_row(f"MID_STEP_{step+1}")

            over_i = [i for i in range(6) if abs(self.cur_6[i]) >= self.overcurrent_ma]
            if over_i:
                self.arm.set_revo2_single_finger(
                    finger_idx=3, position=max(60, self.pos_6[3] - 60), time_ms=450, device=self.dev_id
                )
                self.last_msg = (
                    f"[过流保护] 通道 {over_i} 电流={self.cur_6} mA >= {self.overcurrent_ma} mA，中指已回退卸力！"
                )
                print(f"  !! {self.last_msg}", flush=True)
                return False

            d_mid = abs(self.cur_6[3] - base_mid_ma)
            d_t0 = self.cur_6[0] - self.base_6[0]
            d_t1 = self.cur_6[1] - self.base_6[1]
            lag_mid = cmd[3] - self.pos_6[3]
            print(
                f"  step {step+1:02d} | cmd3={cmd[3]:3d} pos3={self.pos_6[3]:3d} lag={lag_mid:+3d} "
                f"| I_mid={self.cur_6[3]:+4d}mA (Δ={d_mid:3d}) | I_thumb=({self.cur_6[0]:+4d},{self.cur_6[1]:+4d})mA (Δ={d_t0:+4d},{d_t1:+4d})",
                flush=True,
            )

            if (
                d_mid >= self.middle_delta_thresh_ma
                or abs(self.cur_6[3]) >= self.middle_abs_thresh_ma
                or (lag_mid >= 40 and abs(self.cur_6[3]) >= 95)
            ):
                self.arm.set_revo2_single_finger(
                    finger_idx=3, position=min(820, self.pos_6[3] + 25), time_ms=400, device=self.dev_id
                )
                self.middle_latched = True
                time.sleep(0.25)
                self._poll_once()
                self._log_csv_row("MID_LATCHED")
                self.last_msg = (
                    f"[夹盖锁存成功] 中指 pos={self.pos_6[3]} I={self.cur_6[3]}mA(Δ={d_mid}mA) | "
                    f"拇指 I=({self.cur_6[0]},{self.cur_6[1]})mA"
                )
                print(f"  ==> {self.last_msg}", flush=True)
                return True

            if cmd[3] >= 820:
                break

        self.last_msg = "中指闭合到达行程上限 (820)，未触发明显阻力电流（可能未夹到瓶盖）"
        print(f"  [提示] {self.last_msg}", flush=True)
        return False

    def open_middle_only(self) -> bool:
        """仅松开中指回 60，保持大拇指在预备位方便继续微调重试。"""
        if not self._check_writable() or self.dev_id is None:
            return False
        ok, resp = self.arm.set_revo2_single_finger(finger_idx=3, position=60, time_ms=600, device=self.dev_id)
        if not ok:
            self.last_msg = f"仅松开中指失败: {resp}"
            return False
        self.middle_latched = False
        time.sleep(0.5)
        self._poll_once()
        self.last_msg = "中指已松回 60（大拇指维持预备位）"
        self._log_csv_row("OPEN_MIDDLE")
        return True

    def open_all_fingers(self) -> bool:
        if not self._check_writable() or self.dev_id is None:
            return False
        ok, resp = self.arm.set_revo2_positions_time(OPEN_ALL_POS, time_ms=700, device=self.dev_id)
        if not ok:
            self.last_msg = f"五指舒展失败: {resp}"
            return False
        self.middle_latched = False
        time.sleep(0.5)
        self._poll_once()
        self.last_msg = f"五指已全部舒展张开 -> {OPEN_ALL_POS}"
        self._log_csv_row("OPEN_ALL")
        return True

    def twist_j6_single(self, delta_deg: float) -> bool:
        """单轴 J6 安全测试（垂直朝下位姿下 J6 负方向 = 俯视逆时针拧松）。"""
        if not self._check_writable():
            return False
        q_now = self.arm.get_joints_deg()
        q_tgt = list(q_now)
        q_tgt[5] = q_now[5] + float(delta_deg)
        return self.move_joints_safe(
            q_tgt,
            desc=f"单轴 J6 旋转 {delta_deg:+.1f}° ({q_now[5]:.1f}° -> {q_tgt[5]:.1f}°)",
        )

    def twist_coaxial_pinch(self, ccw_deg: float = 45.0) -> bool:
        """多轴协调同轴旋拧：绕左手拇指-食指对捏中心 [+37, -15, +81]mm 旋转，消除偏心拖拽。"""
        if not self._check_writable():
            return False
        q_cur = self.arm.get_joints_deg()
        p0 = self.ik.fk(q_cur)
        r0 = _euler_xyz_to_rotmat(p0[3], p0[4], p0[5])
        pinch_w0 = np.array(p0[:3], dtype=float) + r0 @ LEFT_THUMB_MID_PINCH_LOCAL
        n_steps = max(1, int(math.ceil(abs(ccw_deg) / 15.0)))
        for k in range(1, n_steps + 1):
            ang = ccw_deg * (k / float(n_steps))
            r_new = _rot_z(math.radians(ang)) @ r0
            flange_new = pinch_w0 - r_new @ LEFT_THUMB_MID_PINCH_LOCAL
            if flange_new[2] < REAL_MIN_FLANGE_Z_M:
                self.last_msg = f"[围栏拦截] 同轴旋拧第 {k} 步 Z={flange_new[2]*1000:.1f}mm < {REAL_MIN_FLANGE_Z_M*1000:.0f}mm"
                return False
            rx, ry, rz = _rotmat_to_euler_xyz(r_new)
            ok, q_sol, reason = self.ik.ik(
                q_cur,
                [float(flange_new[0]), float(flange_new[1]), float(flange_new[2]), rx, ry, rz],
                max_jump_override=25.0,
            )
            if not ok or q_sol is None:
                self.last_msg = f"[IK 拦截] 同轴旋拧 {ang:+.0f}°: {reason}"
                return False
            if not self.move_joints_safe(q_sol, desc=f"同轴逆时针旋拧 {ang:+.0f}°/{ccw_deg:+.0f}°"):
                return False
            q_cur = q_sol
        self.last_msg = f"同轴对捏中心旋拧 {ccw_deg:+.0f}° 完成！"
        return True

    def toggle_csv(self) -> None:
        if self.csv_file is not None:
            self.stop_csv()
            self.last_msg = f"CSV 记录已停止并保存 ({self.csv_rows} 行): {self.csv_path}"
            return
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(RECORDINGS_DIR, f"thumb_middle_{ts}.csv")
        self.csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(
            [
                "time_s",
                "event",
                "j1_deg", "j2_deg", "j3_deg", "j4_deg", "j5_deg", "j6_deg",
                "flange_x_mm", "flange_y_mm", "flange_z_mm",
                "pos0_tflex", "pos1_taux", "pos2_idx", "pos3_mid", "pos4_rng", "pos5_pnk",
                "cur0_ma", "cur1_ma", "cur2_ma", "cur3_ma", "cur4_ma", "cur5_ma",
                "d_cur0_ma", "d_cur1_ma", "d_cur3_ma",
            ]
        )
        self.csv_rows = 0
        self.last_msg = f"开始 CSV 电流与关节记录 -> {self.csv_path}"

    def stop_csv(self) -> None:
        if self.csv_file is not None:
            try:
                self.csv_file.flush()
                self.csv_file.close()
            except Exception:
                pass
            self.csv_file = None
            self.csv_writer = None

    def _log_csv_row(self, event: str) -> None:
        if self.csv_writer is None:
            return
        d0 = self.cur_6[0] - self.base_6[0]
        d1 = self.cur_6[1] - self.base_6[1]
        d3 = self.cur_6[3] - self.base_6[3]
        self.csv_writer.writerow(
            [f"{time.time():.3f}", event]
            + [f"{v:.2f}" for v in self.joints_deg]
            + [f"{v:.1f}" for v in self.flange_mm]
            + list(self.pos_6)
            + list(self.cur_6)
            + [d0, d1, d3]
        )
        self.csv_rows += 1
        if self.csv_rows % 10 == 0 and self.csv_file is not None:
            self.csv_file.flush()

    def print_help(self) -> None:
        print("=" * 84)
        print("  RM65-BI + Revo 2 左手「大拇指预备 + 电流监测 + 单键中指夹盖」控制台")
        print("=" * 84)
        print("  [1..6] 选关节 J1..J6   [+ / -] 或 [] / [] 步进当前关节   [Tab] 切换关节步长 (1/2/5/10°)")
        print("  [W/S] X±  [A/D] Y±  [U/J] Z± (桌面围栏 Z>=50mm)          [G] 切换 XYZ 步长 (2/5/10mm)")
        print("  [R] 复位起步位(保J1) + 大拇指预备位 + 校准电流基线       [T] 仅大拇指预备位 + 校准基线")
        print("  [M] ★仅中指步进闭合+电流锁存夹盖★                        [Z] 开关自动触发(拇指贴盖自动闭中指)")
        print("  [O] 仅松开中指(拇指留预备位)  [P] 五指全部张开            [B] 重新归零空载电流基线")
        print("  [K] 单轴 J6 -30°(俯视逆时针)  [L] 单轴 J6 +30°(回转)      [C] 同轴对捏中心逆时针旋拧 -45°")
        print("  [V] 开始/停止 CSV 电流关节记录  [H] 显示帮助  [Space] 紧急急停!  [Q] 安全退出")
        print("=" * 84, flush=True)

    def print_status_line(self) -> None:
        d0 = self.cur_6[0] - self.base_6[0]
        d1 = self.cur_6[1] - self.base_6[1]
        d3 = self.cur_6[3] - self.base_6[3]
        t_delta = max(abs(d0), abs(d1))
        hit_tag = " [!!拇指贴盖触发!! 按M闭中指]" if t_delta >= self.thumb_thresh_ma else ""
        rec_tag = f" REC:{self.csv_rows}" if self.csv_file is not None else ""
        auto_tag = " AUTO:ON" if self.auto_middle_enabled else ""
        j_str = " ".join(
            f"{'*' if i == self.selected_joint else ''}J{i+1}:{self.joints_deg[i]:+6.1f}"
            for i in range(6)
        )
        line = (
            f"\r{j_str} | Z:{self.flange_mm[2]:5.1f}mm "
            f"| 拇指pos=({self.pos_6[0]:3d},{self.pos_6[1]:3d}) I=({self.cur_6[0]:+4d},{self.cur_6[1]:+4d}) Δ=({d0:+4d},{d1:+4d}) "
            f"| 中指pos={self.pos_6[3]:3d} I={self.cur_6[3]:+4d} Δ={d3:+4d}{rec_tag}{auto_tag}{hit_tag}   "
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def run_loop(self) -> None:
        self.print_help()
        if not self.readonly and not self.args.no_init_thumb:
            print("[初始化] 正在将大拇指移动至最大安全预备位并标定空载电流基线...", flush=True)
            self.prep_thumb_max()
            print(f"[初始化] {self.last_msg}", flush=True)

        last_poll = 0.0
        try:
            while True:
                now = time.monotonic()
                if now - last_poll >= 0.25:
                    last_poll = now
                    self._poll_once()
                    self.print_status_line()

                    # 可选：自动模式（默认关闭，按 [Z] 开启）——大拇指连续 2 拍电流增量 >= 阈值自动触发食指闭合
                    t_delta = max(abs(self.cur_6[0] - self.base_6[0]), abs(self.cur_6[1] - self.base_6[1]))
                    if t_delta >= self.thumb_thresh_ma:
                        self.thumb_contact_streak += 1
                    else:
                        self.thumb_contact_streak = 0

                    if (
                        self.auto_middle_enabled
                        and not self.middle_latched
                        and self.thumb_contact_streak >= 2
                    ):
                        print(
                            f"\n[自动触发] 检测到连续 2 拍大拇指接触电流 ΔI={t_delta}mA >= {self.thumb_thresh_ma}mA，自动启动食指闭合！",
                            flush=True,
                        )
                        self.close_middle_with_current_latch()
                        self.auto_middle_enabled = False  # 单次触发后自动关闭，防重复误触发

                if not msvcrt.kbhit():
                    time.sleep(0.03)
                    continue

                raw = msvcrt.getch()
                # 忽略方向键等双字节前缀的第二个字节
                if raw in (b"\x00", b"\xe0"):
                    _ = msvcrt.getch()
                    continue

                if raw == b" ":
                    self.emergency_stop()
                    continue

                ch = raw.decode("ascii", errors="ignore").lower()
                if ch == "q":
                    print("\n[退出] 正在安全断开连接...", flush=True)
                    break
                elif ch == "h":
                    print("")
                    self.print_help()
                elif ch in ("1", "2", "3", "4", "5", "6"):
                    self.selected_joint = int(ch) - 1
                    print(f"\n[选轴] 当前控制关节 -> J{self.selected_joint + 1} (步长 {self.joint_steps[self.joint_step_idx]}°)", flush=True)
                elif ch == "\t":
                    self.joint_step_idx = (self.joint_step_idx + 1) % len(self.joint_steps)
                    print(f"\n[步长] 关节步长切换为 {self.joint_steps[self.joint_step_idx]}°", flush=True)
                elif ch == "g":
                    self.xyz_step_idx = (self.xyz_step_idx + 1) % len(self.xyz_steps_mm)
                    print(f"\n[步长] 笛卡尔 XYZ 步长切换为 {self.xyz_steps_mm[self.xyz_step_idx]} mm", flush=True)
                elif ch in ("+", "=", "]"):
                    step = self.joint_steps[self.joint_step_idx]
                    q_t = list(self.joints_deg)
                    q_t[self.selected_joint] += step
                    self.move_joints_safe(q_t, desc=f"J{self.selected_joint+1} +{step}° -> {q_t[self.selected_joint]:.1f}°")
                    print(f"\n[关节] {self.last_msg}", flush=True)
                elif ch in ("-", "_", "["):
                    step = self.joint_steps[self.joint_step_idx]
                    q_t = list(self.joints_deg)
                    q_t[self.selected_joint] -= step
                    self.move_joints_safe(q_t, desc=f"J{self.selected_joint+1} -{step}° -> {q_t[self.selected_joint]:.1f}°")
                    print(f"\n[关节] {self.last_msg}", flush=True)
                elif ch == "w":
                    self.cartesian_jog(dx_mm=self.xyz_steps_mm[self.xyz_step_idx])
                    print(f"\n[点动] {self.last_msg}", flush=True)
                elif ch == "s":
                    self.cartesian_jog(dx_mm=-self.xyz_steps_mm[self.xyz_step_idx])
                    print(f"\n[点动] {self.last_msg}", flush=True)
                elif ch == "a":
                    # 注意：为了与 W/S/A/D 不冲突，Wait — 检查键盘分配！
                    # W/S/A/D 为 XY 点动；自动触发改用 [Z] 键！
                    self.cartesian_jog(dy_mm=self.xyz_steps_mm[self.xyz_step_idx])
                    print(f"\n[点动] {self.last_msg}", flush=True)
                elif ch == "d":
                    self.cartesian_jog(dy_mm=-self.xyz_steps_mm[self.xyz_step_idx])
                    print(f"\n[点动] {self.last_msg}", flush=True)
                elif ch == "u":
                    self.cartesian_jog(dz_mm=self.xyz_steps_mm[self.xyz_step_idx])
                    print(f"\n[点动] {self.last_msg}", flush=True)
                elif ch == "j":
                    self.cartesian_jog(dz_mm=-self.xyz_steps_mm[self.xyz_step_idx])
                    print(f"\n[点动] {self.last_msg}", flush=True)
                elif ch == "r":
                    print("\n[复位] 正在执行垂直起步位复位(保留J1) + 大拇指最大预备位...", flush=True)
                    self.reset_start_pose_and_thumb()
                    print(f"[复位] {self.last_msg}", flush=True)
                elif ch == "t":
                    print("\n[大拇指] 正在移动至最大安全预备位并标定基线...", flush=True)
                    self.prep_thumb_max()
                    print(f"[大拇指] {self.last_msg}", flush=True)
                elif ch == "b":
                    print("\n[校准] 正在重新采样 5 帧空载电流基线...", flush=True)
                    self.calibrate_baseline(samples=5)
                    print(f"[校准] 新电流基线={self.base_6} mA", flush=True)
                elif ch == "m":
                    self.close_middle_with_current_latch()
                elif ch == "z":
                    self.auto_middle_enabled = not self.auto_middle_enabled
                    self.thumb_contact_streak = 0
                    print(
                        f"\n[自动模式] 大拇指贴盖自动触发食指闭合已{'开启 (阈值 ΔI>=' + str(self.thumb_thresh_ma) + 'mA)' if self.auto_middle_enabled else '关闭'}",
                        flush=True,
                    )
                elif ch == "o":
                    self.open_middle_only()
                    print(f"\n[食指] {self.last_msg}", flush=True)
                elif ch == "p":
                    self.open_all_fingers()
                    print(f"\n[五指] {self.last_msg}", flush=True)
                elif ch == "k":
                    self.twist_j6_single(-30.0)
                    print(f"\n[拧盖测试] {self.last_msg}", flush=True)
                elif ch == "l":
                    self.twist_j6_single(+30.0)
                    print(f"\n[回转] {self.last_msg}", flush=True)
                elif ch == "c":
                    print("\n[同轴旋拧] 正在绕左手拇指-食指对捏中心同轴逆时针旋转 45°...", flush=True)
                    self.twist_coaxial_pinch(ccw_deg=45.0)
                    print(f"[同轴旋拧] {self.last_msg}", flush=True)
                elif ch == "v":
                    self.toggle_csv()
                    print(f"\n[CSV] {self.last_msg}", flush=True)
        except KeyboardInterrupt:
            self.emergency_stop()


def main() -> None:
    ap = argparse.ArgumentParser(description="RM65-BI + Revo 2 大拇指最大位 + 电流监测 + 单键食指夹盖工具")
    ap.add_argument("--ip", default=DEFAULT_RM65_IP, help=f"RM65 IP 地址，默认 {DEFAULT_RM65_IP}")
    ap.add_argument("--port", type=int, default=DEFAULT_RM65_PORT, help=f"RM65 TCP 端口，默认 {DEFAULT_RM65_PORT}")
    ap.add_argument("--speed", type=float, default=12.0, help="RM65 关节最大速度 (°/s)，硬上限 20.0，默认 12.0")
    ap.add_argument("--thumb-flex", type=int, default=REAL_THUMB_MAX_PREP_POS[0], help="大拇指小关节(ch0 Flex)预备位 (55~920)，默认 60（不动/舒展）")
    ap.add_argument("--thumb-aux", type=int, default=REAL_THUMB_MAX_PREP_POS[1], help="大拇指大关节(ch1 Aux)最大预备位 (55~920)，默认 900")
    ap.add_argument("--thumb-thresh", type=int, default=80, help="大拇指贴盖电流增量阈值 ΔI (mA)，默认 80")
    ap.add_argument("--middle-thresh", "--index-thresh", dest="middle_thresh", type=int, default=110, help="食指触盖电流增量阈值 ΔI (mA)，默认 110")
    ap.add_argument("--middle-abs-thresh", "--index-abs-thresh", dest="middle_abs_thresh", type=int, default=165, help="食指触盖绝对电流阈值 |I| (mA)，默认 165")
    ap.add_argument("--overcurrent", type=int, default=450, help="单通道过流保护阈值 (mA)，默认 450")
    ap.add_argument("--no-init-thumb", action="store_true", help="启动时不自动移动大拇指，待手动按 T/R 再执行")
    ap.add_argument("--readonly", action="store_true", help="纯只读模式：仅实时显示关节与电流，不发任何写指令")
    args = ap.parse_args()

    if not args.readonly:
        print("=" * 76)
        print("  真机安全确认：即将控制真实 RM65-BI 与末端 Revo 2 左手！")
        print(f"  目标 IP={args.ip}:{args.port} | 硬限速<={min(20.0, args.speed):.1f}°/s | 桌面围栏 Z>=50mm | 过流保护 {args.overcurrent}mA")
        print("  注意：请勿与 Web 控制台同时处于 REAL 模式争抢同一条 RM65 TCP/RS485 连接！")
        print("=" * 76)
        ans = input("请输入大写 YES 确认进入真机控制（其他任意输入退出）: ").strip()
        if ans != "YES":
            print("已取消启动，未发送任何指令。")
            return

    tool = ThumbMiddleCapTool(args)
    try:
        tool.connect()
        tool.run_loop()
    finally:
        tool.close()


if __name__ == "__main__":
    main()
