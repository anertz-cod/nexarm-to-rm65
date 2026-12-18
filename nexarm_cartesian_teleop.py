#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NexArm -> RM65 阶段二：6-DOF 空间映射与官方 SDK 端点解算主控程序（方案 A / 支持竖直零位启动）
---------------------------------------------------------------------------
架构链路（双重柔和滤波 + 4 态安全保护，默认支持 RM65 竖直零位 [0,0,0,0,0,0] 直接启动）：
  NexArm ID1~ID5 (2Hz)
    -> AngleUnwrapper（取模跨零解缠绕，抗 J1 int16 多圈溢出 + 0.20° 死区）
    -> AccelMonitor5Axis（5 轴实测加速度突变保护 + 刹停中禁解锁）
    -> pose 模式（默认，方案 A）：
         LeaderAngleSmoother（100Hz 连续弧线平滑，消除 2Hz 割圆弦导致的虚假弯肘）
         -> NexArmFK（与 RM65 同向、0.5× 等比 0.425m 模型 -> 主臂 6-DOF 末端位姿）
         -> CartesianTeleopMapper（6-DOF 位置 + 全姿态增量映射 + 桌面墙/球壳围栏）
         -> RM65AlgoSolver（官方 SDK rm_algo_inverse_kinematics_all 全分支择优 + 软限位 + 防甩臂）
         -> SecondOrderJointSmoother（关节空间二阶静音限幅，J2/J3 加速度权重 65%/60%）
         -> RM65 movej_canfd (100Hz, follow=True, trajectory_mode=2, radio=600)
    -> pos 模式（可选 `--ik-mode pos`）：
         腕心跟踪 -> 3D 增量位置 + 锁定姿态 -> CartesianSecondOrderSmoother -> 官方 IK -> 关节静音平滑

常用命令：
  1. 离线全链路 + 竖直启动自检 ：python E:\rm65\nexarm_cartesian_teleop.py --selftest
  2. 只连 NexArm 校验 3D 方向  ：python E:\rm65\nexarm_cartesian_teleop.py --check-fk
  3. 安全干跑（不动真机）      ：python E:\rm65\nexarm_cartesian_teleop.py --dry-run
  4. 真机 6-DOF 空间联动       ：python E:\rm65\nexarm_cartesian_teleop.py --live --max-speed 20 --max-accel 30
---------------------------------------------------------------------------
"""

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np

try:
    import msvcrt
except ImportError:
    msvcrt = None

from cartesian_mapper import (
    CartesianSecondOrderSmoother,
    CartesianTeleopMapper,
    LeaderAngleSmoother,
    WorkspaceFence,
)
from nexarm_kinematics import NexArmFK, NexArmLinkConfig
from nexarm_to_rm65 import (
    ACCEL_TRIP_LIMITS_DEG_S2,
    DEFAULT_BRAKE_FRAMES,
    DEFAULT_CALIB_PATH,
    DEFAULT_RECOVER_ACC_LIMITS,
    JOINT_ACCEL_WEIGHTS,
    PULSE_TO_DEG,
    RM65_SOFT_LIMITS_DEG,
    AngleUnwrapper,
    NexArmReader,
    RM65Client,
    SecondOrderJointSmoother,
    precise_sleep_until,
    windows_high_res_timer,
)
from rm65_ik_solver import RM65AlgoSolver

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LINK_CONFIG_PATH = os.path.join(_HERE, "nexarm_cartesian_config.json")


def compute_abs_logical_deg(
    cont_deg_5: List[float], link_cfg: NexArmLinkConfig
) -> Tuple[List[float], List[str]]:
    """
    将 NexArm 原始连续角按标定零位 (zero_offsets_deg, joint_dirs) 转为 RM65 绝对逻辑 5 轴角：
      - 每轴先取模归一化到 [-180, 180)，彻底免疫 J1 多圈计数偏移导致的整圈甩臂；
      - 再按 RM65 软限位夹紧保护，返回 (q_abs_5, clamped_notes)。
    """
    offs = link_cfg.zero_offsets_deg
    dirs = link_cfg.joint_dirs
    q_abs: List[float] = []
    clamped_notes: List[str] = []
    for i in range(5):
        raw_diff = (float(cont_deg_5[i]) - float(offs[i]) + 180.0) % 360.0 - 180.0
        val = float(dirs[i]) * raw_diff
        lo, hi = RM65_SOFT_LIMITS_DEG[i]
        lo_s, hi_s = lo + 0.5, hi - 0.5
        if val < lo_s:
            clamped_notes.append(f"J{i+1}({val:.1f}°->{lo_s:.1f}°)")
            val = lo_s
        elif val > hi_s:
            clamped_notes.append(f"J{i+1}({val:.1f}°->{hi_s:.1f}°)")
            val = hi_s
        q_abs.append(val)
    return q_abs, clamped_notes


def clamp_logical_soft_limits(
    q_deg_5: List[float], margin_deg: float = 0.5
) -> Tuple[List[float], List[str]]:
    """
    对 pose 模式下的 5 轴主臂逻辑角逐轴做软限位内缩夹紧（默认留 0.5° 余量给 IK）：
      - 单轴超限时仅该轴贴墙停在安全边界，不连坐锁死其余 4 个轴；
      - 一旦将主臂掰回正常区间，夹紧自动解除，立刻丝滑恢复跟随，彻底杜绝软限位死锁。
    """
    out: List[float] = []
    notes: List[str] = []
    for i in range(5):
        lo, hi = RM65_SOFT_LIMITS_DEG[i]
        lo_s, hi_s = lo + margin_deg, hi - margin_deg
        v = float(q_deg_5[i])
        if v < lo_s:
            out.append(lo_s)
            notes.append(f"J{i+1}贴软限位({lo_s:+.1f}°)")
        elif v > hi_s:
            out.append(hi_s)
            notes.append(f"J{i+1}贴软限位({hi_s:+.1f}°)")
        else:
            out.append(v)
    return out, notes


def _is_same_blocked_target(
    blocked_target, target_pose: List[float], q_log_target: List[float]
) -> bool:
    """判定目标是否仍停留在上次 IK 拦截点：位置差 < 3mm 且主臂 5 轴角差均 < 0.3° 才继续跳过。"""
    if blocked_target is None:
        return False
    b_pos, b_q = blocked_target
    if math.dist(target_pose[:3], b_pos) >= 0.003:
        return False
    if max(abs(q_log_target[i] - b_q[i]) for i in range(5)) >= 0.3:
        return False
    return True


# ---------------------------------------------------------------------------
# 5 轴瞬时角加速度安全监测器（与阶段一实测阈值完全一致）
# ---------------------------------------------------------------------------
class AccelMonitor5Axis:
    """监测 NexArm ID1~ID5 瞬时角加速度，提供 TRIP / RECOVER 事件，保留原 3D 对齐基准。"""

    def __init__(
        self,
        trip_limits=None,
        recover_acc_limits=None,
        enabled: bool = True,
    ):
        self.trip_limits = list(trip_limits or ACCEL_TRIP_LIMITS_DEG_S2)
        self.recover_acc_limits = list(recover_acc_limits or DEFAULT_RECOVER_ACC_LIMITS)
        self.enabled = bool(enabled)

        self.prev_t = None
        self.prev_pos = None
        self.prev_vel = None
        self.last_vel = [0.0] * 5
        self.last_acc = [0.0] * 5
        self.locked = False
        self.trip_axis = None
        self.trip_acc = 0.0

    def relock(self):
        """解锁同步被拒绝（主从偏离过大）时重新锁死，不产生 TRIP 事件。"""
        self.locked = True

    def update(
        self,
        cont_deg_5: List[float],
        t_sec: float,
        allow_recover: bool = True,
    ) -> Tuple[bool, str, dict]:
        """
        返回 (is_active, event['TRIP'|'RECOVER'|None], info)。
        allow_recover: 仅当 RM65 已柔和刹停完毕 (LOCKED_HOLD) 时才允许解锁。
        """
        if self.prev_t is None or self.prev_pos is None:
            dt = None
            self.prev_t = float(t_sec)
            self.prev_pos = list(cont_deg_5[:5])
            self.prev_vel = None
            self.last_vel = [0.0] * 5
            self.last_acc = [0.0] * 5
        else:
            dt = float(t_sec) - self.prev_t
            if dt > 1e-4:
                vel = [(cont_deg_5[i] - self.prev_pos[i]) / dt for i in range(5)]
                if self.prev_vel is None:
                    acc = [0.0] * 5
                else:
                    acc = [(vel[i] - self.prev_vel[i]) / dt for i in range(5)]
                self.prev_t = float(t_sec)
                self.prev_pos = list(cont_deg_5[:5])
                self.prev_vel = list(vel)
                self.last_vel = list(vel)
                self.last_acc = list(acc)

        ratios = [abs(self.last_acc[i]) / self.trip_limits[i] for i in range(5)]
        worst_i = max(range(5), key=lambda i: ratios[i])
        over_limit = self.enabled and (dt is not None) and (ratios[worst_i] > 1.0)

        event = None
        if not self.locked:
            if over_limit:
                self.locked = True
                self.trip_axis = worst_i + 1
                self.trip_acc = abs(self.last_acc[worst_i])
                event = "TRIP"
        else:
            all_recovered = all(
                abs(self.last_acc[i]) <= self.recover_acc_limits[i]
                for i in range(5)
            )
            if all_recovered and allow_recover:
                self.locked = False
                event = "RECOVER"

        info = {
            "vel": list(self.last_vel),
            "acc": list(self.last_acc),
            "worst_axis": worst_i + 1,
            "worst_ratio": ratios[worst_i],
            "trip_axis": self.trip_axis,
            "trip_acc": self.trip_acc,
        }
        return (not self.locked), event, info


# ---------------------------------------------------------------------------
# 功能 1：离线全链路 + 竖直零位专项自检（--selftest）
# ---------------------------------------------------------------------------
def run_selftest():
    print("== 1. NexArm FK 与 RM65 官方 SDK 方向严格对齐校验 ==")
    fk = NexArmFK(NexArmLinkConfig())
    solver = RM65AlgoSolver(max_joint_jump_deg=35.0)

    # 逐轴对比 NexArm FK 2x 放大后的位移与 RM65 官方 FK，必须完全同向且误差 < 0.1 mm
    p_m0, r_m0 = fk.fk_from_logical_deg([0, 0, 0, 0, 0])
    p_s0 = solver.fk([0, 0, 0, 0, 0, 0])
    for label, q5 in [
        ("J2 +20°", [0, 20, 0, 0, 0]),
        ("J3 +20°", [0, 0, 20, 0, 0]),
        ("J5 +20°", [0, 0, 0, 0, 20]),
        ("J1 +30°, J2 +20°", [30, 20, 0, 0, 0]),
    ]:
        pm, _ = fk.fk_from_logical_deg(q5)
        ps = solver.fk(q5 + [0])
        dp_nex_scaled = 2.0 * (pm - p_m0)
        dp_rm65 = np.array(ps[:3]) - np.array(p_s0[:3])
        diff_mm = float(np.linalg.norm(dp_nex_scaled - dp_rm65)) * 1000.0
        print(f"  {label:18s}: NexArm×2 ΔXYZ={np.round(dp_nex_scaled*1000,1)} mm | RM65 ΔXYZ={np.round(dp_rm65*1000,1)} mm | 误差={diff_mm:.4f} mm")
        assert diff_mm < 0.2, f"NexArm FK 与 RM65 方向/比例不一致: {diff_mm} mm"

    print("== 2. RM65 竖直零位 [0,0,0,0,0,0] 直接启动 + pose 6-DOF 空间映射逐轴不乱扭校验 ==")
    fence = WorkspaceFence()
    mapper = CartesianTeleopMapper(pos_scale=2.0, base_yaw_deg=0.0, mode="pose", fence=fence)
    mapper.set_anchor(p_m0, r_m0, p_s0)

    # 验证竖直零位本身不被安全围栏挤压
    p0_clamped, notes0 = fence.clamp(np.array(p_s0[:3]))
    assert not notes0 and float(np.linalg.norm(p0_clamped - np.array(p_s0[:3]))) < 1e-9, f"竖直零位不应触发围栏: {notes0}"

    for case_name, q_target_5, expect_clean_axes in [
        ("竖直仅动 J2: 0->30°", [0, 30, 0, 0, 0], [0, 2, 3, 4, 5]),
        ("竖直仅动 J3: 0->25°", [0, 0, 25, 0, 0], [0, 1, 3, 4, 5]),
        ("竖直仅动 J5: 0->25°", [0, 0, 0, 0, 25], [0, 1, 2, 3, 5]),
        ("竖直 5 轴联动", [25, 35, 30, 20, -15], []),
    ]:
        leader_sm = LeaderAngleSmoother([0, 0, 0, 0, 0], max_speed_deg_s=35.0, max_accel_deg_s2=70.0)
        joint_sm = SecondOrderJointSmoother([0, 0, 0, 0, 0, 0], max_speed_deg_s=30.0, max_accel_deg_s2=45.0)
        seed_q = [0.0] * 6
        max_spurious = 0.0
        for _ in range(300):
            qm_step = leader_sm.step(q_target_5, dt=0.01, input_period_s=0.5)
            pm_step, rm_step = fk.fk_from_logical_deg(qm_step)
            tp, _, _ = mapper.map_target_pose(pm_step, rm_step)
            ok, q_sol, reason = solver.ik(seed_q, tp, hint_joints_deg=qm_step)
            assert ok and q_sol is not None, f"{case_name} 竖直起步 IK 失败: {reason}"
            seed_q = q_sol
            cmd = joint_sm.step(q_sol, dt=0.01, input_period_s=0.02)
            for ax in expect_clean_axes:
                max_spurious = max(max_spurious, abs(cmd[ax]))

        final_pose = solver.fk(joint_sm.pos)
        pm_end, rm_end = fk.fk_from_logical_deg(q_target_5)
        tp_end, _, _ = mapper.map_target_pose(pm_end, rm_end)
        pos_err_mm = math.dist(final_pose[:3], tp_end[:3]) * 1000.0
        print(
            f"  {case_name:20s} -> 6轴={[round(v, 2) for v in joint_sm.pos]} "
            f"| 末端误差={pos_err_mm:.3f} mm | 非目标轴最大波动={max_spurious:.3f}°"
        )
        assert pos_err_mm < 0.5, f"{case_name} 末端误差过大: {pos_err_mm} mm"
        if expect_clean_axes:
            assert max_spurious < 0.15, f"{case_name} 其他轴出现乱扭: {max_spurious}°"

    print("== 3. 桌面虚拟墙 + 防甩臂跳变拦截 + 静音加速度上限校验 ==")
    p_low, notes_low = fence.clamp(np.array([-0.30, 0.0, 0.05]))
    assert abs(p_low[2] - 0.15) < 1e-9 and notes_low, "桌面虚拟墙未生效"
    ok_jump, _, reason_jump = solver.ik([35.0, 25.0, 65.0, 0.0, 90.0, 0.0], solver.fk([0.0, 25.0, 65.0, 0.0, 90.0, 0.0]), max_jump_override=20.0)
    assert not ok_jump and "跳变" in reason_jump, f"防甩臂拦截未生效: {reason_jump}"
    print(f"  桌面墙(Z=50mm->150mm) OK | 防甩臂拦截 OK ({reason_jump})")

    print("== 4. 启动防误触发 / 刹停中禁止解锁 / 腕心模式校验 ==")
    mon2 = AccelMonitor5Axis(enabled=True)
    mon2.update([0, 0, 0, 0, 0], 0.0)
    act2, ev2, _ = mon2.update([0, 40, 0, 0, 0], 0.5)
    assert act2 and ev2 is None, "启动第二帧不应误触发锁死"
    mon3 = AccelMonitor5Axis(enabled=True)
    mon3.update([0, 0, 0, 0, 0], 0.0)
    mon3.update([0, 0, 0, 0, 0], 0.5)
    mon3.update([0, 50, 0, 0, 0], 1.0)
    for t3 in (1.5, 2.0, 2.5):
        act3, ev3, _ = mon3.update([0, 50, 0, 0, 0], t3, allow_recover=False)
        assert (not act3) and ev3 is None, "刹停未完成时不得解锁"
    act3, ev3, _ = mon3.update([0, 50, 0, 0, 0], 3.0, allow_recover=True)
    assert act3 and ev3 == "RECOVER", "刹停完成后应允许解锁"
    mon3.relock()
    assert mon3.locked, "relock 后必须重新锁死"
    w_a, _ = fk.fk_from_logical_deg([10, 30, 20, 0, 0], include_tip=False)
    w_b, _ = fk.fk_from_logical_deg([10, 30, 20, 60, -45], include_tip=False)
    assert float(np.linalg.norm(w_a - w_b)) < 1e-9, "腕心不应随 J4/J5 移动"
    # 校验绝对初始角计算（免疫 J1 多圈偏移 + 软限位夹紧）
    cfg_abs = NexArmLinkConfig(
        joint_dirs=(1, -1, 1, 1, 1),
        zero_offsets_deg=(310.0, 173.5, 265.3, 219.3, 271.0),
    )
    q_abs_test, notes_abs = compute_abs_logical_deg([60.0, 218.5, 353.3, 199.3, 287.0], cfg_abs)
    assert abs(q_abs_test[0] - 110.0) < 0.1, f"J1 多圈归化异常: {q_abs_test[0]}"
    assert abs(q_abs_test[1] - (-45.0)) < 0.1, f"J2 方向/偏移异常: {q_abs_test[1]}"
    assert not notes_abs, f"正常范围不应触发软限位: {notes_abs}"
    # 校验单轴超软限位不连坐锁死 + 掰回正常区间自动恢复
    q_over, lim_notes = clamp_logical_soft_limits([190.0, 30.0, 20.0, 0.0, 0.0])
    assert abs(q_over[0] - 174.5) < 1e-6 and abs(q_over[1] - 30.0) < 1e-6 and lim_notes, "单轴超限应仅夹紧 J1 不锁死其余轴"
    q_back, back_notes = clamp_logical_soft_limits([150.0, 30.0, 20.0, 0.0, 0.0])
    assert abs(q_back[0] - 150.0) < 1e-6 and not back_notes, "掰回正常区间后应立刻解除软限位夹紧"
    assert not _is_same_blocked_target(([0.0, 0.0, 0.85], [174.5, 0, 0, 0, 0]), [0.0, 0.0, 0.85, 0, 0, 0], [170.0, 0, 0, 0, 0]), "主臂角度掰回时必须立即解除 blocked_target"
    print("  第二帧不误触发 / 刹停中不解锁 / relock / 腕心无平移 / 初始绝对角 / 软限位掰回自恢复 -> OK")

    print("\n[阶段二自检全部通过] 竖直零位直接启动、6-DOF 姿态同步、单轴不乱扭与双重柔和保护全部就绪！")


# ---------------------------------------------------------------------------
# 功能 2：只连 NexArm 校验 3D 坐标系方向（--check-fk，不动 RM65）
# ---------------------------------------------------------------------------
def run_check_fk(port: str, baud: int, link_cfg: NexArmLinkConfig, base_yaw_deg: float, track_point: str = "tip"):
    fk = NexArmFK(link_cfg)
    reader = NexArmReader(port, baud)
    reader.start()
    unwrapper = AngleUnwrapper(5, deadband_deg=0.20)
    try:
        print(f"[FK 校验] 正在读取 NexArm ({port}) 首帧作为竖直参考零点（不动 RM65）...")
        raw = reader.wait_first(5.0)
        if not raw:
            print("[失败] 5 秒内未读到 NexArm 数据。")
            return
        cont0 = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
        ref_logical = [0.0, 0.0, 0.0, 0.0, 0.0]
        p0, r0 = fk.fk_track_from_raw_deg(cont0, track_point, cont0, ref_logical)
        mapper = CartesianTeleopMapper(pos_scale=2.0, base_yaw_deg=base_yaw_deg, mode="pose")
        mapper.set_anchor(p0, r0, [0.0, 0.0, 0.8505, 0.0, 0.0, math.pi])

        print(f"[就绪] 初始已按竖直零位对齐 | track={track_point} | base_yaw={base_yaw_deg}°")
        print("请轻轻移动 NexArm，核对下方与 RM65 一致的 3D 相对位移与逻辑角（按 Ctrl+C 退出）：\n")
        last_cnt = -1
        while True:
            raw, ts, cnt, _ = reader.get_latest()
            if raw and cnt != last_cnt:
                last_cnt = cnt
                cont = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
                q_log = fk.raw_to_logical_deg(cont, cont0, ref_logical)
                p_m, r_m = fk.fk_from_logical_deg(q_log, include_tip=(track_point == "tip"))
                _, dp, _ = mapper.map_target_pose(p_m, r_m)
                print(
                    f"[帧#{cnt:4d}] RM65方向 ΔXYZ(mm):({dp[0]*1000:+6.1f},{dp[1]*1000:+6.1f},{dp[2]*1000:+6.1f}) "
                    f"| 主臂逻辑角(°):{[round(v, 1) for v in q_log]}"
                )
            time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n[停止] FK 方向校验已退出。")
    finally:
        reader.stop()


# ---------------------------------------------------------------------------
# 功能 3 & 4：阶段二安全干跑（--dry-run）与真机双重柔和联动（--live）
# ---------------------------------------------------------------------------
def run_cartesian_teleop(args, link_cfg: NexArmLinkConfig):
    fk = NexArmFK(link_cfg)
    solver = RM65AlgoSolver(max_joint_jump_deg=args.max_ik_jump)
    fence = WorkspaceFence(
        z_min=args.z_min,
        z_max=args.z_max,
        r_min_xy=args.r_min,
        r_max_3d=args.r_max,
    )
    mapper = CartesianTeleopMapper(
        pos_scale=args.pos_scale,
        base_yaw_deg=args.base_yaw,
        mode=args.ik_mode,
        fence=fence,
    )
    # pose 模式默认跟踪末端点以实现 6-DOF 同构；pos 模式默认跟踪腕心以防手腕平移
    track_point = args.track_point or ("tip" if args.ik_mode == "pose" else "wrist")

    rm = RM65Client(args.ip)
    rm.connect()
    arm_deg, _, err = rm.get_state()
    if err not in (0, [0], None):
        print(f"[错误] RM65 存在故障码 {err}，请先清除故障。")
        rm.close()
        sys.exit(1)

    init_slave_pose = solver.fk(arm_deg)
    print(f"[连接] RM65 ({args.ip}:8080) 已连接 | 当前角度: {[round(v, 1) for v in arm_deg]}")
    print(
        f"[基准] RM65 当前末端 (mm): ({init_slave_pose[0]*1000:.1f}, {init_slave_pose[1]*1000:.1f}, "
        f"{init_slave_pose[2]*1000:.1f}) | 姿态 rpy(rad): {[round(v, 3) for v in init_slave_pose[3:6]]}"
    )

    reader = NexArmReader(args.port, args.baud)
    reader.start()
    unwrapper = AngleUnwrapper(5, deadband_deg=0.20)
    recover_acc = [2.0] * 5 if args.strict_zero else list(DEFAULT_RECOVER_ACC_LIMITS)
    monitor = AccelMonitor5Axis(
        trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
        recover_acc_limits=recover_acc,
        enabled=(not args.no_accel_guard),
    )

    try:
        print(f"[等待] 正在读取 NexArm ({args.port}) 首帧建立 6-DOF 空间锚点 ...")
        raw = reader.wait_first(5.0)
        if not raw:
            print("[失败] 5 秒内未收到 NexArm 数据。")
            return

        cont0 = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
        # 启动瞬间将主臂逻辑角对齐到 RM65 当前真实角度（默认竖直零位 [0,0,0,0,0] 即直接对齐）
        ref_raw = list(cont0)
        ref_logical = list(arm_deg[:5])
        q_log0 = fk.raw_to_logical_deg(cont0, ref_raw, ref_logical)
        p_m0, r_m0 = fk.fk_from_logical_deg(q_log0, include_tip=(track_point == "tip"))
        mapper.set_anchor(p_m0, r_m0, init_slave_pose)

        if not args.live:
            dur_txt = f"运行 {args.seconds:.1f} 秒" if args.seconds > 0 else "按 Ctrl+C 退出"
            print(
                f"\n=== [阶段二安全干跑 --dry-run] 模式={args.ik_mode} | track={track_point} "
                f"| scale={args.pos_scale} | 100Hz 真实仿真 ({dur_txt}) ==="
            )
            print(
                f"桌面墙 Z>={args.z_min*1000:.0f}mm | 顶墙 Z<={args.z_max*1000:.0f}mm "
                f"| 球壳 R<={args.r_max*1000:.0f}mm | 最大IK跳变<={args.max_ik_jump:.0f}°"
            )
            seed_q = list(arm_deg)
            leader_sm = LeaderAngleSmoother(q_log0, max_speed_deg_s=args.max_speed * 1.5, max_accel_deg_s2=args.max_accel * 1.8)
            cart_sm = CartesianSecondOrderSmoother(init_slave_pose[:3], args.max_lin_vel, args.max_lin_acc)
            q_log_target = list(q_log0)
            target_pose = list(init_slave_pose)
            last_valid_pos = np.array(init_slave_pose[:3], dtype=float)
            last_valid_q_log = list(q_log0)
            blocked_target = None
            is_act = True
            last_cnt = -1
            cnt = 0
            period_s = 0.5
            dp_s = np.zeros(3)
            fence_notes: List[str] = []
            ik_note = "OK"
            last_print = 0.0
            last_block_print = 0.0
            ok_cnt, fail_cnt = 0, 0
            run_t0 = time.monotonic()

            with windows_high_res_timer():
                prev_t = time.perf_counter()
                while args.seconds <= 0 or (time.monotonic() - run_t0) < args.seconds:
                    now_t = time.perf_counter()
                    real_dt = now_t - prev_t
                    prev_t = now_t

                    raw, ts, cnt, period_s = reader.get_latest()
                    if raw and cnt != last_cnt:
                        last_cnt = cnt
                        cont = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
                        act_new, event, info = monitor.update(cont, ts)
                        q_log_raw = fk.raw_to_logical_deg(cont, ref_raw, ref_logical)
                        q_log, lim_notes = clamp_logical_soft_limits(q_log_raw) if args.ik_mode == "pose" else (q_log_raw, [])
                        p_m, r_m = fk.fk_from_logical_deg(q_log, include_tip=(track_point == "tip"))
                        new_target_pose, dp_s, fence_notes = mapper.map_target_pose(p_m, r_m)
                        if lim_notes:
                            fence_notes = list(fence_notes) + lim_notes

                        if event == "TRIP":
                            print(f"\n>>> [!!! 触发加速度锁死 !!!] J{info['trip_axis']} |a|={info['trip_acc']:.1f}°/s² 超限 -> 柔和刹停")
                        elif event == "RECOVER":
                            dist_mm = math.dist(last_valid_pos, new_target_pose[:3]) * 1000.0
                            if args.max_sync_mm > 0 and dist_mm > args.max_sync_mm:
                                monitor.relock()
                                act_new = False
                                if time.monotonic() - last_block_print >= 1.0:
                                    last_block_print = time.monotonic()
                                    print(f">>> [同步被拒] 主臂目标距 RM65 当前末端 {dist_mm:.0f} mm > 上限 {args.max_sync_mm:.0f} mm，请把主臂移回后停稳...")
                            else:
                                cart_sm.reset(last_valid_pos)
                                leader_sm.reset(last_valid_q_log)
                                blocked_target = None
                                print(f"\n>>> [=== 满足解锁条件 -> 同步 6-DOF 位置 ===] 将 NexArm 当前位置同步给 RM65（距离差 {dist_mm:.1f} mm）")
                        is_act = act_new
                        if is_act:
                            q_log_target = list(q_log)
                            target_pose = list(new_target_pose)

                    if is_act:
                        ik_blocked = _is_same_blocked_target(blocked_target, target_pose, q_log_target)
                        if not ik_blocked:
                            blocked_target = None
                            if args.ik_mode == "pose":
                                qm_mid = leader_sm.step(q_log_target, dt=real_dt, input_period_s=period_s)
                                pm_mid, rm_mid = fk.fk_from_logical_deg(qm_mid, include_tip=True)
                                mid_pose, _, fence_notes = mapper.map_target_pose(pm_mid, rm_mid)
                                ok, q_sol, reason = solver.ik(seed_q, mid_pose, hint_joints_deg=qm_mid)
                            else:
                                qm_mid = q_log_target
                                p_mid = cart_sm.step(target_pose[:3], dt=real_dt, input_period_s=period_s)
                                mid_pose = [float(p_mid[0]), float(p_mid[1]), float(p_mid[2]), target_pose[3], target_pose[4], target_pose[5]]
                                ok, q_sol, reason = solver.ik(seed_q, mid_pose)

                            if ok and q_sol is not None:
                                ok_cnt += 1
                                seed_q = q_sol
                                last_valid_pos = np.array(mid_pose[:3], dtype=float)
                                last_valid_q_log = list(qm_mid)
                                ik_note = "OK"
                            else:
                                fail_cnt += 1
                                cart_sm.reset(last_valid_pos)
                                leader_sm.reset(last_valid_q_log)
                                blocked_target = (list(target_pose[:3]), list(q_log_target))
                                ik_note = reason

                    now = time.monotonic()
                    if now - last_print >= 0.35:
                        last_print = now
                        f_txt = " | 围栏:" + ",".join(fence_notes) if fence_notes else ""
                        ik_txt = "IK=OK" if ik_note == "OK" else f"IK停在边界({ik_note})"
                        lag_mm = math.dist(last_valid_pos, target_pose[:3]) * 1000.0
                        print(
                            f"[帧#{cnt:4d} | {'放行' if is_act else '锁死'} | {ik_txt}] "
                            f"ΔXYZ(mm):({dp_s[0]*1000:+5.1f},{dp_s[1]*1000:+5.1f},{dp_s[2]*1000:+5.1f}) "
                            f"| 距目标:{lag_mm:5.1f}mm | 解算6轴(°):{[round(v, 1) for v in seed_q]}{f_txt}"
                        )
                    time.sleep(0.01)
            print(f"\n[干跑汇总] IK 微步成功 {ok_cnt} 次，边界拦截 {fail_cnt} 次。")
            return

        # -------------------- 真机联动模式 (--live) --------------------
        init_sync_enabled = not args.no_init_sync
        preview_q_abs, preview_clamped = compute_abs_logical_deg(cont0, link_cfg)
        preview_target_6 = list(preview_q_abs) + [arm_deg[5]]

        print("\n" + "!" * 74)
        print(f"  即将进入 [阶段二 6-DOF 空间遥操作 --live]（模式: {args.ik_mode} | 官方 SDK Algo IK）")
        if init_sync_enabled:
            print(f"  - 启动初始对齐 : 已开启（按下 yes 回车后，RM65 将先柔和同步到此刻 NexArm 姿态）")
            print(f"                   当前预估目标 6 轴(°): {[round(v, 1) for v in preview_target_6]}")
            if preview_clamped:
                print(f"                   [软限位保护] {', '.join(preview_clamped)}")
        else:
            print(f"  - 启动初始对齐 : 已关闭（原地相对锚点，RM65 当前位姿 {[round(v,1) for v in arm_deg]}）")
        print(f"  - 3D 缩放对齐  : {args.pos_scale:.2f}x | 基座旋转对齐: {args.base_yaw:+.1f}° | 跟踪点: {track_point}")
        print(f"  - 关节柔和限幅 : 最大角速度 {args.max_speed:.1f} °/s | 最大角加速度 {args.max_accel:.1f} °/s² (J2/J3 柔化 65%/60%)")
        sync_txt = "不限距离，停稳后直接柔和追齐" if args.max_sync_mm <= 0 else f"<= {args.max_sync_mm:.0f} mm"
        print(f"  - 解锁同步策略 : {sync_txt}")
        print(f"  - 安全围栏     : 桌面墙 Z >= {args.z_min*1000:.0f} mm | 顶墙 <= {args.z_max*1000:.0f} mm | 球壳 <= {args.r_max*1000:.0f} mm | IK跳变 <= {args.max_ik_jump:.0f}°")
        print("  - 随时急停     : 直接拍【空格 / ESC / q / Ctrl+C】毫秒级停机！")
        print("!" * 74)
        confirm = input("确认机械臂周围已净空并启动真机联动？请输入 yes 回车: ").strip()
        if confirm.upper() != "YES":
            print("已取消真机联动。")
            return

        # 按下 yes 回车瞬间刷新双臂最新状态，并重置加速度监控初值防止误触发
        arm_deg, _, _ = rm.get_state()
        init_slave_pose = solver.fk(arm_deg)
        raw_now, ts_now, cnt_now, _ = reader.get_latest()
        raw_now = raw_now or raw
        ts_now = ts_now if ts_now else time.monotonic()
        unwrapper = AngleUnwrapper(5, deadband_deg=0.20)
        cont_now = unwrapper.update([raw_now[i] * PULSE_TO_DEG for i in range(5)])
        monitor = AccelMonitor5Axis(
            trip_limits=ACCEL_TRIP_LIMITS_DEG_S2,
            recover_acc_limits=recover_acc,
            enabled=(not args.no_accel_guard),
        )
        monitor.update(cont_now, ts_now)

        if init_sync_enabled:
            q_log0, init_clamped = compute_abs_logical_deg(cont_now, link_cfg)
            ref_raw = list(cont_now)
            ref_logical = list(q_log0)
            init_target_joints = list(q_log0) + [arm_deg[5]]
            init_target_pose = solver.fk(init_target_joints)
            p_m0, r_m0 = fk.fk_from_logical_deg(q_log0, include_tip=(track_point == "tip"))
            # 空间锚点绑定到目标姿态，使到达初始姿态后 6-DOF 空间映射 100% 精准衔接
            mapper.set_anchor(p_m0, r_m0, init_target_pose)
            target_pose, _, init_fence_notes = mapper.map_target_pose(p_m0, r_m0)
            init_dist_mm = math.dist(init_slave_pose[:3], target_pose[:3]) * 1000.0
            init_max_deg = max(abs(init_target_joints[i] - arm_deg[i]) for i in range(6))
            if init_clamped:
                print(f"[初始同步软限位] 已夹紧: {', '.join(init_clamped)}")
            if init_fence_notes:
                print(f"[初始同步安全围栏] 目标已按围栏保护: {', '.join(init_fence_notes)}")
            start_syncing = (init_dist_mm > 3.0) or (init_max_deg > 1.0)
            if start_syncing:
                print(
                    f"[初始同步] 已捕获此刻 NexArm 位置作为初始目标 -> 6轴(°): {[round(v, 1) for v in init_target_joints]} "
                    f"(距 RM65 当前末端 {init_dist_mm:.1f} mm，正按限速柔和对齐，随时可拍空格急停)..."
                )
            else:
                print(f"[初始同步] RM65 已与此刻 NexArm 位置对齐（差值 {init_dist_mm:.1f} mm），直接进入跟随！")
        else:
            ref_raw = list(cont_now)
            ref_logical = list(arm_deg[:5])
            q_log0 = fk.raw_to_logical_deg(cont_now, ref_raw, ref_logical)
            p_m0, r_m0 = fk.fk_from_logical_deg(q_log0, include_tip=(track_point == "tip"))
            mapper.set_anchor(p_m0, r_m0, init_slave_pose)
            target_pose = list(init_slave_pose)
            start_syncing = False

        # 平滑器起点始终从 RM65 当前真实位置起步，保证 0 跳变丝滑过渡到目标位置
        leader_sm = LeaderAngleSmoother(
            list(arm_deg[:5]),
            max_speed_deg_s=max(args.max_speed * 1.5, 30.0),
            max_accel_deg_s2=max(args.max_accel * 1.8, 55.0),
        )
        cart_sm = CartesianSecondOrderSmoother(
            init_slave_pose[:3],
            max_lin_vel=args.max_lin_vel,
            max_lin_acc=args.max_lin_acc,
        )
        joint_sm = SecondOrderJointSmoother(
            arm_deg,
            max_speed_deg_s=args.max_speed,
            max_accel_deg_s2=args.max_accel,
        )

        dt_nom = 1.0 / args.ctrl_hz
        q_log_target = list(q_log0)
        q_target = list(arm_deg)
        last_valid_pos = np.array(init_slave_pose[:3], dtype=float)
        last_valid_q_log = list(arm_deg[:5])
        motion_state = "SYNCING" if start_syncing else "ACTIVE"  # ACTIVE / BRAKING / LOCKED_HOLD / SYNCING
        last_cnt = cnt_now
        last_info = {"worst_axis": 1, "worst_ratio": 0.0, "trip_axis": None}
        last_fence_notes: List[str] = []
        last_ik_note = "OK"
        blocked_target = None
        last_block_print = 0.0

        print(f"[运行中] {args.ctrl_hz:.0f}Hz 双重柔和 6-DOF 空间映射已启动（拍空格急停）...")
        with windows_high_res_timer():
            prev_perf = time.perf_counter()
            next_perf = prev_perf + dt_nom
            last_print = prev_perf

            while True:
                if msvcrt is not None and msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in (" ", "\x1b", "q", "Q"):
                        rm.emergency_stop()
                        print("\n[急停] 检测到按键，已立即向 RM65 发送 set_arm_stop 停止！")
                        break

                now_perf = time.perf_counter()
                real_dt = now_perf - prev_perf
                prev_perf = now_perf

                raw, ts, cnt, period_s = reader.get_latest()
                if raw and cnt != last_cnt and (time.monotonic() - ts) < 1.5:
                    last_cnt = cnt
                    cont = unwrapper.update([raw[i] * PULSE_TO_DEG for i in range(5)])
                    is_act, event, info = monitor.update(cont, ts, allow_recover=(motion_state == "LOCKED_HOLD"))
                    last_info = info
                    q_log_raw = fk.raw_to_logical_deg(cont, ref_raw, ref_logical)
                    q_log, lim_notes = clamp_logical_soft_limits(q_log_raw) if args.ik_mode == "pose" else (q_log_raw, [])
                    p_m, r_m = fk.fk_from_logical_deg(q_log, include_tip=(track_point == "tip"))
                    new_target_pose, _, fence_notes = mapper.map_target_pose(p_m, r_m)
                    last_fence_notes = list(fence_notes) + lim_notes

                    if event == "TRIP":
                        motion_state = "BRAKING"
                        joint_sm.begin_soft_stop(brake_frames=args.brake_frames)
                        print(
                            f"\n>>> [!!! 加速度突变 -> 柔和刹停 BRAKING !!!] "
                            f"J{info['trip_axis']} |a|={info['trip_acc']:.1f}°/s² 超限！正在多帧平滑减速..."
                        )
                    elif event == "RECOVER":
                        rm.poll_nonblocking_msg()
                        arm_now, _, _ = rm.get_state()
                        cur_pose = solver.fk(arm_now)
                        dist_mm = math.dist(cur_pose[:3], new_target_pose[:3]) * 1000.0
                        if args.max_sync_mm > 0 and dist_mm > args.max_sync_mm:
                            monitor.relock()
                            if time.monotonic() - last_block_print >= 1.0:
                                last_block_print = time.monotonic()
                                print(
                                    f">>> [同步被拒，继续锁死] 主臂目标距 RM65 当前末端 {dist_mm:.0f} mm > 上限 "
                                    f"{args.max_sync_mm:.0f} mm，请把主臂移回锁死时的位置附近后停稳..."
                                )
                        else:
                            arm_deg = arm_now
                            joint_sm.pos = list(arm_deg)
                            joint_sm.vel = [0.0] * 6
                            q_target = list(arm_deg)
                            cart_sm.reset(cur_pose[:3])
                            # 将主臂平滑器起点重锚到 RM65 当前真实角度，确保同步追齐从原地丝滑起步
                            leader_sm.reset(arm_deg[:5])
                            last_valid_pos = np.array(cur_pose[:3], dtype=float)
                            last_valid_q_log = list(arm_deg[:5])
                            blocked_target = None
                            q_log_target = list(q_log)
                            target_pose = list(new_target_pose)
                            prev_perf = time.perf_counter()
                            next_perf = prev_perf + dt_nom
                            if dist_mm > 3.0:
                                motion_state = "SYNCING"
                                print(
                                    f"\n>>> [=== 满足解锁条件 -> 解锁前 6-DOF 位置同步 SYNCING ===] "
                                    f"已将 NexArm 当前位置同步给 RM65（距离差 {dist_mm:.1f} mm），正柔和追齐..."
                                )
                            else:
                                motion_state = "ACTIVE"
                                print("\n>>> [=== 加速度回落 -> 6-DOF 位置已对齐，恢复跟随 ACTIVE ===]")
                    elif is_act and motion_state in ("ACTIVE", "SYNCING"):
                        q_log_target = list(q_log)
                        target_pose = list(new_target_pose)

                if motion_state in ("ACTIVE", "SYNCING"):
                    ik_blocked = _is_same_blocked_target(blocked_target, target_pose, q_log_target)
                    if not ik_blocked:
                        blocked_target = None
                        if args.ik_mode == "pose":
                            # 第 1 层柔和：100Hz 连续主臂弧线轨迹 -> NexArm FK -> 6-DOF 空间映射
                            qm_mid = leader_sm.step(q_log_target, dt=real_dt, input_period_s=period_s)
                            pm_mid, rm_mid = fk.fk_from_logical_deg(qm_mid, include_tip=True)
                            mid_pose, _, fence_notes_step = mapper.map_target_pose(pm_mid, rm_mid)
                            if fence_notes_step:
                                last_fence_notes = fence_notes_step
                            ok, q_sol, reason = solver.ik(q_target, mid_pose, hint_joints_deg=qm_mid)
                        else:
                            qm_mid = q_log_target
                            p_mid = cart_sm.step(target_pose[:3], dt=real_dt, input_period_s=period_s)
                            mid_pose = [
                                float(p_mid[0]),
                                float(p_mid[1]),
                                float(p_mid[2]),
                                target_pose[3],
                                target_pose[4],
                                target_pose[5],
                            ]
                            ok, q_sol, reason = solver.ik(q_target, mid_pose)

                        if ok and q_sol is not None:
                            q_target = q_sol
                            last_valid_pos = np.array(mid_pose[:3], dtype=float)
                            last_valid_q_log = list(qm_mid)
                            last_ik_note = "OK"
                        else:
                            cart_sm.reset(last_valid_pos)
                            leader_sm.reset(last_valid_q_log)
                            blocked_target = (list(target_pose[:3]), list(q_log_target))
                            last_ik_note = reason

                    # 第 2 层柔和：关节空间二阶静音限幅（守住 J2/J3 减速度红线）
                    cmd_deg = joint_sm.step(q_target, dt=real_dt, input_period_s=0.02)
                    rm.movej_canfd(
                        cmd_deg,
                        follow=(not args.low_follow),
                        trajectory_mode=2,
                        radio=args.radio,
                    )

                    if motion_state == "SYNCING":
                        rem_mm = math.dist(last_valid_pos, target_pose[:3]) * 1000.0
                        rem_deg = max(abs(q_target[i] - cmd_deg[i]) for i in range(6))
                        if rem_mm <= 3.0 and rem_deg <= 0.6:
                            motion_state = "ACTIVE"
                            print(">>> [=== 6-DOF 位置同步完成 -> 恢复正常跟随 ACTIVE ===] RM65 已与 NexArm 对齐！")
                        elif blocked_target is not None and rem_deg <= 0.6:
                            motion_state = "ACTIVE"
                            print(f">>> [=== 同步目标超出可达范围，已停在最近可达点 -> 恢复跟随 ACTIVE ===] ({last_ik_note})")

                elif motion_state == "BRAKING":
                    cmd_deg, stopped = joint_sm.step_soft_stop(dt=real_dt)
                    rm.movej_canfd(
                        cmd_deg,
                        follow=(not args.low_follow),
                        trajectory_mode=2,
                        radio=args.radio,
                    )
                    if stopped:
                        motion_state = "LOCKED_HOLD"
                        print(">>> [柔和刹停完成 -> 静默锁死 LOCKED_HOLD] RM65 已平稳停住，等待加速度降至 1/6 以下...")
                else:
                    cmd_deg = list(joint_sm.pos)

                fb = rm.poll_nonblocking_msg()
                if fb:
                    print(f"[RM65 反馈] {fb}")

                if now_perf - last_print >= 0.5:
                    last_print = now_perf
                    cur_xyz = solver.fk(cmd_deg)[:3]
                    f_txt = " | 围栏:" + ",".join(last_fence_notes) if last_fence_notes else ""
                    ik_txt = "" if last_ik_note == "OK" else f" | IK:{last_ik_note}"
                    if motion_state == "ACTIVE":
                        pct = last_info["worst_ratio"] * 100.0
                        print(
                            f"[LIVE 6-DOF跟随 帧#{cnt:4d} | J{last_info['worst_axis']} {pct:3.0f}%] "
                            f"末端(mm):({cur_xyz[0]*1000:6.1f},{cur_xyz[1]*1000:6.1f},{cur_xyz[2]*1000:6.1f}) "
                            f"| 6轴(°):{[round(v, 1) for v in cmd_deg]}{f_txt}{ik_txt}"
                        )
                    elif motion_state == "SYNCING":
                        rem_mm = math.dist(cur_xyz, target_pose[:3]) * 1000.0
                        print(
                            f"[LIVE 解锁同步 帧#{cnt:4d} | 剩余:{rem_mm:5.1f}mm] "
                            f"当前({cur_xyz[0]*1000:6.1f},{cur_xyz[1]*1000:6.1f},{cur_xyz[2]*1000:6.1f}) -> "
                            f"目标({target_pose[0]*1000:6.1f},{target_pose[1]*1000:6.1f},{target_pose[2]*1000:6.1f})"
                        )
                    elif motion_state == "BRAKING":
                        print(f"[LIVE 柔和刹停 帧#{cnt:4d}] 6轴(°):{[round(v, 1) for v in cmd_deg]} (平滑减速中...)")
                    else:
                        print(f"[LIVE 锁死等归零 帧#{cnt:4d}] 保持6轴(°):{[round(v, 1) for v in cmd_deg]}")

                precise_sleep_until(next_perf)
                next_perf += dt_nom
                if time.perf_counter() - next_perf > 0.05:
                    next_perf = time.perf_counter() + dt_nom

    except KeyboardInterrupt:
        if args.live:
            rm.emergency_stop()
            print("\n[急停] 收到 Ctrl+C，已立即向 RM65 发送 set_arm_stop 停止！")
        else:
            print("\n[停止] 收到 Ctrl+C，已安全退出。")
    except Exception as e:
        if args.live:
            rm.emergency_stop()
        raise e
    finally:
        reader.stop()
        rm.close()


def main():
    ap = argparse.ArgumentParser(description="NexArm -> RM65 阶段二：6-DOF 空间映射与官方 SDK 端点解算 (支持竖直零位启动)")
    ap.add_argument("--port", default="COM4", help="NexArm 串口，默认 COM4")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    ap.add_argument("--ip", default="192.168.31.18", help="RM65 IP，默认 192.168.31.18")
    ap.add_argument("--calib", default=DEFAULT_CALIB_PATH, help="阶段一标定文件（自动继承关节方向）")
    ap.add_argument("--link-config", default=DEFAULT_LINK_CONFIG_PATH, help="NexArm 连杆尺寸配置文件 JSON")
    ap.add_argument("--save-link-config", action="store_true", help="生成/保存默认 0.425m 级 NexArm 连杆配置文件并退出")
    ap.add_argument("--selftest", action="store_true", help="运行阶段二全链路与竖直零位启动自检")
    ap.add_argument("--check-fk", action="store_true", help="仅连 NexArm 校验与 RM65 一致的 3D 位移方向（不动 RM65）")
    ap.add_argument("--dry-run", action="store_true", help="安全干跑模式（默认，只解算不下发）")
    ap.add_argument("--live", action="store_true", help="真机双重柔和 6-DOF 空间联动模式")
    ap.add_argument("--seconds", type=float, default=0.0, help="dry-run 运行秒数，0 为一直运行")

    # 6-DOF 空间映射与安全围栏参数（默认方案 A: pose + 竖直零位兼容）
    ap.add_argument("--ik-mode", choices=["pose", "pos"], default="pose", help="映射模式：pose(默认，6-DOF 位置+全姿态同步) / pos(仅位置+锁定姿态)")
    ap.add_argument("--pos-scale", type=float, default=2.0, help="主臂到从臂 3D 位置缩放倍率（0.425m -> 0.85m 默认 2.0）")
    ap.add_argument("--base-yaw", type=float, default=0.0, help="NexArm 与 RM65 底座水平安装夹角补偿（度），默认 0")
    ap.add_argument("--track-point", choices=["tip", "wrist"], default="", help="跟踪点：pose 模式默认 tip，pos 模式默认 wrist")
    ap.add_argument("--z-min", type=float, default=0.15, help="桌面虚拟墙最低高度 (m)，默认 0.15")
    ap.add_argument("--z-max", type=float, default=0.852, help="顶部虚拟墙最高高度 (m)，默认 0.852（兼容竖直零位 0.8505m）")
    ap.add_argument("--r-min", type=float, default=0.10, help="低空防自撞底座最小水平半径 (m)，默认 0.10")
    ap.add_argument("--r-max", type=float, default=0.612, help="肩部可达球壳最大半径 (m)，默认 0.612（兼容竖直伸直 0.610m）")
    ap.add_argument("--max-sync-mm", type=float, default=0.0, help="解锁前 3D 同步最大允许距离 (mm)，默认 0（不限制，停稳即柔和追齐）")
    ap.add_argument("--no-init-sync", action="store_true", help="关闭按下 yes 时将 NexArm 当前姿态同步给 RM65（改为原地相对锚点启动）")
    ap.add_argument("--max-ik-jump", type=float, default=35.0, help="单拍 IK 最大允许关节跳变 (°)，默认 35")

    # 双重柔和滤波与控制参数
    ap.add_argument("--ctrl-hz", type=float, default=100.0, help="透传控制频率 (Hz)，默认 100")
    ap.add_argument("--max-lin-vel", type=float, default=0.12, help="pos 模式笛卡尔最大线速度 (m/s)，默认 0.12")
    ap.add_argument("--max-lin-acc", type=float, default=0.35, help="pos 模式笛卡尔最大线加速度 (m/s²)，默认 0.35")
    ap.add_argument("--max-speed", type=float, default=20.0, help="关节空间最大角速度 (°/s)，默认 20")
    ap.add_argument("--max-accel", type=float, default=30.0, help="关节空间最大角加速度 (°/s²)，默认 30")
    ap.add_argument("--radio", type=int, default=600, help="RM65 控制器滤波系数 0~1000，默认 600")
    ap.add_argument("--low-follow", action="store_true", help="使用 RM65 低跟随模式 follow=False")
    ap.add_argument("--brake-frames", type=int, default=DEFAULT_BRAKE_FRAMES, help="加速度锁死柔和刹停最少帧数")
    ap.add_argument("--strict-zero", action="store_true", help="严格归零解锁判定")
    ap.add_argument("--no-accel-guard", action="store_true", help="临时关闭 5 轴加速度突变保护")

    args = ap.parse_args()
    link_cfg = NexArmLinkConfig.load(args.link_config, calib_path=args.calib)

    if args.save_link_config:
        link_cfg.save(args.link_config)
        print(f"[已保存] NexArm 0.425m 级连杆配置已写入: {os.path.abspath(args.link_config)}")
        return
    if args.selftest:
        run_selftest()
    elif args.check_fk:
        tp = args.track_point or ("tip" if args.ik_mode == "pose" else "wrist")
        run_check_fk(args.port, args.baud, link_cfg, args.base_yaw, tp)
    else:
        run_cartesian_teleop(args, link_cfg)


if __name__ == "__main__":
    main()
