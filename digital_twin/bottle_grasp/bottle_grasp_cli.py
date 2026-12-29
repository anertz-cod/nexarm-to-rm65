#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 左手 + 双 Astra Pro 竖直水瓶抓取命令行工具 (CLI)
--------------------------------------------------------------------------
默认强制运行在安全 SIM 模式，严禁未经 --confirm YES 连接真机 RM65 (192.168.31.18)。

示例：
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\bottle_grasp_cli.py --selftest
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\bottle_grasp_cli.py --sim --auto-grasp --force-preset half_bottle
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\bottle_grasp_cli.py --scan-cams
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\bottle_grasp_cli.py --real --confirm YES --readonly --thumb-prep
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

BOTTLE_GRASP_DIR = os.path.dirname(os.path.abspath(__file__))
if BOTTLE_GRASP_DIR not in sys.path:
    sys.path.insert(0, BOTTLE_GRASP_DIR)

from bottle_grasp_controller import (  # noqa: E402
    BOTTLE_WRAP_FORCE_PRESETS,
    BottleGraspController,
)


def _print_json(tag: str, payload: Dict[str, Any]) -> None:
    print(f"[{tag}] {json.dumps(payload, ensure_ascii=False)}")


def _wait_motion_done(ctrl: BottleGraspController, timeout_s: float = 35.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_stage = ""
    while time.monotonic() < deadline:
        st = ctrl.get_state()
        stage = str(st.get("task_stage", ""))
        if stage != last_stage:
            print(
                f"  -> stage={stage} | lift={st.get('bottle_lift_mm')}mm "
                f"| tilt={st.get('bottle_tilt_deg')}deg | force_cmd={st.get('hand_force_cmd_ma')}"
            )
            last_stage = stage
        if not st.get("motion_busy") and stage in ("DONE", "IDLE", "ESTOP"):
            return st
        time.sleep(0.15)
    return ctrl.get_state()


def run_selftest(ctrl: BottleGraspController) -> int:
    print("=== RM65 Bottle Grasp Controller SIM 自检开始 ===")
    st0 = ctrl.get_state()
    assert st0["mode"] == "SIM", f"预期默认 SIM 模式，实得 {st0['mode']}"
    print(f"  [1/5] 默认安全模式校验通过: mode={st0['mode']}, arm_deg={st0['arm_deg']}")

    res_thumb = ctrl.set_thumb_aux_max()
    assert res_thumb.get("ok"), f"set_thumb_aux_max 失败: {res_thumb}"
    st1 = ctrl.get_state()
    assert st1["thumb_aux_ready"], f"大拇指大关节未达标: {st1['hand_pos']}"
    print(
        f"  [2/5] 大拇指大关节最大位 (ch1=900) 通过: hand_pos={st1['hand_pos']}, "
        f"aperture={st1['aperture_pad_mm']}/{st1['aperture_tip_mm']} mm"
    )

    res_frc = ctrl.apply_bottle_wrap_preset("half_bottle")
    assert res_frc.get("ok"), f"发力预设失败: {res_frc}"
    st2 = ctrl.get_state()
    assert st2["thermal_active"] and st2["thermal_remaining_s"] > 0.0, "25s 过热看门狗未激活"
    print(
        f"  [3/5] 发力预设 half_bottle 与 25s 过热看门狗通过: cmd={st2['hand_force_cmd_ma']} mA, "
        f"thermal_rem={st2['thermal_remaining_s']}s"
    )

    res_jog = ctrl.jog_cartesian(dz_mm=15.0)
    assert res_jog.get("ok"), f"笛卡尔点动失败: {res_jog}"
    print(f"  [4/5] 笛卡尔点动 +15mm 通过: arm_deg={res_jog.get('arm_deg')}")

    res_estop = ctrl.emergency_stop()
    st3 = ctrl.get_state()
    assert res_estop.get("ok") and st3["estop"] and st3["hand_force_cmd_ma"] == [0, 0, 0, 0, 0, 0], "急停校验失败"
    ctrl.clear_estop()
    st4 = ctrl.get_state()
    assert not st4["estop"], "解除急停校验失败"
    print("  [5/5] E-STOP 急停 + 电流归零 + 解除急停校验通过")
    print("=== 全部 5 项 SIM 控制器自检通过 ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="RM65-BI + BrainCo Revo 2 左手 + 双 Astra Pro 竖直水瓶抓取 CLI"
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--sim", action="store_true", help="在安全 MuJoCo 仿真模式运行（默认）")
    mode_grp.add_argument("--real", action="store_true", help="连接真机 RM65（必须搭配 --confirm YES）")
    ap.add_argument("--confirm", default="", help="真机安全二次确认口令（需精确传 YES）")
    ap.add_argument("--readonly", action="store_true", help="真机只读监测模式（禁止一切运动与写寄存器下发）")
    ap.add_argument("--ip", default="192.168.31.18", help="真机 RM65 IP 地址，默认 192.168.31.18")
    ap.add_argument("--port", type=int, default=8080, help="真机 RM65 TCP 端口，默认 8080")
    ap.add_argument("--thumb-prep", action="store_true", help="下发大拇指大关节最大位 (ch1=900, ch0/2..5=60)")
    ap.add_argument("--auto-grasp", action="store_true", help="执行 6 阶段竖直水瓶自动抓取流程")
    ap.add_argument(
        "--force-preset",
        choices=list(BOTTLE_WRAP_FORCE_PRESETS.keys()),
        default=None,
        help="下发 Revo 2 水瓶发力预设 (empty_pet / half_bottle / full_550g / release)",
    )
    ap.add_argument("--bottle-mass", type=float, default=0.38, help="SIM 模式水瓶质量 (kg)，默认 0.38")
    ap.add_argument("--scan-cams", action="store_true", help="扫描本机可用 USB 摄像头索引 (0..5)")
    ap.add_argument("--selftest", action="store_true", help="运行安全 SIM 全链路控制器自检")
    args = ap.parse_args()

    # 若仅扫描摄像头，无需启动 MuJoCo 引擎
    if args.scan_cams and not (args.selftest or args.thumb_prep or args.auto_grasp or args.force_preset or args.real):
        ctrl_light = BottleGraspController()
        _print_json("scan_cams", ctrl_light.scan_cameras())
        return 0

    # REAL 模式交互确认兜底
    if args.real and args.confirm.strip() != "YES":
        if sys.stdin.isatty():
            ans = input("危险操作确认：即将连接真机 RM65，请输入大写 YES 继续（其余键取消）: ").strip()
            args.confirm = ans
        if args.confirm.strip() != "YES":
            print("[安全拦截] 未提供 --confirm YES，已中止真机连接。", file=sys.stderr)
            return 2

    ctrl = BottleGraspController(stream_width=480, stream_height=360)
    try:
        ctrl.start()
        if args.scan_cams:
            _print_json("scan_cams", ctrl.scan_cameras())

        if args.real:
            res_mode = ctrl.switch_mode(
                mode="REAL",
                confirm=args.confirm,
                ip=args.ip,
                port=args.port,
                readonly=args.readonly,
            )
            _print_json("switch_mode", res_mode)
            if not res_mode.get("ok"):
                return 1
        elif args.bottle_mass != 0.38:
            _print_json("reset_sim_bottle", ctrl.reset_sim_bottle(bottle_mass_kg=args.bottle_mass))

        if args.selftest:
            return run_selftest(ctrl)

        if args.thumb_prep:
            res = ctrl.set_thumb_aux_max()
            _print_json("thumb_prep", res)
            if not res.get("ok"):
                return 1

        if args.auto_grasp:
            preset_use = args.force_preset or "half_bottle"
            res = ctrl.run_full_bottle_grasp(force_preset=preset_use)
            _print_json("auto_grasp_start", res)
            if not res.get("ok"):
                return 1
            final_st = _wait_motion_done(ctrl, timeout_s=40.0)
            _print_json(
                "auto_grasp_done",
                {
                    "task_stage": final_st.get("task_stage"),
                    "bottle_lift_mm": final_st.get("bottle_lift_mm"),
                    "bottle_tilt_deg": final_st.get("bottle_tilt_deg"),
                    "bottle_knocked": final_st.get("bottle_knocked"),
                    "hand_force_cmd_ma": final_st.get("hand_force_cmd_ma"),
                },
            )
        elif args.force_preset:
            res = ctrl.apply_bottle_wrap_preset(args.force_preset)
            _print_json("force_preset", res)
            if not res.get("ok"):
                return 1
        elif not args.thumb_prep and not args.scan_cams:
            _print_json("state", ctrl.get_state())

        return 0
    finally:
        ctrl.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
