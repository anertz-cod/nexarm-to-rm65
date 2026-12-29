#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 左手 + 双 Astra Pro 竖直水瓶抓取本地 Web 控制台服务端
-------------------------------------------------------------------------------
基于 Python 标准库 http.server.ThreadingHTTPServer（零额外 Web 依赖），
默认安全绑定 127.0.0.1:8766（不与 8765 拧瓶盖控制台冲突）并启动在 SIM 仿真模式。

用法：
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\web_app\server.py --port 8766
"""

import argparse
import json
import mimetypes
import os
import signal
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

WEB_APP_DIR = os.path.dirname(os.path.abspath(__file__))
BOTTLE_GRASP_DIR = os.path.dirname(WEB_APP_DIR)
STATIC_DIR = os.path.join(WEB_APP_DIR, "static")

if BOTTLE_GRASP_DIR not in sys.path:
    sys.path.insert(0, BOTTLE_GRASP_DIR)

from bottle_grasp_controller import BottleGraspController  # noqa: E402


class BottleGraspHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, controller: BottleGraspController):
        self.controller = controller
        super().__init__(server_address, handler_cls)


class BottleGraspRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        msg = format % args
        if "/api/state" in msg or "/stream/" in msg:
            return
        sys.stderr.write(f"[bottle_grasp_web] {self.address_string()} - {msg}\n")

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1024 * 1024))
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _serve_static(self, rel_path: str) -> None:
        clean = os.path.normpath(rel_path.lstrip("/"))
        if clean.startswith("..") or os.path.isabs(clean):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        full_path = os.path.join(STATIC_DIR, clean)
        if not os.path.isfile(full_path):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(full_path)
        if full_path.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        elif full_path.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif full_path.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        elif full_path.endswith(".svg"):
            ctype = "image/svg+xml"
        elif not ctype:
            ctype = "application/octet-stream"
        with open(full_path, "rb") as f:
            data = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_mjpeg(self, cam_key: str) -> None:
        ctrl: BottleGraspController = self.server.controller  # type: ignore[attr-defined]
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for chunk in ctrl.mjpeg_generator(cam_key):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        ctrl: BottleGraspController = self.server.controller  # type: ignore[attr-defined]

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if path == "/api/state":
            self._send_json(ctrl.get_state())
            return
        if path == "/stream/front":
            self._serve_mjpeg("front")
            return
        if path == "/stream/side":
            self._serve_mjpeg("side")
            return
        if path == "/stream/overview":
            self._serve_mjpeg("overview")
            return

        self._send_json({"ok": False, "error": f"Unknown GET route: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        body = self._read_json_body()
        ctrl: BottleGraspController = self.server.controller  # type: ignore[attr-defined]

        try:
            # --- Mode & E-STOP ---
            if path == "/api/mode":
                res = ctrl.switch_mode(
                    mode=str(body.get("mode", "SIM")),
                    confirm=str(body.get("confirm", "")),
                    ip=str(body.get("ip", body.get("rm65_ip", "192.168.31.18"))),
                    port=int(body.get("port", 8080)),
                    cam_indices=body.get("cam_indices"),
                    readonly=bool(body.get("readonly", False)),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/estop":
                self._send_json(ctrl.emergency_stop())
                return

            if path == "/api/estop/clear":
                self._send_json(ctrl.clear_estop())
                return

            # --- RM65 Arm Teleoperation & SIM Bottle ---
            if path == "/api/arm/joints":
                joints = body.get("joints_6", body.get("joints_deg", []))
                spd = body.get("speed_deg_s")
                res = ctrl.set_joints_deg(joints, speed_deg_s=None if spd is None else float(spd))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/arm/jog":
                spd = body.get("speed_deg_s")
                res = ctrl.jog_cartesian(
                    dx_mm=float(body.get("dx_mm", 0.0)),
                    dy_mm=float(body.get("dy_mm", 0.0)),
                    dz_mm=float(body.get("dz_mm", 0.0)),
                    dyaw_deg=float(body.get("dyaw_deg", 0.0)),
                    speed_deg_s=None if spd is None else float(spd),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/arm/start_pose":
                res = ctrl.go_start_pose()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/arm/speed":
                res = ctrl.set_speed_cap(float(body.get("speed_deg_s", 20.0)))
                self._send_json(res)
                return

            if path == "/api/sim/reset_bottle":
                bxy = body.get("bottle_xy")
                mass = float(body.get("bottle_mass_kg", 0.38))
                res = ctrl.reset_sim_bottle(bottle_xy=bxy, bottle_mass_kg=mass)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            # --- Revo 2 Position (1052..1054) & Force/Current (1060..1061) ---
            if path == "/api/hand/thumb_max":
                res = ctrl.set_thumb_aux_max()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/hand/single":
                res = ctrl.set_hand_single_finger(
                    finger_idx=int(body.get("finger_idx", 0)),
                    pos=int(body.get("pos", 60)),
                    time_ms=int(body.get("time_ms", 400)),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/hand/positions":
                positions = body.get("positions_6", body.get("positions", []))
                res = ctrl.set_hand_positions(positions, time_ms=int(body.get("time_ms", 600)))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/hand/force":
                currents = body.get("currents_ma_6", body.get("currents_ma", []))
                res = ctrl.set_hand_force_currents(currents)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/hand/force_preset":
                preset = str(body.get("preset", body.get("preset_name", "half_bottle")))
                res = ctrl.apply_bottle_wrap_preset(preset)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/hand/release":
                res = ctrl.release_hand_force()
                self._send_json(res)
                return

            # --- Dual Astra Pro Vision & Click-to-3D ---
            if path == "/api/vision/scan":
                res = ctrl.scan_cameras()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/vision/config":
                res = ctrl.set_camera_config(
                    indices=body.get("indices", body.get("cam_indices")),
                    exposure_lock=body.get("exposure_lock"),
                    exposure_val=body.get("exposure_val"),
                    source=body.get("source"),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/vision/click":
                if body.get("clear"):
                    self._send_json(ctrl.clear_manual_clicks())
                    return
                res = ctrl.set_manual_bottle_click(
                    cam_key=str(body.get("cam_key", "front")),
                    u_norm=float(body.get("u_norm", 0.5)),
                    v_norm=float(body.get("v_norm", 0.5)),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/vision/locate":
                res = ctrl.locate_bottle_now()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            # --- 6-Stage Bottle-Grasp Automation & ACT Rollout ---
            if path == "/api/grasp/stage":
                res = ctrl.run_grasp_stage(
                    stage_name=str(body.get("stage", body.get("stage_name", ""))),
                    force_preset=str(body.get("force_preset", "half_bottle")),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/grasp/full":
                res = ctrl.run_full_bottle_grasp(force_preset=str(body.get("force_preset", "half_bottle")))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/grasp/cancel":
                self._send_json(ctrl.cancel_motion())
                return

            if path == "/api/grasp/act_rollout":
                res = ctrl.run_act_sim_rollout(max_steps=int(body.get("max_steps", 120)))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            # --- Dual Camera Eye-to-Hand Calibration ---
            if path == "/api/calib/add":
                res = ctrl.calib_add_sample(
                    uv1_px=body.get("uv1_px"),
                    uv2_px=body.get("uv2_px"),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/calib/clear":
                self._send_json(ctrl.calib_clear_samples())
                return

            if path == "/api/calib/solve":
                res = ctrl.calib_solve_and_save()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            # --- LeRobot 15 Hz 12D Recorder ---
            if path == "/api/record/start":
                self._send_json(ctrl.start_recording())
                return

            if path == "/api/record/stop":
                res = ctrl.stop_recording(save=bool(body.get("save", True)))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"ok": False, "error": f"Unknown POST route: {path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"ok": False, "error": f"服务端异常: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    ap = argparse.ArgumentParser(description="RM65 Bottle Grasp Studio 本地 Web 控制台服务")
    ap.add_argument("--host", default="127.0.0.1", help="监听主机地址，默认 127.0.0.1")
    ap.add_argument("--port", type=int, default=8766, help="监听端口，默认 8766")
    ap.add_argument("--width", type=int, default=480, help="双目流宽度，默认 480")
    ap.add_argument("--height", type=int, default=360, help="双目流高度，默认 360")
    args = ap.parse_args()

    print("[RM65 Bottle Grasp Studio] 正在初始化 MuJoCo 竖直水瓶抓取引擎（默认安全 SIM 模式）...", flush=True)
    controller = BottleGraspController(stream_width=args.width, stream_height=args.height)
    controller.start()

    httpd = BottleGraspHTTPServer((args.host, args.port), BottleGraspRequestHandler, controller)

    def _on_signal(_signum, _frame):
        print("\n[RM65 Bottle Grasp Studio] 收到退出信号，正在安全卸载发力并关闭服务...", flush=True)
        httpd.shutdown()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    url = f"http://{args.host}:{args.port}"
    print("=" * 74, flush=True)
    print(f"  RM65 BOTTLE GRASP STUDIO 已就绪 -> {url}", flush=True)
    print("  当前模式: SIM（数字孪生，未连接真机） | 全局急停: Space 键", flush=True)
    print("=" * 74, flush=True)

    try:
        httpd.serve_forever(poll_interval=0.25)
    finally:
        httpd.server_close()
        controller.shutdown()
        print("[RM65 Bottle Grasp Studio] 服务已安全关闭。", flush=True)


if __name__ == "__main__":
    main()
