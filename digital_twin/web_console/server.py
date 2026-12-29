#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-B + BrainCo Revo 2 + 双 Astra Pro 工业级本地 Web 控制台服务端
---------------------------------------------------------------------------
零额外第三方 Web 依赖（基于标准库 http.server.ThreadingHTTPServer），
默认安全绑定 127.0.0.1:8765 并启动在 SIM 数字孪生模式。

用法：
  E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\web_console\server.py --port 8765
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

WEB_CONSOLE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(WEB_CONSOLE_DIR, "static")

if WEB_CONSOLE_DIR not in sys.path:
    sys.path.insert(0, WEB_CONSOLE_DIR)

from robot_controller import RobotConsoleController  # noqa: E402


class ConsoleHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, controller: RobotConsoleController):
        self.controller = controller
        super().__init__(server_address, handler_cls)


class ConsoleRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # 仅记录非高频轮询请求，避免刷屏
        msg = format % args
        if "/api/state" in msg or "/stream/" in msg:
            return
        sys.stderr.write(f"[web_console] {self.address_string()} - {msg}\n")

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK):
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

    def _serve_static(self, rel_path: str):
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

    def _serve_mjpeg(self, cam_name: str):
        ctrl: RobotConsoleController = self.server.controller  # type: ignore[attr-defined]
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        last_seq = -1
        try:
            while not ctrl._stop_evt.is_set():
                jpg, last_seq = ctrl.get_latest_jpeg(cam_name, last_seq=last_seq, timeout=0.5)
                if not jpg:
                    continue
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        ctrl: RobotConsoleController = self.server.controller  # type: ignore[attr-defined]

        if path == "/" or path == "/index.html":
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if path == "/stream/front":
            self._serve_mjpeg("front")
            return
        if path == "/stream/side":
            self._serve_mjpeg("side")
            return
        if path == "/api/state":
            self._send_json(ctrl.get_state())
            return
        if path == "/api/train/command":
            self._send_json(ctrl.recorder.get_train_command())
            return

        self._send_json({"ok": False, "error": f"Unknown GET route: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        body = self._read_json_body()
        ctrl: RobotConsoleController = self.server.controller  # type: ignore[attr-defined]

        try:
            if path == "/api/jog":
                res = ctrl.cartesian_jog(
                    dx_mm=float(body.get("dx_mm", 0.0)),
                    dy_mm=float(body.get("dy_mm", 0.0)),
                    dz_mm=float(body.get("dz_mm", 0.0)),
                    dyaw_deg=float(body.get("dyaw_deg", 0.0)),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/joints":
                joints = body.get("joints_deg", [])
                res = ctrl.set_joints_deg(joints)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/speed":
                res = ctrl.set_speed_scale(float(body.get("speed_scale", 0.5)))
                self._send_json(res)
                return

            if path == "/api/reset":
                keep_bottle = bool(body.get("keep_bottle", True))
                # [TEMP_KEEP_J1_SYNC] 临时参数：保留当前 J1 不动，仅同步 J2~J6
                keep_j1 = bool(body.get("keep_j1", False))
                res = ctrl.reset(keep_bottle=keep_bottle, keep_j1=keep_j1)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/randomize_bottle":
                res = ctrl.randomize_bottle()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/auto_align":
                res = ctrl.start_auto_align(sleep_s=float(body.get("sleep_s", 0.035)))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/hand":
                res = ctrl.hand_action(str(body.get("action", "")), params=body)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/unscrew":
                res = ctrl.start_unscrew(
                    rounds=int(body.get("rounds", 3)),
                    contact_pause_s=float(body.get("contact_pause_s", 1.0)),
                    sleep_s=float(body.get("sleep_s", 0.045)),
                    auto_align_first=bool(body.get("auto_align_first", True)),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/unscrew/cancel":
                res = ctrl.cancel_motion()
                self._send_json(res)
                return

            if path == "/api/camera":
                res = ctrl.set_camera_config(
                    source=body.get("source"),
                    exposure_lock=body.get("exposure_lock"),
                    exposure_val=body.get("exposure_val"),
                    cam_indices=body.get("cam_indices"),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/record/start":
                idle_opt = body.get("idle_filter_enabled")
                status = ctrl.recorder.start(
                    idle_filter_enabled=None if idle_opt is None else bool(idle_opt)
                )
                ctrl._push_event(
                    f"开始 15 Hz 网页遥操录制（静止帧过滤={'开启' if status['idle_filter_enabled'] else '关闭'}）",
                    level="info",
                )
                self._send_json({"ok": True, "record": status})
                return

            if path == "/api/record/config":
                enabled = bool(body.get("idle_filter_enabled", True))
                status = ctrl.recorder.set_idle_filter(enabled)
                ctrl._push_event(
                    f"已{'开启' if enabled else '关闭'}录制静止帧自动过滤 (Δq < 0.12°)",
                    level="info",
                )
                self._send_json({"ok": True, "record": status})
                return

            if path == "/api/record/stop":
                save = bool(body.get("save", True))
                res = ctrl.recorder.stop(save=save)
                msg = res.get("status", {}).get("last_saved_msg") or res.get("error") or "录制已停止"
                ctrl._push_event(msg, level="success" if res.get("ok") else "error")
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/estop":
                res = ctrl.emergency_stop()
                self._send_json(res)
                return

            if path == "/api/mode":
                res = ctrl.switch_mode(
                    target_mode=str(body.get("mode", "SIM")),
                    confirm=str(body.get("confirm", "")),
                    rm65_ip=body.get("rm65_ip"),
                    cam_indices=body.get("cam_indices"),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"ok": False, "error": f"Unknown POST route: {path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"ok": False, "error": f"服务端异常: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    ap = argparse.ArgumentParser(description="RM65-B + BrainCo Revo 2 + 双 Astra Pro 本地 Web 控制台")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    ap.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    ap.add_argument("--width", type=int, default=480, help="仿真双路流宽度，默认 480")
    ap.add_argument("--height", type=int, default=360, help="仿真双路流高度，默认 360")
    args = ap.parse_args()

    print("[RM65 Cap Console] 正在初始化 MuJoCo 数字孪生引擎（默认安全 SIM 模式）...", flush=True)
    controller = RobotConsoleController(stream_width=args.width, stream_height=args.height)
    controller.start()

    httpd = ConsoleHTTPServer((args.host, args.port), ConsoleRequestHandler, controller)

    def _handle_sig(_signum, _frame):
        print("\n[RM65 Cap Console] 收到退出信号，正在安全停止...", flush=True)
        httpd.shutdown()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    url = f"http://{args.host}:{args.port}"
    print("=" * 72, flush=True)
    print(f"  RM65-B CAP CONSOLE 已就绪 -> {url}", flush=True)
    print("  当前模式: SIM（MuJoCo 数字孪生，未连接真机） | 全局急停快捷键: Space", flush=True)
    print("=" * 72, flush=True)

    try:
        httpd.serve_forever(poll_interval=0.25)
    finally:
        httpd.server_close()
        controller.shutdown()
        print("[RM65 Cap Console] 服务已安全关闭。", flush=True)


if __name__ == "__main__":
    main()
