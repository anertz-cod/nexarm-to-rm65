#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65 + Revo 2 双路 Astra Pro 无侵入式并排 MP4 录像器
---------------------------------------------------------------------------
原理：
  - 直接从运行中的本地 Web 控制台 (http://127.0.0.1:8765) 拉取 /stream/front、
    /stream/side MJPEG 视频流与 /api/state 遥测，绝不抢占硬件 USB 摄像头或 RM65 串口/TCP！
  - 将左右双视角拼成带遥测信息条的标准 MP4 视频，保存至
    E:\rm65\digital_twin\web_console\recordings\capture_YYYYMMDD_HHMMSS.mp4。
  - 收到停止标记文件 (--stop-file) 或 Ctrl+C / 达到 --max-sec 时优雅封装 MP4 落盘。
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, Optional

import cv2
import numpy as np

WEB_CONSOLE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(WEB_CONSOLE_DIR, "recordings")


class MjpegPuller:
    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def get(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _run(self):
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(self.url)
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    buf = bytearray()
                    while not self._stop.is_set():
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        while True:
                            s = buf.find(b"\xff\xd8")
                            if s < 0:
                                if len(buf) > 131072:
                                    del buf[:-4096]
                                break
                            e = buf.find(b"\xff\xd9", s + 2)
                            if e < 0:
                                if s > 0:
                                    del buf[:s]
                                break
                            jpg = bytes(buf[s : e + 2])
                            del buf[: e + 2]
                            arr = np.frombuffer(jpg, dtype=np.uint8)
                            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if bgr is not None:
                                with self._lock:
                                    self._frame = bgr
            except Exception:
                time.sleep(0.3)


class StatePuller:
    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state: Dict[str, Any] = {}
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _run(self):
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=1.5) as resp:
                    obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(obj, dict):
                        with self._lock:
                            self._state = obj
            except Exception:
                pass
            time.sleep(0.15)


def main():
    ap = argparse.ArgumentParser(description="从 RM65 Web 控制台拉流录制双屏 MP4")
    ap.add_argument("--base-url", default="http://127.0.0.1:8765")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--max-sec", type=float, default=600.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--stop-file", default="")
    args = ap.parse_args()

    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.out or os.path.join(RECORDINGS_DIR, f"capture_{ts}.mp4")

    p_front = MjpegPuller(f"{args.base_url}/stream/front")
    p_side = MjpegPuller(f"{args.base_url}/stream/side")
    p_state = StatePuller(f"{args.base_url}/api/state")
    p_front.start()
    p_side.start()
    p_state.start()

    stop_flag = threading.Event()

    def _on_sig(_s, _f):
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    # 等待首帧到达
    t_wait = time.monotonic()
    f0 = f1 = None
    while time.monotonic() - t_wait < 8.0 and not stop_flag.is_set():
        f0 = p_front.get()
        f1 = p_side.get()
        if f0 is not None and f1 is not None:
            break
        time.sleep(0.05)

    if f0 is None or f1 is None:
        print(f"[录像失败] 未能从 {args.base_url} 读取到双路视频流", flush=True)
        sys.exit(1)

    h, w = f0.shape[:2]
    hud_h = 56
    out_w = w * 2
    out_h = h + hud_h
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, float(args.fps), (out_w, out_h))
    if not writer.isOpened():
        print(f"[录像失败] 无法打开 MP4 写入器: {out_path}", flush=True)
        sys.exit(1)

    print(f"[录像已启动] {out_path} ({out_w}x{out_h} @ {args.fps:.0f}fps)", flush=True)
    t0 = time.monotonic()
    dt = 1.0 / float(args.fps)
    n_frames = 0

    try:
        while not stop_flag.is_set():
            now = time.monotonic()
            elapsed = now - t0
            if elapsed >= float(args.max_sec):
                break
            if args.stop_file and os.path.exists(args.stop_file):
                break

            im0 = p_front.get()
            im1 = p_side.get()
            if im0 is None:
                im0 = f0
            if im1 is None:
                im1 = f1
            if im0.shape[:2] != (h, w):
                im0 = cv2.resize(im0, (w, h))
            if im1.shape[:2] != (h, w):
                im1 = cv2.resize(im1, (w, h))

            st = p_state.get()
            canvas = np.full((out_h, out_w, 3), (14, 18, 35), dtype=np.uint8)
            canvas[hud_h:, :w] = im0
            canvas[hud_h:, w:] = im1
            cv2.line(canvas, (w, hud_h), (w, out_h), (64, 80, 110), 2)

            mode = st.get("mode", "?")
            stage = st.get("stage", "?")
            joints = st.get("joints_deg", [])
            j_str = ",".join(f"{float(v):.1f}" for v in joints[:6]) if len(joints) >= 6 else "--"
            hand = st.get("hand") or {}
            h_pos = hand.get("positions", [])
            h_cur = hand.get("currents_ma", [])
            line1 = f"REC {elapsed:6.1f}s | {time.strftime('%H:%M:%S')} | Mode:{mode} Stage:{stage} | J1-J6:[{j_str}]"
            line2 = f"CAM1:Front | CAM2:Side | Revo2 Pos:{h_pos} Cur(mA):{h_cur}"
            cv2.putText(canvas, line1, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 248, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, line2, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 210, 189), 1, cv2.LINE_AA)

            writer.write(canvas)
            n_frames += 1

            sleep_rem = (t0 + n_frames * dt) - time.monotonic()
            if sleep_rem > 0.002:
                time.sleep(sleep_rem)
    finally:
        p_front.stop()
        p_side.stop()
        p_state.stop()
        writer.release()
        if args.stop_file and os.path.exists(args.stop_file):
            try:
                os.remove(args.stop_file)
            except Exception:
                pass
        dur = time.monotonic() - t0
        print(f"[录像已保存] {out_path} | 帧数={n_frames} | 时长={dur:.1f}s", flush=True)


if __name__ == "__main__":
    main()
