#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双路 Orbbec Astra Pro 外置 RGB 相机连通性、帧率与摆位预览工具
---------------------------------------------------------------------------
用途：
  1. 自动扫描本机 DirectShow 摄像头索引（默认跳过笔记本自带 Integrated Camera），
     以 640x480 @ 30 FPS MJPG 同时打开两路 Astra Pro RGB 流；
  2. 支持 `--probe` 无窗口实测两路并发真实 FPS、分辨率与亮度（验证 USB 端口无带宽冲突）；
  3. 支持 `--preview` 并排实时预览双外置视角（左：前斜 45° / 右：侧斜 45°），
     方便调整支架角度与手动锁定曝光！

运行命令（使用隔离环境 il_env）：
  - 无窗口测双路并发帧率 : E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\test_dual_astra_pro.py --probe
  - 打开双路并排预览窗口 : E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\test_dual_astra_pro.py --preview
"""

import argparse
import subprocess
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np


def list_dshow_camera_names() -> List[str]:
    """尝试通过 ffmpeg 列举 DirectShow 摄像头顺序（与 OpenCV CAP_DSHOW 索引一致）。"""
    ffmpeg_candidates = [
        r"C:\Program Files (x86)\ffmpeq\bin\ffmpeg.exe",
        "ffmpeg",
    ]
    for ff in ffmpeg_candidates:
        try:
            proc = subprocess.run(
                [ff, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            names = []
            for line in (proc.stderr or "").splitlines():
                if '"' in line and "Alternative name" not in line and "Could not" not in line:
                    parts = line.split('"')
                    if len(parts) >= 2:
                        names.append(parts[1])
            if names:
                return names
        except Exception:
            continue
    return []


def detect_astra_indices() -> Tuple[List[int], List[str]]:
    names = list_dshow_camera_names()
    astra_idxs = [i for i, n in enumerate(names) if "astra" in n.lower() or "orbbec" in n.lower()]
    if len(astra_idxs) >= 2:
        return astra_idxs[:2], names
    # 回退扫描前 6 个索引
    found = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append(idx)
            cap.release()
    if len(found) >= 3 and names and "integrated" in names[0].lower():
        found = [i for i in found if i != 0]
    return found[:2], names


def open_astra_mjpg(index: int, width: int = 640, height: int = 480, fps: int = 30, exposure: float = None):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头索引 {index}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # DirectShow 手动曝光
        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
    return cap


def run_probe(indices: List[int], duration_s: float = 3.0, width: int = 640, height: int = 480, fps: int = 30):
    caps = []
    try:
        for idx in indices:
            caps.append((idx, open_astra_mjpg(idx, width, height, fps)))
        # 丢弃预热前 5 帧
        for _ in range(5):
            for _, cap in caps:
                cap.read()

        counts = [0] * len(caps)
        means = [0.0] * len(caps)
        shapes = [None] * len(caps)
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            for k, (_, cap) in enumerate(caps):
                ok, frame = cap.read()
                if ok and frame is not None:
                    counts[k] += 1
                    means[k] += float(frame.mean())
                    shapes[k] = frame.shape
        elapsed = time.monotonic() - t0

        print(f"\n[双路 Astra Pro 并发实测完成 | 时长 {elapsed:.2f}s]")
        for k, (idx, cap) in enumerate(caps):
            real_fps = counts[k] / max(elapsed, 1e-6)
            avg_luma = means[k] / max(counts[k], 1)
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc = "".join(chr((fourcc_int >> (8 * b)) & 0xFF) for b in range(4))
            print(
                f"  相机 #{k+1} (index={idx}): 帧数={counts[k]:3d}, 实测FPS={real_fps:5.1f}, "
                f"分辨率={shapes[k]}, 编码={fourcc}, 平均亮度={avg_luma:5.1f}"
            )
    finally:
        for _, cap in caps:
            cap.release()


def run_preview(indices: List[int], width: int = 640, height: int = 480, fps: int = 30):
    caps = [open_astra_mjpg(idx, width, height, fps) for idx in indices]
    locked = False
    exp_val = -6.0
    print("\n[双路实时预览已打开]")
    print("  - 按 [l] 切换 手动锁定曝光 / 自动曝光")
    print("  - 按 [[] / []] 调暗 / 调亮手动曝光值")
    print("  - 按 [q] 或 [ESC] 退出预览\n")
    try:
        t_prev = time.monotonic()
        frame_cnt = 0
        disp_fps = 0.0
        while True:
            frames = []
            for k, cap in enumerate(caps):
                ok, frm = cap.read()
                if not ok or frm is None:
                    frm = np.zeros((height, width, 3), dtype=np.uint8)
                label = "CAM 1: Front-45" if k == 0 else "CAM 2: Side-45"
                cv2.putText(
                    frm,
                    f"{label} (idx={indices[k]}) | {disp_fps:.1f} FPS | EXP={'LOCK ' + str(exp_val) if locked else 'AUTO'}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 120),
                    2,
                )
                # 画十字辅助准星，方便对准交接区水瓶瓶盖
                h, w = frm.shape[:2]
                cv2.line(frm, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 200, 255), 1)
                cv2.line(frm, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 200, 255), 1)
                frames.append(frm)

            canvas = np.hstack(frames) if len(frames) > 1 else frames[0]
            cv2.imshow("Dual Orbbec Astra Pro Preview (q/ESC to quit)", canvas)
            frame_cnt += 1
            now = time.monotonic()
            if now - t_prev >= 1.0:
                disp_fps = frame_cnt / (now - t_prev)
                frame_cnt = 0
                t_prev = now

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("l"):
                locked = not locked
                for cap in caps:
                    if locked:
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                        cap.set(cv2.CAP_PROP_EXPOSURE, exp_val)
                    else:
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                print(f"[曝光模式] {'已手动锁定 (exposure=' + str(exp_val) + ')' if locked else '恢复自动曝光'}")
            elif key == ord("[") and locked:
                exp_val = max(-11.0, exp_val - 1.0)
                for cap in caps:
                    cap.set(cv2.CAP_PROP_EXPOSURE, exp_val)
            elif key == ord("]") and locked:
                exp_val = min(-1.0, exp_val + 1.0)
                for cap in caps:
                    cap.set(cv2.CAP_PROP_EXPOSURE, exp_val)
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="双路 Orbbec Astra Pro 外置相机检测与预览")
    ap.add_argument("--indices", type=int, nargs="+", default=None, help="手动指定 OpenCV 摄像头索引（如 --indices 1 2）")
    ap.add_argument("--probe", action="store_true", help="无窗口并发测速 3 秒（检查双路真实 FPS）")
    ap.add_argument("--preview", action="store_true", help="打开并排实时预览窗口辅助调整摆位")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    indices, names = detect_astra_indices()
    if names:
        print("检测到 DirectShow 视频设备列表:")
        for i, n in enumerate(names):
            print(f"  [{i}] {n}")
    if args.indices is not None:
        indices = args.indices
    if not indices:
        print("[错误] 未检测到可用摄像头！请检查 USB 连接。")
        sys.exit(1)
    print(f"将使用摄像头索引: {indices}")

    if args.preview:
        run_preview(indices, args.width, args.height, args.fps)
    else:
        run_probe(indices, duration_s=3.0, width=args.width, height=args.height, fps=args.fps)


if __name__ == "__main__":
    main()
