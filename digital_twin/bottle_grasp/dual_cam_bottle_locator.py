#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-Astra Pro Camera Scanner, Stereo Triangulation & Transparent FRESHIPPO 550 mL Bottle Locator
=================================================================================================
Target System:
  - RealMan RM65-BI + BrainCo Revo 2 Basic LEFT Hand
  - 2x External Orbbec Astra Pro RGB Cameras (640x480 @ 30 FPS)
  - Target Object: FRESHIPPO 550 mL transparent PET water bottle
      * Mint-green opaque waist label band (z ~ 95..143 mm, dia ~ 62.8 mm) -> primary grasp target!
      * Mint-green ribbed bottle cap (z ~ 206..226 mm, dia ~ 31.2 mm) -> secondary confirmation cue!
      * Translucent PET cylinder with vertical flutes -> vertical Sobel flank edge verification!

Coordinate Convention:
  - OpenCV Camera Frame: +X right, +Y down, +Z forward
  - RM65 Base Frame: Right-handed, meters (+Z up)
  - P_base = R_bc @ P_cam + t_bc
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    from .calibrate_dual_astra_handeye import (
        DEFAULT_CALIB_PATH,
        default_astra_intrinsics,
        load_calibration,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from calibrate_dual_astra_handeye import (
        DEFAULT_CALIB_PATH,
        default_astra_intrinsics,
        load_calibration,
    )

# ---------------------------------------------------------------------------
# Workspace Constants (RM65-BI Safe Side-Grasp Envelope)
# ---------------------------------------------------------------------------

SAFE_WORKSPACE_R_MIN_M: float = 0.40
SAFE_WORKSPACE_R_MAX_M: float = 0.62
SAFE_WORKSPACE_Z_MIN_M: float = 0.05
SAFE_WORKSPACE_Z_MAX_M: float = 0.28


# ---------------------------------------------------------------------------
# Camera Discovery (DirectShow + Optional ffmpeg Friendly Names)
# ---------------------------------------------------------------------------


def _list_dshow_video_names() -> List[str]:
    """
    Attempt to list Windows DirectShow video device names via ffmpeg.
    Filters strictly to video devices so list indices align with OpenCV CAP_DSHOW.
    Never raises if ffmpeg is absent or times out.
    """
    if not sys.platform.startswith("win"):
        return []
    candidates = [
        r"C:\Program Files (x86)\ffmpeq\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        "ffmpeg",
    ]
    for ff in candidates:
        try:
            proc = subprocess.run(
                [ff, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
            )
            stderr_text = proc.stderr or ""
            names: List[str] = []
            in_video_section = True
            has_explicit_tags = "(video)" in stderr_text or "(audio)" in stderr_text
            for line in stderr_text.splitlines():
                low = line.lower()
                if "directshow audio devices" in low:
                    in_video_section = False
                    continue
                if "directshow video devices" in low:
                    in_video_section = True
                    continue
                if "alternative name" in low or "could not" in low or '"' not in line:
                    continue
                if has_explicit_tags:
                    if "(video)" not in low:
                        continue
                elif not in_video_section:
                    continue
                parts = line.split('"')
                if len(parts) >= 2 and parts[1].strip():
                    names.append(parts[1].strip())
            if names:
                return names
        except Exception:
            continue
    return []


def scan_available_cameras(max_idx: int = 6) -> List[Dict[str, Any]]:
    """
    Safely probe DirectShow camera indices 0..max_idx-1 (plus optional ffmpeg friendly names).
    Never crashes if zero cameras are plugged in.

    Returns list of dicts:
      [{index, name, is_astra, is_integrated, width, height, fps, available}, ...]
    """
    max_n = max(0, int(max_idx))
    dshow_names = _list_dshow_video_names()
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    found: List[Dict[str, Any]] = []

    # Quiet down noisy OpenCV backend stderr messages during probe
    prev_log_level = None
    try:
        if hasattr(cv2, "setLogLevel"):
            prev_log_level = cv2.getLogLevel()
            cv2.setLogLevel(0)
        elif hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
            prev_log_level = cv2.utils.logging.getLogLevel()
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        prev_log_level = None

    try:
        for idx in range(max_n):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                else:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    if w <= 0 or h <= 0:
                        continue
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                name = dshow_names[idx] if idx < len(dshow_names) else f"Camera #{idx}"
                low = name.lower()
                is_astra = ("astra" in low) or ("orbbec" in low)
                is_integrated = any(k in low for k in ("integrated", "webcam", "built-in", "hd camera", "ir camera"))
                found.append(
                    {
                        "index": int(idx),
                        "name": name,
                        "is_astra": bool(is_astra),
                        "is_integrated": bool(is_integrated),
                        "width": int(w),
                        "height": int(h),
                        "fps": float(fps),
                        "available": True,
                    }
                )
            except Exception:
                continue
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
    finally:
        if prev_log_level is not None:
            try:
                if hasattr(cv2, "setLogLevel"):
                    cv2.setLogLevel(prev_log_level)
                elif hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
                    cv2.utils.logging.setLogLevel(prev_log_level)
            except Exception:
                pass

    return found


# ---------------------------------------------------------------------------
# Geometric Ray Projection & Stereo Triangulation
# ---------------------------------------------------------------------------


def _invert_se3(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def _extract_cam_params(cam_cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (K, dist, T_base_cam, T_cam_base) as float64 numpy arrays from a calib cam entry."""
    K = np.asarray(cam_cfg["K"], dtype=np.float64).reshape(3, 3)
    raw_dist = cam_cfg.get("dist")
    if raw_dist is None or len(raw_dist) == 0:
        dist = np.zeros(5, dtype=np.float64)
    else:
        dist = np.asarray(raw_dist, dtype=np.float64).reshape(-1)
    T_base_cam = np.asarray(cam_cfg["T_base_cam"], dtype=np.float64).reshape(4, 4)
    if cam_cfg.get("T_cam_base") is not None:
        T_cam_base = np.asarray(cam_cfg["T_cam_base"], dtype=np.float64).reshape(4, 4)
    else:
        T_cam_base = _invert_se3(T_base_cam)
    return K, dist, T_base_cam, T_cam_base


def pixel_to_base_ray(
    uv: Sequence[float],
    K: np.ndarray,
    dist: Optional[np.ndarray],
    T_base_cam: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Undistort 2D pixel (u, v) and project it into a 3D ray in RM65 base frame.

    Args:
      uv         : (u, v) pixel coordinates.
      K          : (3, 3) pinhole intrinsic matrix.
      dist       : (N,) distortion coefficients (or None for zero distortion).
      T_base_cam : (4, 4) homogeneous transform (P_base = R_bc @ P_cam + t_bc).

    Returns:
      (origin_base_3, unit_dir_base_3) as float64 (3,) arrays.
    """
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_arr = np.zeros(5, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
    T_bc = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)

    pt = np.asarray([float(uv[0]), float(uv[1])], dtype=np.float64).reshape(1, 1, 2)
    undist_norm = cv2.undistortPoints(pt, K_arr, dist_arr)
    xn = float(undist_norm[0, 0, 0])
    yn = float(undist_norm[0, 0, 1])

    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    d_cam /= max(float(np.linalg.norm(d_cam)), 1e-12)

    origin_base = T_bc[:3, 3].copy()
    dir_base = T_bc[:3, :3] @ d_cam
    dir_base /= max(float(np.linalg.norm(dir_base)), 1e-12)
    return origin_base, dir_base


def _check_workspace(xyz_m: Sequence[float]) -> Tuple[bool, float, float, str]:
    """Check whether 3D point falls in RM65 safe side-grasp workspace (r_xy in [0.40, 0.62], z in [0.05, 0.28])."""
    x, y, z = float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])
    r_xy = float(math.hypot(x, y))
    issues: List[str] = []
    if r_xy < SAFE_WORKSPACE_R_MIN_M:
        issues.append(f"r_xy={r_xy:.3f}m < {SAFE_WORKSPACE_R_MIN_M:.2f}m (too close to RM65 base)")
    elif r_xy > SAFE_WORKSPACE_R_MAX_M:
        issues.append(f"r_xy={r_xy:.3f}m > {SAFE_WORKSPACE_R_MAX_M:.2f}m (outside safe reach)")
    if z < SAFE_WORKSPACE_Z_MIN_M:
        issues.append(f"z={z:.3f}m < {SAFE_WORKSPACE_Z_MIN_M:.2f}m (too low / table collision risk)")
    elif z > SAFE_WORKSPACE_Z_MAX_M:
        issues.append(f"z={z:.3f}m > {SAFE_WORKSPACE_Z_MAX_M:.2f}m (above side-grasp height)")
    in_ws = len(issues) == 0
    return in_ws, r_xy, z, "; ".join(issues)


def triangulate_dual_view(
    uv1: Sequence[float],
    uv2: Sequence[float],
    calib: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Triangulate a 3D point in RM65 base frame from matched (uv1, uv2) pixels across dual Astra cameras.

    Method:
      1. Undistorts both pixels into 3D base-frame rays and computes the exact skew-ray closest midpoint
         and shortest ray-to-ray distance (ray_gap_mm).
      2. Cross-verifies via linear DLT (cv2.triangulatePoints) in normalized camera coordinates.
      3. Reprojects the triangulated 3D point back into both cameras (reproj_err_cam1_px, reproj_err_cam2_px).
      4. Checks RM65 safe side-grasp workspace bounds (r_xy in [0.40, 0.62] m, z in [0.05, 0.28] m).
    """
    def _fail(msg: str) -> Dict[str, Any]:
        return {
            "ok": False,
            "xyz_base_m": None,
            "xyz_dlt_m": None,
            "dlt_diff_mm": None,
            "ray_gap_mm": None,
            "ray_angle_deg": None,
            "reproj_err_cam1_px": None,
            "reproj_err_cam2_px": None,
            "r_xy_m": None,
            "z_m": None,
            "in_workspace": False,
            "warning": msg,
            "error": msg,
        }

    if not isinstance(calib, dict) or "cam1" not in calib or "cam2" not in calib:
        return _fail("Invalid calibration dictionary: missing cam1 or cam2")

    try:
        uv1_arr = np.asarray([float(uv1[0]), float(uv1[1])], dtype=np.float64)
        uv2_arr = np.asarray([float(uv2[0]), float(uv2[1])], dtype=np.float64)
        if not (np.all(np.isfinite(uv1_arr)) and np.all(np.isfinite(uv2_arr))):
            return _fail("Non-finite pixel coordinates passed to triangulate_dual_view")
        K1, dist1, T_bc1, T_cb1 = _extract_cam_params(calib["cam1"])
        K2, dist2, T_bc2, T_cb2 = _extract_cam_params(calib["cam2"])
    except Exception as exc:
        return _fail(f"Failed to parse calibration or UV inputs: {exc}")

    # 1. Exact skew-ray closest midpoint in RM65 base frame
    o1, d1 = pixel_to_base_ray(uv1_arr, K1, dist1, T_bc1)
    o2, d2 = pixel_to_base_ray(uv2_arr, K2, dist2, T_bc2)

    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = 1.0 - b * b
    if denom < 1e-8:
        return _fail("Camera rays are nearly parallel; cannot triangulate reliably")

    s = (b * e - d) / denom
    t = (e - b * d) / denom
    if s <= 0.02 or t <= 0.02:
        return _fail(f"Triangulated point lies behind camera (depth s={s:.3f}m, t={t:.3f}m)")

    p1 = o1 + s * d1
    p2 = o2 + t * d2
    p_mid = 0.5 * (p1 + p2)
    ray_gap_mm = float(np.linalg.norm(p1 - p2) * 1000.0)
    ray_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, b)))))

    # 2. Cross-verification via OpenCV linear DLT (cv2.triangulatePoints) on undistorted normalized coords
    u1_norm = cv2.undistortPoints(uv1_arr.reshape(1, 1, 2), K1, dist1).reshape(2, 1)
    u2_norm = cv2.undistortPoints(uv2_arr.reshape(1, 1, 2), K2, dist2).reshape(2, 1)
    P1_norm = T_cb1[:3, :4]
    P2_norm = T_cb2[:3, :4]
    X_homog = cv2.triangulatePoints(P1_norm, P2_norm, u1_norm, u2_norm)
    w_h = float(X_homog[3, 0])
    if abs(w_h) < 1e-12:
        p_dlt = p_mid.copy()
    else:
        p_dlt = (X_homog[:3, 0] / w_h).astype(np.float64)
    dlt_diff_mm = float(np.linalg.norm(p_mid - p_dlt) * 1000.0)

    # 3. Reproject p_mid back into both cameras (with exact lens distortion)
    rvec1, _ = cv2.Rodrigues(T_cb1[:3, :3])
    tvec1 = T_cb1[:3, 3]
    rvec2, _ = cv2.Rodrigues(T_cb2[:3, :3])
    tvec2 = T_cb2[:3, 3]

    proj1, _ = cv2.projectPoints(p_mid.reshape(1, 1, 3), rvec1, tvec1, K1, dist1)
    proj2, _ = cv2.projectPoints(p_mid.reshape(1, 1, 3), rvec2, tvec2, K2, dist2)
    reproj_err_cam1_px = float(np.linalg.norm(proj1.reshape(2) - uv1_arr))
    reproj_err_cam2_px = float(np.linalg.norm(proj2.reshape(2) - uv2_arr))

    # 4. Safe side-grasp workspace verification & warning diagnostics
    in_ws, r_xy, z_m, ws_warn = _check_workspace(p_mid)
    warnings: List[str] = []
    if not in_ws:
        warnings.append(f"OUT OF SAFE WORKSPACE: {ws_warn}")
    if ray_gap_mm > 18.0:
        warnings.append(f"Large stereo ray gap ({ray_gap_mm:.1f} mm) - check matching clicks/calibration")
    if max(reproj_err_cam1_px, reproj_err_cam2_px) > 10.0:
        warnings.append(
            f"High reprojection residual (cam1={reproj_err_cam1_px:.1f}px, cam2={reproj_err_cam2_px:.1f}px)"
        )

    return {
        "ok": True,
        "xyz_base_m": [float(p_mid[0]), float(p_mid[1]), float(p_mid[2])],
        "xyz_dlt_m": [float(p_dlt[0]), float(p_dlt[1]), float(p_dlt[2])],
        "dlt_diff_mm": dlt_diff_mm,
        "ray_gap_mm": ray_gap_mm,
        "ray_angle_deg": ray_angle_deg,
        "reproj_err_cam1_px": reproj_err_cam1_px,
        "reproj_err_cam2_px": reproj_err_cam2_px,
        "r_xy_m": r_xy,
        "z_m": z_m,
        "in_workspace": bool(in_ws),
        "warning": " | ".join(warnings),
        "error": "",
    }


# ---------------------------------------------------------------------------
# FRESHIPPO 550 mL Transparent PET Bottle 2D Detector
# ---------------------------------------------------------------------------


def _ensure_uint8_rgb(img: np.ndarray, is_bgr: bool = False) -> np.ndarray:
    """Normalize input image to uint8 RGB (H, W, 3)."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0 + 1e-6:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if is_bgr:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


def _compute_vertical_edge_support(
    gray: np.ndarray,
    lx: int,
    ly: int,
    lw: int,
    lh: int,
) -> float:
    """
    Score vertical PET bottle silhouette & flute edge support directly above/below the waist label.
    Returns score in [0.0, 1.0].
    """
    h_img, w_img = gray.shape[:2]
    x0 = max(0, int(lx - 0.25 * lw))
    x1 = min(w_img, int(lx + 1.25 * lw))
    y0 = max(0, int(ly - 1.5 * lh))
    y1 = min(h_img, int(ly + 2.0 * lh))
    if (x1 - x0) < 10 or (y1 - y0) < 12:
        return 0.0

    roi = gray[y0:y1, x0:x1]
    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))

    # Exclude the opaque label interior band to focus on transparent bottle body flanks above & below
    rel_ly0 = max(0, ly - y0)
    rel_ly1 = min(y1 - y0, ly + lh - y0)
    mask_body = np.ones_like(gx, dtype=bool)
    mask_body[rel_ly0:rel_ly1, :] = False
    if not np.any(mask_body):
        return 0.0

    # Emphasize vertical strips near expected cylinder left/right edges (lx and lx+lw)
    flank_mask = np.zeros_like(mask_body)
    band_half = max(3, int(round(0.18 * lw)))
    left_c = lx - x0
    right_c = (lx + lw) - x0
    for c_col in (left_c, right_c):
        c0 = max(0, c_col - band_half)
        c1 = min(x1 - x0, c_col + band_half + 1)
        flank_mask[:, c0:c1] = True
    flank_body = mask_body & flank_mask
    if not np.any(flank_body):
        flank_body = mask_body

    gx_vals = gx[flank_body]
    gy_vals = gy[flank_body]
    vert_dom_ratio = float(np.mean((gx_vals > 14.0) & (gx_vals > 1.15 * gy_vals)))
    mean_gx = float(np.mean(gx_vals))

    # Map to [0, 1] smoothly
    s_ratio = min(1.0, vert_dom_ratio / 0.18)
    s_mag = min(1.0, mean_gx / 28.0)
    return float(0.60 * s_ratio + 0.40 * s_mag)


def detect_freshippo_bottle_2d(
    rgb_img: np.ndarray,
    is_bgr: bool = False,
) -> Dict[str, Any]:
    """
    Detect the FRESHIPPO 550 mL transparent PET bottle in an RGB (or BGR with is_bgr=True) image.

    Multi-cue pipeline:
      1. Primary cue (Mint-green waist label band, z ~ 95..143 mm):
         HSV mint-green segmentation + green-channel excess filter (rejects white/gray metal) +
         morphological closing across label text + geometry/solidity scoring.
      2. Secondary cue (Mint-green ribbed cap above label + vertical PET cylinder Sobel edges):
         Searches above each label candidate for a smaller mint-green cap (width ~ 0.48x label)
         and measures vertical flank edge support along the transparent PET cylinder to boost
         confidence and reject green background clutter.

    Returns dict:
      {found, body_center_uv, cap_uv, bbox, label_bbox, confidence, method, note}
    """
    empty_res: Dict[str, Any] = {
        "found": False,
        "body_center_uv": None,
        "cap_uv": None,
        "bbox": None,
        "label_bbox": None,
        "confidence": 0.0,
        "method": "none",
        "note": "",
    }
    if rgb_img is None or np.asarray(rgb_img).size == 0:
        empty_res["note"] = "Empty image"
        return empty_res

    rgb = _ensure_uint8_rgb(rgb_img, is_bgr=is_bgr)
    h_img, w_img = rgb.shape[:2]
    img_area = float(h_img * w_img)
    if h_img < 32 or w_img < 32:
        empty_res["note"] = f"Image too small ({w_img}x{h_img})"
        return empty_res

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Green-channel excess eliminates gray/white/silver reflections from robot arm & desk
    r_f = rgb[:, :, 0].astype(np.float32)
    g_f = rgb[:, :, 1].astype(np.float32)
    b_f = rgb[:, :, 2].astype(np.float32)
    g_excess = g_f - 0.5 * (r_f + b_f)

    # Primary mask: FRESHIPPO pale-to-medium mint-green waist label
    # Covers both real camera WB shifts and MuJoCo rendered label ([0.76,0.90,0.78] / [0.56,0.78,0.65]).
    # Requiring (G - R >= 8) and (G - B >= 5) cleanly rejects gray metal AND micro-cyan translucent PET/water!
    mint_hsv = cv2.inRange(hsv, np.array([38, 18, 60], dtype=np.uint8), np.array([88, 225, 255], dtype=np.uint8))
    label_chroma = ((g_excess >= 6.0) & ((g_f - r_f) >= 8.0) & ((g_f - b_f) >= 5.0)).astype(np.uint8) * 255
    label_mask = cv2.bitwise_and(mint_hsv, label_chroma)

    # Secondary mask: Slightly more saturated mint-teal cap ([0.40, 0.84, 0.67] in MuJoCo & real cap)
    cap_hsv = cv2.inRange(hsv, np.array([44, 36, 50], dtype=np.uint8), np.array([96, 255, 255], dtype=np.uint8))
    cap_chroma = ((g_excess >= 10.0) & ((g_f - r_f) >= 12.0) & ((g_f - b_f) >= 6.0)).astype(np.uint8) * 255
    cap_mask = cv2.bitwise_and(cap_hsv, cap_chroma)

    # Morphological cleanup (scale kernel gently for higher-res frames)
    k_scale = max(1, int(round(min(w_img, h_img) / 480.0)))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_scale + 1, 2 * k_scale + 1))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * k_scale + 1, 6 * k_scale + 1))
    label_clean = cv2.morphologyEx(label_mask, cv2.MORPH_OPEN, k_open)
    label_clean = cv2.morphologyEx(label_clean, cv2.MORPH_CLOSE, k_close)

    cap_clean = cv2.morphologyEx(cap_mask, cv2.MORPH_OPEN, k_open)
    cap_clean = cv2.morphologyEx(cap_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * k_scale + 1, 4 * k_scale + 1)))

    contours, _ = cv2.findContours(label_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_label_area = max(140.0, 0.00055 * img_area)
    max_label_area = 0.22 * img_area

    best_cand: Optional[Dict[str, Any]] = None

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_label_area or area > max_label_area:
            continue

        lx, ly, lw, lh = cv2.boundingRect(cnt)
        if lw < 12 or lh < 10:
            continue

        aspect = float(lw) / max(float(lh), 1.0)
        if not (0.45 <= aspect <= 3.2):
            continue

        hull = cv2.convexHull(cnt)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = area / hull_area
        fill_ratio = area / float(lw * lh)
        if solidity < 0.48 or fill_ratio < 0.36:
            continue

        # Sub-pixel centroid from moments
        M = cv2.moments(cnt)
        if M["m00"] > 1e-6:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = float(lx + 0.5 * lw)
            cy = float(ly + 0.5 * lh)

        # Label intrinsic score: ideal waist label cylinder band has aspect ~1.30 (62.8mm / 45mm)
        aspect_score = math.exp(-((math.log(max(aspect, 1e-3) / 1.32)) ** 2) / (2.0 * 0.52 ** 2))
        shape_score = 0.45 * aspect_score + 0.30 * min(1.0, solidity / 0.85) + 0.25 * min(1.0, fill_ratio / 0.72)

        # Hue cleanliness inside candidate bbox (prefer true mint-green H in [52, 92])
        roi_hsv = hsv[ly : ly + lh, lx : lx + lw]
        roi_m = label_clean[ly : ly + lh, lx : lx + lw] > 0
        if np.any(roi_m):
            med_h = float(np.median(roi_hsv[:, :, 0][roi_m]))
            hue_score = math.exp(-((med_h - 70.0) ** 2) / (2.0 * 22.0 ** 2))
        else:
            hue_score = 0.5
        label_score = 0.72 * shape_score + 0.28 * hue_score

        # Secondary Cue 1: Search directly above waist label for mint-green bottle cap
        # Geometry: cap is ~2.1 * lh above label center, width ~0.49 * lw
        cap_uv: Optional[List[float]] = None
        cap_bbox: Optional[Tuple[int, int, int, int]] = None
        cap_score = 0.0

        roi_x0 = max(0, int(round(cx - 0.85 * lw)))
        roi_x1 = min(w_img, int(round(cx + 0.85 * lw)))
        roi_y0 = max(0, int(round(ly - 3.8 * lh)))
        roi_y1 = max(0, int(round(ly - 0.15 * lh)))

        if (roi_x1 - roi_x0) >= 8 and (roi_y1 - roi_y0) >= 8:
            cap_roi = cap_clean[roi_y0:roi_y1, roi_x0:roi_x1]
            cap_cnts, _ = cv2.findContours(cap_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cc in cap_cnts:
                c_area = float(cv2.contourArea(cc))
                if c_area < max(28.0, 0.035 * area) or c_area > 0.70 * area:
                    continue
                rx, ry, cw, ch = cv2.boundingRect(cc)
                gx_c = roi_x0 + rx
                gy_c = roi_y0 + ry
                w_ratio = float(cw) / max(float(lw), 1.0)
                if not (0.20 <= w_ratio <= 0.88):
                    continue
                cM = cv2.moments(cc)
                if cM["m00"] > 1e-6:
                    ccx = roi_x0 + float(cM["m10"] / cM["m00"])
                    ccy = roi_y0 + float(cM["m01"] / cM["m00"])
                else:
                    ccx = gx_c + 0.5 * cw
                    ccy = gy_c + 0.5 * ch
                dx_norm = abs(ccx - cx) / max(float(lw), 1.0)
                dy_norm = (cy - ccy) / max(float(lh), 1.0)
                if dx_norm > 0.50 or dy_norm < 0.60 or dy_norm > 4.2:
                    continue

                align_s = math.exp(-(dx_norm ** 2) / (2.0 * 0.22 ** 2))
                width_s = math.exp(-((w_ratio - 0.50) ** 2) / (2.0 * 0.20 ** 2))
                dist_s = math.exp(-((dy_norm - 2.10) ** 2) / (2.0 * 1.05 ** 2))
                sc = 0.45 * align_s + 0.30 * width_s + 0.25 * dist_s
                if sc > cap_score:
                    cap_score = float(sc)
                    cap_uv = [float(ccx), float(ccy)]
                    cap_bbox = (int(gx_c), int(gy_c), int(cw), int(ch))

        # Secondary Cue 2: Vertical PET cylinder / flute edges
        edge_score = _compute_vertical_edge_support(gray, lx, ly, lw, lh)

        # Combine cues into calibrated confidence in [0, 1]
        total_conf = float(min(0.99, 0.46 * label_score + 0.34 * cap_score + 0.20 * edge_score))

        # Reject weak isolated green background blobs that have neither cap nor cylinder edge support
        if cap_uv is None and edge_score < 0.12 and label_score < 0.62:
            continue

        # Construct outer bottle bounding box
        if cap_bbox is not None:
            bx0 = min(lx, cap_bbox[0])
            by0 = cap_bbox[1]
            bx1 = max(lx + lw, cap_bbox[0] + cap_bbox[2])
            # Estimate bottle base below label (~1.9x label height below label bottom, clamped)
            by1 = min(h_img - 1, int(round(ly + lh + 1.85 * lh)))
            bbox = [int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0)]
        else:
            bbox = [int(lx), int(ly), int(lw), int(lh)]

        cues = ["mint_label"]
        if cap_uv is not None:
            cues.append("cap")
        if edge_score >= 0.20:
            cues.append("edges")

        cand = {
            "found": True,
            "body_center_uv": [float(cx), float(cy)],
            "cap_uv": cap_uv,
            "bbox": bbox,
            "label_bbox": [int(lx), int(ly), int(lw), int(lh)],
            "confidence": round(total_conf, 4),
            "method": "+".join(cues),
            "note": (
                f"label_score={label_score:.2f}, cap_score={cap_score:.2f}, "
                f"edge_score={edge_score:.2f}, aspect={aspect:.2f}"
            ),
        }
        if best_cand is None or cand["confidence"] > best_cand["confidence"]:
            best_cand = cand

    if best_cand is not None and best_cand["confidence"] >= 0.28:
        return best_cand

    # Fallback: If waist label is occluded, check for strong mint-green cap with vertical PET edges below
    cap_cnts_all, _ = cv2.findContours(cap_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_fb: Optional[Dict[str, Any]] = None
    for cc in cap_cnts_all:
        c_area = float(cv2.contourArea(cc))
        if c_area < max(45.0, 0.00018 * img_area) or c_area > 0.04 * img_area:
            continue
        cx_b, cy_b, cw, ch = cv2.boundingRect(cc)
        c_asp = float(cw) / max(float(ch), 1.0)
        if not (0.75 <= c_asp <= 2.8):
            continue
        # Estimate virtual label position below cap (label center ~ 4.4 * ch below cap center)
        est_lw = int(round(cw * 2.0))
        est_lh = int(round(ch * 2.1))
        est_lx = max(0, int(round(cx_b + 0.5 * cw - 0.5 * est_lw)))
        est_ly = min(h_img - est_lh - 1, int(round(cy_b + 3.2 * ch)))
        if est_ly <= cy_b + ch:
            continue
        e_score = _compute_vertical_edge_support(gray, est_lx, est_ly, est_lw, est_lh)
        if e_score < 0.35:
            continue
        fb_conf = round(min(0.62, 0.22 + 0.40 * e_score), 4)
        cap_center = [float(cx_b + 0.5 * cw), float(cy_b + 0.5 * ch)]
        body_est = [float(cx_b + 0.5 * cw), float(est_ly + 0.5 * est_lh)]
        cand_fb = {
            "found": True,
            "body_center_uv": body_est,
            "cap_uv": cap_center,
            "bbox": [est_lx, cy_b, est_lw, min(h_img - cy_b - 1, int(round(est_ly + 2.5 * est_lh - cy_b)))],
            "label_bbox": None,
            "confidence": fb_conf,
            "method": "cap_edge_fallback",
            "note": f"Waist label occluded; estimated body from mint cap + PET edges (edge_score={e_score:.2f})",
        }
        if best_fb is None or cand_fb["confidence"] > best_fb["confidence"]:
            best_fb = cand_fb

    if best_fb is not None:
        return best_fb

    empty_res["note"] = "No FRESHIPPO mint-green bottle label or cap candidate detected"
    return empty_res


# ---------------------------------------------------------------------------
# End-to-End Dual-View 3D Bottle Localization
# ---------------------------------------------------------------------------


def locate_bottle_3d_dual_view(
    rgb_cam1: Optional[np.ndarray],
    rgb_cam2: Optional[np.ndarray],
    calib: Dict[str, Any],
    manual_uv1: Optional[Sequence[float]] = None,
    manual_uv2: Optional[Sequence[float]] = None,
    target_z_override_m: Optional[float] = None,
    is_bgr: bool = False,
) -> Dict[str, Any]:
    """
    Locate the FRESHIPPO 550 mL bottle in 3D RM65 base coordinates from dual Astra RGB frames.

    Supports:
      - Automatic 2D detection on both cameras (source="auto")
      - Click-to-lock manual UV override on both cameras (source="manual")
      - Hybrid override on one camera + auto on the other (source="hybrid")
      - Optional target_z_override_m to lock grasp height (e.g., 0.120 m waist label center)
    """
    if manual_uv1 is not None and manual_uv2 is not None:
        source = "manual"
    elif manual_uv1 is None and manual_uv2 is None:
        source = "auto"
    else:
        source = "hybrid"

    if manual_uv1 is not None:
        uv1: Optional[List[float]] = [float(manual_uv1[0]), float(manual_uv1[1])]
        cam1_det: Dict[str, Any] = {
            "found": True,
            "body_center_uv": uv1,
            "cap_uv": None,
            "bbox": None,
            "label_bbox": None,
            "confidence": 1.0,
            "method": "manual",
            "note": "Manual click-to-lock override",
        }
    else:
        cam1_det = detect_freshippo_bottle_2d(rgb_cam1, is_bgr=is_bgr) if rgb_cam1 is not None else {
            "found": False,
            "body_center_uv": None,
            "cap_uv": None,
            "bbox": None,
            "label_bbox": None,
            "confidence": 0.0,
            "method": "none",
            "note": "Cam1 image is None",
        }
        uv1 = cam1_det["body_center_uv"] if cam1_det["found"] else None

    if manual_uv2 is not None:
        uv2: Optional[List[float]] = [float(manual_uv2[0]), float(manual_uv2[1])]
        cam2_det: Dict[str, Any] = {
            "found": True,
            "body_center_uv": uv2,
            "cap_uv": None,
            "bbox": None,
            "label_bbox": None,
            "confidence": 1.0,
            "method": "manual",
            "note": "Manual click-to-lock override",
        }
    else:
        cam2_det = detect_freshippo_bottle_2d(rgb_cam2, is_bgr=is_bgr) if rgb_cam2 is not None else {
            "found": False,
            "body_center_uv": None,
            "cap_uv": None,
            "bbox": None,
            "label_bbox": None,
            "confidence": 0.0,
            "method": "none",
            "note": "Cam2 image is None",
        }
        uv2 = cam2_det["body_center_uv"] if cam2_det["found"] else None

    if uv1 is None or uv2 is None:
        missing = []
        if uv1 is None:
            missing.append(f"Cam1 ({cam1_det.get('note', 'not found')})")
        if uv2 is None:
            missing.append(f"Cam2 ({cam2_det.get('note', 'not found')})")
        msg = "Bottle 2D detection incomplete: " + "; ".join(missing)
        return {
            "ok": False,
            "xyz_base_m": None,
            "xyz_raw_base_m": None,
            "cap_xyz_base_m": None,
            "ray_gap_mm": None,
            "reproj_err_cam1_px": None,
            "reproj_err_cam2_px": None,
            "cam1_uv": uv1,
            "cam2_uv": uv2,
            "cam1_det": cam1_det,
            "cam2_det": cam2_det,
            "in_workspace": False,
            "source": source,
            "warning": msg,
            "error": msg,
        }

    tri = triangulate_dual_view(uv1, uv2, calib)
    if not tri["ok"]:
        return {
            "ok": False,
            "xyz_base_m": None,
            "xyz_raw_base_m": None,
            "cap_xyz_base_m": None,
            "ray_gap_mm": tri.get("ray_gap_mm"),
            "reproj_err_cam1_px": tri.get("reproj_err_cam1_px"),
            "reproj_err_cam2_px": tri.get("reproj_err_cam2_px"),
            "cam1_uv": uv1,
            "cam2_uv": uv2,
            "cam1_det": cam1_det,
            "cam2_det": cam2_det,
            "in_workspace": False,
            "source": source,
            "warning": tri.get("warning", ""),
            "error": tri.get("error", "Triangulation failed"),
        }

    xyz_raw = list(tri["xyz_base_m"])
    xyz_final = list(xyz_raw)
    warnings: List[str] = []

    if target_z_override_m is not None:
        xyz_final[2] = float(target_z_override_m)
        in_ws, _r_xy, _z_m, ws_warn = _check_workspace(xyz_final)
        if not in_ws:
            warnings.append(f"OUT OF SAFE WORKSPACE (with z_override): {ws_warn}")
        if tri["ray_gap_mm"] > 18.0:
            warnings.append(f"Large stereo ray gap ({tri['ray_gap_mm']:.1f} mm)")
    else:
        in_ws = bool(tri["in_workspace"])
        if tri.get("warning"):
            warnings.append(tri["warning"])

    # Optional bonus: triangulate cap 3D center when both views detected the mint cap
    cap_xyz_base: Optional[List[float]] = None
    if cam1_det.get("cap_uv") is not None and cam2_det.get("cap_uv") is not None:
        tri_cap = triangulate_dual_view(cam1_det["cap_uv"], cam2_det["cap_uv"], calib)
        if tri_cap.get("ok"):
            cap_xyz_base = tri_cap["xyz_base_m"]

    return {
        "ok": True,
        "xyz_base_m": xyz_final,
        "xyz_raw_base_m": xyz_raw,
        "cap_xyz_base_m": cap_xyz_base,
        "ray_gap_mm": tri["ray_gap_mm"],
        "reproj_err_cam1_px": tri["reproj_err_cam1_px"],
        "reproj_err_cam2_px": tri["reproj_err_cam2_px"],
        "cam1_uv": uv1,
        "cam2_uv": uv2,
        "cam1_det": cam1_det,
        "cam2_det": cam2_det,
        "in_workspace": bool(in_ws),
        "source": source,
        "warning": " | ".join(warnings),
        "error": "",
    }


# ---------------------------------------------------------------------------
# Clean HUD Detection Overlay Renderer
# ---------------------------------------------------------------------------


def _draw_corner_box(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw sleek corner-bracket HUD bounding box."""
    x2, y2 = x + w, y + h
    seg = max(8, min(22, int(0.22 * min(w, h))))
    # Thin full rectangle + bold corner brackets
    cv2.rectangle(canvas, (x, y), (x2, y2), color, 1, cv2.LINE_AA)
    corners = [
        ((x, y), (x + seg, y), (x, y + seg)),
        ((x2, y), (x2 - seg, y), (x2, y + seg)),
        ((x, y2), (x + seg, y2), (x, y2 - seg)),
        ((x2, y2), (x2 - seg, y2), (x2, y2 - seg)),
    ]
    for p0, p1, p2 in corners:
        cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)
        cv2.line(canvas, p0, p2, color, thickness, cv2.LINE_AA)


def _draw_crosshair(
    canvas: np.ndarray,
    u: float,
    v: float,
    color: Tuple[int, int, int],
    radius: int = 12,
) -> None:
    cx, cy = int(round(u)), int(round(v))
    gap = max(4, radius // 3)
    arm = radius + 6
    cv2.circle(canvas, (cx, cy), radius, color, 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(canvas, (cx - arm, cy), (cx - gap, cy), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx + gap, cy), (cx + arm, cy), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - arm), (cx, cy - gap), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy + gap), (cx, cy + arm), color, 2, cv2.LINE_AA)


def _draw_pill_text(
    canvas: np.ndarray,
    text: str,
    org: Tuple[int, int],
    fg_color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int] = (14, 18, 24),
    scale: float = 0.50,
) -> None:
    ascii_txt = text.encode("ascii", errors="replace").decode("ascii")
    if not ascii_txt:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(ascii_txt, font, scale, 1)
    h_img, w_img = canvas.shape[:2]
    x = max(4, min(w_img - tw - 10, int(org[0])))
    y = max(th + 8, min(h_img - baseline - 6, int(org[1])))
    cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 4, y + baseline + 3), bg_color, -1)
    cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 4, y + baseline + 3), fg_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, ascii_txt, (x, y), font, scale, fg_color, 1, cv2.LINE_AA)


def draw_detection_overlay(
    rgb_img: np.ndarray,
    det_or_uv: Optional[Union[Dict[str, Any], Sequence[float]]],
    label_text: str = "",
    color: Tuple[int, int, int] = (16, 215, 160),
) -> np.ndarray:
    """
    Render clean HUD crosshair, bounding box, cap marker, and status badge onto a copy of rgb_img.

    Args:
      rgb_img    : (H, W, 3) uint8 image (not modified in place).
      det_or_uv  : Dict from detect_freshippo_bottle_2d(), OR 2-element (u, v) sequence, OR None.
      label_text : Optional HUD header / badge text (ASCII recommended for OpenCV font).
      color      : Primary HUD accent RGB tuple, default (16, 215, 160).

    Returns:
      Annotated copy of rgb_img.
    """
    out = np.array(rgb_img, copy=True)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    c_main = (int(color[0]), int(color[1]), int(color[2]))
    c_cap = (90, 230, 255)
    c_warn = (245, 145, 50)

    if label_text:
        _draw_pill_text(out, label_text, (10, 24), c_main)

    if det_or_uv is None:
        return out

    if isinstance(det_or_uv, dict):
        found = bool(det_or_uv.get("found", False))
        uv = det_or_uv.get("body_center_uv")
        cap_uv = det_or_uv.get("cap_uv")
        bbox = det_or_uv.get("bbox")
        label_bbox = det_or_uv.get("label_bbox")
        conf = float(det_or_uv.get("confidence", 0.0))
        method = str(det_or_uv.get("method", ""))

        if not found or uv is None:
            _draw_pill_text(out, "NO BOTTLE DETECTED", (10, 52), c_warn)
            return out

        if bbox is not None and len(bbox) == 4:
            _draw_corner_box(out, int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]), c_main, thickness=2)
        if label_bbox is not None and len(label_bbox) == 4 and label_bbox != bbox:
            lx, ly, lw, lh = [int(v) for v in label_bbox]
            cv2.rectangle(out, (lx, ly), (lx + lw, ly + lh), (160, 255, 210), 1, cv2.LINE_AA)

        if cap_uv is not None and len(cap_uv) == 2:
            p_body = (int(round(uv[0])), int(round(uv[1])))
            p_cap = (int(round(cap_uv[0])), int(round(cap_uv[1])))
            cv2.line(out, p_body, p_cap, c_cap, 1, cv2.LINE_AA)
            cv2.drawMarker(out, p_cap, c_cap, cv2.MARKER_DIAMOND, 12, 2, cv2.LINE_AA)

        _draw_crosshair(out, float(uv[0]), float(uv[1]), c_main, radius=12)
        tag = f"BOTTLE {int(round(conf * 100))}% ({uv[0]:.0f},{uv[1]:.0f})"
        if method:
            tag += f" [{method}]"
        anchor_y = (int(bbox[1]) - 8) if (bbox is not None and len(bbox) == 4) else (int(round(uv[1])) - 20)
        anchor_x = int(bbox[0]) if (bbox is not None and len(bbox) == 4) else (int(round(uv[0])) - 50)
        _draw_pill_text(out, tag, (anchor_x, anchor_y), c_main, scale=0.45)
        return out

    # Plain (u, v) tuple/list/ndarray
    if len(det_or_uv) >= 2:
        u, v = float(det_or_uv[0]), float(det_or_uv[1])
        _draw_crosshair(out, u, v, c_main, radius=13)
        _draw_pill_text(out, f"LOCK ({u:.1f},{v:.1f})", (int(round(u)) + 16, int(round(v)) - 10), c_main, scale=0.46)
    return out


# ---------------------------------------------------------------------------
# Synthetic Bottle Renderer & Self-Test Suite
# ---------------------------------------------------------------------------


def _look_at_T_base_cam(cam_pos: Sequence[float], target: Sequence[float]) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= max(float(np.linalg.norm(z_axis)), 1e-12)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    T[:3, 3] = pos
    return T


def _project_pt(pt_3d: np.ndarray, K: np.ndarray, T_cb: np.ndarray) -> Tuple[float, float]:
    p_cam = T_cb[:3, :3] @ pt_3d + T_cb[:3, 3]
    u = float(K[0, 0] * (p_cam[0] / p_cam[2]) + K[0, 2])
    v = float(K[1, 1] * (p_cam[1] / p_cam[2]) + K[1, 2])
    return u, v


def _render_synthetic_freshippo_scene(
    bottle_base_xy: Tuple[float, float],
    K: np.ndarray,
    T_cb: np.ndarray,
    width: int = 640,
    height: int = 480,
    include_bottle: bool = True,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """
    Render a realistic synthetic 640x480 RGB image of the FRESHIPPO 550 mL bottle standing on
    a lab desk with distractors (gray robotic arm link + dark tray + blue cup).
    Returns (rgb_img, gt_label_uv, gt_cap_uv).
    """
    # Lab desk background (warm wood/beige top + darker lab backdrop)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[: height // 2, :] = (48, 52, 60)
    img[height // 2 :, :] = (168, 152, 134)

    # Add realistic clutter distractors: metallic gray robot arm + dark mat + blue block
    cv2.rectangle(img, (20, 40), (140, 230), (182, 185, 190), -1)  # White/gray RM65 link
    cv2.rectangle(img, (500, 260), (585, 365), (58, 92, 175), -1)  # Blue distractor cup
    cv2.rectangle(img, (40, 340), (130, 430), (42, 46, 52), -1)    # Black base plate

    bx, by = float(bottle_base_xy[0]), float(bottle_base_xy[1])
    p_bot = np.array([bx, by, 0.000], dtype=np.float64)
    p_lbl_lo = np.array([bx, by, 0.098], dtype=np.float64)
    p_lbl_mid = np.array([bx, by, 0.1205], dtype=np.float64)
    p_lbl_hi = np.array([bx, by, 0.143], dtype=np.float64)
    p_shldr = np.array([bx, by, 0.195], dtype=np.float64)
    p_cap_lo = np.array([bx, by, 0.206], dtype=np.float64)
    p_cap_mid = np.array([bx, by, 0.216], dtype=np.float64)
    p_cap_hi = np.array([bx, by, 0.226], dtype=np.float64)

    u_lbl, v_lbl = _project_pt(p_lbl_mid, K, T_cb)
    u_cap, v_cap = _project_pt(p_cap_mid, K, T_cb)

    if not include_bottle:
        return img, (u_lbl, v_lbl), (u_cap, v_cap)

    # Approximate pixel radii at bottle depth
    depth_m = float((T_cb[:3, :3] @ p_lbl_mid + T_cb[:3, 3])[2])
    fx = float(K[0, 0])
    r_body_px = max(12, int(round(0.0314 * fx / depth_m)))
    r_cap_px = max(6, int(round(0.0156 * fx / depth_m)))

    _, v_bot = _project_pt(p_bot, K, T_cb)
    _, v_lo = _project_pt(p_lbl_lo, K, T_cb)
    _, v_hi = _project_pt(p_lbl_hi, K, T_cb)
    _, v_sh = _project_pt(p_shldr, K, T_cb)
    _, v_clo = _project_pt(p_cap_lo, K, T_cb)
    _, v_chi = _project_pt(p_cap_hi, K, T_cb)

    cx = int(round(u_lbl))
    # 1. Translucent PET bottle cylinder + vertical refraction ribs
    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (cx - r_body_px, int(round(v_sh))),
        (cx + r_body_px, int(round(v_bot))),
        (206, 228, 224),
        -1,
    )
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0.0)
    # Crisp vertical PET silhouette flanks + internal vertical ribs
    for frac, col, th in [
        (-1.0, (235, 248, 245), 2),
        (+1.0, (235, 248, 245), 2),
        (-0.55, (190, 215, 210), 1),
        (0.0, (220, 238, 235), 1),
        (+0.55, (190, 215, 210), 1),
    ]:
        x_rib = int(round(cx + frac * r_body_px))
        cv2.line(img, (x_rib, int(round(v_sh))), (x_rib, int(round(v_bot))), col, th, cv2.LINE_AA)

    # 2. Opaque mint-green FRESHIPPO waist label (matches MuJoCo [0.76,0.90,0.78] + darker center stripe)
    cv2.rectangle(
        img,
        (cx - r_body_px, int(round(v_hi))),
        (cx + r_body_px, int(round(v_lo))),
        (188, 228, 195),
        -1,
    )
    # Central darker mint-green band + white lettering mimic
    v_band_h = max(2, int(round(0.18 * (v_lo - v_hi))))
    cv2.rectangle(
        img,
        (cx - r_body_px, int(round(v_lbl)) - v_band_h),
        (cx + r_body_px, int(round(v_lbl)) + v_band_h),
        (132, 194, 158),
        -1,
    )
    cv2.putText(
        img,
        "FRESH",
        (cx - r_body_px + 4, int(round(v_lbl)) + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (240, 250, 244),
        1,
        cv2.LINE_AA,
    )

    # 3. Mint-green ribbed cap (matches MuJoCo [0.40, 0.84, 0.67])
    cx_cap = int(round(u_cap))
    cv2.rectangle(
        img,
        (cx_cap - r_cap_px, int(round(v_chi))),
        (cx_cap + r_cap_px, int(round(v_clo))),
        (98, 212, 168),
        -1,
    )
    cv2.rectangle(
        img,
        (cx_cap - r_cap_px, int(round(v_chi))),
        (cx_cap + r_cap_px, int(round(v_clo))),
        (72, 170, 134),
        1,
    )

    return img, (u_lbl, v_lbl), (u_cap, v_cap)


def run_selftest() -> int:
    """Run comprehensive self-test for triangulation, 2D FRESHIPPO detector, and end-to-end 3D locator."""
    rng = np.random.default_rng(202605)
    width, height = 640, 480
    K, dist = default_astra_intrinsics(width, height, fovy_deg=49.5)

    # Virtual dual-Astra calibration (~78 deg cross-angle)
    ws_target = np.array([-0.50, 0.00, 0.14], dtype=np.float64)
    T_bc1 = _look_at_T_base_cam([-0.08, -0.38, 0.40], ws_target)
    T_bc2 = _look_at_T_base_cam([-0.08, +0.38, 0.40], ws_target)
    T_cb1 = _invert_se3(T_bc1)
    T_cb2 = _invert_se3(T_bc2)

    calib = {
        "schema_version": "1.0",
        "ok": True,
        "cam1": {"K": K.tolist(), "dist": dist.tolist(), "T_base_cam": T_bc1.tolist(), "T_cam_base": T_cb1.tolist()},
        "cam2": {"K": K.tolist(), "dist": dist.tolist(), "T_base_cam": T_bc2.tolist(), "T_cam_base": T_cb2.tolist()},
    }

    # Test 1: Stereo triangulation precision (< 1.0 mm) + workspace checks
    test_pts = [
        (np.array([-0.50,  0.00, 0.12]), True),
        (np.array([-0.46,  0.08, 0.15]), True),
        (np.array([-0.56, -0.09, 0.12]), True),
        (np.array([-0.43, -0.05, 0.22]), True),
        (np.array([-0.58,  0.05, 0.08]), True),
        (np.array([-0.75,  0.00, 0.12]), False),  # Outside safe reach (r_xy=0.75 > 0.62)
        (np.array([-0.50,  0.00, 0.02]), False),  # Too low (z=0.02 < 0.05)
    ]
    exact_errs_mm: List[float] = []
    noisy_errs_mm: List[float] = []
    dlt_diffs_mm: List[float] = []

    for pt, expected_ws in test_pts:
        uv1 = _project_pt(pt, K, T_cb1)
        uv2 = _project_pt(pt, K, T_cb2)
        res_exact = triangulate_dual_view(uv1, uv2, calib)
        assert res_exact["ok"], f"Exact triangulation failed: {res_exact['error']}"
        err_exact = float(np.linalg.norm(np.asarray(res_exact["xyz_base_m"]) - pt) * 1000.0)
        exact_errs_mm.append(err_exact)
        dlt_diffs_mm.append(float(res_exact["dlt_diff_mm"]))
        assert res_exact["in_workspace"] == expected_ws, f"Workspace check mismatch for {pt}: got {res_exact['in_workspace']}"
        if not expected_ws:
            assert "OUT OF SAFE WORKSPACE" in res_exact["warning"]

        # Add small sub-pixel noise (+-0.35 px)
        uv1_n = (uv1[0] + float(rng.normal(0.0, 0.30)), uv1[1] + float(rng.normal(0.0, 0.30)))
        uv2_n = (uv2[0] + float(rng.normal(0.0, 0.30)), uv2[1] + float(rng.normal(0.0, 0.30)))
        res_noisy = triangulate_dual_view(uv1_n, uv2_n, calib)
        assert res_noisy["ok"]
        err_noisy = float(np.linalg.norm(np.asarray(res_noisy["xyz_base_m"]) - pt) * 1000.0)
        noisy_errs_mm.append(err_noisy)

    max_exact = max(exact_errs_mm)
    rms_noisy = float(np.sqrt(np.mean(np.square(noisy_errs_mm))))
    max_dlt_diff = max(dlt_diffs_mm)
    print(
        f"[SELFTEST] Triangulation: max_exact_err={max_exact:.6f} mm | "
        f"noisy_rms_err={rms_noisy:.4f} mm | max_DLT_diff={max_dlt_diff:.6f} mm"
    )
    assert max_exact < 0.01, f"Exact triangulation error too large: {max_exact:.4f} mm"
    assert rms_noisy < 1.0, f"Noisy triangulation RMS error {rms_noisy:.4f} >= 1.0 mm"
    assert max_dlt_diff < 0.05, f"DLT vs skew-ray discrepancy too large: {max_dlt_diff:.4f} mm"

    # Test 2: 2D FRESHIPPO bottle detector on synthetic rendered bottle views + negative clutter frame
    gt_bottle_xy = (-0.51, 0.04)
    gt_waist_xyz = np.array([gt_bottle_xy[0], gt_bottle_xy[1], 0.1205], dtype=np.float64)
    img1, gt_uv1, gt_cap1 = _render_synthetic_freshippo_scene(gt_bottle_xy, K, T_cb1, include_bottle=True)
    img2, gt_uv2, gt_cap2 = _render_synthetic_freshippo_scene(gt_bottle_xy, K, T_cb2, include_bottle=True)
    img_neg, _, _ = _render_synthetic_freshippo_scene(gt_bottle_xy, K, T_cb1, include_bottle=False)

    det1 = detect_freshippo_bottle_2d(img1)
    det2 = detect_freshippo_bottle_2d(img2)
    det_neg = detect_freshippo_bottle_2d(img_neg)

    assert det1["found"], f"Cam1 bottle detector missed synthetic bottle: {det1}"
    assert det2["found"], f"Cam2 bottle detector missed synthetic bottle: {det2}"
    assert not det_neg["found"], f"Negative clutter frame triggered false positive: {det_neg}"

    px_err1 = float(np.linalg.norm(np.asarray(det1["body_center_uv"]) - np.asarray(gt_uv1)))
    px_err2 = float(np.linalg.norm(np.asarray(det2["body_center_uv"]) - np.asarray(gt_uv2)))
    cap_err1 = float(np.linalg.norm(np.asarray(det1["cap_uv"]) - np.asarray(gt_cap1))) if det1["cap_uv"] else 999.0
    cap_err2 = float(np.linalg.norm(np.asarray(det2["cap_uv"]) - np.asarray(gt_cap2))) if det2["cap_uv"] else 999.0

    print(
        f"[SELFTEST] 2D FRESHIPPO Detector:\n"
        f"  Cam1: found={det1['found']} conf={det1['confidence']:.3f} method={det1['method']} "
        f"body_err={px_err1:.2f}px cap_err={cap_err1:.2f}px\n"
        f"  Cam2: found={det2['found']} conf={det2['confidence']:.3f} method={det2['method']} "
        f"body_err={px_err2:.2f}px cap_err={cap_err2:.2f}px\n"
        f"  Negative clutter frame: found={det_neg['found']} (expected False)"
    )
    assert px_err1 < 4.0 and px_err2 < 4.0, f"Body pixel error too high: {px_err1:.2f}, {px_err2:.2f}"
    assert cap_err1 < 5.0 and cap_err2 < 5.0, f"Cap pixel error too high: {cap_err1:.2f}, {cap_err2:.2f}"
    assert det1["confidence"] >= 0.65 and det2["confidence"] >= 0.65

    # Test 3: End-to-end locate_bottle_3d_dual_view (auto, manual, hybrid, z-override) + HUD overlay
    loc_auto = locate_bottle_3d_dual_view(img1, img2, calib)
    assert loc_auto["ok"] and loc_auto["source"] == "auto" and loc_auto["in_workspace"]
    auto_3d_err_mm = float(np.linalg.norm(np.asarray(loc_auto["xyz_base_m"]) - gt_waist_xyz) * 1000.0)
    print(
        f"[SELFTEST] End-to-End Auto 3D Locator: xyz={[round(v, 4) for v in loc_auto['xyz_base_m']]} | "
        f"3D_err={auto_3d_err_mm:.2f} mm | ray_gap={loc_auto['ray_gap_mm']:.2f} mm | "
        f"cap_xyz={[round(v, 4) for v in loc_auto['cap_xyz_base_m']] if loc_auto['cap_xyz_base_m'] else None}"
    )
    assert auto_3d_err_mm < 5.0, f"Auto 3D error too large: {auto_3d_err_mm:.2f} mm"

    loc_manual = locate_bottle_3d_dual_view(None, None, calib, manual_uv1=gt_uv1, manual_uv2=gt_uv2)
    assert loc_manual["ok"] and loc_manual["source"] == "manual"
    manual_3d_err_mm = float(np.linalg.norm(np.asarray(loc_manual["xyz_base_m"]) - gt_waist_xyz) * 1000.0)
    assert manual_3d_err_mm < 0.05

    loc_hybrid = locate_bottle_3d_dual_view(img1, img2, calib, manual_uv1=gt_uv1, target_z_override_m=0.125)
    assert loc_hybrid["ok"] and loc_hybrid["source"] == "hybrid"
    assert abs(loc_hybrid["xyz_base_m"][2] - 0.125) < 1e-9

    vis1 = draw_detection_overlay(img1, det1, label_text="CAM1 AUTO")
    vis2 = draw_detection_overlay(img2, gt_uv2, label_text="CAM2 MANUAL")
    assert vis1.shape == img1.shape and vis1.dtype == np.uint8
    assert vis2.shape == img2.shape and vis2.dtype == np.uint8
    print(
        f"[SELFTEST] Manual ({manual_3d_err_mm:.4f} mm), Hybrid+Z-Override, and HUD Overlay: PASS"
    )

    # Test 4: Camera scanner safety check (must return a list without crashing even with 0 cameras)
    cams = scan_available_cameras(max_idx=2)
    assert isinstance(cams, list)
    print(f"[SELFTEST] scan_available_cameras(max_idx=2): returned {len(cams)} camera(s) safely")

    print("\n[SELFTEST PASSED] All dual_cam_bottle_locator checks succeeded!")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dual-Astra Pro Camera Scanner, Stereo Triangulation & FRESHIPPO 550 mL Bottle Locator"
    )
    ap.add_argument("--selftest", action="store_true", help="Run synthetic self-test (no hardware needed)")
    ap.add_argument("--scan", action="store_true", help="Scan available DirectShow cameras")
    ap.add_argument("--max-idx", type=int, default=6, help="Maximum camera index to probe for --scan")
    ap.add_argument("--calib", type=str, default=DEFAULT_CALIB_PATH, help="Calibration JSON file path")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    if args.scan:
        cams = scan_available_cameras(max_idx=args.max_idx)
        print(f"Found {len(cams)} available camera(s):")
        for c in cams:
            tag = " [ASTRA]" if c["is_astra"] else (" [INTEGRATED]" if c["is_integrated"] else "")
            print(f"  [{c['index']}] {c['name']}{tag} - {c['width']}x{c['height']} @ {c['fps']:.1f} FPS")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
