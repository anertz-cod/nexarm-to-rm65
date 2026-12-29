#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual External Orbbec Astra Pro Eye-to-Hand Calibration Suite
============================================================
Target Hardware:
  - RealMan RM65-BI 6-DOF Arm + BrainCo Revo 2 Basic LEFT Hand
  - 2x External Orbbec Astra Pro RGB Cameras (640x480 @ 30 FPS, nominal fovy = 49.5 deg)

Coordinate Convention (strictly enforced throughout):
  - RM65 Base Frame: Right-handed, meters (+Z up).
  - OpenCV Camera Frame: Right-handed, meters (+X right, +Y down, +Z forward optical axis).
  - T_base_cam (4x4): Maps 3D point in camera frame to RM65 base frame:
        P_base = R_bc @ P_cam + t_bc
        T_base_cam[:3, :3] = R_bc,  T_base_cam[:3, 3] = t_bc (camera center in base frame)
  - T_cam_base (4x4) = inv(T_base_cam): Maps P_base to P_cam (matches OpenCV solvePnP output):
        P_cam = R_cb @ P_base + t_cb

Supported Calibration Workflows:
  1. flange-pnp : Record N >= 6 non-coplanar RM65 flange 3D positions + dual-camera 2D clicks
                  -> solve T_base_cam1 & T_base_cam2 via PnP-RANSAC + Iterative refinement.
  2. board      : Calibrate camera intrinsics via chessboard + estimate dual-view board poses
                  + 3~4 corner robot touch Kabsch SVD -> compose T_base_cam1 & T_base_cam2.
  3. --selftest : Deterministic synthetic validation (no real robot or cameras required).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import math
import os
import socket
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIB_PATH: str = os.path.join(SCRIPT_DIR, "calibration", "dual_astra_handeye.json")

DEFAULT_IMG_WIDTH: int = 640
DEFAULT_IMG_HEIGHT: int = 480
ASTRA_NOMINAL_FOVY_DEG: float = 49.5

STEREO_MIN_CROSS_ANGLE_DEG: float = 35.0
STEREO_MAX_CROSS_ANGLE_DEG: float = 135.0


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _to_json_compatible(obj: Any) -> Any:
    """Recursively convert NumPy types to pure Python types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(v) for v in obj]
    return obj


def _make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 SE(3) homogeneous transform matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def _invert_se3(T: np.ndarray) -> np.ndarray:
    """Invert a 4x4 rigid SE(3) matrix using orthogonality of R."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def _pixel_to_ray_base(
    uv: Sequence[float],
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Undistort 2D pixel (u, v) and return (origin_base, unit_dir_base) in RM65 base frame."""
    pt = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
    undist = cv2.undistortPoints(pt, K, dist)
    xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    d_cam /= max(float(np.linalg.norm(d_cam)), 1e-12)
    R_bc = T_base_cam[:3, :3]
    o_base = T_base_cam[:3, 3].copy()
    d_base = R_bc @ d_cam
    d_base /= max(float(np.linalg.norm(d_base)), 1e-12)
    return o_base, d_base


def _triangulate_two_rays(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> Tuple[Optional[np.ndarray], float, bool]:
    """
    Closest midpoint between two 3D skew rays (o1 + s*d1, o2 + t*d2).
    Returns (midpoint_3d or None, ray_gap_m, in_front_of_both_cams).
    """
    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = 1.0 - b * b
    if denom < 1e-9:
        return None, float("inf"), False
    s = (b * e - d) / denom
    t = (e - b * d) / denom
    p1 = o1 + s * d1
    p2 = o2 + t * d2
    mid = 0.5 * (p1 + p2)
    gap = float(np.linalg.norm(p1 - p2))
    return mid, gap, bool(s > 0.0 and t > 0.0)


def _normalize_intrinsics(
    K: Optional[Any],
    dist: Optional[Any],
    img_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate or construct default pinhole intrinsics (K, dist)."""
    w, h = int(img_size[0]), int(img_size[1])
    K_def, dist_def = default_astra_intrinsics(width=w, height=h)
    K_arr = K_def if K is None else np.asarray(K, dtype=np.float64).reshape(3, 3)
    if dist is None:
        dist_arr = dist_def
    else:
        dist_arr = np.asarray(dist, dtype=np.float64).reshape(-1)
        if dist_arr.size == 0:
            dist_arr = dist_def
    return K_arr, dist_arr


# ---------------------------------------------------------------------------
# Public Calibration API
# ---------------------------------------------------------------------------


def default_astra_intrinsics(
    width: int = 640,
    height: int = 480,
    fovy_deg: float = ASTRA_NOMINAL_FOVY_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute nominal pinhole intrinsics for Orbbec Astra Pro RGB sensor.

    Orbbec Astra Pro RGB specs:
      - Nominal vertical FOV: 49.5 deg (horizontal FOV ~ 60 deg at 4:3 aspect)
      - Zero lens distortion default: [0, 0, 0, 0, 0]

    Returns:
      (K, dist) where K is (3, 3) float64 and dist is (5,) float64.
    """
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: width={w}, height={h}")
    if not (5.0 <= float(fovy_deg) <= 170.0):
        raise ValueError(f"Invalid fovy_deg={fovy_deg}; expected in [5, 170]")

    fy = (float(h) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    fx = fy  # Square pixels
    cx = float(w) / 2.0
    cy = float(h) / 2.0
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64)
    return K, dist


def solve_kabsch_rigid(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve optimal 3D rigid transformation (R, t) minimizing sum_i ||R @ p_src_i + t - p_dst_i||^2
    using Kabsch SVD with reflection guard (guarantees det(R) == +1).

    Args:
      pts_src: (N, 3) source 3D points (meters).
      pts_dst: (N, 3) destination 3D points (meters).

    Returns:
      (R, t, rmse_m):
        R      : (3, 3) proper rotation matrix (det(R) == +1)
        t      : (3,) translation vector (meters)
        rmse_m : float root-mean-square residual error (meters)
    """
    src = np.asarray(pts_src, dtype=np.float64)
    dst = np.asarray(pts_dst, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or dst.ndim != 2 or dst.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) arrays, got src={src.shape}, dst={dst.shape}")
    if src.shape[0] != dst.shape[0]:
        raise ValueError(f"Point count mismatch: src={src.shape[0]}, dst={dst.shape[0]}")
    if src.shape[0] < 3:
        raise ValueError(f"Kabsch SVD requires at least 3 points, got {src.shape[0]}")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Input point sets contain NaN or infinite values")

    c_src = np.mean(src, axis=0)
    c_dst = np.mean(dst, axis=0)
    X = src - c_src
    Y = dst - c_dst

    H = X.T @ Y
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Strict reflection guard: ensure proper right-handed rotation det(R) == +1
    if float(np.linalg.det(R)) < 0.0:
        Vt = Vt.copy()
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    t = c_dst - R @ c_src
    pred = (R @ src.T).T + t
    residuals = np.linalg.norm(pred - dst, axis=1)
    rmse_m = float(np.sqrt(np.mean(residuals ** 2)))
    return R, t, rmse_m


def solve_flange_pnp_camera(
    points_3d_base: Sequence[Sequence[float]],
    points_2d_px: Sequence[Sequence[float]],
    K: Optional[Any] = None,
    dist: Optional[Any] = None,
    img_size: Tuple[int, int] = (DEFAULT_IMG_WIDTH, DEFAULT_IMG_HEIGHT),
) -> Dict[str, Any]:
    """
    Solve eye-to-hand camera pose (T_base_cam, T_cam_base) from 3D RM65 base points and 2D pixels.

    Uses:
      - N >= 6: cv2.solvePnPRansac + cv2.solvePnP(SOLVEPNP_ITERATIVE, useExtrinsicGuess=True),
                cross-checked against SOLVEPNP_SQPNP + ITERATIVE on inliers for global optimality.
      - 4 <= N < 6: cv2.SOLVEPNP_SQPNP + cv2.SOLVEPNP_ITERATIVE refinement.

    Returns dict with keys:
      ok, T_base_cam (4x4 list), T_cam_base (4x4 list), K (3x3 list), dist (list),
      reproj_rmse_px, max_reproj_err_px, per_point_err_px, inliers_count, total_points, error.
    """
    def _fail(msg: str, total: int = 0) -> Dict[str, Any]:
        K_out, dist_out = _normalize_intrinsics(K, dist, img_size)
        return {
            "ok": False,
            "T_base_cam": None,
            "T_cam_base": None,
            "K": K_out.tolist(),
            "dist": dist_out.tolist(),
            "img_size": [int(img_size[0]), int(img_size[1])],
            "reproj_rmse_px": None,
            "max_reproj_err_px": None,
            "per_point_err_px": [],
            "inliers_count": 0,
            "total_points": int(total),
            "error": msg,
        }

    try:
        pts3d = np.asarray(points_3d_base, dtype=np.float64)
        pts2d = np.asarray(points_2d_px, dtype=np.float64)
    except Exception as exc:
        return _fail(f"Invalid point array input: {exc}")

    if pts3d.ndim != 2 or pts3d.shape[1] != 3:
        return _fail(f"points_3d_base must have shape (N, 3), got {pts3d.shape}")
    if pts2d.ndim != 2 or pts2d.shape[1] != 2:
        return _fail(f"points_2d_px must have shape (N, 2), got {pts2d.shape}")

    n_pts = int(pts3d.shape[0])
    if n_pts != int(pts2d.shape[0]):
        return _fail(f"Point count mismatch: 3D={n_pts}, 2D={pts2d.shape[0]}", total=n_pts)
    if n_pts < 4:
        return _fail(f"PnP requires at least 4 correspondences (recommend >= 6), got {n_pts}", total=n_pts)
    if not (np.all(np.isfinite(pts3d)) and np.all(np.isfinite(pts2d))):
        return _fail("Input correspondences contain NaN or infinite values", total=n_pts)

    # Check non-collinearity of 3D points
    centered = pts3d - np.mean(pts3d, axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    if sv[0] < 1e-6 or (sv[1] / max(sv[0], 1e-12)) < 1e-4:
        return _fail("3D calibration points are degenerate/collinear", total=n_pts)

    K_arr, dist_arr = _normalize_intrinsics(K, dist, img_size)
    pts3d_cv = np.ascontiguousarray(pts3d, dtype=np.float64)
    pts2d_cv = np.ascontiguousarray(pts2d, dtype=np.float64)

    def _eval_pose(
        rvec_c: np.ndarray,
        tvec_c: np.ndarray,
        subset_idx: np.ndarray,
    ) -> Tuple[float, np.ndarray, bool]:
        R_c, _ = cv2.Rodrigues(rvec_c)
        pts_cam = (R_c @ pts3d_cv[subset_idx].T).T + tvec_c.reshape(1, 3)
        all_front = bool(np.all(pts_cam[:, 2] > 0.02))
        proj, _ = cv2.projectPoints(pts3d_cv, rvec_c, tvec_c, K_arr, dist_arr)
        errs_all = np.linalg.norm(proj.reshape(-1, 2) - pts2d_cv, axis=1)
        sub_rmse = float(np.sqrt(np.mean(errs_all[subset_idx] ** 2)))
        return sub_rmse, errs_all, all_front

    best_rvec: Optional[np.ndarray] = None
    best_tvec: Optional[np.ndarray] = None
    best_inliers: np.ndarray = np.arange(n_pts, dtype=np.int64)
    best_sub_rmse = float("inf")

    # Stage 1: Initial pose estimation
    candidates: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    if n_pts >= 6:
        for reproj_thresh in (6.0, 12.0):
            try:
                ok_r, rv_r, tv_r, inl = cv2.solvePnPRansac(
                    pts3d_cv,
                    pts2d_cv,
                    K_arr,
                    dist_arr,
                    iterationsCount=500,
                    reprojectionError=reproj_thresh,
                    confidence=0.995,
                    flags=cv2.SOLVEPNP_EPNP,
                )
                if ok_r and inl is not None and len(inl) >= 4:
                    inl_idx = inl.reshape(-1).astype(np.int64)
                    candidates.append((rv_r, tv_r, inl_idx))
                    break
            except cv2.error:
                pass

    # Also test global SQPNP on full set (handles 4..N points & near-planar configurations cleanly)
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE):
        if flag == cv2.SOLVEPNP_EPNP and n_pts < 4:
            continue
        try:
            ok_s, rv_s, tv_s = cv2.solvePnP(pts3d_cv, pts2d_cv, K_arr, dist_arr, flags=flag)
            if ok_s:
                candidates.append((rv_s, tv_s, np.arange(n_pts, dtype=np.int64)))
        except cv2.error:
            pass

    if not candidates:
        return _fail("OpenCV solvePnP failed to converge on supplied correspondences", total=n_pts)

    # Stage 2: Refine each candidate with SOLVEPNP_ITERATIVE (Levenberg-Marquardt) on its inliers
    for rv_init, tv_init, inl_idx in candidates:
        try:
            ok_ref, rv_ref, tv_ref = cv2.solvePnP(
                pts3d_cv[inl_idx],
                pts2d_cv[inl_idx],
                K_arr,
                dist_arr,
                rvec=rv_init.copy(),
                tvec=tv_init.copy(),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok_ref:
                rv_ref, tv_ref = rv_init, tv_init
        except cv2.error:
            rv_ref, tv_ref = rv_init, tv_init

        sub_rmse, _errs_all, all_front = _eval_pose(rv_ref, tv_ref, inl_idx)
        if not all_front:
            continue

        # Also check SQPNP on the RANSAC inlier subset to avoid local minima
        if len(inl_idx) >= 4 and len(inl_idx) < n_pts:
            try:
                ok_sq, rv_sq, tv_sq = cv2.solvePnP(
                    pts3d_cv[inl_idx], pts2d_cv[inl_idx], K_arr, dist_arr, flags=cv2.SOLVEPNP_SQPNP
                )
                if ok_sq:
                    ok_sq2, rv_sq2, tv_sq2 = cv2.solvePnP(
                        pts3d_cv[inl_idx],
                        pts2d_cv[inl_idx],
                        K_arr,
                        dist_arr,
                        rvec=rv_sq,
                        tvec=tv_sq,
                        useExtrinsicGuess=True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok_sq2:
                        sq_rmse, _, sq_front = _eval_pose(rv_sq2, tv_sq2, inl_idx)
                        if sq_front and sq_rmse < sub_rmse:
                            rv_ref, tv_ref, sub_rmse = rv_sq2, tv_sq2, sq_rmse
            except cv2.error:
                pass

        # Prefer solutions with more inliers if RMSE is already tight (< 3.0 px), else lowest RMSE
        prefer = False
        if best_rvec is None:
            prefer = True
        elif len(inl_idx) > len(best_inliers) and sub_rmse < 3.0:
            prefer = True
        elif len(inl_idx) == len(best_inliers) and sub_rmse < best_sub_rmse:
            prefer = True
        elif best_sub_rmse > 5.0 and sub_rmse < best_sub_rmse:
            prefer = True

        if prefer:
            best_rvec = rv_ref
            best_tvec = tv_ref
            best_inliers = inl_idx
            best_sub_rmse = sub_rmse

    if best_rvec is None or best_tvec is None:
        return _fail("No valid camera pose found with points in front of camera (z_cam > 0)", total=n_pts)

    R_cb, _ = cv2.Rodrigues(best_rvec)
    t_cb = best_tvec.reshape(3)
    T_cam_base = _make_se3(R_cb, t_cb)
    T_base_cam = _invert_se3(T_cam_base)

    proj, _ = cv2.projectPoints(pts3d_cv, best_rvec, best_tvec, K_arr, dist_arr)
    per_pt_err = np.linalg.norm(proj.reshape(-1, 2) - pts2d_cv, axis=1)
    reproj_rmse_px = float(np.sqrt(np.mean(per_pt_err ** 2)))
    max_reproj_err_px = float(np.max(per_pt_err))

    return {
        "ok": True,
        "T_base_cam": T_base_cam.tolist(),
        "T_cam_base": T_cam_base.tolist(),
        "K": K_arr.tolist(),
        "dist": dist_arr.tolist(),
        "img_size": [int(img_size[0]), int(img_size[1])],
        "camera_pos_base_m": T_base_cam[:3, 3].tolist(),
        "reproj_rmse_px": reproj_rmse_px,
        "max_reproj_err_px": max_reproj_err_px,
        "per_point_err_px": [float(x) for x in per_pt_err],
        "inliers_count": int(len(best_inliers)),
        "inlier_indices": [int(i) for i in best_inliers],
        "total_points": int(n_pts),
        "error": "",
    }


def solve_dual_camera_handeye(
    points_3d_base: Sequence[Sequence[float]],
    uv_cam1: Sequence[Sequence[float]],
    uv_cam2: Sequence[Sequence[float]],
    K1: Optional[Any] = None,
    dist1: Optional[Any] = None,
    K2: Optional[Any] = None,
    dist2: Optional[Any] = None,
    img_size: Tuple[int, int] = (DEFAULT_IMG_WIDTH, DEFAULT_IMG_HEIGHT),
) -> Dict[str, Any]:
    """
    Solve dual-camera eye-to-hand calibration (T_base_cam1, T_base_cam2) independently via PnP,
    then cross-triangulate all paired (uv1, uv2) points back into RM65 base frame to verify
    3D triangulation accuracy, stereo baseline, and viewing cross-angle.

    Warns automatically if stereo cross-angle is outside [35 deg, 135 deg].
    Returns complete calibration dictionary ready for save_calibration().
    """
    cam1 = solve_flange_pnp_camera(points_3d_base, uv_cam1, K=K1, dist=dist1, img_size=img_size)
    cam2 = solve_flange_pnp_camera(points_3d_base, uv_cam2, K=K2, dist=dist2, img_size=img_size)

    if not cam1["ok"] or not cam2["ok"]:
        errs = []
        if not cam1["ok"]:
            errs.append(f"Cam1 PnP failed: {cam1['error']}")
        if not cam2["ok"]:
            errs.append(f"Cam2 PnP failed: {cam2['error']}")
        return {
            "schema_version": "1.0",
            "ok": False,
            "method": "flange_pnp",
            "cam1": cam1,
            "cam2": cam2,
            "warnings": [],
            "error": "; ".join(errs),
        }

    pts3d = np.asarray(points_3d_base, dtype=np.float64).reshape(-1, 3)
    uv1_arr = np.asarray(uv_cam1, dtype=np.float64).reshape(-1, 2)
    uv2_arr = np.asarray(uv_cam2, dtype=np.float64).reshape(-1, 2)

    T_bc1 = np.asarray(cam1["T_base_cam"], dtype=np.float64)
    T_bc2 = np.asarray(cam2["T_base_cam"], dtype=np.float64)
    K1_arr = np.asarray(cam1["K"], dtype=np.float64)
    dist1_arr = np.asarray(cam1["dist"], dtype=np.float64)
    K2_arr = np.asarray(cam2["K"], dtype=np.float64)
    dist2_arr = np.asarray(cam2["dist"], dtype=np.float64)

    # Cross-triangulate every paired observation back into RM65 base frame
    errs_3d_mm: List[float] = []
    ray_gaps_mm: List[float] = []
    triang_pts: List[List[float]] = []

    for i in range(len(pts3d)):
        o1, d1 = _pixel_to_ray_base(uv1_arr[i], K1_arr, dist1_arr, T_bc1)
        o2, d2 = _pixel_to_ray_base(uv2_arr[i], K2_arr, dist2_arr, T_bc2)
        p_mid, gap_m, front_ok = _triangulate_two_rays(o1, d1, o2, d2)
        if p_mid is None or not front_ok:
            errs_3d_mm.append(float("inf"))
            ray_gaps_mm.append(float("inf"))
            triang_pts.append([0.0, 0.0, 0.0])
        else:
            err_mm = float(np.linalg.norm(p_mid - pts3d[i]) * 1000.0)
            errs_3d_mm.append(err_mm)
            ray_gaps_mm.append(gap_m * 1000.0)
            triang_pts.append([float(p_mid[0]), float(p_mid[1]), float(p_mid[2])])

    finite_errs = [e for e in errs_3d_mm if math.isfinite(e)]
    if not finite_errs:
        return {
            "schema_version": "1.0",
            "ok": False,
            "method": "flange_pnp",
            "cam1": cam1,
            "cam2": cam2,
            "warnings": [],
            "error": "Stereo triangulation failed for all calibration points (degenerate/parallel rays)",
        }

    triang_3d_rmse_mm = float(np.sqrt(np.mean(np.square(finite_errs))))
    max_3d_err_mm = float(np.max(finite_errs))
    mean_ray_gap_mm = float(np.mean([g for g in ray_gaps_mm if math.isfinite(g)]))

    # Stereo baseline and viewing cross-angle at workspace centroid
    c1_pos = T_bc1[:3, 3]
    c2_pos = T_bc2[:3, 3]
    baseline_m = float(np.linalg.norm(c1_pos - c2_pos))

    ws_center = np.mean(pts3d, axis=0)
    v1 = ws_center - c1_pos
    v2 = ws_center - c2_pos
    v1 /= max(float(np.linalg.norm(v1)), 1e-12)
    v2 /= max(float(np.linalg.norm(v2)), 1e-12)
    stereo_cross_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)))))))

    opt1 = T_bc1[:3, 2]
    opt2 = T_bc2[:3, 2]
    optical_axis_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(opt1, opt2)))))))

    warnings: List[str] = []
    if stereo_cross_angle_deg < STEREO_MIN_CROSS_ANGLE_DEG:
        warnings.append(
            f"Stereo cross-angle {stereo_cross_angle_deg:.1f} deg < {STEREO_MIN_CROSS_ANGLE_DEG:.0f} deg: "
            "cameras are too close together; depth triangulation noise will be amplified."
        )
    elif stereo_cross_angle_deg > STEREO_MAX_CROSS_ANGLE_DEG:
        warnings.append(
            f"Stereo cross-angle {stereo_cross_angle_deg:.1f} deg > {STEREO_MAX_CROSS_ANGLE_DEG:.0f} deg: "
            "cameras are nearly opposing; stereo triangulation conditioning degrades."
        )
    if baseline_m < 0.15:
        warnings.append(f"Stereo baseline {baseline_m:.3f} m is very narrow (< 0.15 m).")
    if cam1["reproj_rmse_px"] > 2.5 or cam2["reproj_rmse_px"] > 2.5:
        warnings.append(
            f"High reprojection RMSE (cam1={cam1['reproj_rmse_px']:.2f} px, "
            f"cam2={cam2['reproj_rmse_px']:.2f} px); re-check clicks or calibrate intrinsics."
        )
    if triang_3d_rmse_mm > 5.0:
        warnings.append(f"Triangulation 3D RMSE is {triang_3d_rmse_mm:.2f} mm (> 5.0 mm).")

    cam1_entry = dict(cam1)
    cam1_entry["name"] = "astra_cam1"
    cam2_entry = dict(cam2)
    cam2_entry["name"] = "astra_cam2"

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": "1.0",
        "ok": True,
        "method": "flange_pnp",
        "timestamp_utc": now_utc,
        "frame_convention": "P_base = R_bc @ P_cam + t_bc; OpenCV cam (+X right, +Y down, +Z forward); RM65 base (m)",
        "cam1": cam1_entry,
        "cam2": cam2_entry,
        "stereo_metrics": {
            "baseline_m": baseline_m,
            "stereo_cross_angle_deg": stereo_cross_angle_deg,
            "optical_axis_angle_deg": optical_axis_angle_deg,
            "triang_3d_rmse_mm": triang_3d_rmse_mm,
            "max_3d_err_mm": max_3d_err_mm,
            "mean_ray_gap_mm": mean_ray_gap_mm,
            "per_point_3d_err_mm": errs_3d_mm,
            "triangulated_points_base_m": triang_pts,
        },
        "baseline_m": baseline_m,
        "stereo_cross_angle_deg": stereo_cross_angle_deg,
        "triang_3d_rmse_mm": triang_3d_rmse_mm,
        "max_3d_err_mm": max_3d_err_mm,
        "reproj_rmse_cam1_px": float(cam1["reproj_rmse_px"]),
        "reproj_rmse_cam2_px": float(cam2["reproj_rmse_px"]),
        "warnings": warnings,
        "error": "",
    }


def _find_chessboard_corners_subpix(
    gray: np.ndarray,
    board_size: Tuple[int, int],
) -> Tuple[bool, Optional[np.ndarray]]:
    """Detect chessboard inner corners with SB detector fallback to classic + subpix refinement."""
    pattern = (int(board_size[0]), int(board_size[1]))
    try:
        found, corners = cv2.findChessboardCornersSB(
            gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        )
        if found and corners is not None:
            return True, corners.astype(np.float32)
    except cv2.error:
        pass

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found or corners is None:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def calibrate_intrinsics_from_chessboard(
    image_paths: Sequence[Union[str, os.PathLike]],
    board_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> Dict[str, Any]:
    """
    Calibrate monocular camera intrinsics (K, dist) from chessboard images.

    Args:
      image_paths   : Sequence of image paths (or glob patterns).
      board_size    : (cols, rows) inner corners of the chessboard.
      square_size_m : Physical side length of one chessboard square in meters.

    Returns:
      Dict with {ok, K, dist, img_size, reproj_rmse_px, per_image_err_px,
      valid_images, total_images, used_paths, board_size, square_size_m, error}.
    """
    expanded_paths: List[str] = []
    for p in image_paths:
        p_str = os.fspath(p)
        if any(ch in p_str for ch in ("*", "?", "[")):
            expanded_paths.extend(sorted(glob.glob(p_str)))
        else:
            expanded_paths.append(p_str)

    if not expanded_paths:
        return {
            "ok": False,
            "K": None,
            "dist": None,
            "img_size": None,
            "reproj_rmse_px": None,
            "per_image_err_px": [],
            "valid_images": 0,
            "total_images": 0,
            "used_paths": [],
            "board_size": [int(board_size[0]), int(board_size[1])],
            "square_size_m": float(square_size_m),
            "error": "No calibration images provided",
        }

    cols, rows = int(board_size[0]), int(board_size[1])
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_m)

    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    used_paths: List[str] = []
    img_wh: Optional[Tuple[int, int]] = None

    for path in expanded_paths:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if img_wh is None:
            img_wh = (w, h)
        elif img_wh != (w, h):
            continue  # Skip mismatched resolutions
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = _find_chessboard_corners_subpix(gray, (cols, rows))
        if found and corners is not None:
            obj_points.append(objp.copy())
            img_points.append(corners)
            used_paths.append(path)

    if len(obj_points) < 3 or img_wh is None:
        return {
            "ok": False,
            "K": None,
            "dist": None,
            "img_size": list(img_wh) if img_wh else None,
            "reproj_rmse_px": None,
            "per_image_err_px": [],
            "valid_images": len(obj_points),
            "total_images": len(expanded_paths),
            "used_paths": used_paths,
            "board_size": [cols, rows],
            "square_size_m": float(square_size_m),
            "error": (
                f"Detected chessboard in only {len(obj_points)}/{len(expanded_paths)} images "
                "(need at least 3 diverse views, recommend >= 12)."
            ),
        }

    ret_rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_wh, None, None
    )

    per_img_err: List[float] = []
    sq_err_sum = 0.0
    total_corners = 0
    for obj_p, img_p, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj_p, rv, tv, K, dist)
        diff = proj.reshape(-1, 2) - img_p.reshape(-1, 2)
        d2 = np.sum(diff ** 2, axis=1)
        per_img_err.append(float(np.sqrt(np.mean(d2))))
        sq_err_sum += float(np.sum(d2))
        total_corners += int(len(d2))

    reproj_rmse = float(math.sqrt(sq_err_sum / max(total_corners, 1)))
    return {
        "ok": True,
        "K": np.asarray(K, dtype=np.float64).tolist(),
        "dist": np.asarray(dist, dtype=np.float64).reshape(-1).tolist(),
        "img_size": [int(img_wh[0]), int(img_wh[1])],
        "reproj_rmse_px": reproj_rmse,
        "cv_rms_px": float(ret_rms),
        "per_image_err_px": per_img_err,
        "valid_images": len(obj_points),
        "total_images": len(expanded_paths),
        "used_paths": used_paths,
        "board_size": [cols, rows],
        "square_size_m": float(square_size_m),
        "error": "",
    }


def calibrate_board_to_base_kabsch(
    board_pts_3d: Sequence[Sequence[float]],
    robot_touch_pts_3d: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """
    Solve T_base_board (4x4) from 3~4+ chessboard corner coordinates (in board frame, m)
    touched by the RM65 tool/pointer (recorded in RM65 base frame, m) via Kabsch SVD.

    P_base = R @ P_board + t  (T_base_board[:3, :3] = R, T_base_board[:3, 3] = t)
    """
    try:
        b_pts = np.asarray(board_pts_3d, dtype=np.float64)
        r_pts = np.asarray(robot_touch_pts_3d, dtype=np.float64)
        if b_pts.ndim != 2 or b_pts.shape[1] != 3 or r_pts.ndim != 2 or r_pts.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) arrays, got board={b_pts.shape}, robot={r_pts.shape}")
        if b_pts.shape[0] != r_pts.shape[0] or b_pts.shape[0] < 3:
            raise ValueError(f"Need >= 3 matched points, got board={b_pts.shape[0]}, robot={r_pts.shape[0]}")

        # Reject collinear touch points (cannot uniquely determine board roll around the line)
        b_centered = b_pts - np.mean(b_pts, axis=0)
        sv = np.linalg.svd(b_centered, compute_uv=False)
        if sv[0] < 1e-6 or (sv[1] / max(sv[0], 1e-12)) < 1e-3:
            raise ValueError("Board corner touch points are collinear; pick >= 3 non-collinear corners")

        R, t, rmse_m = solve_kabsch_rigid(b_pts, r_pts)
    except Exception as exc:
        return {
            "ok": False,
            "T_base_board": None,
            "T_board_base": None,
            "R": None,
            "t": None,
            "rmse_m": None,
            "rmse_mm": None,
            "max_err_mm": None,
            "per_point_err_mm": [],
            "num_points": 0,
            "error": str(exc),
        }

    T_base_board = _make_se3(R, t)
    T_board_base = _invert_se3(T_base_board)
    pred = (R @ b_pts.T).T + t
    errs_mm = (np.linalg.norm(pred - r_pts, axis=1) * 1000.0).tolist()

    return {
        "ok": True,
        "T_base_board": T_base_board.tolist(),
        "T_board_base": T_board_base.tolist(),
        "R": R.tolist(),
        "t": t.tolist(),
        "rmse_m": float(rmse_m),
        "rmse_mm": float(rmse_m * 1000.0),
        "max_err_mm": float(max(errs_mm)),
        "per_point_err_mm": [float(e) for e in errs_mm],
        "num_points": int(b_pts.shape[0]),
        "error": "",
    }


def solve_dual_camera_from_board_images(
    cam1_board_img: np.ndarray,
    cam2_board_img: np.ndarray,
    T_base_board: np.ndarray,
    board_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
    K1: Optional[Any] = None,
    dist1: Optional[Any] = None,
    K2: Optional[Any] = None,
    dist2: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Estimate T_base_cam1 and T_base_cam2 from simultaneous chessboard images + known T_base_board.
    Projects all chessboard inner corners into RM65 base frame and runs cross-triangulation QA.
    """
    cols, rows = int(board_size[0]), int(board_size[1])
    objp_board = np.zeros((cols * rows, 3), dtype=np.float64)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp_board[:, :2] = grid * float(square_size_m)

    T_bb = np.asarray(T_base_board, dtype=np.float64).reshape(4, 4)
    pts_base = (T_bb[:3, :3] @ objp_board.T).T + T_bb[:3, 3]

    gray1 = cv2.cvtColor(cam1_board_img, cv2.COLOR_BGR2GRAY) if cam1_board_img.ndim == 3 else cam1_board_img
    gray2 = cv2.cvtColor(cam2_board_img, cv2.COLOR_BGR2GRAY) if cam2_board_img.ndim == 3 else cam2_board_img

    ok1, corners1 = _find_chessboard_corners_subpix(gray1, (cols, rows))
    ok2, corners2 = _find_chessboard_corners_subpix(gray2, (cols, rows))
    if not ok1 or corners1 is None:
        return {"ok": False, "error": "Failed to detect chessboard corners in Cam1 board image"}
    if not ok2 or corners2 is None:
        return {"ok": False, "error": "Failed to detect chessboard corners in Cam2 board image"}

    h1, w1 = gray1.shape[:2]
    res = solve_dual_camera_handeye(
        pts_base,
        corners1.reshape(-1, 2),
        corners2.reshape(-1, 2),
        K1=K1,
        dist1=dist1,
        K2=K2,
        dist2=dist2,
        img_size=(w1, h1),
    )
    if res.get("ok"):
        res["method"] = "board_kabsch"
        res["board_info"] = {
            "board_size": [cols, rows],
            "square_size_m": float(square_size_m),
            "T_base_board": T_bb.tolist(),
        }
    return res


def save_calibration(
    calib_dict: Dict[str, Any],
    path: str = DEFAULT_CALIB_PATH,
) -> str:
    """Atomically save calibration dictionary to UTF-8 JSON file. Returns absolute path."""
    abs_path = os.path.abspath(path)
    parent_dir = os.path.dirname(abs_path)
    os.makedirs(parent_dir, exist_ok=True)

    payload = _to_json_compatible(calib_dict)
    tmp_path = abs_path + f".tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, abs_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return abs_path


def load_calibration(path: str = DEFAULT_CALIB_PATH) -> Optional[Dict[str, Any]]:
    """
    Load calibration JSON from disk.
    Returns None if the file does not exist or cannot be parsed as a valid dual-cam calibration.
    """
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        return None
    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None
    for cam_key in ("cam1", "cam2"):
        cam = data.get(cam_key)
        if not isinstance(cam, dict):
            return None
        if "T_base_cam" not in cam or "K" not in cam:
            return None
    return data


# ---------------------------------------------------------------------------
# Lab Helpers (Read-Only RM65 FK Query & Interactive Capture)
# ---------------------------------------------------------------------------


def _query_rm65_flange_xyz_readonly(ip: str, port: int = 8080, timeout: float = 1.5) -> Tuple[List[float], List[float]]:
    """
    100% READ-ONLY TCP JSON query to RealMan RM65-BI for current flange position (meters)
    and joint angles (deg). Never sends any motion or write commands.
    """
    with socket.create_connection((ip, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall((json.dumps({"command": "get_current_arm_state"}) + "\r\n").encode("utf-8"))
        buf = ""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="replace")
            for line in buf.splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    st = obj.get("arm_state", obj)
                    if "pose" in st and "joint" in st:
                        # RealMan TCP JSON protocol: pose[:3] in 1e-6 m, joint[:6] in 1e-3 deg
                        xyz_m = [float(v) / 1_000_000.0 for v in st["pose"][:3]]
                        joints_deg = [float(v) / 1000.0 for v in st["joint"][:6]]
                        return xyz_m, joints_deg
    raise TimeoutError(f"Timeout reading get_current_arm_state from {ip}:{port}")


def _load_flange_points_file(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load recorded calibration correspondences from JSON or CSV.

    JSON format:
      {"points_3d_base": [[x,y,z], ...], "uv_cam1": [[u,v], ...], "uv_cam2": [[u,v], ...]}
      OR {"samples": [{"xyz_m": [x,y,z], "uv1": [u,v], "uv2": [u,v]}, ...]}

    CSV format (with header):
      x,y,z,u1,v1,u2,v2
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if "samples" in raw:
            pts3d = [s["xyz_m"] for s in raw["samples"]]
            uv1 = [s["uv1"] for s in raw["samples"]]
            uv2 = [s["uv2"] for s in raw["samples"]]
        else:
            pts3d = raw["points_3d_base"]
            uv1 = raw["uv_cam1"]
            uv2 = raw["uv_cam2"]
        return (
            np.asarray(pts3d, dtype=np.float64),
            np.asarray(uv1, dtype=np.float64),
            np.asarray(uv2, dtype=np.float64),
        )
    elif ext == ".csv":
        pts3d_l, uv1_l, uv2_l = [], [], []
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pts3d_l.append([float(row["x"]), float(row["y"]), float(row["z"])])
                uv1_l.append([float(row["u1"]), float(row["v1"])])
                uv2_l.append([float(row["u2"]), float(row["v2"])])
        return (
            np.asarray(pts3d_l, dtype=np.float64),
            np.asarray(uv1_l, dtype=np.float64),
            np.asarray(uv2_l, dtype=np.float64),
        )
    raise ValueError(f"Unsupported points file format: {path} (expected .json or .csv)")


def _run_flange_pnp_cli(args: argparse.Namespace) -> int:
    """Execute --mode flange-pnp (either from offline point file or interactive click-to-mark GUI)."""
    img_size = (int(args.width), int(args.height))

    if args.points_file:
        pts3d, uv1, uv2 = _load_flange_points_file(args.points_file)
        print(f"[flange-pnp] Loaded {len(pts3d)} samples from {args.points_file}")
    else:
        # Interactive lab calibration GUI
        cam_indices = args.cam_indices or [1, 2]
        if len(cam_indices) != 2:
            print("[ERROR] --cam-indices requires exactly 2 camera indices, e.g. --cam-indices 1 2")
            return 2

        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap1 = cv2.VideoCapture(cam_indices[0], backend)
        cap2 = cv2.VideoCapture(cam_indices[1], backend)
        for cap in (cap1, cap2):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, img_size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, img_size[1])
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not (cap1.isOpened() and cap2.isOpened()):
            cap1.release()
            cap2.release()
            print(f"[ERROR] Failed to open dual cameras at indices {cam_indices}")
            return 2

        win = "Dual-Astra Flange PnP Calibration | Left-Click Cam1 & Cam2, [SPACE]=Record, [s]=Solve, [q]=Quit"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        state: Dict[str, Any] = {"uv1": None, "uv2": None}

        def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
            if event == cv2.EVENT_LBUTTONDOWN:
                if x < img_size[0]:
                    state["uv1"] = [float(x), float(y)]
                else:
                    state["uv2"] = [float(x - img_size[0]), float(y)]

        cv2.setMouseCallback(win, _on_mouse)
        samples_3d: List[List[float]] = []
        samples_uv1: List[List[float]] = []
        samples_uv2: List[List[float]] = []

        print("\n=== Interactive Dual-Astra Flange PnP Calibration ===")
        print("  1. Jog RM65 flange center to a non-coplanar point in the bottle workspace.")
        print("  2. Left-click the flange reference point in LEFT (Cam1) and RIGHT (Cam2) panels.")
        print("  3. Press [SPACE] to record the sample (reads RM65 FK if --rm65-ip is set, else console input).")
        print("  4. Collect >= 8 non-coplanar points, then press [s] to solve and save, [d] to undo, [q] to quit.\n")

        try:
            while True:
                ok1, f1 = cap1.read()
                ok2, f2 = cap2.read()
                if not ok1 or f1 is None:
                    f1 = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
                if not ok2 or f2 is None:
                    f2 = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
                f1 = cv2.resize(f1, img_size)
                f2 = cv2.resize(f2, img_size)

                for u, v in samples_uv1:
                    cv2.circle(f1, (int(round(u)), int(round(v))), 4, (0, 200, 255), -1)
                for u, v in samples_uv2:
                    cv2.circle(f2, (int(round(u)), int(round(v))), 4, (0, 200, 255), -1)

                if state["uv1"] is not None:
                    u, v = int(round(state["uv1"][0])), int(round(state["uv1"][1]))
                    cv2.drawMarker(f1, (u, v), (0, 255, 120), cv2.MARKER_CROSS, 18, 2)
                if state["uv2"] is not None:
                    u, v = int(round(state["uv2"][0])), int(round(state["uv2"][1]))
                    cv2.drawMarker(f2, (u, v), (0, 255, 120), cv2.MARKER_CROSS, 18, 2)

                cv2.putText(
                    f1,
                    f"CAM1 (idx={cam_indices[0]}) | Samples={len(samples_3d)}",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 140),
                    2,
                )
                cv2.putText(
                    f2,
                    f"CAM2 (idx={cam_indices[1]}) | [SPACE]=Add [d]=Undo [s]=Solve [q]=Quit",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 140),
                    2,
                )
                cv2.imshow(win, np.hstack([f1, f2]))
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27):
                    print("[flange-pnp] Aborted by user.")
                    return 0
                elif key == ord("d") and samples_3d:
                    samples_3d.pop()
                    samples_uv1.pop()
                    samples_uv2.pop()
                    print(f"[flange-pnp] Removed last sample. Total={len(samples_3d)}")
                elif key == ord(" "):
                    if state["uv1"] is None or state["uv2"] is None:
                        print("[WARN] Click both Cam1 and Cam2 before pressing SPACE.")
                        continue
                    if args.rm65_ip:
                        try:
                            xyz_m, joints = _query_rm65_flange_xyz_readonly(args.rm65_ip, args.rm65_port)
                            print(f"[RM65 FK] xyz_m={[round(v, 5) for v in xyz_m]} | joints={[round(j, 2) for j in joints]}")
                        except Exception as exc:
                            print(f"[ERROR] Failed to read RM65 FK: {exc}")
                            continue
                    else:
                        raw = input("Enter RM65 flange XYZ in meters (e.g. -0.50 0.02 0.18): ").strip()
                        try:
                            parts = [float(tok) for tok in raw.replace(",", " ").split()]
                            if len(parts) != 3:
                                raise ValueError("Need 3 floats")
                            xyz_m = parts
                        except Exception as exc:
                            print(f"[WARN] Invalid XYZ input ({exc}); sample ignored.")
                            continue
                    samples_3d.append(xyz_m)
                    samples_uv1.append(list(state["uv1"]))
                    samples_uv2.append(list(state["uv2"]))
                    state["uv1"] = None
                    state["uv2"] = None
                    print(f"[flange-pnp] Recorded sample #{len(samples_3d)}: xyz={xyz_m}")
                elif key == ord("s"):
                    if len(samples_3d) < 6:
                        print(f"[WARN] Need at least 6 samples (currently {len(samples_3d)}).")
                        continue
                    break
        finally:
            cap1.release()
            cap2.release()
            cv2.destroyAllWindows()

        pts3d = np.asarray(samples_3d, dtype=np.float64)
        uv1 = np.asarray(samples_uv1, dtype=np.float64)
        uv2 = np.asarray(samples_uv2, dtype=np.float64)

    res = solve_dual_camera_handeye(pts3d, uv1, uv2, img_size=img_size)
    if not res.get("ok"):
        print(f"[ERROR] Calibration failed: {res.get('error')}")
        return 1

    saved = save_calibration(res, args.output)
    print(f"[OK] Saved dual-Astra hand-eye calibration -> {saved}")
    print(f"  Cam1 Reproj RMSE : {res['reproj_rmse_cam1_px']:.3f} px (max {res['cam1']['max_reproj_err_px']:.3f} px)")
    print(f"  Cam2 Reproj RMSE : {res['reproj_rmse_cam2_px']:.3f} px (max {res['cam2']['max_reproj_err_px']:.3f} px)")
    print(f"  Triang 3D RMSE   : {res['triang_3d_rmse_mm']:.3f} mm (max {res['max_3d_err_mm']:.3f} mm)")
    print(f"  Stereo Baseline  : {res['baseline_m']:.4f} m | Cross-Angle: {res['stereo_cross_angle_deg']:.2f} deg")
    for w in res.get("warnings", []):
        print(f"  [WARN] {w}")
    return 0


def _run_board_cli(args: argparse.Namespace) -> int:
    """Execute --mode board: optional chessboard intrinsics + board-to-base Kabsch + dual extrinsics."""
    board_size = (int(args.board_cols), int(args.board_rows))
    sq_m = float(args.square_size_m)

    K1, dist1, K2, dist2 = None, None, None, None
    if args.cam1_imgs:
        r1 = calibrate_intrinsics_from_chessboard(args.cam1_imgs, board_size=board_size, square_size_m=sq_m)
        if not r1["ok"]:
            print(f"[ERROR] Cam1 intrinsics calibration failed: {r1['error']}")
            return 1
        K1, dist1 = r1["K"], r1["dist"]
        print(f"[OK] Cam1 intrinsics: reproj_rmse={r1['reproj_rmse_px']:.3f} px ({r1['valid_images']}/{r1['total_images']} imgs)")

    if args.cam2_imgs:
        r2 = calibrate_intrinsics_from_chessboard(args.cam2_imgs, board_size=board_size, square_size_m=sq_m)
        if not r2["ok"]:
            print(f"[ERROR] Cam2 intrinsics calibration failed: {r2['error']}")
            return 1
        K2, dist2 = r2["K"], r2["dist"]
        print(f"[OK] Cam2 intrinsics: reproj_rmse={r2['reproj_rmse_px']:.3f} px ({r2['valid_images']}/{r2['total_images']} imgs)")

    if not (args.touch_file and args.cam1_board_img and args.cam2_board_img):
        print("[INFO] Intrinsics step done. Provide --touch-file, --cam1-board-img, and --cam2-board-img to solve extrinsics.")
        return 0

    with open(args.touch_file, "r", encoding="utf-8") as f:
        touch_data = json.load(f)
    kb = calibrate_board_to_base_kabsch(touch_data["board_pts_3d"], touch_data["robot_touch_pts_3d"])
    if not kb["ok"]:
        print(f"[ERROR] Board-to-base Kabsch failed: {kb['error']}")
        return 1
    print(f"[OK] Board-to-base Kabsch RMSE: {kb['rmse_mm']:.3f} mm (max {kb['max_err_mm']:.3f} mm)")

    img1 = cv2.imread(args.cam1_board_img, cv2.IMREAD_COLOR)
    img2 = cv2.imread(args.cam2_board_img, cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        print("[ERROR] Failed to read --cam1-board-img or --cam2-board-img")
        return 1

    res = solve_dual_camera_from_board_images(
        img1,
        img2,
        np.asarray(kb["T_base_board"], dtype=np.float64),
        board_size=board_size,
        square_size_m=sq_m,
        K1=K1,
        dist1=dist1,
        K2=K2,
        dist2=dist2,
    )
    if not res.get("ok"):
        print(f"[ERROR] Dual board extrinsics failed: {res.get('error')}")
        return 1

    res["board_kabsch"] = kb
    saved = save_calibration(res, args.output)
    print(f"[OK] Saved board-calibrated dual-Astra hand-eye JSON -> {saved}")
    print(f"  Triang 3D RMSE  : {res['triang_3d_rmse_mm']:.3f} mm | Baseline: {res['baseline_m']:.4f} m | Cross-Angle: {res['stereo_cross_angle_deg']:.2f} deg")
    return 0


# ---------------------------------------------------------------------------
# Synthetic Self-Test Suite (No Real Robot or Hardware Needed)
# ---------------------------------------------------------------------------


def _look_at_T_base_cam(cam_pos_base: Sequence[float], target_base: Sequence[float]) -> np.ndarray:
    """
    Build a right-handed OpenCV T_base_cam (+X right, +Y down, +Z forward toward target)
    given camera optical center and look-at target in RM65 base frame (+Z up).
    """
    pos = np.asarray(cam_pos_base, dtype=np.float64)
    tgt = np.asarray(target_base, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= max(float(np.linalg.norm(z_axis)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    if float(np.linalg.norm(x_axis)) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)  # Points downward when world_up is +Z
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
    R_bc = np.column_stack([x_axis, y_axis, z_axis])
    assert abs(float(np.linalg.det(R_bc)) - 1.0) < 1e-9
    return _make_se3(R_bc, pos)


def run_selftest() -> int:
    """Run deterministic self-test covering PnP, stereo triangulation, Kabsch, and JSON roundtrip."""
    rng = np.random.default_rng(202604)
    width, height = 640, 480
    K_true, dist_true = default_astra_intrinsics(width, height, fovy_deg=49.5)

    # 1. Generate 10 non-coplanar RM65 flange 3D points across bottle grasp workspace:
    #    x in [-0.60, -0.40], y in [-0.15, 0.15], z in [0.08, 0.35]
    pts_3d_base = np.array(
        [
            [-0.59, -0.14, 0.09],
            [-0.42, -0.13, 0.12],
            [-0.55,  0.14, 0.10],
            [-0.41,  0.13, 0.16],
            [-0.51, -0.02, 0.19],
            [-0.58, -0.08, 0.27],
            [-0.43, -0.11, 0.32],
            [-0.56,  0.11, 0.34],
            [-0.42,  0.09, 0.28],
            [-0.49,  0.03, 0.35],
        ],
        dtype=np.float64,
    )

    # 2. Place 2 virtual Orbbec Astra Pro cameras with ~78 deg stereo cross-angle
    ws_target = np.array([-0.50, 0.00, 0.20], dtype=np.float64)
    T_bc1_gt = _look_at_T_base_cam([-0.08, -0.38, 0.42], ws_target)
    T_bc2_gt = _look_at_T_base_cam([-0.08, +0.38, 0.42], ws_target)
    T_cb1_gt = _invert_se3(T_bc1_gt)
    T_cb2_gt = _invert_se3(T_bc2_gt)

    rvec1_gt, _ = cv2.Rodrigues(T_cb1_gt[:3, :3])
    tvec1_gt = T_cb1_gt[:3, 3]
    rvec2_gt, _ = cv2.Rodrigues(T_cb2_gt[:3, :3])
    tvec2_gt = T_cb2_gt[:3, 3]

    uv1_clean, _ = cv2.projectPoints(pts_3d_base, rvec1_gt, tvec1_gt, K_true, dist_true)
    uv2_clean, _ = cv2.projectPoints(pts_3d_base, rvec2_gt, tvec2_gt, K_true, dist_true)
    uv1_clean = uv1_clean.reshape(-1, 2)
    uv2_clean = uv2_clean.reshape(-1, 2)

    # Verify all projected pixels are well inside the 640x480 image bounds
    assert np.all((uv1_clean[:, 0] > 30) & (uv1_clean[:, 0] < width - 30)), "Cam1 u out of FOV"
    assert np.all((uv1_clean[:, 1] > 30) & (uv1_clean[:, 1] < height - 30)), "Cam1 v out of FOV"
    assert np.all((uv2_clean[:, 0] > 30) & (uv2_clean[:, 0] < width - 30)), "Cam2 u out of FOV"
    assert np.all((uv2_clean[:, 1] > 30) & (uv2_clean[:, 1] < height - 30)), "Cam2 v out of FOV"

    # Realistic +-0.8 px Gaussian pixel noise (per-axis sigma=0.55 px -> 2D radial RMS ~0.78 px)
    noise_sigma_px = 0.55
    uv1_noisy = uv1_clean + rng.normal(0.0, noise_sigma_px, size=uv1_clean.shape)
    uv2_noisy = uv2_clean + rng.normal(0.0, noise_sigma_px, size=uv2_clean.shape)

    # 3. Solve Dual-Camera Hand-Eye Calibration
    calib = solve_dual_camera_handeye(
        pts_3d_base,
        uv1_noisy,
        uv2_noisy,
        K1=K_true,
        dist1=dist_true,
        K2=K_true,
        dist2=dist_true,
        img_size=(width, height),
    )
    assert calib["ok"], f"Dual calibration failed: {calib.get('error')}"

    reproj1 = calib["reproj_rmse_cam1_px"]
    reproj2 = calib["reproj_rmse_cam2_px"]
    triang_rmse_mm = calib["triang_3d_rmse_mm"]
    max_3d_mm = calib["max_3d_err_mm"]
    baseline_m = calib["baseline_m"]
    cross_deg = calib["stereo_cross_angle_deg"]

    # Check pose recovery accuracy vs ground truth
    T_bc1_est = np.asarray(calib["cam1"]["T_base_cam"], dtype=np.float64)
    T_bc2_est = np.asarray(calib["cam2"]["T_base_cam"], dtype=np.float64)
    cam1_pos_err_mm = float(np.linalg.norm(T_bc1_est[:3, 3] - T_bc1_gt[:3, 3]) * 1000.0)
    cam2_pos_err_mm = float(np.linalg.norm(T_bc2_est[:3, 3] - T_bc2_gt[:3, 3]) * 1000.0)

    print("[SELFTEST] Dual-Astra Hand-Eye PnP Calibration:")
    print(f"  fx=fy={K_true[0, 0]:.2f} px (fovy=49.5 deg, 640x480)")
    print(f"  Cam1 Reproj RMSE : {reproj1:.4f} px  (pos err vs GT: {cam1_pos_err_mm:.2f} mm)")
    print(f"  Cam2 Reproj RMSE : {reproj2:.4f} px  (pos err vs GT: {cam2_pos_err_mm:.2f} mm)")
    print(f"  Triang 3D RMSE   : {triang_rmse_mm:.4f} mm (max: {max_3d_mm:.4f} mm)")
    print(f"  Stereo Baseline  : {baseline_m:.4f} m  | Cross-Angle: {cross_deg:.2f} deg")
    print(f"  Warnings         : {calib['warnings']}")

    assert reproj1 < 1.2, f"Cam1 reproj RMSE {reproj1:.3f} >= 1.2 px"
    assert reproj2 < 1.2, f"Cam2 reproj RMSE {reproj2:.3f} >= 1.2 px"
    assert triang_rmse_mm < 2.0, f"Triangulation 3D RMSE {triang_rmse_mm:.3f} >= 2.0 mm"
    assert 70.0 <= cross_deg <= 86.0, f"Unexpected stereo cross-angle: {cross_deg:.2f} deg"
    assert len(calib["warnings"]) == 0, f"Unexpected geometry warning: {calib['warnings']}"

    # 4. Verify save_calibration / load_calibration roundtrip using temporary file
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_json = os.path.join(tmpdir, "test_dual_astra_handeye.json")
        saved_path = save_calibration(calib, tmp_json)
        assert os.path.isfile(saved_path), "Saved calibration JSON does not exist"
        loaded = load_calibration(saved_path)
        assert loaded is not None, "load_calibration returned None"
        assert np.allclose(loaded["cam1"]["T_base_cam"], calib["cam1"]["T_base_cam"], atol=1e-10)
        assert np.allclose(loaded["cam2"]["T_base_cam"], calib["cam2"]["T_base_cam"], atol=1e-10)
        assert load_calibration(os.path.join(tmpdir, "nonexistent.json")) is None
    print("[SELFTEST] save_calibration / load_calibration roundtrip: PASS")

    # 5. Verify Kabsch SVD rigid solver & board-to-base helper (< 0.5 mm error + det(R) == +1)
    board_pts = np.array(
        [
            [0.000, 0.000, 0.0],
            [0.200, 0.000, 0.0],
            [0.200, 0.125, 0.0],
            [0.000, 0.125, 0.0],
        ],
        dtype=np.float64,
    )
    axis_angle = np.array([0.08, -0.05, 0.42], dtype=np.float64)
    R_gt, _ = cv2.Rodrigues(axis_angle)
    t_gt = np.array([-0.58, -0.06, 0.015], dtype=np.float64)
    robot_pts = (R_gt @ board_pts.T).T + t_gt + rng.normal(0.0, 0.00018, size=board_pts.shape)

    R_est, t_est, rmse_m = solve_kabsch_rigid(board_pts, robot_pts)
    det_R = float(np.linalg.det(R_est))
    kb_res = calibrate_board_to_base_kabsch(board_pts, robot_pts)
    print(f"[SELFTEST] Kabsch SVD Rigid Solver: RMSE={rmse_m * 1000.0:.4f} mm | det(R)={det_R:.6f}")
    assert abs(det_R - 1.0) < 1e-9, f"Expected det(R)==+1, got {det_R}"
    assert rmse_m * 1000.0 < 0.5, f"Kabsch RMSE {rmse_m * 1000.0:.4f} mm >= 0.5 mm"
    assert kb_res["ok"] and kb_res["rmse_mm"] < 0.5

    # 6. Verify narrow cross-angle warning trigger (< 35 deg)
    T_bc2_narrow = _look_at_T_base_cam([-0.08, -0.22, 0.42], ws_target)
    T_cb2_n = _invert_se3(T_bc2_narrow)
    rv2_n, _ = cv2.Rodrigues(T_cb2_n[:3, :3])
    uv2_n, _ = cv2.projectPoints(pts_3d_base, rv2_n, T_cb2_n[:3, 3], K_true, dist_true)
    calib_narrow = solve_dual_camera_handeye(
        pts_3d_base, uv1_clean, uv2_n.reshape(-1, 2), K1=K_true, dist1=dist_true, K2=K_true, dist2=dist_true
    )
    assert calib_narrow["ok"]
    assert calib_narrow["stereo_cross_angle_deg"] < 35.0
    assert any("cross-angle" in w.lower() for w in calib_narrow["warnings"]), "Missing narrow cross-angle warning"
    print(
        f"[SELFTEST] Narrow cross-angle warning check ({calib_narrow['stereo_cross_angle_deg']:.1f} deg): PASS"
    )

    print("\n[SELFTEST PASSED] All calibrate_dual_astra_handeye checks succeeded!")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dual External Orbbec Astra Pro Eye-to-Hand Calibration Suite for RM65-BI"
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="Run deterministic synthetic self-test (no robot or cameras needed)",
    )
    ap.add_argument(
        "--mode",
        choices=["flange-pnp", "board"],
        default=None,
        help="Calibration workflow: flange-pnp (direct 3D flange PnP) or board (chessboard + Kabsch)",
    )
    ap.add_argument(
        "--output",
        type=str,
        default=DEFAULT_CALIB_PATH,
        help="Output JSON path for dual_astra_handeye calibration",
    )
    ap.add_argument("--width", type=int, default=DEFAULT_IMG_WIDTH, help="Camera frame width in pixels")
    ap.add_argument("--height", type=int, default=DEFAULT_IMG_HEIGHT, help="Camera frame height in pixels")

    # flange-pnp options
    ap.add_argument(
        "--points-file",
        type=str,
        default=None,
        help="Offline JSON or CSV file with recorded (x, y, z, u1, v1, u2, v2) correspondences",
    )
    ap.add_argument(
        "--cam-indices",
        type=int,
        nargs=2,
        default=None,
        help="Two OpenCV camera indices for interactive flange-pnp capture (e.g. 1 2)",
    )
    ap.add_argument(
        "--rm65-ip",
        type=str,
        default=None,
        help="Optional RM65 IP address for read-only TCP FK query during interactive capture",
    )
    ap.add_argument("--rm65-port", type=int, default=8080, help="RM65 TCP JSON port (default 8080)")

    # board mode options
    ap.add_argument("--board-cols", type=int, default=9, help="Chessboard inner corners along columns")
    ap.add_argument("--board-rows", type=int, default=6, help="Chessboard inner corners along rows")
    ap.add_argument("--square-size-m", type=float, default=0.025, help="Chessboard square size in meters")
    ap.add_argument("--cam1-imgs", nargs="+", default=None, help="Cam1 chessboard image paths or globs for intrinsics")
    ap.add_argument("--cam2-imgs", nargs="+", default=None, help="Cam2 chessboard image paths or globs for intrinsics")
    ap.add_argument("--cam1-board-img", type=str, default=None, help="Cam1 image of stationary board on workspace")
    ap.add_argument("--cam2-board-img", type=str, default=None, help="Cam2 image of stationary board on workspace")
    ap.add_argument(
        "--touch-file",
        type=str,
        default=None,
        help="JSON file containing board_pts_3d and robot_touch_pts_3d for Kabsch board-to-base alignment",
    )
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if args.mode == "flange-pnp":
        return _run_flange_pnp_cli(args)
    if args.mode == "board":
        return _run_board_cli(args)

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
