from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
os.environ.setdefault("PYTHONHASHSEED", "42")

import cv2
import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parent
GLOBAL_RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------
DATASET_NAME = "DJI_20260520103322_0008"
DATASET_ROOT = ROOT / "data" / "Thermal-UAV-v2" / "test" / "changsha"
REGION_NAME = "changsha"
REF_TYPE = "HIGH"

VGGT_WINDOW_SIZE = 12
VGGT_WINDOW_OVERLAP = 6
VGGT_WINDOW_STRIDE = VGGT_WINDOW_SIZE - VGGT_WINDOW_OVERLAP
VGGT_MAX_WINDOWS = int(os.environ.get("VGGT_MAX_WINDOWS", "0"))
VGGT_TARGET_SIZE = 518
VGGT_CONF_PERCENTILE = 25.0
VGGT_MAX_POINTS = 350_000
VGGT_USE_DEPTH_UNPROJECT = False

BEV_MAX_RADIUS_M = 360.0
BEV_MAX_SIDE_PX = 1800
SATELLITE_SEARCH_MARGIN_M = 120.0
SATELLITE_MAX_CROP_M = 900.0

MINIMA_METHOD = "MINIMA_Roma"
MINIMA_MIN_CONF = 0.0
MINIMA_MIN_MATCHES = 12
MINIMA_MIN_INLIER_RATIO = 0.08
MINIMA_RANSAC_THRESHOLD_M = 8.0
MINIMA_MAX_RMSE_M = 10.0
MINIMA_RESIDUAL_SCALE_MIN = 0.80
MINIMA_RESIDUAL_SCALE_MAX = 1.20

OVERLAP_MAX_RMSE_M = 20.0
ANCHOR_CONTINUITY_GATE_ENABLED = True
ANCHOR_MAX_POSITION_INNOVATION_M = 180.0
ANCHOR_MAX_YAW_INNOVATION_DEG = 35.0

ANCHOR_ACCEPTED_WEIGHT = 5.0
PROPAGATED_WINDOW_WEIGHT = 1.0
USE_FINAL_GLOBAL_POSE_GRAPH = True
POSE_GRAPH_ODOM_SIGMA_M = 1.5
POSE_GRAPH_ANCHOR_SIGMA_M = 6.0


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cv2.setRNGSeed(int(seed))


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def wrap_deg(value: float) -> float:
    return float((float(value) + 180.0) % 360.0 - 180.0)


def apply_sim2(matrix: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    mat = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    return pts @ mat[:, :2].T + mat[:, 2]


def compose_sim2(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Return outer(inner(x)) for two 2x3 similarities."""
    a = np.asarray(outer, dtype=np.float64).reshape(2, 3)
    b = np.asarray(inner, dtype=np.float64).reshape(2, 3)
    out = np.zeros((2, 3), dtype=np.float64)
    out[:, :2] = a[:, :2] @ b[:, :2]
    out[:, 2] = a[:, :2] @ b[:, 2] + a[:, 2]
    return out


def sim2_scale_yaw(matrix: np.ndarray) -> tuple[float, float]:
    mat = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    scale = float(math.sqrt(max(abs(np.linalg.det(mat[:, :2])), 0.0)))
    theta = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    return scale, wrap_deg(theta)


def fit_similarity(src_xy: np.ndarray, dst_xy: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | None:
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    if len(src) < 2 or src.shape != dst.shape:
        return None
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(w) != len(src):
            w = np.ones(len(src), dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if float(w.sum()) <= 1e-12:
        w[:] = 1.0
    w /= float(w.sum())
    src_mean = np.sum(src * w[:, None], axis=0)
    dst_mean = np.sum(dst * w[:, None], axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    variance = float(np.sum(w * np.sum(src_c ** 2, axis=1)))
    if variance <= 1e-12:
        return None
    covariance = (dst_c * w[:, None]).T @ src_c
    try:
        u, singular, vt = np.linalg.svd(covariance)
    except np.linalg.LinAlgError:
        return None
    sign = np.eye(2, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0:
        sign[-1, -1] = -1
    rotation = u @ sign @ vt
    scale = float(np.sum(singular * np.diag(sign)) / variance)
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = dst_mean - scale * rotation @ src_mean
    return matrix


def similarity_ransac(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    confidences: np.ndarray | None,
    threshold: float,
    min_inliers: int,
    iterations: int = 1800,
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src, dst = src[finite], dst[finite]
    if confidences is None:
        conf = np.ones(len(src), dtype=np.float64)
    else:
        conf = np.asarray(confidences, dtype=np.float64).reshape(-1)[:len(finite)][finite]
        conf = np.where(np.isfinite(conf) & (conf > 0), conf, 1.0)
    if len(src) < max(3, int(min_inliers)):
        return None, np.zeros(len(src), dtype=bool), {
            "reason": "too_few_correspondences",
            "candidate_count": int(len(src)),
        }
    rng = np.random.default_rng(GLOBAL_RANDOM_SEED + len(src))
    order = np.argsort(-conf)
    pool = order[:min(len(order), 1000)]
    best_mask = None
    best_matrix = None
    best_score = (-1, float("inf"))
    for _ in range(max(1, int(iterations))):
        ids = rng.choice(pool, 3, replace=False)
        matrix = fit_similarity(src[ids], dst[ids], conf[ids])
        if matrix is None:
            continue
        residual = np.linalg.norm(apply_sim2(matrix, src) - dst, axis=1)
        mask = residual <= float(threshold)
        count = int(mask.sum())
        if count < 2:
            continue
        rmse = float(np.sqrt(np.mean(residual[mask] ** 2)))
        if count > best_score[0] or (count == best_score[0] and rmse < best_score[1]):
            best_score = (count, rmse)
            best_mask = mask
            best_matrix = matrix
    if best_mask is None or int(best_mask.sum()) < int(min_inliers):
        return None, np.zeros(len(src), dtype=bool), {
            "reason": "ransac_failed_or_low_inliers",
            "candidate_count": int(len(src)),
            "inlier_count": int(0 if best_mask is None else best_mask.sum()),
        }
    refined = fit_similarity(src[best_mask], dst[best_mask], conf[best_mask])
    if refined is not None:
        best_matrix = refined
    residual = np.linalg.norm(apply_sim2(best_matrix, src) - dst, axis=1)
    best_mask = residual <= float(threshold)
    count = int(best_mask.sum())
    scale, yaw = sim2_scale_yaw(best_matrix)
    return best_matrix, best_mask, {
        "candidate_count": int(len(src)),
        "inlier_count": count,
        "inlier_ratio": float(count / max(len(src), 1)),
        "rmse": float(np.sqrt(np.mean(residual[best_mask] ** 2))) if count else float("nan"),
        "median_residual": float(np.median(residual[best_mask])) if count else float("nan"),
        "scale": scale,
        "yaw_deg": yaw,
        "threshold": float(threshold),
    }


@dataclass
class GroundGeometry:
    origin: np.ndarray
    basis_x: np.ndarray
    basis_y: np.ndarray
    up: np.ndarray
    camera_xy: np.ndarray
    camera_height: np.ndarray
    camera_forward_xy: np.ndarray
    point_xy: np.ndarray
    point_height: np.ndarray


@dataclass
class WindowState:
    window_idx: int
    frame_indices: list[int]
    frame_names: list[str]
    geometry: GroundGeometry
    local_to_utm: np.ndarray
    camera_utm: np.ndarray
    camera_yaw: np.ndarray
    anchor_accepted: bool
    anchor_stats: dict[str, Any] = field(default_factory=dict)


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    r = np.asarray(extrinsics, dtype=np.float64)[:, :3, :3]
    t = np.asarray(extrinsics, dtype=np.float64)[:, :3, 3]
    return -np.einsum("nij,nj->ni", np.transpose(r, (0, 2, 1)), t)


def estimate_ground_plane(points: np.ndarray, cameras: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 100:
        raise ValueError("Too few VGGT points for ground-plane estimation")
    rng = np.random.default_rng(seed)
    if len(pts) > 60_000:
        pts = pts[rng.choice(len(pts), 60_000, replace=False)]
    q05, q95 = np.percentile(pts, [5, 95], axis=0)
    scene_span = float(np.linalg.norm(q95 - q05))
    threshold = max(1e-4, 0.006 * scene_span)
    best_mask = None
    best_count = -1
    best_normal = None
    best_d = None
    for _ in range(420):
        ids = rng.choice(len(pts), 3, replace=False)
        p0, p1, p2 = pts[ids]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-9:
            continue
        normal /= norm
        d = -float(normal @ p0)
        distance = np.abs(pts @ normal + d)
        mask = distance <= threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            best_normal = normal
            best_d = d
    if best_mask is None or best_count < 100:
        raise ValueError("Ground-plane RANSAC failed")
    plane_pts = pts[best_mask]
    center = np.mean(plane_pts, axis=0)
    _, _, vt = np.linalg.svd(plane_pts - center, full_matrices=False)
    normal = vt[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    signed_camera = (np.asarray(cameras, dtype=np.float64) - center) @ normal
    if float(np.median(signed_camera)) < 0:
        normal = -normal
        signed_camera = -signed_camera
    return center, normal, {
        "sample_count": int(len(pts)),
        "inlier_count": int(best_count),
        "inlier_ratio": float(best_count / max(len(pts), 1)),
        "threshold_local": float(threshold),
        "scene_span_local": float(scene_span),
        "camera_height_local_median": float(np.median(signed_camera)),
    }


def build_ground_geometry(prediction: Any, seed: int) -> tuple[GroundGeometry, dict[str, Any]]:
    points = np.asarray(prediction.points, dtype=np.float64)
    cameras = camera_centers(prediction.extrinsics)
    origin, up, stats = estimate_ground_plane(points, cameras, seed)
    trajectory = cameras[-1] - cameras[0] if len(cameras) > 1 else np.zeros(3)
    basis_x = trajectory - up * float(trajectory @ up)
    if float(np.linalg.norm(basis_x)) < 1e-7:
        first_c2w = np.asarray(prediction.extrinsics[0, :3, :3], dtype=np.float64).T
        basis_x = first_c2w[:, 0] - up * float(first_c2w[:, 0] @ up)
    basis_x /= max(float(np.linalg.norm(basis_x)), 1e-12)
    basis_y = np.cross(up, basis_x)
    basis_y /= max(float(np.linalg.norm(basis_y)), 1e-12)
    camera_delta = cameras - origin
    point_delta = points - origin
    camera_xy = np.column_stack([camera_delta @ basis_x, camera_delta @ basis_y])
    point_xy = np.column_stack([point_delta @ basis_x, point_delta @ basis_y])
    camera_h = camera_delta @ up
    point_h = point_delta @ up
    forward_xy = []
    for ext in np.asarray(prediction.extrinsics, dtype=np.float64):
        forward = ext[:3, :3].T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        forward_xy.append([float(forward @ basis_x), float(forward @ basis_y)])
    return GroundGeometry(
        origin=origin,
        basis_x=basis_x,
        basis_y=basis_y,
        up=up,
        camera_xy=camera_xy,
        camera_height=camera_h,
        camera_forward_xy=np.asarray(forward_xy, dtype=np.float64),
        point_xy=point_xy,
        point_height=point_h,
    ), stats


def sim2_from_first_gt(
    geometry: GroundGeometry,
    gt_e: float,
    gt_n: float,
    gt_yaw: float,
    gt_height: float,
) -> tuple[np.ndarray, dict[str, float]]:
    local_height = abs(float(geometry.camera_height[0]))
    if local_height < 1e-6:
        local_height = float(np.median(np.abs(geometry.camera_height)))
    if local_height < 1e-6:
        raise ValueError("Cannot recover VGGT scale from first-frame height")
    scale = float(gt_height) / local_height
    forward = geometry.camera_forward_xy[0]
    if float(np.linalg.norm(forward)) < 1e-8 and len(geometry.camera_xy) > 1:
        forward = geometry.camera_xy[1] - geometry.camera_xy[0]
    local_angle = math.atan2(float(forward[1]), float(forward[0]))
    global_forward = np.array([math.sin(math.radians(gt_yaw)), math.cos(math.radians(gt_yaw))])
    global_angle = math.atan2(float(global_forward[1]), float(global_forward[0]))
    theta = global_angle - local_angle
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = np.array([gt_e, gt_n]) - matrix[:, :2] @ geometry.camera_xy[0]
    return matrix, {
        "scale_m_per_local": float(scale),
        "theta_deg": wrap_deg(math.degrees(theta)),
        "first_camera_height_local": float(local_height),
    }


def prior_from_overlap(
    geometry: GroundGeometry,
    frame_indices: list[int],
    previous: WindowState,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    previous_index = {int(idx): i for i, idx in enumerate(previous.frame_indices)}
    src, dst, shared = [], [], []
    for local_idx, global_idx in enumerate(frame_indices):
        if int(global_idx) not in previous_index:
            continue
        src.append(geometry.camera_xy[local_idx])
        dst.append(previous.camera_utm[previous_index[int(global_idx)]])
        shared.append(int(global_idx))
    if len(src) < 2:
        return None, {"reason": "too_few_overlap_frames", "overlap_frames": shared}
    matrix = fit_similarity(np.asarray(src), np.asarray(dst))
    if matrix is None:
        return None, {"reason": "overlap_similarity_failed", "overlap_frames": shared}
    residual = np.linalg.norm(apply_sim2(matrix, np.asarray(src)) - np.asarray(dst), axis=1)
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    scale, yaw = sim2_scale_yaw(matrix)
    return matrix, {
        "overlap_frames": shared,
        "overlap_count": int(len(shared)),
        "rmse_m": rmse,
        "scale_m_per_local": scale,
        "theta_deg": yaw,
        "accepted": bool(np.isfinite(rmse) and rmse <= OVERLAP_MAX_RMSE_M),
    }


def rasterize_prior_bev(
    geometry: GroundGeometry,
    colors_rgb: np.ndarray,
    local_to_utm: np.ndarray,
    satellite_gsd: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    point_utm = apply_sim2(local_to_utm, geometry.point_xy)
    camera_utm = apply_sim2(local_to_utm, geometry.camera_xy)
    center = np.median(camera_utm, axis=0)
    distance = np.linalg.norm(point_utm - center, axis=1)
    finite = np.isfinite(point_utm).all(axis=1) & np.isfinite(geometry.point_height)
    finite &= distance <= float(BEV_MAX_RADIUS_M)
    if int(finite.sum()) < 1000:
        finite = np.isfinite(point_utm).all(axis=1)
    pts = point_utm[finite]
    height = geometry.point_height[finite]
    colors = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)[finite]
    low = np.percentile(pts, 0.5, axis=0)
    high = np.percentile(pts, 99.5, axis=0)
    margin = max(8.0, 8.0 * float(satellite_gsd))
    min_e, min_n = low - margin
    max_e, max_n = high + margin
    width = max(32, int(math.ceil((max_e - min_e) / satellite_gsd)) + 1)
    height_px = max(32, int(math.ceil((max_n - min_n) / satellite_gsd)) + 1)
    if max(width, height_px) > BEV_MAX_SIDE_PX:
        center_e, center_n = center
        half = 0.5 * BEV_MAX_SIDE_PX * satellite_gsd
        min_e, max_e = center_e - half, center_e + half
        min_n, max_n = center_n - half, center_n + half
        width = height_px = BEV_MAX_SIDE_PX
        inside = (
            (pts[:, 0] >= min_e) & (pts[:, 0] <= max_e)
            & (pts[:, 1] >= min_n) & (pts[:, 1] <= max_n)
        )
        pts, height, colors = pts[inside], height[inside], colors[inside]
    col = np.floor((pts[:, 0] - min_e) / satellite_gsd).astype(np.int64)
    row = np.floor((max_n - pts[:, 1]) / satellite_gsd).astype(np.int64)
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height_px)
    col, row, height, colors = col[inside], row[inside], height[inside], colors[inside]
    flat = row * width + col
    order = np.lexsort((height, flat))
    flat_sorted = flat[order]
    keep = np.r_[flat_sorted[1:] != flat_sorted[:-1], True]
    selected = order[keep]
    image = np.zeros((height_px, width, 3), dtype=np.uint8)
    mask = np.zeros((height_px, width), dtype=np.uint8)
    image[row[selected], col[selected]] = colors[selected][:, ::-1]
    mask[row[selected], col[selected]] = 255
    kernel = np.ones((3, 3), np.uint8)
    image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=1)
    dilated = cv2.dilate(image, kernel, iterations=1)
    expanded_mask = cv2.dilate(mask, kernel, iterations=1)
    image[mask == 0] = dilated[mask == 0]
    mask = expanded_mask
    return image, mask, {
        "origin_e": float(min_e),
        "origin_n": float(max_n),
        "gsd": float(satellite_gsd),
        "width": int(width),
        "height": int(height_px),
        "center_utm": [float(center[0]), float(center[1])],
        "extent_m": [float(max_e - min_e), float(max_n - min_n)],
        "point_count": int(len(selected)),
    }


def pixels_to_utm(points_px: np.ndarray, origin_e: float, origin_n: float, gsd: float) -> np.ndarray:
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([origin_e + pts[:, 0] * gsd, origin_n - pts[:, 1] * gsd])


def save_matches(image0: np.ndarray, image1: np.ndarray, p0: np.ndarray, p1: np.ndarray, path: Path) -> None:
    if len(p0) == 0:
        return
    count = min(len(p0), 400)
    k0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in p0[:count]]
    k1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in p1[:count]]
    matches = [cv2.DMatch(i, i, 0) for i in range(count)]
    vis = cv2.drawMatches(image0, k0, image1, k1, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(path), vis)


def match_bev_anchor(
    legacy: Any,
    matcher: Any,
    bev_bgr: np.ndarray,
    bev_mask: np.ndarray,
    bev_meta: dict[str, Any],
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    out_dir: Path,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_match

    out_dir.mkdir(parents=True, exist_ok=True)
    center_e, center_n = bev_meta["center_utm"]
    footprint = max(bev_meta["extent_m"])
    crop_size = min(SATELLITE_MAX_CROP_M, max(250.0, footprint + 2.0 * SATELLITE_SEARCH_MARGIN_M))
    sat, sat_origin_e, sat_origin_n, sat_gsd, center_px, inside = legacy._crop_ref_map_at_utm(
        ref_map_full, region_config, REGION_NAME, REF_TYPE, center_e, center_n, crop_size
    )
    bev_input = legacy.make_raw_thermal_bgr(bev_bgr, bev_mask)
    sat_input = legacy.make_satellite_thermal_gray(sat)
    cv2.imwrite(str(out_dir / "bev_prior.png"), bev_bgr)
    cv2.imwrite(str(out_dir / "bev_mask.png"), bev_mask)
    cv2.imwrite(str(out_dir / "satellite_crop.jpg"), sat)
    cv2.imwrite(str(out_dir / "bev_match_input.jpg"), bev_input)
    cv2.imwrite(str(out_dir / "satellite_match_input.jpg"), sat_input)
    raw0, raw1, raw_conf = MINIMA_match(
        bev_input, sat_input, matcher, str(out_dir), "minima_raw_matches.jpg", need_ransac=False, show_matches=False
    )
    p0, p1, conf = [], [], []
    h0, w0 = bev_input.shape[:2]
    h1, w1 = sat_input.shape[:2]
    for a, b, c in zip(raw0, raw1, raw_conf):
        x0, y0 = int(round(float(a[0]))), int(round(float(a[1])))
        x1, y1 = int(round(float(b[0]))), int(round(float(b[1])))
        if float(c) < MINIMA_MIN_CONF:
            continue
        if not (0 <= x0 < w0 and 0 <= y0 < h0 and 0 <= x1 < w1 and 0 <= y1 < h1):
            continue
        if bev_mask[y0, x0] <= 127:
            continue
        p0.append(a)
        p1.append(b)
        conf.append(float(c))
    p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    conf = np.asarray(conf, dtype=np.float64)
    save_matches(bev_input, sat_input, p0, p1, out_dir / "minima_filtered_matches.jpg")
    if len(p0) < MINIMA_MIN_MATCHES:
        return None, {"accepted": False, "reason": "too_few_matches", "valid_matches": int(len(p0))}
    src_utm = pixels_to_utm(p0, bev_meta["origin_e"], bev_meta["origin_n"], bev_meta["gsd"])
    dst_utm = pixels_to_utm(p1, sat_origin_e, sat_origin_n, sat_gsd)
    residual, inliers, stats = similarity_ransac(
        src_utm, dst_utm, conf, MINIMA_RANSAC_THRESHOLD_M, MINIMA_MIN_MATCHES
    )
    if residual is not None:
        save_matches(bev_input, sat_input, p0[inliers], p1[inliers], out_dir / "minima_inlier_matches.jpg")
    accepted = residual is not None
    reasons = []
    if not accepted:
        reasons.append(str(stats.get("reason", "similarity_failed")))
    else:
        if float(stats.get("inlier_ratio", 0.0)) < MINIMA_MIN_INLIER_RATIO:
            reasons.append("low_inlier_ratio")
        if float(stats.get("rmse", float("inf"))) > MINIMA_MAX_RMSE_M:
            reasons.append("high_rmse")
        if not (MINIMA_RESIDUAL_SCALE_MIN <= float(stats.get("scale", 0.0)) <= MINIMA_RESIDUAL_SCALE_MAX):
            reasons.append("residual_scale_out_of_range")
    accepted = accepted and not reasons
    summary = {
        "accepted": bool(accepted),
        "reason": ";".join(reasons),
        "raw_matches": int(len(raw0)),
        "valid_matches": int(len(p0)),
        "satellite_crop_center_utm": [float(center_e), float(center_n)],
        "satellite_crop_size_m": float(crop_size),
        "satellite_center_inside": bool(inside),
        "satellite_projected_center_px": [int(center_px[0]), int(center_px[1])],
        **stats,
    }
    return residual if accepted else None, summary


def yaw_from_forward(matrix: np.ndarray, forward_xy: np.ndarray) -> np.ndarray:
    linear = np.asarray(matrix, dtype=np.float64)[:, :2]
    out = []
    for vector in np.asarray(forward_xy, dtype=np.float64):
        global_vector = linear @ vector
        if float(np.linalg.norm(global_vector)) < 1e-10:
            out.append(float("nan"))
        else:
            out.append(wrap_deg(math.degrees(math.atan2(global_vector[0], global_vector[1]))))
    return np.asarray(out, dtype=np.float64)


def circular_weighted_mean(values_deg: list[float], weights: list[float]) -> float:
    values = np.radians(np.asarray(values_deg, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)
    s = float(np.sum(w * np.sin(values)))
    c = float(np.sum(w * np.cos(values)))
    return wrap_deg(math.degrees(math.atan2(s, c)))


def optimize_global_positions(
    states: list[WindowState],
    frame_count: int,
    first_xy: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if not USE_FINAL_GLOBAL_POSE_GRAPH or frame_count < 2:
        return None, {"enabled": False}
    variable_count = frame_count - 1
    rows: list[np.ndarray] = []
    rhs_e: list[float] = []
    rhs_n: list[float] = []

    def add_equation(coeff: np.ndarray, target: np.ndarray, weight: float) -> None:
        rows.append(coeff * float(weight))
        rhs_e.append(float(target[0]) * float(weight))
        rhs_n.append(float(target[1]) * float(weight))

    odom_weight = 1.0 / max(float(POSE_GRAPH_ODOM_SIGMA_M), 1e-6)
    anchor_count = 0
    odom_count = 0
    for state in states:
        for local_idx in range(1, len(state.frame_indices)):
            i0 = int(state.frame_indices[local_idx - 1])
            i1 = int(state.frame_indices[local_idx])
            if i1 != i0 + 1:
                continue
            delta = state.camera_utm[local_idx] - state.camera_utm[local_idx - 1]
            coeff = np.zeros(variable_count, dtype=np.float64)
            if i1 > 0:
                coeff[i1 - 1] += 1.0
            target = np.asarray(delta, dtype=np.float64)
            if i0 > 0:
                coeff[i0 - 1] -= 1.0
            else:
                target = np.asarray(first_xy, dtype=np.float64) + target
            add_equation(coeff, target, odom_weight)
            odom_count += 1
        if state.anchor_accepted:
            local_idx = len(state.frame_indices) // 2
            global_idx = int(state.frame_indices[local_idx])
            if global_idx <= 0:
                continue
            coeff = np.zeros(variable_count, dtype=np.float64)
            coeff[global_idx - 1] = 1.0
            rmse = float(state.anchor_stats.get("rmse", POSE_GRAPH_ANCHOR_SIGMA_M))
            sigma = max(float(POSE_GRAPH_ANCHOR_SIGMA_M), rmse)
            add_equation(coeff, state.camera_utm[local_idx], 1.0 / sigma)
            anchor_count += 1
    if not rows:
        return None, {"enabled": True, "optimized": False, "reason": "no_equations"}
    matrix = np.vstack(rows)
    solution_e, *_ = np.linalg.lstsq(matrix, np.asarray(rhs_e), rcond=None)
    solution_n, *_ = np.linalg.lstsq(matrix, np.asarray(rhs_n), rcond=None)
    result = np.zeros((frame_count, 2), dtype=np.float64)
    result[0] = np.asarray(first_xy, dtype=np.float64)
    result[1:, 0] = solution_e
    result[1:, 1] = solution_n
    return result, {
        "enabled": True,
        "optimized": True,
        "variable_count": int(variable_count),
        "equation_count": int(len(rows)),
        "odometry_constraint_count": int(odom_count),
        "anchor_constraint_count": int(anchor_count),
        "odom_sigma_m": float(POSE_GRAPH_ODOM_SIGMA_M),
        "anchor_sigma_m": float(POSE_GRAPH_ANCHOR_SIGMA_M),
    }


def find_vggt_safetensors() -> Path | None:
    pattern = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--VGGT-1B" / "snapshots"
    candidates = sorted(pattern.glob("*/model.safetensors"))
    return candidates[-1] if candidates else None


def load_vggt_once(device: torch.device):
    sys.path.insert(0, str(ROOT / "vggt"))
    from vggt.models.vggt import VGGT

    weight_path = find_vggt_safetensors()
    if weight_path is None:
        raise FileNotFoundError(
            "VGGT model.safetensors was not found in the HuggingFace cache. "
            "Expected facebook/VGGT-1B to be downloaded locally."
        )
    from safetensors.torch import load_file

    print(f"[VGGT] loading model once: {weight_path}")
    model = VGGT(enable_track=False)
    state = load_file(str(weight_path), device="cpu")
    state = {k: v for k, v in state.items() if not k.startswith("track_head.")}
    result = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in result.missing_keys if not k.startswith("track_head.")]
    bad_unexpected = [k for k in result.unexpected_keys if not k.startswith("track_head.")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"VGGT checkpoint mismatch: missing={bad_missing[:8]}, unexpected={bad_unexpected[:8]}")
    del state
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    print(f"[VGGT] model ready on {device}")
    return model


def run_pipeline() -> Path:
    seed_everything(GLOBAL_RANDOM_SEED)
    legacy = load_module_from_path("legacy_minima_se2_runtime", ROOT / "绝了卧槽_MINIMA_SE2.py")
    vggt_helpers = load_module_from_path("vggt_window_helpers", ROOT / "参考" / "vggt_reconstructor.py")
    from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_Init

    dataset_dir = DATASET_ROOT / DATASET_NAME
    image_dir = dataset_dir / "Thermal"
    csv_path = dataset_dir / "Thermal_info.csv"
    image_paths = sorted({
        Path(p).resolve()
        for pattern in ("*.JPG", "*.jpg", "*.png")
        for p in glob.glob(str(image_dir / pattern))
    })
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    gt_df = pd.read_csv(csv_path)
    first = gt_df.iloc[0]
    first_gt = {
        "name": str(first["filename"]),
        "lat": float(first["lat"]),
        "lon": float(first["lon"]),
        "rel_height": float(first["rel_height"]),
        "abs_height": float(first["abs_height"]),
        "pitch": float(first["pitch"]),
        "roll": float(first["roll"]),
        "yaw": float(first["yaw"]),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = ROOT / "Result" / f"VGGT_Window_MINIMA_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)

    class Opt:
        device = "cuda"
        pose_priori = "yp"
        Ref_type = REF_TYPE
        resize_ratio = 1.0
        crop_size_m = 1200
        crop_gain = 1

    opt = Opt()
    opt.save_dir = str(save_dir)
    region_path = ROOT / "data" / "Regions_params" / f"{REGION_NAME}.yaml"
    with open(region_path, "r", encoding="utf-8") as file:
        region_config = yaml.safe_load(file)
    ref_map_full, _, _, _ = legacy.load_config_parameters_new(region_config, opt, REGION_NAME)
    if ref_map_full is None:
        raise RuntimeError("Cannot load satellite reference map")
    satellite_gsd = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_resolution"])
    first_e, first_n = legacy.deg2utm(REGION_NAME, region_config, first_gt["lon"], first_gt["lat"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_vggt_once(device)
    matcher = MINIMA_Init(MINIMA_METHOD)

    frame_names = [path.stem for path in image_paths]
    frame_observations: dict[int, list[dict[str, Any]]] = {}
    window_summaries: list[dict[str, Any]] = []
    states: list[WindowState] = []

    starts = list(range(0, len(image_paths), VGGT_WINDOW_STRIDE))
    starts = [s for s in starts if len(image_paths) - s >= 2]
    if VGGT_MAX_WINDOWS > 0:
        starts = starts[:VGGT_MAX_WINDOWS]
    for window_idx, start in enumerate(starts):
        end = min(start + VGGT_WINDOW_SIZE, len(image_paths))
        indices = list(range(start, end))
        paths = [image_paths[i] for i in indices]
        names = [frame_names[i] for i in indices]
        window_dir = save_dir / "windows" / f"window_{window_idx:04d}_{start:04d}_{end - 1:04d}"
        window_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[WINDOW {window_idx:04d}] frames={start}:{end} VGGT local reconstruction")
        prediction = vggt_helpers.run_vggt_reconstruction(
            model=model,
            image_paths=paths,
            device=device,
            preprocess="pad",
            target_size=VGGT_TARGET_SIZE,
            conf_percentile=VGGT_CONF_PERCENTILE,
            max_points=VGGT_MAX_POINTS,
            seed=GLOBAL_RANDOM_SEED + window_idx,
            use_depth_unproject=VGGT_USE_DEPTH_UNPROJECT,
        )
        geometry, plane_stats = build_ground_geometry(prediction, GLOBAL_RANDOM_SEED + window_idx)

        if window_idx == 0:
            prior, prior_stats = sim2_from_first_gt(
                geometry, first_e, first_n, first_gt["yaw"], first_gt["rel_height"]
            )
            prior_stats.update({"source": "first_frame_gt", "accepted": True})
        else:
            prior, prior_stats = prior_from_overlap(geometry, indices, states[-1])
            if prior is None or not bool(prior_stats.get("accepted", False)):
                raise RuntimeError(
                    f"Window {window_idx} cannot inherit a reliable Sim(2) from overlap: {prior_stats}"
                )
            prior_stats["source"] = "overlap_with_previous_corrected_window"

        bev, bev_mask, bev_meta = rasterize_prior_bev(
            geometry, prediction.colors_rgb, prior, satellite_gsd
        )
        residual, anchor_stats = match_bev_anchor(
            legacy, matcher, bev, bev_mask, bev_meta, ref_map_full, region_config, window_dir
        )
        anchor_accepted = residual is not None
        if residual is not None and ANCHOR_CONTINUITY_GATE_ENABLED:
            prior_center = apply_sim2(prior, geometry.camera_xy[[len(indices) // 2]])[0]
            candidate_matrix = compose_sim2(residual, prior)
            candidate_center = apply_sim2(candidate_matrix, geometry.camera_xy[[len(indices) // 2]])[0]
            innovation = float(np.linalg.norm(candidate_center - prior_center))
            _, residual_yaw = sim2_scale_yaw(residual)
            anchor_stats["position_innovation_m"] = innovation
            anchor_stats["yaw_innovation_deg"] = residual_yaw
            if innovation > ANCHOR_MAX_POSITION_INNOVATION_M:
                anchor_accepted = False
                anchor_stats["accepted"] = False
                anchor_stats["reason"] = "position_innovation_too_large"
            elif abs(residual_yaw) > ANCHOR_MAX_YAW_INNOVATION_DEG:
                anchor_accepted = False
                anchor_stats["accepted"] = False
                anchor_stats["reason"] = "yaw_innovation_too_large"

        final_matrix = compose_sim2(residual, prior) if anchor_accepted else prior.copy()
        if window_idx == 0:
            final_matrix[:, 2] = np.array([first_e, first_n]) - final_matrix[:, :2] @ geometry.camera_xy[0]
            anchor_stats["first_frame_gt_locked"] = True
        camera_utm = apply_sim2(final_matrix, geometry.camera_xy)
        camera_yaw = yaw_from_forward(final_matrix, geometry.camera_forward_xy)
        weight = ANCHOR_ACCEPTED_WEIGHT if anchor_accepted else PROPAGATED_WINDOW_WEIGHT
        state = WindowState(
            window_idx=window_idx,
            frame_indices=indices,
            frame_names=names,
            geometry=geometry,
            local_to_utm=final_matrix,
            camera_utm=camera_utm,
            camera_yaw=camera_yaw,
            anchor_accepted=anchor_accepted,
            anchor_stats=anchor_stats,
        )
        states.append(state)
        for local_idx, global_idx in enumerate(indices):
            frame_observations.setdefault(global_idx, []).append({
                "e": float(camera_utm[local_idx, 0]),
                "n": float(camera_utm[local_idx, 1]),
                "yaw": float(camera_yaw[local_idx]),
                "weight": float(weight),
                "window_idx": int(window_idx),
                "anchor_accepted": bool(anchor_accepted),
            })
        summary = {
            "window_idx": int(window_idx),
            "start_idx": int(start),
            "end_idx": int(end),
            "frame_names": names,
            "prior": prior_stats,
            "ground_plane": plane_stats,
            "bev": bev_meta,
            "anchor": anchor_stats,
            "anchor_accepted": bool(anchor_accepted),
            "local_to_utm_sim2": final_matrix.tolist(),
            "camera_utm": camera_utm.tolist(),
            "camera_yaw_deg": camera_yaw.tolist(),
        }
        window_summaries.append(summary)
        with open(window_dir / "window_result.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
        print(
            f"[WINDOW {window_idx:04d}] anchor={'accepted' if anchor_accepted else 'propagated'} "
            f"inliers={anchor_stats.get('inlier_count', 0)} rmse={anchor_stats.get('rmse')}"
        )
        del prediction
        if device.type == "cuda":
            torch.cuda.empty_cache()

    optimized_frame_count = max(frame_observations.keys()) + 1 if frame_observations else 0
    optimized_xy, pose_graph_summary = optimize_global_positions(
        states, optimized_frame_count, np.array([first_e, first_n], dtype=np.float64)
    )
    trajectory: dict[str, Any] = {}
    for idx, name in enumerate(frame_names):
        observations = frame_observations.get(idx, [])
        if not observations:
            continue
        weights = np.asarray([o["weight"] for o in observations], dtype=np.float64)
        weights /= max(float(weights.sum()), 1e-12)
        e = float(np.sum(weights * np.asarray([o["e"] for o in observations])))
        n = float(np.sum(weights * np.asarray([o["n"] for o in observations])))
        if optimized_xy is not None:
            e = float(optimized_xy[idx, 0])
            n = float(optimized_xy[idx, 1])
        yaw_values = [o["yaw"] for o in observations if np.isfinite(o["yaw"])]
        yaw_weights = [o["weight"] for o in observations if np.isfinite(o["yaw"])]
        yaw = circular_weighted_mean(yaw_values, yaw_weights) if yaw_values else 0.0
        if idx == 0:
            e, n, yaw = float(first_e), float(first_n), float(first_gt["yaw"])
        trajectory[name] = {
            "Translation_UTM": [e, n, float(first_gt["rel_height"])],
            "Yaw_deg": float(yaw),
            "Pitch_deg": float(first_gt["pitch"]) if idx == 0 else 0.0,
            "Roll_deg": float(first_gt["roll"]) if idx == 0 else 0.0,
            "Height": float(first_gt["rel_height"]),
            "VGGT_Window_Observations": observations,
        }
    trajectory["_vggt_window_minima"] = {
        "model_load_count": 1,
        "window_size": int(VGGT_WINDOW_SIZE),
        "window_overlap": int(VGGT_WINDOW_OVERLAP),
        "window_stride": int(VGGT_WINDOW_STRIDE),
        "window_count": int(len(window_summaries)),
        "accepted_anchor_count": int(sum(bool(w["anchor_accepted"]) for w in window_summaries)),
        "first_frame_gt_locked": True,
        "local_anchor_policy": "apply_each_accepted_anchor_to_the_current_window_before_next_window",
        "pose_graph": pose_graph_summary,
        "window_summaries": window_summaries,
    }
    trajectory_path = save_dir / "global_poses_utm.json"
    with open(trajectory_path, "w", encoding="utf-8") as file:
        json.dump(trajectory, file, indent=2, ensure_ascii=False)
    with open(save_dir / "window_anchor_summary.json", "w", encoding="utf-8") as file:
        json.dump(trajectory["_vggt_window_minima"], file, indent=2, ensure_ascii=False)

    legacy.visualize_comparison_on_map(
        global_trajectory=trajectory,
        csv_path=str(csv_path),
        region=REGION_NAME,
        opt=opt,
        region_config=region_config,
        ref_map_full=ref_map_full,
        out_dir=str(save_dir),
        crop_size_m=2500,
        stream_window=VGGT_WINDOW_SIZE,
        stream_stride=VGGT_WINDOW_STRIDE,
        color_pred_by_segment=True,
        draw_trajectory_lines=True,
        draw_trajectory_arrows=True,
    )
    legacy.compute_and_save_trajectory_metrics(
        global_trajectory=trajectory,
        csv_path=str(csv_path),
        region=REGION_NAME,
        region_config=region_config,
        out_dir=str(save_dir),
        runtime_sec=time.perf_counter() - pipeline_start,
        output_name="trajectory_metrics.pkl",
        label="vggt_window_minima_local_anchor",
    )
    print(f"\n[Done] VGGT window MINIMA pipeline: {save_dir}")
    print(f"  trajectory: {trajectory_path}")
    print(f"  anchors:    {save_dir / 'window_anchor_summary.json'}")
    return save_dir


pipeline_start = time.perf_counter()


if __name__ == "__main__":
    run_pipeline()
