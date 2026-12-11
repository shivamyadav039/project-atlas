"""
High-FPS local segmentation, mask propagation, morphological cleaning,
and moment-based spatial geometry extraction for Level 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from grounder import AsyncGrounderWorker, GroundingResult


@dataclass
class MaskGeometry:
    area_px: int
    area_pct: float
    centroid_px: Optional[Tuple[float, float]]
    centroid_norm: Optional[Tuple[float, float]]
    bbox: Tuple[int, int, int, int]
    orientation_deg: Optional[float]
    obb_points: Optional[np.ndarray] = None


def extract_mask_geometry(
    mask: np.ndarray,
    full_shape: Optional[Tuple[int, int]] = None,
    offset_xy: Tuple[int, int] = (0, 0),
) -> MaskGeometry:
    """
    Compute exact spatial geometry directly from a binary segmentation mask (0/255).
    Supports ROI-scoped masks via `full_shape=(H, W)` and `offset_xy=(x0, y0)`
    to avoid scanning empty background pixels. No bounding-box shortcuts are used.
    """
    mh, mw = mask.shape[:2]
    h, w = full_shape if full_shape is not None else (mh, mw)
    ox, oy = offset_xy
    total_px = max(1, h * w)
    binary = (mask > 0).astype(np.uint8)
    area_px = int(cv2.countNonZero(binary))
    if area_px == 0:
        return MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=(0, 0, 0, 0),
            orientation_deg=None,
            obb_points=None,
        )

    m = cv2.moments(binary, binaryImage=True)
    m00 = m["m00"] if m["m00"] > 0 else float(area_px)
    cx = float(m["m10"] / m00) + ox
    cy = float(m["m01"] / m00) + oy

    # Principal axis orientation from second-order central moments (translation-invariant)
    mu20 = m["mu20"]
    mu02 = m["mu02"]
    mu11 = m["mu11"]
    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        orientation_deg = 0.0
    else:
        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        orientation_deg = float(math.degrees(theta_rad))

    x, y, bw, bh = cv2.boundingRect(binary)
    return MaskGeometry(
        area_px=area_px,
        area_pct=round(100.0 * area_px / total_px, 4),
        centroid_px=(round(cx, 2), round(cy, 2)),
        centroid_norm=(round(cx / w, 5), round(cy / h, 5)),
        bbox=(int(x + ox), int(y + oy), int(bw), int(bh)),
        orientation_deg=round(orientation_deg, 2),
        obb_points=None,
    )


def clean_binary_mask(
    prob_map: np.ndarray,
    threshold: int = 115,
    min_area_px: int = 40,
    pred_center: Optional[Tuple[float, float]] = None,
    expected_area: Optional[float] = None,
    max_jump_px: float = 160.0,
) -> np.ndarray:
    """
    Threshold probability map, run morphological open/close denoising,
    and select the best connected component respecting spatial/area gates.
    """
    h, w = prob_map.shape[:2]
    _, raw = cv2.threshold(prob_map, threshold, 255, cv2.THRESH_BINARY)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=np.uint8)

    best_idx = -1
    best_score = -1.0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        score = float(area)
        if pred_center is not None:
            dist = math.hypot(cx - pred_center[0], cy - pred_center[1])
            if dist > max_jump_px:
                continue
            score *= math.exp(-dist / max(40.0, max_jump_px * 0.5))
        if expected_area is not None and expected_area > 0:
            ratio = min(area, expected_area) / max(area, expected_area)
            if ratio < 0.15:
                continue
            score *= (0.4 + 0.6 * ratio)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return np.zeros((h, w), dtype=np.uint8)

    out = np.zeros((h, w), dtype=np.uint8)
    out[labels == best_idx] = 255
    return out


class SegmenterTracker:
    """
    Combines asynchronous VLM/LLM grounding with a >=15 FPS local
    HSV-backprojection + LAB color-contrast mask tracker.
    """

    def __init__(
        self,
        async_worker: AsyncGrounderWorker,
        keyframe_interval_ms: float = 2000.0,
        reacquire_patience: int = 3,
        max_jump_frac: float = 0.25,
    ) -> None:
        self.worker = async_worker
        self.keyframe_interval_ms = keyframe_interval_ms
        self.reacquire_patience = reacquire_patience
        self.max_jump_frac = max_jump_frac

        self.status: str = "REACQUIRING"
        self.frame_idx: int = 0
        self.last_grounding_ms: Optional[float] = None
        self.last_submit_ms: Optional[float] = None
        self.miss_count: int = 0

        # Appearance model
        self._fg_hist: Optional[np.ndarray] = None
        self._bg_hist: Optional[np.ndarray] = None
        self._fg_lab: Optional[np.ndarray] = None
        self._last_bbox: Optional[Tuple[int, int, int, int]] = None
        self._last_centroid: Optional[Tuple[float, float]] = None
        self._velocity_px_s: Tuple[float, float] = (0.0, 0.0)
        self._last_timestamp_ms: Optional[float] = None
        self._expected_area: Optional[float] = None
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._mask_buf: Optional[np.ndarray] = None

    def _fit_appearance_model(
        self, frame_bgr: np.ndarray, bbox_norm: Tuple[float, float, float, float]
    ) -> None:
        h, w = frame_bgr.shape[:2]
        nx, ny, nw, nh = bbox_norm
        x0 = max(0, min(w - 2, int(nx * w)))
        y0 = max(0, min(h - 2, int(ny * h)))
        bw = max(4, min(w - x0, int(nw * w)))
        bh = max(4, min(h - y0, int(nh * h)))

        # Core foreground region (inner 60% of grounded box to avoid background edges)
        pad_x = int(bw * 0.20)
        pad_y = int(bh * 0.20)
        cx0 = min(w - 2, x0 + pad_x)
        cy0 = min(h - 2, y0 + pad_y)
        cx1 = max(cx0 + 2, x0 + bw - pad_x)
        cy1 = max(cy0 + 2, y0 + bh - pad_y)

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)

        fg_mask = np.zeros((h, w), dtype=np.uint8)
        fg_mask[cy0:cy1, cx0:cx1] = 255
        # Filter very low-saturation/dark pixels only if core has enough saturated pixels
        fg_hist = cv2.calcHist([hsv], [0, 1], fg_mask, [24, 16], [0, 180, 0, 256])
        cv2.normalize(fg_hist, fg_hist, 0, 255, cv2.NORM_MINMAX)

        # Surrounding background ring for contrast suppression
        rx0 = max(0, x0 - int(bw * 0.5))
        ry0 = max(0, y0 - int(bh * 0.5))
        rx1 = min(w, x0 + bw + int(bw * 0.5))
        ry1 = min(h, y0 + bh + int(bh * 0.5))
        bg_mask = np.zeros((h, w), dtype=np.uint8)
        bg_mask[ry0:ry1, rx0:rx1] = 255
        bg_mask[y0:y0 + bh, x0:x0 + bw] = 0
        if cv2.countNonZero(bg_mask) > 20:
            bg_hist = cv2.calcHist([hsv], [0, 1], bg_mask, [24, 16], [0, 180, 0, 256])
            cv2.normalize(bg_hist, bg_hist, 0, 1.0, cv2.NORM_MINMAX)
            # Suppress histogram bins that are heavily shared with the local background
            ratio_hist = fg_hist * np.clip(1.0 - 0.75 * bg_hist, 0.05, 1.0)
            cv2.normalize(ratio_hist, ratio_hist, 0, 255, cv2.NORM_MINMAX)
            self._fg_hist = ratio_hist.astype(np.float32)
        else:
            self._fg_hist = fg_hist.astype(np.float32)

        core_lab = lab[cy0:cy1, cx0:cx1].reshape(-1, 3)
        self._fg_lab = np.median(core_lab, axis=0).astype(np.float32)
        self._last_bbox = (x0, y0, bw, bh)
        self._last_centroid = (x0 + bw * 0.5, y0 + bh * 0.5)
        self._expected_area = float(bw * bh * 0.65)

    def _compute_prob_crop(
        self, frame_bgr: np.ndarray, roi: Optional[Tuple[int, int, int, int]]
    ) -> Tuple[np.ndarray, int, int]:
        h, w = frame_bgr.shape[:2]
        if self._fg_hist is None or self._fg_lab is None:
            return np.zeros((h, w), dtype=np.uint8), 0, 0

        if roi is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            x0, y0, x1, y1 = roi
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return np.zeros((0, 0), dtype=np.uint8), x0, y0

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0, 1], self._fg_hist, [0, 180, 0, 256], 1.0)

        # Fast L1 chromaticity similarity in LAB (avoids float32 sqrt/exp allocations)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.int16)
        fg_l, fg_a, fg_b = int(self._fg_lab[0]), int(self._fg_lab[1]), int(self._fg_lab[2])
        dist = (
            (np.abs(lab[:, :, 0] - fg_l) >> 2)
            + np.abs(lab[:, :, 1] - fg_a)
            + np.abs(lab[:, :, 2] - fg_b)
        )
        lab_sim = np.clip(255 - (dist * 4), 0, 255).astype(np.uint8)

        combined = cv2.addWeighted(backproj.astype(np.uint8), 0.55, lab_sim, 0.45, 0)
        combined = cv2.GaussianBlur(combined, (5, 5), 0)
        return combined, x0, y0

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp_ms: float, description: str
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        h, w = frame_bgr.shape[:2]
        dt_s = (
            max(1e-3, (timestamp_ms - self._last_timestamp_ms) / 1000.0)
            if self._last_timestamp_ms is not None
            else 0.033
        )

        # 1. Poll any completed async VLM grounding result (non-blocking)
        new_ground = self.worker.poll_new_result()
        if new_ground is not None:
            self.last_grounding_ms = new_ground.timestamp_ms
            if new_ground.found and new_ground.bbox_norm is not None:
                self._fit_appearance_model(frame_bgr, new_ground.bbox_norm)
                self.miss_count = 0
                if self.status == "LOST":
                    self.status = "REACQUIRING"
            else:
                self.miss_count = self.reacquire_patience + 1
                self.status = "LOST"

        # 2. Schedule async VLM grounding if needed (never blocks frame loop)
        need_initial = self.last_grounding_ms is None and self.last_submit_ms is None
        need_keyframe = (
            self.last_submit_ms is not None
            and (timestamp_ms - self.last_submit_ms) >= self.keyframe_interval_ms
        )
        need_reacquire = self.status in ("REACQUIRING", "LOST") and (
            self.last_submit_ms is None or (timestamp_ms - self.last_submit_ms) >= 350.0
        )
        if need_initial or need_keyframe or need_reacquire:
            if self.worker.submit_if_idle(frame_bgr, timestamp_ms, description):
                self.last_submit_ms = timestamp_ms

        # 3. Local high-FPS segmentation & mask geometry extraction (ROI-scoped)
        if self._mask_buf is None or self._mask_buf.shape != (h, w):
            self._mask_buf = np.zeros((h, w), dtype=np.uint8)
        else:
            self._mask_buf.fill(0)
        mask = self._mask_buf

        pred_center = None
        geom = MaskGeometry(
            area_px=0, area_pct=0.0, centroid_px=None, centroid_norm=None,
            bbox=(0, 0, 0, 0), orientation_deg=None, obb_points=None,
        )
        was_tracking = self.status == "TRACKING"
        if self._fg_hist is not None:
            if self._last_centroid is not None and was_tracking:
                px = self._last_centroid[0] + self._velocity_px_s[0] * min(dt_s, 0.2)
                py = self._last_centroid[1] + self._velocity_px_s[1] * min(dt_s, 0.2)
                pred_center = (max(0.0, min(float(w), px)), max(0.0, min(float(h), py)))

            # Narrow ROI while TRACKING, full frame while REACQUIRING or LOST
            roi = None
            if was_tracking and self._last_bbox is not None and pred_center is not None:
                _, _, bw, bh = self._last_bbox
                pad = max(80, int(max(bw, bh) * 1.4))
                rx0 = max(0, int(pred_center[0] - pad))
                ry0 = max(0, int(pred_center[1] - pad))
                rx1 = min(w, int(pred_center[0] + pad))
                ry1 = min(h, int(pred_center[1] + pad))
                roi = (rx0, ry0, rx1, ry1)

            prob_crop, ox, oy = self._compute_prob_crop(frame_bgr, roi)
            if prob_crop.size > 0:
                max_jump = self.max_jump_frac * math.hypot(w, h)
                min_area = max(45, int(0.0005 * h * w))
                local_pred = (
                    (pred_center[0] - ox, pred_center[1] - oy)
                    if (self.status == "TRACKING" and pred_center is not None)
                    else None
                )
                crop_mask = clean_binary_mask(
                    prob_crop,
                    threshold=120,
                    min_area_px=min_area,
                    pred_center=local_pred,
                    expected_area=self._expected_area,
                    max_jump_px=max_jump,
                )
                geom = extract_mask_geometry(crop_mask, full_shape=(h, w), offset_xy=(ox, oy))
                if geom.area_px > 0:
                    ch, cw = crop_mask.shape[:2]
                    mask[oy:oy + ch, ox:ox + cw] = crop_mask
        displacement_px = 0.0

        if geom.area_px > 0 and geom.centroid_px is not None:
            if self._last_centroid is not None and was_tracking:
                dx = geom.centroid_px[0] - self._last_centroid[0]
                dy = geom.centroid_px[1] - self._last_centroid[1]
                displacement_px = math.hypot(dx, dy)
                inst_vx = dx / dt_s
                inst_vy = dy / dt_s
                self._velocity_px_s = (
                    0.6 * self._velocity_px_s[0] + 0.4 * inst_vx,
                    0.6 * self._velocity_px_s[1] + 0.4 * inst_vy,
                )
            else:
                self._velocity_px_s = (0.0, 0.0)
            self._last_centroid = geom.centroid_px
            self._last_bbox = geom.bbox
            self._expected_area = 0.8 * (self._expected_area or geom.area_px) + 0.2 * geom.area_px
            self.miss_count = 0
            self.status = "TRACKING"
        else:
            self.miss_count += 1
            self._velocity_px_s = (0.0, 0.0)
            if self.miss_count > self.reacquire_patience:
                self.status = "LOST"
            elif self.status == "TRACKING":
                self.status = "REACQUIRING"

        vlm_sync_age_ms = (
            round(timestamp_ms - self.last_grounding_ms, 2)
            if self.last_grounding_ms is not None
            else None
        )

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": self.status,
            "centroid_px": list(geom.centroid_px) if geom.centroid_px is not None else None,
            "centroid_norm": list(geom.centroid_norm) if geom.centroid_norm is not None else None,
            "bbox": list(geom.bbox),
            "orientation_deg": geom.orientation_deg,
            "area_px": geom.area_px,
            "area_pct": geom.area_pct,
            "displacement_px": round(displacement_px, 2),
            "velocity_px_s": [round(self._velocity_px_s[0], 1), round(self._velocity_px_s[1], 1)],
            "vlm_sync_age_ms": vlm_sync_age_ms,
        }

        self.frame_idx += 1
        self._last_timestamp_ms = timestamp_ms
        return record, mask
