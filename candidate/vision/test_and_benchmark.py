"""
Verification & CPU FPS Benchmark Suite for Level 3 Vision Pipeline.

Tests:
  1. Synthetic rotated-shape mask-geometry unit test (centroid, area, orientation_deg).
  2. End-to-end sample video with absence/re-entry verifying TRACKING -> LOST -> TRACKING,
     plus live frame-directory mode.
  3. Sustained >= 15 FPS CPU benchmark at 640x480 (average & p95 latency).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from runner import VisionPipeline, run_pipeline  # noqa: E402
from segmenter_tracker import extract_mask_geometry  # noqa: E402


def test_mask_geometry_rotated_shape() -> None:
    h, w = 480, 640
    mask = np.zeros((h, w), dtype=np.uint8)
    true_cx, true_cy = 340.0, 210.0
    box_w, box_h = 120.0, 44.0
    true_angle_deg = 35.0

    rect = ((true_cx, true_cy), (box_w, box_h), true_angle_deg)
    pts = np.int32(np.round(cv2.boxPoints(rect)))
    cv2.fillPoly(mask, [pts], 255)

    geom = extract_mask_geometry(mask)
    expected_area = box_w * box_h
    assert geom.centroid_px is not None
    err_cx = abs(geom.centroid_px[0] - true_cx)
    err_cy = abs(geom.centroid_px[1] - true_cy)
    err_area_pct = abs(geom.area_px - expected_area) / expected_area * 100.0
    assert geom.orientation_deg is not None
    # Account for 180-deg periodicity of principal axis
    ang_diff = abs((geom.orientation_deg - true_angle_deg + 90.0) % 180.0 - 90.0)

    assert err_cx <= 1.0, f"Centroid X error too large: {err_cx}"
    assert err_cy <= 1.0, f"Centroid Y error too large: {err_cy}"
    assert geom.area_px == int(np.count_nonzero(mask)), "Area must match exact binary pixel count"
    assert err_area_pct <= 3.0, f"Continuous area error too large: {err_area_pct:.2f}%"
    assert ang_diff <= 1.5, f"Orientation error too large: {ang_diff:.2f} deg"

    print(
        f"[PASS] Mask geometry unit test: centroid={geom.centroid_px} (err=({err_cx:.2f}, {err_cy:.2f})px), "
        f"area={geom.area_px}px (err={err_area_pct:.2f}%), theta={geom.orientation_deg} deg (err={ang_diff:.2f} deg)"
    )


def _render_synthetic_frame(
    idx: int, w: int = 640, h: int = 480, include_target: bool = True
) -> np.ndarray:
    frame = np.full((h, w, 3), (45, 48, 54), dtype=np.uint8)
    # Subtle grid background
    for gx in range(0, w, 64):
        cv2.line(frame, (gx, 0), (gx, h), (60, 64, 70), 1)
    for gy in range(0, h, 64):
        cv2.line(frame, (0, gy), (w, gy), (60, 64, 70), 1)

    # Distractor blue object on the right
    cv2.circle(frame, (520, 340), 34, (210, 100, 40), -1)

    if include_target:
        # Moving & rotating red module (smooth continuous trajectory, no wrap-around teleport)
        cx = int(120 + idx * 5.5)
        cy = int(240 + 55 * np.sin(idx * 0.12))
        angle = (idx * 3.0) % 180.0
        rect = ((float(cx), float(cy)), (86.0, 42.0), float(angle))
        pts = np.int32(np.round(cv2.boxPoints(rect)))
        cv2.fillPoly(frame, [pts], (35, 35, 225))
    return frame


def test_end_to_end_video_and_live() -> None:
    out_dir = os.path.join(_HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    sample_video = os.path.join(out_dir, "sample_input.mp4")

    writer = cv2.VideoWriter(sample_video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
    for idx in range(65):
        # Frames 25..44: object absent (occlusion / out-of-view)
        present = not (25 <= idx <= 44)
        frame = _render_synthetic_frame(idx, include_target=present)
        writer.write(frame)
    writer.release()

    summary = run_pipeline(
        prompt="the red module moving across the table",
        video=sample_video,
        out_dir=out_dir,
        grounder_mode="offline",
    )

    assert summary["frames_processed"] == 65
    assert os.path.isfile(summary["tracks_path"])
    assert os.path.isfile(summary["annotated_path"])

    with open(summary["tracks_path"], "r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]

    required_keys = {
        "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm",
        "bbox", "orientation_deg", "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms",
    }
    assert required_keys.issubset(rows[0].keys())

    # Verify initial tracking, absence -> LOST (area_px == 0), and re-acquisition -> TRACKING
    early_track = any(r["status"] == "TRACKING" and r["area_px"] > 500 for r in rows[2:25])
    absent_lost = any(r["status"] == "LOST" and r["area_px"] == 0 for r in rows[28:45])
    reacquired = any(r["status"] == "TRACKING" and r["area_px"] > 500 for r in rows[48:65])
    assert early_track, "Failed to enter TRACKING on early frames"
    assert absent_lost, "Failed to report LOST with area_px=0 during absence"
    assert reacquired, "Failed to re-acquire TRACKING after object returned"

    # Also verify live frame-directory mode on 5 frames
    tmp_dir = tempfile.mkdtemp(prefix="atlas_live_test_")
    try:
        for i in range(5):
            cv2.imwrite(os.path.join(tmp_dir, f"frame_{i:03d}.png"), _render_synthetic_frame(i, include_target=True))
        live_out = os.path.join(tmp_dir, "out")
        live_summary = run_pipeline(
            prompt="the red module",
            live=tmp_dir,
            out_dir=live_out,
            grounder_mode="offline",
        )
        assert live_summary["frames_processed"] == 5
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(
        f"[PASS] End-to-end video + live dir test: 65 frames, "
        f"avg_fps={summary['avg_fps']} (avg={summary['avg_latency_ms']}ms, p95={summary['p95_latency_ms']}ms)"
    )


def benchmark_cpu_fps(num_frames: int = 120) -> None:
    pipeline = VisionPipeline(grounder_mode="offline", keyframe_interval_ms=2000.0)
    frames = [_render_synthetic_frame(i, include_target=True) for i in range(num_frames)]

    # Warmup (triggers initial async grounding)
    pipeline.process_frame(frames[0], 0.0, "the red module")
    time.sleep(0.05)

    latencies_ms = []
    for i, frame in enumerate(frames):
        rec = pipeline.process_frame(frame, (i + 1) * 33.33, "the red module")
        latencies_ms.append(rec["latency_ms"])

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    avg_fps = 1000.0 / avg_ms
    assert avg_fps >= 15.0, f"CPU FPS below 15 FPS requirement: {avg_fps:.2f}"
    print(
        f"[PASS] Sustained CPU FPS benchmark ({num_frames} frames @ 640x480): "
        f"{avg_fps:.1f} FPS | avg={avg_ms:.2f} ms | p95={p95_ms:.2f} ms"
    )


if __name__ == "__main__":
    test_mask_geometry_rotated_shape()
    test_end_to_end_video_and_live()
    benchmark_cpu_fps(120)
