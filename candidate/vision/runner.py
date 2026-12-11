"""
Dual-mode (video file + live stream) entry point and core `process_frame` API
for Level 3 Prompt-Driven Object Segmentation & Localization.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, Generator, Optional, Tuple

import cv2
import numpy as np

# Ensure local imports work whether run as `python candidate/vision/runner.py` or imported
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from grounder import AsyncGrounderWorker, VisionGrounder  # noqa: E402
from segmenter_tracker import SegmenterTracker  # noqa: E402


STATUS_COLORS = {
    "TRACKING": (60, 220, 90),
    "REACQUIRING": (40, 190, 255),
    "LOST": (60, 70, 240),
}


def draw_overlay(frame_bgr: np.ndarray, mask: np.ndarray, rec: Dict[str, Any]) -> np.ndarray:
    """Render semi-transparent mask, cleaned contour, centroid crosshair, orientation arrow, and HUD."""
    vis = frame_bgr.copy()
    status = rec["status"]
    color = STATUS_COLORS.get(status, (200, 200, 200))

    if rec["area_px"] > 0 and mask is not None:
        # Semi-transparent mask tint
        tint = np.zeros_like(vis)
        tint[mask > 0] = color
        vis = cv2.addWeighted(vis, 1.0, tint, 0.35, 0)

        # Cleaned contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)

        # Bounding box
        x, y, bw, bh = rec["bbox"]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)

        # Centroid crosshair & principal-axis orientation arrow
        if rec["centroid_px"] is not None:
            cx, cy = int(round(rec["centroid_px"][0])), int(round(rec["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            if rec["orientation_deg"] is not None:
                rad = math.radians(rec["orientation_deg"])
                arrow_len = max(24, int(0.45 * max(bw, bh)))
                ex = int(round(cx + arrow_len * math.cos(rad)))
                ey = int(round(cy + arrow_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 180, 255), 2, tipLength=0.25)

    # Top-left HUD badge
    cv2.rectangle(vis, (8, 8), (390, 62), (18, 22, 28), -1)
    cv2.putText(
        vis,
        f"{status} | FPS: {rec['fps_instant']:.1f} | Area: {rec['area_px']} px",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
    angle_str = f"{rec['orientation_deg']:.1f} deg" if rec["orientation_deg"] is not None else "n/a"
    vlm_str = f"{rec['vlm_sync_age_ms']:.0f} ms" if rec["vlm_sync_age_ms"] is not None else "pending"
    cv2.putText(
        vis,
        f"Theta: {angle_str} | VLM age: {vlm_str}",
        (16, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 225, 230),
        1,
        cv2.LINE_AA,
    )
    return vis


class VisionPipeline:
    """Unified frame-processing pipeline for both live streams and video files."""

    def __init__(
        self,
        grounder_mode: str = "auto",
        mock_response: Optional[Dict[str, Any]] = None,
        keyframe_interval_ms: float = 2000.0,
    ) -> None:
        self.grounder = VisionGrounder(mode=grounder_mode, mock_response=mock_response)
        self.worker = AsyncGrounderWorker(self.grounder)
        self.tracker = SegmenterTracker(
            self.worker,
            keyframe_interval_ms=keyframe_interval_ms,
        )
        self.last_mask: Optional[np.ndarray] = None

    def process_frame(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        record, mask = self.tracker.process_frame(frame, timestamp_ms, description)
        dt = max(1e-6, time.perf_counter() - t0)
        record["fps_instant"] = round(1.0 / dt, 2)
        record["latency_ms"] = round(dt * 1000.0, 3)
        self.last_mask = mask
        return record


def iter_video_frames(video_path: str) -> Generator[Tuple[np.ndarray, float, float], None, None]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (idx * 1000.0) / fps
            yield frame, ts_ms, fps
            idx += 1
    finally:
        cap.release()


def iter_live_frames(live_source: str, default_fps: float = 30.0) -> Generator[Tuple[np.ndarray, float, float], None, None]:
    if os.path.isdir(live_source):
        files = sorted(
            glob.glob(os.path.join(live_source, "*.png"))
            + glob.glob(os.path.join(live_source, "*.jpg"))
            + glob.glob(os.path.join(live_source, "*.jpeg"))
        )
        if not files:
            raise RuntimeError(f"No image frames found in directory: {live_source}")
        for idx, fpath in enumerate(files):
            frame = cv2.imread(fpath)
            if frame is None:
                continue
            yield frame, (idx * 1000.0) / default_fps, default_fps
        return

    if not (live_source.isdigit() or live_source.startswith(("http://", "https://", "rtsp://")) or os.path.exists(live_source)):
        raise RuntimeError(
            f"Live source '{live_source}' does not exist. Pass a camera index (0), an existing frame directory, or a stream URL."
        )

    src: Any = int(live_source) if live_source.isdigit() else live_source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live source: {live_source}")
    t_start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (time.perf_counter() - t_start) * 1000.0
            yield frame, ts_ms, default_fps
    finally:
        cap.release()


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    out_dir: str = os.path.join(_HERE, "out"),
    grounder_mode: str = "auto",
    mock_response: Optional[Dict[str, Any]] = None,
    max_frames: Optional[int] = None,
    preview: bool = False,
) -> Dict[str, Any]:
    if not video and not live:
        raise ValueError("Provide either --video <path> or --live <cam|dir|url>.")

    os.makedirs(out_dir, exist_ok=True)
    tracks_path = os.path.join(out_dir, "tracks.jsonl")
    video_out_path = os.path.join(out_dir, "annotated.mp4")

    pipeline = VisionPipeline(grounder_mode=grounder_mode, mock_response=mock_response)
    frame_iter = iter_video_frames(video) if video else iter_live_frames(live or "0")

    writer = None
    latencies_ms = []
    statuses = []

    with open(tracks_path, "w", encoding="utf-8") as tracks_fh:
        for idx, (frame, ts_ms, src_fps) in enumerate(frame_iter):
            if max_frames is not None and idx >= max_frames:
                break
            rec = pipeline.process_frame(frame, ts_ms, prompt)
            latencies_ms.append(rec["latency_ms"])
            statuses.append(rec["status"])
            tracks_fh.write(json.dumps(rec) + "\n")

            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(video_out_path, fourcc, min(60.0, max(10.0, src_fps)), (w, h))

            annotated = draw_overlay(frame, pipeline.last_mask, rec)
            writer.write(annotated)

            if preview:
                cv2.imshow("ATLAS Level 3 Vision", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if writer is not None:
        writer.release()
    if preview:
        cv2.destroyAllWindows()

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    return {
        "frames_processed": len(latencies_ms),
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "avg_fps": round(avg_fps, 2),
        "tracks_path": tracks_path,
        "annotated_path": video_out_path,
        "statuses": statuses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 3 Prompt-Driven Object Segmentation & Localization")
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Camera index (0), frame directory, or stream URL")
    parser.add_argument("--out-dir", default=os.path.join(_HERE, "out"), help="Output directory")
    parser.add_argument("--grounder", default="auto", choices=["auto", "live", "offline"], help="Grounder mode")
    parser.add_argument("--mock-grounding", default=None, help="Optional JSON string or file path for mock VLM response")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames limit")
    parser.add_argument("--preview", action="store_true", help="Show live OpenCV preview window")
    args = parser.parse_args()

    mock_data = None
    if args.mock_grounding:
        if os.path.isfile(args.mock_grounding):
            with open(args.mock_grounding, "r", encoding="utf-8") as fh:
                mock_data = json.load(fh)
        else:
            mock_data = json.loads(args.mock_grounding)

    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        out_dir=args.out_dir,
        grounder_mode=args.grounder,
        mock_response=mock_data,
        max_frames=args.max_frames,
        preview=args.preview,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
