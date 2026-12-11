# Level 3 Engineering Answers

1. **Hybrid Architecture & Sampling Rate**:
   In [`grounder.py`](../vision/grounder.py) and [`segmenter_tracker.py`](../vision/segmenter_tracker.py), slow plain-English VLM/LLM grounding runs in a non-blocking single-slot background thread (`AsyncGrounderWorker`) on startup, periodic keyframes (`2000 ms`), and `REACQUIRING`/`LOST` states, while the main `process_frame()` loop runs purely local ROI-scoped HSV-backprojection + L1 LAB color-contrast segmentation on CPU. On our 120-frame `640×480` CPU benchmark (`test_and_benchmark.py`), the pipeline sustained **985.0 FPS** (`1.02 ms` average latency, `1.58 ms` p95 latency), well above the `15 FPS` requirement.

2. **Mask Image Processing**:
   Every probability map is thresholded, denoised with a `3×3` elliptical morphological opening and `5×5` closing, and filtered via `cv2.connectedComponentsWithStats` using area and jump-distance gates (`clean_binary_mask`). `extract_mask_geometry` computes area, centroid `(cx, cy)` (pixels and normalized), tight axis-aligned `bbox`, and principal-axis orientation angle (`0.5 * atan2(2 * mu11, mu20 - mu02)`) directly from `cv2.moments(binary, binaryImage=True)`; on a synthetic `35.0°` rotated `120×44` shape, it achieved `0.01 px` centroid error, exact `5400 px` rasterized area, and `0.54°` orientation error.

3. **Failure & Re-Acquisition Handling**:
   When no connected component passes the appearance, minimum-area (`>= 45 px`), and maximum-jump (`0.25 * frame_diag`) gates—or when the grounder reports `found: false`—the tracker increments `miss_count`, enters `REACQUIRING` for up to `3` frames, and then transitions to `LOST` with `area_px = 0`, `centroid_px = null`, and an empty mask (never hallucinating). While `REACQUIRING` or `LOST`, it widens its search to the full frame and triggers async VLM re-grounding every `350 ms` until the object re-enters and transitions cleanly back to `TRACKING`.

4. **Live API Readiness**:
   The evaluator simply sets `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` in the environment or `candidate/vision/.env` (template in [`.env.example`](../vision/.env.example)) and runs `python3 candidate/vision/runner.py --prompt "<description>" --video <file>` or `--live <0|frame_dir|url>` with zero code edits. An edge case that could still challenge the local tracker between VLM keyframes is a target whose color/appearance is nearly identical to a rapidly changing background or an identical-looking distractor crossing right over it, which would rely on the next async VLM keyframe (`2000 ms`) to disambiguate.
