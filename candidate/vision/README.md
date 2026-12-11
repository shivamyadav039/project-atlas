# Level 3 — Live Prompt-Driven Object Segmentation & Localization

High-FPS (`400+ FPS` on CPU at `640×480`) plain-English object segmentation and localization pipeline supporting both **video files** and **live frame streams** through one unified `VisionPipeline.process_frame(frame, timestamp_ms, description)` API.

## Architecture
- [`grounder.py`](./grounder.py): Pluggable `VisionGrounder` + non-blocking `AsyncGrounderWorker` thread. Supports OpenAI-compatible Chat Completions and Gemini REST (`VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`), plus a zero-key offline/mock mode (`--grounder offline` or `--mock-grounding`).
- [`segmenter_tracker.py`](./segmenter_tracker.py): High-FPS local segmentation using background-suppressed 2D Hue-Saturation backprojection + LAB chromaticity contrast, morphological open/close denoising, connected-component gating, and exact moment-based geometry (`extract_mask_geometry`).
- [`runner.py`](./runner.py): Dual-mode CLI (`--video` or `--live`) writing [`out/tracks.jsonl`](./out/tracks.jsonl) and [`out/annotated.mp4`](./out/annotated.mp4).
- [`test_and_benchmark.py`](./test_and_benchmark.py): Rotated-shape geometry unit test, end-to-end absence/re-entry test (`TRACKING → LOST → REACQUIRING → TRACKING`), and sustained CPU FPS benchmark.

## Quick Start (< 2 Minutes)
1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r candidate/vision/requirements.txt
   ```
2. **Run verification tests & CPU FPS benchmark** (offline, no key needed):
   ```bash
   python3 candidate/vision/test_and_benchmark.py
   ```
3. **Run with a live VLM/LLM API key** (evaluator demo):
   ```bash
   cp candidate/vision/.env.example candidate/vision/.env
   # Edit .env with VISION_API_URL, VISION_API_KEY, VISION_MODEL (or export in shell)
   python3 candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video path/to/video.mp4
   # Or live webcam / frame directory / stream URL:
   python3 candidate/vision/runner.py --prompt "the silver wrench" --live 0 --preview
   ```
