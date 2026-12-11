# Project Atlas — Structured Problem-Solving History (Levels 1 & 2)

> Structured log of engineering decisions, bugs caught, optimizations, and verifications completed during Levels 1 & 2.

---

## 1. Repository Understanding & Setup
- **Structure**:
  - `packages/` (protected core): `robot-model`, `kinematics`, `collision-engine`, `simulation-engine`, `robot-tools`.
  - `candidate/` (editable workspace): `atlas.config.json`, `controller/`, `strategies/`, `black-box/`, `experiments/`, `notes/`, `vision/`.
  - `scenarios/public/` & `assessment/`: Official scenarios, Level 1–3 task briefs, Level 2 shift records (`01`–`07`), and `results.json`.
- **Language Choice**: Kept JavaScript (`mode: "js-module"` in `candidate/atlas.config.json`) so the exact same controller runs in both the headless CLI and the Three.js 3D workcell viewer (`apps/dashboard/`).

---

## 2. Level 1 — Pick-and-Place, 3D Obstacles & Real-World Faults
### Initial Implementation
- Created `candidate/strategies/motionPlanner.js` (`planJointPath`) using zero-clock planning tools (`solveIK`, `computeFK`, `checkCollision`):
  1. Direct swept-collision-free check across all IK branches (`allSolutions`).
  2. Deterministic 1-via-point search over workspace/obstacle clearance candidates.
  3. Multi-via-point Dijkstra roadmap fallback.
- Created `candidate/controller/missionController.js` (`runMission`) to dynamically read `env.destination` and `getObjectPose()`, handle rotated `yaw` and shifted stations, retry `closeGripper()` on `GRIPPER_SLIP_FAULT`, and release within `3 mm` of `destination.surfaceZ` (well below `45 mm` `UNSAFE_DROP_HEIGHT`).

### Bugs Caught & Fixed During Level 1
1. **`computeFK` return shape**: Initial code read `startFk.data.endEffector.position`, which threw `Cannot read properties of undefined`. Verified in `packages/kinematics/index.js` that `computeFK` returns `data.tcp.position`.
2. **`solveIK` `allSolutions` shape**: `allSolutions` contains `{ joints, branch, ... }` objects rather than raw `[q1..q6]` arrays; normalized solutions via `s => Array.isArray(s) ? s : s.joints`.
3. **Custom Scenario (`candidate/experiments/custom_dual_pillar.json`)**: Initial pillar placement `[0.34, 0.0, 0.42]` overlapped the robot's home TCP `[0.38, 0, 0.60]`. Repositioned to an inner `0.40 m` partition wall (`x = 0.28`) + outer `0.84 m` pillar (`x = 0.56`); verified pass (`0` collisions, `dXY = 0.00 mm`).

### Level 1 Optimization Pass
- Replaced Euclidean joint distance with true ATLAS-6R motor-time estimation (`0.15 s + max_i(|Δq_i| / v_{i,max})`).
- Added 6-step obstacle-hugging binary search (`refineViaPoint`) + `shortcutPath` + `speedScale = 1.0` + direct-segment shortcutting (skipping redundant `preGrasp`/`prePlace` stops when swept-clear).
- **Result**:
  - `baseline`: `5.7625s / 8 cmds` → **`2.8945s / 4 cmds`**
  - `obstacle_barrier`: `6.3077s / 9 cmds` → **`3.4266s / 5 cmds`**
  - `obstacle_pillar_shifted`: `6.4045s / 9 cmds` → **`4.0102s / 6 cmds`**
  - `obstacle_inner_block`: `6.3469s / 9 cmds` → **`5.6288s / 8 cmds`**
  - `soak_test_fault`: `7.1651s / 12 cmds` → **`4.3028s / 8 cmds`** (`dXY = 2.1 mm`)
- Validated with `npm run validate -- --level 1` (PASS, saved to `assessment/results.json`, unlocked Level 2) and documented in `candidate/notes/level-01-answers.md`.

---

## 3. Level 2 — Engineering Black Box & Efficiency Optimization
### Part A: Shift Handover Black Box (`candidate/black-box/`)
- Audited all 7 shift records (`assessment/level-02/shift-records/01..07`) against `packages/robot-model/index.js`, `packages/kinematics/index.js`, and `docs/API_AND_ROBOT.md`.
- Built persistent handover in `candidate/black-box/handover.json`, `candidate/black-box/handover.md`, and `candidate/black-box/store.js` (`saveEntry`, `listEntries`, `queryEntries`, `exportHandover`):
  - **6 Verified Facts (`VF-01`–`VF-06`)**: kinematics/tooling (`dTool = 0.14 m`), `speedScale ∈ [0.05, 1.0]`, carried box OBB + `45 mm` drop limit, `seedJoints` IK continuity, `32 mm` grasp envelope under `±10–12 mm` sensor noise, and `GRIPPER_SLIP_FAULT` retry recovery.
  - **3 Outdated/False Claims (`OC-01`–`OC-03`)**: obsolete `0.28 m` barrier height (replaced by `0.42 m` in `MC-412`), false `0.80` `speedScale` cap (`1.0` is legal), and misdiagnosed IK bug (`REC-06` proved `dXY = 9.4 mm` was accurate and the real fault was `GRIPPER_SLIP_FAULT`).

### Part B: Efficiency Optimization (`--save-baseline` → `--compare-baseline`)
- Saved baseline across all 6 scenarios (`candidate/experiments/baseline_metrics.json`): `avgTime = 4.0281 s`, `avgJoint = 8.821 rad`, `avgCmds = 6.17`, `12/12` pass.
- Applied two further optimizations:
  1. **3D Coordinate-Descent Polish** (`0.08, 0.04, 0.02 m` steps in X/Y/Z) after 1D binary search in `refineViaPoint` + outer-arc/lift candidates in `motionPlanner.js`.
  2. **In-Place `GRIPPER_SLIP_FAULT` Recovery** in `missionController.js`: retry `closeGripper()` in-place after `openGripper()` without re-reading noisy `getObjectPose` and executing an extra `moveJoints` command.
- **Result (`npm run benchmark -- ... --runs 2 --compare-baseline`)**:
  - `obstacle_inner_block`: `5.6288 s` → **`5.1889 s`**
  - `soak_test_fault`: `4.2979 s / 8 cmds` → **`4.1479 s / 7 cmds`**
  - `obstacle_pillar_shifted`: `4.0102 s` → **`3.9902 s`**
  - **Aggregate**: `avgTime = 4.0281 s` → **`3.9264 s`** (**`+2.52%` faster**, `avgCmds = 6.0`, `12/12` pass, `0` collisions).
- Validated with `npm run validate -- --level 2` (PASS) and documented in `candidate/notes/level-02-answers.md`.

---

## 4. Verification & Browser Dashboard Fix
- **Unit & Integration Tests (`npm run test`)**: `11/11` tests passing (`0` failed, `0` skipped).
- **Dashboard Bug Caught & Fixed**: Visual verification on `http://localhost:5174/` showed an empty scenario list and black 3D canvas because `apps/dashboard/src/main.js` imports `candidate/black-box/store.js`, which had top-level `node:fs`/`node:path`/`node:url` imports that crashed Vite's browser bundle. Refactored `store.js` to lazy-load `node:*` modules only in Node.js with a browser-safe fallback, then verified `npm run build` (`dist/` built cleanly) and re-ran `npm run validate -- --level 2` (PASS).

---

## 5. Level 3 — Live Prompt-Driven Object Segmentation & Localization
### Architecture (`candidate/vision/`)
- **`grounder.py` (`VisionGrounder` + `AsyncGrounderWorker`)**: Pluggable plain-English grounding supporting OpenAI-compatible Chat Completions and Gemini REST (`VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`), plus offline/mock mode (`--grounder offline` / `--mock-grounding`). Runs in a non-blocking single-slot background thread so the per-frame loop never stalls.
- **`segmenter_tracker.py` (`SegmenterTracker` + `extract_mask_geometry`)**: Learns a background-suppressed 2D Hue-Saturation histogram + LAB chromaticity model from the grounded ROI, cleans per-frame probability maps with `3×3` open + `5×5` close morphology and `connectedComponentsWithStats` area/jump gating, and extracts exact centroid, tight bbox, area, and principal-axis orientation `theta` directly from `cv2.moments`. Handles occlusion/absence cleanly (`TRACKING → REACQUIRING → LOST` with `area_px = 0`, no hallucinated masks) and re-acquires on return.
- **`runner.py` (`VisionPipeline`)**: Unified `process_frame(frame, timestamp_ms, description)` API and dual-mode CLI (`--video` and `--live`) outputting `out/tracks.jsonl` and `out/annotated.mp4`.

### Verification & Benchmark (`python3 candidate/vision/test_and_benchmark.py`)
- **Mask-geometry unit test (`35.0°` rotated `120×44` shape)**: Centroid error `0.01 px`, exact rasterized area `5400 px`, orientation error `0.54°`.
- **End-to-end video + live dir test**: 65-frame clip with frames `25–44` absent verified `TRACKING → LOST (area_px=0) → TRACKING`, generating `tracks.jsonl` and `annotated.mp4` at `397.79 FPS`.
- **Sustained CPU FPS benchmark (`120` frames @ `640×480`)**: **`985.0 FPS`** (`avg = 1.02 ms`, `p95 = 1.58 ms`) after ROI-scoped morphology/moments, preallocated mask buffer, and L1 LAB similarity (up from `412.2 FPS`), exceeding the `>= 15 FPS` requirement.
- Documented setup in `candidate/vision/README.md`, `.env.example`, `requirements.txt`, and `candidate/notes/level-03-answers.md`.
