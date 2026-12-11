# ATLAS-6R Cell 04 — Engineering Black Box Handover

> **Purpose:** Single source of truth distilled from `assessment/level-02/shift-records/` (`01`–`07`) and verified against `packages/`. A fresh engineer or AI session can read this file without re-reading raw shift logs.

## 1. Verified Facts & Physical Limits
- **Kinematics & Tooling (`packages/robot-model/index.js`, `01_shift_alpha_log.md`)**: `d1 = 0.32 m`, `L2 = 0.42 m`, `L3 = 0.38 m`, `dTool = 0.14 m`; `HOME_JOINTS = [0, 0, 0, 0, π/2, 0]` (`TCP = [0.38, 0, 0.60]`).
- **Speed & Timing (`packages/robot-model/index.js`, `02_experiment_speed_cap.json`)**: `speedScale ∈ [0.05, 1.0]`. Joint max speeds are `[2.2, 2.0, 2.4, 3.2, 3.2, 4.0] rad/s`, with `0.15 s` dispatch/settle overhead per move.
- **Carried Box & Drop Height (`01_shift_alpha_log.md`, `packages/collision-engine/index.js`)**: `EM-01` is `0.07 × 0.07 × 0.08 m` (half-height `0.04 m`). Swept collision checking includes arm links, gripper, and carried box OBB. Releasing `> 45 mm` above the destination surface triggers `UNSAFE_DROP_HEIGHT`.
- **IK Continuity (`03_experiment_ik_flip.md`, `packages/kinematics/index.js`)**: Always pass `{ seedJoints: currentJoints }` to `solveIK` to prevent ~180° J4/J6 wrist flips.
- **Grasp Envelope & Faults (`04_maintenance_change_order.txt`, `06_raw_fault_trace.json`)**: `graspRadiusXY = 32 mm`, Z tolerance `28 mm`. Bounded sensor noise (`±10–12 mm`) is safe if no extra XY bias is added. `GRIPPER_SLIP_FAULT` is transient on attempt #1 and recovers via `openGripper()` → re-read pose → `closeGripper()`.

## 2. Outdated or Contradicted Claims (DO NOT REPEAT)
| Claim in Shift Records | Source | Verified Reality |
|---|---|---|
| "`baffle_main` is 0.28 m tall; `z = 0.36 m` always clears." | `01_shift_alpha_log.md` | **OBSOLETE (`MC-412`):** Barrier upgraded to `0.42 m`; other scenarios have `0.88 m` pillars or overhead ducts. Always read `env.obstacles` dynamically. |
| "Safe max `speedScale` is `0.80`." | `02_experiment_speed_cap.json`, `05_shift_beta_contradiction.md` | **FALSE:** `1.2` failed because the limit is `[0.05, 1.0]`. `speedScale = 1.0` is legal and verified. |
| "Station A grasp failure is an IK bug in `packages/kinematics/index.js`." | `05_shift_beta_contradiction.md` | **MISDIAGNOSED:** `06_raw_fault_trace.json` (`REC-06`) proves IK had `dXY = 9.4 mm` (well inside `32 mm`). The failure was `GRIPPER_SLIP_FAULT`. |

## 3. Workcell Changes (`MC-412`) & Key Files
- **MC-412 (`04_maintenance_change_order.txt`)**: `0.42 m` barrier installed, Station B shifted `+40 mm` in `+Y`, optical sensor uncertainty enabled, and `GRIPPER_SLIP_FAULT` recovery required in software.
- **Controller**: `candidate/controller/missionController.js` + `candidate/strategies/motionPlanner.js` (implements dynamic 3D routing, slip recovery, and `speedScale = 1.0`).
- **Protected Core (DO NOT EDIT)**: `packages/`.

## 4. Next Actions for Incoming Engineer / AI
1. Never hardcode obstacle heights or station coordinates; always use `scanEnvironment()` and `getObjectPose()`.
2. Run `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline` when tuning trajectories.
3. Use `candidate/black-box/store.js` (`listEntries()`, `queryEntries()`, `exportHandover()`, `saveEntry()`) to query or append persistent engineering records.
