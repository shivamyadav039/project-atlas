/**
 * Time-optimal, obstacle-hugging collision-free motion planner for ATLAS-6R.
 * Uses only zero-clock planning tools (`solveIK`, `computeFK`, `checkCollision`).
 */

const JOINT_MAX_SPEEDS = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0]; // rad/s for J1..J6
const CMD_OVERHEAD_S = 0.15;

export function estimateMoveTime(a, b, speedScale = 1.0) {
  let maxT = 0;
  for (let i = 0; i < 6; i += 1) {
    const t = Math.abs(b[i] - a[i]) / (JOINT_MAX_SPEEDS[i] * speedScale);
    if (t > maxT) maxT = t;
  }
  return CMD_OVERHEAD_S + maxT;
}

function clampToWorkspace(pos, ws, margin = 0.03) {
  return [
    Math.min(Math.max(pos[0], ws.xMin + margin), ws.xMax - margin),
    Math.min(Math.max(pos[1], ws.yMin + margin), ws.yMax - margin),
    Math.min(Math.max(pos[2], ws.zMin + 0.08), ws.zMax - margin),
  ];
}

function isReachableCandidate(pos, ws) {
  const [x, y, z] = pos;
  if (
    x < ws.xMin + 0.03 || x > ws.xMax - 0.03 ||
    y < ws.yMin + 0.03 || y > ws.yMax - 0.03 ||
    z < ws.zMin + 0.06 || z > ws.zMax - 0.03
  ) {
    return false;
  }
  const dz = z - 0.32;
  const dist = Math.sqrt(x * x + y * y + dz * dz);
  return dist >= 0.14 && dist <= 0.78;
}

export function getCollisionFreeIK(tools, targetPose, seedJoints, safetyMargin = 0.002) {
  const ik = tools.solveIK(targetPose, { seedJoints });
  if (!ik.ok || !ik.data) return [];
  const raw = ik.data.allSolutions?.length ? ik.data.allSolutions : [ik.data.joints];
  const candidates = raw.map((s) => (Array.isArray(s) ? s : s.joints));
  const valid = [];
  for (const joints of candidates) {
    const col = tools.checkCollision(joints, { safetyMargin });
    if (col.ok && !col.data.colliding) {
      valid.push(joints);
    }
  }
  return valid;
}

function generateViaCandidates(startPos, goalPos, env) {
  const ws = env.workspace;
  const midX = (startPos[0] + goalPos[0]) * 0.5;
  const midY = (startPos[1] + goalPos[1]) * 0.5;
  const raw = [];

  // 1. Midpoint overhead heights (fine-grained lower-to-mid heights first)
  for (const z of [0.28, 0.38, 0.48, 0.56, 0.66, 0.78, 0.90]) {
    raw.push([midX, midY, z]);
  }

  // 2. Inner and outer X corridors across midY (and y=0)
  const ySamples = Math.abs(midY) < 1e-4 ? [0] : [midY, 0];
  for (const y of ySamples) {
    for (const x of [0.22, 0.28, 0.34, 0.40, 0.52, 0.60, 0.68]) {
      for (const z of [0.22, 0.34, 0.48, 0.64]) {
        raw.push([x, y, z]);
      }
    }
  }

  // 3. Obstacle-aware clearance points (above and around each obstacle)
  for (const obs of env.obstacles || []) {
    const [ox, oy, oz] = obs.position;
    const obsH = obs.height ?? obs.size?.[2] ?? 0.2;
    const topZ = oz + obsH * 0.5;
    const rx = (obs.radius ?? (obs.size?.[0] ?? 0.1) * 0.5) + 0.14;
    const ry = (obs.radius ?? (obs.size?.[1] ?? 0.1) * 0.5) + 0.14;

    raw.push([ox, oy, topZ + 0.14]);
    raw.push([ox, oy, topZ + 0.24]);

    for (const z of [0.22, 0.34, 0.48]) {
      raw.push([ox - rx, oy, z]);
      raw.push([ox + rx, oy, z]);
      raw.push([ox - rx - 0.08, oy, z]);
      raw.push([ox + rx + 0.08, oy, z]);
      raw.push([ox, oy - ry, z]);
      raw.push([ox, oy + ry, z]);
    }
  }

  // 4. Local lift/approach & outer-arc candidates for multi-obstacle corridors
  raw.push([startPos[0], startPos[1], startPos[2] + 0.07]);
  raw.push([goalPos[0], goalPos[1], goalPos[2] + 0.07]);
  for (const x of [0.58, 0.64]) {
    raw.push([x, 0, 0.24]);
    raw.push([x, 0, 0.36]);
  }

  const seen = new Set();
  const filtered = [];
  for (const p of raw) {
    const clamped = clampToWorkspace(p, ws, 0.03);
    if (!isReachableCandidate(clamped, ws)) continue;
    const key = `${Math.round(clamped[0] * 100)},${Math.round(clamped[1] * 100)},${Math.round(clamped[2] * 100)}`;
    if (!seen.has(key)) {
      seen.add(key);
      filtered.push(clamped);
    }
  }
  return filtered;
}

/**
 * Binary-search pull of a valid via-point toward the straight-line midpoint
 * between startPos and goalPos, hugging the obstacle tightly to minimize travel time.
 */
function refineViaPoint(tools, startJoints, goalQ, startPos, goalPos, initialViaPos, initialViaQ, initialCost, viaYaw, safetyMargin) {
  const mid = [
    (startPos[0] + goalPos[0]) * 0.5,
    (startPos[1] + goalPos[1]) * 0.5,
    (startPos[2] + goalPos[2]) * 0.5,
  ];

  let bestPos = initialViaPos;
  let bestQ = initialViaQ;
  let bestCost = initialCost;

  // Binary search along segment [mid, initialViaPos] (t=0 is mid, t=1 is initialViaPos)
  let lo = 0.0;
  let hi = 1.0;
  for (let iter = 0; iter < 6; iter += 1) {
    const t = (lo + hi) * 0.5;
    const probe = [
      mid[0] + t * (initialViaPos[0] - mid[0]),
      mid[1] + t * (initialViaPos[1] - mid[1]),
      mid[2] + t * (initialViaPos[2] - mid[2]),
    ];
    const ik = tools.solveIK({ position: probe, yaw: viaYaw }, { seedJoints: bestQ });
    let feasible = false;
    if (ik.ok && ik.data) {
      const sols = (ik.data.allSolutions?.length ? ik.data.allSolutions : [ik.data.joints])
        .map((s) => (Array.isArray(s) ? s : s.joints));
      for (const q of sols) {
        const seg1 = tools.checkCollision({ fromJoints: startJoints, toJoints: q }, { safetyMargin });
        if (!seg1.ok || seg1.data.colliding) continue;
        const seg2 = tools.checkCollision({ fromJoints: q, toJoints: goalQ }, { safetyMargin });
        if (seg2.ok && !seg2.data.colliding) {
          feasible = true;
          const cost = estimateMoveTime(startJoints, q) + estimateMoveTime(q, goalQ);
          if (cost < bestCost) {
            bestCost = cost;
            bestQ = q;
            bestPos = probe;
          }
          break;
        }
      }
    }
    if (feasible) {
      hi = t; // Try pulling even closer to the straight line
    } else {
      lo = t;
    }
  }

  // Coordinate-descent polish in X, Y, Z to shave extra joint/time cost
  for (const step of [0.08, 0.04, 0.02]) {
    for (let axis = 0; axis < 3; axis += 1) {
      for (const dir of [-1, 1]) {
        const probe = [...bestPos];
        probe[axis] += dir * step;
        const ik = tools.solveIK({ position: probe, yaw: viaYaw }, { seedJoints: bestQ });
        if (!ik.ok || !ik.data) continue;
        const sols = (ik.data.allSolutions?.length ? ik.data.allSolutions : [ik.data.joints])
          .map((s) => (Array.isArray(s) ? s : s.joints));
        for (const q of sols) {
          const seg1 = tools.checkCollision({ fromJoints: startJoints, toJoints: q }, { safetyMargin });
          if (!seg1.ok || seg1.data.colliding) continue;
          const seg2 = tools.checkCollision({ fromJoints: q, toJoints: goalQ }, { safetyMargin });
          if (seg2.ok && !seg2.data.colliding) {
            const cost = estimateMoveTime(startJoints, q) + estimateMoveTime(q, goalQ);
            if (cost < bestCost) {
              bestCost = cost;
              bestQ = q;
              bestPos = probe;
            }
            break;
          }
        }
      }
    }
  }

  return { pos: bestPos, viaQ: bestQ, cost: bestCost };
}

function shortcutPath(tools, startJoints, waypoints, viaPositions, safetyMargin) {
  if (waypoints.length <= 1) return { waypoints, viaPositions };
  const pts = [startJoints, ...waypoints];
  const posList = [null, ...viaPositions];
  const keptQ = [];
  const keptPos = [];

  let i = 0;
  while (i < pts.length - 1) {
    let furthest = i + 1;
    for (let j = pts.length - 1; j > i + 1; j -= 1) {
      const seg = tools.checkCollision({ fromJoints: pts[i], toJoints: pts[j] }, { safetyMargin });
      if (seg.ok && !seg.data.colliding) {
        furthest = j;
        break;
      }
    }
    keptQ.push(pts[furthest]);
    keptPos.push(posList[furthest]);
    i = furthest;
  }
  return { waypoints: keptQ, viaPositions: keptPos };
}

/**
 * Plan a time-optimal, collision-free joint-space path from `startJoints` to `goalPose`.
 */
export function planJointPath(tools, startJoints, goalPose, env, safetyMargin = 0.002) {
  const goalSolutions = getCollisionFreeIK(tools, goalPose, startJoints, safetyMargin);
  if (goalSolutions.length === 0) {
    return { ok: false, reason: `No collision-free IK solution for goal [${goalPose.position.join(', ')}]` };
  }

  // Step A: Direct segment check (pick minimum-time branch)
  let bestDirect = null;
  for (const goalQ of goalSolutions) {
    const seg = tools.checkCollision({ fromJoints: startJoints, toJoints: goalQ }, { safetyMargin });
    if (seg.ok && !seg.data.colliding) {
      const cost = estimateMoveTime(startJoints, goalQ);
      if (!bestDirect || cost < bestDirect.cost) {
        bestDirect = { cost, waypoints: [goalQ], viaPositions: [goalPose.position] };
      }
    }
  }
  if (bestDirect) {
    return { ok: true, waypoints: bestDirect.waypoints, viaPositions: bestDirect.viaPositions };
  }

  const startPos = tools.computeFK(startJoints).data.tcp.position;
  const candidates = generateViaCandidates(startPos, goalPose.position, env);
  const viaYaw = goalPose.yaw ?? 0;

  // Step B: 1-via-point search minimizing estimated move time
  let best1Via = null;
  const validViaNodes = [];

  for (const pos of candidates) {
    const ik = tools.solveIK({ position: pos, yaw: viaYaw }, { seedJoints: startJoints });
    if (!ik.ok || !ik.data) continue;
    const sols = (ik.data.allSolutions?.length ? ik.data.allSolutions : [ik.data.joints])
      .map((s) => (Array.isArray(s) ? s : s.joints));

    for (const viaQ of sols) {
      const colPose = tools.checkCollision(viaQ, { safetyMargin });
      if (!colPose.ok || colPose.data.colliding) continue;

      validViaNodes.push({ joints: viaQ, pos });

      const seg1 = tools.checkCollision({ fromJoints: startJoints, toJoints: viaQ }, { safetyMargin });
      if (!seg1.ok || seg1.data.colliding) continue;

      for (const goalQ of goalSolutions) {
        const seg2 = tools.checkCollision({ fromJoints: viaQ, toJoints: goalQ }, { safetyMargin });
        if (seg2.ok && !seg2.data.colliding) {
          const cost = estimateMoveTime(startJoints, viaQ) + estimateMoveTime(viaQ, goalQ);
          if (!best1Via || cost < best1Via.cost) {
            best1Via = { cost, viaQ, goalQ, pos };
          }
        }
      }
    }
  }

  if (best1Via) {
    const refined = refineViaPoint(
      tools,
      startJoints,
      best1Via.goalQ,
      startPos,
      goalPose.position,
      best1Via.pos,
      best1Via.viaQ,
      best1Via.cost,
      viaYaw,
      Math.max(safetyMargin, 0.003)
    );
    return {
      ok: true,
      waypoints: [refined.viaQ, best1Via.goalQ],
      viaPositions: [refined.pos, goalPose.position],
    };
  }

  // Step C: Multi-via-point Dijkstra roadmap minimizing time
  const nodes = [
    { joints: startJoints, pos: startPos, isStart: true },
    ...validViaNodes.slice(0, 60),
    ...goalSolutions.map((q) => ({ joints: q, pos: goalPose.position, isGoal: true })),
  ];

  const n = nodes.length;
  const dist = new Array(n).fill(Infinity);
  const prev = new Array(n).fill(-1);
  const visited = new Array(n).fill(false);
  dist[0] = 0;

  for (let iter = 0; iter < n; iter += 1) {
    let u = -1;
    let bestD = Infinity;
    for (let i = 0; i < n; i += 1) {
      if (!visited[i] && dist[i] < bestD) {
        bestD = dist[i];
        u = i;
      }
    }
    if (u === -1 || nodes[u].isGoal) break;
    visited[u] = true;

    for (let v = 1; v < n; v += 1) {
      if (visited[v]) continue;
      const edgeCost = estimateMoveTime(nodes[u].joints, nodes[v].joints);
      if (dist[u] + edgeCost >= dist[v]) continue;

      const seg = tools.checkCollision(
        { fromJoints: nodes[u].joints, toJoints: nodes[v].joints },
        { safetyMargin }
      );
      if (seg.ok && !seg.data.colliding) {
        dist[v] = dist[u] + edgeCost;
        prev[v] = u;
      }
    }
  }

  let bestGoalIdx = -1;
  let bestGoalDist = Infinity;
  for (let i = 0; i < n; i += 1) {
    if (nodes[i].isGoal && dist[i] < bestGoalDist) {
      bestGoalDist = dist[i];
      bestGoalIdx = i;
    }
  }

  if (bestGoalIdx !== -1) {
    const rawWaypoints = [];
    const rawPositions = [];
    let cur = bestGoalIdx;
    while (cur !== 0 && cur !== -1) {
      rawWaypoints.unshift(nodes[cur].joints);
      rawPositions.unshift(nodes[cur].pos);
      cur = prev[cur];
    }
    const shortened = shortcutPath(tools, startJoints, rawWaypoints, rawPositions, safetyMargin);
    return { ok: true, waypoints: shortened.waypoints, viaPositions: shortened.viaPositions };
  }

  return { ok: false, reason: 'Failed to find collision-free path around obstacles' };
}
