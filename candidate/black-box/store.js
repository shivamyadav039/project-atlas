/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Works in both Node.js (persisted to `candidate/black-box/handover.json`)
 * and the browser 3D dashboard (`apps/dashboard/src/main.js`) without
 * top-level `node:*` imports.
 */

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);

let nodeDepsPromise = null;
async function getNodeDeps() {
  if (!isNode) return null;
  if (!nodeDepsPromise) {
    nodeDepsPromise = (async () => {
      const fs = await import('node:fs');
      const path = await import('node:path');
      const { fileURLToPath } = await import('node:url');
      const dir = path.dirname(fileURLToPath(import.meta.url));
      return {
        fs,
        handoverJsonPath: path.join(dir, 'handover.json'),
        handoverMdPath: path.join(dir, 'handover.md'),
      };
    })();
  }
  return nodeDepsPromise;
}

const BROWSER_FALLBACK_SUMMARY = {
  schemaVersion: '1.0.0',
  workcell: 'ATLAS-6R Cell 04',
  verifiedFacts: [
    {
      id: 'VF-01',
      topic: 'Kinematics & Tool Offset',
      fact: 'ATLAS-6R d1=0.32m, L2=0.42m, L3=0.38m, dTool=0.14m; HOME=[0,0,0,0,pi/2,0] -> TCP [0.38, 0, 0.60].',
      citations: ['packages/robot-model/index.js', '01_shift_alpha_log.md'],
    },
    {
      id: 'VF-02',
      topic: 'Speed Scale Limit',
      fact: 'Valid speedScale is [0.05, 1.0] (1.0 is legal).',
      citations: ['packages/robot-model/index.js', '02_experiment_speed_cap.json'],
    },
  ],
  outdatedOrFalseClaims: [
    {
      id: 'OC-01',
      claim: 'baffle_main is 0.28 m tall; z=0.36 m always clears.',
      sourceRecord: '01_shift_alpha_log.md',
      reality: 'OBSOLETE (MC-412 upgraded barrier to 0.42 m).',
    },
    {
      id: 'OC-02',
      claim: 'Safe max speedScale is 0.80.',
      sourceRecord: '02_experiment_speed_cap.json',
      reality: 'FALSE; max speedScale is 1.0.',
    },
    {
      id: 'OC-03',
      claim: 'Station A failure is an IK bug.',
      sourceRecord: '05_shift_beta_contradiction.md',
      reality: 'MISDIAGNOSED; REC-06 proves it was GRIPPER_SLIP_FAULT.',
    },
  ],
};

async function loadStore() {
  const deps = await getNodeDeps();
  if (deps) {
    const raw = deps.fs.readFileSync(deps.handoverJsonPath, 'utf8');
    return JSON.parse(raw);
  }
  return structuredClone(BROWSER_FALLBACK_SUMMARY);
}

async function writeStore(data) {
  const deps = await getNodeDeps();
  if (deps) {
    data.lastUpdated = new Date().toISOString();
    deps.fs.writeFileSync(deps.handoverJsonPath, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
  }
}

export const BLACK_BOX_STATUS = {
  implemented: true,
  storagePath: 'candidate/black-box/handover.json',
  briefingPath: 'candidate/black-box/handover.md',
  message: 'Persistent Level 2 Black Box handover active.',
};

/**
 * Save a contextual engineering record (verified fact or debunked claim) to disk.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const store = await loadStore();
  const bucket = entry.type === 'outdated' ? 'outdatedOrFalseClaims' : 'verifiedFacts';
  const id = entry.id || `${bucket === 'verifiedFacts' ? 'VF' : 'OC'}-${Date.now()}`;
  const record = { id, ...entry };
  store[bucket].push(record);
  await writeStore(store);
  return { ok: true, implemented: true, id, bucket };
}

/**
 * List all stored engineering context entries (verified facts + outdated claims).
 */
export async function listEntries() {
  const store = await loadStore();
  const entries = [
    ...store.verifiedFacts.map((e) => ({ ...e, category: 'verified' })),
    ...store.outdatedOrFalseClaims.map((e) => ({ ...e, category: 'outdated_or_false' })),
  ];
  return { ok: true, implemented: true, entries, workcellChanges: store.workcellChanges || [] };
}

/**
 * Query relevant context entries by keyword, file, or category.
 * @param {{ keyword?: string, category?: 'verified'|'outdated_or_false' }} [query]
 */
export async function queryEntries(query = {}) {
  const { entries } = await listEntries();
  const kw = (query.keyword || '').toLowerCase();
  const filtered = entries.filter((item) => {
    if (query.category && item.category !== query.category) return false;
    if (!kw) return true;
    return JSON.stringify(item).toLowerCase().includes(kw);
  });
  return { ok: true, implemented: true, count: filtered.length, entries: filtered };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const store = await loadStore();
  const deps = await getNodeDeps();
  const markdown = deps && deps.fs.existsSync(deps.handoverMdPath)
    ? deps.fs.readFileSync(deps.handoverMdPath, 'utf8')
    : null;
  return {
    ok: true,
    implemented: true,
    workcell: store.workcell,
    lastUpdated: store.lastUpdated,
    verifiedCount: store.verifiedFacts.length,
    outdatedCount: store.outdatedOrFalseClaims.length,
    summary: store,
    markdown,
  };
}
