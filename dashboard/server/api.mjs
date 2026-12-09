import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DASHBOARD_DIR = path.resolve(__dirname, '..');
export const REPO_ROOT = path.resolve(DASHBOARD_DIR, '..');
const ENV_PATH = path.join(REPO_ROOT, '.env');
const ENV_EXAMPLE_PATH = path.join(REPO_ROOT, '.env.example');

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS api_request_logs (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id              TEXT NOT NULL,
    created_at_ms           INTEGER NOT NULL,
    method                  TEXT NOT NULL,
    endpoint                TEXT NOT NULL,
    protocol                TEXT NOT NULL,
    status_code             INTEGER NOT NULL,
    stream                  INTEGER NOT NULL,
    requested_model         TEXT NOT NULL,
    real_model              TEXT NOT NULL,
    account                 TEXT NOT NULL,
    tenant_id               TEXT NOT NULL,
    user_id                 TEXT NOT NULL,
    namespace               TEXT NOT NULL,
    prompt_tokens           INTEGER NOT NULL,
    completion_tokens       INTEGER NOT NULL,
    cached_tokens           INTEGER NOT NULL,
    output_tokens_saved     INTEGER NOT NULL,
    upstream_prompt_tokens  INTEGER NOT NULL,
    upstream_output_tokens  INTEGER NOT NULL,
    path_b_anchor_tokens    INTEGER NOT NULL,
    total_tokens            INTEGER NOT NULL,
    latency_ms              REAL NOT NULL,
    ttft_ms                 REAL NOT NULL,
    route                   TEXT NOT NULL,
    cache_tier              TEXT NOT NULL,
    decision_stage          TEXT NOT NULL,
    guard_reason            TEXT NOT NULL,
    writeback_skipped       INTEGER NOT NULL,
    was_partial_hit         INTEGER NOT NULL,
    was_coalesced           INTEGER NOT NULL,
    was_decontextualized    INTEGER NOT NULL,
    fail_open_triggered     INTEGER NOT NULL,
    roi_gate_bypassed       INTEGER NOT NULL,
    reranker_triggered      INTEGER NOT NULL,
    reranker_score          REAL,
    similarity_score        REAL NOT NULL,
    risk_score              REAL NOT NULL,
    lambda_t                REAL NOT NULL,
    dag_node_count          INTEGER NOT NULL,
    dag_cached_nodes        INTEGER NOT NULL,
    dag_miss_nodes          INTEGER NOT NULL,
    dag_decision            TEXT,
    finish_reason           TEXT,
    error_message           TEXT,
    estimated_cost_usd      REAL NOT NULL,
    estimated_savings_usd   REAL NOT NULL,
    upstream_cached_tokens  INTEGER NOT NULL DEFAULT 0,
    middleware_overhead_ms  REAL NOT NULL DEFAULT 0.0,
    embed_ms                REAL NOT NULL DEFAULT 0.0,
    rerank_ms               REAL NOT NULL DEFAULT 0.0,
    upstream_ttft_ms        REAL NOT NULL DEFAULT 0.0,
    upstream_total_ms       REAL NOT NULL DEFAULT 0.0,
    request_body            TEXT,
    response_body           TEXT
);
CREATE INDEX IF NOT EXISTS idx_api_logs_created_at ON api_request_logs(created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_account ON api_request_logs(account, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_model ON api_request_logs(real_model, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_tenant ON api_request_logs(tenant_id, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_api_logs_route_tier ON api_request_logs(route, cache_tier, created_at_ms DESC);
`;

const CONFIG_KEYS = [
  'EDKVM_ORACLE_PROVIDER',
  'OPENAI_API_KEY',
  'OPENAI_BASE_URL',
  'OPENAI_MODEL',
  'GEMINI_API_KEY',
  'GEMINI_MODEL',
  'LOCAL_DECODER_BASE_URL',
  'LOCAL_DECODER_MODEL',
  'EDKVM_BACKEND_ADDR',
  'EDKVM_AUTO_START_MODELS',
  'EMBEDDING_BASE_URL',
  'EMBEDDING_MODEL',
  'EDKVM_EMBED_MODEL_ID',
  'EDKVM_EMBED_VECTOR_DIM',
  'EDKVM_HNSW_STORAGE_FP16',
  'EMBEDDING_API_KEY',
  'RERANKER_BASE_URL',
  'RERANKER_MODEL',
  'RERANKER_MODE',
  'EDKVM_RERANKER_TIMEOUT_MS',
  'EDKVM_RERANKER_TOP_K',
  'EDKVM_RERANKER_MAX_LENGTH',
  'EDKVM_RERANKER_GREY_LOW',
  'EDKVM_RERANKER_GREY_HIGH',
  'EDKVM_RERANKER_BIDIRECTIONAL',
  'EDKVM_L2_SIMILARITY_THRESHOLD',
  'EDKVM_CRC_RISK_THRESHOLD',
  'EDKVM_CRC_FAST_RISK_THRESHOLD',
  'EDKVM_INPUT_PRICE_PER_1M',
  'EDKVM_OUTPUT_PRICE_PER_1M',
  'EDKVM_RERANK_COST_PER_1M',
  'EDKVM_ROI_SAFETY_MULTIPLIER',
  'EDKVM_DATA_DIR',
  'EDKVM_SQLITE_PATH',
  'EDKVM_ENABLE_L2_SHARING',
  'EDKVM_ENABLE_DAG_PARTIAL_HIT',
  'EDKVM_ENABLE_SEMANTIC_SINGLEFLIGHT',
  'EDKVM_ENABLE_COST_AWARE_ROI_GATE',
  'EDKVM_ENABLE_COUNTERFACTUAL_NEAR_MISS_AUDIT',
  'DATABASE_URL',
  'REDIS_URL',
  'EDKVM_API_KEYS',
  'EDKVM_RATE_LIMIT_RPS',
  'EDKVM_MAX_CACHE_TEMPERATURE',
  'EDKVM_CACHE_TOOL_CALLS',
  'EDKVM_NLI_CONTRA_THRESHOLD',
  'EDKVM_STAGE2_EARLY_EXIT_CONTRA',
  'EDKVM_STAGE2_EARLY_EXIT_ENTAIL',
  'EDKVM_STAGE2_TOP2_MARGIN',
  'EDKVM_CACHE_LOOKUP_BUDGET_MS',
  'EDKVM_AUTO_PROMPT_CACHE_KEY',
  'EDKVM_ENABLE_TOOL_PARTIAL_DELTA_HINT',
];

function stripQuotes(raw) {
  const trimmed = raw.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"') && trimmed.length >= 2) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'") && trimmed.length >= 2)
  ) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function parseEnvContent(content) {
  const result = {};
  for (const line of content.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eqIdx = trimmed.indexOf('=');
    if (eqIdx <= 0) continue;
    const key = trimmed.slice(0, eqIdx).trim();
    const val = stripQuotes(trimmed.slice(eqIdx + 1));
    result[key] = val;
  }
  return result;
}

function readEnvState() {
  const exampleMap = fs.existsSync(ENV_EXAMPLE_PATH)
    ? parseEnvContent(fs.readFileSync(ENV_EXAMPLE_PATH, 'utf8'))
    : {};
  const hasDotEnv = fs.existsSync(ENV_PATH);
  const envMap = hasDotEnv ? parseEnvContent(fs.readFileSync(ENV_PATH, 'utf8')) : {};
  const merged = {};
  for (const key of CONFIG_KEYS) {
    merged[key] = envMap[key] ?? exampleMap[key] ?? '';
  }
  // Preserve any extra keys from .env too
  for (const [k, v] of Object.entries(envMap)) {
    if (!(k in merged)) merged[k] = v;
  }
  return {
    hasDotEnv,
    envPath: ENV_PATH,
    values: merged,
  };
}

function escapeEnvValue(val) {
  const s = String(val ?? '');
  return `"${s.replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\r?\n/g, ' ')}"`;
}

function writeEnvUpdates(updates) {
  const baseText = fs.existsSync(ENV_PATH)
    ? fs.readFileSync(ENV_PATH, 'utf8')
    : fs.existsSync(ENV_EXAMPLE_PATH)
      ? fs.readFileSync(ENV_EXAMPLE_PATH, 'utf8')
      : '';

  const lines = baseText ? baseText.split(/\r?\n/) : [];
  const seen = new Set();
  const outLines = lines.map((line) => {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) return line;
    const eqIdx = trimmed.indexOf('=');
    if (eqIdx <= 0) return line;
    const key = trimmed.slice(0, eqIdx).trim();
    if (Object.prototype.hasOwnProperty.call(updates, key)) {
      seen.add(key);
      return `${key}=${escapeEnvValue(updates[key])}`;
    }
    return line;
  });

  const missingKeys = Object.keys(updates).filter((k) => !seen.has(k));
  if (missingKeys.length > 0) {
    if (outLines.length > 0 && outLines[outLines.length - 1] !== '') {
      outLines.push('');
    }
    outLines.push('# Added by ED-KVM Web Dashboard');
    for (const key of missingKeys) {
      outLines.push(`${key}=${escapeEnvValue(updates[key])}`);
    }
  }

  fs.writeFileSync(ENV_PATH, `${outLines.join('\n').replace(/\n*$/, '\n')}`, 'utf8');
  return readEnvState();
}

function resolveDbPath(requestedPath, envValues) {
  const raw = (requestedPath && String(requestedPath).trim()) || envValues.EDKVM_SQLITE_PATH || './data/edkvm/edkvm_audit.db';
  return path.isAbsolute(raw) ? path.normalize(raw) : path.resolve(REPO_ROOT, raw);
}

function discoverSqliteFiles(envValues) {
  const candidates = new Set();
  const primary = resolveDbPath(null, envValues);
  candidates.add(primary);

  const scanDirs = [
    path.dirname(primary),
    path.join(REPO_ROOT, 'data'),
    path.join(REPO_ROOT, 'data', 'edkvm'),
  ];
  for (const dir of scanDirs) {
    if (!fs.existsSync(dir)) continue;
    try {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.isFile() && /\.(db|sqlite|sqlite3)$/i.test(entry.name)) {
          candidates.add(path.join(dir, entry.name));
        }
      }
    } catch {
      // ignore permission errors
    }
  }

  return Array.from(candidates).map((fullPath) => {
    const exists = fs.existsSync(fullPath);
    let sizeBytes = 0;
    let mtimeMs = 0;
    if (exists) {
      try {
        const st = fs.statSync(fullPath);
        sizeBytes = st.size;
        mtimeMs = st.mtimeMs;
      } catch {
        // ignore
      }
    }
    const rel = path.relative(REPO_ROOT, fullPath);
    const label = !rel.startsWith('..') ? rel.replace(/\\/g, '/') : fullPath;
    return {
      path: fullPath,
      label,
      exists,
      sizeBytes,
      mtimeMs,
      isPrimary: path.normalize(fullPath).toLowerCase() === path.normalize(primary).toLowerCase(),
      isDemo: path.basename(fullPath).toLowerCase().includes('demo'),
    };
  });
}

function openReadOnlyDb(dbPath) {
  if (!fs.existsSync(dbPath)) {
    return null;
  }
  const db = new DatabaseSync(dbPath, { readOnly: true });
  try {
    db.exec('PRAGMA busy_timeout = 3000;');
  } catch {
    // read-only db might ignore some pragmas
  }
  return db;
}

function computeSinceMs(windowName) {
  const now = Date.now();
  switch (windowName) {
    case '15m':
      return now - 15 * 60 * 1000;
    case 'today': {
      const d = new Date();
      d.setHours(0, 0, 0, 0);
      return d.getTime();
    }
    case '24h':
      return now - 24 * 60 * 60 * 1000;
    case '7d':
      return now - 7 * 24 * 60 * 60 * 1000;
    case 'all':
    default:
      return 0;
  }
}

function percentile(sortedAsc, p) {
  if (!sortedAsc.length) return 0;
  const idx = Math.min(sortedAsc.length - 1, Math.max(0, Math.floor((sortedAsc.length - 1) * p)));
  return Number(sortedAsc[idx]) || 0;
}

function readDbMeta(dbPath, db) {
  let exists = fs.existsSync(dbPath);
  let sizeBytes = 0;
  let rowCount = 0;
  let journalMode = 'unknown';
  let tableExists = false;

  if (exists) {
    try {
      sizeBytes = fs.statSync(dbPath).size;
    } catch {
      exists = false;
    }
  }

  if (db) {
    try {
      const tbl = db
        .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='api_request_logs'")
        .get();
      tableExists = Boolean(tbl);
      if (tableExists) {
        const cnt = db.prepare('SELECT COUNT(*) AS cnt FROM api_request_logs').get();
        rowCount = Number(cnt?.cnt || 0);
      }
      const jm = db.prepare('PRAGMA journal_mode').get();
      journalMode = jm?.journal_mode ? String(jm.journal_mode) : 'wal';
    } catch {
      // ignore
    }
  }

  return { path: dbPath, exists, sizeBytes, tableExists, rowCount, journalMode };
}

function getLogTableColumns(db) {
  const cols = new Set();
  if (!db) return cols;
  try {
    for (const row of db.prepare('PRAGMA table_info(api_request_logs)').all()) {
      if (row?.name) cols.add(String(row.name));
    }
  } catch {
    // ignore
  }
  return cols;
}

const LOG_MIGRATION_COLUMNS = [
  ['upstream_cached_tokens', 'INTEGER NOT NULL DEFAULT 0'],
  ['middleware_overhead_ms', 'REAL NOT NULL DEFAULT 0.0'],
  ['embed_ms', 'REAL NOT NULL DEFAULT 0.0'],
  ['rerank_ms', 'REAL NOT NULL DEFAULT 0.0'],
  ['upstream_ttft_ms', 'REAL NOT NULL DEFAULT 0.0'],
  ['upstream_total_ms', 'REAL NOT NULL DEFAULT 0.0'],
  ['request_body', 'TEXT'],
  ['response_body', 'TEXT'],
];

function ensureLatestLogSchema(db) {
  const cols = getLogTableColumns(db);
  for (const [col, def] of LOG_MIGRATION_COLUMNS) {
    if (!cols.has(col)) {
      db.exec(`ALTER TABLE api_request_logs ADD COLUMN ${col} ${def};`);
    }
  }
}

function queryOverview(dbPath, windowName) {
  const db = openReadOnlyDb(dbPath);
  const meta = readDbMeta(dbPath, db);
  if (!db || !meta.tableExists) {
    if (db) db.close();
    return {
      meta,
      window: windowName,
      summary: {
        totalRequests: 0,
        successRequests: 0,
        errorRequests: 0,
        directHits: 0,
        partialHits: 0,
        bypassCount: 0,
        missCount: 0,
        singleflightCount: 0,
        rerankerCount: 0,
        decontextualizedCount: 0,
        failOpenCount: 0,
        roiBypassCount: 0,
        writebackSkippedCount: 0,
        hitRatePct: 0,
        tokenHitRatePct: 0,
        promptTokens: 0,
        completionTokens: 0,
        cachedTokens: 0,
        outputTokensSaved: 0,
        upstreamPromptTokens: 0,
        upstreamOutputTokens: 0,
        pathBAnchorTokens: 0,
        totalTokens: 0,
        avgLatencyMs: 0,
        p50LatencyMs: 0,
        p95LatencyMs: 0,
        avgTtftMs: 0,
        p95TtftMs: 0,
        avgSimilarity: 0,
        avgRerankerScore: 0,
        avgRiskScore: 0,
        avgLambdaT: 0,
        totalCostUsd: 0,
        totalSavingsUsd: 0,
        netSavingsPct: 0,
      },
      timeline: [],
      radialSlices: [],
      models: [],
      accounts: [],
      tenants: [],
      routeBreakdown: [],
      scatterPoints: [],
    };
  }

  try {
    const sinceMs = computeSinceMs(windowName);
    const cols = getLogTableColumns(db);
    const colOrZero = (name) => (cols.has(name) ? name : '0');
    const agg = db
      .prepare(
        `SELECT
          COUNT(*) AS totalRequests,
          SUM(CASE WHEN status_code < 400 AND route != 'ERROR' THEN 1 ELSE 0 END) AS successRequests,
          SUM(CASE WHEN status_code >= 400 OR route = 'ERROR' THEN 1 ELSE 0 END) AS errorRequests,
          SUM(CASE WHEN route = 'LOCAL_DIRECT' AND status_code < 400 THEN 1 ELSE 0 END) AS directHits,
          SUM(CASE WHEN (route = 'SURGICAL_PATCH' OR was_partial_hit = 1) AND status_code < 400 THEN 1 ELSE 0 END) AS partialHits,
          SUM(CASE WHEN decision_stage LIKE 'BYPASS%' THEN 1 ELSE 0 END) AS bypassCount,
          SUM(CASE WHEN route = 'FULL_ORACLE' AND decision_stage NOT LIKE 'BYPASS%' AND status_code < 400 THEN 1 ELSE 0 END) AS missCount,
          SUM(CASE WHEN was_coalesced = 1 THEN 1 ELSE 0 END) AS singleflightCount,
          SUM(CASE WHEN reranker_triggered = 1 THEN 1 ELSE 0 END) AS rerankerCount,
          SUM(CASE WHEN was_decontextualized = 1 THEN 1 ELSE 0 END) AS decontextualizedCount,
          SUM(CASE WHEN fail_open_triggered = 1 THEN 1 ELSE 0 END) AS failOpenCount,
          SUM(CASE WHEN roi_gate_bypassed = 1 THEN 1 ELSE 0 END) AS roiBypassCount,
          SUM(CASE WHEN writeback_skipped = 1 THEN 1 ELSE 0 END) AS writebackSkippedCount,
          COALESCE(SUM(prompt_tokens), 0) AS promptTokens,
          COALESCE(SUM(completion_tokens), 0) AS completionTokens,
          COALESCE(SUM(cached_tokens), 0) AS cachedTokens,
          COALESCE(SUM(${colOrZero('upstream_cached_tokens')}), 0) AS upstreamCachedTokens,
          COALESCE(SUM(output_tokens_saved), 0) AS outputTokensSaved,
          COALESCE(SUM(upstream_prompt_tokens), 0) AS upstreamPromptTokens,
          COALESCE(SUM(upstream_output_tokens), 0) AS upstreamOutputTokens,
          COALESCE(SUM(path_b_anchor_tokens), 0) AS pathBAnchorTokens,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(AVG(latency_ms), 0) AS avgLatencyMs,
          COALESCE(AVG(ttft_ms), 0) AS avgTtftMs,
          COALESCE(AVG(${colOrZero('middleware_overhead_ms')}), 0) AS avgMiddlewareMs,
          COALESCE(AVG(${colOrZero('embed_ms')}), 0) AS avgEmbedMs,
          COALESCE(AVG(${colOrZero('rerank_ms')}), 0) AS avgRerankMs,
          COALESCE(AVG(${colOrZero('upstream_ttft_ms')}), 0) AS avgUpstreamTtftMs,
          COALESCE(AVG(${colOrZero('upstream_total_ms')}), 0) AS avgUpstreamTotalMs,
          COALESCE(AVG(similarity_score), 0) AS avgSimilarity,
          COALESCE(AVG(CASE WHEN reranker_score IS NOT NULL THEN reranker_score END), 0) AS avgRerankerScore,
          COALESCE(AVG(risk_score), 0) AS avgRiskScore,
          COALESCE(AVG(lambda_t), 0) AS avgLambdaT,
          COALESCE(SUM(estimated_cost_usd), 0) AS totalCostUsd,
          COALESCE(SUM(estimated_savings_usd), 0) AS totalSavingsUsd,
          MIN(created_at_ms) AS minTs,
          MAX(created_at_ms) AS maxTs
        FROM api_request_logs
        WHERE created_at_ms >= ?`,
      )
      .get(sinceMs);

    const totalRequests = Number(agg?.totalRequests || 0);
    const directHits = Number(agg?.directHits || 0);
    const partialHits = Number(agg?.partialHits || 0);
    const promptTokens = Number(agg?.promptTokens || 0);
    const completionTokens = Number(agg?.completionTokens || 0);
    const cachedTokens = Number(agg?.cachedTokens || 0);
    const outputTokensSaved = Number(agg?.outputTokensSaved || 0);
    const totalCostUsd = Number(agg?.totalCostUsd || 0);
    const totalSavingsUsd = Number(agg?.totalSavingsUsd || 0);

    const latencyRows = db
      .prepare('SELECT latency_ms, ttft_ms FROM api_request_logs WHERE created_at_ms >= ? ORDER BY latency_ms ASC LIMIT 10000')
      .all(sinceMs);
    const latencies = latencyRows.map((r) => Number(r.latency_ms || 0));
    const ttfts = latencyRows.map((r) => Number(r.ttft_ms || 0)).sort((a, b) => a - b);

    const effectiveHitCount = directHits + partialHits;
    const hitRatePct = totalRequests > 0 ? (effectiveHitCount / totalRequests) * 100 : 0;
    const denominatorTokens = promptTokens + completionTokens;
    const tokenHitRatePct =
      denominatorTokens > 0
        ? Math.min(100, ((cachedTokens + outputTokensSaved) / denominatorTokens) * 100)
        : 0;
    const grossCost = totalCostUsd + totalSavingsUsd;
    const netSavingsPct = grossCost > 0 ? (totalSavingsUsd / grossCost) * 100 : 0;

    // Adaptive bucket size for timeline chart
    const minTs = Number(agg?.minTs || Date.now());
    const maxTs = Number(agg?.maxTs || Date.now());
    const spanMs = Math.max(1, maxTs - minTs);
    let bucketMs = 60 * 1000;
    if (windowName === '15m' || spanMs <= 20 * 60 * 1000) bucketMs = 30 * 1000;
    else if (spanMs <= 3 * 60 * 60 * 1000) bucketMs = 5 * 60 * 1000;
    else if (spanMs <= 36 * 60 * 60 * 1000) bucketMs = 60 * 60 * 1000;
    else bucketMs = 6 * 60 * 60 * 1000;

    const timeline = db
      .prepare(
        `SELECT
          (CAST(created_at_ms / ? AS INTEGER) * ?) AS bucketMs,
          COUNT(*) AS requests,
          SUM(CASE WHEN route = 'LOCAL_DIRECT' AND status_code < 400 THEN 1 ELSE 0 END) AS directHits,
          SUM(CASE WHEN route = 'SURGICAL_PATCH' AND status_code < 400 THEN 1 ELSE 0 END) AS partialHits,
          SUM(CASE WHEN route = 'FULL_ORACLE' AND status_code < 400 THEN 1 ELSE 0 END) AS oracleMisses,
          SUM(CASE WHEN status_code >= 400 OR route = 'ERROR' THEN 1 ELSE 0 END) AS errors,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(SUM(cached_tokens + output_tokens_saved), 0) AS savedTokens,
          COALESCE(SUM(estimated_cost_usd), 0) AS costUsd,
          COALESCE(SUM(estimated_savings_usd), 0) AS savingsUsd,
          COALESCE(AVG(latency_ms), 0) AS avgLatencyMs
        FROM api_request_logs
        WHERE created_at_ms >= ?
        GROUP BY bucketMs
        ORDER BY bucketMs ASC
        LIMIT 120`,
      )
      .all(bucketMs, bucketMs, sinceMs);

    // 36-slice radial burst ring (mirrors & elevates the radial sunburst bar widget)
    const sliceCount = 36;
    const radialRaw = db
      .prepare(
        `SELECT
          CASE
            WHEN ? <= 1 THEN 0
            ELSE MIN(35, MAX(0, CAST(((created_at_ms - ?) * 36.0) / ? AS INTEGER)))
          END AS sliceIdx,
          COUNT(*) AS requests,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(SUM(cached_tokens + output_tokens_saved), 0) AS savedTokens,
          SUM(CASE WHEN route IN ('LOCAL_DIRECT', 'SURGICAL_PATCH') AND status_code < 400 THEN 1 ELSE 0 END) AS hits
        FROM api_request_logs
        WHERE created_at_ms >= ?
        GROUP BY sliceIdx
        ORDER BY sliceIdx ASC`,
      )
      .all(spanMs, minTs, spanMs, sinceMs);

    const radialMap = new Map(radialRaw.map((r) => [Number(r.sliceIdx), r]));
    const radialSlices = Array.from({ length: sliceCount }, (_, idx) => {
      const hit = radialMap.get(idx);
      const reqs = Number(hit?.requests || 0);
      const hits = Number(hit?.hits || 0);
      return {
        slice: idx,
        requests: reqs,
        totalTokens: Number(hit?.totalTokens || 0),
        savedTokens: Number(hit?.savedTokens || 0),
        hitRatio: reqs > 0 ? hits / reqs : 0,
      };
    });

    const models = db
      .prepare(
        `SELECT
          real_model AS model,
          COUNT(*) AS requests,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(SUM(prompt_tokens), 0) AS promptTokens,
          COALESCE(SUM(completion_tokens), 0) AS completionTokens,
          COALESCE(SUM(cached_tokens + output_tokens_saved), 0) AS savedTokens,
          COALESCE(SUM(estimated_cost_usd), 0) AS costUsd,
          COALESCE(SUM(estimated_savings_usd), 0) AS savingsUsd,
          SUM(CASE WHEN route IN ('LOCAL_DIRECT', 'SURGICAL_PATCH') AND status_code < 400 THEN 1 ELSE 0 END) AS hitRequests,
          COALESCE(AVG(ttft_ms), 0) AS avgTtftMs,
          COALESCE(AVG(latency_ms), 0) AS avgLatencyMs
        FROM api_request_logs
        WHERE created_at_ms >= ?
        GROUP BY real_model
        ORDER BY totalTokens DESC
        LIMIT 20`,
      )
      .all(sinceMs)
      .map((m) => ({
        ...m,
        hitRatePct: Number(m.requests) > 0 ? (Number(m.hitRequests) / Number(m.requests)) * 100 : 0,
      }));

    const accounts = db
      .prepare(
        `SELECT
          account,
          COUNT(*) AS requests,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(SUM(cached_tokens + output_tokens_saved), 0) AS savedTokens,
          COALESCE(SUM(estimated_cost_usd), 0) AS costUsd,
          COALESCE(SUM(estimated_savings_usd), 0) AS savingsUsd,
          SUM(CASE WHEN route IN ('LOCAL_DIRECT', 'SURGICAL_PATCH') AND status_code < 400 THEN 1 ELSE 0 END) AS hitRequests
        FROM api_request_logs
        WHERE created_at_ms >= ?
        GROUP BY account
        ORDER BY totalTokens DESC
        LIMIT 20`,
      )
      .all(sinceMs)
      .map((a) => ({
        ...a,
        hitRatePct: Number(a.requests) > 0 ? (Number(a.hitRequests) / Number(a.requests)) * 100 : 0,
      }));

    const tenants = db
      .prepare(
        `SELECT
          tenant_id AS tenantId,
          COUNT(*) AS requests,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(SUM(cached_tokens + output_tokens_saved), 0) AS savedTokens,
          COALESCE(SUM(estimated_cost_usd), 0) AS costUsd,
          COALESCE(SUM(estimated_savings_usd), 0) AS savingsUsd,
          SUM(CASE WHEN route IN ('LOCAL_DIRECT', 'SURGICAL_PATCH') AND status_code < 400 THEN 1 ELSE 0 END) AS hitRequests
        FROM api_request_logs
        WHERE created_at_ms >= ?
        GROUP BY tenant_id
        ORDER BY totalTokens DESC
        LIMIT 20`,
      )
      .all(sinceMs)
      .map((t) => ({
        ...t,
        hitRatePct: Number(t.requests) > 0 ? (Number(t.hitRequests) / Number(t.requests)) * 100 : 0,
      }));

    const routeBreakdown = db
      .prepare(
        `SELECT
          route,
          cache_tier AS cacheTier,
          decision_stage AS decisionStage,
          COUNT(*) AS requests,
          COALESCE(SUM(total_tokens), 0) AS totalTokens,
          COALESCE(SUM(estimated_savings_usd), 0) AS savingsUsd
        FROM api_request_logs
        WHERE created_at_ms >= ?
        GROUP BY route, cache_tier, decision_stage
        ORDER BY requests DESC
        LIMIT 25`,
      )
      .all(sinceMs);

    const scatterPoints = db
      .prepare(
        `SELECT
          id,
          created_at_ms AS createdAtMs,
          real_model AS model,
          route,
          cache_tier AS cacheTier,
          decision_stage AS decisionStage,
          latency_ms AS latencyMs,
          ttft_ms AS ttftMs,
          similarity_score AS similarityScore,
          reranker_score AS rerankerScore,
          risk_score AS riskScore,
          lambda_t AS lambdaT,
          total_tokens AS totalTokens,
          cached_tokens AS cachedTokens
        FROM api_request_logs
        WHERE created_at_ms >= ?
        ORDER BY created_at_ms DESC, id DESC
        LIMIT 240`,
      )
      .all(sinceMs);

    return {
      meta,
      window: windowName,
      summary: {
        totalRequests,
        successRequests: Number(agg?.successRequests || 0),
        errorRequests: Number(agg?.errorRequests || 0),
        directHits,
        partialHits,
        bypassCount: Number(agg?.bypassCount || 0),
        missCount: Number(agg?.missCount || 0),
        singleflightCount: Number(agg?.singleflightCount || 0),
        rerankerCount: Number(agg?.rerankerCount || 0),
        decontextualizedCount: Number(agg?.decontextualizedCount || 0),
        failOpenCount: Number(agg?.failOpenCount || 0),
        roiBypassCount: Number(agg?.roiBypassCount || 0),
        writebackSkippedCount: Number(agg?.writebackSkippedCount || 0),
        hitRatePct,
        tokenHitRatePct,
        promptTokens,
        completionTokens,
        cachedTokens,
        upstreamCachedTokens: Number(agg?.upstreamCachedTokens || 0),
        outputTokensSaved,
        upstreamPromptTokens: Number(agg?.upstreamPromptTokens || 0),
        upstreamOutputTokens: Number(agg?.upstreamOutputTokens || 0),
        pathBAnchorTokens: Number(agg?.pathBAnchorTokens || 0),
        totalTokens: Number(agg?.totalTokens || 0),
        avgLatencyMs: Number(agg?.avgLatencyMs || 0),
        p50LatencyMs: percentile(latencies, 0.5),
        p95LatencyMs: percentile(latencies, 0.95),
        avgTtftMs: Number(agg?.avgTtftMs || 0),
        p95TtftMs: percentile(ttfts, 0.95),
        avgMiddlewareMs: Number(agg?.avgMiddlewareMs || 0),
        avgEmbedMs: Number(agg?.avgEmbedMs || 0),
        avgRerankMs: Number(agg?.avgRerankMs || 0),
        avgUpstreamTtftMs: Number(agg?.avgUpstreamTtftMs || 0),
        avgUpstreamTotalMs: Number(agg?.avgUpstreamTotalMs || 0),
        avgSimilarity: Number(agg?.avgSimilarity || 0),
        avgRerankerScore: Number(agg?.avgRerankerScore || 0),
        avgRiskScore: Number(agg?.avgRiskScore || 0),
        avgLambdaT: Number(agg?.avgLambdaT || 0),
        totalCostUsd,
        totalSavingsUsd,
        netSavingsPct,
      },
      timeline,
      radialSlices,
      models,
      accounts,
      tenants,
      routeBreakdown,
      scatterPoints,
    };
  } finally {
    db.close();
  }
}

function queryLogs(dbPath, params) {
  const db = openReadOnlyDb(dbPath);
  const meta = readDbMeta(dbPath, db);
  if (!db || !meta.tableExists) {
    if (db) db.close();
    return { meta, total: 0, rows: [] };
  }
  try {
    const limit = Math.min(200, Math.max(1, Number(params.get('limit') || 50)));
    const offset = Math.max(0, Number(params.get('offset') || 0));
    const windowName = params.get('window') || 'all';
    const search = (params.get('search') || '').trim();
    const route = (params.get('route') || '').trim();
    const tier = (params.get('tier') || '').trim();
    const status = (params.get('status') || '').trim();

    const clauses = ['created_at_ms >= ?'];
    const args = [computeSinceMs(windowName)];

    if (search) {
      clauses.push(
        '(request_id LIKE ? OR real_model LIKE ? OR requested_model LIKE ? OR account LIKE ? OR tenant_id LIKE ? OR decision_stage LIKE ?)',
      );
      const pattern = `%${search}%`;
      args.push(pattern, pattern, pattern, pattern, pattern, pattern);
    }
    if (route && route !== 'ALL') {
      clauses.push('route = ?');
      args.push(route);
    }
    if (tier && tier !== 'ALL') {
      clauses.push('cache_tier = ?');
      args.push(tier);
    }
    if (status === '2xx') {
      clauses.push('status_code >= 200 AND status_code < 400');
    } else if (status === 'err') {
      clauses.push('(status_code >= 400 OR route = "ERROR")');
    }

    const whereSql = clauses.join(' AND ');
    const countRow = db.prepare(`SELECT COUNT(*) AS cnt FROM api_request_logs WHERE ${whereSql}`).get(...args);
    const total = Number(countRow?.cnt || 0);

    const cols = getLogTableColumns(db);
    const colAlias = (name, alias) => (cols.has(name) ? `${name} AS ${alias}` : `0 AS ${alias}`);

    const rows = db
      .prepare(
        `SELECT
          id,
          request_id AS requestId,
          created_at_ms AS createdAtMs,
          method,
          endpoint,
          protocol,
          status_code AS statusCode,
          stream,
          requested_model AS requestedModel,
          real_model AS realModel,
          account,
          tenant_id AS tenantId,
          user_id AS userId,
          namespace,
          prompt_tokens AS promptTokens,
          completion_tokens AS completionTokens,
          cached_tokens AS cachedTokens,
          ${colAlias('upstream_cached_tokens', 'upstreamCachedTokens')},
          output_tokens_saved AS outputTokensSaved,
          upstream_prompt_tokens AS upstreamPromptTokens,
          upstream_output_tokens AS upstreamOutputTokens,
          path_b_anchor_tokens AS pathBAnchorTokens,
          total_tokens AS totalTokens,
          latency_ms AS latencyMs,
          ttft_ms AS ttftMs,
          ${colAlias('middleware_overhead_ms', 'middlewareOverheadMs')},
          ${colAlias('embed_ms', 'embedMs')},
          ${colAlias('rerank_ms', 'rerankMs')},
          ${colAlias('upstream_ttft_ms', 'upstreamTtftMs')},
          ${colAlias('upstream_total_ms', 'upstreamTotalMs')},
          route,
          cache_tier AS cacheTier,
          decision_stage AS decisionStage,
          guard_reason AS guardReason,
          writeback_skipped AS writebackSkipped,
          was_partial_hit AS wasPartialHit,
          was_coalesced AS wasCoalesced,
          was_decontextualized AS wasDecontextualized,
          fail_open_triggered AS failOpenTriggered,
          roi_gate_bypassed AS roiGateBypassed,
          reranker_triggered AS rerankerTriggered,
          reranker_score AS rerankerScore,
          similarity_score AS similarityScore,
          risk_score AS riskScore,
          lambda_t AS lambdaT,
          dag_node_count AS dagNodeCount,
          dag_cached_nodes AS dagCachedNodes,
          dag_miss_nodes AS dagMissNodes,
          dag_decision AS dagDecision,
          finish_reason AS finishReason,
          error_message AS errorMessage,
          estimated_cost_usd AS estimatedCostUsd,
          estimated_savings_usd AS estimatedSavingsUsd,
          ${cols.has('request_body') ? 'CASE WHEN request_body IS NOT NULL AND length(request_body) > 0 THEN 1 ELSE 0 END AS hasRequestBody' : '0 AS hasRequestBody'},
          ${cols.has('response_body') ? 'CASE WHEN response_body IS NOT NULL AND length(response_body) > 0 THEN 1 ELSE 0 END AS hasResponseBody' : '0 AS hasResponseBody'}
        FROM api_request_logs
        WHERE ${whereSql}
        ORDER BY created_at_ms DESC, id DESC
        LIMIT ? OFFSET ?`,
      )
      .all(...args, limit, offset);

    return { meta, total, rows };
  } finally {
    db.close();
  }
}

function queryLogDetail(dbPath, idValue) {
  const rowId = Number(idValue);
  if (!Number.isInteger(rowId) || rowId <= 0) {
    throw new Error('Invalid log record id');
  }
  const db = openReadOnlyDb(dbPath);
  const meta = readDbMeta(dbPath, db);
  if (!db || !meta.tableExists) {
    if (db) db.close();
    return { meta, row: null };
  }
  try {
    const cols = getLogTableColumns(db);
    const colAlias = (name, alias, fallback = '0') =>
      cols.has(name) ? `${name} AS ${alias}` : `${fallback} AS ${alias}`;

    const row = db
      .prepare(
        `SELECT
          id,
          request_id AS requestId,
          created_at_ms AS createdAtMs,
          method,
          endpoint,
          protocol,
          status_code AS statusCode,
          stream,
          requested_model AS requestedModel,
          real_model AS realModel,
          account,
          tenant_id AS tenantId,
          user_id AS userId,
          namespace,
          prompt_tokens AS promptTokens,
          completion_tokens AS completionTokens,
          cached_tokens AS cachedTokens,
          ${colAlias('upstream_cached_tokens', 'upstreamCachedTokens')},
          output_tokens_saved AS outputTokensSaved,
          upstream_prompt_tokens AS upstreamPromptTokens,
          upstream_output_tokens AS upstreamOutputTokens,
          path_b_anchor_tokens AS pathBAnchorTokens,
          total_tokens AS totalTokens,
          latency_ms AS latencyMs,
          ttft_ms AS ttftMs,
          ${colAlias('middleware_overhead_ms', 'middlewareOverheadMs')},
          ${colAlias('embed_ms', 'embedMs')},
          ${colAlias('rerank_ms', 'rerankMs')},
          ${colAlias('upstream_ttft_ms', 'upstreamTtftMs')},
          ${colAlias('upstream_total_ms', 'upstreamTotalMs')},
          route,
          cache_tier AS cacheTier,
          decision_stage AS decisionStage,
          guard_reason AS guardReason,
          writeback_skipped AS writebackSkipped,
          was_partial_hit AS wasPartialHit,
          was_coalesced AS wasCoalesced,
          was_decontextualized AS wasDecontextualized,
          fail_open_triggered AS failOpenTriggered,
          roi_gate_bypassed AS roiGateBypassed,
          reranker_triggered AS rerankerTriggered,
          reranker_score AS rerankerScore,
          similarity_score AS similarityScore,
          risk_score AS riskScore,
          lambda_t AS lambdaT,
          dag_node_count AS dagNodeCount,
          dag_cached_nodes AS dagCachedNodes,
          dag_miss_nodes AS dagMissNodes,
          dag_decision AS dagDecision,
          finish_reason AS finishReason,
          error_message AS errorMessage,
          estimated_cost_usd AS estimatedCostUsd,
          estimated_savings_usd AS estimatedSavingsUsd,
          ${colAlias('request_body', 'requestBody', 'NULL')},
          ${colAlias('response_body', 'responseBody', 'NULL')}
        FROM api_request_logs
        WHERE id = ?
        LIMIT 1`,
      )
      .get(rowId);

    return { meta, row: row || null };
  } finally {
    db.close();
  }
}

function executeReadOnlySql(dbPath, sqlText) {
  const cleaned = String(sqlText || '').trim().replace(/;+\s*$/, '');
  if (!cleaned) {
    throw new Error('SQL query cannot be empty');
  }
  if (cleaned.includes(';')) {
    throw new Error('Only a single SQL statement per execution is permitted');
  }
  const upper = cleaned.replace(/^\/\*[\s\S]*?\*\/\s*/g, '').trimStart().toUpperCase();
  const allowed =
    upper.startsWith('SELECT') ||
    upper.startsWith('WITH') ||
    upper.startsWith('EXPLAIN') ||
    upper.startsWith('PRAGMA');
  if (!allowed) {
    throw new Error('SQL Studio enforces read-only queries (SELECT / WITH / EXPLAIN / PRAGMA)');
  }

  const db = openReadOnlyDb(dbPath);
  if (!db) {
    throw new Error(`SQLite database not found at: ${dbPath}`);
  }
  try {
    const start = performance.now();
    const stmt = db.prepare(cleaned);
    const allRows = stmt.all();
    const durationMs = Number((performance.now() - start).toFixed(2));
    const truncated = allRows.length > 1000;
    const rows = truncated ? allRows.slice(0, 1000) : allRows;
    const columns = rows.length > 0 ? Object.keys(rows[0]) : [];
    return {
      columns,
      rows,
      rowCount: allRows.length,
      returnedCount: rows.length,
      truncated,
      durationMs,
    };
  } finally {
    db.close();
  }
}

function initEmptyDatabase(dbPath) {
  fs.mkdirSync(path.dirname(dbPath), { recursive: true });
  const db = new DatabaseSync(dbPath);
  try {
    db.exec('PRAGMA journal_mode = WAL;');
    db.exec(SCHEMA_SQL);
    ensureLatestLogSchema(db);
  } finally {
    db.close();
  }
  return readDbMeta(dbPath, null);
}

function createDemoSandboxDatabase(envValues) {
  const dataDir = envValues.EDKVM_DATA_DIR
    ? path.isAbsolute(envValues.EDKVM_DATA_DIR)
      ? envValues.EDKVM_DATA_DIR
      : path.resolve(REPO_ROOT, envValues.EDKVM_DATA_DIR)
    : path.join(REPO_ROOT, 'data', 'edkvm');
  const demoPath = path.join(dataDir, 'edkvm_demo.db');
  fs.mkdirSync(path.dirname(demoPath), { recursive: true });
  const db = new DatabaseSync(demoPath);
  try {
    db.exec('PRAGMA journal_mode = WAL;');
    db.exec(SCHEMA_SQL);
    ensureLatestLogSchema(db);
    db.exec('DELETE FROM api_request_logs;');

    const insert = db.prepare(`
      INSERT INTO api_request_logs (
        request_id, created_at_ms, method, endpoint, protocol, status_code, stream,
        requested_model, real_model, account, tenant_id, user_id, namespace,
        prompt_tokens, completion_tokens, cached_tokens, output_tokens_saved,
        upstream_prompt_tokens, upstream_output_tokens, path_b_anchor_tokens, total_tokens,
        latency_ms, ttft_ms, route, cache_tier, decision_stage, guard_reason,
        writeback_skipped, was_partial_hit, was_coalesced, was_decontextualized,
        fail_open_triggered, roi_gate_bypassed, reranker_triggered, reranker_score,
        similarity_score, risk_score, lambda_t,
        dag_node_count, dag_cached_nodes, dag_miss_nodes, dag_decision,
        finish_reason, error_message, estimated_cost_usd, estimated_savings_usd,
        request_body, response_body
      ) VALUES (
        ?, ?, 'POST', '/v1/chat/completions', 'OpenAI', ?, ?,
        ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?
      )
    `);

    const now = Date.now();
    const models = [
      { req: 'gemini-3.8-flash', real: 'gemini-3.8-flash', weight: 0.56, inPrice: 0.35, outPrice: 1.4 },
      { req: 'gemini-4-hydrogen-low', real: 'gemini-4-hydrogen-low', weight: 0.24, inPrice: 2.5, outPrice: 10.0 },
      { req: 'gpt-4o-mini', real: 'gpt-4o-mini', weight: 0.14, inPrice: 0.15, outPrice: 0.6 },
      { req: 'qwen2.5:1.5b', real: 'qwen2.5:1.5b', weight: 0.06, inPrice: 0.05, outPrice: 0.1 },
    ];
    const accounts = ['t44***@gmail.com', 'ops-prod-01', 'research-lab', 'vip-gateway'];
    const tenants = ['tenant-alpha', 'tenant-beta', 'public-knowledge'];
    const namespaces = ['global::docs', 'code::rust', 'qa::product', 'rag::finance'];

    db.exec('BEGIN TRANSACTION;');
    for (let i = 0; i < 420; i++) {
      const mPick = ((i * 17) % 100) / 100;
      const model =
        mPick < 0.56 ? models[0] : mPick < 0.8 ? models[1] : mPick < 0.94 ? models[2] : models[3];
      const account = accounts[i % accounts.length];
      const tenant = tenants[i % tenants.length];
      const ns = namespaces[i % namespaces.length];
      const ageMs = Math.floor(((420 - i) / 420) * 18 * 60 * 60 * 1000) + (i % 13) * 7000;
      const createdAtMs = now - ageMs;

      const roll = (i * 29 + 7) % 100;
      let route = 'LOCAL_DIRECT';
      let cacheTier = 'L2_GLOBAL_SHARED';
      let decisionStage = 'HIT_FAST_HIGH_SIM';
      let guardReason = 'NONE';
      let statusCode = 200;
      let rerankTriggered = 0;
      let rerankScore = null;
      let similarity = 0.94;
      let risk = 0.06;
      let latencyMs = 14 + (i % 25);
      let ttftMs = 9 + (i % 12);
      let wasPartial = 0;
      let wasCoalesced = 0;
      let wasDecont = i % 9 === 0 ? 1 : 0;
      let writebackSkipped = 0;
      let roiBypassed = 0;
      let failOpen = 0;
      let finishReason = 'stop';
      let errMsg = null;

      const promptTokens = 280 + (i % 14) * 165;
      const completionTokens = 110 + (i % 11) * 95;
      let cachedTokens = promptTokens;
      let outputSaved = completionTokens;
      let upstreamPrompt = 0;
      let upstreamOutput = 0;
      let pathBAnchor = 0;
      let dagNodes = 4;
      let dagCached = 4;
      let dagMiss = 0;
      let dagDecision = 'FULL_LOCAL_REUSE';

      if (roll < 52) {
        route = 'LOCAL_DIRECT';
        cacheTier = i % 3 === 0 ? 'L1_PRIVATE' : 'L2_GLOBAL_SHARED';
        decisionStage = i % 2 === 0 ? 'HIT_EXACT' : 'HIT_FAST_HIGH_SIM';
        similarity = 0.955 + ((i % 40) / 1000);
        risk = 0.03 + ((i % 7) / 100);
        if (i % 11 === 0) {
          wasCoalesced = 1;
          decisionStage = 'SINGLEFLIGHT_COALESCED';
        }
      } else if (roll < 74) {
        route = 'LOCAL_DIRECT';
        cacheTier = 'L2_GLOBAL_SHARED';
        decisionStage = 'HIT_RERANKER_VERIFIED';
        rerankTriggered = 1;
        rerankScore = 0.87 + ((i % 11) / 100);
        similarity = 0.81 + ((i % 13) / 100);
        risk = 0.11 + ((i % 9) / 100);
        latencyMs = 46 + (i % 38);
        ttftMs = 31 + (i % 20);
      } else if (roll < 86) {
        route = 'SURGICAL_PATCH';
        cacheTier = 'L2_GLOBAL_SHARED';
        decisionStage = 'DAG_PARTIAL_DELTA';
        wasPartial = 1;
        rerankTriggered = 1;
        rerankScore = 0.82 + ((i % 9) / 100);
        similarity = 0.79 + ((i % 9) / 100);
        risk = 0.15 + ((i % 6) / 100);
        cachedTokens = Math.floor(promptTokens * 0.68);
        outputSaved = Math.floor(completionTokens * 0.45);
        upstreamPrompt = promptTokens - cachedTokens;
        upstreamOutput = completionTokens - outputSaved;
        pathBAnchor = Math.floor(cachedTokens * 0.3);
        dagNodes = 5;
        dagCached = 3;
        dagMiss = 2;
        dagDecision = 'DAG_PARTIAL_ASSEMBLY';
        latencyMs = 420 + (i % 360);
        ttftMs = 190 + (i % 130);
      } else if (roll < 97) {
        route = 'FULL_ORACLE';
        cacheTier = i % 4 === 0 ? 'BYPASS' : 'L1_PRIVATE';
        decisionStage = i % 4 === 0 ? 'BYPASS_LATENT_PROBE' : 'MISS_BELOW_SIM_FLOOR';
        guardReason = i % 4 === 0 ? 'TEMPORAL_VOLATILITY' : 'NONE';
        writebackSkipped = i % 4 === 0 ? 1 : 0;
        rerankTriggered = i % 4 !== 0 ? 1 : 0;
        rerankScore = rerankTriggered ? 0.52 + ((i % 20) / 100) : null;
        similarity = 0.58 + ((i % 18) / 100);
        risk = 0.28 + ((i % 24) / 100);
        cachedTokens = 0;
        outputSaved = 0;
        upstreamPrompt = promptTokens;
        upstreamOutput = completionTokens;
        dagNodes = 3;
        dagCached = 0;
        dagMiss = 3;
        dagDecision = 'FULL_UPSTREAM_ORACLE';
        latencyMs = 1650 + (i % 14) * 420;
        ttftMs = 880 + (i % 10) * 260;
        roiBypassed = i % 7 === 0 ? 1 : 0;
      } else {
        route = 'ERROR';
        cacheTier = 'none';
        decisionStage = 'error';
        guardReason = 'UPSTREAM_TIMEOUT';
        statusCode = 502;
        cachedTokens = 0;
        outputSaved = 0;
        upstreamPrompt = promptTokens;
        upstreamOutput = 0;
        finishReason = 'error';
        errMsg = 'upstream oracle timeout after 30000ms';
        latencyMs = 3010;
        ttftMs = 3010;
        similarity = 0.44;
        risk = 0.61;
      }

      const totalTokens = promptTokens + completionTokens;
      const upstreamCost =
        (upstreamPrompt / 1_000_000) * model.inPrice + (upstreamOutput / 1_000_000) * model.outPrice;
      const savingsUsd =
        (cachedTokens / 1_000_000) * model.inPrice + (outputSaved / 1_000_000) * model.outPrice;

      const isStream = i % 3 === 0 ? 0 : 1;
      const demoPromptPairs = [
        [
          '请问《红楼梦》的作者是谁？贾宝玉首次出场是在第几回？',
          '《红楼梦》前八十回作者是曹雪芹，后四十回一般认为由高鹗续写；贾宝玉在第三回“金陵城起复贾雨村，荣国府收养林黛玉”中正式出场。',
        ],
        [
          '如何在 Rust Axum 中实现高并发零阻塞的 SQLite WAL 审计落盘？',
          '可以通过独立后台线程持有 rusqlite::Connection（启用 WAL 与 busy_timeout），请求路径通过 std::sync::mpsc 异步投递记录，完全不阻塞 Tokio worker。',
        ],
        [
          '解释一下 ED-KVM 的 Conditional Hit-Only CRC 风险校准原理。',
          'Conditional Hit-Only CRC 仅以实际命中路径作为分母计算风险分布，避免大量未命中样本稀释误命中率，并通过在线 λ_t 更新动态收紧阈值。',
        ],
      ];
      const [demoQuestion, demoAnswer] = demoPromptPairs[i % demoPromptPairs.length];
      const reqPayload = {
        model: model.req,
        stream: Boolean(isStream),
        temperature: route === 'FULL_ORACLE' && guardReason === 'TEMPORAL_VOLATILITY' ? 0.7 : 0.1,
        messages: [
          {
            role: 'system',
            content: 'You are an accurate enterprise technical assistant running behind ED-KVM semantic cache gateway.',
          },
          {
            role: 'user',
            content:
              route === 'SURGICAL_PATCH'
                ? `${demoQuestion} 另外今天北京的实时天气怎么样？`
                : demoQuestion,
          },
        ],
        ...(route === 'SURGICAL_PATCH'
          ? {
              tools: [
                {
                  type: 'function',
                  function: {
                    name: 'get_realtime_weather',
                    description: 'Fetch live weather forecast for a given city.',
                    parameters: {
                      type: 'object',
                      properties: { city: { type: 'string' } },
                      required: ['city'],
                    },
                  },
                },
              ],
            }
          : {}),
      };
      const reqId = `req_demo_${String(i + 1).padStart(4, '0')}`;
      const respPayload =
        statusCode >= 400
          ? {
              error: {
                status: statusCode,
                message: errMsg || 'upstream error',
              },
            }
          : {
              id: reqId,
              object: isStream ? 'chat.completion.stream' : 'chat.completion',
              created: Math.floor(createdAtMs / 1000),
              model: model.real,
              choices: [
                {
                  index: 0,
                  message: {
                    role: 'assistant',
                    content:
                      route === 'SURGICAL_PATCH'
                        ? `${demoAnswer}\n\n[实时工具补全] 已调用 get_realtime_weather(city="北京") 获取最新天气预报。`
                        : demoAnswer,
                    ...(route === 'SURGICAL_PATCH'
                      ? {
                          tool_calls: [
                            {
                              id: `call_demo_${i + 1}`,
                              type: 'function',
                              function: {
                                name: 'get_realtime_weather',
                                arguments: '{"city":"北京"}',
                              },
                            },
                          ],
                        }
                      : {}),
                  },
                  finish_reason: finishReason,
                },
              ],
              usage: {
                prompt_tokens: promptTokens,
                completion_tokens: completionTokens,
                total_tokens: totalTokens,
              },
              edkvm: {
                route,
                cache_tier: cacheTier,
                decision_stage: decisionStage,
                similarity_score: Number(similarity.toFixed(4)),
                risk_score: Number(risk.toFixed(4)),
              },
            };

      insert.run(
        reqId,
        createdAtMs,
        statusCode,
        isStream,
        model.req,
        model.real,
        account,
        tenant,
        `usr_${(i % 18) + 1}`,
        ns,
        promptTokens,
        completionTokens,
        cachedTokens,
        outputSaved,
        upstreamPrompt,
        upstreamOutput,
        pathBAnchor,
        totalTokens,
        latencyMs,
        ttftMs,
        route,
        cacheTier,
        decisionStage,
        guardReason,
        writebackSkipped,
        wasPartial,
        wasCoalesced,
        wasDecont,
        failOpen,
        roiBypassed,
        rerankTriggered,
        rerankScore,
        similarity,
        risk,
        0.18 + ((i % 12) / 100),
        dagNodes,
        dagCached,
        dagMiss,
        dagDecision,
        finishReason,
        errMsg,
        upstreamCost,
        savingsUsd,
        JSON.stringify(reqPayload),
        JSON.stringify(respPayload),
      );
    }
    db.exec('COMMIT;');
    return {
      meta: readDbMeta(demoPath, db),
      demoPath,
    };
  } finally {
    db.close();
  }
}

async function probeHttpEndpoint(name, url, method = 'GET', body = null) {
  const start = performance.now();
  const targetUrl = String(url || '').trim();
  if (!targetUrl) {
    return { name, url: '', ok: false, status: 0, latencyMs: 0, detail: '未配置地址' };
  }
  const normalized = /^https?:\/\//i.test(targetUrl) ? targetUrl : `http://${targetUrl}`;
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    const res = await fetch(normalized, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    clearTimeout(timer);
    const latencyMs = Number((performance.now() - start).toFixed(1));
    const text = await res.text();
    let snippet = text.slice(0, 180);
    try {
      const parsed = JSON.parse(text);
      if (parsed?.status || parsed?.model || parsed?.data) {
        snippet = JSON.stringify(parsed).slice(0, 180);
      }
    } catch {
      // plain text is fine
    }
    return {
      name,
      url: normalized,
      ok: res.ok,
      status: res.status,
      latencyMs,
      detail: snippet || `HTTP ${res.status}`,
    };
  } catch (err) {
    const latencyMs = Number((performance.now() - start).toFixed(1));
    return {
      name,
      url: normalized,
      ok: false,
      status: 0,
      latencyMs,
      detail: err instanceof Error ? err.message : String(err),
    };
  }
}

function toOriginHealthzUrl(rawUrl) {
  const clean = String(rawUrl || '').trim();
  if (!clean) return '';
  const withProto = /^https?:\/\//i.test(clean) ? clean : `http://${clean}`;
  try {
    const parsed = new URL(withProto);
    return `${parsed.origin}/healthz`;
  } catch {
    return `${withProto.replace(/\/+$/, '')}/healthz`;
  }
}

function normalizeEmbeddingProbeUrl(baseUrl) {
  return toOriginHealthzUrl(baseUrl);
}

function normalizeRerankerProbeUrl(baseUrl) {
  return toOriginHealthzUrl(baseUrl);
}

function normalizeBackendProbeUrl(addr) {
  return toOriginHealthzUrl(addr || '127.0.0.1:8080');
}

async function readJsonBody(req) {
  const chunks = [];
  for await (const chunk of req) {
    chunks.push(chunk);
  }
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  if (!raw) return {};
  return JSON.parse(raw);
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.statusCode = statusCode;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.end(body);
}

export function createApiHandler() {
  return async function handleApi(req, res) {
    const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
    // When mounted under Vite middleware `/api`, reqUrl.pathname omits `/api`; when standalone it includes `/api`.
    const pathname = reqUrl.pathname.startsWith('/api')
      ? reqUrl.pathname.slice(4) || '/'
      : reqUrl.pathname;

    try {
      const envState = readEnvState();
      const dbPath = resolveDbPath(reqUrl.searchParams.get('dbPath'), envState.values);

      if (req.method === 'GET' && pathname === '/health') {
        const db = openReadOnlyDb(dbPath);
        const meta = readDbMeta(dbPath, db);
        if (db) db.close();
        return sendJson(res, 200, {
          status: 'ok',
          decoupled: true,
          repoRoot: REPO_ROOT,
          db: meta,
          databases: discoverSqliteFiles(envState.values),
        });
      }

      if (req.method === 'GET' && pathname === '/overview') {
        const windowName = reqUrl.searchParams.get('window') || 'all';
        const data = queryOverview(dbPath, windowName);
        return sendJson(res, 200, {
          ...data,
          databases: discoverSqliteFiles(envState.values),
        });
      }

      if (req.method === 'GET' && pathname === '/logs') {
        const data = queryLogs(dbPath, reqUrl.searchParams);
        return sendJson(res, 200, data);
      }

      if (req.method === 'GET' && pathname === '/log-detail') {
        const data = queryLogDetail(dbPath, reqUrl.searchParams.get('id'));
        if (!data.row) {
          return sendJson(res, 404, { error: 'Log record not found' });
        }
        return sendJson(res, 200, data);
      }

      if (req.method === 'POST' && pathname === '/sql') {
        const body = await readJsonBody(req);
        const targetDb = resolveDbPath(body.dbPath || reqUrl.searchParams.get('dbPath'), envState.values);
        const result = executeReadOnlySql(targetDb, body.sql);
        return sendJson(res, 200, result);
      }

      if (req.method === 'GET' && pathname === '/config') {
        const db = openReadOnlyDb(dbPath);
        const meta = readDbMeta(dbPath, db);
        if (db) db.close();
        return sendJson(res, 200, {
          ...envState,
          db: meta,
          databases: discoverSqliteFiles(envState.values),
        });
      }

      if (req.method === 'POST' && pathname === '/config') {
        const body = await readJsonBody(req);
        if (!body || typeof body.values !== 'object') {
          return sendJson(res, 400, { error: 'Expected { values: Record<string, string> }' });
        }
        const sanitized = {};
        for (const [k, v] of Object.entries(body.values)) {
          if (/^[A-Z0-9_]+$/.test(k)) {
            sanitized[k] = String(v ?? '');
          }
        }
        const updated = writeEnvUpdates(sanitized);
        const resolved = resolveDbPath(null, updated.values);
        const db = openReadOnlyDb(resolved);
        const meta = readDbMeta(resolved, db);
        if (db) db.close();
        return sendJson(res, 200, {
          saved: true,
          ...updated,
          db: meta,
          databases: discoverSqliteFiles(updated.values),
        });
      }

      if (req.method === 'POST' && pathname === '/probe') {
        const body = await readJsonBody(req);
        const embedUrl = normalizeEmbeddingProbeUrl(
          body.embeddingBaseUrl ?? envState.values.EMBEDDING_BASE_URL,
        );
        const rerankUrl = normalizeRerankerProbeUrl(
          body.rerankerBaseUrl ?? envState.values.RERANKER_BASE_URL,
        );
        const backendUrl = normalizeBackendProbeUrl(
          body.backendAddr ?? envState.values.EDKVM_BACKEND_ADDR,
        );

        const [embedding, reranker, backend] = await Promise.all([
          probeHttpEndpoint('Embedding (bge-m3)', embedUrl),
          probeHttpEndpoint('Reranker (bge-reranker-v2-m3)', rerankUrl),
          probeHttpEndpoint('Rust Gateway (edkvm-server)', backendUrl),
        ]);

        // Optionally fetch live Rust in-memory stats if Rust backend is online
        let rustAdminStats = null;
        if (backend.ok) {
          try {
            const adminBase = backendUrl.replace(/\/health$/, '');
            const headers = {};
            const firstApiKey = String(envState.values.EDKVM_API_KEYS || '')
              .split(',')
              .map((s) => s.trim())
              .find(Boolean);
            if (firstApiKey) {
              headers.Authorization = `Bearer ${firstApiKey}`;
            }
            const r = await fetch(`${adminBase}/v1/admin/stats`, {
              headers,
              signal: AbortSignal.timeout(2000),
            });
            if (r.ok) {
              rustAdminStats = await r.json();
            }
          } catch {
            // ignore optional live probe error
          }
        }

        return sendJson(res, 200, {
          checkedAtMs: Date.now(),
          embedding,
          reranker,
          backend,
          rustAdminStats,
        });
      }

      if (req.method === 'POST' && pathname === '/db/init') {
        const body = await readJsonBody(req);
        const target = resolveDbPath(body.dbPath, envState.values);
        const meta = initEmptyDatabase(target);
        return sendJson(res, 200, {
          created: true,
          meta,
          databases: discoverSqliteFiles(envState.values),
        });
      }

      if (req.method === 'POST' && pathname === '/db/create-demo') {
        const result = createDemoSandboxDatabase(envState.values);
        return sendJson(res, 200, {
          created: true,
          ...result,
          databases: discoverSqliteFiles(envState.values),
        });
      }

      return sendJson(res, 404, { error: `Unknown API route: ${req.method} ${pathname}` });
    } catch (err) {
      return sendJson(res, 500, {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  };
}
