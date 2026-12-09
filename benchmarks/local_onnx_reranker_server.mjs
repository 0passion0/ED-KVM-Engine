#!/usr/bin/env node
/**
 * Phase 6.5 Zero-Lexicon High-Speed Local Quantized ONNX Stage-2 Service
 * (`POST /rerank`, `POST /calibrate`, `GET /healthz`).
 *
 * Optimizations implemented:
 *   1. Forward Early-Exit Cascade (mDeBERTa-v3-base-xnli INT8 first):
 *      - Step 1: Run forward NLI `mDeBERTa(q_new -> q_cached)` ONLY.
 *      - Early-Exit Reject immediately if `P_contra_fwd > tau_contra_early` OR
 *        `P_entail_fwd < tau_entail_floor`, skipping reverse NLI AND skipping bge-reranker!
 *      - Step 2: Run reverse NLI `mDeBERTa(q_cached -> q_new)` ONLY on forward survivors.
 *   2. Single-Model vs. Cascaded Dual-Model Mode (`RERANKER_MODE`):
 *      - `ce_only` (DEFAULT): Loads ONLY `BAAI/bge-reranker-v2-m3` (`onnx-community/bge-reranker-v2-m3-ONNX`)
 *        with bidirectional equivalence scoring (`min(fwd, bwd)`).
 *      - `nli_only`: Loads ONLY `mDeBERTa-v3-base-xnli` INT8 (~0.9 GB RSS vs ~2.7 GB).
 *      - `cascade_dual`: Loads `mDeBERTa-v3-base-xnli` + `bge-reranker-v2-m3`,
 *        invoking `bge-reranker-v2-m3` on bidirectional NLI survivors in the uncertain band.
 *   3. Dynamic Padding + Tight Sequence Window + ORT CPU Thread Tuning:
 *      - `padding: pairs.length > 1` (zero static padding on single-pair calls!)
 *      - `max_length` defaults to `160` (clamped `[64, 192]`)
 *      - `intraOpNumThreads = 3`, `interOpNumThreads = 1`, `graphOptimizationLevel = 'all'`
 *      - In-process async semaphore (`ORT_MAX_CONCURRENCY = 1`) preventing CPU core thrashing.
 */

import http from 'node:http';
import os from 'node:os';
import {
  env,
  AutoTokenizer,
  AutoModelForSequenceClassification,
} from '@huggingface/transformers';

const PORT = Number(process.env.RERANKER_PORT ?? 18091);
const RERANKER_MODE = String(process.env.RERANKER_MODE ?? 'ce_only')
  .trim()
  .toLowerCase(); // 'ce_only' (default: bge-reranker-v2-m3) | 'nli_only' | 'cascade_dual'
const DEFAULT_NLI_MODEL_ID =
  process.env.RERANKER_NLI_MODEL_ID ??
  'onnx-community/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX';
const DEFAULT_CE_MODEL_ID =
  process.env.RERANKER_CE_MODEL_ID ?? 'onnx-community/bge-reranker-v2-m3-ONNX';
const DEFAULT_MAX_LENGTH = Math.max(
  64,
  Math.min(192, Number(process.env.RERANKER_MAX_LENGTH ?? 160))
);
const DEFAULT_EARLY_EXIT_CONTRA = Math.max(
  0.05,
  Math.min(0.95, Number(process.env.STAGE2_EARLY_EXIT_CONTRA ?? 0.35))
);
const DEFAULT_EARLY_EXIT_ENTAIL = Math.max(
  0.01,
  Math.min(0.9, Number(process.env.STAGE2_EARLY_EXIT_ENTAIL ?? 0.40))
);
const DEFAULT_PLAN_A_UNCERTAIN_HIGH = Math.max(
  0.2,
  Math.min(0.99, Number(process.env.STAGE2_PLAN_A_UNCERTAIN_HIGH ?? 0.85))
);
const DEFAULT_INTRA_THREADS = Math.min(
  4,
  Math.max(2, Math.floor((os.cpus()?.length || 4) / 2))
);
const ORT_INTRA_THREADS = Math.max(
  1,
  Math.min(8, Number(process.env.ORT_INTRA_THREADS ?? DEFAULT_INTRA_THREADS))
);
const ORT_MAX_CONCURRENCY = Math.max(
  1,
  Math.min(4, Number(process.env.ORT_MAX_CONCURRENCY ?? 1))
);
const RERANK_MEMO_CAPACITY = Math.max(
  1000,
  Number(process.env.RERANK_MEMO_CAPACITY ?? 20000)
);
const CACHE_DIR = process.env.EMBED_CACHE_DIR ?? './benchmarks/.hf_cache';

env.cacheDir = CACHE_DIR;

const MODEL_ALIASES = {
  'BAAI/bge-reranker-v2-m3': 'onnx-community/bge-reranker-v2-m3-ONNX',
  'bge-reranker-v2-m3': 'onnx-community/bge-reranker-v2-m3-ONNX',
  'BAAI/bge-reranker-base': 'Xenova/bge-reranker-base',
  'bge-reranker-base': 'Xenova/bge-reranker-base',
  'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli':
    'onnx-community/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX',
  'mdeberta-xnli':
    'onnx-community/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX',
  'minilm-xnli': 'onnx-community/multilingual-MiniLMv2-L6-mnli-xnli-ONNX',
};

function resolveModelId(raw, fallback) {
  const s = String(raw ?? '').trim();
  if (!s) return fallback;
  if (MODEL_ALIASES[s]) return MODEL_ALIASES[s];
  if (s.includes('/')) return s;
  return fallback;
}

// Lightweight FIFO async semaphore to prevent CPU core thrashing under concurrent requests.
class AsyncSemaphore {
  constructor(maxPermits) {
    this.maxPermits = maxPermits;
    this.inFlight = 0;
    this.queue = [];
  }
  async acquire() {
    if (this.inFlight < this.maxPermits) {
      this.inFlight += 1;
      return;
    }
    await new Promise((resolve) => this.queue.push(resolve));
    this.inFlight += 1;
  }
  release() {
    this.inFlight = Math.max(0, this.inFlight - 1);
    const next = this.queue.shift();
    if (next) next();
  }
  async run(fn) {
    await this.acquire();
    try {
      return await fn();
    } finally {
      this.release();
    }
  }
}

const ortSemaphore = new AsyncSemaphore(ORT_MAX_CONCURRENCY);

const loadedModels = new Map();
const pairMemo = new Map();
const stats = {
  requests: 0,
  candidates: 0,
  cache_hits: 0,
  early_exit_contra_fwd: 0,
  early_exit_low_entail_fwd: 0,
  reverse_pass: 0,
  stage3_ce_pass: 0,
};

function pairMemoGet(key) {
  const val = pairMemo.get(key);
  if (val !== undefined) {
    pairMemo.delete(key);
    pairMemo.set(key, val);
  }
  return val;
}

function pairMemoSet(key, val) {
  if (pairMemo.has(key)) {
    pairMemo.delete(key);
  } else if (pairMemo.size >= RERANK_MEMO_CAPACITY) {
    const oldest = pairMemo.keys().next().value;
    if (oldest !== undefined) pairMemo.delete(oldest);
  }
  pairMemo.set(key, val);
}

async function getModelEntry(modelId) {
  const id = resolveModelId(modelId, DEFAULT_NLI_MODEL_ID);
  if (loadedModels.has(id)) return loadedModels.get(id);

  console.log(
    `[ONNX-Stage2] Loading INT8 q8 ONNX model: ${id} (intraThreads=${ORT_INTRA_THREADS}, interThreads=1) ...`
  );
  const t0 = Date.now();
  const tokenizer = await AutoTokenizer.from_pretrained(id);
  const model = await AutoModelForSequenceClassification.from_pretrained(id, {
    dtype: 'q8',
    session_options: {
      intraOpNumThreads: ORT_INTRA_THREADS,
      interOpNumThreads: 1,
      graphOptimizationLevel: 'all',
    },
  });
  const id2label = model.config?.id2label ?? {};
  const numLabels = Object.keys(id2label).length || 1;
  const isNli =
    numLabels >= 3 ||
    Object.values(id2label).some((v) => String(v).toLowerCase().includes('entail'));

  let entailIdx = 0;
  let contraIdx = 2;
  for (const [k, v] of Object.entries(id2label)) {
    const lbl = String(v).toLowerCase();
    if (lbl.includes('entail')) entailIdx = Number(k);
    if (lbl.includes('contra')) contraIdx = Number(k);
  }

  const envBias = process.env.RERANKER_EQUIV_BIAS;
  const envTemp = process.env.RERANKER_TEMP;
  const bias = envBias !== undefined ? Number(envBias) : 0.0;
  const temp = envTemp !== undefined ? Number(envTemp) : 1.0;

  const entry = {
    id,
    tokenizer,
    model,
    numLabels,
    isNli,
    entailIdx,
    contraIdx,
    temp: Math.max(0.05, temp),
    bias,
  };
  loadedModels.set(id, entry);
  const rssMb = (process.memoryUsage().rss / (1024 * 1024)).toFixed(1);
  console.log(
    `[ONNX-Stage2] Loaded ${id} in ${((Date.now() - t0) / 1000).toFixed(2)}s ` +
      `(isNli=${isNli}, entail=${entailIdx}, contra=${contraIdx}, rss=${rssMb}MB)`
  );
  return entry;
}

// Pre-warm models according to RERANKER_MODE (`ce_only` | `nli_only` | `cascade_dual`).
const nliEntry =
  RERANKER_MODE === 'ce_only' ? null : await getModelEntry(DEFAULT_NLI_MODEL_ID);
const ceEntry =
  RERANKER_MODE === 'ce_only' || RERANKER_MODE === 'cascade_dual'
    ? await getModelEntry(DEFAULT_CE_MODEL_ID)
    : null;
if (!nliEntry && !ceEntry) {
  throw new Error(`Unsupported RERANKER_MODE: ${RERANKER_MODE}`);
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function softmax(logits) {
  const maxL = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - maxL));
  const sum = exps.reduce((a, b) => a + b, 0) || 1.0;
  return exps.map((x) => x / sum);
}

function probToLogOdds(p) {
  const clamped = Math.max(1e-6, Math.min(1.0 - 1e-6, p));
  return Math.log(clamped / (1.0 - clamped));
}

async function scoreBatchPairs(entry, pairs, maxLength, biasOverride, tempOverride) {
  if (pairs.length === 0) return [];
  const effMaxLen = Math.max(64, Math.min(192, Number(maxLength) || DEFAULT_MAX_LENGTH));
  const effBias =
    typeof biasOverride === 'number' && Number.isFinite(biasOverride)
      ? biasOverride
      : entry.bias;
  const effTemp =
    typeof tempOverride === 'number' && Number.isFinite(tempOverride) && tempOverride > 1e-4
      ? tempOverride
      : entry.temp;

  // 1. Bounded LRU pair memo lookup + identical-pair short-circuit (0 ONNX compute on hits).
  const out = new Array(pairs.length);
  const missingPairs = [];
  const missingIndices = [];
  const missingKeys = [];
  const keyPrefix = `${entry.id}|${effMaxLen}|${effBias.toFixed(4)}|${effTemp.toFixed(4)}|`;

  for (let i = 0; i < pairs.length; i++) {
    const a = String(pairs[i][0] ?? '').trim();
    const b = String(pairs[i][1] ?? '').trim();
    if (a.length > 0 && a === b) {
      stats.cache_hits += 1;
      out[i] = entry.isNli
        ? { prob: 1.0, rawEntail: 1.0, contra: 0.0, rawLogit: 8.0 }
        : { prob: 1.0, contra: 0.0, rawLogit: 8.0 };
      continue;
    }
    const memoKey = `${keyPrefix}${a}\u0000${b}`;
    const hit = pairMemoGet(memoKey);
    if (hit !== undefined) {
      stats.cache_hits += 1;
      out[i] = hit;
    } else {
      missingPairs.push([a || ' ', b || ' ']);
      missingIndices.push(i);
      missingKeys.push(memoKey);
    }
  }

  if (missingPairs.length === 0) {
    return out;
  }

  // 2. Dynamic shortest padding strictly over uncached pairs only.
  const usePadding = missingPairs.length > 1;
  const inputs =
    missingPairs.length === 1
      ? entry.tokenizer(missingPairs[0][0], {
          text_pair: missingPairs[0][1],
          padding: false,
          truncation: true,
          max_length: effMaxLen,
        })
      : entry.tokenizer(
          missingPairs.map((p) => p[0]),
          {
            text_pair: missingPairs.map((p) => p[1]),
            padding: usePadding,
            truncation: true,
            max_length: effMaxLen,
          }
        );

  const output = await ortSemaphore.run(() => entry.model(inputs));
  const data = output.logits.data;
  const dim = output.logits.dims[1] ?? 1;
  for (let i = 0; i < missingPairs.length; i++) {
    let scored;
    if (dim === 1) {
      const rawLogit = Number(data[i]);
      const p = sigmoid((rawLogit - effBias) / effTemp);
      scored = { prob: p, contra: 1.0 - p, rawLogit };
    } else if (entry.isNli) {
      const slice = [];
      for (let c = 0; c < dim; c++) slice.push(Number(data[i * dim + c]));
      const probs = softmax(slice);
      const pEntail = probs[entry.entailIdx] ?? 0.0;
      const pContra = probs[entry.contraIdx] ?? 0.0;
      const pNeutral = Math.max(0.0, 1.0 - pEntail - pContra);
      // Convert 3-class NLI distribution into binary semantic equivalence confidence:
      // discount interrogative neutral dilution (0.35x) while double-penalizing contradiction (2.0x).
      // Raw 3-class `rawEntail` and `contra` remain untouched for early-exit & swap invariants.
      const equivProb = pEntail / Math.max(1e-6, pEntail + 0.35 * pNeutral + 2.0 * pContra);
      const logOdds = probToLogOdds(equivProb);
      const calProb =
        effBias !== 0.0 || Math.abs(effTemp - 1.0) > 1e-4
          ? sigmoid((logOdds - effBias) / effTemp)
          : equivProb;
      scored = {
        prob: calProb,
        rawEntail: pEntail,
        contra: pContra,
        rawLogit: logOdds,
      };
    } else {
      const slice = [];
      for (let c = 0; c < dim; c++) slice.push(Number(data[i * dim + c]));
      const probs = softmax(slice);
      const p = probs[dim - 1] ?? 0.0;
      scored = { prob: p, contra: 1.0 - p, rawLogit: slice[dim - 1] ?? 0.0 };
    }
    pairMemoSet(missingKeys[i], scored);
    out[missingIndices[i]] = scored;
  }
  return out;
}

// Startup warm-up (1 forward pair) so first live request never pays ORT JIT graph compile penalty.
if (nliEntry) {
  await scoreBatchPairs(nliEntry, [['warmup query alpha', 'warmup query beta']], DEFAULT_MAX_LENGTH);
}
if (ceEntry) {
  await scoreBatchPairs(ceEntry, [['warmup query alpha', 'warmup query beta']], DEFAULT_MAX_LENGTH);
}
const primaryEntry = ceEntry ?? nliEntry;
console.log(
  `[ONNX-Stage2] Ready! mode=${RERANKER_MODE}, max_length=${DEFAULT_MAX_LENGTH}, ` +
    `intraThreads=${ORT_INTRA_THREADS}, maxConcurrency=${ORT_MAX_CONCURRENCY}, ` +
    `rss=${(process.memoryUsage().rss / (1024 * 1024)).toFixed(1)}MB`
);

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && req.url === '/healthz') {
    const mem = process.memoryUsage();
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        ok: true,
        mode: RERANKER_MODE,
        model: primaryEntry.id,
        nli_model: nliEntry ? nliEntry.id : null,
        ce_model: ceEntry ? ceEntry.id : null,
        score_type:
          nliEntry && ceEntry
            ? 'cascade_nli_plus_ce'
            : ceEntry
              ? 'ce_only_bge_reranker'
              : 'nli_only_cascade',
        platt_bias: primaryEntry.bias,
        platt_temp: primaryEntry.temp,
        max_length: DEFAULT_MAX_LENGTH,
        intra_threads: ORT_INTRA_THREADS,
        max_concurrency: ORT_MAX_CONCURRENCY,
        early_exit_contra: DEFAULT_EARLY_EXIT_CONTRA,
        early_exit_entail: DEFAULT_EARLY_EXIT_ENTAIL,
        rss_mb: Number((mem.rss / (1024 * 1024)).toFixed(1)),
        heap_used_mb: Number((mem.heapUsed / (1024 * 1024)).toFixed(1)),
        memo_size: pairMemo.size,
        stats,
      })
    );
    return;
  }

  if (req.method === 'POST' && req.url === '/reset_stats') {
    stats.requests = 0;
    stats.candidates = 0;
    stats.cache_hits = 0;
    stats.early_exit_contra_fwd = 0;
    stats.early_exit_low_entail_fwd = 0;
    stats.reverse_pass = 0;
    stats.stage3_ce_pass = 0;
    pairMemo.clear();
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true }));
    return;
  }

  if (req.method === 'POST' && req.url === '/calibrate') {
    let body = '';
    for await (const chunk of req) body += chunk;
    try {
      const parsed = JSON.parse(body || '{}');
      const target =
        parsed.target === 'nli' && nliEntry ? nliEntry : ceEntry ?? nliEntry;
      if (typeof parsed.platt_bias === 'number' && Number.isFinite(parsed.platt_bias)) {
        target.bias = parsed.platt_bias;
      }
      if (
        typeof parsed.platt_temp === 'number' &&
        Number.isFinite(parsed.platt_temp) &&
        parsed.platt_temp > 1e-4
      ) {
        target.temp = parsed.platt_temp;
      }
      console.log(
        `[ONNX-Stage2] Updated Platt calibration for ${target.id}: bias=${target.bias.toFixed(4)}, temp=${target.temp.toFixed(4)}`
      );
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          ok: true,
          mode: RERANKER_MODE,
          model: target.id,
          platt_bias: target.bias,
          platt_temp: target.temp,
        })
      );
    } catch (err) {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: String(err) } }));
    }
    return;
  }

  if (req.method === 'POST' && (req.url === '/rerank' || req.url === '/v1/rerank')) {
    let body = '';
    for await (const chunk of req) body += chunk;
    try {
      const parsed = JSON.parse(body || '{}');
      const query = String(parsed.query ?? '').trim();
      const candidates = Array.isArray(parsed.candidates)
        ? parsed.candidates.map((x) => String(x ?? '').trim())
        : Array.isArray(parsed.texts)
          ? parsed.texts.map((x) => String(x ?? '').trim())
          : [];
      const diffQueries = Array.isArray(parsed.diff_queries)
        ? parsed.diff_queries.map((x) => String(x ?? '').trim())
        : null;
      const diffCandidates = Array.isArray(parsed.diff_candidates)
        ? parsed.diff_candidates.map((x) => String(x ?? '').trim())
        : null;

      const bidirectional =
        parsed.bidirectional !== undefined ? Boolean(parsed.bidirectional) : true;
      const maxLength = Math.max(
        64,
        Math.min(192, Number(parsed.max_length ?? DEFAULT_MAX_LENGTH))
      );
      const tauContraEarly =
        typeof parsed.early_exit_contra === 'number' &&
        Number.isFinite(parsed.early_exit_contra)
          ? parsed.early_exit_contra
          : DEFAULT_EARLY_EXIT_CONTRA;
      const tauEntailFloor =
        typeof parsed.early_exit_entail === 'number' &&
        Number.isFinite(parsed.early_exit_entail)
          ? parsed.early_exit_entail
          : DEFAULT_EARLY_EXIT_ENTAIL;
      const uncertainHigh =
        typeof parsed.plan_a_uncertain_high === 'number' &&
        Number.isFinite(parsed.plan_a_uncertain_high)
          ? parsed.plan_a_uncertain_high
          : DEFAULT_PLAN_A_UNCERTAIN_HIGH;
      const biasOverride = parsed.platt_bias;
      const tempOverride = parsed.platt_temp;

      const tStart = performance.now();
      stats.requests += 1;
      stats.candidates += candidates.length;

      const qTexts = [];
      const cTexts = [];
      const fwdPairs = [];
      for (let i = 0; i < candidates.length; i++) {
        const qText = diffQueries && diffQueries[i] ? diffQueries[i] : query;
        const cText = diffCandidates && diffCandidates[i] ? diffCandidates[i] : candidates[i];
        qTexts.push(qText);
        cTexts.push(cText);
        fwdPairs.push([qText, cText]);
      }

      if (!nliEntry && ceEntry) {
        // === CE-Only Mode (`BAAI/bge-reranker-v2-m3` direct bidirectional Cross-Encoder) ===
        const fwdScored = await scoreBatchPairs(
          ceEntry,
          fwdPairs,
          maxLength,
          biasOverride,
          tempOverride
        );
        stats.stage3_ce_pass += fwdPairs.length;

        const results = new Array(candidates.length);
        const revIndices = [];
        const revPairs = [];

        for (let i = 0; i < candidates.length; i++) {
          const fwd = fwdScored[i];
          if (bidirectional && fwd.prob < tauEntailFloor) {
            stats.early_exit_low_entail_fwd += 1;
            results[i] = {
              index: i,
              score: Number(fwd.prob.toFixed(6)),
              raw_logit: Number(fwd.rawLogit.toFixed(6)),
              forward_logit: Number(fwd.rawLogit.toFixed(6)),
              backward_logit: Number(fwd.rawLogit.toFixed(6)),
              forward_entailment: Number(fwd.prob.toFixed(6)),
              backward_entailment: Number(fwd.prob.toFixed(6)),
              max_contradiction: Number((1.0 - fwd.prob).toFixed(6)),
              nli_entail_min: null,
              nli_contra_max: null,
              is_symmetric_relevance: false,
              early_exit: 'low_entail_fwd',
              reverse_ran: false,
              stage3_ce_ran: true,
            };
          } else if (bidirectional) {
            revIndices.push(i);
            revPairs.push([cTexts[i], qTexts[i]]);
          } else {
            results[i] = {
              index: i,
              score: Number(fwd.prob.toFixed(6)),
              raw_logit: Number(fwd.rawLogit.toFixed(6)),
              forward_logit: Number(fwd.rawLogit.toFixed(6)),
              backward_logit: Number(fwd.rawLogit.toFixed(6)),
              forward_entailment: Number(fwd.prob.toFixed(6)),
              backward_entailment: Number(fwd.prob.toFixed(6)),
              max_contradiction: Number((1.0 - fwd.prob).toFixed(6)),
              nli_entail_min: null,
              nli_contra_max: null,
              is_symmetric_relevance: true,
              early_exit: null,
              reverse_ran: false,
              stage3_ce_ran: true,
            };
          }
        }

        if (revPairs.length > 0) {
          stats.reverse_pass += revPairs.length;
          stats.stage3_ce_pass += revPairs.length;
          const bwdScored = await scoreBatchPairs(
            ceEntry,
            revPairs,
            maxLength,
            biasOverride,
            tempOverride
          );
          for (let k = 0; k < revIndices.length; k++) {
            const idx = revIndices[k];
            const fwd = fwdScored[idx];
            const bwd = bwdScored[k];
            const biScore = Math.min(fwd.prob, bwd.prob);
            const minLogit = Math.min(fwd.rawLogit, bwd.rawLogit);
            results[idx] = {
              index: idx,
              score: Number(biScore.toFixed(6)),
              raw_logit: Number(minLogit.toFixed(6)),
              forward_logit: Number(fwd.rawLogit.toFixed(6)),
              backward_logit: Number(bwd.rawLogit.toFixed(6)),
              forward_entailment: Number(fwd.prob.toFixed(6)),
              backward_entailment: Number(bwd.prob.toFixed(6)),
              max_contradiction: Number((1.0 - biScore).toFixed(6)),
              nli_entail_min: null,
              nli_contra_max: null,
              is_symmetric_relevance: true,
              early_exit: null,
              reverse_ran: true,
              stage3_ce_ran: true,
            };
          }
        }

        const latencyMs = Number((performance.now() - tStart).toFixed(2));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            mode: RERANKER_MODE,
            model: ceEntry.id,
            nli_model: null,
            score_type: 'ce_only_bge_reranker',
            platt_bias:
              typeof biasOverride === 'number' ? biasOverride : ceEntry.bias,
            platt_temp:
              typeof tempOverride === 'number' ? tempOverride : ceEntry.temp,
            latency_ms: latencyMs,
            results,
          })
        );
        return;
      }

      // === STEP 1: Forward NLI ONLY (`mDeBERTa(q_new -> q_cached)`) ===
      const nliBias = !ceEntry ? biasOverride : 0.0;
      const nliTemp = !ceEntry ? tempOverride : 1.0;
      const fwdScored = await scoreBatchPairs(nliEntry, fwdPairs, maxLength, nliBias, nliTemp);

      const results = new Array(candidates.length);
      const revIndices = [];
      const revPairs = [];

      for (let i = 0; i < candidates.length; i++) {
        const fwd = fwdScored[i];
        const pContraFwd = fwd.contra;
        const pEntailFwd = fwd.rawEntail ?? fwd.prob;

        // Forward Early-Exit Circuit Breaker!
        if (pContraFwd > tauContraEarly) {
          stats.early_exit_contra_fwd += 1;
          results[i] = {
            index: i,
            score: Number(fwd.prob.toFixed(6)),
            raw_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_logit: Number(fwd.rawLogit.toFixed(6)),
            backward_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_entailment: Number(fwd.prob.toFixed(6)),
            backward_entailment: Number(fwd.prob.toFixed(6)),
            max_contradiction: Number(pContraFwd.toFixed(6)),
            nli_entail_min: Number(pEntailFwd.toFixed(6)),
            nli_contra_max: Number(pContraFwd.toFixed(6)),
            is_symmetric_relevance: false,
            early_exit: 'contra_fwd',
            reverse_ran: false,
            stage3_ce_ran: false,
          };
          continue;
        }
        if (pEntailFwd < tauEntailFloor) {
          stats.early_exit_low_entail_fwd += 1;
          results[i] = {
            index: i,
            score: Number(fwd.prob.toFixed(6)),
            raw_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_logit: Number(fwd.rawLogit.toFixed(6)),
            backward_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_entailment: Number(fwd.prob.toFixed(6)),
            backward_entailment: Number(fwd.prob.toFixed(6)),
            max_contradiction: Number(pContraFwd.toFixed(6)),
            nli_entail_min: Number(pEntailFwd.toFixed(6)),
            nli_contra_max: Number(pContraFwd.toFixed(6)),
            is_symmetric_relevance: false,
            early_exit: 'low_entail_fwd',
            reverse_ran: false,
            stage3_ce_ran: false,
          };
          continue;
        }

        if (bidirectional) {
          revIndices.push(i);
          revPairs.push([cTexts[i], qTexts[i]]);
        } else {
          results[i] = {
            index: i,
            score: Number(fwd.prob.toFixed(6)),
            raw_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_logit: Number(fwd.rawLogit.toFixed(6)),
            backward_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_entailment: Number(fwd.prob.toFixed(6)),
            backward_entailment: Number(fwd.prob.toFixed(6)),
            max_contradiction: Number(pContraFwd.toFixed(6)),
            nli_entail_min: Number(pEntailFwd.toFixed(6)),
            nli_contra_max: Number(pContraFwd.toFixed(6)),
            is_symmetric_relevance: false,
            early_exit: null,
            reverse_ran: false,
            stage3_ce_ran: false,
          };
        }
      }

      // === STEP 2: Reverse NLI (`mDeBERTa(q_cached -> q_new)`) ONLY on forward survivors ===
      const stage3CeIndices = [];
      const stage3CePairs = [];
      if (revPairs.length > 0) {
        stats.reverse_pass += revPairs.length;
        const bwdScored = await scoreBatchPairs(nliEntry, revPairs, maxLength, nliBias, nliTemp);
        for (let k = 0; k < revIndices.length; k++) {
          const idx = revIndices[k];
          const fwd = fwdScored[idx];
          const bwd = bwdScored[k];
          const nliEntailMin = Math.min(fwd.rawEntail ?? fwd.prob, bwd.rawEntail ?? bwd.prob);
          const nliContraMax = Math.max(fwd.contra, bwd.contra);
          const biScore = Math.min(fwd.prob, bwd.prob);
          const minLogit = Math.min(fwd.rawLogit, bwd.rawLogit);

          results[idx] = {
            index: idx,
            score: Number(biScore.toFixed(6)),
            raw_logit: Number(minLogit.toFixed(6)),
            forward_logit: Number(fwd.rawLogit.toFixed(6)),
            backward_logit: Number(bwd.rawLogit.toFixed(6)),
            forward_entailment: Number(fwd.prob.toFixed(6)),
            backward_entailment: Number(bwd.prob.toFixed(6)),
            max_contradiction: Number(nliContraMax.toFixed(6)),
            nli_entail_min: Number(nliEntailMin.toFixed(6)),
            nli_contra_max: Number(nliContraMax.toFixed(6)),
            is_symmetric_relevance: false,
            early_exit: null,
            reverse_ran: true,
            stage3_ce_ran: false,
          };

          // === STEP 3 (Plan A `cascade_dual` ONLY): invoke 568M bge-reranker-v2-m3 ONLY
          //     when bidirectional NLI passes without contradiction AND lies in uncertain band!
          if (
            ceEntry &&
            nliContraMax < tauContraEarly &&
            nliEntailMin >= tauEntailFloor &&
            nliEntailMin < uncertainHigh
          ) {
            stage3CeIndices.push(idx);
            stage3CePairs.push([qTexts[idx], cTexts[idx]]);
          }
        }
      }

      if (ceEntry && stage3CePairs.length > 0) {
        stats.stage3_ce_pass += stage3CePairs.length;
        const ceScored = await scoreBatchPairs(
          ceEntry,
          stage3CePairs,
          maxLength,
          biasOverride,
          tempOverride
        );
        for (let k = 0; k < stage3CeIndices.length; k++) {
          const idx = stage3CeIndices[k];
          const ce = ceScored[k];
          const item = results[idx];
          // Blend secondary relevance CE probability with bidirectional NLI entailment
          // (keeping exact NLI contradiction & entailment intact for hard veto & swap protection).
          const blended = 0.55 * ce.prob + 0.45 * item.nli_entail_min;
          item.score = Number(blended.toFixed(6));
          item.forward_entailment = Number(blended.toFixed(6));
          item.backward_entailment = Number(blended.toFixed(6));
          item.raw_logit = Number(probToLogOdds(blended).toFixed(6));
          item.stage3_ce_ran = true;
        }
      }

      const latencyMs = Number((performance.now() - tStart).toFixed(2));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          mode: RERANKER_MODE,
          model: primaryEntry.id,
          nli_model: nliEntry ? nliEntry.id : null,
          score_type: ceEntry ? 'cascade_nli_plus_ce' : 'nli_only_cascade',
          platt_bias:
            typeof biasOverride === 'number'
              ? biasOverride
              : primaryEntry.bias,
          platt_temp:
            typeof tempOverride === 'number'
              ? tempOverride
              : primaryEntry.temp,
          latency_ms: latencyMs,
          results,
        })
      );
    } catch (err) {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: String(err) } }));
    }
    return;
  }

  res.writeHead(404, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify({ error: { message: 'not found' } }));
});

server.keepAliveTimeout = 65_000;
server.headersTimeout = 66_000;
server.on('connection', (socket) => {
  socket.setNoDelay(true);
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(
    `[ONNX-Stage2] Listening on http://127.0.0.1:${PORT}/rerank ` +
      `(mode=${RERANKER_MODE}, nli=${nliEntry ? nliEntry.id : 'disabled'}, ce=${ceEntry ? ceEntry.id : 'disabled'})`
  );
});
