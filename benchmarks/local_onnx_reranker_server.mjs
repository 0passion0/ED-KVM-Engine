#!/usr/bin/env node
/**
 * Local Quantized ONNX Cross-Encoder Reranker Microservice (`POST /rerank`, `POST /calibrate`)
 *
 * Phase 4 Production Multilingual Default:
 *   - `onnx-community/bge-reranker-v2-m3-ONNX` (INT8 `q8` quantized ONNX, `max_length=256`)
 *   - Supports model aliases (`BAAI/bge-reranker-v2-m3` -> `onnx-community/bge-reranker-v2-m3-ONNX`,
 *     `BAAI/bge-reranker-base` -> `Xenova/bge-reranker-base`).
 *   - NEVER applies hardcoded English `bias=6.0, temp=1.5` to multilingual `bge-reranker-v2-m3`:
 *     defaults to raw sigmoid `(bias=0.0, temp=1.0)` and accepts dev-fitted Platt parameters via
 *     `POST /calibrate` or per-request `platt_bias` / `platt_temp`, returning raw logits alongside
 *     calibrated probabilities for transparent Platt fitting on Chinese `dev`.
 */

import http from 'node:http';
import {
  env,
  AutoTokenizer,
  AutoModelForSequenceClassification,
} from '@huggingface/transformers';

const PORT = Number(process.env.RERANKER_PORT ?? 18091);
const DEFAULT_MODEL_ID =
  process.env.RERANKER_MODEL_ID ?? 'onnx-community/bge-reranker-v2-m3-ONNX';
const DEFAULT_MAX_LENGTH = Math.max(
  64,
  Math.min(512, Number(process.env.RERANKER_MAX_LENGTH ?? 256))
);
const CACHE_DIR = process.env.EMBED_CACHE_DIR ?? './benchmarks/.hf_cache';

env.cacheDir = CACHE_DIR;

const MODEL_ALIASES = {
  'BAAI/bge-reranker-v2-m3': 'onnx-community/bge-reranker-v2-m3-ONNX',
  'bge-reranker-v2-m3': 'onnx-community/bge-reranker-v2-m3-ONNX',
  'BAAI/bge-reranker-base': 'Xenova/bge-reranker-base',
  'bge-reranker-base': 'Xenova/bge-reranker-base',
};

function resolveModelId(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return resolveModelId(DEFAULT_MODEL_ID);
  if (MODEL_ALIASES[s]) return MODEL_ALIASES[s];
  if (s.includes('/')) return s;
  return resolveModelId(DEFAULT_MODEL_ID);
}

const loadedModels = new Map();

async function getModelEntry(modelId) {
  const id = resolveModelId(modelId);
  if (loadedModels.has(id)) return loadedModels.get(id);

  console.log(`[ONNX-Reranker] Loading quantized INT8 ONNX Cross-Encoder: ${id} ...`);
  const t0 = Date.now();
  const tokenizer = await AutoTokenizer.from_pretrained(id);
  const model = await AutoModelForSequenceClassification.from_pretrained(id, {
    dtype: 'q8',
    session_options: {
      intraOpNumThreads: Number(process.env.ORT_INTRA_THREADS ?? 4),
      interOpNumThreads: 1,
      graphOptimizationLevel: 'all',
    },
  });
  const id2label = model.config?.id2label ?? {};
  const numLabels = Object.keys(id2label).length || 1;
  const isNli =
    numLabels >= 3 ||
    Object.values(id2label).some((v) => String(v).toLowerCase().includes('entail'));

  let entailIdx = 1;
  let contraIdx = 0;
  for (const [k, v] of Object.entries(id2label)) {
    const lbl = String(v).toLowerCase();
    if (lbl.includes('entail')) entailIdx = Number(k);
    if (lbl.includes('contra')) contraIdx = Number(k);
  }

  // Phase 4: Zero hardcoded English bias/temp on multilingual bge-reranker-v2-m3!
  // Only legacy English `bge-reranker-base` keeps env defaults if explicitly set;
  // M3 defaults strictly to neutral `(bias=0.0, temp=1.0)` until dev-calibrated.
  const isLegacyEnBase = id.toLowerCase().includes('bge-reranker-base');
  const envBias = process.env.RERANKER_EQUIV_BIAS;
  const envTemp = process.env.RERANKER_TEMP;
  const bias =
    envBias !== undefined
      ? Number(envBias)
      : isLegacyEnBase
        ? 6.0
        : 0.0;
  const temp =
    envTemp !== undefined
      ? Number(envTemp)
      : isLegacyEnBase
        ? 1.5
        : 1.0;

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
  console.log(
    `[ONNX-Reranker] Loaded ${id} in ${((Date.now() - t0) / 1000).toFixed(2)}s ` +
      `(isNli=${isNli}, numLabels=${numLabels}, bias=${entry.bias}, temp=${entry.temp})`
  );
  return entry;
}

// Pre-warm default model at startup
const defaultEntry = await getModelEntry(DEFAULT_MODEL_ID);

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function softmax(logits, temp = 1.0) {
  const scaled = logits.map((x) => x / temp);
  const maxL = Math.max(...scaled);
  const exps = scaled.map((x) => Math.exp(x - maxL));
  const sum = exps.reduce((a, b) => a + b, 0) || 1.0;
  return exps.map((x) => x / sum);
}

async function scoreBatchPairs(entry, pairs, maxLength, biasOverride, tempOverride) {
  if (pairs.length === 0) return [];
  const textsA = pairs.map((p) => p[0] || ' ');
  const textsB = pairs.map((p) => p[1] || ' ');
  const effMaxLen = Math.max(64, Math.min(512, Number(maxLength) || DEFAULT_MAX_LENGTH));
  const effBias =
    typeof biasOverride === 'number' && Number.isFinite(biasOverride)
      ? biasOverride
      : entry.bias;
  const effTemp =
    typeof tempOverride === 'number' && Number.isFinite(tempOverride) && tempOverride > 1e-4
      ? tempOverride
      : entry.temp;

  const inputs = entry.tokenizer(textsA, {
    text_pair: textsB,
    padding: true,
    truncation: true,
    max_length: effMaxLen,
  });
  const output = await entry.model(inputs);
  const data = output.logits.data;
  const dim = output.logits.dims[1] ?? 1;
  const out = [];
  for (let i = 0; i < pairs.length; i++) {
    if (dim === 1) {
      const rawLogit = Number(data[i]);
      const p = sigmoid((rawLogit - effBias) / effTemp);
      out.push({ prob: p, contra: 1.0 - p, rawLogit });
    } else if (entry.isNli) {
      const slice = [];
      for (let c = 0; c < dim; c++) slice.push(Number(data[i * dim + c]));
      const probs = softmax(slice, effTemp);
      out.push({
        prob: probs[entry.entailIdx] ?? 0.0,
        contra: probs[entry.contraIdx] ?? 0.0,
        rawLogit: slice[entry.entailIdx] ?? 0.0,
      });
    } else {
      const slice = [];
      for (let c = 0; c < dim; c++) slice.push(Number(data[i * dim + c]));
      const probs = softmax(slice, effTemp);
      const p = probs[dim - 1] ?? 0.0;
      out.push({ prob: p, contra: 1.0 - p, rawLogit: slice[dim - 1] ?? 0.0 });
    }
  }
  return out;
}

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && req.url === '/healthz') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        ok: true,
        model: defaultEntry.id,
        score_type: defaultEntry.isNli ? 'nli_entailment' : 'symmetric_relevance',
        platt_bias: defaultEntry.bias,
        platt_temp: defaultEntry.temp,
        max_length: DEFAULT_MAX_LENGTH,
      })
    );
    return;
  }

  if (req.method === 'POST' && req.url === '/calibrate') {
    let body = '';
    for await (const chunk of req) body += chunk;
    try {
      const parsed = JSON.parse(body || '{}');
      const entry = await getModelEntry(parsed.model ?? DEFAULT_MODEL_ID);
      if (typeof parsed.platt_bias === 'number' && Number.isFinite(parsed.platt_bias)) {
        entry.bias = parsed.platt_bias;
      }
      if (
        typeof parsed.platt_temp === 'number' &&
        Number.isFinite(parsed.platt_temp) &&
        parsed.platt_temp > 1e-4
      ) {
        entry.temp = parsed.platt_temp;
      }
      console.log(
        `[ONNX-Reranker] Updated Platt calibration for ${entry.id}: bias=${entry.bias.toFixed(4)}, temp=${entry.temp.toFixed(4)}`
      );
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          ok: true,
          model: entry.id,
          platt_bias: entry.bias,
          platt_temp: entry.temp,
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
      const entry = await getModelEntry(parsed.model ?? DEFAULT_MODEL_ID);
      const query = String(parsed.query ?? '').trim();
      const candidates = Array.isArray(parsed.candidates)
        ? parsed.candidates.map((x) => String(x ?? '').trim())
        : Array.isArray(parsed.texts)
          ? parsed.texts.map((x) => String(x ?? '').trim())
          : [];
      // Enable bidirectional `min(f(q,c), f(c,q))` verification when requested (batched in a single
      // batch-2 ONNX pass) so asymmetric subset/constraint traps (`花呗还款` vs `花呗逾期三天还款`)
      // never slip through with a one-sided high retrieval logit.
      const bidirectional =
        parsed.bidirectional !== undefined
          ? Boolean(parsed.bidirectional)
          : entry.isNli || entry.id.toLowerCase().includes('v2-m3');
      const maxLength = parsed.max_length ?? DEFAULT_MAX_LENGTH;
      const biasOverride = parsed.platt_bias;
      const tempOverride = parsed.platt_temp;

      const tStart = performance.now();
      const pairs = [];
      for (const cand of candidates) {
        pairs.push([query, cand]);
        if (bidirectional) pairs.push([cand, query]);
      }
      const scored = await scoreBatchPairs(
        entry,
        pairs,
        maxLength,
        biasOverride,
        tempOverride
      );
      const results = [];
      for (let i = 0; i < candidates.length; i++) {
        if (bidirectional) {
          const fwd = scored[i * 2];
          const bwd = scored[i * 2 + 1];
          const biScore = Math.min(fwd.prob, bwd.prob);
          const maxCon = Math.max(fwd.contra, bwd.contra);
          const minLogit = Math.min(fwd.rawLogit, bwd.rawLogit);
          results.push({
            index: i,
            score: Number(biScore.toFixed(6)),
            raw_logit: Number(minLogit.toFixed(6)),
            forward_logit: Number(fwd.rawLogit.toFixed(6)),
            backward_logit: Number(bwd.rawLogit.toFixed(6)),
            forward_entailment: Number(fwd.prob.toFixed(6)),
            backward_entailment: Number(bwd.prob.toFixed(6)),
            max_contradiction: Number(maxCon.toFixed(6)),
            is_symmetric_relevance: !entry.isNli,
          });
        } else {
          const fwd = scored[i];
          results.push({
            index: i,
            score: Number(fwd.prob.toFixed(6)),
            raw_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_logit: Number(fwd.rawLogit.toFixed(6)),
            backward_logit: Number(fwd.rawLogit.toFixed(6)),
            forward_entailment: Number(fwd.prob.toFixed(6)),
            backward_entailment: Number(fwd.prob.toFixed(6)),
            max_contradiction: Number(fwd.contra.toFixed(6)),
            is_symmetric_relevance: !entry.isNli,
          });
        }
      }

      const latencyMs = Number((performance.now() - tStart).toFixed(2));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          model: entry.id,
          score_type: entry.isNli ? 'nli_entailment' : 'symmetric_relevance',
          platt_bias: typeof biasOverride === 'number' ? biasOverride : entry.bias,
          platt_temp: typeof tempOverride === 'number' ? tempOverride : entry.temp,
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

server.listen(PORT, '127.0.0.1', () => {
  console.log(
    `[ONNX-Reranker] Listening on http://127.0.0.1:${PORT}/rerank (default=${defaultEntry.id}, bias=${defaultEntry.bias}, temp=${defaultEntry.temp})`
  );
});
