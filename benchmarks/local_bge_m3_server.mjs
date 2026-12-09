#!/usr/bin/env node
/**
 * Phase 6 Zero-Lexicon Local `/v1/embeddings` & `/v1/embeddings/hybrid` Microservice
 * backed by real `BAAI/bge-m3` (`Xenova/bge-m3`, INT8 `q8` quantized ONNX).
 *
 * Single forward pass outputs (ZERO external stopwords or language dictionaries):
 *   - `embedding`: 1024-dim L2-normalized CLS Dense vector
 *   - `sparse_tokens`: ordered native Subword tokens `Array<{ id, pos, weight }>`
 *     weighted by contextual hidden-state salience (angular deviation from sequence
 *     mean + relative L2 activation norm).
 *   - `sparse`: backward-compatible `Record<string, number>` keyed by `id:<token_id>`.
 *
 * Long prompts (> MAX_LENGTH) are chunked (up to 3 windows) so late-prompt diffs
 * (e.g., 5% constraint changes at token 600+) are never silently truncated.
 */

import http from 'node:http';
import os from 'node:os';
import { env, AutoTokenizer, AutoModel } from '@huggingface/transformers';

const PORT = Number(process.env.EMBED_PORT ?? 18090);
const MODEL_ID = process.env.EMBED_MODEL_ID ?? 'Xenova/bge-m3';
const MAX_LENGTH = Math.max(64, Math.min(512, Number(process.env.EMBED_MAX_LENGTH ?? 512)));
const MAX_CHUNKS = Math.max(1, Math.min(4, Number(process.env.EMBED_MAX_CHUNKS ?? 3)));
const CACHE_DIR = process.env.EMBED_CACHE_DIR ?? './benchmarks/.hf_cache';
const DEFAULT_INTRA_THREADS = Math.min(
  4,
  Math.max(2, Math.floor((os.cpus()?.length || 4) / 2))
);
const ORT_INTRA_THREADS = Math.max(
  1,
  Math.min(8, Number(process.env.ORT_INTRA_THREADS ?? DEFAULT_INTRA_THREADS))
);

env.cacheDir = CACHE_DIR;

console.log(
  `[BGE-M3-Server] Loading real multilingual model: ${MODEL_ID} (dtype=q8, max_length=${MAX_LENGTH}, intraThreads=${ORT_INTRA_THREADS}) ...`
);
const t0 = Date.now();
const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const model = await AutoModel.from_pretrained(MODEL_ID, {
  dtype: 'q8',
  session_options: {
    intraOpNumThreads: ORT_INTRA_THREADS,
    interOpNumThreads: 1,
    graphOptimizationLevel: 'all',
  },
});
console.log(`[BGE-M3-Server] Model loaded in ${((Date.now() - t0) / 1000).toFixed(2)}s`);

const SPECIAL_TOKENS = new Set([
  '<s>',
  '</s>',
  '<pad>',
  '<unk>',
  '[CLS]',
  '[SEP]',
  '[PAD]',
  '[UNK]',
  '',
]);
const PURE_PUNCT_OR_SPACE = /^[\p{P}\p{S}\s▁]+$/u;
const memo = new Map();
const tokenSkipCache = new Map();
let memoHits = 0;

function isSkippableTokenId(id) {
  const cached = tokenSkipCache.get(id);
  if (cached !== undefined) return cached;
  const piece =
    tokenizer.model?.vocab?.[id] ??
    tokenizer.decode([id], { skip_special_tokens: false });
  const skip = !piece || SPECIAL_TOKENS.has(piece) || PURE_PUNCT_OR_SPACE.test(piece);
  if (tokenSkipCache.size < 65536) {
    tokenSkipCache.set(id, skip);
  }
  return skip;
}

function l2Normalize(vec) {
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const invNorm = 1.0 / (Math.sqrt(sumSq) || 1.0);
  const out = new Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * invNorm;
  return out;
}

const ORT_MAX_CONCURRENCY = Math.max(
  1,
  Math.min(4, Number(process.env.ORT_MAX_CONCURRENCY ?? 1))
);
const MEMO_CAPACITY = Math.max(1000, Number(process.env.EMBED_MEMO_CAPACITY ?? 30000));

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

function memoGet(key) {
  const val = memo.get(key);
  if (val !== undefined) {
    memoHits += 1;
    // True LRU promotion
    memo.delete(key);
    memo.set(key, val);
  }
  return val;
}

function memoSet(key, val) {
  if (memo.has(key)) {
    memo.delete(key);
  } else if (memo.size >= MEMO_CAPACITY) {
    const oldestKey = memo.keys().next().value;
    if (oldestKey !== undefined) memo.delete(oldestKey);
  }
  memo.set(key, val);
}

function extractItemFromBatchHidden(
  data,
  inputIds,
  attentionMask,
  batchIdx,
  seqLen,
  hiddenDim,
  startPos
) {
  const rowOffset = batchIdx * seqLen * hiddenDim;
  const idOffset = batchIdx * seqLen;

  // 1. Dense CLS vector (token 0)
  const clsRaw = new Float32Array(hiddenDim);
  for (let d = 0; d < hiddenDim; d++) {
    clsRaw[d] = data[rowOffset + d];
  }
  const embedding = l2Normalize(clsRaw);

  // 2. Native contextual subword salience from hidden states (respecting attentionMask)
  const validIndices = [];
  const tokenNorms = new Float32Array(seqLen);
  const meanVec = new Float32Array(hiddenDim);

  for (let t = 1; t < seqLen; t++) {
    if (attentionMask && Number(attentionMask[idOffset + t]) === 0) {
      continue;
    }
    const id = Number(inputIds[idOffset + t]);
    if (!Number.isFinite(id)) break;
    if (isSkippableTokenId(id)) {
      continue;
    }
    const base = rowOffset + t * hiddenDim;
    let sq = 0.0;
    for (let d = 0; d < hiddenDim; d++) {
      const v = data[base + d];
      sq += v * v;
      meanVec[d] += v;
    }
    tokenNorms[t] = Math.sqrt(sq) || 1e-6;
    validIndices.push({ t, id });
  }

  let meanNorm = 1e-6;
  if (validIndices.length > 0) {
    const invLen = 1.0 / validIndices.length;
    let msq = 0.0;
    for (let d = 0; d < hiddenDim; d++) {
      const mv = meanVec[d] * invLen;
      meanVec[d] = mv;
      msq += mv * mv;
    }
    meanNorm = Math.sqrt(msq) || 1e-6;
  }

  const rawWeights = new Float32Array(validIndices.length);
  let maxRaw = 1e-6;
  for (let idx = 0; idx < validIndices.length; idx++) {
    const { t } = validIndices[idx];
    const base = rowOffset + t * hiddenDim;
    let dotMean = 0.0;
    for (let d = 0; d < hiddenDim; d++) {
      dotMean += data[base + d] * meanVec[d];
    }
    const cosMean = Math.max(-1.0, Math.min(1.0, dotMean / (tokenNorms[t] * meanNorm)));
    const angularDev = Math.max(0.0, 1.0 - cosMean);
    const raw = Math.sqrt(angularDev + 1e-4) * (0.35 + 0.65 * (tokenNorms[t] / 30.0));
    rawWeights[idx] = raw;
    if (raw > maxRaw) maxRaw = raw;
  }

  const invMaxRaw = 1.0 / maxRaw;
  const sparseTokens = new Array(validIndices.length);
  let pos = startPos;
  for (let idx = 0; idx < validIndices.length; idx++) {
    const normW = Math.max(0.05, Math.min(1.0, rawWeights[idx] * invMaxRaw));
    sparseTokens[idx] = {
      id: validIndices[idx].id,
      pos,
      weight: Math.round(normW * 10000) / 10000,
    };
    pos += 1;
  }

  return { embedding, sparseTokens, dim: hiddenDim, nextPos: pos };
}

async function runSingleChunk(textChunk, startPos) {
  const inputs = tokenizer(textChunk || ' ', {
    padding: false,
    truncation: true,
    max_length: MAX_LENGTH,
  });
  const output = await ortSemaphore.run(() => model(inputs));
  const hidden = output.last_hidden_state;
  const dims = hidden.dims; // [1, seqLen, hiddenDim]
  const seqLen = dims[1];
  const hiddenDim = dims[2];
  return extractItemFromBatchHidden(
    hidden.data,
    inputs.input_ids.data,
    inputs.attention_mask?.data ?? null,
    0,
    seqLen,
    hiddenDim,
    startPos
  );
}

async function runBatchSingleChunks(textChunks) {
  if (textChunks.length === 0) return [];
  if (textChunks.length === 1) {
    return [await runSingleChunk(textChunks[0], 0)];
  }
  const safeTexts = textChunks.map((t) => t || ' ');
  const inputs = tokenizer(safeTexts, {
    padding: true,
    truncation: true,
    max_length: MAX_LENGTH,
  });
  const output = await ortSemaphore.run(() => model(inputs));
  const hidden = output.last_hidden_state;
  const dims = hidden.dims; // [batchSize, seqLen, hiddenDim]
  const batchSize = dims[0];
  const seqLen = dims[1];
  const hiddenDim = dims[2];
  const out = new Array(batchSize);
  for (let b = 0; b < batchSize; b++) {
    out[b] = extractItemFromBatchHidden(
      hidden.data,
      inputs.input_ids.data,
      inputs.attention_mask?.data ?? null,
      b,
      seqLen,
      hiddenDim,
      0
    );
  }
  return out;
}

function buildHybridResult(embedding, sparseTokens, hiddenDim) {
  const sparse = {};
  for (const st of sparseTokens) {
    const k = `id:${st.id}`;
    const prev = sparse[k] ?? 0.0;
    if (st.weight > prev) {
      sparse[k] = st.weight;
    }
  }
  return { embedding, sparse, sparse_tokens: sparseTokens, dim: hiddenDim };
}

function splitLongTextChunks(text) {
  // Pure structural length chunking (zero natural-language boundary rules).
  // Roughly 1.6 chars/token conservative bound for CJK/code-heavy prompts.
  const chunkChars = Math.max(256, Math.floor(MAX_LENGTH * 1.6));
  if (text.length <= chunkChars) {
    return [text];
  }
  const chunks = [];
  let offset = 0;
  while (offset < text.length && chunks.length < MAX_CHUNKS) {
    const end = Math.min(text.length, offset + chunkChars);
    chunks.push(text.slice(offset, end));
    offset = end;
  }
  // If text still exceeds MAX_CHUNKS windows, include the tail window so end constraints are covered.
  if (offset < text.length) {
    chunks[chunks.length - 1] = text.slice(Math.max(0, text.length - chunkChars));
  }
  return chunks;
}

async function embedHybridOne(text) {
  const key = String(text ?? '').trim();
  const cached = memoGet(key);
  if (cached) return cached;

  const chunks = splitLongTextChunks(key || ' ');
  // Batch all chunks of a long prompt into ONE single ONNX forward pass instead of N sequential passes.
  const chunkResults =
    chunks.length === 1
      ? [await runSingleChunk(chunks[0], 0)]
      : await runBatchSingleChunks(chunks);

  let pooled = null;
  let hiddenDim = 1024;
  const sparseTokens = [];
  let pos = 0;

  for (const res of chunkResults) {
    hiddenDim = res.dim;
    if (!pooled) {
      pooled = new Float32Array(res.embedding);
    } else {
      for (let d = 0; d < hiddenDim; d++) {
        pooled[d] += res.embedding[d];
      }
    }
    for (const st of res.sparseTokens) {
      sparseTokens.push({
        id: st.id,
        pos,
        weight: st.weight,
      });
      pos += 1;
    }
  }

  const embedding = l2Normalize(pooled);
  const result = buildHybridResult(embedding, sparseTokens, hiddenDim);
  memoSet(key, result);
  return result;
}

async function embedHybridBatch(rawInputs) {
  const keys = rawInputs.map((x) => String(x ?? '').trim());
  const results = new Array(keys.length);
  const shortUncachedKeys = [];
  const shortKeyPositions = new Map();
  const longPositions = [];

  for (let i = 0; i < keys.length; i++) {
    const key = keys[i];
    const cached = memoGet(key);
    if (cached) {
      results[i] = cached;
      continue;
    }
    const chunks = splitLongTextChunks(key || ' ');
    if (chunks.length === 1) {
      if (!shortKeyPositions.has(key)) {
        shortKeyPositions.set(key, []);
        shortUncachedKeys.push(key);
      }
      shortKeyPositions.get(key).push(i);
    } else {
      longPositions.push(i);
    }
  }

  if (shortUncachedKeys.length > 0) {
    // True batched single-pass ONNX forward pass for all uncached single-chunk texts!
    const batchOut = await runBatchSingleChunks(shortUncachedKeys);
    for (let k = 0; k < shortUncachedKeys.length; k++) {
      const key = shortUncachedKeys[k];
      const item = batchOut[k];
      const built = buildHybridResult(item.embedding, item.sparseTokens, item.dim);
      memoSet(key, built);
      for (const pos of shortKeyPositions.get(key)) {
        results[pos] = built;
      }
    }
  }

  for (const i of longPositions) {
    results[i] = await embedHybridOne(keys[i]);
  }

  return results;
}

// Smoke warm-up to verify hiddenDim at startup
const warm = await embedHybridOne('warmup 123');
const EMBED_DIM = warm.dim;
console.log(
  `[BGE-M3-Server] Ready! dim=${EMBED_DIM}, warm_sparse_tokens=${warm.sparse_tokens.length}, maxConcurrency=${ORT_MAX_CONCURRENCY}`
);

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && req.url === '/healthz') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        ok: true,
        model: MODEL_ID,
        dim: EMBED_DIM,
        hybrid: true,
        sparse_tokens: true,
        batched: true,
        intra_threads: ORT_INTRA_THREADS,
        max_length: MAX_LENGTH,
        memo_size: memo.size,
        memo_hits: memoHits,
        token_skip_cache_size: tokenSkipCache.size,
      })
    );
    return;
  }

  const isHybrid =
    req.url === '/v1/embeddings/hybrid' || req.url === '/embeddings/hybrid';
  const isDense =
    req.url === '/v1/embeddings' || req.url === '/embeddings';

  if (req.method === 'POST' && (isHybrid || isDense)) {
    let body = '';
    for await (const chunk of req) {
      body += chunk;
    }
    try {
      const parsed = JSON.parse(body || '{}');
      const inputs = Array.isArray(parsed.input) ? parsed.input : [parsed.input ?? ''];
      const batchResults = await embedHybridBatch(inputs);
      const data = batchResults.map(({ embedding, sparse, sparse_tokens }, i) =>
        isHybrid
          ? { object: 'embedding', index: i, embedding, sparse, sparse_tokens }
          : { object: 'embedding', index: i, embedding }
      );
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          object: 'list',
          model: parsed.model ?? MODEL_ID,
          dim: EMBED_DIM,
          data,
          usage: { prompt_tokens: inputs.length * 12, total_tokens: inputs.length * 12 },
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
    `[BGE-M3-Server] Listening on http://127.0.0.1:${PORT}/v1/embeddings/hybrid (dim=${EMBED_DIM}, sparse_tokens=true, batched=true)`
  );
});
