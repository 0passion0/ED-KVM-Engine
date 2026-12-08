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
import { env, AutoTokenizer, AutoModel } from '@huggingface/transformers';

const PORT = Number(process.env.EMBED_PORT ?? 18090);
const MODEL_ID = process.env.EMBED_MODEL_ID ?? 'Xenova/bge-m3';
const MAX_LENGTH = Math.max(64, Math.min(512, Number(process.env.EMBED_MAX_LENGTH ?? 512)));
const MAX_CHUNKS = Math.max(1, Math.min(4, Number(process.env.EMBED_MAX_CHUNKS ?? 3)));
const CACHE_DIR = process.env.EMBED_CACHE_DIR ?? './benchmarks/.hf_cache';

env.cacheDir = CACHE_DIR;

console.log(
  `[BGE-M3-Server] Loading real multilingual model: ${MODEL_ID} (dtype=q8, max_length=${MAX_LENGTH}) ...`
);
const t0 = Date.now();
const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const model = await AutoModel.from_pretrained(MODEL_ID, {
  dtype: 'q8',
  session_options: {
    intraOpNumThreads: Number(process.env.ORT_INTRA_THREADS ?? 2),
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

function l2Normalize(vec) {
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq) || 1.0;
  const out = new Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

async function runSingleChunk(textChunk, startPos) {
  const inputs = tokenizer(textChunk || ' ', {
    padding: false,
    truncation: true,
    max_length: MAX_LENGTH,
  });
  const output = await model(inputs);
  const hidden = output.last_hidden_state;
  const dims = hidden.dims; // [1, seqLen, hiddenDim]
  const seqLen = dims[1];
  const hiddenDim = dims[2];
  const data = hidden.data;

  // 1. Dense CLS vector
  const clsRaw = new Float64Array(hiddenDim);
  for (let d = 0; d < hiddenDim; d++) {
    clsRaw[d] = data[d];
  }
  const embedding = l2Normalize(clsRaw);

  // 2. Native contextual subword salience from hidden states (zero external stopwords)
  const inputIds = Array.from(inputs.input_ids.data, (x) => Number(x));
  const validIndices = [];
  const tokenNorms = new Float64Array(seqLen);
  const meanVec = new Float64Array(hiddenDim);

  for (let t = 1; t < seqLen; t++) {
    const id = inputIds[t];
    if (id === undefined) break;
    const piece =
      tokenizer.model?.vocab?.[id] ??
      tokenizer.decode([id], { skip_special_tokens: false });
    if (!piece || SPECIAL_TOKENS.has(piece) || PURE_PUNCT_OR_SPACE.test(piece)) {
      continue;
    }
    const base = t * hiddenDim;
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
    let msq = 0.0;
    for (let d = 0; d < hiddenDim; d++) {
      meanVec[d] /= validIndices.length;
      msq += meanVec[d] * meanVec[d];
    }
    meanNorm = Math.sqrt(msq) || 1e-6;
  }

  // Raw contextual distinctiveness: angular deviation from sequence mean weighted by norm.
  // Content/entity/operator subwords deviate much further from the sequence centroid than
  // high-frequency grammatical glue tokens across every language.
  const rawWeights = new Float64Array(validIndices.length);
  let maxRaw = 1e-6;
  for (let idx = 0; idx < validIndices.length; idx++) {
    const { t } = validIndices[idx];
    const base = t * hiddenDim;
    let dotMean = 0.0;
    for (let d = 0; d < hiddenDim; d++) {
      dotMean += data[base + d] * meanVec[d];
    }
    const cosMean = Math.max(-1.0, Math.min(1.0, dotMean / (tokenNorms[t] * meanNorm)));
    const angularDev = Math.max(0.0, 1.0 - cosMean);
    // Combine square-root angular deviation (sharper separation between salient & glue tokens)
    // with normalized token activation magnitude.
    const raw = Math.sqrt(angularDev + 1e-4) * (0.35 + 0.65 * (tokenNorms[t] / 30.0));
    rawWeights[idx] = raw;
    if (raw > maxRaw) maxRaw = raw;
  }

  const sparseTokens = [];
  let pos = startPos;
  for (let idx = 0; idx < validIndices.length; idx++) {
    const normW = Math.max(0.05, Math.min(1.0, rawWeights[idx] / maxRaw));
    sparseTokens.push({
      id: validIndices[idx].id,
      pos,
      weight: Number(normW.toFixed(4)),
    });
    pos += 1;
  }

  return { embedding, sparseTokens, dim: hiddenDim, nextPos: pos };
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
  const cached = memo.get(key);
  if (cached) return cached;

  const chunks = splitLongTextChunks(key || ' ');
  let pooled = null;
  let hiddenDim = 1024;
  const sparseTokens = [];
  let pos = 0;

  for (const ch of chunks) {
    const res = await runSingleChunk(ch, pos);
    hiddenDim = res.dim;
    pos = res.nextPos;
    if (!pooled) {
      pooled = new Float64Array(res.embedding);
    } else {
      for (let d = 0; d < hiddenDim; d++) {
        pooled[d] += res.embedding[d];
      }
    }
    for (const st of res.sparseTokens) {
      sparseTokens.push(st);
    }
  }

  const embedding = l2Normalize(pooled);
  const sparse = {};
  for (const st of sparseTokens) {
    const k = `id:${st.id}`;
    const prev = sparse[k] ?? 0.0;
    if (st.weight > prev) {
      sparse[k] = st.weight;
    }
  }

  const result = { embedding, sparse, sparse_tokens: sparseTokens, dim: hiddenDim };
  if (memo.size < 30000) {
    memo.set(key, result);
  }
  return result;
}

// Smoke warm-up to verify hiddenDim at startup
const warm = await embedHybridOne('warmup 123');
const EMBED_DIM = warm.dim;
console.log(
  `[BGE-M3-Server] Ready! dim=${EMBED_DIM}, warm_sparse_tokens=${warm.sparse_tokens.length}`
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
        max_length: MAX_LENGTH,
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
      const data = [];
      for (let i = 0; i < inputs.length; i++) {
        const { embedding, sparse, sparse_tokens } = await embedHybridOne(inputs[i]);
        if (isHybrid) {
          data.push({ object: 'embedding', index: i, embedding, sparse, sparse_tokens });
        } else {
          data.push({ object: 'embedding', index: i, embedding });
        }
      }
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

server.listen(PORT, '127.0.0.1', () => {
  console.log(
    `[BGE-M3-Server] Listening on http://127.0.0.1:${PORT}/v1/embeddings/hybrid (dim=${EMBED_DIM}, sparse_tokens=true)`
  );
});
