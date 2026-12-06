#!/usr/bin/env node
/**
 * Local OpenAI-Compatible `/v1/embeddings` & `/v1/embeddings/hybrid` Microservice
 * backed by real `BAAI/bge-m3` (`Xenova/bge-m3`, INT8 `q8` quantized ONNX).
 *
 * Produces:
 *   - 1024-dim L2-normalized CLS Dense embeddings (`embedding: number[1024]`)
 *   - Contextual lexical Sparse weights (`sparse: Record<string, number>`) derived
 *     from token-level contextual hidden-state salience in the same forward pass.
 */

import http from 'node:http';
import { env, AutoTokenizer, AutoModel } from '@huggingface/transformers';

const PORT = Number(process.env.EMBED_PORT ?? 18090);
const MODEL_ID = process.env.EMBED_MODEL_ID ?? 'Xenova/bge-m3';
const MAX_LENGTH = Math.max(64, Math.min(512, Number(process.env.EMBED_MAX_LENGTH ?? 256)));
const CACHE_DIR = process.env.EMBED_CACHE_DIR ?? './benchmarks/.hf_cache';

env.cacheDir = CACHE_DIR;

console.log(`[BGE-M3-Server] Loading real multilingual model: ${MODEL_ID} (dtype=q8, max_length=${MAX_LENGTH}) ...`);
const t0 = Date.now();
const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const model = await AutoModel.from_pretrained(MODEL_ID, {
  dtype: 'q8',
  session_options: {
    intraOpNumThreads: Number(process.env.ORT_INTRA_THREADS ?? 4),
    interOpNumThreads: 1,
    graphOptimizationLevel: 'all',
  },
});
console.log(`[BGE-M3-Server] Model loaded in ${((Date.now() - t0) / 1000).toFixed(2)}s`);

const SPECIAL_TOKENS = new Set(['<s>', '</s>', '<pad>', '<unk>', '[CLS]', '[SEP]', '[PAD]', '[UNK]', '']);
const memo = new Map();

function l2Normalize(vec) {
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq) || 1.0;
  const out = new Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

async function embedHybridOne(text) {
  const key = String(text ?? '').trim();
  const cached = memo.get(key);
  if (cached) return cached;

  const inputs = tokenizer(key || ' ', {
    padding: true,
    truncation: true,
    max_length: MAX_LENGTH,
  });
  const output = await model(inputs);
  const hidden = output.last_hidden_state;
  const dims = hidden.dims; // [1, seqLen, hiddenDim]
  const seqLen = dims[1];
  const hiddenDim = dims[2];
  const data = hidden.data;

  // 1. Dense 1024-dim CLS pooling + L2 normalization (matches BAAI/bge-m3 official recipe)
  const clsRaw = new Float64Array(hiddenDim);
  for (let d = 0; d < hiddenDim; d++) {
    clsRaw[d] = data[d];
  }
  const embedding = l2Normalize(clsRaw);

  // 2. Contextual lexical sparse weights from per-token hidden-state salience
  const inputIds = Array.from(inputs.input_ids.data, (x) => Number(x));
  const tokenNorms = new Float64Array(seqLen);
  let maxNorm = 1e-6;
  for (let t = 1; t < seqLen; t++) {
    let sq = 0.0;
    const base = t * hiddenDim;
    for (let d = 0; d < hiddenDim; d++) {
      const v = data[base + d];
      sq += v * v;
    }
    const n = Math.sqrt(sq);
    tokenNorms[t] = n;
    if (n > maxNorm) maxNorm = n;
  }

  // Decode individual subwords and merge contiguous subword pieces into canonical lexical terms
  const sparse = {};
  let currentWord = '';
  let currentWeight = 0.0;

  const flushWord = () => {
    const cleaned = currentWord.replace(/^[\p{P}\p{S}\s]+|[\p{P}\p{S}\s]+$/gu, '').toLowerCase();
    if (cleaned.length >= 1 && !SPECIAL_TOKENS.has(cleaned)) {
      const prev = sparse[cleaned] ?? 0.0;
      if (currentWeight > prev) {
        sparse[cleaned] = Number(currentWeight.toFixed(4));
      }
    }
    currentWord = '';
    currentWeight = 0.0;
  };

  for (let t = 1; t < seqLen; t++) {
    const id = inputIds[t];
    if (id === undefined) break;
    const piece = tokenizer.model?.vocab?.[id] ?? tokenizer.decode([id], { skip_special_tokens: false });
    if (!piece || SPECIAL_TOKENS.has(piece)) {
      flushWord();
      continue;
    }
    // Weight reflects contextual hidden-state activation strength relative to sequence peak
    const relW = Math.max(0.05, tokenNorms[t] / maxNorm);
    const startsNew = piece.startsWith('▁') || piece.startsWith(' ');
    const stripped = piece.replace(/^[▁\s]+/, '');
    if (!stripped) {
      flushWord();
      continue;
    }
    const isCjk = /[\u4e00-\u9fff]/.test(stripped);
    if (startsNew || isCjk) {
      flushWord();
      currentWord = stripped;
      currentWeight = relW;
      if (isCjk) {
        // Emit CJK token immediately and also retain piece weight
        flushWord();
      }
    } else {
      currentWord += stripped;
      if (relW > currentWeight) currentWeight = relW;
    }
  }
  flushWord();

  const result = { embedding, sparse, dim: hiddenDim };
  if (memo.size < 30000) {
    memo.set(key, result);
  }
  return result;
}

// Smoke warm-up to verify hiddenDim at startup
const warm = await embedHybridOne('warmup 预热');
const EMBED_DIM = warm.dim;
console.log(`[BGE-M3-Server] Ready! dim=${EMBED_DIM}, warm_sparse_keys=${Object.keys(warm.sparse).length}`);

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && req.url === '/healthz') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        ok: true,
        model: MODEL_ID,
        dim: EMBED_DIM,
        hybrid: true,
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
        const { embedding, sparse } = await embedHybridOne(inputs[i]);
        if (isHybrid) {
          data.push({ object: 'embedding', index: i, embedding, sparse });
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
    `[BGE-M3-Server] Listening on http://127.0.0.1:${PORT}/v1/embeddings/hybrid (dim=${EMBED_DIM})`
  );
});
