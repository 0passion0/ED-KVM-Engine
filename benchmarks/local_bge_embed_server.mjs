#!/usr/bin/env node
/**
 * Local OpenAI-Compatible `/v1/embeddings` Microservice backed by real `BAAI/bge-small-en-v1.5`
 * (`Xenova/bge-small-en-v1.5`, 384-d mean-pooled L2-normalized Transformer embeddings).
 *
 * Used identically by both Baseline 3 (Traditional Cosine Cache) and Baseline 4 (Rust ED-KVM
 * Gateway) so every Pareto comparison uses genuine neural Transformer embeddings.
 */

import http from 'node:http';
import { env, pipeline } from '@huggingface/transformers';

const PORT = Number(process.env.EMBED_PORT ?? 18090);
const MODEL_ID = process.env.EMBED_MODEL_ID ?? 'Xenova/bge-small-en-v1.5';
const CACHE_DIR = process.env.EMBED_CACHE_DIR ?? './benchmarks/.hf_cache';

env.cacheDir = CACHE_DIR;

console.log(`[BGE-Server] Loading real Transformer embedding model: ${MODEL_ID} ...`);
const t0 = Date.now();
const extractor = await pipeline('feature-extraction', MODEL_ID, {
  dtype: 'q8',
});
console.log(`[BGE-Server] Model loaded in ${((Date.now() - t0) / 1000).toFixed(2)}s`);

const memo = new Map();

async function embedOne(text) {
  const key = String(text ?? '').trim();
  const cached = memo.get(key);
  if (cached) return cached;

  const output = await extractor(key || ' ', {
    pooling: 'cls',
    normalize: true,
  });
  const vec = Array.from(output.data);
  if (memo.size < 20000) {
    memo.set(key, vec);
  }
  return vec;
}

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && req.url === '/healthz') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, model: MODEL_ID, dim: 384 }));
    return;
  }

  if (req.method === 'POST' && (req.url === '/v1/embeddings' || req.url === '/embeddings')) {
    let body = '';
    for await (const chunk of req) {
      body += chunk;
    }
    try {
      const parsed = JSON.parse(body || '{}');
      const inputs = Array.isArray(parsed.input) ? parsed.input : [parsed.input ?? ''];
      const data = [];
      for (let i = 0; i < inputs.length; i++) {
        const embedding = await embedOne(inputs[i]);
        data.push({ object: 'embedding', index: i, embedding });
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          object: 'list',
          model: parsed.model ?? MODEL_ID,
          data,
          usage: { prompt_tokens: inputs.length * 10, total_tokens: inputs.length * 10 },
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
  console.log(`[BGE-Server] Listening on http://127.0.0.1:${PORT}/v1/embeddings`);
});
