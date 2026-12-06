/**
 * Thin Port 3000 Gateway & Supervisor:
 *   1. Spawns and supervises the compiled Rust ED-KVM backend (`127.0.0.1:8080`).
 *   2. Transparently streams `/v1/*` and `/healthz` to the Rust backend (preserving SSE).
 *   3. Serves the decoupled React SPA (`frontend/`) via Vite dev middleware or `dist/`.
 */

import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.EDKVM_GATEWAY_PORT ?? process.env.DEFAULT_APP_PORT ?? 3000);
const BACKEND_HOST = process.env.EDKVM_BACKEND_HOST ?? '127.0.0.1';
const BACKEND_PORT = Number(process.env.EDKVM_BACKEND_PORT ?? 8080);
const BACKEND_ADDR = `${BACKEND_HOST}:${BACKEND_PORT}`;
const isProduction = process.env.NODE_ENV === 'production';

function resolveReleaseBinary(): string | null {
  const binName = process.platform === 'win32' ? 'edkvm-server.exe' : 'edkvm-server';
  const candidates = [
    process.env.CARGO_TARGET_DIR
      ? path.resolve(process.env.CARGO_TARGET_DIR, 'release', binName)
      : null,
    path.resolve(__dirname, 'backend/target/release', binName),
  ].filter((p): p is string => Boolean(p));

  return candidates.find((p) => fs.existsSync(p)) ?? null;
}

function spawnRustBackend(): ChildProcess {
  const releaseBinary = resolveReleaseBinary();
  const homeDir = process.env.HOME ?? process.env.USERPROFILE ?? '/root';
  const cargoBin = path.join(homeDir, '.cargo/bin');
  const pathParts = [cargoBin];
  if (process.platform !== 'win32') {
    pathParts.push('/usr/local/cargo/bin');
  }
  if (process.env.PATH) {
    pathParts.push(process.env.PATH);
  }
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    PATH: pathParts.join(path.delimiter),
    EDKVM_BACKEND_ADDR: BACKEND_ADDR,
  };

  if (releaseBinary) {
    return spawn(releaseBinary, [], {
      cwd: __dirname,
      env,
      stdio: 'inherit',
    });
  }

  return spawn(
    'cargo',
    ['run', '--release', '--manifest-path', 'backend/Cargo.toml'],
    {
      cwd: __dirname,
      env,
      stdio: 'inherit',
    }
  );
}

async function waitForBackendReady(timeoutMs = 120_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const healthy = await new Promise<boolean>((resolve) => {
      const req = http.get(
        { host: BACKEND_HOST, port: BACKEND_PORT, path: '/healthz', timeout: 1000 },
        (res) => {
          res.resume();
          resolve(res.statusCode === 200);
        }
      );
      req.on('error', () => resolve(false));
      req.on('timeout', () => {
        req.destroy();
        resolve(false);
      });
    });
    if (healthy) return;
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for Rust ED-KVM backend on http://${BACKEND_ADDR}`);
}

function proxyToRustBackend(req: Request, res: Response): void {
  const headers: http.OutgoingHttpHeaders = { ...req.headers };
  delete headers.connection;
  headers.host = BACKEND_ADDR;

  const proxyReq = http.request(
    {
      host: BACKEND_HOST,
      port: BACKEND_PORT,
      path: req.originalUrl,
      method: req.method,
      headers,
    },
    (proxyRes) => {
      res.writeHead(proxyRes.statusCode ?? 502, proxyRes.headers);
      proxyRes.pipe(res);
    }
  );

  proxyReq.on('error', (err) => {
    if (!res.headersSent) {
      res.status(502).json({
        error: {
          message: `ED-KVM Rust backend unavailable: ${err.message}`,
          type: 'bad_gateway',
        },
      });
    } else {
      res.end();
    }
  });

  req.pipe(proxyReq);
}

async function startGateway(): Promise<void> {
  let rustChild: ChildProcess | null = null;
  let backendReady = false;
  let backendError: string | null = null;

  const launchBackend = () => {
    try {
      const child = spawnRustBackend();
      rustChild = child;

      child.on('error', (err) => {
        backendError = `Failed to spawn Rust backend: ${err.message}`;
        console.error(`[ED-KVM Gateway] ${backendError}`);
      });

      child.on('exit', (code, signal) => {
        backendReady = false;
        if (signal !== 'SIGINT' && signal !== 'SIGTERM') {
          backendError = `Rust backend exited (code=${code}, signal=${signal})`;
          console.error(`[ED-KVM Gateway] ${backendError}`);
        }
      });

      waitForBackendReady()
        .then(() => {
          backendReady = true;
          backendError = null;
          console.log(`[ED-KVM Gateway] Rust backend ready on http://${BACKEND_ADDR}`);
        })
        .catch((err) => {
          backendError = err instanceof Error ? err.message : String(err);
          console.error(`[ED-KVM Gateway] ${backendError}`);
        });
    } catch (err) {
      backendError = err instanceof Error ? err.message : String(err);
      console.error(`[ED-KVM Gateway] ${backendError}`);
    }
  };

  launchBackend();

  const shutdown = (signal: NodeJS.Signals) => {
    if (rustChild && !rustChild.killed) {
      rustChild.kill(signal);
    }
    process.exit(0);
  };
  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));

  const app = express();
  app.get('/healthz', (req, res) => {
    if (backendReady) {
      proxyToRustBackend(req, res);
    } else {
      res.status(200).json({
        status: backendError ? 'degraded' : 'starting',
        gateway: 'ok',
        backendReady,
        backendError,
      });
    }
  });
  app.get('/metrics', proxyToRustBackend);
  app.use('/v1', proxyToRustBackend);

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(
      `[ED-KVM Gateway] Port ${PORT} streaming proxy -> Rust Engine http://${BACKEND_ADDR}`
    );
  });
}

startGateway().catch((err) => {
  console.error('[ED-KVM Gateway] Fatal startup error:', err);
  process.exit(1);
});
