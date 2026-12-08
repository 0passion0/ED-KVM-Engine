import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execFile, exec } from 'node:child_process';
import { createApiHandler, DASHBOARD_DIR } from './api.mjs';

const HOST = process.env.EDKVM_DASHBOARD_HOST || '127.0.0.1';
const PORT = Number(process.env.EDKVM_DASHBOARD_PORT || 5173);
const DIST_DIR = path.join(DASHBOARD_DIR, 'dist');
const NO_OPEN = process.env.EDKVM_DASHBOARD_NO_OPEN === 'true';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.woff2': 'font/woff2',
  '.ico': 'image/x-icon',
};

function ensureBuiltDist() {
  const indexFile = path.join(DIST_DIR, 'index.html');
  if (fs.existsSync(indexFile)) {
    return Promise.resolve();
  }
  console.log('[ED-KVM Dashboard] Building production bundle (dist/)...');
  return new Promise((resolve, reject) => {
    const cmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
    exec(`${cmd} run build`, { cwd: DASHBOARD_DIR }, (err, stdout, stderr) => {
      if (stdout) process.stdout.write(stdout);
      if (stderr) process.stderr.write(stderr);
      if (err) reject(err);
      else resolve();
    });
  });
}

function openDefaultBrowser(url) {
  if (NO_OPEN) return;
  if (process.platform === 'win32') {
    exec(`cmd /c start "" "${url}"`);
  } else if (process.platform === 'darwin') {
    execFile('open', [url]);
  } else {
    execFile('xdg-open', [url]);
  }
}

function serveStaticFile(reqPath, res) {
  const safePath = path.normalize(reqPath).replace(/^(\.\.(\/|\\|$))+/, '');
  let target = path.join(DIST_DIR, safePath === '/' ? 'index.html' : safePath);
  if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
    target = path.join(DIST_DIR, 'index.html');
  }
  const ext = path.extname(target).toLowerCase();
  res.statusCode = 200;
  res.setHeader('Content-Type', MIME_TYPES[ext] || 'application/octet-stream');
  fs.createReadStream(target).pipe(res);
}

async function main() {
  await ensureBuiltDist();
  const apiHandler = createApiHandler();

  const server = http.createServer(async (req, res) => {
    const reqUrl = new URL(req.url || '/', `http://${HOST}:${PORT}`);
    if (reqUrl.pathname.startsWith('/api/')) {
      await apiHandler(req, res);
      return;
    }
    serveStaticFile(reqUrl.pathname, res);
  });

  server.on('error', (err) => {
    if (err && err.code === 'EADDRINUSE') {
      const url = `http://${HOST}:${PORT}`;
      console.log(`[ED-KVM Dashboard] Port ${PORT} already active, opening ${url} in default browser...`);
      openDefaultBrowser(url);
      process.exit(0);
    }
    console.error('[ED-KVM Dashboard] Failed to start server:', err);
    process.exit(1);
  });

  server.listen(PORT, HOST, () => {
    const url = `http://${HOST}:${PORT}`;
    console.log(`[ED-KVM Dashboard] Running decoupled web cockpit at ${url}`);
    openDefaultBrowser(url);
  });
}

main().catch((err) => {
  console.error('[ED-KVM Dashboard] Startup error:', err);
  process.exit(1);
});
