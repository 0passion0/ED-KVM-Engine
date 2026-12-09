import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { createApiHandler } from './server/api.mjs';

function edkvmDashboardApiPlugin(): Plugin {
  const apiHandler = createApiHandler();
  return {
    name: 'edkvm-dashboard-api',
    configureServer(server) {
      server.middlewares.use('/api', (req, res, next) => {
        apiHandler(req, res).catch(next);
      });
    },
    configurePreviewServer(server) {
      server.middlewares.use('/api', (req, res, next) => {
        apiHandler(req, res).catch(next);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), edkvmDashboardApiPlugin()],
  server: {
    host: process.env.HOST || '127.0.0.1',
    port: Number(process.env.PORT || 5173),
    open: false,
    strictPort: false,
    allowedHosts: true,
    hmr: process.env.DISABLE_HMR === 'true' ? false : undefined,
  },
  preview: {
    host: process.env.HOST || '127.0.0.1',
    port: Number(process.env.PORT || 5173),
    open: false,
    allowedHosts: true,
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
  },
});
