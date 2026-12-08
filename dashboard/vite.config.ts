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
    host: '127.0.0.1',
    port: 5173,
    open: true,
    strictPort: false,
  },
  preview: {
    host: '127.0.0.1',
    port: 5173,
    open: true,
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
  },
});
