/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

// The browser only ever talks to this one origin. In development Vite forwards the API's paths to the FastAPI server
// on this computer, keeping the Host header, so the session cookie, the sign-in redirects and the API's Origin check
// (PA_API_PUBLIC_URL = http://localhost:5173) all work exactly as they will when FastAPI serves the built app.
const API = process.env.PA_WEB_API ?? 'http://127.0.0.1:8000';
const forward = {target: API, changeOrigin: false};

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {'/api': forward, '/auth': forward, '/healthz': forward, '/dev-google': forward},
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    restoreMocks: true,
  },
});
