/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react';
import {fileURLToPath} from 'node:url';
import {defineConfig} from 'vite';

// The browser only ever talks to this one origin. In development Vite forwards the API's paths to the FastAPI server
// on this computer, keeping the Host header, so the session cookie, the sign-in redirects and the API's Origin check
// (PA_API_PUBLIC_URL = http://localhost:5173) all work exactly as they will when FastAPI serves the built app.
const API = process.env.PA_WEB_API ?? 'http://127.0.0.1:8000';
const forward = {target: API, changeOrigin: false};

// W9: the theme's fonts.css is one @import of Google Fonts. The page's Content-Security-Policy allows nothing from another
// origin (and a visit would tell Google the visitor's address), so that import is replaced by a local file with the system
// font stack. The generated astryx-themes.ts and node_modules stay as they are.
const systemFonts = fileURLToPath(new URL('./src/system-fonts.css', import.meta.url));

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: [{find: '@astryxdesign/theme-neutral/fonts.css', replacement: systemFonts}],
  },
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
