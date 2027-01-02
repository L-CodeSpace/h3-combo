import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

const BACKEND_TARGET = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/system": BACKEND_TARGET,
      "/models": BACKEND_TARGET,
      "/acceleration": BACKEND_TARGET,
      "/assets": BACKEND_TARGET,
      "/loras": BACKEND_TARGET,
      "/prompts": BACKEND_TARGET,
      "/jobs": BACKEND_TARGET,
      "/benchmarks": BACKEND_TARGET,
      "/docs": BACKEND_TARGET,
      "/redoc": BACKEND_TARGET,
      "/openapi.json": BACKEND_TARGET,
    },
  },
  build: {
    outDir: "../src/h3_combo/web",
    emptyOutDir: true,
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    reportCompressedSize: false,
  },
});
