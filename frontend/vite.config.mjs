import { defineConfig } from "vite";

const api = "http://127.0.0.1:8000";
const proxy = {
  "/health": api,
  "/api": { target: api, rewrite: (path) => path.replace(/^\/api(?=\/|$)/, "") || "/" },
};

export default defineConfig({
  base: "./",
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy,
  },
  preview: {
    host: "127.0.0.1",
    strictPort: true,
    proxy,
  },
});
