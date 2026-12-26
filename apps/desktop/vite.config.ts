import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  build: {
    target: "safari16",
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          if (
            id.includes("react-markdown") ||
            id.includes("remark-") ||
            id.includes("micromark") ||
            id.includes("mdast-") ||
            id.includes("hast-") ||
            id.includes("unist-") ||
            id.includes("unified") ||
            id.includes("vfile")
          ) {
            return "markdown";
          }
          if (id.includes("lucide-react")) {
            return "icons";
          }
          if (id.includes("/react/") || id.includes("/react-dom/")) {
            return "react-vendor";
          }
          return undefined;
        },
      },
    },
  },
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      // macOS FSEvents can stop delivering callbacks under Node 26 / fsevents@2.3.3,
      // leaving Vite's in-memory module cache permanently stale until restart.
      // kqueue-backed watching (`useFsEvents: false`) delivers instant HMR reliably.
      useFsEvents: false,
      ignored: ["**/src-tauri/**", "**/node_modules/**", "**/dist/**", "**/.git/**"],
    },
  },
});
