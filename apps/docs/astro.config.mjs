import fs from "node:fs";
import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";
import react from "@astrojs/react";

const brand = JSON.parse(
  fs.readFileSync(new URL("../../brand.json", import.meta.url), "utf8")
);

/**
 * Wrap every Markdown `<table>` in a horizontal-scroll container so wide tables
 * never overflow the reading column while narrow tables still span 100% width.
 */
function rehypeWrapTables() {
  const wrapChildren = (node) => {
    if (!node || !Array.isArray(node.children)) return;
    node.children = node.children.map((child) => {
      if (child && child.type === "element" && child.tagName === "table") {
        return {
          type: "element",
          tagName: "div",
          properties: { className: ["hud-table-wrap"] },
          children: [child],
        };
      }
      wrapChildren(child);
      return child;
    });
  };
  return (tree) => wrapChildren(tree);
}

export default defineConfig({
  site: brand.docsSite,
  base: brand.docsBasePath,
  markdown: {
    rehypePlugins: [rehypeWrapTables],
  },
  vite: {
    plugins: [
      {
        name: "bugle-isolate-vite-cache",
        config(_cfg, { command, mode }) {
          // `astro sync` / `astro check` run Vite with command="serve" + mode="production".
          // Keep dev's prebundled deps strictly isolated so `guide:check` / `guide:build`
          // never overwrite `react/jsx-dev-runtime` with a production stub while `docs:dev` runs.
          const isDevServer = command === "serve" && mode === "development";
          return {
            cacheDir: isDevServer
              ? "node_modules/.vite-dev"
              : "node_modules/.vite-prod",
          };
        },
      },
    ],
  },
  redirects: {
    "/guides/quick-start": `${brand.docsBasePath}/`,
    "/recipes/fire-and-walk-away": `${brand.docsBasePath}/use-cases/coding-and-development/`,
    "/recipes/call-to-pr-checklist": `${brand.docsBasePath}/use-cases/meeting-transcriber/`,
    "/recipes/open-office-setup": `${brand.docsBasePath}/guides/environments-and-mics/`,
  },
  integrations: [
    starlight({
      title: brand.name,
      description:
        "Local-first floating desktop HUD for hands-free voice typing, screen memory, and coding agent workflows.",
      editLink: {
        baseUrl: `${brand.repoUrl}/edit/main/apps/docs/`,
      },
      favicon: "/favicon.svg",
      logo: {
        src: "./src/assets/logo.svg",
        alt: brand.name,
      },
      customCss: ["./src/styles/custom.css"],
      components: {
        SocialIcons: "./src/components/SocialIcons.astro",
        ThemeSelect: "./src/components/ThemeSelect.astro",
      },
      social: [
        {
          icon: "github",
          label: "GitHub",
          href: brand.repoUrl,
        },
      ],
      head: [
        {
          tag: "link",
          attrs: {
            rel: "preconnect",
            href: "https://fonts.googleapis.com",
          },
        },
        {
          tag: "link",
          attrs: {
            rel: "preconnect",
            href: "https://fonts.gstatic.com",
            crossorigin: "",
          },
        },
        {
          tag: "link",
          attrs: {
            rel: "stylesheet",
            href: "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap",
          },
        },
        {
          tag: "meta",
          attrs: {
            property: "og:title",
            content: `${brand.name} Documentation`,
          },
        },
        {
          tag: "script",
          attrs: {
            type: "module",
            src: "https://static.cloudflareinsights.com/beacon.min.js",
            "data-cf-beacon": JSON.stringify({
              token: "5334e9319a5b401fbdcc50f364e61faf", // gitleaks:allow
            }),
          },
        },
      ],
      sidebar: [
        {
          label: "Start Here",
          items: [
            { label: "Quick Start", link: "/" },
            { label: "5-Minute Walkthrough", slug: "guides/interactive-demo" },
            {
              label: "Overview & Architecture Map",
              slug: "architecture/overview-map",
            },
          ],
        },
        {
          label: "Use Cases",
          items: [
            {
              label: "Coding & Development",
              slug: "use-cases/coding-and-development",
            },
            {
              label: "Meeting Transcriber",
              slug: "use-cases/meeting-transcriber",
            },
            {
              label: "Research & Reading",
              slug: "use-cases/research-and-reading",
            },
          ],
        },
        {
          label: "Components",
          items: [
            { label: "Voice & Speech", slug: "components/voice-and-speech" },
            {
              label: "Context & Memory",
              slug: "components/context-and-memory",
            },
            { label: "Local AI & HUD", slug: "components/local-ai-and-hud" },
            { label: "Agent Bridge", slug: "components/agent-bridge" },
          ],
        },
        {
          label: "Integrations & SDK",
          items: [
            {
              label: "Supported Coding Agents",
              slug: "integrations/supported-agents",
            },
            {
              label: "MCP Tools Reference",
              slug: "integrations/mcp-tools",
            },
            {
              label: "Custom Tools & App Adapters",
              slug: "integrations/extensibility",
            },
          ],
        },
        {
          label: "Reference & Support",
          items: [
            {
              label: "Desk & Mic Setup",
              slug: "guides/environments-and-mics",
            },
            {
              label: "Settings & Security Reference",
              slug: "architecture/end-of-turn-and-settings",
            },
            {
              label: "Privacy, Security & Permissions",
              slug: "reference/privacy-and-security",
            },
            {
              label: "Troubleshooting & FAQ",
              slug: "reference/troubleshooting",
            },
            { label: "Privacy Policy", slug: "privacy" },
            { label: "Terms of Use", slug: "terms" },
            { label: "Contact", slug: "contact" },
          ],
        },
      ],
    }),
    react(),
  ],
});
