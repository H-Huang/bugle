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
          label: "Recipes",
          items: [
            {
              label: "Environments & Mic Recipes",
              slug: "guides/environments-and-mics",
            },
            {
              label: "Fire & Walk Away Across Agent Panes",
              slug: "recipes/fire-and-walk-away",
            },
            {
              label: "Turn a Call Into a PR Checklist",
              slug: "recipes/call-to-pr-checklist",
            },
            {
              label: "Open-Office Privacy & Voice Lock",
              slug: "recipes/open-office-setup",
            },
          ],
        },
        {
          label: "Reference & Support",
          items: [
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
          ],
        },
      ],
    }),
    react(),
  ],
});
