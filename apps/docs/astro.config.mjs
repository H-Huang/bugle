import fs from "node:fs";
import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";
import react from "@astrojs/react";

const brand = JSON.parse(
  fs.readFileSync(new URL("../../brand.json", import.meta.url), "utf8")
);

export default defineConfig({
  site: brand.docsSite,
  base: brand.docsBasePath,
  integrations: [
    starlight({
      title: brand.name,
      description:
        "Local-first floating desktop HUD for hands-free voice typing, screen memory, and coding agent workflows.",
      favicon: "/favicon.svg",
      logo: {
        src: "./src/assets/logo.svg",
        alt: brand.name,
      },
      customCss: ["./src/styles/custom.css"],
      components: {
        SocialIcons: "./src/components/SocialIcons.astro",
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
            { label: "Overview & Pipeline Map", link: "/" },
            { label: "Interactive UI Showcase", slug: "guides/interactive-demo" },
            { label: "Quick Start", slug: "guides/quick-start" },
          ],
        },
        {
          label: "Speaking → Action Pipeline",
          items: [
            {
              label: "1. Mic & Audio Cleanup",
              slug: "architecture/capture-and-dsp",
            },
            {
              label: "2. Wake, Privacy & Safety",
              slug: "architecture/wake-gates-and-voice-lock",
            },
            {
              label: "3. Context & Target Routing",
              slug: "guides/voice-typing",
            },
            {
              label: "4. Speech, Diff & Polish",
              slug: "architecture/streaming-stt-and-text",
            },
            {
              label: "5. Turn Detection & Auto-Submit",
              slug: "guides/auto-submit-and-keywords",
            },
          ],
        },
        {
          label: "Action Surfaces & Integrations",
          items: [
            {
              label: "Ask HUD & Anchor Pill",
              slug: "surfaces/ask-hud-and-anchor-pill",
            },
            {
              label: "Record, Diarization & Dashcam",
              slug: "surfaces/record-and-dashcam",
            },
            {
              label: "Coding Agent MCP & Extensibility",
              slug: "surfaces/mcp-and-extensibility",
            },
          ],
        },
        {
          label: "Recipes & Reference",
          items: [
            {
              label: "Environments & Mic Recipes",
              slug: "guides/environments-and-mics",
            },
            {
              label: "Interactive Scenario Simulator",
              slug: "architecture/voice-pipeline",
            },
            {
              label: "Settings & Security Reference",
              slug: "architecture/end-of-turn-and-settings",
            },
          ],
        },
        {
          label: "Privacy & Legal",
          items: [
            { label: "Privacy Policy", slug: "privacy" },
            { label: "Terms of Use", slug: "terms" },
          ],
        },
      ],
    }),
    react(),
  ],
});
