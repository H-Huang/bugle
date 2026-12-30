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
  redirects: {
    "/guides/quick-start": `${brand.docsBasePath}/`,
  },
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
            { label: "Quick Start", link: "/" },
            { label: "5-Minute Walkthrough", slug: "guides/interactive-demo" },
            {
              label: "Overview & Architecture Map",
              slug: "architecture/overview-map",
            },
          ],
        },
        {
          label: "Voice & Speech Engine",
          items: [
            {
              label: "Mic & Audio Cleanup",
              slug: "architecture/capture-and-dsp",
            },
            {
              label: "Wake Gates & Voice Lock",
              slug: "architecture/wake-gates-and-voice-lock",
            },
            {
              label: "Speech, Diff & Polish",
              slug: "architecture/streaming-stt-and-text",
            },
            {
              label: "Turn Detection & Auto-Submit",
              slug: "guides/auto-submit-and-keywords",
            },
            {
              label: "Environments & Mic Recipes",
              slug: "guides/environments-and-mics",
            },
            {
              label: "Interactive Pipeline Simulator",
              slug: "architecture/voice-pipeline",
            },
          ],
        },
        {
          label: "Context & Screen Memory",
          items: [
            {
              label: "Context & Target Routing",
              slug: "guides/voice-typing",
            },
            {
              label: "Record, Diarization & Dashcam",
              slug: "surfaces/record-and-dashcam",
            },
          ],
        },
        {
          label: "Local AI & HUD Surfaces",
          items: [
            {
              label: "Ask HUD & Anchor Pill",
              slug: "surfaces/ask-hud-and-anchor-pill",
            },
          ],
        },
        {
          label: "Agent Bridge & Platform",
          items: [
            {
              label: "Coding Agent MCP & Extensibility",
              slug: "surfaces/mcp-and-extensibility",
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
