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
      ],
    }),
    react(),
  ],
});
