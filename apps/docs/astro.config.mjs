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
          label: "User Guide",
          items: [
            { label: "Overview", link: "/" },
            { label: "Quick Start", slug: "guides/quick-start" },
            { label: "Voice Typing & Always-On", slug: "guides/voice-typing" },
            {
              label: "Auto-Submit & Keywords",
              slug: "guides/auto-submit-and-keywords",
            },
            {
              label: "Environments & Mic Recipes",
              slug: "guides/environments-and-mics",
            },
          ],
        },
        {
          label: "How Voice Works",
          items: [
            {
              label: "Visual Pipeline Explorer",
              slug: "architecture/voice-pipeline",
            },
            {
              label: "1–2. Mic & Audio Cleanup",
              slug: "architecture/capture-and-dsp",
            },
            {
              label: "3. Wake Guards & Voice Lock",
              slug: "architecture/wake-gates-and-voice-lock",
            },
            {
              label: "4–6. Transcription & Polish",
              slug: "architecture/streaming-stt-and-text",
            },
            {
              label: "7. Settings Reference",
              slug: "architecture/end-of-turn-and-settings",
            },
          ],
        },
      ],
    }),
    react(),
  ],
});
