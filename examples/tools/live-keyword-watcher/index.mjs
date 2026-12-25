import { ComputerHudToolClient } from "../sdk/computer-hud-sdk.mjs";

const WATCH_TERMS = /\b(pricing|sla|deadline|budget|security|compliance)\b/i;

const hud = new ComputerHudToolClient();
const ws = hud.connectEvents();

// Acquire a ref-counted live system-audio transcription lease.
// Automatically released if this process exits or disconnects.
const lease = await hud.acquireTranscription({
  sources: "systemAudio",
  diarize: true,
  vocabHints: ["SLA", "SOC2"],
  ttlSecs: 300,
});

// Renew lease every 2 minutes while alive.
const renewTimer = setInterval(() => {
  void lease.renew(300).catch(() => {});
}, 120_000);

hud.on("voiceTranscribed", async (seg) => {
  if (!seg?.text || !WATCH_TERMS.test(seg.text)) return;
  await hud.pushCard({
    id: `kw-${Date.now()}`,
    title: "Keyword Spotted in Call",
    subtitle: seg.speakerLabel || seg.speaker || "Live Transcript",
    markdown: `> ${seg.text}\n\n_Matched watched topic — click the transcript line to fact-check or draft a reply._`,
    actions: [
      {
        id: "copy",
        label: "Copy Quote",
        kind: "copy",
        style: "secondary",
        payload: seg.text,
      },
    ],
  });
});

hud.on("toolActionInvoked", async (evt) => {
  if (evt.actionId !== "fact-check") return;
  const quote = evt.selectedText || "";
  const card = await hud.pushCard({
    title: "Fact-Check",
    subtitle: "Live Keyword Watcher",
    markdown: "_Analyzing claim..._",
    status: "streaming",
  });
  try {
    const res = await hud.completeLlm({
      systemPrompt:
        "Identify verifiable factual claims, hidden assumptions, and 2 concise verification questions in Markdown bullets.",
      userPrompt: `Claim to check:\n${quote}`,
    });
    await hud.patchCard(card.id, { markdown: res.text, status: "done" });
  } catch (err) {
    await hud.patchCard(card.id, {
      markdown: `Error: ${err.message}`,
      status: "error",
    });
  }
});

async function shutdown() {
  clearInterval(renewTimer);
  try {
    await lease.release();
  } catch {
    // Ignore on shutdown
  }
  ws.close();
  process.exit(0);
}

process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
