(() => {
  const REPO = "H-Huang/bugle";
  const RELEASES_FALLBACK = `https://github.com/${REPO}/releases/latest`;
  const RELEASES_API = `https://api.github.com/repos/${REPO}/releases/latest`;

  // ---------------------------------------------------------------------------
  // 1. Hero Context-Flow Diagram (Voice + Screen -> Local Memory -> Your Apps)
  // ---------------------------------------------------------------------------
  const FLOW_ORDER = ["agents", "chat", "calls", "browser"];

  const FLOW_SCENES = {
    agents: {
      voice: "“Fix the 401 login error and run the tests”",
      screenBadge: "🖥️ Screen",
      screen: "Chrome · 401 Unauthorized on /api/auth",
      activeMem: ["screen", "window"],
      memoryStatus: "Matched Chrome 401 error from 3m ago + active repo",
      resultTag: "→ Cursor / Claude Code",
      resultText: "Typed prompt, attached screen error, and pressed Enter",
    },
    chat: {
      voice: "“Let’s ship the beta Friday and add SSO next week”",
      screenBadge: "💬 Active Box",
      screen: "Slack · #product-launch",
      activeMem: ["window"],
      memoryStatus: "Confirmed cursor is in a real text field (not a password)",
      resultTag: "→ Slack / Mail / Notes",
      resultText: "Typed cleanly on-device — no hotkey, no cloud upload",
    },
    calls: {
      voice: "“Give me a quick reply on our launch timeline”",
      screenBadge: "🎧 Live Call",
      screen: "Google Meet · Alex asked about Friday’s beta",
      activeMem: ["call"],
      memoryStatus: "Read last 2 minutes of local call transcript (no bot joined)",
      resultTag: "→ Meet / Zoom Overlay",
      resultText: "Suggested: “Friday works — let’s lock scope today and add SSO Monday.”",
    },
    browser: {
      voice: "Highlight “zero-knowledge proofs”",
      screenBadge: "🌐 Webpage",
      screen: "Reading technical docs in browser",
      activeMem: ["screen", "window"],
      memoryStatus: "Captured surrounding paragraph for local explanation",
      resultTag: "→ Instant Overlay",
      resultText: "“Proves something is true without revealing the private data behind it.”",
    },
  };

  const flowVoiceText = document.getElementById("flow-voice-text");
  const flowScreenBadge = document.getElementById("flow-screen-badge");
  const flowScreenText = document.getElementById("flow-screen-text");
  const flowMemoryStatus = document.getElementById("flow-memory-status");
  const flowResultTag = document.getElementById("flow-result-tag");
  const flowResultText = document.getElementById("flow-result-text");
  const flowAppBtns = Array.from(document.querySelectorAll(".flow-app-btn"));
  const flowStatePills = Array.from(document.querySelectorAll(".flow-state-pill"));

  let flowAutoTimer = null;
  let flowAutoEnabled =
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches &&
    !window.matchMedia("(max-width: 768px)").matches;
  let activeFlowKey = "agents";

  function scheduleNextFlow() {
    if (flowAutoTimer !== null) {
      window.clearTimeout(flowAutoTimer);
      flowAutoTimer = null;
    }
    if (!flowAutoEnabled) return;
    flowAutoTimer = window.setTimeout(() => {
      const nextIdx = (FLOW_ORDER.indexOf(activeFlowKey) + 1) % FLOW_ORDER.length;
      activateScene(FLOW_ORDER[nextIdx], false);
    }, 5200);
  }

  function activateScene(key, userInitiated) {
    const scene = FLOW_SCENES[key];
    if (!scene || !flowVoiceText) return;
    activeFlowKey = key;

    if (userInitiated) {
      flowAutoEnabled = false;
      if (flowAutoTimer !== null) {
        window.clearTimeout(flowAutoTimer);
        flowAutoTimer = null;
      }
    }

    flowVoiceText.textContent = scene.voice;
    if (flowScreenBadge) flowScreenBadge.textContent = scene.screenBadge;
    if (flowScreenText) flowScreenText.textContent = scene.screen;
    if (flowMemoryStatus) flowMemoryStatus.textContent = scene.memoryStatus;
    if (flowResultTag) flowResultTag.textContent = scene.resultTag;
    if (flowResultText) flowResultText.textContent = scene.resultText;

    flowStatePills.forEach((pill) => {
      pill.classList.toggle("active", scene.activeMem.includes(pill.dataset.mem));
    });

    flowAppBtns.forEach((btn) => {
      const isCurrent = btn.dataset.flow === key;
      btn.classList.toggle("active", isCurrent);
      btn.setAttribute("aria-selected", isCurrent ? "true" : "false");
    });

    FLOW_ORDER.forEach((id) => {
      const branch = document.getElementById(`flow-branch-${id}`);
      if (branch) {
        branch.classList.toggle("active-emerald", id === key);
      }
    });

    scheduleNextFlow();
  }

  flowAppBtns.forEach((btn) => {
    btn.addEventListener("click", () => activateScene(btn.dataset.flow, true));
  });

  // ---------------------------------------------------------------------------
  // 2. Interactive Laptop Desktop Walkthrough (5 Section-by-Section Chapters)
  // ---------------------------------------------------------------------------
  const lwShell = document.getElementById("lw-shell");
  const lwChapterBtns = Array.from(document.querySelectorAll(".lw-chapter-btn"));
  const lwCamLed = document.getElementById("lw-cam-led");
  const lwMenubarApp = document.getElementById("lw-menubar-app");
  const lwMenubarStatusText = document.getElementById("lw-menubar-status-text");
  const lwAppTitle = document.getElementById("lw-app-title");
  const lwAppBadge = document.getElementById("lw-app-badge");
  const lwAppBody = document.getElementById("lw-app-body");
  const lwBeam = document.getElementById("lw-beam");
  const lwRailMic = document.getElementById("lw-rail-mic");
  const lwRailEq = document.getElementById("lw-rail-eq");
  const lwRailTranscript = document.getElementById("lw-rail-transcript");
  const lwRailQueue = document.getElementById("lw-rail-queue");
  const lwRailBadge = document.getElementById("lw-rail-badge");
  const lwRailGhost = document.getElementById("lw-rail-ghost");
  const lwHud = document.getElementById("lw-hud");
  const lwLiveDot = document.getElementById("lw-live-dot");
  const lwHudTitle = document.getElementById("lw-hud-title");
  const lwHudChip = document.getElementById("lw-hud-chip");
  const lwHudBody = document.getElementById("lw-hud-body");
  const lwStepCounter = document.getElementById("lw-step-counter");
  const lwStoryKicker = document.getElementById("lw-story-kicker");
  const lwStoryDesc = document.getElementById("lw-story-desc");
  const lwPrevBtn = document.getElementById("lw-prev-btn");
  const lwNextBtn = document.getElementById("lw-next-btn");
  const lwLaptopWrap = document.getElementById("lw-laptop-wrap");
  const lwLaptopRig = document.getElementById("lw-laptop-rig");
  const lwDesktop = document.getElementById("lw-desktop");
  const lwKeyEnter = document.getElementById("lw-key-enter");

  const LW_RING_CIRC = 60;
  const prefersReducedMotion = () =>
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isCompactViewport = () =>
    window.matchMedia("(max-width: 768px)").matches;
  const shouldSimplifyMotion = () => prefersReducedMotion() || isCompactViewport();

  let lwTimers = [];
  let lwActiveIdx = 0;
  let lwStartedOnce = false;
  let lwGhostEnabled = true;
  let lwTiltRaf = null;
  let lwScrollRaf = null;
  let lwMountRaf = null;
  let lwLidProgress = 0;

  function applyLidProgress(progress) {
    if (!lwLaptopWrap) return;
    const p = Math.max(0, Math.min(1, progress));
    lwLidProgress = p;
    const eased = 1 - Math.pow(1 - p, 1.45);
    const angle = -78 * (1 - eased);
    const bright = 0.55 + 0.45 * eased;
    const screenOp = Math.min(1, 0.1 + 0.9 * Math.min(1, eased * 1.12));
    const glowOp = 0.12 + 0.84 * eased;
    const glowScale = 0.85 + 0.15 * eased;

    lwLaptopWrap.style.setProperty("--lid-angle", `${angle.toFixed(2)}deg`);
    lwLaptopWrap.style.setProperty("--lid-bright", bright.toFixed(3));
    lwLaptopWrap.style.setProperty("--screen-opacity", screenOp.toFixed(3));
    lwLaptopWrap.style.setProperty("--glow-opacity", glowOp.toFixed(3));
    lwLaptopWrap.style.setProperty("--glow-scale", glowScale.toFixed(3));
    lwLaptopWrap.classList.toggle("is-open", p >= 0.92);
  }

  function updateLaptopScroll() {
    if (!lwLaptopWrap) return;
    if (shouldSimplifyMotion()) {
      applyLidProgress(1);
      if (!lwStartedOnce) {
        lwStartedOnce = true;
        activateChapter(0);
      }
      return;
    }

    const rect = lwLaptopWrap.getBoundingClientRect();
    const vh = window.innerHeight || 900;
    // Track scroll position continuously from laptop entering view to settling upright
    const startY = vh * 0.88;
    const endY = vh * 0.28;
    const raw = (startY - rect.top) / Math.max(1, startY - endY);
    const clamped = Math.max(0, Math.min(1, raw));
    applyLidProgress(clamped);

    if (clamped >= 0.72 && !lwStartedOnce) {
      lwStartedOnce = true;
      activateChapter(0);
    }
  }

  function scheduleLaptopScroll() {
    if (lwScrollRaf) return;
    lwScrollRaf = window.requestAnimationFrame(() => {
      lwScrollRaf = null;
      updateLaptopScroll();
    });
  }

  function pulseEnterKey() {
    if (!lwKeyEnter || prefersReducedMotion()) return;
    lwKeyEnter.classList.add("flash");
    scheduleLw(() => {
      lwKeyEnter.classList.remove("flash");
    }, 780);
  }

  // Smooth 3D pointer tilt + glass specular glare + floating HUD parallax
  if (lwLaptopWrap && lwLaptopRig && window.matchMedia("(pointer: fine)").matches) {
    lwLaptopWrap.addEventListener("pointermove", (event) => {
      if (prefersReducedMotion() || lwLidProgress < 0.45) return;
      const rect = lwLaptopWrap.getBoundingClientRect();
      const px = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      const py = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
      const nx = (px - 0.5) * 2;
      const ny = (py - 0.5) * 2;
      const weight = Math.min(1, (lwLidProgress - 0.45) / 0.35);

      lwLaptopRig.classList.add("is-tilting");

      if (lwTiltRaf) window.cancelAnimationFrame(lwTiltRaf);
      lwTiltRaf = window.requestAnimationFrame(() => {
        lwLaptopRig.style.setProperty("--tilt-y", `${(nx * 4.5 * weight).toFixed(2)}deg`);
        lwLaptopRig.style.setProperty("--tilt-x", `${(-ny * 3.1 * weight).toFixed(2)}deg`);
        lwLaptopRig.style.setProperty("--sheen-x", `${(px * 100).toFixed(1)}%`);
        lwLaptopRig.style.setProperty("--sheen-y", `${(py * 100).toFixed(1)}%`);
        lwLaptopRig.style.setProperty("--hud-shift-x", `${(nx * 6.0 * weight).toFixed(1)}px`);
        lwLaptopRig.style.setProperty("--hud-shift-y", `${(ny * 4.0 * weight).toFixed(1)}px`);
      });
    });

    lwLaptopWrap.addEventListener("pointerleave", () => {
      if (lwTiltRaf) window.cancelAnimationFrame(lwTiltRaf);
      lwLaptopRig.classList.remove("is-tilting");
      lwLaptopRig.style.setProperty("--tilt-y", "0deg");
      lwLaptopRig.style.setProperty("--tilt-x", "0deg");
      lwLaptopRig.style.setProperty("--sheen-x", "30%");
      lwLaptopRig.style.setProperty("--sheen-y", "16%");
      lwLaptopRig.style.setProperty("--hud-shift-x", "0px");
      lwLaptopRig.style.setProperty("--hud-shift-y", "0px");
    });
  }

  function clearLwTimers() {
    lwTimers.forEach((id) => window.clearTimeout(id));
    lwTimers = [];
    if (lwMountRaf) {
      window.cancelAnimationFrame(lwMountRaf);
      lwMountRaf = null;
    }
  }

  function scheduleLw(fn, ms) {
    const id = window.setTimeout(fn, ms);
    lwTimers.push(id);
    return id;
  }

  function setRailState({ mic, eq, transcript, queue, badgeCount, ghost }) {
    if (lwRailMic) lwRailMic.classList.toggle("active", Boolean(mic));
    if (lwRailEq) lwRailEq.classList.toggle("active", Boolean(eq));
    if (lwRailTranscript) lwRailTranscript.classList.toggle("active", Boolean(transcript));
    if (lwRailQueue) lwRailQueue.classList.toggle("active", Boolean(queue));
    if (lwRailGhost) lwRailGhost.classList.toggle("active", Boolean(ghost));
    if (lwRailBadge) {
      const count = typeof badgeCount === "number" ? badgeCount : 0;
      lwRailBadge.textContent = String(count);
      lwRailBadge.classList.toggle("zero", count <= 0);
    }
    if (lwCamLed) lwCamLed.classList.toggle("active", Boolean(eq || mic));
  }

  function appendTerminalItem(container, item) {
    if (!container) return;
    if (item.diff) {
      const block = document.createElement("div");
      block.className = "lw-diff-block";
      item.diff.forEach((line) => {
        const row = document.createElement("div");
        row.className = line.kind === "add" ? "lw-diff-add" : "lw-diff-del";
        row.textContent = line.text;
        block.appendChild(row);
      });
      container.appendChild(block);
      return;
    }
    const line = document.createElement("div");
    line.className = `lw-log-line${item.cls ? " " + item.cls : ""}`;
    line.textContent = item.text;
    container.appendChild(line);
  }

  const EXPLAIN_ANSWERS = {
    overview:
      "Refreshes the OAuth token whenever fewer than 15 seconds remain before expiry, avoiding mid-request 401 failures.",
    margin:
      "Subtracting 15_000 ms creates a clock-skew & network-jitter safety buffer so in-flight API requests never arrive with an expired JWT.",
    dedupe:
      "Store the in-flight refresh Promise on the session store and return it to concurrent callers so parallel requests trigger only one refresh.",
  };

  const LW_CHAPTERS = [
    {
      accent: "sky",
      kicker: "Always-On Voice Type & Smart Auto-Submit",
      desc: "Speak naturally into your active agent pane. Bugle transcribes locally, detects when your thought ends with Smart Turn, and presses Enter automatically.",
      menubarApp: "Orca",
      menubarStatus: "Bugle · Listening",
      appTitle: "Orca · acme-web (Claude Code)",
      appBadge: "Active Pane",
      mount() {
        const speech =
          "Run the auth refresh tests and check if token rotation leaks timers.";
        const steps = [
          { cls: "accent", text: "▸ Running vitest src/auth/refresh.test.ts" },
          {
            diff: [
              { kind: "del", text: "- setTimeout(rotateToken, ttlMs);" },
              { kind: "add", text: "+ clearTimeout(activeTimer); activeTimer = setTimeout(rotateToken, ttlMs);" },
            ],
          },
          { cls: "ok", text: "✓ 24/24 tests passing · 0 leaked timers" },
        ];

        lwHud.classList.remove("ghost-on");
        lwLiveDot.className = "lw-live-dot pulsing";
        lwHudTitle.textContent = "Bugle · Voice Type";
        lwHudChip.textContent = "On-Device";
        lwBeam.className = "lw-beam";
        setRailState({ mic: true, eq: true, queue: false, badgeCount: 2, ghost: false });

        lwAppBody.innerHTML = `
          <div class="lw-term-meta">
            <span class="lw-branch-pill">worktree: acme-web · main</span>
            <span id="lw-ch1-state">Receiving dictation…</span>
          </div>
          <div class="lw-prompt-box">
            <span class="lw-prompt-caret">❯</span>
            <span class="lw-prompt-text" id="lw-ch1-prompt"></span>
            <span class="lw-enter-pill" id="lw-ch1-enter">↵ Sent</span>
          </div>
          <div class="lw-log-stack" id="lw-ch1-log"></div>
        `;

        lwHudBody.innerHTML = `
          <div class="lw-hud-quote">
            <span id="lw-ch1-quote"></span><span class="stream-cursor" id="lw-ch1-cursor"></span>
          </div>
          <div class="lw-turn-row">
            <div class="lw-turn-left">
              <svg class="lw-ring" viewBox="0 0 24 24" aria-hidden="true">
                <circle class="lw-ring-track" cx="12" cy="12" r="9.5"></circle>
                <circle class="lw-ring-fill" id="lw-ch1-ring" cx="12" cy="12" r="9.5"></circle>
              </svg>
              <span id="lw-ch1-turn-label">Streaming on-device…</span>
            </div>
            <span class="lw-mini-badge" id="lw-ch1-turn-chip">Smart Turn</span>
          </div>
        `;

        const promptEl = document.getElementById("lw-ch1-prompt");
        const quoteEl = document.getElementById("lw-ch1-quote");
        const cursorEl = document.getElementById("lw-ch1-cursor");
        const ringEl = document.getElementById("lw-ch1-ring");
        const turnLabelEl = document.getElementById("lw-ch1-turn-label");
        const turnChipEl = document.getElementById("lw-ch1-turn-chip");
        const enterEl = document.getElementById("lw-ch1-enter");
        const stateEl = document.getElementById("lw-ch1-state");
        const logEl = document.getElementById("lw-ch1-log");

        if (shouldSimplifyMotion()) {
          promptEl.textContent = speech;
          quoteEl.textContent = speech;
          cursorEl.style.display = "none";
          ringEl.style.strokeDashoffset = "0";
          ringEl.classList.add("done");
          turnLabelEl.textContent = "Auto-submitted to Orca";
          turnChipEl.textContent = "✓ Sent ↵";
          turnChipEl.classList.add("done");
          enterEl.classList.add("visible");
          stateEl.textContent = "Done";
          setRailState({ mic: true, eq: false, queue: false, badgeCount: 2, ghost: false });
          steps.forEach((s) => appendTerminalItem(logEl, s));
          return;
        }

        const words = speech.split(" ");
        const leadMs = 320;
        const wordMs = 155;
        words.forEach((_, idx) => {
          scheduleLw(() => {
            const partial = words.slice(0, idx + 1).join(" ");
            promptEl.textContent = partial;
            quoteEl.textContent = partial;
          }, leadMs + idx * wordMs);
        });

        const speechEnd = leadMs + words.length * wordMs + 320;
        const ringMs = 1150;
        scheduleLw(() => {
          cursorEl.style.display = "none";
          setRailState({ mic: true, eq: false, queue: false, badgeCount: 2, ghost: false });
          turnLabelEl.textContent = "End of thought detected · sending…";
          lwBeam.className = "lw-beam active";
          const ticks = 14;
          for (let i = 1; i <= ticks; i += 1) {
            scheduleLw(() => {
              ringEl.style.strokeDashoffset = (LW_RING_CIRC * (1 - i / ticks)).toFixed(1);
            }, (ringMs / ticks) * i);
          }
        }, speechEnd);

        const submitAt = speechEnd + ringMs + 120;
        scheduleLw(() => {
          ringEl.classList.add("done");
          turnLabelEl.textContent = "Delivered to Orca · acme-web";
          turnChipEl.textContent = "✓ Sent ↵";
          turnChipEl.classList.add("done");
          enterEl.classList.add("visible");
          pulseEnterKey();
          stateEl.textContent = "Agent running…";
          lwHudTitle.textContent = "Bugle · Delivered";
          lwBeam.className = "lw-beam";
        }, submitAt);

        steps.forEach((step, idx) => {
          scheduleLw(() => {
            appendTerminalItem(logEl, step);
            if (idx === steps.length - 1) {
              stateEl.textContent = "Done";
              lwLiveDot.className = "lw-live-dot";
            }
          }, submitAt + 420 + idx * 720);
        });
      },
    },
    {
      accent: "indigo",
      kicker: "Local MCP Context Bridge",
      desc: "Coding agents query Bugle’s local MCP server for your active window, recent screen moments, and call transcripts—no copy-pasting stack traces.",
      menubarApp: "Claude Code",
      menubarStatus: "MCP · 127.0.0.1:38421",
      appTitle: "Claude Code · Local MCP Session",
      appBadge: "MCP Connected",
      mount() {
        const steps = [
          { cls: "mcp", text: "→ bugle.get_current_context()" },
          { cls: "mcp", text: '→ bugle.search_memory({ query: "CORS", minutes: 15 })' },
          { cls: "accent", text: "← Hit: Chrome DevTools (9m ago) · Missing Access-Control-Allow-Origin on /api/v2/events" },
          {
            diff: [
              { kind: "del", text: "- CorsLayer::new().allow_methods([Method::GET])" },
              { kind: "add", text: "+ CorsLayer::new().allow_origin(origin).allow_credentials(true)" },
            ],
          },
          { cls: "ok", text: "✓ Patched server/cors.rs · Verified 200 OK" },
        ];

        lwHud.classList.remove("ghost-on");
        lwLiveDot.className = "lw-live-dot pulsing";
        lwHudTitle.textContent = "Bugle · Local Memory";
        lwHudChip.textContent = "MCP Bridge";
        lwBeam.className = "lw-beam active";
        setRailState({ mic: false, eq: false, queue: false, badgeCount: 2, ghost: false });

        lwAppBody.innerHTML = `
          <div class="lw-term-meta">
            <span class="lw-branch-pill">mcp://127.0.0.1:38421</span>
            <span id="lw-ch2-state">Querying Bugle…</span>
          </div>
          <div class="lw-prompt-box">
            <span class="lw-prompt-caret">❯</span>
            <span class="lw-prompt-text">Fix that CORS error I hit in Chrome ten minutes ago.</span>
            <span class="lw-enter-pill visible">↵ Sent</span>
          </div>
          <div class="lw-log-stack" id="lw-ch2-log"></div>
        `;

        lwHudBody.innerHTML = `
          <div class="lw-mcp-list">
            <div class="lw-mcp-item" id="lw-mcp-hit-chrome">
              <div class="lw-mcp-head">
                <span>🌐 Chrome DevTools</span>
                <span class="lw-mcp-age">9m ago</span>
              </div>
              <div class="lw-mcp-sub">Blocked by CORS policy on /api/v2/events (500)</div>
            </div>
            <div class="lw-mcp-item" id="lw-mcp-hit-code">
              <div class="lw-mcp-head">
                <span>💻 VS Code · server/cors.rs</span>
                <span class="lw-mcp-age">Active</span>
              </div>
              <div class="lw-mcp-sub">CorsLayer::new() route middleware</div>
            </div>
            <div class="lw-mcp-item">
              <div class="lw-mcp-head">
                <span>🎙️ Meet · Sprint Sync</span>
                <span class="lw-mcp-age">14m ago</span>
              </div>
              <div class="lw-mcp-sub">Local SQLite FTS · 0 cloud uploads</div>
            </div>
          </div>
        `;

        const logEl = document.getElementById("lw-ch2-log");
        const stateEl = document.getElementById("lw-ch2-state");
        const chromeCard = document.getElementById("lw-mcp-hit-chrome");
        const codeCard = document.getElementById("lw-mcp-hit-code");

        if (shouldSimplifyMotion()) {
          chromeCard.classList.add("hit");
          codeCard.classList.add("hit");
          stateEl.textContent = "Patched & Verified";
          lwBeam.className = "lw-beam";
          steps.forEach((s) => appendTerminalItem(logEl, s));
          return;
        }

        steps.forEach((step, idx) => {
          scheduleLw(() => {
            appendTerminalItem(logEl, step);
            if (idx === 0) codeCard.classList.add("hit");
            if (idx === 1 || idx === 2) chromeCard.classList.add("hit");
            if (idx === steps.length - 1) {
              stateEl.textContent = "Patched & Verified";
              lwBeam.className = "lw-beam";
              lwLiveDot.className = "lw-live-dot";
            }
          }, 340 + idx * 620);
        });
      },
    },
    {
      accent: "amber",
      kicker: "Attention Queue & Parallel Agent Triage",
      desc: "Run multiple worktrees in parallel. Blocked or finished agents surface on Bugle’s rail badge—click Approve below to watch Auto-next jump to the next thread.",
      menubarApp: "Orca",
      menubarStatus: "2 threads waiting",
      appTitle: "Orca · Parallel Worktrees",
      appBadge: "Interactive",
      mount() {
        lwHud.classList.remove("ghost-on");
        lwLiveDot.className = "lw-live-dot pulsing";
        lwHudTitle.textContent = "Bugle · Attention Queue";
        lwHudChip.textContent = "Auto-next";
        lwBeam.className = "lw-beam";

        const items = [
          {
            id: "acme-web",
            title: "acme-web · ENG-335",
            kind: "blocked",
            statusLabel: "Blocked",
            msg: "Waiting for approval to run dry-run DB migration before applying schema.",
            cta: "Approve dry-run",
            ctaClass: "",
            doneMsg: "Dry-run approved · migration verified cleanly.",
            resolved: false,
          },
          {
            id: "acme-cli",
            title: "acme-cli · PR #142",
            kind: "ready",
            statusLabel: "Ready",
            msg: "18/18 unit tests passed. Ready to open pull request with changelog.",
            cta: "Open PR #142",
            ctaClass: "sky",
            doneMsg: "Draft PR #142 opened with verification summary.",
            resolved: false,
          },
        ];
        let focusedId = "acme-web";

        function renderQueueChapter() {
          const remaining = items.filter((it) => !it.resolved).length;
          setRailState({ mic: false, eq: false, queue: true, badgeCount: remaining, ghost: false });
          if (lwMenubarStatusText) {
            lwMenubarStatusText.textContent =
              remaining > 0 ? `${remaining} thread${remaining === 1 ? "" : "s"} waiting` : "Inbox clear · 0 waiting";
          }

          lwAppBody.innerHTML = `
            <div class="lw-worktree-grid">
              ${items
                .map((it) => {
                  const cardCls = it.resolved
                    ? "lw-wt-card resolved"
                    : it.id === focusedId
                      ? "lw-wt-card focused"
                      : "lw-wt-card";
                  const pillCls = it.resolved ? "done" : it.kind;
                  const pillTxt = it.resolved ? "✓ Resolved" : it.statusLabel;
                  return `
                    <div class="${cardCls}" data-wt-card="${it.id}">
                      <div class="lw-wt-top">
                        <span class="lw-wt-name">${it.title}</span>
                        <span class="lw-status-pill ${pillCls}">${pillTxt}</span>
                      </div>
                      <div class="lw-wt-msg">${it.resolved ? it.doneMsg : it.msg}</div>
                      <div class="lw-wt-actions">
                        <span class="lw-mcp-age">${it.resolved ? "Auto-next advanced" : "Try clicking →"}</span>
                        <button
                          type="button"
                          class="lw-action-btn ${it.ctaClass}"
                          data-wt-resolve="${it.id}"
                          ${it.resolved ? "disabled" : ""}
                        >
                          ${it.resolved ? "✓ Done" : it.cta}
                        </button>
                      </div>
                    </div>
                  `;
                })
                .join("")}
            </div>
          `;

          lwHudBody.innerHTML = `
            <div class="lw-mcp-list">
              ${items
                .map((it) => {
                  const cls = it.resolved
                    ? "lw-queue-item done"
                    : it.id === focusedId
                      ? "lw-queue-item active"
                      : "lw-queue-item";
                  return `
                    <button type="button" class="${cls}" data-queue-focus="${it.id}">
                      <div class="lw-mcp-head">
                        <span>${it.title}</span>
                        <span class="lw-mcp-age">${it.resolved ? "✓" : it.statusLabel}</span>
                      </div>
                      <div class="lw-mcp-sub">${it.resolved ? it.doneMsg : it.msg}</div>
                    </button>
                  `;
                })
                .join("")}
            </div>
            <div class="lw-queue-foot">
              <span>${remaining > 0 ? `${remaining} waiting across Orca` : "All caught up!"}</span>
              <span class="lw-auto-next-pill">Auto-next ON</span>
            </div>
          `;

          lwAppBody.querySelectorAll("[data-wt-resolve]").forEach((btn) => {
            btn.addEventListener("click", () => {
              const target = items.find((it) => it.id === btn.dataset.wtResolve);
              if (!target || target.resolved) return;
              target.resolved = true;
              const nextOpen = items.find((it) => !it.resolved);
              if (nextOpen) focusedId = nextOpen.id;
              lwBeam.className = "lw-beam active";
              pulseEnterKey();
              scheduleLw(() => {
                lwBeam.className = "lw-beam";
              }, 700);
              renderQueueChapter();
            });
          });

          lwHudBody.querySelectorAll("[data-queue-focus]").forEach((btn) => {
            btn.addEventListener("click", () => {
              focusedId = btn.dataset.queueFocus;
              renderQueueChapter();
            });
          });
        }

        renderQueueChapter();
      },
    },
    {
      accent: "purple",
      kicker: "Highlight-to-Explain Anywhere",
      desc: "Highlight any unfamiliar code, error, or doc paragraph in any app. Click the floating ✨ Explain pill—or try the follow-up chips below—for instant local answers.",
      menubarApp: "VS Code",
      menubarStatus: "Bugle · Selection Ready",
      appTitle: "VS Code · src/auth.ts",
      appBadge: "4 lines selected",
      mount() {
        lwHud.classList.remove("ghost-on");
        lwLiveDot.className = "lw-live-dot";
        lwHudTitle.textContent = "Bugle · Explain";
        lwHudChip.textContent = "Local LLM";
        lwBeam.className = "lw-beam";
        setRailState({ mic: false, eq: false, queue: false, badgeCount: 2, ghost: false });

        lwAppBody.innerHTML = `
          <div class="lw-code-wrap">
            <div class="lw-code-line"><span class="lw-ln">1</span><span><span class="lw-kw">export async function</span> <span class="lw-fn">ensureFreshToken</span>(session) {</span></div>
            <div class="lw-code-line selected"><span class="lw-ln">2</span><span>  <span class="lw-kw">const</span> skewMs = <span class="lw-num">15_000</span>;</span></div>
            <div class="lw-code-line selected"><span class="lw-ln">3</span><span>  <span class="lw-kw">if</span> (Date.now() &gt;= session.expiresAt - skewMs) {</span></div>
            <div class="lw-code-line selected"><span class="lw-ln">4</span><span>    <span class="lw-kw">return</span> <span class="lw-fn">refreshOAuthToken</span>(session.refreshToken);</span></div>
            <div class="lw-code-line selected lw-code-line-end">
              <span class="lw-ln">5</span><span>  }</span>
              <button type="button" class="lw-explain-trigger" id="lw-explain-btn">✨ Explain</button>
            </div>
            <div class="lw-code-line"><span class="lw-ln">6</span><span>  <span class="lw-kw">return</span> session.accessToken; <span class="lw-cm">// still fresh</span></span></div>
            <div class="lw-code-line"><span class="lw-ln">7</span><span>}</span></div>
          </div>

          <div class="lw-explain-popover" id="lw-explain-pop">
            <div class="lw-explain-title">
              <span>✨ Bugle Explain · On-Device</span>
              <span class="lw-mcp-age">0 bytes uploaded</span>
            </div>
            <p class="lw-explain-text" id="lw-explain-answer">${EXPLAIN_ANSWERS.overview}</p>
            <div class="lw-chip-row">
              <button type="button" class="lw-followup-chip active" data-exp="overview">Overview</button>
              <button type="button" class="lw-followup-chip" data-exp="margin">Why 15_000ms?</button>
              <button type="button" class="lw-followup-chip" data-exp="dedupe">How to deduplicate?</button>
            </div>
          </div>
        `;

        lwHudBody.innerHTML = `
          <div class="lw-mcp-item hit">
            <div class="lw-mcp-head">
              <span>Selection Context</span>
              <span class="lw-mcp-age">VS Code</span>
            </div>
            <div class="lw-mcp-sub">src/auth.ts · lines 2–5 · ensureFreshToken()</div>
          </div>
          <div class="lw-mcp-item">
            <div class="lw-mcp-head">
              <span>Privacy Boundary</span>
              <span class="lw-mcp-age">Local</span>
            </div>
            <div class="lw-mcp-sub">Answered on-device without leaving your computer—or switch to your own API key anytime.</div>
          </div>
        `;

        const pop = document.getElementById("lw-explain-pop");
        const explainBtn = document.getElementById("lw-explain-btn");
        const answerEl = document.getElementById("lw-explain-answer");
        const chips = Array.from(lwAppBody.querySelectorAll("[data-exp]"));

        function openPopover() {
          if (pop) pop.classList.add("open");
        }

        if (explainBtn) {
          explainBtn.addEventListener("click", () => {
            openPopover();
          });
        }

        chips.forEach((chip) => {
          chip.addEventListener("click", () => {
            openPopover();
            const key = chip.dataset.exp;
            if (answerEl && EXPLAIN_ANSWERS[key]) {
              answerEl.textContent = EXPLAIN_ANSWERS[key];
            }
            chips.forEach((c) => c.classList.toggle("active", c === chip));
          });
        });

        if (shouldSimplifyMotion()) {
          openPopover();
        } else {
          scheduleLw(openPopover, 260);
        }
      },
    },
    {
      accent: "emerald",
      kicker: "Live Call Copilot & Ghost Mode",
      desc: "Private on-device call transcripts and prompts—no meeting bots, hidden from screen share. Toggle Ghost on the rail to test.",
      menubarApp: "Google Meet",
      menubarStatus: "Ghost Mode · Hidden",
      appTitle: "Google Meet · Sprint Sync",
      appBadge: "No Bot Joined",
      mount() {
        let activeTab = "ask";

        function renderCallChapter() {
          lwHud.classList.toggle("ghost-on", lwGhostEnabled);
          lwLiveDot.className = "lw-live-dot pulsing";
          lwHudTitle.textContent = lwGhostEnabled ? "Bugle · Ghost Copilot" : "Bugle · Live Call";
          lwHudChip.textContent = lwGhostEnabled ? "Hidden" : "Visible";
          lwBeam.className = "lw-beam";
          setRailState({
            mic: false,
            eq: true,
            transcript: true,
            queue: false,
            badgeCount: 2,
            ghost: lwGhostEnabled,
          });
          if (lwMenubarStatusText) {
            lwMenubarStatusText.textContent = lwGhostEnabled
              ? "Ghost Mode · Hidden"
              : "Live Call · Visible";
          }

          lwAppBody.innerHTML = `
            <div class="lw-meet-grid">
              <div class="lw-meet-tile speaking">
                <div class="lw-avatar a">AC</div>
                <div>
                  <div class="lw-meet-name">Alice</div>
                  <div class="lw-meet-role">Speaking…</div>
                </div>
              </div>
              <div class="lw-meet-tile">
                <div class="lw-avatar b">ST</div>
                <div>
                  <div class="lw-meet-name">Sam</div>
                  <div class="lw-meet-role">Backend</div>
                </div>
              </div>
              <div class="lw-meet-tile">
                <div class="lw-avatar c">YO</div>
                <div>
                  <div class="lw-meet-name">You</div>
                  <div class="lw-meet-role">Presenting</div>
                </div>
              </div>
            </div>
            <div class="lw-meet-bar">
              <span>${
                lwGhostEnabled
                  ? "🟢 Sharing screen · Bugle hidden from capture"
                  : "⚠️ Sharing screen · Click Ghost on rail to hide"
              }</span>
            </div>
          `;

          const cardHtml =
            activeTab === "ask"
              ? "“Gate the streaming fallback behind a local setting before Friday?”"
              : "• Target: lower cold-start latency by Friday<br>• Action: ship local streaming flag today";

          lwHudBody.innerHTML = `
            <div class="lw-spk-line"><span class="lw-spk-tag">Alice:</span>Can we cut cold-start latency before Friday?</div>
            <div class="lw-call-tabs">
              <button type="button" class="lw-call-tab ${activeTab === "ask" ? "active" : ""}" data-call-tab="ask">What to Ask</button>
              <button type="button" class="lw-call-tab ${activeTab === "recap" ? "active" : ""}" data-call-tab="recap">Recap</button>
            </div>
            <div class="lw-call-card">${cardHtml}</div>
          `;

          lwHudBody.querySelectorAll("[data-call-tab]").forEach((btn) => {
            btn.addEventListener("click", () => {
              activeTab = btn.dataset.callTab;
              renderCallChapter();
            });
          });
        }

        renderCallChapter();
      },
    },
  ];

  function activateChapter(index) {
    if (!lwShell || !lwAppBody || !lwHudBody) return;
    clearLwTimers();
    const total = LW_CHAPTERS.length;
    lwActiveIdx = ((index % total) + total) % total;
    const ch = LW_CHAPTERS[lwActiveIdx];

    lwShell.dataset.accent = ch.accent;
    lwChapterBtns.forEach((btn, idx) => {
      const isCurrent = idx === lwActiveIdx;
      btn.classList.toggle("active", isCurrent);
      btn.setAttribute("aria-selected", isCurrent ? "true" : "false");
      if (isCurrent && isCompactViewport()) {
        const track = btn.parentElement;
        if (track && track.scrollWidth > track.clientWidth) {
          const targetLeft = Math.max(
            0,
            btn.offsetLeft - (track.clientWidth - btn.offsetWidth) / 2
          );
          track.scrollTo({ left: targetLeft, behavior: "smooth" });
        }
      }
    });

    if (lwMenubarApp) lwMenubarApp.textContent = ch.menubarApp;
    if (lwMenubarStatusText) lwMenubarStatusText.textContent = ch.menubarStatus;
    if (lwAppTitle) lwAppTitle.textContent = ch.appTitle;
    if (lwAppBadge) lwAppBadge.textContent = ch.appBadge;
    if (lwStepCounter) {
      lwStepCounter.textContent = `0${lwActiveIdx + 1} / 0${total}`;
    }
    if (lwStoryKicker) lwStoryKicker.textContent = ch.kicker;
    if (lwStoryDesc) lwStoryDesc.textContent = ch.desc;

    if (lwDesktop && !shouldSimplifyMotion()) {
      lwDesktop.classList.add("switching");
      lwMountRaf = window.requestAnimationFrame(() => {
        lwMountRaf = null;
        ch.mount();
        scheduleLw(() => {
          lwDesktop.classList.remove("switching");
        }, 45);
      });
    } else {
      ch.mount();
    }
  }

  lwChapterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      lwStartedOnce = true;
      activateChapter(Number(btn.dataset.lwStep || 0));
    });
  });

  if (lwPrevBtn) {
    lwPrevBtn.addEventListener("click", () => {
      lwStartedOnce = true;
      activateChapter(lwActiveIdx - 1);
    });
  }

  if (lwNextBtn) {
    lwNextBtn.addEventListener("click", () => {
      lwStartedOnce = true;
      activateChapter(lwActiveIdx + 1);
    });
  }

  if (lwRailMic) {
    lwRailMic.addEventListener("click", () => {
      lwStartedOnce = true;
      activateChapter(0);
    });
  }

  if (lwRailTranscript) {
    lwRailTranscript.addEventListener("click", () => {
      lwStartedOnce = true;
      activateChapter(4);
    });
  }

  if (lwRailQueue) {
    lwRailQueue.addEventListener("click", () => {
      lwStartedOnce = true;
      activateChapter(2);
    });
  }

  if (lwRailGhost) {
    lwRailGhost.addEventListener("click", () => {
      lwStartedOnce = true;
      if (lwActiveIdx === 4) {
        lwGhostEnabled = !lwGhostEnabled;
        activateChapter(4);
      } else {
        lwGhostEnabled = true;
        activateChapter(4);
      }
    });
  }

  if (lwShell) {
    lwShell.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight") {
        event.preventDefault();
        lwStartedOnce = true;
        activateChapter(lwActiveIdx + 1);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        lwStartedOnce = true;
        activateChapter(lwActiveIdx - 1);
      }
    });
  }

  const wfSection = document.getElementById("workflow");
  if (lwAppBody && lwHudBody) {
    // Render Chapter 0 chrome immediately so the laptop screen is never blank pre-scroll
    lwAppBody.innerHTML = `
      <div class="lw-term-meta">
        <span class="lw-branch-pill">worktree: acme-web · main</span>
        <span>Ready for dictation</span>
      </div>
      <div class="lw-prompt-box">
        <span class="lw-prompt-caret">❯</span>
        <span class="lw-prompt-text"></span>
      </div>
    `;
    lwHudBody.innerHTML = `
      <div class="lw-hud-quote">
        <span class="stream-cursor"></span>
      </div>
      <div class="lw-turn-row">
        <div class="lw-turn-left">
          <svg class="lw-ring" viewBox="0 0 24 24" aria-hidden="true">
            <circle class="lw-ring-track" cx="12" cy="12" r="9.5"></circle>
            <circle class="lw-ring-fill" cx="12" cy="12" r="9.5"></circle>
          </svg>
          <span>Voice gate armed · on-device</span>
        </div>
        <span class="lw-mini-badge">Smart Turn</span>
      </div>
    `;
  }
  // Drive 3D laptop lid angle continuously from scroll position
  window.addEventListener("scroll", scheduleLaptopScroll, { passive: true });
  window.addEventListener("resize", scheduleLaptopScroll, { passive: true });
  updateLaptopScroll();

  // ---------------------------------------------------------------------------
  // 3. OS Auto-Detection & Live GitHub Releases Binary Resolver
  // ---------------------------------------------------------------------------
  function detectVisitorPlatform() {
    const ua = navigator.userAgent || "";
    const plat = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
    const combined = `${ua} ${plat}`.toLowerCase();

    if (combined.includes("win")) return "windows";
    if (combined.includes("linux") && !combined.includes("android")) return "linux";
    return "macos";
  }

  const detectedOs = detectVisitorPlatform();
  const heroBtn = document.getElementById("hero-download-btn");
  const heroLabel = document.getElementById("hero-download-label");
  const heroExt = document.getElementById("hero-download-ext");
  const heroSub = document.getElementById("hero-download-sub");
  const versionPill = document.getElementById("release-version-pill");
  const releaseStatusText = document.getElementById("release-status-text");

  const cardMap = {
    macos: document.getElementById("dl-card-macos"),
    windows: document.getElementById("dl-card-windows"),
    linux: document.getElementById("dl-card-linux"),
  };

  Object.entries(cardMap).forEach(([os, card]) => {
    if (!card) return;
    card.classList.toggle("recommended", os === detectedOs);
    const primaryBtn = card.querySelector(".dl-actions .btn");
    if (primaryBtn) {
      primaryBtn.classList.toggle("btn-primary", os === detectedOs);
      primaryBtn.classList.toggle("btn-subtle", os !== detectedOs);
    }
  });

  const HERO_DEFAULTS = {
    macos: {
      label: "Install on macOS",
      ext: "",
      sub: "macOS 13+ · Apple Silicon",
    },
    windows: {
      label: "Download for Windows",
      ext: ".exe",
      sub: "Windows 10 / 11 (64-bit)",
    },
    linux: {
      label: "Download for Linux",
      ext: ".AppImage",
      sub: "Linux x64 · X11 & Wayland",
    },
  };

  const heroMeta = HERO_DEFAULTS[detectedOs];
  if (heroLabel) heroLabel.textContent = heroMeta.label;
  if (heroExt) heroExt.textContent = heroMeta.ext;
  if (heroSub) heroSub.textContent = heroMeta.sub;
  if (heroBtn && detectedOs === "macos") {
    heroBtn.href = "#download";
  }

  function findAsset(assets, patterns) {
    for (const pattern of patterns) {
      const hit = assets.find((a) => pattern.test(a.name));
      if (hit && hit.browser_download_url) return hit;
    }
    return null;
  }

  function setLink(id, asset) {
    const el = document.getElementById(id);
    if (!el) return;
    el.href = asset ? asset.browser_download_url : RELEASES_FALLBACK;
  }

  async function hydrateLatestRelease() {
    try {
      const res = await fetch(RELEASES_API, {
        headers: { Accept: "application/vnd.github+json" },
      });
      if (!res.ok) return;
      const release = await res.json();
      const tag = release.tag_name;
      const assets = Array.isArray(release.assets) ? release.assets : [];

      if (tag && versionPill) {
        versionPill.textContent = tag;
      }

      const macArm = findAsset(assets, [/aarch64.*\.dmg$/i, /arm64.*\.dmg$/i, /universal.*\.dmg$/i, /\.dmg$/i]);
      const winExe = findAsset(assets, [/setup\.exe$/i, /\.exe$/i]);
      const linuxAppImage = findAsset(assets, [/\.AppImage$/i]);
      const linuxDeb = findAsset(assets, [/\.deb$/i]);

      setLink("dl-mac-arm", macArm);
      setLink("dl-win-exe", winExe);
      setLink("dl-linux-appimage", linuxAppImage);
      setLink("dl-linux-deb", linuxDeb);

      const heroAsset =
        detectedOs === "windows"
          ? winExe
          : detectedOs === "linux"
            ? linuxAppImage || linuxDeb
            : null;

      if (heroBtn) {
        heroBtn.href =
          detectedOs === "macos"
            ? "#download"
            : heroAsset
              ? heroAsset.browser_download_url
              : release.html_url || RELEASES_FALLBACK;
      }

      if (releaseStatusText && tag) {
        releaseStatusText.textContent = `Latest release ${tag} · Direct binary downloads served from GitHub Releases.`;
      }
    } catch {
      // Offline or rate-limited: fallback links already point cleanly to GitHub Releases.
    }
  }

  function initDownloadToast() {
    const toast = document.getElementById("dl-download-toast");
    const closeBtn = document.getElementById("dl-toast-close");
    const titleEl = document.getElementById("dl-toast-title");
    const bodyEl = document.getElementById("dl-toast-body");
    const cmdWrap = document.getElementById("dl-toast-cmd-wrap");
    const cmdEl = document.getElementById("dl-toast-cmd");
    if (!toast || !titleEl || !bodyEl || !cmdWrap || !cmdEl) return;

    function showToast(os) {
      if (os === "macos") {
        titleEl.textContent = "Opening Bugle on macOS (unsigned alpha)";
        bodyEl.innerHTML =
          'Drag <strong>Bugle.app</strong> into Applications first. If macOS says <em>&ldquo;damaged and can&rsquo;t be opened&rdquo;</em>, run once in Terminal:';
        cmdEl.textContent = 'xattr -cr "/Applications/Bugle.app"';
        cmdWrap.hidden = false;
        toast.hidden = false;
      } else if (os === "windows") {
        titleEl.textContent = "Opening Bugle on Windows (unsigned alpha)";
        bodyEl.innerHTML =
          'If Windows SmartScreen appears when launching the installer, click <strong>More info &rarr; Run anyway</strong>.';
        cmdWrap.hidden = true;
        toast.hidden = false;
      }
    }

    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        toast.hidden = true;
      });
    }

    const macArmBtn = document.getElementById("dl-mac-arm");
    if (macArmBtn) {
      macArmBtn.addEventListener("click", () => showToast("macos"));
    }

    const winExeBtn = document.getElementById("dl-win-exe");
    if (winExeBtn) {
      winExeBtn.addEventListener("click", () => showToast("windows"));
    }

    if (heroBtn && detectedOs === "windows") {
      heroBtn.addEventListener("click", () => showToast("windows"));
    }
  }

  initDownloadToast();

  // ---------------------------------------------------------------------------
  // 3. Mouse Spotlight Glow on Cards + Scroll Reveal + Copy Buttons
  // ---------------------------------------------------------------------------
  document.querySelectorAll("[data-spotlight]").forEach((card) => {
    card.addEventListener("pointermove", (e) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${e.clientX - rect.left}px`);
      card.style.setProperty("--my", `${e.clientY - rect.top}px`);
    });
  });

  const revealEls = Array.from(document.querySelectorAll("[data-reveal]"));
  if (
    "IntersectionObserver" in window &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches &&
    !window.matchMedia("(max-width: 768px)").matches
  ) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("revealed");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -30px 0px" }
    );
    revealEls.forEach((el, idx) => {
      el.style.transitionDelay = `${(idx % 3) * 65}ms`;
      observer.observe(el);
    });
  } else {
    revealEls.forEach((el) => el.classList.add("revealed"));
  }

  document.querySelectorAll("[data-copy-target], [data-copy-text]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const literalText = btn.getAttribute("data-copy-text");
      const targetId = btn.getAttribute("data-copy-target");
      const el = targetId ? document.getElementById(targetId) : null;
      const text = literalText !== null ? literalText : el ? el.textContent.trim() : "";
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        const prev = btn.textContent;
        btn.textContent = "Copied";
        btn.classList.add("copied");
        window.setTimeout(() => {
          btn.textContent = prev;
          btn.classList.remove("copied");
        }, 1600);
      } catch {
        // Ignore when clipboard is unavailable
      }
    });
  });

  // ---------------------------------------------------------------------------
  // 4. Circular Ring-Buffer & Local MCP Loop Animation (#features)
  //    One calm story: Write enters from left -> slot advances clockwise & old
  //    slots fade/overwrite -> Agents tap newest slice out right over 127.0.0.1
  // ---------------------------------------------------------------------------
  function initRingLoopDiagram() {
    const stage = document.getElementById("ring-loop-stage");
    if (!stage) return;

    const slots = Array.from(stage.querySelectorAll(".ring-slot"));
    const ioButtons = Array.from(stage.querySelectorAll(".ring-io-item[data-ring-phase]"));
    const pointerEl = document.getElementById("ring-head-pointer");
    const conduitIn = document.getElementById("ring-conduit-in");
    const conduitOut = document.getElementById("ring-conduit-out");
    const kickerEl = document.getElementById("ring-core-kicker");
    const titleEl = document.getElementById("ring-core-title");
    const detailEl = document.getElementById("ring-core-detail");
    const metaEl = document.getElementById("ring-core-meta");
    if (slots.length === 0) return;

    // 4 clear repeating beats around the 12-slot circle:
    // Screen Write -> Call Write -> MCP Read -> Auto-Prune (oldest overwritten)
    const BEATS = [
      {
        phase: "capture",
        conduit: "in",
        kicker: "Local Ring Buffer",
        isMcp: false,
        title: "Screen saved",
        detail: "Chrome · 401 on /api/auth",
      },
      {
        phase: "audio",
        conduit: "in",
        kicker: "Local Ring Buffer",
        isMcp: false,
        title: "Call noted",
        detail: "Meet · “ship beta Friday”",
      },
      {
        phase: "mcp",
        conduit: "out",
        kicker: "MCP Read · 127.0.0.1",
        isMcp: true,
        title: "Agent queried",
        detail: "Claude Code ← last 5m",
      },
      {
        phase: "prune",
        conduit: "in",
        kicker: "Fixed-Size Ring",
        isMcp: false,
        title: "Oldest pruned",
        detail: "Slot overwritten locally",
      },
    ];

    const reducedMotion =
      window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
      window.matchMedia("(max-width: 768px)").matches;

    let stepCount = 0;
    let head = reducedMotion ? 2 : 0;
    let beatIdx = reducedMotion ? 2 : 0;
    let tickTimer = null;
    let resumeTimer = null;

    function fireConduit(el) {
      if (!el || reducedMotion) return;
      el.classList.remove("firing");
      void el.offsetWidth;
      el.classList.add("firing");
    }

    function renderRing(headIdx, beat, pulse) {
      stage.dataset.activePhase = beat.phase;

      if (pointerEl) {
        pointerEl.style.setProperty("--head-deg", `${stepCount * 30}deg`);
      }

      slots.forEach((slotEl, idx) => {
        const age = (headIdx - idx + slots.length) % slots.length;
        slotEl.classList.remove("is-head", "is-warm", "is-mcp-slice", "is-aging");

        if (beat.isMcp && age <= 2) {
          // Highlight the recent 3-slot slice being served over Local MCP
          slotEl.classList.add("is-mcp-slice");
          slotEl.style.strokeOpacity = (1 - age * 0.16).toFixed(2);
        } else if (age === 0) {
          slotEl.classList.add("is-head");
          slotEl.style.strokeOpacity = "1";
        } else if (age <= 7) {
          slotEl.classList.add("is-warm");
          const opacity = Math.max(0.18, 0.78 - age * 0.085);
          slotEl.style.strokeOpacity = opacity.toFixed(2);
        } else {
          slotEl.classList.add("is-aging");
          slotEl.style.strokeOpacity = "0.1";
        }
      });

      ioButtons.forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.ringPhase === beat.phase);
      });

      if (kickerEl) {
        kickerEl.textContent = beat.kicker;
        kickerEl.classList.toggle("is-mcp", beat.isMcp);
      }
      if (titleEl) titleEl.textContent = beat.title;
      if (detailEl) detailEl.textContent = beat.detail;
      if (metaEl) {
        metaEl.textContent = beat.isMcp
          ? "Read last 3 slots · Local"
          : `Slot ${headIdx + 1} / 12 · On-Device`;
      }

      if (pulse) {
        if (beat.conduit === "out") {
          fireConduit(conduitOut);
        } else {
          fireConduit(conduitIn);
        }
      }
    }

    function startLoop() {
      if (reducedMotion || tickTimer !== null) return;
      tickTimer = window.setInterval(() => {
        beatIdx = (beatIdx + 1) % BEATS.length;
        const beat = BEATS[beatIdx];
        if (!beat.isMcp) {
          stepCount += 1;
          head = stepCount % slots.length;
        }
        renderRing(head, beat, true);
      }, 1550);
    }

    function stopLoop() {
      if (tickTimer !== null) {
        window.clearInterval(tickTimer);
        tickTimer = null;
      }
    }

    ioButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.ringPhase;
        const targetIdx = BEATS.findIndex((b) => b.phase === key);
        if (targetIdx === -1) return;
        beatIdx = targetIdx;
        const beat = BEATS[beatIdx];
        if (!beat.isMcp) {
          stepCount += 1;
          head = stepCount % slots.length;
        }
        renderRing(head, beat, true);
        if (!reducedMotion) {
          stopLoop();
          if (resumeTimer !== null) window.clearTimeout(resumeTimer);
          resumeTimer = window.setTimeout(() => {
            resumeTimer = null;
            startLoop();
          }, 4800);
        }
      });
    });

    renderRing(head, BEATS[beatIdx], false);
    startLoop();
  }

  activateScene("agents", false);
  initRingLoopDiagram();
  void hydrateLatestRelease();
})();
