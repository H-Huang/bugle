(() => {
  const REPO = "H-Huang/computer-hud";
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
  let flowAutoEnabled = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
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
  // 2. Predetermined Interactive Voice-to-Agent Workflow Showcase
  // ---------------------------------------------------------------------------
  const WORKFLOW_ORDER = ["ui-polish", "dashcam-fix", "switch-submit"];

  const WORKFLOWS = {
    "ui-polish": {
      latency: "136 ms · Metal",
      targetBadge: "⌨ Orca · Claude Code",
      agentTitle: "Orca · Claude Code (checkout-ui)",
      browserUrl: "localhost:3000/checkout",
      speech:
        "Make the checkout button emerald with a loading spinner and add Apple Pay underneath.",
      turnMode: "smart-turn",
      turnLabel: "Smart Turn · Auto-submitting to Orca…",
      turnChip: "Smart Turn",
      toastText: "HMR updated · CheckoutCard.tsx",
      agentSteps: [
        { cls: "accent", text: "▸ Reading src/components/CheckoutCard.tsx" },
        { cls: "", text: "▸ Updating primary CTA to emerald gradient + spinner + Apple Pay" },
        {
          diff: [
            { kind: "del", text: "- <button className=\"bg-slate-700\">Pay $49.00</button>" },
            { kind: "add", text: "+ <button className=\"bg-emerald-500\"><Spinner /> Processing $49.00…</button>" },
            { kind: "add", text: "+ <ApplePayButton amount={4900} />" },
          ],
        },
        { cls: "ok", text: "✓ Typecheck & Vite HMR applied in 340 ms" },
      ],
      renderBrowserInitial: () => `
        <div class="mock-checkout-card">
          <div class="mock-checkout-top">
            <div>
              <div class="mock-plan-name">Computer HUD Pro Kit</div>
              <div class="mock-plan-sub">Illustrative local preview</div>
            </div>
            <div class="mock-price">$49.00</div>
          </div>
          <div class="mock-field">
            <span>•••• •••• •••• 4242</span>
            <span>12/28</span>
          </div>
          <div class="mock-pay-btn" id="wf-mock-pay-btn">
            <span class="mock-spinner" aria-hidden="true"></span>
            <span id="wf-mock-pay-label">Pay $49.00</span>
          </div>
          <div class="mock-apple-pay" id="wf-mock-apple-pay"> Pay</div>
        </div>
      `,
      applyBrowserUpdate: () => {
        const payBtn = document.getElementById("wf-mock-pay-btn");
        const payLabel = document.getElementById("wf-mock-pay-label");
        const applePay = document.getElementById("wf-mock-apple-pay");
        if (payBtn) payBtn.classList.add("emerald");
        if (payLabel) payLabel.textContent = "Processing $49.00…";
        if (applePay) applePay.classList.add("visible");
      },
    },
    "dashcam-fix": {
      latency: "118 ms · Metal",
      targetBadge: "🔌 Claude Code · MCP Bridge",
      agentTitle: "Claude Code · Local MCP (127.0.0.1:38421)",
      browserUrl: "app.local/dashboard/events",
      speech: "Fix that CORS header error I hit in Chrome ten minutes ago.",
      turnMode: "smart-turn",
      turnLabel: "Smart Turn · Auto-submitting to Claude Code…",
      turnChip: "Smart Turn",
      toastText: "200 OK · Live event stream restored",
      agentSteps: [
        { cls: "mcp", text: "→ mcp.search_memory({ query: \"CORS header error\", minutes: 15 })" },
        { cls: "accent", text: "← Hit: Chrome DevTools (9m ago) · Missing Access-Control-Allow-Origin on /api/v2/events" },
        {
          diff: [
            { kind: "del", text: "- CorsLayer::new().allow_methods([Method::GET])" },
            { kind: "add", text: "+ CorsLayer::new().allow_origin(origin).allow_credentials(true)" },
          ],
        },
        { cls: "ok", text: "✓ Patched server/cors.rs · Verified 200 OK" },
      ],
      renderBrowserInitial: () => `
        <div class="mock-dash">
          <div class="mock-dash-banner" id="wf-mock-cors-banner">
            <span id="wf-mock-cors-msg">Blocked by CORS policy: missing Access-Control-Allow-Origin</span>
            <span class="mock-status-code" id="wf-mock-cors-code">500 ERR</span>
          </div>
          <div class="mock-dash-kpis">
            <div class="mock-kpi">
              <div class="mock-kpi-label">Active Streams</div>
              <div class="mock-kpi-val" id="wf-mock-kpi-streams">0</div>
            </div>
            <div class="mock-kpi">
              <div class="mock-kpi-label">API Latency</div>
              <div class="mock-kpi-val" id="wf-mock-kpi-lat">—</div>
            </div>
            <div class="mock-kpi">
              <div class="mock-kpi-label">Success Rate</div>
              <div class="mock-kpi-val" id="wf-mock-kpi-rate">0.0%</div>
            </div>
          </div>
          <div class="mock-chart-box">
            <div class="mock-kpi-label">Events / sec (illustrative)</div>
            <div class="mock-bars" id="wf-mock-bars">
              <span></span><span></span><span></span><span></span><span></span><span></span><span></span>
            </div>
          </div>
        </div>
      `,
      applyBrowserUpdate: () => {
        const banner = document.getElementById("wf-mock-cors-banner");
        const msg = document.getElementById("wf-mock-cors-msg");
        const code = document.getElementById("wf-mock-cors-code");
        const streams = document.getElementById("wf-mock-kpi-streams");
        const lat = document.getElementById("wf-mock-kpi-lat");
        const rate = document.getElementById("wf-mock-kpi-rate");
        const bars = document.getElementById("wf-mock-bars");
        if (banner) banner.classList.add("ok");
        if (msg) msg.textContent = "CORS verified · /api/v2/events streaming live";
        if (code) code.textContent = "200 OK";
        if (streams) streams.textContent = "1,284";
        if (lat) lat.textContent = "14 ms";
        if (rate) rate.textContent = "99.98%";
        if (bars) bars.classList.add("live");
      },
    },
    "switch-submit": {
      latency: "129 ms · Metal",
      targetBadge: "⌨ Orca Pane #2 · Background",
      agentTitle: "Orca Pane #2 · Background Agent",
      browserUrl: "github.com/H-Huang/computer-hud/pull/42",
      speech:
        "Summarize Alex's retention feedback from our Meet call and open a PR checklist.",
      turnMode: "switch",
      turnLabel: "⌘Tab → Focused Chrome · Fired ↵ to Orca in background",
      turnChip: "Switch-to-Submit",
      toastText: "Background agent posted PR checklist",
      agentSteps: [
        { cls: "mcp", text: "→ mcp.get_transcript_window({ minutes: 15, speaker: \"Alex\" })" },
        { cls: "accent", text: "← Found 3 retention action items from Google Meet (no bot joined)" },
        { cls: "", text: "▸ Generating structured PR checklist in background pane…" },
        { cls: "ok", text: "✓ Posted 3 checklist items to PR #42 while you stayed in Chrome" },
      ],
      renderBrowserInitial: () => `
        <div class="mock-pr">
          <div class="mock-pr-head">
            <div class="mock-pr-title">PR #42 · Dashcam Retention Controls</div>
            <span class="mock-pr-badge" id="wf-mock-pr-badge">Waiting for notes</span>
          </div>
          <div class="mock-pr-context" id="wf-mock-pr-context">
            You switched back to Chrome right after speaking—Computer HUD fired your prompt into Orca in the background.
          </div>
          <div class="mock-checklist">
            <div class="mock-check-item" data-wf-check="0">
              <span class="mock-check-box">✓</span>
              <span><strong>Tier-0 dHash threshold:</strong> skip static window frames before OCR runs</span>
            </div>
            <div class="mock-check-item" data-wf-check="1">
              <span class="mock-check-box">✓</span>
              <span><strong>Strict MB cap pruner:</strong> default 500 MB + low-storage laptop preset</span>
            </div>
            <div class="mock-check-item" data-wf-check="2">
              <span class="mock-check-box">✓</span>
              <span><strong>Battery guard:</strong> auto-pause Dashcam indexing below 15% charge</span>
            </div>
          </div>
        </div>
      `,
      applyBrowserUpdate: (scheduleFn, immediate) => {
        const badge = document.getElementById("wf-mock-pr-badge");
        const ctx = document.getElementById("wf-mock-pr-context");
        if (badge) badge.textContent = "Checklist ready";
        if (ctx) {
          ctx.textContent =
            "Auto-populated from Google Meet transcript via local MCP without interrupting your Chrome tab:";
        }
        document.querySelectorAll("[data-wf-check]").forEach((item, idx) => {
          if (immediate) {
            item.classList.add("ready");
          } else {
            scheduleFn(() => item.classList.add("ready"), idx * 140);
          }
        });
      },
    },
  };

  const wfSection = document.getElementById("workflow");
  const wfScenarioBtns = Array.from(document.querySelectorAll(".wf-scenario-btn"));
  const wfReplayBtn = document.getElementById("wf-replay-btn");
  const wfStepEls = Array.from(document.querySelectorAll("[data-wf-step]"));
  const wfHudCard = document.getElementById("wf-hud-card");
  const wfLiveDot = document.getElementById("wf-live-dot");
  const wfHudTitle = document.getElementById("wf-hud-title");
  const wfLatencyPill = document.getElementById("wf-latency-pill");
  const wfPassPill = document.getElementById("wf-pass-pill");
  const wfEq = document.getElementById("wf-eq");
  const wfTargetBadge = document.getElementById("wf-target-badge");
  const wfHudTranscript = document.getElementById("wf-hud-transcript");
  const wfHudCursor = document.getElementById("wf-hud-cursor");
  const wfRingFill = document.getElementById("wf-ring-fill");
  const wfTurnLabel = document.getElementById("wf-turn-label");
  const wfTurnChip = document.getElementById("wf-turn-chip");
  const wfAgentTitle = document.getElementById("wf-agent-title");
  const wfAgentState = document.getElementById("wf-agent-state");
  const wfAgentPrompt = document.getElementById("wf-agent-prompt");
  const wfEnterFlash = document.getElementById("wf-enter-flash");
  const wfAgentLog = document.getElementById("wf-agent-log");
  const wfBrowserPane = document.getElementById("wf-browser-pane");
  const wfBrowserUrl = document.getElementById("wf-browser-url");
  const wfBrowserPill = document.getElementById("wf-browser-pill");
  const wfBrowserViewport = document.getElementById("wf-browser-viewport");
  const wfBrowserToast = document.getElementById("wf-browser-toast");
  const wfBrowserToastText = document.getElementById("wf-browser-toast-text");

  const WF_RING_CIRCUMFERENCE = 60;
  let wfTimers = [];
  let wfActiveKey = "ui-polish";
  let wfAutoAdvance = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let wfStartedOnce = false;

  function clearWorkflowTimers() {
    wfTimers.forEach((id) => window.clearTimeout(id));
    wfTimers = [];
  }

  function scheduleWf(fn, ms) {
    const id = window.setTimeout(fn, ms);
    wfTimers.push(id);
    return id;
  }

  function setWfStep(activeStep) {
    const order = ["listen", "turn", "agent", "result"];
    const activeIdx = order.indexOf(activeStep);
    wfStepEls.forEach((el) => {
      const idx = order.indexOf(el.dataset.wfStep);
      el.classList.toggle("active", idx === activeIdx);
      el.classList.toggle("done", idx < activeIdx);
    });
  }

  function appendAgentStep(step) {
    if (!wfAgentLog) return;
    if (step.diff) {
      const box = document.createElement("div");
      box.className = "wf-diff-box wf-log-line";
      step.diff.forEach((line) => {
        const div = document.createElement("div");
        div.className = line.kind === "add" ? "wf-diff-add" : "wf-diff-del";
        div.textContent = line.text;
        box.appendChild(div);
      });
      wfAgentLog.appendChild(box);
      return;
    }
    const line = document.createElement("div");
    line.className = `wf-log-line${step.cls ? " " + step.cls : ""}`;
    line.textContent = step.text;
    wfAgentLog.appendChild(line);
  }

  function runWorkflow(key, userInitiated) {
    const wf = WORKFLOWS[key];
    if (!wf || !wfBrowserViewport) return;

    clearWorkflowTimers();
    wfActiveKey = key;
    if (userInitiated) {
      wfAutoAdvance = false;
    }

    wfScenarioBtns.forEach((btn) => {
      const isCurrent = btn.dataset.wf === key;
      btn.classList.toggle("active", isCurrent);
      btn.setAttribute("aria-selected", isCurrent ? "true" : "false");
    });

    // Reset stage to initial state
    wfHudCard.className = "wf-hud-card phase-listen";
    wfLiveDot.className = "wf-live-dot";
    wfHudTitle.textContent = "Computer HUD · Listening";
    wfLatencyPill.textContent = wf.latency;
    wfPassPill.textContent = "Streaming";
    wfPassPill.className = "wf-pass-pill";
    wfEq.classList.add("active");
    wfTargetBadge.textContent = wf.targetBadge;
    wfHudTranscript.textContent = "";
    wfHudCursor.style.display = "inline-block";
    wfRingFill.style.strokeDashoffset = String(WF_RING_CIRCUMFERENCE);
    wfTurnLabel.textContent = "Silero VAD active · streaming on-device…";
    wfTurnChip.textContent = "Hands-Free";
    wfTurnChip.className = "wf-turn-chip";

    wfAgentTitle.textContent = wf.agentTitle;
    wfAgentState.textContent = "Receiving dictation";
    wfAgentState.className = "wf-pane-state";
    wfAgentPrompt.textContent = "";
    wfEnterFlash.classList.remove("visible");
    wfAgentLog.innerHTML = "";

    wfBrowserPane.classList.remove("updated");
    wfBrowserUrl.textContent = wf.browserUrl;
    wfBrowserPill.textContent = "Preview";
    wfBrowserPill.classList.remove("live");
    wfBrowserViewport.innerHTML = wf.renderBrowserInitial();
    wfBrowserToast.classList.remove("visible");
    wfBrowserToastText.textContent = wf.toastText;

    // Reduced motion: render completed state immediately
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      wfHudCard.className = "wf-hud-card";
      wfLiveDot.className = "wf-live-dot sent";
      wfHudTitle.textContent = "Computer HUD · Delivered";
      wfPassPill.textContent = "Finalized";
      wfPassPill.className = "wf-pass-pill refined";
      wfEq.classList.remove("active");
      wfHudTranscript.textContent = wf.speech;
      wfHudCursor.style.display = "none";
      wfRingFill.style.strokeDashoffset = "0";
      wfTurnLabel.textContent = wf.turnLabel;
      wfTurnChip.textContent = "✓ Sent";
      wfTurnChip.className = "wf-turn-chip done-pill";
      wfAgentPrompt.textContent = wf.speech;
      wfEnterFlash.classList.add("visible");
      wfAgentState.textContent = "Done";
      wfAgentState.className = "wf-pane-state done";
      wf.agentSteps.forEach((step) => appendAgentStep(step));
      wf.applyBrowserUpdate(scheduleWf, true);
      wfBrowserPane.classList.add("updated");
      wfBrowserPill.textContent = "Updated Live";
      wfBrowserPill.classList.add("live");
      wfBrowserToast.classList.add("visible");
      setWfStep("result");
      return;
    }

    // Phase 1: Lightning-fast 2-pass dictation streaming simultaneously into HUD & Agent box
    setWfStep("listen");
    const words = wf.speech.split(" ");
    const initialLeadMs = 500;
    const wordIntervalMs = 175;
    words.forEach((_, idx) => {
      scheduleWf(() => {
        const text = words.slice(0, idx + 1).join(" ");
        wfHudTranscript.textContent = text;
        wfAgentPrompt.textContent = text;
      }, initialLeadMs + idx * wordIntervalMs);
    });

    const speechDoneAt = initialLeadMs + words.length * wordIntervalMs + 500;

    // Phase 2: Smart Turn countdown ring (or Switch-to-Submit acceleration)
    const ringDuration = wf.turnMode === "switch" ? 900 : 1450;
    scheduleWf(() => {
      setWfStep("turn");
      wfPassPill.textContent = "Finalized";
      wfPassPill.className = "wf-pass-pill refined";
      wfHudCard.className = "wf-hud-card phase-turn";
      wfHudTitle.textContent =
        wf.turnMode === "switch"
          ? "Computer HUD · Switch-to-Submit"
          : "Computer HUD · Smart Turn";
      wfEq.classList.remove("active");
      wfHudCursor.style.display = "none";
      wfTurnLabel.textContent = wf.turnLabel;
      wfTurnChip.textContent = wf.turnChip;
      wfTurnChip.className =
        wf.turnMode === "switch" ? "wf-turn-chip switch-pill" : "wf-turn-chip";

      const steps = 16;
      for (let i = 1; i <= steps; i += 1) {
        scheduleWf(() => {
          const offset = WF_RING_CIRCUMFERENCE * (1 - i / steps);
          wfRingFill.style.strokeDashoffset = offset.toFixed(1);
        }, (ringDuration / steps) * i);
      }
    }, speechDoneAt);

    const turnDoneAt = speechDoneAt + ringDuration + 180;

    // Phase 3: Auto-submit fires -> Agent streams actions & diff
    scheduleWf(() => {
      setWfStep("agent");
      wfLiveDot.className = "wf-live-dot sent";
      wfHudCard.className = "wf-hud-card";
      wfHudTitle.textContent = "Computer HUD · Delivered";
      wfTurnChip.textContent = "✓ Sent ↵";
      wfTurnChip.className = "wf-turn-chip done-pill";
      wfEnterFlash.classList.add("visible");
      wfAgentState.textContent = "Running…";
      wfAgentState.className = "wf-pane-state running";
    }, turnDoneAt);

    const agentStepDelayMs = 550;
    const agentStepIntervalMs = 900;
    wf.agentSteps.forEach((step, idx) => {
      scheduleWf(() => {
        appendAgentStep(step);
      }, turnDoneAt + agentStepDelayMs + idx * agentStepIntervalMs);
    });

    const agentDoneAt =
      turnDoneAt + agentStepDelayMs + wf.agentSteps.length * agentStepIntervalMs + 550;

    // Phase 4: Illustrative browser visibly updates
    scheduleWf(() => {
      setWfStep("result");
      wfAgentState.textContent = "Done";
      wfAgentState.className = "wf-pane-state done";
      wf.applyBrowserUpdate(scheduleWf, false);
      wfBrowserPane.classList.add("updated");
      wfBrowserPill.textContent = "Updated Live";
      wfBrowserPill.classList.add("live");
      wfBrowserToast.classList.add("visible");

      if (wfAutoAdvance) {
        scheduleWf(() => {
          const nextIdx = (WORKFLOW_ORDER.indexOf(wfActiveKey) + 1) % WORKFLOW_ORDER.length;
          runWorkflow(WORKFLOW_ORDER[nextIdx], false);
        }, 6800);
      }
    }, agentDoneAt);
  }

  wfScenarioBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      wfStartedOnce = true;
      runWorkflow(btn.dataset.wf, true);
    });
  });

  if (wfReplayBtn) {
    wfReplayBtn.addEventListener("click", () => {
      wfStartedOnce = true;
      runWorkflow(wfActiveKey, true);
    });
  }

  if (wfBrowserViewport && WORKFLOWS[wfActiveKey]) {
    wfBrowserViewport.innerHTML = WORKFLOWS[wfActiveKey].renderBrowserInitial();
  }

  if (wfSection && "IntersectionObserver" in window) {
    const wfObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting && !wfStartedOnce) {
            wfStartedOnce = true;
            runWorkflow(wfActiveKey, false);
            wfObserver.unobserve(wfSection);
          }
        });
      },
      { threshold: 0.25 }
    );
    wfObserver.observe(wfSection);
  } else if (wfSection) {
    wfStartedOnce = true;
    runWorkflow(wfActiveKey, false);
  }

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
      label: "Download for macOS",
      ext: ".dmg",
      sub: "Apple Silicon (M1–M4) · Metal GPU built in · MIT",
    },
    windows: {
      label: "Download for Windows",
      ext: ".exe",
      sub: "Windows 10 / 11 (64-bit) · Free & Open Source (MIT)",
    },
    linux: {
      label: "Download for Linux",
      ext: ".AppImage",
      sub: "Linux x64 (X11 & Wayland) · Free & Open Source (MIT)",
    },
  };

  const heroMeta = HERO_DEFAULTS[detectedOs];
  if (heroLabel) heroLabel.textContent = heroMeta.label;
  if (heroExt) heroExt.textContent = heroMeta.ext;
  if (heroSub) heroSub.textContent = heroMeta.sub;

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
      const macIntel = findAsset(assets, [/x64.*\.dmg$/i, /x86_64.*\.dmg$/i, /universal.*\.dmg$/i, /\.dmg$/i]);
      const winExe = findAsset(assets, [/setup\.exe$/i, /\.exe$/i]);
      const winMsi = findAsset(assets, [/\.msi$/i]);
      const linuxAppImage = findAsset(assets, [/\.AppImage$/i]);
      const linuxDeb = findAsset(assets, [/\.deb$/i]);

      setLink("dl-mac-arm", macArm);
      setLink("dl-mac-intel", macIntel);
      setLink("dl-win-exe", winExe);
      setLink("dl-win-msi", winMsi);
      setLink("dl-linux-appimage", linuxAppImage);
      setLink("dl-linux-deb", linuxDeb);

      const heroAsset =
        detectedOs === "windows"
          ? winExe || winMsi
          : detectedOs === "linux"
            ? linuxAppImage || linuxDeb
            : macArm || macIntel;

      if (heroBtn) {
        heroBtn.href = heroAsset ? heroAsset.browser_download_url : (release.html_url || RELEASES_FALLBACK);
      }

      if (releaseStatusText && tag) {
        releaseStatusText.textContent = `Latest release ${tag} · Direct binary downloads served from GitHub Releases.`;
      }
    } catch {
      // Offline or rate-limited: fallback links already point cleanly to GitHub Releases.
    }
  }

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
  if ("IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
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

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.getAttribute("data-copy-target");
      const el = targetId ? document.getElementById(targetId) : null;
      if (!el) return;
      try {
        await navigator.clipboard.writeText(el.textContent.trim());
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

  activateScene("agents", false);
  void hydrateLatestRelease();
})();
