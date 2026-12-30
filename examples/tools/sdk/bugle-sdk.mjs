/**
 * Zero-dependency JavaScript SDK for Bugle Tier 2 process & external tools.
 *
 * Talks to Bugle's local `agent-bus` over 127.0.0.1 HTTP + WebSocket using
 * per-tool scoped bearer tokens injected via:
 *   - BUGLE_BUS_URL   (or legacy COMPUTER_HUD_BUS_URL; e.g. http://127.0.0.1:38421)
 *   - BUGLE_TOOL_TOKEN (or legacy COMPUTER_HUD_TOOL_TOKEN)
 *   - BUGLE_TOOL_ID    (or legacy COMPUTER_HUD_TOOL_ID)
 */
export class BugleToolClient {
  constructor({
    busUrl = process.env.BUGLE_BUS_URL ||
      process.env.COMPUTER_HUD_BUS_URL ||
      "http://127.0.0.1:38421",
    token = process.env.BUGLE_TOOL_TOKEN ||
      process.env.COMPUTER_HUD_TOOL_TOKEN ||
      "",
    toolId = process.env.BUGLE_TOOL_ID ||
      process.env.COMPUTER_HUD_TOOL_ID ||
      "external.tool",
  } = {}) {
    this.busUrl = busUrl.replace(/\/+$/, "");
    this.token = token;
    this.toolId = toolId;
    this.listeners = new Map();
    this.ws = null;
  }

  async _request(method, path, body) {
    const res = await fetch(`${this.busUrl}${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${this.token}`,
        ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await res.text();
    const data = text ? JSON.parse(text) : {};
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status} ${path}`);
    }
    return data;
  }

  on(eventType, handler) {
    if (!this.listeners.has(eventType)) {
      this.listeners.set(eventType, new Set());
    }
    this.listeners.get(eventType).add(handler);
    return () => this.listeners.get(eventType)?.delete(handler);
  }

  connectEvents() {
    const wsBase = this.busUrl.replace(/^http/, "ws");
    const url = `${wsBase}/api/v1/tools/events?token=${encodeURIComponent(this.token)}`;
    const ws = new WebSocket(url);
    this.ws = ws;
    ws.addEventListener("message", (msg) => {
      try {
        const evt = JSON.parse(String(msg.data));
        const handlers = this.listeners.get(evt.type);
        if (handlers) {
          for (const fn of handlers) void fn(evt.data ?? evt);
        }
        const wildcard = this.listeners.get("*");
        if (wildcard) {
          for (const fn of wildcard) void fn(evt);
        }
      } catch {
        // Ignore malformed frames
      }
    });
    return ws;
  }

  /** Acquire a ref-counted live Mic / SystemAudio transcription lease. */
  async acquireTranscription({
    sources = "systemAudio",
    diarize = true,
    vocabHints = [],
    ttlSecs = 300,
  } = {}) {
    const res = await this._request("POST", "/api/v1/leases/transcription", {
      sources,
      diarize,
      vocabHints,
      ttlSecs,
    });
    const leaseId = res.lease.leaseId;
    return {
      ...res.lease,
      renew: (nextTtl = ttlSecs) =>
        this._request("POST", `/api/v1/leases/transcription/${leaseId}/renew`, {
          ttlSecs: nextTtl,
        }),
      release: () =>
        this._request("DELETE", `/api/v1/leases/transcription/${leaseId}`),
    };
  }

  getContext() {
    return this._request("GET", "/api/v1/context");
  }

  captureScreen() {
    return this._request("POST", "/api/v1/capture");
  }

  getTranscripts({ sinceMinutes = 15, speaker, limit = 60 } = {}) {
    const qs = new URLSearchParams({
      sinceMinutes: String(sinceMinutes),
      limit: String(limit),
    });
    if (speaker) qs.set("speaker", speaker);
    return this._request("GET", `/api/v1/transcripts?${qs.toString()}`);
  }

  searchMemory(query, opts = {}) {
    return this._request("POST", "/api/v1/memory/search", { query, ...opts });
  }

  completeLlm({ systemPrompt, userPrompt, includeScreenshot = false, maxTokens }) {
    return this._request("POST", "/api/v1/llm/complete", {
      systemPrompt,
      userPrompt,
      includeScreenshot,
      maxTokens,
    });
  }

  typeText(text) {
    return this._request("POST", "/api/v1/input/type", { text });
  }

  pushCard({
    id = `tool-${this.toolId}-${Date.now()}`,
    title,
    subtitle = null,
    markdown,
    status = "done",
    actions = [],
    metadata = {},
  }) {
    const now = new Date().toISOString();
    return this._request("POST", "/api/v1/cards", {
      id,
      title,
      subtitle,
      markdown,
      source: `tool:${this.toolId}`,
      status,
      createdAt: now,
      updatedAt: now,
      actions,
      metadata,
    });
  }

  patchCard(id, patch) {
    return this._request("PATCH", `/api/v1/cards/${encodeURIComponent(id)}`, patch);
  }

  dismissCard(id) {
    return this._request("DELETE", `/api/v1/cards/${encodeURIComponent(id)}`);
  }
}

export { BugleToolClient as ComputerHudToolClient };
