import React from "react";
import { AlertTriangle, Check, Copy, FolderOpen, RotateCw } from "lucide-react";
import { api } from "../lib/ipc";
import type { FrontendCrashReportResult } from "../types";

const MAX_GLOBAL_REPORTS_PER_SESSION = 10;
const DEDUPE_WINDOW_MS = 30_000;

let globalHooksInstalled = false;
let globalReportCount = 0;
const recentSignatures = new Map<string, number>();

function shouldReportSignature(sig: string): boolean {
  if (globalReportCount >= MAX_GLOBAL_REPORTS_PER_SESSION) return false;
  const now = Date.now();
  const prev = recentSignatures.get(sig);
  if (prev !== undefined && now - prev < DEDUPE_WINDOW_MS) {
    return false;
  }
  recentSignatures.set(sig, now);
  globalReportCount += 1;
  return true;
}

export function resetFrontendCrashReporterForTests(): void {
  globalReportCount = 0;
  recentSignatures.clear();
}

export async function reportFrontendCrashSafe(args: {
  kind: "frontend_error" | "frontend_rejection";
  message: string;
  stack?: string | null;
  componentStack?: string | null;
  location?: string | null;
}): Promise<FrontendCrashReportResult | null> {
  if (typeof api.reportFrontendCrash !== "function") return null;
  const key = `${args.kind}:${args.message.slice(0, 120)}`;
  if (!shouldReportSignature(key)) return null;
  try {
    return await api.reportFrontendCrash(args);
  } catch {
    return null;
  }
}

/**
 * Installs global `error` and `unhandledrejection` listeners once per WebView session so
 * uncaught JS errors are persisted into Bugle's local Crash Flight Recorder (`dev-recorder/crashes/`).
 */
export function installGlobalFrontendCrashHooks(): void {
  if (globalHooksInstalled || typeof window === "undefined") return;
  globalHooksInstalled = true;

  window.addEventListener("error", (event) => {
    const err = event.error instanceof Error ? event.error : null;
    const message =
      err?.message ||
      (typeof event.message === "string" && event.message.trim()) ||
      "Uncaught window error";
    // Ignore benign ResizeObserver browser loop notices.
    if (message.includes("ResizeObserver loop")) return;
    const location =
      event.filename && event.lineno
        ? `${event.filename}:${event.lineno}:${event.colno || 0}`
        : null;
    void reportFrontendCrashSafe({
      kind: "frontend_error",
      message,
      stack: err?.stack ?? null,
      location,
    });
  });

  window.addEventListener("unhandledrejection", (event) => {
    const reason = event.reason;
    const err = reason instanceof Error ? reason : null;
    const message =
      err?.message ||
      (typeof reason === "string"
        ? reason
        : reason && typeof reason === "object"
          ? JSON.stringify(reason)
          : String(reason ?? "Unhandled promise rejection"));
    void reportFrontendCrashSafe({
      kind: "frontend_rejection",
      message,
      stack: err?.stack ?? null,
    });
  });
}

interface CrashErrorBoundaryProps {
  children: React.ReactNode;
}

interface CrashErrorBoundaryState {
  error: Error | null;
  report: FrontendCrashReportResult | null;
  copied: boolean;
}

export class CrashErrorBoundary extends React.Component<
  CrashErrorBoundaryProps,
  CrashErrorBoundaryState
> {
  state: CrashErrorBoundaryState = {
    error: null,
    report: null,
    copied: false,
  };

  static getDerivedStateFromError(error: Error): Partial<CrashErrorBoundaryState> {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    void reportFrontendCrashSafe({
      kind: "frontend_error",
      message: error?.message || String(error),
      stack: error?.stack ?? null,
      componentStack: info?.componentStack ?? null,
    }).then((report) => {
      if (report) {
        this.setState({ report });
      }
    });
  }

  handleCopyIssue = async (): Promise<void> => {
    const { error, report } = this.state;
    const markdown =
      report?.issueMarkdown ||
      `# Crash Report\n\n\`\`\`\n${error?.message || "Unknown error"}\n\`\`\`\n`;
    try {
      if (typeof api.copyToClipboard === "function") {
        await api.copyToClipboard(markdown);
      } else if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(markdown);
      }
      this.setState({ copied: true });
      window.setTimeout(() => this.setState({ copied: false }), 1800);
    } catch {
      // Ignore clipboard failures in restricted environments.
    }
  };

  render(): React.ReactNode {
    const { error, report, copied } = this.state;
    if (!error) return this.props.children;

    return (
      <div
        data-testid="crash-error-boundary"
        className="flex h-screen w-screen items-center justify-center bg-[#0b0f19] p-4 text-slate-100"
      >
        <div className="w-full max-w-md rounded-xl border border-rose-400/30 bg-slate-950/95 p-4 shadow-xl">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <div className="min-w-0 flex-1">
              <h1 className="text-[13px] font-semibold text-slate-100">
                Bugle HUD hit an unexpected error
              </h1>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                A redacted local crash bundle was saved to your Dev Flight
                Recorder so you can inspect it or file an issue later.
              </p>
            </div>
          </div>

          <pre className="mt-3 max-h-28 overflow-auto rounded-lg border border-white/10 bg-black/40 p-2 font-mono text-[10px] text-rose-200 whitespace-pre-wrap break-words">
            {error.message || String(error)}
          </pre>

          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="inline-flex items-center gap-1 rounded-md bg-white/90 px-2.5 py-1 text-[11px] font-semibold text-slate-950 transition hover:bg-white"
            >
              <RotateCw className="h-3 w-3" />
              Reload HUD
            </button>
            <button
              type="button"
              onClick={() => void this.handleCopyIssue()}
              className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-white/[0.12]"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-300" />
                  Copied issue markdown
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  Copy GitHub Issue
                </>
              )}
            </button>
            {report?.bundleDir && typeof api.openMyDataPath === "function" && (
              <button
                type="button"
                onClick={() => void api.openMyDataPath(report.bundleDir)}
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10.5px] text-slate-300 transition hover:bg-white/[0.1]"
                title={report.bundleDir}
              >
                <FolderOpen className="h-3 w-3" />
                Reveal bundle
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }
}
