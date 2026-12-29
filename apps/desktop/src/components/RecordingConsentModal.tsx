import { useEffect, useState } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import { ExternalLink, ShieldAlert, X } from "lucide-react";
import { BRAND } from "../lib/brand";

export const LEGAL_DOC_URLS = {
  privacy: "https://github.com/H-Huang/bugle/blob/main/PRIVACY.md",
  terms: "https://github.com/H-Huang/bugle/blob/main/TERMS.md",
  notices: "https://github.com/H-Huang/bugle/blob/main/THIRD_PARTY_NOTICES.md",
  license: "https://github.com/H-Huang/bugle/blob/main/LICENSE",
} as const;

export function openLegalUrl(url: string) {
  void openUrl(url).catch(() => {
    if (typeof window !== "undefined") {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  });
}

interface RecordingConsentModalProps {
  open: boolean;
  actionLabel: string;
  onConfirm: () => void;
  onCancel: () => void;
}

export function RecordingConsentModal({
  open,
  actionLabel,
  onConfirm,
  onCancel,
}: RecordingConsentModalProps) {
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    if (open) {
      setChecked(false);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onCancel]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="recording-consent-title"
      data-testid="recording-consent-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 backdrop-blur-sm"
    >
      <div className="w-full max-w-[420px] rounded-xl border border-amber-400/30 bg-slate-950/95 p-3.5 text-slate-100 shadow-2xl">
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border border-amber-400/35 bg-amber-500/15 text-amber-300">
              <ShieldAlert className="h-3.5 w-3.5" />
            </span>
            <div>
              <h3
                id="recording-consent-title"
                className="text-[12.5px] font-semibold text-slate-100"
              >
                Call Recording Consent &amp; Responsibility
              </h3>
              <p className="text-[10px] text-amber-200/85">
                Required once before: {actionLabel}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCancel}
            aria-label="Close recording consent dialog"
            className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <ul className="mt-2.5 space-y-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-[10.5px] leading-relaxed text-slate-300">
          <li>
            <strong className="text-slate-100">All-party consent laws apply even locally:</strong>{" "}
            Many jurisdictions (including CA, IL, FL, WA, PA, MA, and EU states) legally
            require notifying all participants before recording or transcribing calls — even
            when data never leaves your device.
          </li>
          <li>
            <strong className="text-slate-100">No automatic announcement:</strong>{" "}
            {BRAND.name} runs locally and does not join calls as a visible bot or notify
            other participants for you.
          </li>
          <li>
            <strong className="text-slate-100">Local-only by default:</strong>{" "}
            Transcripts stay on your device, remote speaker embeddings stay RAM-only, and
            workplace/NDA compliance is your responsibility.
          </li>
        </ul>

        <div className="mt-2 flex flex-wrap items-center gap-2 text-[10px] text-sky-300">
          <button
            type="button"
            onClick={() => openLegalUrl(LEGAL_DOC_URLS.terms)}
            className="inline-flex items-center gap-1 underline-offset-2 hover:underline"
          >
            <span>Terms of Use</span>
            <ExternalLink className="h-2.5 w-2.5" />
          </button>
          <span className="text-slate-600">·</span>
          <button
            type="button"
            onClick={() => openLegalUrl(LEGAL_DOC_URLS.privacy)}
            className="inline-flex items-center gap-1 underline-offset-2 hover:underline"
          >
            <span>Privacy Policy</span>
            <ExternalLink className="h-2.5 w-2.5" />
          </button>
        </div>

        <label className="mt-2.5 flex cursor-pointer items-start gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-[10.5px] leading-snug text-slate-200 hover:bg-white/[0.05]">
          <input
            type="checkbox"
            data-testid="recording-consent-checkbox"
            checked={checked}
            onChange={(e) => setChecked(e.target.checked)}
            className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-emerald-400"
          />
          <span>
            I understand that I am solely responsible for informing call participants and
            complying with applicable recording, privacy, and workplace laws.
          </span>
        </label>

        <div className="mt-3 flex items-center justify-end gap-2">
          <button
            type="button"
            data-testid="recording-consent-cancel"
            onClick={onCancel}
            className="rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1.5 text-[10.5px] font-medium text-slate-300 transition hover:bg-white/10"
          >
            Cancel
          </button>
          <button
            type="button"
            data-testid="recording-consent-confirm"
            disabled={!checked}
            onClick={onConfirm}
            className="rounded-lg border border-emerald-400/45 bg-emerald-500/20 px-3 py-1.5 text-[10.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/30 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Acknowledge &amp; Continue
          </button>
        </div>
      </div>
    </div>
  );
}
