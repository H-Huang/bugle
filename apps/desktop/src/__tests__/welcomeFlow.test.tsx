import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { WelcomeFlow } from "../components/WelcomeFlow";
import { api } from "../lib/ipc";
import type {
  EmbeddedLlmModelInfo,
  HudEvent,
  OwnerVoiceprintStatus,
  PermissionStatus,
  WhisperModelInfo,
} from "../types";

const BASE_PERMS: PermissionStatus = {
  screenRecording: false,
  accessibility: false,
  microphone: false,
  platform: "macos",
};

const BASE_WHISPER_MODELS: WhisperModelInfo[] = [
  {
    id: "small.en-q5_1",
    label: "Small Compact",
    filename: "ggml-small.en-q5_1.bin",
    sizeMb: 190,
    multilingual: false,
    recommended: false,
    downloaded: false,
    path: "/tmp/ggml-small.en-q5_1.bin",
  },
  {
    id: "large-v3-turbo-q8_0",
    label: "Large v3 Turbo",
    filename: "ggml-large-v3-turbo-q8_0.bin",
    sizeMb: 874,
    multilingual: true,
    recommended: true,
    downloaded: false,
    path: "/tmp/ggml-large-v3-turbo-q8_0.bin",
  },
  {
    id: "parakeet-tdt-0.6b-v2",
    label: "Parakeet TDT 0.6B v2",
    filename: "parakeet-tdt-0.6b-v2-int8",
    sizeMb: 616,
    multilingual: false,
    recommended: true,
    downloaded: false,
    path: "/tmp/parakeet-tdt-0.6b-v2-int8",
  },
];

const BASE_EMBEDDED_MODELS: EmbeddedLlmModelInfo[] = [
  {
    id: "qwen3.5-4b-q4",
    label: "Qwen3.5 4B",
    filename: "Qwen3.5-4B-Q4_K_M.gguf",
    sizeMb: 2614,
    recommended: true,
    downloaded: false,
    path: "/tmp/Qwen3.5-4B-Q4_K_M.gguf",
  },
];

function makeProps(overrides: Partial<Parameters<typeof WelcomeFlow>[0]> = {}) {
  return {
    permissions: BASE_PERMS,
    primaryNeedsApiKey: true,
    sttModelId: "large-v3-turbo-q8_0",
    sttStreamingModelId: "small.en-q5_1",
    embeddedLlmModelId: "qwen3.5-4b-q4",
    onRequestPermission: vi.fn(),
    onRestartApp: vi.fn(),
    onOpenModelSettings: vi.fn(),
    onComplete: vi.fn(),
    ...overrides,
  };
}

describe("WelcomeFlow Setup Checklist", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(api, "listWhisperModels").mockResolvedValue(BASE_WHISPER_MODELS);
    vi.spyOn(api, "listEmbeddedLlmModels").mockResolvedValue(BASE_EMBEDDED_MODELS);
    vi.spyOn(api, "getOwnerVoiceprintStatus").mockResolvedValue({
      enrolled: false,
      sampleCount: 0,
      backendId: "coreml-campplus-v1",
      activeBackendId: "coreml-campplus-v1",
      needsReEnroll: false,
      neuralAneReady: true,
      threshold: 0.38,
      enabled: false,
      strictManual: false,
      enrollmentClipsSaved: 0,
      datasetDir: "/tmp/voice-dataset",
    });
    vi.spyOn(api, "cancelOwnerVoiceCapture").mockResolvedValue(undefined);
  });

  it("renders permissions and local models checklist, disables Continue until ready, and allows Skip", async () => {
    const props = makeProps();
    render(<WelcomeFlow {...props} />);

    await waitFor(() => {
      expect(screen.getByTestId("setup-progress-pill")).toHaveTextContent("0 / 6 ready");
    });

    expect(screen.getByTestId("setup-perm-microphone")).toBeInTheDocument();
    expect(screen.getByTestId("setup-perm-accessibility")).toBeInTheDocument();
    expect(screen.getByTestId("setup-perm-screenRecording")).toBeInTheDocument();
    expect(screen.getByTestId("setup-model-small.en-q5_1")).toBeInTheDocument();
    expect(screen.getByTestId("setup-model-large-v3-turbo-q8_0")).toBeInTheDocument();
    expect(screen.getByTestId("setup-model-qwen3.5-4b-q4")).toBeInTheDocument();

    const continueBtn = screen.getByTestId("welcome-continue-btn");
    expect(continueBtn).toBeDisabled();
    expect(continueBtn).toHaveTextContent(/Complete 6 remaining items/i);

    fireEvent.click(
      within(screen.getByTestId("setup-perm-microphone")).getByRole("button", {
        name: "Enable",
      })
    );
    fireEvent.click(
      within(screen.getByTestId("setup-perm-accessibility")).getByRole("button", {
        name: "Enable",
      })
    );
    fireEvent.click(
      within(screen.getByTestId("setup-perm-screenRecording")).getByRole("button", {
        name: "Enable",
      })
    );
    fireEvent.click(screen.getByRole("button", { name: /Restart HUD/i }));

    expect(props.onRequestPermission).toHaveBeenNthCalledWith(1, "microphone");
    expect(props.onRequestPermission).toHaveBeenNthCalledWith(2, "accessibility");
    expect(props.onRequestPermission).toHaveBeenNthCalledWith(3, "screenRecording");
    expect(props.onRestartApp).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /^Skip$/i }));
    expect(props.onComplete).toHaveBeenCalledTimes(1);
  });

  it("tracks live download progress and unlocks Continue once all permissions and models are ready", async () => {
    let listener: ((evt: HudEvent) => void) | null = null;
    vi.spyOn(api, "onHudEvent").mockImplementation(async (cb) => {
      listener = cb;
      return () => {
        listener = null;
      };
    });

    const props = makeProps({
      permissions: {
        platform: "macos",
        microphone: true,
        accessibility: true,
        screenRecording: true,
      },
    });
    render(<WelcomeFlow {...props} />);

    await waitFor(() => {
      expect(listener).not.toBeNull();
      expect(screen.getByTestId("setup-progress-pill")).toHaveTextContent("3 / 6 ready");
    });

    // Live mid-download progress on streaming Whisper + Local AI
    act(() => {
      listener?.({
        type: "whisperDownloadProgress",
        data: {
          modelId: "small.en-q5_1",
          downloadedBytes: 95 * 1024 * 1024,
          totalBytes: 190 * 1024 * 1024,
          done: false,
          error: null,
        },
      });
      listener?.({
        type: "embeddedLlmDownloadProgress",
        data: {
          modelId: "qwen3.5-4b-q4",
          downloadedBytes: 653 * 1024 * 1024,
          totalBytes: 2612 * 1024 * 1024,
          done: false,
          error: null,
        },
      });
    });

    expect(screen.getByTestId("setup-model-small.en-q5_1")).toHaveTextContent("50%");
    expect(screen.getByTestId("setup-model-qwen3.5-4b-q4")).toHaveTextContent("25%");
    expect(screen.getByTestId("welcome-continue-btn")).toBeDisabled();

    // Mark all 3 models downloaded
    vi.spyOn(api, "listWhisperModels").mockResolvedValue(
      BASE_WHISPER_MODELS.map((m) => ({ ...m, downloaded: true }))
    );
    vi.spyOn(api, "listEmbeddedLlmModels").mockResolvedValue(
      BASE_EMBEDDED_MODELS.map((m) => ({ ...m, downloaded: true }))
    );

    act(() => {
      listener?.({
        type: "whisperDownloadProgress",
        data: {
          modelId: "small.en-q5_1",
          downloadedBytes: 190 * 1024 * 1024,
          totalBytes: 190 * 1024 * 1024,
          done: true,
          error: null,
        },
      });
      listener?.({
        type: "whisperDownloadProgress",
        data: {
          modelId: "large-v3-turbo-q8_0",
          downloadedBytes: 874 * 1024 * 1024,
          totalBytes: 874 * 1024 * 1024,
          done: true,
          error: null,
        },
      });
      listener?.({
        type: "embeddedLlmDownloadProgress",
        data: {
          modelId: "qwen3.5-4b-q4",
          downloadedBytes: 2614 * 1024 * 1024,
          totalBytes: 2614 * 1024 * 1024,
          done: true,
          error: null,
        },
      });
    });

    await waitFor(() => {
      expect(screen.getByTestId("setup-progress-pill")).toHaveTextContent("6 / 6 ready");
    });

    const continueBtn = screen.getByTestId("welcome-continue-btn");
    expect(continueBtn).not.toBeDisabled();
    fireEvent.click(continueBtn);
    expect(props.onComplete).toHaveBeenCalledTimes(1);
  });

  it("triggers Download all for missing required models and treats Local AI as optional when cloud key exists", async () => {
    const dlWhisper = vi
      .spyOn(api, "downloadWhisperModel")
      .mockResolvedValue({ ...BASE_WHISPER_MODELS[0], downloaded: true });
    const dlLlm = vi
      .spyOn(api, "downloadEmbeddedLlmModel")
      .mockResolvedValue({ ...BASE_EMBEDDED_MODELS[0], downloaded: true });

    const props = makeProps({ primaryNeedsApiKey: false });
    render(<WelcomeFlow {...props} />);

    // With cloud key configured, Local AI is optional -> only 3 permissions + 2 Whisper models = 5 required
    await waitFor(() => {
      expect(screen.getByTestId("setup-progress-pill")).toHaveTextContent("0 / 5 ready");
    });
    expect(screen.getByTestId("setup-model-qwen3.5-4b-q4")).toHaveTextContent("Optional");

    fireEvent.click(screen.getByTestId("setup-download-all"));

    await waitFor(() => {
      expect(dlWhisper).toHaveBeenCalledWith("small.en-q5_1");
      expect(dlWhisper).toHaveBeenCalledWith("large-v3-turbo-q8_0");
    });
    expect(dlLlm).not.toHaveBeenCalled();
  });

  it("supports optional inline Voice Lock enrollment and opening Cloud AI settings", async () => {
    const enrolledStatus: OwnerVoiceprintStatus = {
      enrolled: true,
      sampleCount: 1,
      backendId: "coreml-campplus-v1",
      activeBackendId: "coreml-campplus-v1",
      needsReEnroll: false,
      neuralAneReady: true,
      threshold: 0.38,
      enabled: true,
      strictManual: false,
      enrollmentClipsSaved: 1,
      datasetDir: "/tmp/voice-dataset",
    };
    vi.spyOn(api, "startOwnerVoiceCapture").mockResolvedValue(undefined);
    vi.spyOn(api, "finishOwnerVoiceSample").mockResolvedValue({
      status: enrolledStatus,
      similarityToExisting: null,
      durationSecs: 2.0,
      clipId: "clip-1",
    });

    const props = makeProps({
      permissions: { ...BASE_PERMS, microphone: true },
    });
    render(<WelcomeFlow {...props} />);

    fireEvent.click(screen.getByTestId("setup-voice-lock-toggle"));
    expect(screen.getByTestId("owner-voice-enrollment")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("owner-voice-record-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("owner-voice-stop-save")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("owner-voice-stop-save"));

    await waitFor(() => {
      expect(screen.getByText("1/3")).toBeInTheDocument();
    });

    // Enrolled Voice Lock badge stays interactive so users can collapse or reopen enrollment.
    fireEvent.click(screen.getByTestId("setup-voice-lock-toggle"));
    expect(screen.queryByTestId("owner-voice-enrollment")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("setup-voice-lock-toggle"));
    expect(screen.getByTestId("owner-voice-enrollment")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("setup-open-model-settings"));
    expect(props.onOpenModelSettings).toHaveBeenCalledTimes(1);
  });

  it("defaults cold first-run onboarding to single-model Parakeet with zero Whisper downloads", async () => {
    const dlWhisper = vi
      .spyOn(api, "downloadWhisperModel")
      .mockResolvedValue({ ...BASE_WHISPER_MODELS[2], downloaded: true });

    const props = makeProps({
      primaryNeedsApiKey: false,
      sttModelId: undefined,
      sttStreamingModelId: undefined,
    });
    render(<WelcomeFlow {...props} />);

    // 3 macOS permissions + 1 Parakeet speech model = 4 required (no Whisper streaming/final models).
    await waitFor(() => {
      expect(screen.getByTestId("setup-progress-pill")).toHaveTextContent("0 / 4 ready");
    });
    expect(screen.getByTestId("setup-model-parakeet-tdt-0.6b-v2")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-model-small.en-q5_1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("setup-model-large-v3-turbo-q8_0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("setup-download-all"));

    await waitFor(() => {
      expect(dlWhisper).toHaveBeenCalledTimes(1);
      expect(dlWhisper).toHaveBeenCalledWith("parakeet-tdt-0.6b-v2");
    });

    // Onboarding uses plain language selection ("English" default, muted "Non-English") without exposing model names.
    expect(screen.getByTestId("setup-lang-english")).toHaveAttribute(
      "aria-pressed",
      "true"
    );
    expect(screen.getByTestId("setup-lang-non-english")).toHaveAttribute(
      "aria-pressed",
      "false"
    );
    expect(screen.queryByText(/parakeet|whisper/i)).not.toBeInTheDocument();
  });

  it("lets users toggle between English and Non-English to select the right local speech models automatically", async () => {
    const onChangeSpeechLanguageMode = vi.fn();
    const { rerender } = render(
      <WelcomeFlow
        {...makeProps({
          primaryNeedsApiKey: false,
          sttLanguage: "en",
          sttModelId: "parakeet-tdt-0.6b-v2",
          sttStreamingModelId: null,
          onChangeSpeechLanguageMode,
        })}
      />
    );

    fireEvent.click(screen.getByTestId("setup-lang-non-english"));
    expect(onChangeSpeechLanguageMode).toHaveBeenCalledWith("multilingual");

    rerender(
      <WelcomeFlow
        {...makeProps({
          primaryNeedsApiKey: false,
          sttLanguage: "auto",
          sttModelId: "large-v3-turbo-q8_0",
          sttStreamingModelId: null,
          onChangeSpeechLanguageMode,
        })}
      />
    );

    expect(screen.getByTestId("setup-lang-non-english")).toHaveAttribute(
      "aria-pressed",
      "true"
    );
    expect(screen.getByTestId("setup-model-small-q5_1")).toBeInTheDocument();
    expect(
      screen.getByTestId("setup-model-large-v3-turbo-q8_0")
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("setup-model-parakeet-tdt-0.6b-v2")
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("setup-lang-english"));
    expect(onChangeSpeechLanguageMode).toHaveBeenCalledWith("english");
  });

  it("renders local data and legal links disclosure during onboarding", async () => {
    render(<WelcomeFlow {...makeProps()} />);
    const legal = screen.getByTestId("welcome-legal-disclosure");
    expect(legal).toHaveTextContent("100% local by default");
    expect(legal).toHaveTextContent("HuggingFace");
    expect(legal).toHaveTextContent("Privacy Policy");
    expect(legal).toHaveTextContent("Terms of Use");
    expect(legal).toHaveTextContent("MIT License");
  });

  it("highlights conversational chat for settings and feature questions during onboarding", async () => {
    render(<WelcomeFlow {...makeProps()} />);
    const callout = screen.getByTestId("welcome-chat-capabilities");
    expect(callout).toHaveTextContent(/including settings/i);
    expect(callout).toHaveTextContent(/1-click Undo/i);
    expect(callout).toHaveTextContent(/Turn off the floating pill/i);
    expect(callout).toHaveTextContent(/Can Bugle ignore Spotify\?/i);
  });
});
