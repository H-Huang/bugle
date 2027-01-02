pub mod attention;
pub mod brand;
pub mod ghost_cursor;
pub mod mcp;
pub mod redact;

pub use attention::{
    is_safe_attention_url, sanitize_attention_request, AttentionAutoNextMode, AttentionAutoResolve,
    AttentionFocusTarget, AttentionHistoryEntry, AttentionItem, AttentionPriority,
    AttentionQueueSnapshot, AttentionQueueState, PushAttentionItemRequest, MAX_ATTENTION_HISTORY,
    MAX_ATTENTION_ITEMS,
};
pub use ghost_cursor::{
    default_ghost_cursor_allowed_apps, GhostAbortReason, GhostActionOutcome, GhostAxControl,
    GhostAxDiff, GhostAxSnapshot, GhostAxValueChange, GhostAxWindow, GhostControlRiskTier,
    GhostCursorPacing, GhostCursorSettings, GhostExecutionTiming, GhostRect, GhostSidecarCommand,
    GhostSidecarRequest, GhostSidecarResponse, GhostTone,
};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PermissionStatus {
    pub screen_recording: bool,
    pub accessibility: bool,
    pub microphone: bool,
    pub platform: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ActiveWindowInfo {
    pub app_name: String,
    pub bundle_id: Option<String>,
    pub window_title: String,
    pub url: Option<String>,
    pub pid: Option<u32>,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// Granular sub-context inside the focused app (e.g., Orca worktree `computer-hud / main`,
    /// Slack channel `#engineering`, Chrome tab/host, VS Code file, or focused AX tab/input label).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_label: Option<String>,
    /// Stable canonical identifier for the current conversation/workspace/tab context.
    /// Changes whenever the user switches apps, windows, tabs, channels, or worktrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_key: Option<String>,
    /// Whether the currently focused Accessibility UI element accepts editable text input
    /// (e.g., an input box, textarea, search bar, or `contenteditable` editor in Chrome).
    /// `Some(false)` when reading/highlighting non-editable webpage or document content;
    /// `None` when unknown or on platforms without Accessibility focus inspection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_element_editable: Option<bool>,
    /// Accessibility role of the currently focused UI element (e.g. `"AXTextArea"`, `"AXTextField"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_element_role: Option<String>,
    /// Concise Accessibility label/placeholder/identifier/landmark of the currently focused UI element
    /// (e.g. `"Ask Copilot"`, `"Chat input"`, `"Composer"`), enabling declarative per-surface routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_element_label: Option<String>,
    /// Active foreground descendant process name inside container apps like terminals
    /// (e.g. `"claude"`, `"codex"`, `"aider"`, `"zsh"`, `"nvim"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_child_process: Option<String>,
    /// True when the OS / browser reports this window is in Private / Incognito mode
    /// (independent of localized window titles).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_private: bool,
}

/// Summary of a normal visible on-screen window across any display (used for multi-monitor
/// computer-wide context awareness without capturing pixels or Accessibility trees).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VisibleWindowSummary {
    pub app_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default)]
    pub window_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
}

/// Detailed metadata for an on-screen window across any display, returned by
/// `list_visible_windows` and targeted `capture_screen` MCP calls.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VisibleWindowInfo {
    pub window_id: u32,
    pub pid: u32,
    pub app_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    pub window_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default)]
    pub is_primary_display: bool,
    #[serde(default)]
    pub is_focused: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_private: bool,
}

impl VisibleWindowInfo {
    /// Converts into an `ActiveWindowInfo` stub suitable for `PrivacyGuard::check`.
    pub fn to_active_window_info(&self) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: self.app_name.clone(),
            bundle_id: self.bundle_id.clone(),
            window_title: self.window_title.clone(),
            url: self.url.clone(),
            pid: Some(self.pid),
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
            is_private: self.is_private,
            ..Default::default()
        }
    }
}

/// Metadata for an open, non-private browser tab returned by `list_browser_tabs`
/// (and optionally attached to `list_visible_windows`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BrowserTabInfo {
    pub app_name: String,
    pub window_index: u32,
    pub tab_index: u32,
    pub title: String,
    pub url: String,
    #[serde(default)]
    pub is_active: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_private: bool,
}

impl BrowserTabInfo {
    /// Converts into an `ActiveWindowInfo` stub suitable for `PrivacyGuard::check`.
    pub fn to_active_window_info(&self) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: self.app_name.clone(),
            window_title: self.title.clone(),
            url: Some(self.url.clone()),
            is_private: self.is_private,
            ..Default::default()
        }
    }
}

/// Optional target filter for capturing a specific non-focused window across any display.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WindowCaptureSelector {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default = "default_true_selector")]
    pub run_ocr: bool,
    #[serde(default)]
    pub include_ax_text: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_text_chars: Option<usize>,
}

fn default_true_selector() -> bool {
    true
}

impl WindowCaptureSelector {
    pub fn has_target(&self) -> bool {
        self.window_id.is_some()
            || self
                .app_name
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self.title.as_deref().is_some_and(|s| !s.trim().is_empty())
    }
}

/// Non-self process currently holding an active OS audio input (mic) or output (speaker) stream.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ActiveAudioApp {
    pub app_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    pub pid: u32,
    #[serde(default)]
    pub is_running_input: bool,
    #[serde(default)]
    pub is_running_output: bool,
}

/// Lightweight, low-frequency (~1.5 s) computer-wide activity snapshot across all displays.
/// Read in nanoseconds on the voice/dictation path so it adds 0 ms latency.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ComputerActivitySnapshot {
    #[serde(default)]
    pub visible_windows: Vec<VisibleWindowSummary>,
    #[serde(default)]
    pub active_audio_apps: Vec<ActiveAudioApp>,
    #[serde(default)]
    pub external_mic_in_use: bool,
    #[serde(default)]
    pub camera_in_use: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum TranscriptSpeaker {
    User,
    System,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum TranscriptSource {
    PushToTalk,
    Vad,
    SystemAudio,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptSegment {
    pub id: Uuid,
    pub timestamp: DateTime<Utc>,
    pub speaker: TranscriptSpeaker,
    pub source: TranscriptSource,
    pub text: String,
    /// Stable speaker cluster / voiceprint ID within the call (e.g. `"you"`, `"spk_1"`, `"spk_2"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_id: Option<String>,
    /// Display name for this speaker (e.g. `"You"`, `"Speaker 1"`, `"Sarah"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_label: Option<String>,
    /// Palette index (`0..6`) for distinct colored badges on remote speakers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_color: Option<u8>,
}

impl TranscriptSegment {
    pub fn new(speaker: TranscriptSpeaker, source: TranscriptSource, text: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            speaker,
            source,
            text: text.into(),
            speaker_id: None,
            speaker_label: None,
            speaker_color: None,
        }
    }

    pub fn with_speaker_identity(
        mut self,
        speaker_id: impl Into<String>,
        speaker_label: impl Into<String>,
        speaker_color: Option<u8>,
    ) -> Self {
        self.speaker_id = Some(speaker_id.into());
        self.speaker_label = Some(speaker_label.into());
        self.speaker_color = speaker_color;
        self
    }

    /// Returns the human-readable speaker label for prompts, copy-transcript, and UI fallbacks.
    pub fn display_speaker(&self) -> &str {
        if let Some(ref label) = self.speaker_label {
            let trimmed = label.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
        match self.speaker {
            TranscriptSpeaker::User => "You",
            TranscriptSpeaker::System => "Them",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextSnapshot {
    pub id: Uuid,
    pub timestamp: DateTime<Utc>,
    pub window: ActiveWindowInfo,
    pub ax_text: Option<String>,
    pub ocr_text: Option<String>,
    pub combined_text: String,
    pub image_hash: Option<u64>,
    pub screenshot_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_thumb_base64: Option<String>,
    pub screenshot_mime: Option<String>,
    pub screenshot_width: Option<u32>,
    pub screenshot_height: Option<u32>,
    #[serde(default)]
    pub recent_transcripts: Vec<TranscriptSegment>,
    pub redacted: bool,
    pub redaction_reason: Option<String>,
    pub watcher_summary: Option<String>,
}

pub const MAX_HUD_CARDS: usize = 60;

impl ContextSnapshot {
    pub fn redacted(mut window: ActiveWindowInfo, reason: impl Into<String>) -> Self {
        window.window_title.clear();
        window.url = None;
        window.context_label = None;
        window.context_key = None;
        window.focused_element_role = None;
        window.focused_element_label = None;
        window.active_child_process = None;
        Self {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window,
            ax_text: None,
            ocr_text: None,
            combined_text: String::new(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: true,
            redaction_reason: Some(reason.into()),
            watcher_summary: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ProviderKind {
    OpenAi,
    Anthropic,
    Gemini,
    Ollama,
    OpenAiCompatible,
    Embedded,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelConfig {
    pub provider: ProviderKind,
    pub model: String,
    pub base_url: Option<String>,
    pub temperature: f32,
    pub max_tokens: u32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            provider: ProviderKind::OpenAi,
            model: "gpt-4o-mini".to_string(),
            base_url: None,
            temperature: 0.3,
            max_tokens: 1200,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum SttProviderKind {
    LocalWhisper,
    AppleSpeech,
    LocalWhisperCli,
    OpenAiCompatible,
    Deepgram,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WhisperModelInfo {
    pub id: String,
    pub label: String,
    pub filename: String,
    pub size_mb: u64,
    pub multilingual: bool,
    pub recommended: bool,
    pub downloaded: bool,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddedLlmModelInfo {
    pub id: String,
    pub label: String,
    pub filename: String,
    pub size_mb: u64,
    pub recommended: bool,
    pub downloaded: bool,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioInputDeviceInfo {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum VoiceDataCollectionMode {
    Off,
    #[default]
    LocalOnly,
}

fn default_max_voice_storage_mb() -> u32 {
    500
}

fn default_true() -> bool {
    true
}

fn default_final_pass_beam_size() -> u8 {
    3
}

fn default_ask_send_keyword() -> String {
    "submit, send, send it".to_string()
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum DictationAutoSubmitMode {
    /// Asymmetric slow circular countdown (2.5–3.8s) + instant context-switch acceleration.
    #[default]
    Timed,
    /// Armed-on-switch only: never auto-submits on a passive timer; submits on context switch,
    /// spoken keyword ("submit" / "send" / "send it"), or explicit Send Now shortcut.
    SwitchOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceDataCollectionConfig {
    #[serde(default)]
    pub mode: VoiceDataCollectionMode,
    #[serde(default = "default_max_voice_storage_mb")]
    pub max_storage_mb: u32,
    #[serde(default)]
    pub speaker_id: String,
}

impl Default for VoiceDataCollectionConfig {
    fn default() -> Self {
        Self {
            mode: VoiceDataCollectionMode::LocalOnly,
            max_storage_mb: default_max_voice_storage_mb(),
            speaker_id: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct VoiceDatasetStats {
    pub clip_count: usize,
    pub gold_count: usize,
    pub total_duration_secs: f64,
    pub total_bytes: u64,
    pub dataset_dir: String,
    pub learned_vocab_count: usize,
    pub correction_example_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OwnerVoiceEnrollmentClip {
    pub id: String,
    pub prompt_text: String,
    pub duration_secs: f64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OwnerVoiceprintStatus {
    pub enrolled: bool,
    pub sample_count: u32,
    pub backend_id: String,
    pub active_backend_id: String,
    pub needs_re_enroll: bool,
    pub neural_ane_ready: bool,
    pub threshold: f32,
    pub enabled: bool,
    pub strict_manual: bool,
    pub enrollment_clips_saved: usize,
    pub dataset_dir: String,
    #[serde(default)]
    pub enrollment_clips: Vec<OwnerVoiceEnrollmentClip>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OwnerVoiceSampleResult {
    pub status: OwnerVoiceprintStatus,
    pub similarity_to_existing: Option<f32>,
    pub duration_secs: f64,
    pub clip_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback_wav_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OwnerVoiceTestResult {
    pub matched: bool,
    pub similarity: f32,
    pub threshold: f32,
    pub duration_secs: f64,
    pub backend_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback_wav_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DataStoreSummary {
    pub id: String,
    pub label: String,
    pub description: String,
    pub item_count: usize,
    pub size_bytes: u64,
    pub path: String,
    pub used_for_local_training: bool,
    pub retention_note: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LearnedCorrectionSummary {
    pub heard: String,
    pub intended: String,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonalizationProfileSummary {
    pub voice_collection_enabled: bool,
    pub auto_learn_vocabulary: bool,
    pub clip_count: usize,
    pub gold_count: usize,
    pub total_duration_secs: f64,
    pub total_bytes: u64,
    pub learned_vocab_count: usize,
    pub correction_count: usize,
    pub top_learned_terms: Vec<String>,
    pub recent_corrections: Vec<LearnedCorrectionSummary>,
    pub dataset_dir: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "camelCase")]
pub enum DomainPackId {
    SoftwareEngineering,
    MlAiResearch,
    ProductWriting,
    DataAnalytics,
    General,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct InferredDomainProfile {
    pub id: DomainPackId,
    pub label: String,
    pub confidence: f32,
    #[serde(default)]
    pub evidence: Vec<String>,
    pub active: bool,
    pub muted: bool,
    pub pinned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceProjectProfile {
    pub project: String,
    pub app_name: String,
    pub utterance_count: usize,
    pub activity_count: usize,
    #[serde(default)]
    pub top_terms: Vec<String>,
    pub last_seen: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AppWorkflowProfile {
    pub app_name: String,
    pub event_count: usize,
    pub utterance_count: usize,
    pub primary_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechCadenceProfile {
    pub sample_count: usize,
    pub avg_words_per_utterance: f32,
    pub avg_audio_secs: f32,
    pub estimated_wpm: f32,
    pub auto_submit_rate: f32,
    pub idle_standby_rate: f32,
    pub flag_rate: f32,
    pub style_label: String,
    pub countdown_bias_ms: i64,
}

impl Default for SpeechCadenceProfile {
    fn default() -> Self {
        Self {
            sample_count: 0,
            avg_words_per_utterance: 0.0,
            avg_audio_secs: 0.0,
            estimated_wpm: 0.0,
            auto_submit_rate: 0.0,
            idle_standby_rate: 0.0,
            flag_rate: 0.0,
            style_label: "Calibrating".to_string(),
            countdown_bias_ms: 0,
        }
    }
}

fn default_adaptive_profile_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UserProfileOverrides {
    #[serde(default = "default_adaptive_profile_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub muted_domains: Vec<DomainPackId>,
    #[serde(default)]
    pub pinned_domains: Vec<DomainPackId>,
    #[serde(default)]
    pub muted_terms: Vec<String>,
}

impl Default for UserProfileOverrides {
    fn default() -> Self {
        Self {
            enabled: true,
            muted_domains: Vec::new(),
            pinned_domains: Vec::new(),
            muted_terms: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AdaptiveUserProfile {
    pub version: u32,
    pub generated_at: String,
    pub analyzed_utterances: usize,
    pub analyzed_activities: usize,
    pub analyzed_flags: usize,
    #[serde(default)]
    pub domains: Vec<InferredDomainProfile>,
    #[serde(default)]
    pub projects: Vec<WorkspaceProjectProfile>,
    #[serde(default)]
    pub apps: Vec<AppWorkflowProfile>,
    #[serde(default)]
    pub cadence: SpeechCadenceProfile,
    #[serde(default)]
    pub overrides: UserProfileOverrides,
}

impl Default for AdaptiveUserProfile {
    fn default() -> Self {
        Self {
            version: 1,
            generated_at: String::new(),
            analyzed_utterances: 0,
            analyzed_activities: 0,
            analyzed_flags: 0,
            domains: Vec::new(),
            projects: Vec::new(),
            apps: Vec::new(),
            cadence: SpeechCadenceProfile::default(),
            overrides: UserProfileOverrides::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MyDataOverview {
    pub data_root_dir: String,
    pub total_bytes: u64,
    pub stores: Vec<DataStoreSummary>,
    pub personalization: PersonalizationProfileSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_profile: Option<AdaptiveUserProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MyDataTimelineItem {
    pub id: String,
    pub timestamp: String,
    pub kind: String,
    pub app_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    pub text: String,
    pub source: String,
    pub training_eligible: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AlwaysOnVoiceScope {
    /// Auto-arm whenever the cursor is focused inside any non-password editable text field
    /// (respecting Privacy Guard, Call Mode, and per-app Voice App Routing).
    #[default]
    AllEditableInputs,
    /// Auto-arm only inside editable text fields of AI/agent and coding apps (Orca, Claude,
    /// ChatGPT, Cursor, Antigravity, Windsurf, VS Code, Terminal, and configured auto-submit apps).
    AiAndCodingAppsOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct AlwaysOnVoiceStatus {
    pub enabled: bool,
    pub muted: bool,
    pub armed: bool,
    pub active: bool,
    pub reason: String,
}

fn default_always_on_idle_standby_secs() -> u64 {
    5
}

fn default_owner_voice_lock_threshold() -> f32 {
    0.38
}

fn default_wake_word() -> String {
    "bugle".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SttConfig {
    pub provider: SttProviderKind,
    pub model: String,
    /// Optional fast streaming model for Dual-Model mode (`None` = Auto `base.en`/`base` when primary is heavier,
    /// `"same"` = Single-Model mode using `model` for both streaming and finalization, or an explicit model ID like `"tiny.en"`).
    #[serde(default)]
    pub streaming_model: Option<String>,
    pub base_url: Option<String>,
    pub whisper_bin_path: Option<String>,
    pub whisper_model_path: Option<String>,
    pub language: String,
    #[serde(default)]
    pub input_device: Option<String>,
    pub enable_vad: bool,
    pub vad_threshold: f32,
    /// User-pinned personal vocabulary (names, acronyms, jargon, or `"Term = alias1 | alias2"`)
    /// used both for Whisper's `initial_prompt` and the zero-latency deterministic post-pass.
    #[serde(default)]
    pub custom_vocabulary: Vec<String>,
    /// Strip standalone spoken hesitation fillers (`um`, `uh`, `er`, `erm`, `hmm`) in <1 ms
    /// while preserving capitalization, sentence punctuation, and ALL-CAPS acronyms.
    #[serde(default = "default_true")]
    pub remove_filler_words: bool,
    /// Bias Whisper with high-signal terms extracted from the active `ContextSnapshot`.
    #[serde(default = "default_true")]
    pub use_screen_context_prompt: bool,
    /// Automatically harvest high-confidence rare/technical terms from finalized dictations.
    #[serde(default = "default_true")]
    pub auto_learn_vocabulary: bool,
    /// Beam size for finalization passes (`1` = greedy, `3` = balanced beam search). Live streaming always uses greedy.
    #[serde(default = "default_final_pass_beam_size")]
    pub final_pass_beam_size: u8,
    /// Opt-in confidence-gated LLM polish using screen context and past user Fix examples on low-confidence passes.
    #[serde(default)]
    pub smart_polish: bool,
    /// Automatically enable the user's microphone ("You") when entering Record Mode so both sides
    /// of a call are captured and attributed by default (persisted when toggled).
    #[serde(default = "default_true")]
    pub call_mic_default_on: bool,
    /// Enable configurable hands-free wake word (default `"bugle"`) to address Ask HUD directly
    /// from any app (both outside text inputs and by hot-pivoting away from typing inside inputs).
    #[serde(default = "default_true")]
    pub wake_word_enabled: bool,
    /// Configurable leading wake word(s) for Ask HUD (comma-separated aliases supported,
    /// default `"bugle"`).
    #[serde(default = "default_wake_word")]
    pub wake_word: String,
    /// Enable hands-free spoken send keyword while recording in Ask mode (e.g., "... send it").
    #[serde(default = "default_true")]
    pub ask_send_keyword_enabled: bool,
    /// Configurable trailing spoken keyword(s) that stop Ask-mode recording and submit without
    /// touching the keyboard (comma-separated aliases supported, e.g. `"send it, over"`).
    #[serde(default = "default_ask_send_keyword")]
    pub ask_send_keyword: String,
    /// Automatically detect end-of-turn in Ask mode using on-device Smart Turn prosody +
    /// linguistic completeness + interaction cues, with a cancellable countdown before sending.
    #[serde(default = "default_true")]
    pub ask_auto_send_enabled: bool,
    /// Automatically submit dictated prompts in allowlisted AI/agent apps (e.g. Orca, Claude,
    /// ChatGPT) using Smart Turn countdowns and spoken submit keywords.
    #[serde(default = "default_true")]
    pub dictation_auto_submit_enabled: bool,
    /// Whether external app auto-submit runs a calm circular timer (`timed`) or stays armed for
    /// context-switch / keyword / shortcut submission only (`switchOnly`, zero timer cutoffs).
    #[serde(default)]
    pub dictation_auto_submit_mode: DictationAutoSubmitMode,
    /// Accelerate an active Smart Turn countdown and submit to the previous context immediately
    /// when the user switches to another app or pane.
    #[serde(default = "default_true")]
    pub auto_submit_accelerate_on_switch: bool,
    /// App names (or browser URL/title keywords) eligible for Smart Turn auto-submit in external
    /// dictation mode. Human chat apps & terminals stay keyword-only; editors stay disabled.
    #[serde(default = "default_dictation_auto_submit_apps")]
    pub dictation_auto_submit_apps: Vec<String>,
    /// Focus-Armed Always-On Voice Type: keep silent Silero VAD standby running and auto-wake
    /// live dictation + Smart Turn auto-submit whenever speech begins inside an editable input.
    /// Toggle Mute/Unmute anytime via the HUD pill, tray menu, or `toggle_voice_mute` hotkey
    /// (releasing the mic completely when muted); `⌥Space` always starts/stops manual dictation.
    #[serde(default = "default_true")]
    pub always_on_voice_type: bool,
    /// Which editable inputs Focus-Armed Always-On Voice Type arms for.
    #[serde(default)]
    pub always_on_voice_scope: AlwaysOnVoiceScope,
    /// Seconds of silence before an auto-armed Voice Type session returns to silent VAD standby
    /// (freeing the Metal GPU for Anchor Pill and other local inference).
    #[serde(default = "default_always_on_idle_standby_secs")]
    pub always_on_idle_standby_secs: u64,
    /// Only wake/dictate when incoming mic speech matches the enrolled device-owner voiceprint
    /// (uses <2 ms Apple Neural Engine CAM++ speaker verification; zero Metal GPU impact).
    #[serde(default)]
    pub owner_voice_lock_enabled: bool,
    /// When true, also enforce the enrolled owner voiceprint during manual `⌥Space` dictation.
    /// Defaults to `false` so manual push-to-talk remains an instant escape hatch (e.g. hoarse voice).
    #[serde(default)]
    pub owner_voice_lock_strict_manual: bool,
    /// Cosine-similarity threshold for owner voice verification (`0.25..=0.65`, default `0.38`).
    #[serde(default = "default_owner_voice_lock_threshold")]
    pub owner_voice_lock_threshold: f32,
    /// Local ML-ready voice dataset collection settings (defaults to Off).
    #[serde(default)]
    pub data_collection: VoiceDataCollectionConfig,
}

fn default_dictation_auto_submit_apps() -> Vec<String> {
    [
        "Orca",
        "Claude",
        "Codex",
        "ChatGPT",
        "Cursor",
        "Antigravity",
        "Windsurf",
        "Perplexity",
        "Gemini",
        "Raycast",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect()
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            provider: SttProviderKind::LocalWhisper,
            model: "parakeet-tdt-0.6b-v2".to_string(),
            streaming_model: None,
            base_url: None,
            whisper_bin_path: None,
            whisper_model_path: None,
            language: "en".to_string(),
            input_device: None,
            enable_vad: false,
            vad_threshold: 0.025,
            custom_vocabulary: Vec::new(),
            remove_filler_words: true,
            use_screen_context_prompt: true,
            auto_learn_vocabulary: true,
            final_pass_beam_size: default_final_pass_beam_size(),
            smart_polish: false,
            call_mic_default_on: true,
            wake_word_enabled: true,
            wake_word: default_wake_word(),
            ask_send_keyword_enabled: true,
            ask_send_keyword: default_ask_send_keyword(),
            ask_auto_send_enabled: true,
            dictation_auto_submit_enabled: true,
            dictation_auto_submit_mode: DictationAutoSubmitMode::Timed,
            auto_submit_accelerate_on_switch: true,
            dictation_auto_submit_apps: default_dictation_auto_submit_apps(),
            always_on_voice_type: true,
            always_on_voice_scope: AlwaysOnVoiceScope::AllEditableInputs,
            always_on_idle_standby_secs: default_always_on_idle_standby_secs(),
            owner_voice_lock_enabled: false,
            owner_voice_lock_strict_manual: false,
            owner_voice_lock_threshold: default_owner_voice_lock_threshold(),
            data_collection: VoiceDataCollectionConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AgentTargetKind {
    DirectVlm,
    FocusedAppPaste,
    FocusedAppAiDraft,
    OrcaTerminal,
    TmuxPane,
    ActiveTerminal,
    ManagedAntigravity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentTargetConfig {
    pub kind: AgentTargetKind,
    pub orca_terminal_handle: Option<String>,
    pub orca_terminal_label: Option<String>,
    pub tmux_target: Option<String>,
    pub terminal_app_name: Option<String>,
    pub antigravity_project_id: Option<String>,
    pub include_screenshot_path: bool,
    pub auto_submit: bool,
}

impl Default for AgentTargetConfig {
    fn default() -> Self {
        Self {
            kind: AgentTargetKind::DirectVlm,
            orca_terminal_handle: None,
            orca_terminal_label: None,
            tmux_target: None,
            terminal_app_name: Some("Terminal".to_string()),
            antigravity_project_id: None,
            include_screenshot_path: true,
            auto_submit: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredSession {
    pub id: String,
    pub kind: AgentTargetKind,
    pub label: String,
    pub worktree_path: Option<String>,
    pub branch: Option<String>,
    pub agent_identity: Option<String>,
    pub connected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptPreset {
    pub id: String,
    pub name: String,
    pub system_prompt: String,
    pub default_user_prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TriggerRule {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub app_pattern: Option<String>,
    pub title_pattern: Option<String>,
    pub url_pattern: Option<String>,
    pub text_regex: Option<String>,
    pub use_watcher_llm: bool,
    pub watcher_prompt: Option<String>,
    pub action_prompt: String,
    pub preset_id: Option<String>,
    pub target_override: Option<AgentTargetKind>,
    pub webhook_url: Option<String>,
    pub cooldown_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrivacyConfig {
    pub blocked_apps: Vec<String>,
    pub blocked_url_patterns: Vec<String>,
    pub pause_on_incognito: bool,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            blocked_apps: vec![
                "1Password".to_string(),
                "Keychain Access".to_string(),
                "Bitwarden".to_string(),
                "KeePassXC".to_string(),
                "Passwords".to_string(),
                "Dashlane".to_string(),
                "LastPass".to_string(),
                "NordPass".to_string(),
                "Keeper".to_string(),
                "Proton Pass".to_string(),
                "Enpass".to_string(),
                "Strongbox".to_string(),
                "Authy".to_string(),
                "Yubico Authenticator".to_string(),
                "Ente Auth".to_string(),
                "Ledger Live".to_string(),
                "Trezor Suite".to_string(),
                "SecurityAgent".to_string(),
            ],
            blocked_url_patterns: vec![
                "chase.com".to_string(),
                "bankofamerica.com".to_string(),
                "wellsfargo.com".to_string(),
                "citi.com".to_string(),
                "capitalone.com".to_string(),
                "paypal.com".to_string(),
                "fidelity.com".to_string(),
                "schwab.com".to_string(),
                "vanguard.com".to_string(),
                "coinbase.com".to_string(),
                "accounts.google.com/signin".to_string(),
                "login.microsoftonline.com".to_string(),
                "appleid.apple.com".to_string(),
                "github.com/settings/tokens".to_string(),
                "/login".to_string(),
                "/signin".to_string(),
            ],
            pause_on_incognito: true,
        }
    }
}

fn default_send_ask_hotkey() -> String {
    "Alt+Enter".to_string()
}

fn default_cancel_auto_send_hotkey() -> String {
    "Escape".to_string()
}

fn default_paste_screenshot_hotkey() -> String {
    String::new()
}

fn default_mode_input_hotkey() -> String {
    "Alt+1".to_string()
}

fn default_mode_ask_hotkey() -> String {
    "Alt+2".to_string()
}

fn default_mode_call_hotkey() -> String {
    "Alt+3".to_string()
}

fn default_toggle_shortcut_hints_hotkey() -> String {
    "Alt+S".to_string()
}

fn default_flag_issue_hotkey() -> String {
    "CommandOrControl+Alt+Shift+F".to_string()
}

fn default_toggle_stealth_hotkey() -> String {
    "CommandOrControl+Alt+Shift+G".to_string()
}

fn default_toggle_voice_mute_hotkey() -> String {
    "Alt+Shift+M".to_string()
}

fn default_next_attention_item_hotkey() -> String {
    "Alt+N".to_string()
}

fn default_toggle_auto_next_hotkey() -> String {
    "Alt+A".to_string()
}

fn default_toggle_queue_hotkey() -> String {
    "Alt+Q".to_string()
}

fn default_focus_hud_hotkey() -> String {
    "Alt+H".to_string()
}

fn default_dev_recorder_enabled() -> bool {
    cfg!(debug_assertions)
}

fn default_dev_recorder_clip_retention_mins() -> u32 {
    30
}

fn default_dev_recorder_max_clip_storage_mb() -> u32 {
    120
}

fn default_dev_recorder_voice_flag_phrases() -> String {
    "flag bug, flag issue".to_string()
}

fn default_dev_recorder_flag_audio_chimes() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DevRecorderConfig {
    /// Enable always-on rolling 5-minute RAM audio ring, FIFO unflagged clip pool,
    /// and searchable daily JSONL timeline for dogfooding & agent investigation.
    /// Defaults to `true` in debug/dev builds (`pnpm dev`) and `false` in release builds.
    /// Can also be forced via `BUGLE_DEV_RECORDER=1` (or legacy `COMPUTER_HUD_DEV_RECORDER=1`) / `=0`.
    #[serde(default = "default_dev_recorder_enabled")]
    pub enabled: bool,
    /// Rolling retention window (minutes) for unflagged FIFO utterance clips (default: 30).
    /// Flagged bundles are never auto-pruned.
    #[serde(default = "default_dev_recorder_clip_retention_mins")]
    pub clip_retention_mins: u32,
    /// Disk cap (MB) for unflagged FIFO utterance clips (default: 120 MB).
    #[serde(default = "default_dev_recorder_max_clip_storage_mb")]
    pub max_clip_storage_mb: u32,
    /// Comma-separated spoken trigger phrases detected during live dictation to flag an issue
    /// hands-free (e.g. `"flag bug, flag issue"`). Leave empty to disable spoken triggers.
    #[serde(default = "default_dev_recorder_voice_flag_phrases")]
    pub voice_flag_phrases: String,
    /// Play subtle native macOS audio chimes when voice-flag capture starts, saves, or cancels.
    #[serde(default = "default_dev_recorder_flag_audio_chimes")]
    pub flag_audio_chimes: bool,
}

impl Default for DevRecorderConfig {
    fn default() -> Self {
        Self {
            enabled: default_dev_recorder_enabled(),
            clip_retention_mins: default_dev_recorder_clip_retention_mins(),
            max_clip_storage_mb: default_dev_recorder_max_clip_storage_mb(),
            voice_flag_phrases: default_dev_recorder_voice_flag_phrases(),
            flag_audio_chimes: default_dev_recorder_flag_audio_chimes(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DevRecorderStats {
    pub enabled: bool,
    pub env_override: bool,
    pub ring_active: bool,
    pub ring_seconds: f32,
    pub privacy_paused: bool,
    pub clip_count: usize,
    pub flag_count: usize,
    pub total_clip_bytes: u64,
    pub recorder_dir: String,
    pub today_timeline_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DevFlagSummary {
    pub id: String,
    pub flag_dir: String,
    pub manifest_path: String,
    pub raw_wav_path: Option<String>,
    pub processed_wav_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_note_wav_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub audio_seconds: f32,
    pub timeline_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DevFlagCaptureState {
    pub active: bool,
    /// `"idle"`, `"listening"`, or `"transcribing"`
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<String>,
    pub elapsed_ms: u64,
    pub speech_detected: bool,
    pub frozen_audio_seconds: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HotkeyConfig {
    pub toggle_hud: String,
    pub capture_and_ask: String,
    pub push_to_talk: String,
    #[serde(default = "default_send_ask_hotkey")]
    pub send_ask: String,
    /// Contextual shortcut dynamically armed ONLY while a Smart Turn auto-send/auto-submit
    /// countdown is actively ticking so pressing Escape (or a custom key) aborts the send cleanly.
    #[serde(default = "default_cancel_auto_send_hotkey")]
    pub cancel_auto_send: String,
    #[serde(default = "default_paste_screenshot_hotkey")]
    pub paste_screenshot: String,
    #[serde(default = "default_mode_input_hotkey")]
    pub mode_input: String,
    #[serde(default = "default_mode_ask_hotkey")]
    pub mode_ask: String,
    #[serde(default = "default_mode_call_hotkey")]
    pub mode_call: String,
    #[serde(default = "default_toggle_shortcut_hints_hotkey")]
    pub toggle_shortcut_hints: String,
    pub toggle_click_through: String,
    pub toggle_watching: String,
    #[serde(default = "default_flag_issue_hotkey")]
    pub flag_issue: String,
    #[serde(default = "default_toggle_stealth_hotkey")]
    pub toggle_stealth: String,
    #[serde(default = "default_toggle_voice_mute_hotkey")]
    pub toggle_voice_mute: String,
    #[serde(default = "default_next_attention_item_hotkey")]
    pub next_attention_item: String,
    #[serde(default = "default_toggle_auto_next_hotkey")]
    pub toggle_auto_next: String,
    #[serde(default = "default_toggle_queue_hotkey")]
    pub toggle_queue: String,
    #[serde(default = "default_focus_hud_hotkey")]
    pub focus_hud: String,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            toggle_hud: "CommandOrControl+Shift+Space".to_string(),
            capture_and_ask: "CommandOrControl+Shift+A".to_string(),
            push_to_talk: "Alt+Space".to_string(),
            send_ask: default_send_ask_hotkey(),
            cancel_auto_send: default_cancel_auto_send_hotkey(),
            paste_screenshot: default_paste_screenshot_hotkey(),
            mode_input: default_mode_input_hotkey(),
            mode_ask: default_mode_ask_hotkey(),
            mode_call: default_mode_call_hotkey(),
            toggle_shortcut_hints: default_toggle_shortcut_hints_hotkey(),
            toggle_click_through: "CommandOrControl+Alt+Shift+T".to_string(),
            toggle_watching: "CommandOrControl+Alt+Shift+W".to_string(),
            flag_issue: default_flag_issue_hotkey(),
            toggle_stealth: default_toggle_stealth_hotkey(),
            toggle_voice_mute: default_toggle_voice_mute_hotkey(),
            next_attention_item: default_next_attention_item_hotkey(),
            toggle_auto_next: default_toggle_auto_next_hotkey(),
            toggle_queue: default_toggle_queue_hotkey(),
            focus_hud: default_focus_hud_hotkey(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct StealthVerification {
    pub enabled: bool,
    pub verified: bool,
    pub window_server_hidden: bool,
    pub screen_capture_kit_checked: bool,
    pub screen_capture_kit_hidden: bool,
    pub dock_and_menu_hidden: bool,
    pub tray_hidden: bool,
    pub unprotected_window_count: u32,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum HudCardStatus {
    Streaming,
    Done,
    Error,
    Info,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum HudActionStyle {
    Primary,
    Secondary,
    Danger,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum HudActionKind {
    Copy,
    SendToAgent,
    RunWebhook,
    ReplyByVoice,
    Dismiss,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HudCardAction {
    pub id: String,
    pub label: String,
    pub style: HudActionStyle,
    pub kind: HudActionKind,
    pub payload: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HudCard {
    pub id: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub markdown: String,
    pub source: String,
    pub status: HudCardStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub actions: Vec<HudCardAction>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl HudCard {
    pub fn new(
        title: impl Into<String>,
        subtitle: Option<String>,
        markdown: impl Into<String>,
        source: impl Into<String>,
        status: HudCardStatus,
    ) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4().to_string(),
            title: title.into(),
            subtitle,
            markdown: markdown.into(),
            source: source.into(),
            status,
            created_at: now,
            updated_at: now,
            actions: vec![
                HudCardAction {
                    id: "copy".to_string(),
                    label: "Copy".to_string(),
                    style: HudActionStyle::Secondary,
                    kind: HudActionKind::Copy,
                    payload: None,
                },
                HudCardAction {
                    id: "send_to_agent".to_string(),
                    label: "Send to Agent".to_string(),
                    style: HudActionStyle::Primary,
                    kind: HudActionKind::SendToAgent,
                    payload: None,
                },
            ],
            metadata: serde_json::Value::Null,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum VoiceState {
    Idle,
    Listening,
    Transcribing,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "data",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum HudEvent {
    ContextChanged(Box<ContextSnapshot>),
    VoiceStateChanged {
        state: VoiceState,
        level: f32,
        message: Option<String>,
    },
    VoiceTranscribed(TranscriptSegment),
    TriggerFired {
        rule_id: String,
        rule_name: String,
        snapshot_id: Uuid,
        reason: String,
    },
    CardUpserted(Box<HudCard>),
    CardTokenDelta {
        card_id: String,
        delta: String,
    },
    CardDismissed {
        card_id: String,
    },
    CardActionClicked {
        card_id: String,
        action_id: String,
        action_kind: HudActionKind,
        payload: Option<String>,
    },
    WatcherStateChanged {
        watching: bool,
        click_through: bool,
        paused_for_privacy: bool,
    },
    CallStateChanged {
        active: bool,
        #[serde(default)]
        paused: bool,
        mic_active: bool,
        auto_answer: bool,
        level: f32,
        message: Option<String>,
    },
    CallTranscriptInterim {
        speaker: TranscriptSpeaker,
        text: String,
        latency_ms: Option<u32>,
    },
    SpeakerRenamed {
        speaker_id: String,
        label: String,
    },
    SpeakersMerged {
        source_id: String,
        target_id: String,
        target_label: String,
        target_color: Option<u8>,
    },
    WhisperDownloadProgress {
        model_id: String,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
        done: bool,
        error: Option<String>,
    },
    EmbeddedLlmDownloadProgress {
        model_id: String,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
        done: bool,
        error: Option<String>,
    },
    ModeSwitched {
        mode: String,
        settings: Box<AppSettings>,
    },
    ShortcutHintsToggled,
    TranscriptToggled,
    AttentionQueueToggled,
    HudFocused,
    FocusedWindowChanged {
        window: Box<ActiveWindowInfo>,
        redacted: bool,
        redaction_reason: Option<String>,
    },
    SettingsUpdated(Box<AppSettings>),
    DevFlagSaved(DevFlagSummary),
    DevFlagCaptureStateChanged(DevFlagCaptureState),
    DashcamStatusChanged(DashcamStatus),
    DashcamClipSaved(SavedDashcamClip),
    AlwaysOnVoiceStatusChanged(AlwaysOnVoiceStatus),
    ToolActionInvoked {
        tool_id: String,
        action_id: String,
        selected_text: Option<String>,
        custom_prompt: Option<String>,
        card_id: Option<String>,
    },
    ToolsUpdated,
    AdaptersUpdated,
    TtsSpeakingChanged {
        speaking: bool,
        card_id: Option<String>,
    },
    AttentionQueueUpdated(AttentionQueueSnapshot),
    TranscriptSessionChanged {
        kind: TranscriptSessionChangeKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_session: Option<Box<TranscriptSessionSummary>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sealed_session: Option<Box<TranscriptSessionSummary>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        live_segments: Option<Vec<TranscriptSegment>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_markers_ms: Option<Vec<i64>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DashcamSettings {
    /// Master switch for always-on visual + speech-gated audio ring buffering.
    #[serde(default = "default_dashcam_enabled")]
    pub enabled: bool,
    /// Temporary 1-click privacy kill-switch in the HUD header.
    #[serde(default)]
    pub paused: bool,
    /// Automatically buffer speech from system audio (gated by Silero VAD & ignored apps).
    /// Off by default — requires explicit opt-in and acknowledging local recording consent laws.
    #[serde(default = "default_dashcam_auto_system_audio")]
    pub auto_system_audio: bool,
    /// Whether the user has acknowledged local call/meeting recording consent responsibilities
    /// (two-party / all-party wiretapping laws, workplace policies, and NDAs).
    #[serde(default)]
    pub recording_consent_acknowledged: bool,
    /// ISO-8601 UTC timestamp when recording consent responsibility was last acknowledged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recording_consent_acknowledged_at: Option<String>,
    /// Rolling retention window in hours for unpinned keyframe images (`frames/*.jpg`).
    #[serde(default = "default_dashcam_retention_hours")]
    pub retention_hours: u32,
    /// Rolling retention window in days for lightweight text memory (OCR/AX text, transcripts,
    /// and FTS5 index rows) after bulky JPEG keyframes age out.
    #[serde(default = "default_dashcam_text_retention_days")]
    pub text_retention_days: u32,
    /// Maximum disk budget (MB) for rolling keyframes & temporary audio in the ring buffer.
    #[serde(default = "default_dashcam_max_disk_mb")]
    pub max_disk_mb: u32,
    /// Music / media apps ignored by automatic system-audio transcription.
    #[serde(default = "default_ignored_audio_apps")]
    pub ignored_audio_apps: Vec<String>,
    /// Optional custom directory for saved Dashcam clips/sessions (defaults to `~/Documents/Bugle/Clips`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clips_dir: Option<String>,
}

fn default_dashcam_enabled() -> bool {
    true
}
fn default_dashcam_auto_system_audio() -> bool {
    false
}
fn default_dashcam_retention_hours() -> u32 {
    8
}
fn default_dashcam_text_retention_days() -> u32 {
    14
}
fn default_dashcam_max_disk_mb() -> u32 {
    2048
}
fn default_ignored_audio_apps() -> Vec<String> {
    vec![
        "Spotify".to_string(),
        "Music".to_string(),
        "Apple Music".to_string(),
        "Tidal".to_string(),
        "Sonos".to_string(),
    ]
}

impl DashcamSettings {
    /// Returns true only when automatic background system-audio capture is enabled, unpaused,
    /// explicitly opted into, and backed by the user's call-recording consent acknowledgment.
    pub fn allows_auto_system_audio(&self) -> bool {
        self.enabled
            && !self.paused
            && self.auto_system_audio
            && self.recording_consent_acknowledged
    }
}

impl Default for DashcamSettings {
    fn default() -> Self {
        Self {
            enabled: default_dashcam_enabled(),
            paused: false,
            auto_system_audio: default_dashcam_auto_system_audio(),
            recording_consent_acknowledged: false,
            recording_consent_acknowledged_at: None,
            retention_hours: default_dashcam_retention_hours(),
            text_retention_days: default_dashcam_text_retention_days(),
            max_disk_mb: default_dashcam_max_disk_mb(),
            ignored_audio_apps: default_ignored_audio_apps(),
            clips_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DashcamStatus {
    pub enabled: bool,
    pub paused: bool,
    pub auto_system_audio: bool,
    pub system_audio_active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_session_title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_session_started_at: Option<DateTime<Utc>>,
    pub snapshot_count: usize,
    pub transcript_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oldest_ts: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newest_ts: Option<DateTime<Utc>>,
    pub disk_bytes: u64,
    pub retention_hours: u32,
    #[serde(default = "default_dashcam_text_retention_days")]
    pub text_retention_days: u32,
    pub max_disk_mb: u32,
    /// Number of high-frequency UI moments currently buffered in the in-RAM hot ring.
    #[serde(default)]
    pub hot_moment_count: usize,
    /// Total encoded JPEG bytes currently held in the in-RAM hot ring.
    #[serde(default)]
    pub hot_moment_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MemorySearchHit {
    /// `"screen"` or `"transcript"`.
    pub kind: String,
    pub id: String,
    pub timestamp: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_label: Option<String>,
    pub snippet: String,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum TimelineItem {
    Screen {
        id: String,
        timestamp: DateTime<Utc>,
        app_name: String,
        window_title: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_label: Option<String>,
        excerpt: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        screenshot_path: Option<String>,
        redacted: bool,
    },
    Transcript {
        id: String,
        timestamp: DateTime<Utc>,
        speaker: TranscriptSpeaker,
        speaker_label: String,
        text: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SavedDashcamClip {
    pub id: String,
    pub title: String,
    /// `"retroactive"` or `"session"`.
    pub kind: String,
    pub started_at: DateTime<Utc>,
    pub ended_at: DateTime<Utc>,
    pub folder_path: String,
    pub markdown_path: String,
    pub snapshot_count: usize,
    pub transcript_count: usize,
    pub frame_count: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum TranscriptSessionSourceKind {
    Meeting,
    Video,
    Media,
    #[default]
    Recording,
}

impl TranscriptSessionSourceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Meeting => "meeting",
            Self::Video => "video",
            Self::Media => "media",
            Self::Recording => "recording",
        }
    }

    pub fn from_db_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "meeting" => Self::Meeting,
            "video" => Self::Video,
            "media" => Self::Media,
            _ => Self::Recording,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum TranscriptSessionCutoffReason {
    #[default]
    Active,
    MediaSwitch,
    MeetingEnded,
    SilenceGap,
    Stopped,
    Manual,
}

impl TranscriptSessionCutoffReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::MediaSwitch => "media_switch",
            Self::MeetingEnded => "meeting_ended",
            Self::SilenceGap => "silence_gap",
            Self::Stopped => "stopped",
            Self::Manual => "manual",
        }
    }

    pub fn from_db_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "media_switch" | "mediaswitch" => Self::MediaSwitch,
            "meeting_ended" | "meetingended" => Self::MeetingEnded,
            "silence_gap" | "silencegap" => Self::SilenceGap,
            "stopped" => Self::Stopped,
            "manual" => Self::Manual,
            _ => Self::Active,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum TranscriptSessionChangeKind {
    Started,
    Resumed,
    Sealed,
    Updated,
    Renamed,
    Merged,
    Deleted,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptSessionFlag {
    pub speaker_label: String,
    pub text: String,
    #[serde(default)]
    pub is_phrase: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptSessionPageContext {
    #[serde(default)]
    pub app_name: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured_at: Option<String>,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptSessionSummary {
    pub id: String,
    pub title: String,
    pub source_kind: TranscriptSessionSourceKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_label: Option<String>,
    pub started_at_ms: i64,
    pub ended_at_ms: i64,
    pub duration_secs: u64,
    pub segment_count: usize,
    pub word_count: usize,
    #[serde(default)]
    pub speakers: Vec<String>,
    #[serde(default)]
    pub preview_text: String,
    pub cutoff_reason: TranscriptSessionCutoffReason,
    pub is_active: bool,
    #[serde(default)]
    pub resumed_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub markdown_file_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub markdown_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptSessionDetail {
    pub summary: TranscriptSessionSummary,
    #[serde(default)]
    pub segments: Vec<TranscriptSegment>,
    #[serde(default)]
    pub resume_markers_ms: Vec<i64>,
    #[serde(default)]
    pub flagged_excerpts: Vec<TranscriptSessionFlag>,
    #[serde(default)]
    pub page_contexts: Vec<TranscriptSessionPageContext>,
}

/// Controls when Input mode (`⌥1` live dictation / paste) automatically appends
/// slim `[HUD Context | ...]` metadata & screenshot paths after dictated text.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum InputContextMode {
    /// Automatically append relevant context only when dictating into coding editors,
    /// terminals, or AI agent workspaces (Orca, Antigravity, Cursor, VS Code, Claude, etc.).
    #[default]
    CodingApps,
    /// Allow automatic context attachment in any focused application.
    Always,
    /// Never append context in Input mode (pure raw dictation).
    Off,
}

/// Default per-app voice action when speaking (`⌥Space` / hands-free VAD) outside a meeting.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum VoiceRoutingMode {
    /// Automatically live-type into coding & agent apps (Orca, Antigravity, Cursor, VS Code,
    /// terminals, etc.) plus any apps in `type_apps`; Ask HUD with automatic page/screen
    /// context in browsing & reading apps (Chrome, Safari, PDFs, etc.) plus `ask_apps`.
    #[default]
    CodingApps,
    /// Live-type into all non-meeting apps except those pinned in `ask_apps`.
    AllApps,
    /// Only live-type into apps explicitly pinned in `type_apps`; Ask HUD everywhere else.
    SelectedAppsOnly,
}

/// Per-app tone and formatting preset for live & finalized dictation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum DictationStylePreset {
    /// Automatically infer style from the active app / URL:
    /// Casual for chats (Slack, Messages, Discord), Structured for email/docs (Mail, Gmail,
    /// Notion, Docs, Linear), and CodeLiteral for IDEs, terminals, and coding agents.
    #[default]
    Auto,
    /// Pure dictation — disables all tone & formatting presets (no Casual period stripping,
    /// no Structured list/paragraph rewrites, no Code-Literal filename expansion, no Smart Polish).
    Off,
    /// Conversational chat style (0 ms deterministic): drops stiff trailing period on short
    /// single-sentence messages while preserving `?`, `!`, and natural contractions.
    Casual,
    /// Structured prose style: crisp capitalization/punctuation, deterministic spoken list &
    /// paragraph formatting, plus optional final-pass LLM polish when Smart Polish is enabled.
    Structured,
    /// Code-literal style (0 ms deterministic): preserves technical casing & identifiers,
    /// expands unambiguous spoken filenames (`cargo dot toml` -> `Cargo.toml`), and skips
    /// slow prose LLM rewrites so Fire-and-Walk-Away / Switch-to-Submit stays instant.
    CodeLiteral,
}

/// Per-app rules determining whether voice input types into the focused app or asks the HUD
/// about what is currently visible on screen, plus optional per-app dictation style presets.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VoiceAppRoutingConfig {
    #[serde(default)]
    pub mode: VoiceRoutingMode,
    /// App names (case-insensitive) where voice should always live-type into the focused input.
    #[serde(default)]
    pub type_apps: Vec<String>,
    /// App names (case-insensitive) where voice should always Ask HUD with screen/page context.
    #[serde(default)]
    pub ask_apps: Vec<String>,
    /// Default dictation style preset when an app has no explicit entry in `app_styles`.
    #[serde(default)]
    pub default_style: DictationStylePreset,
    /// Optional per-app dictation style overrides (`app name` -> `casual` | `structured` | `codeLiteral`).
    #[serde(default)]
    pub app_styles: std::collections::BTreeMap<String, DictationStylePreset>,
}

/// Configuration for the floating OS-level Anchor Pill (Highlight-to-Ask + Ambient Pre-Answered Pill).
/// Uses a dedicated fast local open-source model by default so always-on operation never
/// sends background window text to closed-source cloud APIs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AnchorPillSettings {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub highlight_to_ask: bool,
    /// Opt-in right-click / Control+Click Explain pill (off by default so native context menus
    /// stay uncluttered unless the user explicitly enables it).
    #[serde(default)]
    pub right_click_to_ask: bool,
    #[serde(default = "default_true")]
    pub ambient_pill: bool,
    #[serde(default = "default_anchor_dwell_ms")]
    pub dwell_ms: u64,
    #[serde(default = "default_true")]
    pub pre_answer: bool,
    #[serde(default = "default_anchor_local_model")]
    pub local_model: ModelConfig,
}

fn default_anchor_dwell_ms() -> u64 {
    1800
}

pub fn default_anchor_local_model() -> ModelConfig {
    #[cfg(target_os = "macos")]
    let default_model = "qwen3.5-4b-q4";
    #[cfg(not(target_os = "macos"))]
    let default_model = "qwen3.5-0.8b-q4";

    ModelConfig {
        provider: ProviderKind::Embedded,
        model: default_model.to_string(),
        base_url: None,
        temperature: 0.2,
        max_tokens: 480,
    }
}

impl Default for AnchorPillSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            highlight_to_ask: true,
            right_click_to_ask: false,
            ambient_pill: true,
            dwell_ms: default_anchor_dwell_ms(),
            pre_answer: true,
            local_model: default_anchor_local_model(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AnchorLocalModelStatus {
    pub reachable: bool,
    pub endpoint: String,
    pub configured_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_model: Option<String>,
    #[serde(default)]
    pub available_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AnchorPillMode {
    Hidden,
    Ambient,
    Highlight,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AnchorPillPayload {
    pub id: String,
    pub mode: AnchorPillMode,
    pub context_key: String,
    pub app_name: String,
    pub context_badge: String,
    pub window_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_text: Option<String>,
    pub primary_question: String,
    #[serde(default)]
    pub secondary_questions: Vec<String>,
    #[serde(default)]
    pub active_question: String,
    #[serde(default)]
    pub answer_markdown: String,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub expanded: bool,
    #[serde(default)]
    pub api_key_configured: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Preset expanded window sizes for the main HUD window, selectable in Settings.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum HudWindowSizePreset {
    Compact,
    #[default]
    Standard,
    Large,
    ExtraLarge,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSettings {
    #[serde(default)]
    pub settings_version: u32,
    pub primary_model: ModelConfig,
    pub watcher_model: ModelConfig,
    pub use_watcher_model: bool,
    pub stt: SttConfig,
    pub active_target: AgentTargetConfig,
    pub privacy: PrivacyConfig,
    pub presets: Vec<PromptPreset>,
    pub active_preset_id: String,
    pub trigger_rules: Vec<TriggerRule>,
    pub watch_interval_ms: u64,
    pub watching_enabled: bool,
    pub enable_ocr: bool,
    pub exclude_from_capture: bool,
    pub click_through: bool,
    pub mcp_port: u16,
    pub mcp_enabled: bool,
    pub hotkeys: HotkeyConfig,
    #[serde(default)]
    pub dev_recorder: DevRecorderConfig,
    /// Auto-context routing behavior during Input mode (`⌥1` live dictation / paste).
    #[serde(default)]
    pub input_context_mode: InputContextMode,
    /// Show click / window context-switch entries in the HUD Activity Log UI.
    /// Context switches are always persisted to `activity-log.jsonl` for full workflow trajectory capture.
    #[serde(default)]
    pub show_context_switches_in_activity_log: bool,
    /// Enable the built-in on-device AI assistant (`bugle-llm` Metal/CPU worker) for Ask HUD and Anchor Pill.
    /// Turning this off immediately unloads the local LLM worker (0 MB) and prevents startup prewarm
    /// while keeping Voice Dictation, Dashcam, Transcripts, MCP, and cloud/Ollama providers active.
    #[serde(default = "default_true")]
    pub local_chatbot_enabled: bool,
    /// Last active top-level HUD feature ("input" | "ask" | "call") so restarts/rebuilds
    /// restore the exact mode the user was on (including Record / Call Copilot mode).
    #[serde(default)]
    pub last_hud_mode: Option<String>,
    /// Always-on Dashcam ring buffer & clip settings.
    #[serde(default)]
    pub dashcam: DashcamSettings,
    /// Per-app voice routing rules (Type into app vs Ask HUD with page/screen context).
    #[serde(default)]
    pub voice_app_routing: VoiceAppRoutingConfig,
    /// Floating OS-level Anchor Pill (Highlight-to-Ask + Ambient Pre-Answered Pill).
    #[serde(default)]
    pub anchor_pill: AnchorPillSettings,
    /// User-approved IDs of installed disk tools (`<config>/bugle/tools/*`).
    #[serde(default)]
    pub enabled_tools: Vec<String>,
    /// SHA-256 security fingerprints of user-approved disk tool manifests (`tool_id -> sha256`).
    #[serde(default)]
    pub approved_tool_hashes: HashMap<String, String>,
    /// User-approved IDs of opt-in disk/external app adapters (`<config>/bugle/adapters/*`).
    #[serde(default)]
    pub enabled_adapters: Vec<String>,
    /// SHA-256 security fingerprints of user-approved opt-in disk adapter manifests (`adapter_id -> sha256`).
    #[serde(default)]
    pub approved_adapter_hashes: HashMap<String, String>,
    /// IDs of built-in or declarative app adapters explicitly disabled by the user.
    #[serde(default)]
    pub disabled_adapters: Vec<String>,
    /// Canonical app/site scopes (e.g. `"orca"`, `"antigravity"`, `"cursor"`, `"claude.ai"`)
    /// where within-app Attention Queue `Auto-next` has been turned OFF by the user.
    /// Empty = default ON for every app (opt-out per app).
    #[serde(default)]
    pub attention_auto_next_disabled_apps: Vec<String>,
    /// Eligibility policy for within-app Attention Queue `Auto-next`:
    /// `"needsInput"` (default: approvals, errors, questions & follow-up proposals) or
    /// `"allWaiting"` (also advance to completed `Ready` turns in the same app).
    #[serde(default)]
    pub attention_auto_next_mode: AttentionAutoNextMode,
    /// Whether the conversational first-run welcome flow has been completed or skipped.
    /// Defaults to `true` when deserializing existing settings files that predate this field,
    /// and `false` for brand-new installs (`AppSettings::default()`).
    #[serde(default = "default_true")]
    pub onboarding_completed: bool,
    /// Automatically speak Ask HUD & Anchor Pill replies aloud via TTS (opt-in; auto-muted during meetings).
    #[serde(default)]
    pub speak_agent_replies: bool,
    /// Preferred default expanded window size preset for the main HUD window.
    #[serde(default)]
    pub hud_window_size: HudWindowSizePreset,
    /// Optional connected user account (e.g. Google OAuth) used strictly to key opt-in trace
    /// sharing and exports by opaque `user_id`. Local-only usage never requires an account.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<AccountProfile>,
    /// Opt-in work trace sharing & scrubbed export preferences. `opt_in_enabled` is strictly
    /// gated on having a connected `account` with a non-empty `user_id`.
    #[serde(default)]
    pub trace_sharing: TraceSharingConfig,
    /// In-app auto-updater channel, background check cadence, and optional custom endpoint.
    #[serde(default)]
    pub updater: UpdaterSettings,
    /// Feature-gated Ghost Cursor sidecar & visual action settings (off by default).
    #[serde(default)]
    pub ghost_cursor: GhostCursorSettings,
    /// Multi-day Work Brief (for Ask HUD) and parallel-agent Thread Catch-Up / live title settings.
    #[serde(default)]
    pub work_context: WorkContextSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ProjectAlias {
    /// Raw workspace/repo folder slug (e.g. `"my-old-repo"`).
    pub alias: String,
    /// User-preferred canonical display name (e.g. `"My Product"`).
    pub name: String,
    /// Optional 1-line project mission or description.
    #[serde(default)]
    pub mission: String,
}

fn default_reentry_away_mins() -> u32 {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WorkContextSettings {
    /// Inject a compiled multi-day Work Brief (`Projects -> Themes -> Active Threads`) into
    /// Ask HUD whenever you ask what you're working on or what your priorities are.
    #[serde(default = "default_true")]
    pub work_brief_enabled: bool,
    /// Show a compact, auto-dismissing Re-Entry Catch-Up HUD card when switching back to an
    /// agent thread you've been away from for at least `reentry_away_mins` minutes.
    #[serde(default = "default_true")]
    pub thread_reentry_card_enabled: bool,
    /// Minimum minutes away from an agent thread before showing a Re-Entry Catch-Up card.
    #[serde(default = "default_reentry_away_mins")]
    pub reentry_away_mins: u32,
    /// Automatically update generic or clearly drifted Orca / Antigravity thread titles when Bugle
    /// compiles a fresher topic title (with drift hysteresis & 10m cooldown). Never overwrites
    /// titles manually edited or reverted by the user.
    #[serde(default = "default_true")]
    pub auto_rename_agent_threads: bool,
    /// Optional user-defined workspace folder -> canonical project name & mission pins.
    #[serde(default)]
    pub project_aliases: Vec<ProjectAlias>,
}

impl Default for WorkContextSettings {
    fn default() -> Self {
        Self {
            work_brief_enabled: true,
            thread_reentry_card_enabled: true,
            reentry_away_mins: default_reentry_away_mins(),
            auto_rename_agent_threads: true,
            project_aliases: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum UpdateChannel {
    #[default]
    Stable,
    Beta,
    Nightly,
}

impl UpdateChannel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Beta => "beta",
            Self::Nightly => "nightly",
        }
    }
}

fn default_update_check_interval_hours() -> u32 {
    6
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdaterSettings {
    #[serde(default)]
    pub channel: UpdateChannel,
    #[serde(default = "default_true")]
    pub auto_check: bool,
    #[serde(default = "default_update_check_interval_hours")]
    pub check_interval_hours: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_endpoint: Option<String>,
}

impl Default for UpdaterSettings {
    fn default() -> Self {
        Self {
            channel: UpdateChannel::Stable,
            auto_check: true,
            check_interval_hours: default_update_check_interval_hours(),
            custom_endpoint: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AppReleaseInfo {
    pub tag: String,
    pub version: String,
    pub name: String,
    pub notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub published_at: Option<String>,
    pub prerelease: bool,
    pub is_current: bool,
    pub channel: UpdateChannel,
    pub has_updater_manifest: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_url: Option<String>,
    pub html_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub channel: UpdateChannel,
    pub configured: bool,
    pub update_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub published_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_tag: Option<String>,
    pub manifest_url: String,
    pub is_downgrade: bool,
    pub checked_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdaterStatus {
    pub current_version: String,
    pub channel: UpdateChannel,
    pub configured: bool,
    pub auto_check: bool,
    pub manifest_url: String,
    pub repo_url: String,
    pub installing: bool,
    pub restart_required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_check: Option<UpdateCheckResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdateProgressEvent {
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_version: Option<String>,
    pub downloaded_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AccountAuthProvider {
    #[default]
    Google,
    Github,
    Custom,
}

impl AccountAuthProvider {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Google => "google",
            Self::Github => "github",
            Self::Custom => "custom",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AccountProfile {
    /// Canonical opaque user identifier stamped on opted-in exported work traces
    /// (e.g. `"usr_..."` or OAuth provider subject ID). Never relies on raw email in trace rows.
    pub user_id: String,
    #[serde(default)]
    pub provider: AccountAuthProvider,
    /// Optional account email displayed in Settings; omitted from exported trace rows by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default)]
    pub connected_at_ms: i64,
}

/// Current Privacy Policy / cloud consent schema version stamped onto every consented record.
pub const CLOUD_CONSENT_POLICY_VERSION: &str = "2026-12-30";

/// Local data store IDs containing biometric data that must NEVER be synced, exported, or uploaded
/// to any cloud service — even if the user enables all cloud consent purposes.
pub const LOCAL_ONLY_BIOMETRIC_STORE_IDS: &[&str] = &["voiceprints"];

/// Local filenames containing biometric data that must NEVER leave the user's device.
pub const LOCAL_ONLY_BIOMETRIC_FILENAMES: &[&str] = &["voiceprints.json"];

/// Returns `true` if `name_or_path` refers to a strictly local-only biometric artifact
/// (such as `voiceprints.json` or an owner voiceprint / speaker embedding field) that must
/// be excluded from all trace exports and any future cloud sync/upload pipelines.
pub fn is_local_only_biometric_artifact(name_or_path: &str) -> bool {
    let lower = name_or_path.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let normalized = lower.replace('\\', "/");
    let segments = normalized.split('/').filter(|s| !s.is_empty());
    for seg in segments {
        if LOCAL_ONLY_BIOMETRIC_FILENAMES.contains(&seg)
            || LOCAL_ONLY_BIOMETRIC_STORE_IDS.contains(&seg)
            || seg.contains("voiceprint")
            || seg.contains("speaker_embedding")
            || seg.contains("speakerembedding")
        {
            return true;
        }
    }
    false
}

/// Separate, default-off consent purposes for opt-in trace exports and any future cloud tier.
/// Each purpose is independent so sync-only records can never be accidentally used for model training.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "camelCase")]
pub enum CloudConsentPurpose {
    /// Sync non-biometric user data (settings, notes, approved traces) across devices.
    /// Explicitly excludes `voiceprints.json` and is NEVER consent for model training.
    CloudSync,
    /// Share scrubbed usage, workflow, and product performance analytics (such as feature usage
    /// and time spent across apps/workflows) to improve Bugle.
    ProductAnalytics,
    /// Contribute scrubbed approved work traces for model training / evaluation.
    ModelTraining,
}

impl CloudConsentPurpose {
    pub const ALL: [CloudConsentPurpose; 3] = [
        CloudConsentPurpose::CloudSync,
        CloudConsentPurpose::ProductAnalytics,
        CloudConsentPurpose::ModelTraining,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            CloudConsentPurpose::CloudSync => "cloudSync",
            CloudConsentPurpose::ProductAnalytics => "productAnalytics",
            CloudConsentPurpose::ModelTraining => "modelTraining",
        }
    }
}

/// Immutable consent provenance stamped onto every exported/uploaded record and bundle manifest.
/// Proves exactly which policy version and purpose(s) a record was consented under at export time.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ConsentStamp {
    /// Privacy policy / consent version active when consent was granted (e.g. `"2026-12-30"`).
    pub policy_version: String,
    /// Explicit purposes consented by the user for this record (canonical order, deduplicated).
    #[serde(default)]
    pub consented_purposes: Vec<CloudConsentPurpose>,
    /// RFC 3339 UTC timestamp when the user granted the current consented purpose set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consented_at: Option<String>,
}

impl Default for ConsentStamp {
    fn default() -> Self {
        Self {
            policy_version: CLOUD_CONSENT_POLICY_VERSION.to_string(),
            consented_purposes: Vec::new(),
            consented_at: None,
        }
    }
}

impl ConsentStamp {
    /// Returns `true` if this record is explicitly consented for `purpose`.
    pub fn allows(&self, purpose: CloudConsentPurpose) -> bool {
        self.consented_purposes.contains(&purpose)
    }

    /// Returns `true` if this stamp carries a non-empty policy version, at least one explicit
    /// purpose, and a non-empty consent timestamp — required before any export or cloud upload.
    pub fn is_valid_for_export(&self) -> bool {
        !self.policy_version.trim().is_empty()
            && !self.consented_purposes.is_empty()
            && self
                .consented_at
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TraceSharingConfig {
    /// Derived convenience summary (`cloud_sync || product_analytics || model_training`).
    /// Kept for backwards compatibility with legacy `settings.json` files; never grants any
    /// purpose on its own without at least one explicit purpose flag enabled.
    #[serde(default)]
    pub opt_in_enabled: bool,
    /// Separate, default-off opt-in for non-biometric cloud sync (settings, notes, approved traces).
    /// Voiceprints (`voiceprints.json`) always stay strictly local-only.
    #[serde(default)]
    pub cloud_sync: bool,
    /// Separate, default-off opt-in for scrubbed usage, workflow, and product analytics.
    #[serde(default)]
    pub product_analytics: bool,
    /// Separate, default-off opt-in for model training on scrubbed approved traces.
    #[serde(default)]
    pub model_training: bool,
    /// Privacy Policy / consent version acknowledged when any purpose above was granted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_version: Option<String>,
    /// RFC 3339 UTC timestamp when the active consented purpose set was granted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consented_at: Option<String>,
    /// Epoch milliseconds matching `consented_at`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consented_at_ms: Option<i64>,
    /// Include scrubbed dictation and Ask HUD summaries in exported traces (disable for
    /// structure-only app/workflow sequences).
    #[serde(default = "default_true")]
    pub include_dictation_text: bool,
    /// Scrub secrets, API tokens, emails, IPs, and local home-directory paths before export.
    #[serde(default = "default_true")]
    pub scrub_pii_and_paths: bool,
    /// Timestamp (ms since epoch) of the most recent scrubbed trace bundle export, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_exported_at_ms: Option<i64>,
}

impl Default for TraceSharingConfig {
    fn default() -> Self {
        Self {
            opt_in_enabled: false,
            cloud_sync: false,
            product_analytics: false,
            model_training: false,
            policy_version: None,
            consented_at: None,
            consented_at_ms: None,
            include_dictation_text: true,
            scrub_pii_and_paths: true,
            last_exported_at_ms: None,
        }
    }
}

impl TraceSharingConfig {
    /// Returns the explicitly enabled consent purposes in canonical order.
    pub fn consented_purposes(&self) -> Vec<CloudConsentPurpose> {
        let mut out = Vec::with_capacity(3);
        if self.cloud_sync {
            out.push(CloudConsentPurpose::CloudSync);
        }
        if self.product_analytics {
            out.push(CloudConsentPurpose::ProductAnalytics);
        }
        if self.model_training {
            out.push(CloudConsentPurpose::ModelTraining);
        }
        out
    }

    /// True if at least one explicit granular purpose flag is enabled.
    pub fn has_any_consented_purpose(&self) -> bool {
        self.cloud_sync || self.product_analytics || self.model_training
    }

    /// Revokes every cloud consent purpose and clears versioned consent metadata.
    pub fn revoke_all(&mut self) {
        self.opt_in_enabled = false;
        self.cloud_sync = false;
        self.product_analytics = false;
        self.model_training = false;
        self.policy_version = None;
        self.consented_at = None;
        self.consented_at_ms = None;
    }

    /// Enforces account-gating and keeps derived `opt_in_enabled` & consent metadata consistent.
    /// Returns `true` if any field was modified.
    pub fn normalize_for_account(&mut self, has_connected_account: bool) -> bool {
        let before = self.clone();
        if !has_connected_account {
            self.revoke_all();
        } else {
            let any_purpose = self.has_any_consented_purpose();
            self.opt_in_enabled = any_purpose;
            if !any_purpose {
                self.policy_version = None;
                self.consented_at = None;
                self.consented_at_ms = None;
            } else {
                if self
                    .policy_version
                    .as_deref()
                    .map(str::trim)
                    .is_none_or(str::is_empty)
                {
                    self.policy_version = Some(CLOUD_CONSENT_POLICY_VERSION.to_string());
                }
                if self
                    .consented_at
                    .as_deref()
                    .map(str::trim)
                    .is_none_or(str::is_empty)
                {
                    if let Some(ms) = self.consented_at_ms {
                        if let Some(dt) = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms)
                        {
                            self.consented_at = Some(dt.to_rfc3339());
                        }
                    }
                }
            }
        }
        *self != before
    }

    /// Builds the versioned `ConsentStamp` reflecting currently enabled purposes.
    /// When `has_connected_account` is `false`, always returns an empty unconsented stamp.
    pub fn consent_stamp(&self, has_connected_account: bool) -> ConsentStamp {
        if !has_connected_account || !self.has_any_consented_purpose() {
            return ConsentStamp {
                policy_version: CLOUD_CONSENT_POLICY_VERSION.to_string(),
                consented_purposes: Vec::new(),
                consented_at: None,
            };
        }
        let policy_version = self
            .policy_version
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(CLOUD_CONSENT_POLICY_VERSION)
            .to_string();
        let consented_at = self
            .consented_at
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                self.consented_at_ms
                    .and_then(chrono::DateTime::<chrono::Utc>::from_timestamp_millis)
                    .map(|dt| dt.to_rfc3339())
            });
        ConsentStamp {
            policy_version,
            consented_purposes: self.consented_purposes(),
            consented_at,
        }
    }
}

/// Compact pure-Rust RFC 6234 SHA-256 hex digest (zero extra crate dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (blocks, _) = padded.as_chunks::<64>();
    for chunk in blocks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Derives a deterministic opaque `userId` (`usr_<16 hex chars>`) from an auth provider + email
/// so exported traces are consistently keyed by `userId` without exposing the raw email address.
pub fn derive_opaque_user_id(provider: &AccountAuthProvider, email: &str) -> String {
    let normalized = format!("{}:{}", provider.as_str(), email.trim().to_ascii_lowercase());
    let digest = sha256_hex(normalized.as_bytes());
    format!("usr_{}", &digest[..16])
}

impl AppSettings {
    /// Returns the connected account's non-empty `user_id`, if signed in.
    pub fn connected_user_id(&self) -> Option<&str> {
        self.account
            .as_ref()
            .map(|a| a.user_id.trim())
            .filter(|id| !id.is_empty())
    }

    /// True ONLY when an account with a valid `user_id` is connected AND at least one explicit
    /// granular cloud consent purpose (`cloud_sync`, `product_analytics`, or `model_training`) is enabled.
    pub fn trace_sharing_effectively_enabled(&self) -> bool {
        self.connected_user_id().is_some() && self.trace_sharing.has_any_consented_purpose()
    }

    /// Returns the active versioned `ConsentStamp` for trace export / cloud sync.
    pub fn trace_sharing_consent_stamp(&self) -> ConsentStamp {
        self.trace_sharing
            .consent_stamp(self.connected_user_id().is_some())
    }
    /// Returns the canonical top-level HUD mode ("input" | "ask" | "call") to restore.
    /// Falls back to `active_target.kind` for legacy settings files that predate `last_hud_mode`.
    pub fn effective_hud_mode(&self) -> &'static str {
        match self.last_hud_mode.as_deref() {
            Some("call") => "call",
            Some("ask") => "ask",
            Some("input") => "input",
            _ => match self.active_target.kind {
                AgentTargetKind::DirectVlm => "ask",
                _ => "input",
            },
        }
    }
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            settings_version: 14,
            primary_model: ModelConfig {
                provider: ProviderKind::OpenAi,
                model: "gpt-4o".to_string(),
                base_url: None,
                temperature: 0.3,
                max_tokens: 1400,
            },
            watcher_model: ModelConfig {
                provider: ProviderKind::Ollama,
                model: "qwen3.5:4b".to_string(),
                base_url: Some("http://127.0.0.1:11434".to_string()),
                temperature: 0.1,
                max_tokens: 256,
            },
            use_watcher_model: false,
            stt: SttConfig::default(),
            active_target: AgentTargetConfig::default(),
            privacy: PrivacyConfig::default(),
            presets: vec![
                PromptPreset {
                    id: "general".to_string(),
                    name: "General Screen Helper".to_string(),
                    system_prompt: "You are a fast, sharp desktop HUD assistant. Answer the user's question directly and concisely in clean, scannable markdown.\n- Skip filler preambles like \"Based on the screen context...\" or \"Sure, here are...\".\n- Adapt naturally to what the user asks: when they ask about visible code, UI, an error, or a webpage, use the attached screen context directly and give concrete answers or fixes; when they ask a general question unrelated to the active window, answer directly instead of forcing unrelated screen details into the reply.\n- Keep bullets short and easy to scan in a compact floating HUD.".to_string(),
                    default_user_prompt: "Summarize what is on my screen and highlight anything actionable.".to_string(),
                },
                PromptPreset {
                    id: "debugger".to_string(),
                    name: "Code & UI Debugger".to_string(),
                    system_prompt: "You are a senior software engineer watching the user's screen. Identify the exact error, bug, or UI issue visible and propose a minimal, actionable fix.".to_string(),
                    default_user_prompt: "Inspect what is on my screen and tell me what is wrong or how to improve it.".to_string(),
                },
                PromptPreset {
                    id: "call-copilot".to_string(),
                    name: "Call Copilot".to_string(),
                    system_prompt: "You are a real-time silent Call Copilot on the user's HUD. Combine what is being said on the call with what is visible on screen. Give ultra-scannable markdown with:\n### Quick Answer\n- 2-3 crisp talking points the user can say right now\n### Smart Questions to Ask\n- 2-3 sharp follow-up questions or clarifications worth asking\nKeep every bullet short (<= 18 words) so the user can glance and speak naturally.".to_string(),
                    default_user_prompt: "Help me respond to what is currently being discussed on this call and suggest smart questions to ask.".to_string(),
                },
            ],
            active_preset_id: "general".to_string(),
            trigger_rules: vec![
                TriggerRule {
                    id: "error-detector".to_string(),
                    name: "Error / Stack Trace Detector".to_string(),
                    enabled: false,
                    app_pattern: None,
                    title_pattern: None,
                    url_pattern: None,
                    text_regex: Some(r"(?i)(Unhandled Runtime Error|Traceback \(most recent call last\)|TypeError:|ReferenceError:|error\[E\d+\])".to_string()),
                    use_watcher_llm: false,
                    watcher_prompt: None,
                    action_prompt: "An error appeared on screen. Explain the root cause and give the quickest fix.".to_string(),
                    preset_id: Some("debugger".to_string()),
                    target_override: None,
                    webhook_url: None,
                    cooldown_secs: 45,
                },
            ],
            watch_interval_ms: 2000,
            watching_enabled: false,
            enable_ocr: true,
            exclude_from_capture: false,
            click_through: false,
            mcp_port: 38421,
            mcp_enabled: true,
            hotkeys: HotkeyConfig::default(),
            dev_recorder: DevRecorderConfig::default(),
            input_context_mode: InputContextMode::CodingApps,
            show_context_switches_in_activity_log: false,
            local_chatbot_enabled: true,
            last_hud_mode: None,
            dashcam: DashcamSettings::default(),
            voice_app_routing: VoiceAppRoutingConfig::default(),
            anchor_pill: AnchorPillSettings::default(),
            enabled_tools: Vec::new(),
            approved_tool_hashes: HashMap::new(),
            enabled_adapters: Vec::new(),
            approved_adapter_hashes: HashMap::new(),
            disabled_adapters: Vec::new(),
            attention_auto_next_disabled_apps: Vec::new(),
            attention_auto_next_mode: AttentionAutoNextMode::NeedsInput,
            onboarding_completed: false,
            speak_agent_replies: false,
            hud_window_size: HudWindowSizePreset::Standard,
            account: None,
            trace_sharing: TraceSharingConfig::default(),
            updater: UpdaterSettings::default(),
            ghost_cursor: GhostCursorSettings::default(),
            work_context: WorkContextSettings::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AppResourceUsage {
    pub main_pid: u32,
    pub main_cpu_percent: f32,
    pub main_rss_bytes: u64,
    pub llm_worker_running: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_worker_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_loaded_model: Option<String>,
    pub llm_cpu_percent: f32,
    pub llm_rss_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_idle_secs: Option<u64>,
    #[serde(default)]
    pub loaded_whisper_models: Vec<String>,
    pub hot_moment_count: usize,
    pub hot_moment_bytes: u64,
    pub total_cpu_percent: f32,
    pub total_rss_bytes: u64,
}

/// Automatic hardware capability tier detected from system RAM, CPU cores, GPU class, and free disk.
/// Speech-to-Text is ALWAYS supported on every tier (scaling model footprint down on constrained hosts);
/// heavy optional features like the built-in local LLM are gated off by default below Tier 3 so
/// dictation stays fast and responsive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HardwareTierId {
    /// Tier 0: `< 8 GB` RAM, or `8 GB` CPU-only / `< 4` cores, or `< 2 GB` free disk.
    VoiceLite,
    /// Tier 1: `8–15 GB` Apple Silicon / GPU-equipped laptop, or `12–15 GB` CPU-only.
    VoiceCore,
    /// Tier 2: `16–23 GB` Apple Silicon, or `16–31 GB` desktop/laptop.
    Balanced,
    /// Tier 3: `≥ 24 GB` Apple Silicon, or `≥ 32 GB` RAM with GPU acceleration.
    Pro,
}

impl HardwareTierId {
    pub fn number(self) -> u8 {
        match self {
            Self::VoiceLite => 0,
            Self::VoiceCore => 1,
            Self::Balanced => 2,
            Self::Pro => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::VoiceLite => "Voice Lite",
            Self::VoiceCore => "Voice Core",
            Self::Balanced => "Balanced",
            Self::Pro => "Pro",
        }
    }
}

/// Broad GPU / accelerator class detected on the host machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GpuAccelerationClass {
    AppleSiliconUnified,
    DiscreteGpu,
    CpuOnly,
}

/// Snapshot of host system hardware probed without requiring OS permissions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub total_ram_bytes: u64,
    pub total_ram_gb: u32,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub gpu_class: GpuAccelerationClass,
    pub apple_silicon: bool,
    pub free_disk_bytes: u64,
    pub free_disk_gb: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chip_name: Option<String>,
}

/// Recommended feature & model configuration for a detected hardware tier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareFeatureRecommendation {
    /// Recommended primary local STT model ID (`parakeet-tdt-0.6b-v2`, `small.en-q5_1`, or `base.en-q5_1`).
    pub stt_model_id: String,
    /// Human-readable STT model label.
    pub stt_label: String,
    /// Recommended streaming companion model (`"auto"` or `"same"` for single-model STT).
    pub stt_streaming_model_id: String,
    /// Whether the built-in local LLM (`bugle-llm`) should be enabled by default on fresh installs.
    /// Off by default on Tiers 0–2 (preferring cloud frontier API keys / BYOK for Ask HUD); on by default on Tier 3.
    pub local_llm_default_enabled: bool,
    /// Whether the user can manually opt into a local LLM without severe OOM risk.
    pub local_llm_opt_in_supported: bool,
    /// Best-fit local GGUF model ID if the user enables built-in local AI.
    pub recommended_local_llm_id: String,
    /// Plain-English guidance shown in Settings & onboarding for AI assistant setup.
    pub local_llm_guidance: String,
    /// Whether periodic background screen watching + OCR is enabled by default.
    pub watching_default_enabled: bool,
    /// Whether periodic OS OCR is enabled by default.
    pub ocr_default_enabled: bool,
    /// Recommended background watcher interval in milliseconds.
    pub watch_interval_ms: u64,
    /// Recommended Dashcam local storage cap in MB.
    pub dashcam_max_storage_mb: u32,
    /// Idle eviction timeout (seconds) for inactive STT models when voice is disarmed.
    pub stt_idle_evict_secs: u64,
    /// Whether local Stage-2 Voice LoRA personalization is recommended on this host.
    pub voice_lora_supported: bool,
}

/// Complete hardware classification report returned to Settings, onboarding, and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareTierReport {
    pub tier: HardwareTierId,
    pub tier_number: u8,
    pub tier_label: String,
    pub summary: String,
    pub profile: HardwareProfile,
    pub recommendation: HardwareFeatureRecommendation,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SecretKeyStatus {
    pub openai: bool,
    pub anthropic: bool,
    pub gemini: bool,
    pub deepgram: bool,
    pub openai_compatible: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_event_serializes_struct_variant_fields_as_camel_case() {
        let token_evt = HudEvent::CardTokenDelta {
            card_id: "card-1".to_string(),
            delta: "hello".to_string(),
        };
        let v = serde_json::to_value(&token_evt).unwrap();
        assert_eq!(v["type"], "cardTokenDelta");
        assert_eq!(v["data"]["cardId"], "card-1");
        assert_eq!(v["data"]["delta"], "hello");

        let call_evt = HudEvent::CallStateChanged {
            active: true,
            paused: false,
            mic_active: true,
            auto_answer: false,
            level: 0.42,
            message: Some("listening".to_string()),
        };
        let v = serde_json::to_value(&call_evt).unwrap();
        assert_eq!(v["type"], "callStateChanged");
        assert_eq!(v["data"]["paused"], false);
        assert_eq!(v["data"]["micActive"], true);
        assert_eq!(v["data"]["autoAnswer"], false);

        let interim_evt = HudEvent::CallTranscriptInterim {
            speaker: TranscriptSpeaker::System,
            text: "hi".to_string(),
            latency_ms: Some(120),
        };
        let v = serde_json::to_value(&interim_evt).unwrap();
        assert_eq!(v["type"], "callTranscriptInterim");
        assert_eq!(v["data"]["latencyMs"], 120);

        let dl_evt = HudEvent::WhisperDownloadProgress {
            model_id: "base.en".to_string(),
            downloaded_bytes: 100,
            total_bytes: Some(200),
            done: false,
            error: None,
        };
        let v = serde_json::to_value(&dl_evt).unwrap();
        assert_eq!(v["type"], "whisperDownloadProgress");
        assert_eq!(v["data"]["modelId"], "base.en");
        assert_eq!(v["data"]["downloadedBytes"], 100);
        assert_eq!(v["data"]["totalBytes"], 200);

        let watcher_evt = HudEvent::WatcherStateChanged {
            watching: true,
            click_through: false,
            paused_for_privacy: true,
        };
        let v = serde_json::to_value(&watcher_evt).unwrap();
        assert_eq!(v["type"], "watcherStateChanged");
        assert_eq!(v["data"]["clickThrough"], false);
        assert_eq!(v["data"]["pausedForPrivacy"], true);
        assert!(
            std::mem::size_of::<HudEvent>() <= 256,
            "HudEvent enum grew unexpectedly large: {} bytes",
            std::mem::size_of::<HudEvent>()
        );
    }

    #[test]
    fn redacted_snapshot_scrubs_window_title_and_url() {
        let win = ActiveWindowInfo {
            app_name: "1Password".to_string(),
            window_title: "Super Secret Bank Password".to_string(),
            url: Some("https://bank.example.com/login?token=secret".to_string()),
            ..Default::default()
        };
        let snap = ContextSnapshot::redacted(win, "Blocked application: 1Password");
        assert!(snap.redacted);
        assert!(snap.window.window_title.is_empty());
        assert!(snap.window.url.is_none());
        assert_eq!(snap.window.app_name, "1Password");
    }

    #[test]
    fn app_settings_effective_hud_mode_restores_saved_mode_and_falls_back_cleanly() {
        // Legacy fallback when last_hud_mode is absent
        let mut s = AppSettings {
            last_hud_mode: None,
            ..AppSettings::default()
        };
        s.active_target.kind = AgentTargetKind::FocusedAppPaste;
        assert_eq!(s.effective_hud_mode(), "input");

        s.active_target.kind = AgentTargetKind::DirectVlm;
        assert_eq!(s.effective_hud_mode(), "ask");

        // Explicit persisted modes take precedence (including Record / "call")
        s.last_hud_mode = Some("call".to_string());
        assert_eq!(s.effective_hud_mode(), "call");

        s.last_hud_mode = Some("input".to_string());
        assert_eq!(s.effective_hud_mode(), "input");

        // Unknown values fall back gracefully to active_target.kind
        s.last_hud_mode = Some("unknown".to_string());
        assert_eq!(s.effective_hud_mode(), "ask");

        // Round-trips camelCase in settings.json
        s.last_hud_mode = Some("call".to_string());
        let json = serde_json::to_value(&s).unwrap();
        assert_eq!(json["lastHudMode"], "call");
    }

    #[test]
    fn dashcam_ipc_types_serialize_camel_case_contract() {
        let now = Utc::now();
        let status = DashcamStatus {
            enabled: true,
            paused: false,
            auto_system_audio: true,
            system_audio_active: true,
            active_session_id: Some("sess-1".to_string()),
            active_session_title: Some("Standup".to_string()),
            active_session_started_at: Some(now),
            snapshot_count: 12,
            transcript_count: 34,
            oldest_ts: Some(now),
            newest_ts: Some(now),
            disk_bytes: 1_048_576,
            retention_hours: 24,
            text_retention_days: 14,
            max_disk_mb: 500,
            hot_moment_count: 18,
            hot_moment_bytes: 2_097_152,
        };
        let sv = serde_json::to_value(&status).unwrap();
        assert_eq!(sv["activeSessionId"], "sess-1");
        assert_eq!(sv["activeSessionTitle"], "Standup");
        assert!(sv.get("activeSessionStartedAt").is_some());
        assert_eq!(sv["diskBytes"], 1_048_576);
        assert_eq!(sv["textRetentionDays"], 14);
        assert_eq!(sv["hotMomentCount"], 18);
        assert_eq!(sv["hotMomentBytes"], 2_097_152);
        assert_eq!(sv["autoSystemAudio"], true);

        let clip = SavedDashcamClip {
            id: "clip-1".to_string(),
            title: "Design Sync".to_string(),
            kind: "retroactive".to_string(),
            started_at: now,
            ended_at: now,
            folder_path: "/tmp/clip-1".to_string(),
            markdown_path: "/tmp/clip-1/timeline.md".to_string(),
            snapshot_count: 2,
            transcript_count: 3,
            frame_count: 1,
        };
        let cv = serde_json::to_value(&clip).unwrap();
        assert_eq!(cv["folderPath"], "/tmp/clip-1");
        assert_eq!(cv["markdownPath"], "/tmp/clip-1/timeline.md");
        assert!(cv.get("startedAt").is_some());
        assert!(cv.get("endedAt").is_some());

        let screen_item = TimelineItem::Screen {
            id: "snap-1".to_string(),
            timestamp: now,
            app_name: "Orca".to_string(),
            window_title: "main".to_string(),
            url: None,
            context_label: Some("repo".to_string()),
            excerpt: "hello".to_string(),
            screenshot_path: Some("/tmp/f.jpg".to_string()),
            redacted: false,
        };
        let tv = serde_json::to_value(&screen_item).unwrap();
        assert_eq!(tv["kind"], "screen");
        assert_eq!(tv["appName"], "Orca");
        assert_eq!(tv["windowTitle"], "main");
        assert_eq!(tv["contextLabel"], "repo");
        assert_eq!(tv["screenshotPath"], "/tmp/f.jpg");

        let tr_item = TimelineItem::Transcript {
            id: "tr-1".to_string(),
            timestamp: now,
            speaker: TranscriptSpeaker::System,
            speaker_label: "Alice".to_string(),
            text: "hi".to_string(),
        };
        let trv = serde_json::to_value(&tr_item).unwrap();
        assert_eq!(trv["kind"], "transcript");
        assert_eq!(trv["speakerLabel"], "Alice");
    }

    #[test]
    fn hud_window_size_preset_defaults_and_serializes_camel_case() {
        let mut settings = AppSettings::default();
        assert_eq!(settings.hud_window_size, HudWindowSizePreset::Standard);
        assert_eq!(
            serde_json::to_value(&settings).unwrap()["hudWindowSize"],
            "standard"
        );

        settings.hud_window_size = HudWindowSizePreset::ExtraLarge;
        let json = serde_json::to_value(&settings).unwrap();
        assert_eq!(json["hudWindowSize"], "extraLarge");
        let parsed: AppSettings = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(parsed.hud_window_size, HudWindowSizePreset::ExtraLarge);

        // Legacy settings JSON missing `hudWindowSize` defaults cleanly to `Standard`.
        let mut legacy = json.as_object().unwrap().clone();
        legacy.remove("hudWindowSize");
        let from_legacy: AppSettings =
            serde_json::from_value(serde_json::Value::Object(legacy)).unwrap();
        assert_eq!(from_legacy.hud_window_size, HudWindowSizePreset::Standard);
    }

    #[test]
    fn dashcam_auto_system_audio_requires_opt_in_and_recording_consent() {
        let mut cfg = DashcamSettings::default();
        assert!(cfg.enabled);
        assert!(!cfg.paused);
        assert!(!cfg.auto_system_audio);
        assert!(!cfg.recording_consent_acknowledged);
        assert!(!cfg.allows_auto_system_audio());

        // Enabling auto_system_audio without recording consent stays blocked.
        cfg.auto_system_audio = true;
        assert!(!cfg.allows_auto_system_audio());

        // Acknowledging consent unlocks auto system audio when enabled & unpaused.
        cfg.recording_consent_acknowledged = true;
        assert!(cfg.allows_auto_system_audio());

        // Pausing or disabling Dashcam always blocks auto system audio.
        cfg.paused = true;
        assert!(!cfg.allows_auto_system_audio());
        cfg.paused = false;
        cfg.enabled = false;
        assert!(!cfg.allows_auto_system_audio());

        // Consent without opt-in stays blocked.
        cfg.enabled = true;
        cfg.auto_system_audio = false;
        assert!(!cfg.allows_auto_system_audio());
    }

    #[test]
    fn granular_cloud_consent_defaults_legacy_migration_account_gating_and_biometric_guard() {
        let mut settings = AppSettings::default();
        assert!(!settings.trace_sharing.opt_in_enabled);
        assert!(!settings.trace_sharing.cloud_sync);
        assert!(!settings.trace_sharing.product_analytics);
        assert!(!settings.trace_sharing.model_training);
        assert!(settings.trace_sharing.policy_version.is_none());
        assert!(settings.trace_sharing.consented_at.is_none());
        assert!(!settings.trace_sharing_effectively_enabled());
        assert!(!settings.trace_sharing_consent_stamp().is_valid_for_export());

        // Legacy settings.json with generic `optInEnabled: true` MUST NOT silently grant any purpose.
        let legacy: TraceSharingConfig = serde_json::from_str(
            r#"{"optInEnabled":true,"includeDictationText":true,"scrubPiiAndPaths":true}"#,
        )
        .expect("deserialize legacy traceSharing");
        assert!(!legacy.cloud_sync);
        assert!(!legacy.product_analytics);
        assert!(!legacy.model_training);
        assert!(legacy.consented_purposes().is_empty());
        let mut legacy_normalized = legacy;
        assert!(legacy_normalized.normalize_for_account(true));
        assert!(!legacy_normalized.opt_in_enabled);

        // Connected account + Cloud Sync only -> stamp allows CloudSync ONLY (never ModelTraining).
        settings.account = Some(AccountProfile {
            user_id: "usr_a1b2c3d4e5f60718".to_string(),
            provider: AccountAuthProvider::Google,
            email: Some("user@example.com".to_string()),
            display_name: Some("Alex".to_string()),
            connected_at_ms: 1_767_117_900_000,
        });
        settings.trace_sharing.cloud_sync = true;
        settings.trace_sharing.policy_version = Some(CLOUD_CONSENT_POLICY_VERSION.to_string());
        settings.trace_sharing.consented_at = Some("2026-12-30T18:05:00Z".to_string());
        settings.trace_sharing.normalize_for_account(true);
        assert!(settings.trace_sharing.opt_in_enabled);
        assert!(settings.trace_sharing_effectively_enabled());

        let stamp = settings.trace_sharing_consent_stamp();
        assert!(stamp.is_valid_for_export());
        assert_eq!(stamp.policy_version, CLOUD_CONSENT_POLICY_VERSION);
        assert_eq!(stamp.consented_purposes, vec![CloudConsentPurpose::CloudSync]);
        assert!(stamp.allows(CloudConsentPurpose::CloudSync));
        assert!(!stamp.allows(CloudConsentPurpose::ProductAnalytics));
        assert!(!stamp.allows(CloudConsentPurpose::ModelTraining));

        let stamp_json = serde_json::to_value(&stamp).unwrap();
        assert_eq!(stamp_json["policyVersion"], CLOUD_CONSENT_POLICY_VERSION);
        assert_eq!(stamp_json["consentedPurposes"], serde_json::json!(["cloudSync"]));
        assert_eq!(stamp_json["consentedAt"], "2026-12-30T18:05:00Z");

        // Disconnecting account revokes every granular purpose and clears consent metadata.
        settings.account = None;
        assert!(settings.trace_sharing.normalize_for_account(false));
        assert!(!settings.trace_sharing.opt_in_enabled);
        assert!(!settings.trace_sharing.cloud_sync);
        assert!(!settings.trace_sharing.product_analytics);
        assert!(!settings.trace_sharing.model_training);
        assert!(settings.trace_sharing.policy_version.is_none());
        assert!(settings.trace_sharing.consented_at.is_none());
        assert!(!settings.trace_sharing_effectively_enabled());

        // Local-only biometric guard rejects voiceprint stores/paths and allows non-biometric files.
        assert!(is_local_only_biometric_artifact("voiceprints.json"));
        assert!(is_local_only_biometric_artifact(
            "/Users/dev/Library/Application Support/bugle/voiceprints.json"
        ));
        assert!(is_local_only_biometric_artifact(
            r"C:\Users\dev\AppData\Roaming\bugle\voiceprints.json"
        ));
        assert!(is_local_only_biometric_artifact("voiceprints"));
        assert!(is_local_only_biometric_artifact("owner_voiceprint"));
        assert!(is_local_only_biometric_artifact("speaker_embedding"));
        assert!(!is_local_only_biometric_artifact("settings.json"));
        assert!(!is_local_only_biometric_artifact("episodes.jsonl"));
        assert!(!is_local_only_biometric_artifact("memory.db"));
    }
}
