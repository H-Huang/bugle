pub mod contact_sheet;
pub mod providers;
pub mod secrets;
pub mod server;
pub mod tools_api;

pub use providers::{
    complete_once, is_local_endpoint, list_provider_models, probe_local_open_source_model,
    resolve_best_local_model, stream_completion, validate_local_open_source_model, VisionMessage,
};
pub use secrets::{generate_random_hex_token, load_or_create_mcp_token, rotate_mcp_token, SecretStore};
pub use server::{
    build_router, capture_window_with_privacy, fire_webhook, list_visible_windows_with_privacy,
    mcp_registered_tool_names, serve_local_server, start_local_server, AttentionResolveCallback,
    AttentionSnapshotCallback, AttentionUpsertCallback, BusServerState,
    CaptureActiveOptionsCallback, CaptureCallback, CaptureWindowCallback, DashcamStatusCallback,
    DevRuntimeLogsCallback, DevVoiceBundleCallback, DevVoiceEventsCallback, ListWindowsCallback,
    McpSlowCall, McpToolLatencyStats, McpUsageStats, PipelinePerfReport, RuntimeStatusCallback,
    TargetedWindowCaptureResult, VisibleSummaryCallback,
};
pub use tools_api::{
    InvokeToolActionCallback, LlmCompleteCallback, ToolBusBridge, TranscriptionTransitionCallback,
    TypeTextCallback,
};
