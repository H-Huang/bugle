export type DataExplorerSection =
  | "overview"
  | "voice"
  | "timeline"
  | "database"
  | "episodes";

export function storeIdToExplorerSection(storeId: string): DataExplorerSection {
  switch (storeId) {
    case "voiceDataset":
    case "dictationRepros":
    case "personalLora":
      return "voice";
    case "dashcam":
    case "transcriptSessions":
    case "devRecorder":
      return "database";
    case "activityLog":
    case "dictationTraces":
      return "timeline";
    default:
      return "overview";
  }
}

export function normalizeExplorerSection(
  raw: string | null | undefined
): DataExplorerSection {
  switch ((raw ?? "").trim()) {
    case "voice":
    case "voiceDataset":
    case "voice_dataset":
    case "dictationRepros":
    case "personalLora":
      return "voice";
    case "timeline":
    case "activity":
    case "activityLog":
    case "dictationTraces":
      return "timeline";
    case "database":
    case "db":
    case "dashcam":
    case "transcriptSessions":
    case "devRecorder":
      return "database";
    case "episodes":
    case "work_episodes":
      return "episodes";
    default:
      return "overview";
  }
}
