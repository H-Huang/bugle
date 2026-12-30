import React, { lazy, Suspense } from "react";
import ReactDOM from "react-dom/client";
import {
  CrashErrorBoundary,
  installGlobalFrontendCrashHooks,
} from "./components/CrashErrorBoundary";
import "./styles.css";

installGlobalFrontendCrashHooks();

const viewParam = new URLSearchParams(window.location.search).get("view");

const RootView =
  viewParam === "anchor-pill"
    ? lazy(() => import("./anchor/AnchorPillApp"))
    : viewParam === "data-explorer" || viewParam === "voice-inspector"
      ? lazy(() => import("./settings/LocalDataExplorerApp"))
      : lazy(() => import("./App"));

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <CrashErrorBoundary>
      <Suspense fallback={null}>
        <RootView />
      </Suspense>
    </CrashErrorBoundary>
  </React.StrictMode>
);
