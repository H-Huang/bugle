import React, { lazy, Suspense } from "react";
import ReactDOM from "react-dom/client";
import "./styles.css";

const isAnchorPillView =
  new URLSearchParams(window.location.search).get("view") === "anchor-pill";

const RootView = isAnchorPillView
  ? lazy(() => import("./anchor/AnchorPillApp"))
  : lazy(() => import("./App"));

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Suspense fallback={null}>
      <RootView />
    </Suspense>
  </React.StrictMode>
);
