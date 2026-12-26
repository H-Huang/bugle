import React from "react";
import ReactDOM from "react-dom/client";
import AnchorPillApp from "./anchor/AnchorPillApp";
import App from "./App";
import "./styles.css";

const isAnchorPillView =
  new URLSearchParams(window.location.search).get("view") === "anchor-pill";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {isAnchorPillView ? <AnchorPillApp /> : <App />}
  </React.StrictMode>
);
