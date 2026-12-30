import { useState } from "react";
import { ArrowRight, ChevronRight, Layers } from "lucide-react";
import {
  PIPELINE_STAGES,
  ACTION_SURFACES,
  COMPONENT_GROUPS,
  type ComponentGroupId,
  type PipelineNode,
  type PipelineNodeId,
} from "./pipelineData";

const ALL_SELECTABLE: { key: string; node: PipelineNode }[] = [
  ...PIPELINE_STAGES.map((node) => ({ key: `stage:${node.id}`, node })),
  ...ACTION_SURFACES.map((node) => ({ key: `surface:${node.id}`, node })),
];

// Clean symmetric architectural geometry in 900x296 coordinate space
// Vertical symmetry axis: y = 148
const STAGE_W = 100;
const STAGE_H = 72;
const STAGE_Y = 112; // center = 148, bottom = 184
const STAGE_X = [20, 142, 264, 386, 508];

const SURF_X = 682;
const SURF_W = 198;
const SURF_H = 54;
const SURF_Y = [19, 87, 155, 223]; // centers = 46, 114, 182, 250 (exact midpoint = 148)

interface SchematicEdge {
  id: string;
  d: string;
  onlyWhenActive?: boolean;
}

const EDGES: SchematicEdge[] = [
  // Spine links at y = 148
  { id: "s12", d: "M 120 148 H 142" },
  { id: "s23", d: "M 242 148 H 264" },
  { id: "s34", d: "M 364 148 H 386" },
  { id: "s45", d: "M 486 148 H 508" },

  // Orthogonal bus from Stage 5 (x=608, y=148) -> vertical spine at x=646 -> 4 Surfaces (x=682)
  { id: "bType", d: "M 608 148 H 636 Q 646 148 646 138 V 56 Q 646 46 656 46 H 682" },
  { id: "bAsk", d: "M 608 148 H 636 Q 646 148 646 138 V 124 Q 646 114 656 114 H 682" },
  { id: "bRecord", d: "M 608 148 H 636 Q 646 148 646 158 V 172 Q 646 182 656 182 H 682" },
  { id: "bMcp", d: "M 608 148 H 636 Q 646 148 646 158 V 240 Q 646 250 656 250 H 682" },

  // Clean direct bypass routes (shown when their specific component tab is selected)
  {
    id: "bRecordDirect",
    d: "M 436 184 V 204 Q 436 214 446 214 H 636 Q 646 214 646 204 V 192 Q 646 182 656 182 H 682",
    onlyWhenActive: true,
  },
  {
    id: "bMcpDirect",
    d: "M 314 184 V 240 Q 314 250 324 250 H 682",
    onlyWhenActive: true,
  },
];

function MinimalIcon({ id }: { id: PipelineNodeId }) {
  const strokeProps = {
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.6,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  switch (id) {
    case "capture":
      return (
        <g>
          <rect className="hud-schem-bar b1" x="2" y="5" width="2.2" height="6" rx="1.1" fill="currentColor" />
          <rect className="hud-schem-bar b2" x="6.9" y="2" width="2.2" height="12" rx="1.1" fill="currentColor" />
          <rect className="hud-schem-bar b3" x="11.8" y="4" width="2.2" height="8" rx="1.1" fill="currentColor" />
        </g>
      );
    case "wake":
      return (
        <g {...strokeProps}>
          <path d="M8 1.5L2.5 4v4c0 3.5 2.4 6.2 5.5 7 3.1-.8 5.5-3.5 5.5-7V4L8 1.5z" />
          <path d="M5.7 8.1l1.5 1.5 3.1-3.2" />
        </g>
      );
    case "context":
      return (
        <g {...strokeProps}>
          <rect x="1.5" y="2.5" width="13" height="11" rx="2" />
          <line x1="1.5" y1="6" x2="14.5" y2="6" />
          <line x1="4.5" y1="9.5" x2="9.5" y2="9.5" />
        </g>
      );
    case "stt":
      return (
        <g {...strokeProps}>
          <line x1="2" y1="4.5" x2="11" y2="4.5" />
          <line x1="2" y1="8.2" x2="14" y2="8.2" />
          <line x1="2" y1="11.9" x2="8.5" y2="11.9" />
        </g>
      );
    case "submit":
      return (
        <g {...strokeProps}>
          <polyline points="6 8 2.5 11.5 6 15" />
          <path d="M13.5 2.5v6a3 3 0 0 1-3 3H2.5" />
        </g>
      );
    case "ask":
      return (
        <g {...strokeProps}>
          <path d="M13.5 9.5a2 2 0 0 1-2 2H5l-3 2.5V3.5a2 2 0 0 1 2-2h7.5a2 2 0 0 1 2 2z" />
        </g>
      );
    case "record":
      return (
        <g {...strokeProps}>
          <rect x="1.5" y="4" width="9" height="8" rx="1.6" />
          <path d="M10.5 6.8l4-2.3v7l-4-2.3" />
        </g>
      );
    case "mcp":
      return (
        <g {...strokeProps}>
          <path d="M5.5 2v3.5M10.5 2v3.5M3.5 5.5h9v2.2a4.5 4.5 0 0 1-9 0V5.5zM8 12.2V15" />
        </g>
      );
  }
}

export default function SpeakingToActionMap() {
  const [componentId, setComponentId] = useState<ComponentGroupId>("all");
  const [selectedKey, setSelectedKey] = useState<string>("stage:stt");
  const [subIdx, setSubIdx] = useState<number>(0);

  const activeGroup =
    COMPONENT_GROUPS.find((g) => g.id === componentId) ?? COMPONENT_GROUPS[0];

  const selected =
    (ALL_SELECTABLE.find((item) => item.key === selectedKey) ?? ALL_SELECTABLE[0]).node;

  const activeSub = selected.subParts[subIdx] ?? selected.subParts[0];

  const isFiltered = componentId !== "all";
  const isNodeLit = (id: PipelineNodeId) => activeGroup.activeNodes.includes(id);
  const isEdgeLit = (edgeId: string) => activeGroup.activeEdges.includes(edgeId);

  const selectNode = (key: string) => {
    setSelectedKey(key);
    setSubIdx(0);
  };

  const handleSelectComponent = (next: ComponentGroupId) => {
    setComponentId(next);
    const group = COMPONENT_GROUPS.find((g) => g.id === next);
    if (group) selectNode(group.defaultSelected);
  };

  const navigate = (href: string) => {
    if (typeof window !== "undefined") window.location.href = href;
  };

  return (
    <div className="hud-arch-wrap not-content">
      <div className="hud-schem">
        {/* Component Filter Header (matches sidebar sections 1-to-1) */}
        <div className="hud-schem-head">
          <div className="hud-schem-tabs" role="tablist" aria-label="Filter by component">
            {COMPONENT_GROUPS.map((group) => (
              <button
                key={group.id}
                type="button"
                role="tab"
                aria-selected={componentId === group.id}
                className="hud-schem-tab"
                data-active={componentId === group.id}
                onClick={() => handleSelectComponent(group.id)}
              >
                {group.shortLabel}
              </button>
            ))}
          </div>
          <span className="hud-schem-meta">
            Filter by component · Click any block to inspect · Double-click to open
          </span>
        </div>

        {/* Crisp Architectural Schematic Canvas */}
        <div className="hud-schem-canvas">
          <svg
            viewBox="0 0 900 296"
            className="hud-schem-svg"
            role="img"
            aria-label="Bugle component architecture schematic"
          >
            <text x="20" y="22" className="hud-schem-zone">
              PIPELINE · ON-DEVICE VOICE &amp; CONTEXT
            </text>
            <text x="682" y="13" className="hud-schem-zone">
              ACTION SURFACES
            </text>

            {/* Orthogonal bus edges */}
            {EDGES.map((edge) => {
              const lit = isEdgeLit(edge.id);
              if (edge.onlyWhenActive && !lit) return null;
              const emphasized = isFiltered && lit;
              return (
                <path
                  key={edge.id}
                  d={edge.d}
                  fill="none"
                  className="hud-schem-edge"
                  data-state={emphasized ? "active" : lit ? "normal" : "dim"}
                />
              );
            })}

            {/* Crisp traveling signal pulses */}
            {activeGroup.pulsePaths.map((p) => (
              <circle key={`${componentId}-${p.id}`} r="2.8" className="hud-schem-pulse">
                <animateMotion dur={p.dur} begin={p.begin} repeatCount="indefinite" path={p.d} />
              </circle>
            ))}

            {/* 5 Pipeline Stage Blocks */}
            {PIPELINE_STAGES.map((stage, i) => {
              const x = STAGE_X[i];
              const key = `stage:${stage.id}`;
              const isSelected = selectedKey === key;
              const lit = isNodeLit(stage.id);

              return (
                <g
                  key={key}
                  transform={`translate(${x}, ${STAGE_Y})`}
                  className="hud-schem-node"
                  data-selected={isSelected}
                  data-dim={!lit && !isSelected}
                  role="button"
                  tabIndex={0}
                  aria-expanded={isSelected}
                  aria-label={`${stage.title} (${stage.techTag}) — click to expand, double-click to open`}
                  onClick={() => selectNode(key)}
                  onDoubleClick={() => navigate(stage.href)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectNode(key);
                    }
                  }}
                >
                  <rect
                    x="0"
                    y="0"
                    width={STAGE_W}
                    height={STAGE_H}
                    rx="9"
                    className="hud-schem-box"
                  />
                  <text x="11" y="20" className="hud-schem-num">
                    {stage.badge}
                  </text>
                  <g transform="translate(74, 10)" className="hud-schem-icon">
                    <MinimalIcon id={stage.id} />
                  </g>
                  <text x="11" y="44" className="hud-schem-label">
                    {stage.shortLabel}
                  </text>
                  <text x="11" y="60" className="hud-schem-sub">
                    {stage.microRole}
                  </text>

                  {/* Tiny internal sub-part pips along bottom-right edge */}
                  <g transform={`translate(${STAGE_W - 11 - (stage.subParts.length - 1) * 6}, 66)`}>
                    {stage.subParts.map((sp, pipIdx) => (
                      <circle
                        key={sp.id}
                        cx={pipIdx * 6}
                        cy={0}
                        r={1.6}
                        className="hud-schem-pip"
                        data-active={isSelected && pipIdx === subIdx}
                      />
                    ))}
                  </g>
                </g>
              );
            })}

            {/* 4 Right-Hand Action Surface Blocks */}
            {ACTION_SURFACES.map((surface, i) => {
              const y = SURF_Y[i];
              const key = `surface:${surface.id}`;
              const isSelected = selectedKey === key;
              const lit = isNodeLit(surface.id);

              return (
                <g
                  key={key}
                  transform={`translate(${SURF_X}, ${y})`}
                  className="hud-schem-node"
                  data-selected={isSelected}
                  data-dim={!lit && !isSelected}
                  role="button"
                  tabIndex={0}
                  aria-expanded={isSelected}
                  aria-label={`${surface.title} (${surface.techTag}) — click to expand, double-click to open`}
                  onClick={() => selectNode(key)}
                  onDoubleClick={() => navigate(surface.href)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectNode(key);
                    }
                  }}
                >
                  <rect
                    x="0"
                    y="0"
                    width={SURF_W}
                    height={SURF_H}
                    rx="9"
                    className="hud-schem-box"
                  />
                  <g transform="translate(14, 19)" className="hud-schem-icon">
                    <MinimalIcon id={surface.id} />
                  </g>
                  <text x="38" y="24" className="hud-schem-label">
                    {surface.shortLabel}
                  </text>
                  <text x="38" y="40" className="hud-schem-sub">
                    {surface.microRole}
                  </text>
                  <text x={SURF_W - 14} y="30" textAnchor="end" className="hud-schem-arrow">
                    →
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Component Technology Stack Bar (filtered by selected component tab) */}
        <div className="hud-comp-techbar">
          <div className="hud-comp-techhead">
            <span className="hud-comp-techlabel">
              <Layers size={13} />
              <strong>{activeGroup.headline}</strong>
              <span className="hud-comp-techsep">·</span>
              <span>Core capabilities</span>
            </span>
            {isFiltered && (
              <button
                type="button"
                className="hud-comp-reset"
                onClick={() => handleSelectComponent("all")}
              >
                Show all components
              </button>
            )}
          </div>
          <p className="hud-comp-techdesc">{activeGroup.summary}</p>
          <div className="hud-comp-techgrid">
            {activeGroup.technologies.map((tech) => (
              <div key={tech.name} className="hud-comp-techcard">
                <div className="hud-comp-techtop">
                  <strong className="hud-comp-techname">{tech.name}</strong>
                  <span className="hud-comp-techrt">{tech.runtime}</span>
                </div>
                <span className="hud-comp-techrole">{tech.role}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Expanded Sub-Architecture Drawer for the clicked block */}
        <div className="hud-schem-drawer">
          <div className="hud-schem-drawer-top">
            <div className="hud-schem-drawer-heading">
              <span className="hud-schem-pill">
                {selected.kind === "stage" ? `Stage ${selected.badge}` : selected.badge}
              </span>
              <strong className="hud-schem-foot-title">{selected.title}</strong>
              <span className="hud-schem-part-count">{selected.techTag}</span>
            </div>
            <a href={selected.href} className="hud-schem-btn">
              <span>Read full guide</span>
              <ArrowRight size={14} />
            </a>
          </div>

          <p className="hud-schem-foot-desc">{selected.summary}</p>

          {/* Expandable Sub-Component Mini-Pipeline */}
          <div
            className="hud-schem-substrip"
            role="tablist"
            aria-label={`${selected.title} internal components`}
          >
            {selected.subParts.map((sp, idx) => (
              <div key={sp.id} className="hud-schem-subitem">
                <button
                  type="button"
                  role="tab"
                  aria-selected={idx === subIdx}
                  className="hud-schem-subbtn"
                  data-active={idx === subIdx}
                  onClick={() => setSubIdx(idx)}
                >
                  <span className="hud-schem-subbtn-tag">{sp.tag}</span>
                  <strong className="hud-schem-subbtn-title">{sp.label}</strong>
                </button>
                {idx < selected.subParts.length - 1 && (
                  <span className="hud-schem-subsep" aria-hidden="true">
                    <ChevronRight size={14} />
                  </span>
                )}
              </div>
            ))}
          </div>

          {/* Selected Sub-Component Breakdown */}
          <div className="hud-schem-subpanel">
            <div className="hud-schem-subcopy">
              <div className="hud-schem-subblock">
                <span className="hud-schem-io-k">How it works</span>
                <p>{activeSub.what}</p>
              </div>
              <div className="hud-schem-why">
                <span className="hud-schem-io-k">Why this design</span>
                <p>{activeSub.why}</p>
              </div>
            </div>

            <div className="hud-schem-subside">
              <div className="hud-schem-io-card">
                <div className="hud-schem-io-row">
                  <span className="hud-schem-io-k">{activeSub.inputLabel}</span>
                  <span className="hud-schem-io-v">{activeSub.before}</span>
                </div>
                <div className="hud-schem-io-divider" aria-hidden="true">
                  ↓
                </div>
                <div className="hud-schem-io-row">
                  <span className="hud-schem-io-k">{activeSub.outputLabel}</span>
                  <span className="hud-schem-io-v hud-schem-io-v-out">{activeSub.after}</span>
                </div>
              </div>

              <div className="hud-schem-submeta">
                <div>
                  <span className="hud-schem-io-k">Settings</span>
                  <code>{activeSub.settingKey}</code>
                </div>
                <span className="hud-schem-source" title={selected.source}>
                  {selected.source.split(" · ")[0]}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Filtered Documentation Directory matching the Sidebar Component Sections */}
      <div className="hud-comp-docs">
        <div className="hud-comp-docs-head">
          <h3>
            {isFiltered
              ? `${activeGroup.label} Documentation`
              : "Explore Documentation by Component"}
          </h3>
          <span className="hud-comp-docs-sub">
            {isFiltered
              ? `${activeGroup.docs.length} focused ${activeGroup.docs.length === 1 ? "guide" : "guides"} in this section`
              : "Mirrors the component sections in the left sidebar — pick one to dive in"}
          </span>
        </div>

        <div className="hud-comp-docgrid" data-cols={activeGroup.docs.length === 1 ? "1" : "2"}>
          {activeGroup.docs.map((doc) => (
            <a key={doc.href + doc.title} className="hud-doc-card" href={doc.href}>
              <div className="hud-doc-card-top">
                <span className="hud-doc-tag">{doc.tag}</span>
              </div>
              <h4>{doc.title}</h4>
              <p>{doc.summary}</p>
              <span className="hud-doc-card-foot">Open guide →</span>
            </a>
          ))}
        </div>
      </div>
    </div>
  );
}
