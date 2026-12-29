import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import {
  DEFAULT_GHOST_CURSOR_SETTINGS,
  GhostCursorPanel,
} from "../settings/GhostCursorPanel";

describe("GhostCursorPanel", () => {
  it("stays gated and hides inner controls when disabled by default", () => {
    const onChange = vi.fn();
    render(<GhostCursorPanel value={undefined} onChange={onChange} />);

    const toggle = screen.getByRole("switch", {
      name: /Enable Ghost Cursor sidecar/i,
    });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(
      screen.queryByRole("radiogroup", { name: /Ghost Cursor pacing preset/i })
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("switch", { name: /Preview-only mode/i })
    ).not.toBeInTheDocument();

    fireEvent.click(toggle);
    expect(onChange).toHaveBeenCalledWith({ enabled: true });
  });

  it("exposes pacing presets, preview-only toggle, and allowlist controls when enabled", () => {
    const onChange = vi.fn();
    render(
      <GhostCursorPanel
        value={{ ...DEFAULT_GHOST_CURSOR_SETTINGS, enabled: true }}
        onChange={onChange}
      />
    );

    expect(
      screen.getByRole("radiogroup", { name: /Ghost Cursor pacing preset/i })
    ).toBeInTheDocument();
    expect(
      screen.getByText(/~220 ms glide · ~380 ms pre-click hold/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("radio", { name: "Cautious" }));
    expect(onChange).toHaveBeenCalledWith({ pacing: "cautious" });

    fireEvent.click(screen.getByRole("radio", { name: "Fast" }));
    expect(onChange).toHaveBeenCalledWith({ pacing: "fast" });

    fireEvent.click(screen.getByRole("switch", { name: /Preview-only mode/i }));
    expect(onChange).toHaveBeenCalledWith({ previewOnly: true });

    expect(screen.getByText("Orca")).toBeInTheDocument();
    expect(screen.getByText("Visual Studio Code")).toBeInTheDocument();
    expect(screen.getByText("Terminal")).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("switch", {
        name: /Restrict Ghost Cursor to allowlisted apps/i,
      })
    );
    expect(onChange).toHaveBeenCalledWith({ allowlistOnly: false });
  });

  it("hides the allowed apps chip input when allowlistOnly is false", () => {
    const onChange = vi.fn();
    render(
      <GhostCursorPanel
        value={{
          ...DEFAULT_GHOST_CURSOR_SETTINGS,
          enabled: true,
          allowlistOnly: false,
        }}
        onChange={onChange}
      />
    );

    expect(
      screen.queryByLabelText(/Ghost Cursor allowed apps/i)
    ).not.toBeInTheDocument();
  });
});
