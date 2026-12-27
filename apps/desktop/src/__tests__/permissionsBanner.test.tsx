import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { PermissionsBanner } from "../settings/PermissionsBanner";
import type { PermissionStatus } from "../types";

function perms(overrides: Partial<PermissionStatus> = {}): PermissionStatus {
  return {
    platform: "macos",
    microphone: false,
    accessibility: false,
    screenRecording: false,
    ...overrides,
  };
}

describe("PermissionsBanner", () => {
  it("shows all missing macOS permissions with one-click enable buttons and Restart when none are granted", () => {
    const onRequest = vi.fn();
    const onRestart = vi.fn();
    render(
      <PermissionsBanner
        permissions={perms()}
        dismissed={false}
        allowDismiss={false}
        onDismiss={vi.fn()}
        onRequest={onRequest}
        onRestart={onRestart}
      />
    );

    expect(screen.getByTestId("permissions-banner")).toBeTruthy();
    expect(screen.getByText(/Permissions required to use/i)).toBeTruthy();
    expect(screen.queryByLabelText("Dismiss permissions banner")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Enable Microphone" }));
    fireEvent.click(screen.getByRole("button", { name: "Enable Accessibility" }));
    fireEvent.click(screen.getByRole("button", { name: "Enable Screen Recording" }));
    fireEvent.click(screen.getByRole("button", { name: "Restart" }));

    expect(onRequest).toHaveBeenNthCalledWith(1, "microphone");
    expect(onRequest).toHaveBeenNthCalledWith(2, "accessibility");
    expect(onRequest).toHaveBeenNthCalledWith(3, "screenRecording");
    expect(onRestart).toHaveBeenCalledTimes(1);
  });

  it("shows targeted copy when only Microphone is missing and omits Restart when Screen Recording is granted", () => {
    render(
      <PermissionsBanner
        permissions={perms({ accessibility: true, screenRecording: true })}
        dismissed={false}
        onDismiss={vi.fn()}
        onRequest={vi.fn()}
        onRestart={vi.fn()}
      />
    );

    expect(
      screen.getByText("Enable Microphone to use voice features")
    ).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Enable Microphone" })
    ).toBeTruthy();
    expect(
      screen.queryByRole("button", { name: "Enable Accessibility" })
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "Restart" })).toBeNull();
  });

  it("hides automatically once all permissions are granted or on non-macOS platforms", () => {
    const { rerender } = render(
      <PermissionsBanner
        permissions={perms({
          microphone: true,
          accessibility: true,
          screenRecording: true,
        })}
        dismissed={false}
        onDismiss={vi.fn()}
        onRequest={vi.fn()}
        onRestart={vi.fn()}
      />
    );
    expect(screen.queryByTestId("permissions-banner")).toBeNull();

    rerender(
      <PermissionsBanner
        permissions={perms({ platform: "linux" })}
        dismissed={false}
        onDismiss={vi.fn()}
        onRequest={vi.fn()}
        onRestart={vi.fn()}
      />
    );
    expect(screen.queryByTestId("permissions-banner")).toBeNull();
  });

  it("respects dismissed state only when allowDismiss is true", () => {
    const { rerender } = render(
      <PermissionsBanner
        permissions={perms()}
        dismissed={true}
        allowDismiss={true}
        onDismiss={vi.fn()}
        onRequest={vi.fn()}
        onRestart={vi.fn()}
      />
    );
    expect(screen.queryByTestId("permissions-banner")).toBeNull();

    rerender(
      <PermissionsBanner
        permissions={perms()}
        dismissed={true}
        allowDismiss={false}
        onDismiss={vi.fn()}
        onRequest={vi.fn()}
        onRestart={vi.fn()}
      />
    );
    expect(screen.getByTestId("permissions-banner")).toBeTruthy();
  });
});
