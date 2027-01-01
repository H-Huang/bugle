import { afterEach } from "vitest";

if (typeof document !== "undefined") {
  await import("@testing-library/jest-dom/vitest");
  const { cleanup, configure } = await import("@testing-library/react");
  // Tolerate React.lazy() chunk transform latency under parallel CI test load.
  configure({ asyncUtilTimeout: 4000 });
  afterEach(() => {
    cleanup();
  });
}
