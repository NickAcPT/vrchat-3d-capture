import { expect, mock, test } from "bun:test";

// Fake camera: every pose "captures" fine except straight up (pitch -89), which is always stale.
mock.module("./src/api.ts", () => ({
  capture: async (pose: number[]) => new Uint8Array(pose),
  getPose: async () => [0, 1.5, 0, 0, 0, 0],
  setPose: async () => {},
  enableLidarToggles: async () => ({ paths: {}, previous: {} }),
  restoreToggles: async () => {},
}));

const { Scanner } = await import("./src/jobs.ts");
const { SpaceMap } = await import("./src/explore.ts");
const { StaleFrameError } = await import("./src/project.ts");

test("a shot that never comes out right doesn't stop the other heights", async () => {
  const shots: number[][] = [];
  const project = {
    slug: "sim",
    space: new SpaceMap(0.2),
    state: {
      zones: [],
      stations: [] as unknown[],
      captures: [] as unknown[],
      settings: { panorama: { overlap: 0.3, poles: true, parallaxOffset: 0.3, heights: [0, -0.5, 0.5] }, hdr: { enabled: false, brackets: [0] } },
    },
    addStation(kind: string, position: unknown) {
      const s = { id: 1, kind, position };
      this.state.stations.push(s);
      return s;
    },
    async addCapture(png: Uint8Array, pose: number[]) {
      if (pose[3]! <= -89) throw new StaleFrameError("stale");
      shots.push(pose);
      this.state.captures.push({ k: { fx: 300, fy: 300, cx: 320, cy: 180 }, width: 640, height: 360 });
    },
  };
  const scanner = new Scanner() as any;
  scanner.job = { progress: { done: 0, total: 0 } };
  const ok = await scanner.capturePanorama(project, "360", { x: 0, y: 1.5, z: 0 }, new AbortController().signal, "sim");
  const heights = [...new Set(shots.map((p) => Math.round((p[1]! - 1.5 + (p[3] === 90 ? 0.3 : 0)) * 100) / 100 ))];
  console.log("shots", shots.length, "sphere heights (incl. parallax)", heights.sort());
  expect(ok).toBe(true);
  // Each height has a horizontal ring at exactly station y + h.
  const ringHeights = [...new Set(shots.filter((p) => p[3] === 0).map((p) => Math.round((p[1]! - 1.5) * 100) / 100))].sort();
  expect(ringHeights).toEqual([-0.5, 0, 0.5]);
}, 30_000);
