// Spirula depths/ leave out far surfaces, which would drown out near ones in its depth loss.
import { afterAll, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const root = mkdtempSync(join(tmpdir(), "world-scan-cutoff-"));
process.env.WORLD_SCAN_ROOT = root;
afterAll(() => rmSync(root, { recursive: true, force: true }));

const { encodeDepth, writeDepthMeters } = await import("./src/outputs.ts");
const { Project } = await import("./src/project.ts");

// A wall from 2 to 4 m, water out to 560 m, sky and an unreadable pixel.
const W = 32;
const H = 16;
const depth = Float32Array.from({ length: W * H }, (_, i) => (i < 256 ? 2 + i / 128 : i < 384 ? 40 + (i - 256) * 4 : Infinity));
depth[5] = NaN;
const read = (png: Buffer, i: number) => png.readUInt16BE(i * 2);

test("surfaces beyond the cutoff are 0 and near ones get the full range", () => {
  const { entry, depth16 } = encodeDepth(depth, { depthFormat: "spirula", depthCutoff: 30 });
  expect(entry.png16_max_depth).toBe(30);
  expect(entry.png16_linear_scale!).toBeLessThan(4.01);
  for (let i = 0; i < depth.length; i++) {
    if (i >= 256 || i === 5) expect(read(depth16, i)).toBe(0);
    else expect(Math.abs((read(depth16, i) / 65535) * entry.png16_linear_scale! - depth[i]!)).toBeLessThan(0.01);
  }
});

test("no cutoff, or LichtFeld depth, keeps far surfaces", () => {
  const all = encodeDepth(depth, { depthFormat: "spirula", depthCutoff: 0 });
  expect(all.entry.png16_max_depth).toBeUndefined();
  expect(read(all.depth16, 300)).toBeGreaterThan(0);
  const lichtfeld = encodeDepth(depth, { depthFormat: "lichtfeld", depthCutoff: 30 });
  expect(lichtfeld.entry.png16_max_depth).toBeUndefined();
  expect(read(lichtfeld.depth16, 300)).toBeGreaterThan(0);
});

test("a photo with only far surfaces has no depth", () => {
  const { depth16 } = encodeDepth(new Float32Array(8).fill(200), { depthFormat: "spirula", depthCutoff: 30 });
  expect(depth16.every((b) => b === 0)).toBe(true);
});

/** A project saved before there was a cutoff, with one shot. */
function oldProject(slug: string, depthFormat: "spirula" | "lichtfeld") {
  Project.create(slug, slug);
  const dir = join(root, slug);
  const file = join(dir, "world-scan.json");
  const state = JSON.parse(readFileSync(file, "utf8"));
  state.settings.output = { imageFormat: "png", depthFormat, skyMask: true, origin: "firstShot" };
  const scale = depthFormat === "spirula" ? { png16_linear_scale: 560 } : { png16_inverse_scale: 0.5 };
  state.captures = [{ id: 1, image: "images/frame_000001.png", width: W, height: H, scale: { depth_fraction: 0.7, ...scale } }];
  writeFileSync(file, JSON.stringify(state));
  writeDepthMeters(join(dir, "depth_m"), "frame_000001", depth, H, W);
  mkdirSync(join(dir, "masks"), { recursive: true });
  writeFileSync(join(dir, "masks", "frame_000001.png"), "edited by hand");
  return { dir, open: () => Project.open(slug) };
}

test("an older Spirula project gets the cutoff once, and its masks are left alone", async () => {
  const { dir, open } = oldProject("old-spirula", "spirula");
  const p = open();
  expect(p.state.settings.output.depthCutoff).toBe(30);
  expect(p.depthCutoffOutdated).toBe(true);
  await p.rewriteDepths(undefined, false);
  expect(p.depthCutoffOutdated).toBe(false);
  expect(open().depthCutoffOutdated).toBe(false);
  expect(existsSync(join(dir, "depths", "frame_000001.png"))).toBe(true);
  expect(readFileSync(join(dir, "masks", "frame_000001.png"), "utf8")).toBe("edited by hand");
  expect(p.state.settings.output.skyMask).toBe(true);
  expect(JSON.parse(readFileSync(join(dir, "depth_m", "scales.json"), "utf8")).frames["frame_000001.png"].png16_max_depth).toBe(30);
});

test("an older LichtFeld project is left as it is", () => {
  expect(oldProject("old-lichtfeld", "lichtfeld").open().depthCutoffOutdated).toBe(false);
});
