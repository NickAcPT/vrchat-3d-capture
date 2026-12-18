import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inZone, type Zone } from "./src/explore.ts";
import { ROI_FILE, writeRoi, zonesToRoi } from "./src/roi.ts";

const root = mkdtempSync(join(tmpdir(), "world-scan-roi-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const offset = { x: -34, y: 112, z: -5 };
const tilted: Zone = { id: 1, mode: "include", center: { x: -30, y: 114, z: 2 }, size: { x: 6, y: 2, z: 10 }, rotation: { x: 20, y: 35, z: -50 } };
const level: Zone = { id: 2, mode: "include", center: { x: -40, y: 113, z: -5 }, size: { x: 4, y: 3, z: 4 } };
const keepOut: Zone = { id: 3, mode: "exclude", center: { x: -30, y: 114, z: 2 }, size: { x: 1, y: 1, z: 1 } };

type Region = { type: string; center: number[]; half: number[]; rotation: number[]; children: Region[] };

/** Spirula's BoxRegion::contains / union (src/data/Region.cpp). */
function contains(r: Region, p: number[]): boolean {
  if (r.type === "union") return r.children.some((c) => contains(c, p));
  const d = p.map((v, k) => v - r.center[k]!);
  return [0, 1, 2].every((i) => Math.abs(r.rotation[i * 3]! * d[0]! + r.rotation[i * 3 + 1]! * d[1]! + r.rotation[i * 3 + 2]! * d[2]!) <= r.half[i]!);
}

test("the region holds the same points as the include zones", () => {
  const roi = zonesToRoi([tilted, keepOut, level], offset) as unknown as Region;
  let inside = 0;
  for (let n = 0; n < 50_000; n++) {
    const p = { x: -45 + Math.random() * 25, y: 106 + Math.random() * 16, z: -10 + Math.random() * 22 };
    const expected = inZone(tilted, p) || inZone(level, p);
    if (expected) inside++;
    if (contains(roi, [p.x - offset.x, -(p.y - offset.y), p.z - offset.z]) !== expected) throw new Error(`Differs at ${JSON.stringify(p)}`);
  }
  expect(inside).toBeGreaterThan(500);
  const [a, b, c, d, e, f, g, h, i] = roi.children[0]!.rotation as [number, number, number, number, number, number, number, number, number];
  expect(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)).toBeCloseTo(1);
});

test("only a file world-scan wrote is replaced or removed", () => {
  const file = join(root, ROI_FILE);
  expect(writeRoi(root, [keepOut], offset)).toBe("none");
  expect(writeRoi(root, [level], offset)).toBe("written");
  expect(writeRoi(root, [], offset)).toBe("removed");
  expect(writeRoi(root, [level], offset)).toBe("written");
  const { generatedBy: _, ...edited } = JSON.parse(readFileSync(file, "utf8"));
  writeFileSync(file, JSON.stringify(edited));
  expect(writeRoi(root, [tilted], offset)).toBe("kept");
  expect(writeRoi(root, [], offset)).toBe("none");
  expect(JSON.parse(readFileSync(file, "utf8"))).toEqual(edited);
});
