// The space map's fast cell grid must always say the same as its count maps.
import { expect, test } from "bun:test";
import { CellGrid } from "./src/cell-grid.ts";
import { FREE, OCCUPIED, SpaceMap } from "./src/explore.ts";
import { cellFromKey } from "./src/geometry.ts";

function expectInStep(map: SpaceMap): void {
  let wrong = 0;
  for (const key of new Set([...map.free.keys(), ...map.occupied.keys()])) {
    const { ix, iy, iz } = cellFromKey(key);
    const want = (map.free.has(key) ? FREE : 0) | (map.occupied.has(key) ? OCCUPIED : 0);
    if (map.cells.get(ix, iy, iz) !== want) wrong++;
  }
  expect(wrong).toBe(0);
}

test("cell grid holds flags anywhere, as it grows in every direction", () => {
  const grid = new CellGrid();
  const expected = new Map<string, number>();
  let seed = 1;
  const random = (n: number) => (seed = (seed * 16807) % 2147483647) % n;
  for (let i = 0; i < 20_000; i++) {
    const reach = 20 + i / 50;
    const c = [0, 0, 0].map(() => Math.floor(random(2 * reach) - reach)) as [number, number, number];
    const flag = random(2) ? FREE : OCCUPIED;
    const on = random(4) > 0;
    grid.set(...c, flag, on);
    const before = expected.get(c.join()) ?? 0;
    expected.set(c.join(), on ? before | flag : before & ~flag);
  }
  for (const [c, flags] of expected) expect(grid.get(...(c.split(",").map(Number) as [number, number, number]))).toBe(flags);
  expect(grid.get(60_000, 0, -60_000)).toBe(0);
});

test("cell grid follows shots being added, taken back out and reloaded", () => {
  const map = new SpaceMap(0.2);
  const frame = { width: 64, height: 64, depth: Float32Array.from({ length: 64 * 64 }, (_, i) => 2 + (i % 7) * 0.3) };
  const k = { fx: 32, fy: 32, cx: 32, cy: 32 };
  const shot = (x: number) => ({ k, photoPos: { x, y: 1, z: -x }, photoRot: { x: 0, y: 0, z: 0, w: 1 } }) as Parameters<SpaceMap["integrate"]>[1];
  map.integrate(frame, shot(0), 2, 12, 5);
  const before = [...map.free.keys(), ...map.occupied.keys()];
  map.integrate(frame, shot(1), 2, 12, 5);
  expectInStep(map);
  const added = [...map.free.keys(), ...map.occupied.keys()].filter((key) => !before.includes(key));
  expect(added.length).toBeGreaterThan(0);
  expectInStep(SpaceMap.deserialize(map.serialize()));

  map.integrate(frame, shot(1), 2, 12, 5, -1);
  expectInStep(map);
  for (const key of added) {
    const { ix, iy, iz } = cellFromKey(key);
    expect(map.cells.get(ix, iy, iz) & ((map.free.has(key) ? 0 : FREE) | (map.occupied.has(key) ? 0 : OCCUPIED))).toBe(0);
  }
});
