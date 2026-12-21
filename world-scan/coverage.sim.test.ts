// The coverage view's levels, and "Shoot this better" planning, on a room whose map is filled in by hand.
import { expect, test } from "bun:test";
import { Coverage, coverageAround, NOT_COUNTED } from "./src/coverage.ts";
import { DEFAULT_EXPLORE_SETTINGS, SpaceMap, type Zone } from "./src/explore.ts";
import { cellFromKey, DEG, length, sub, unityForward, type Quat, type Vec3 } from "./src/geometry.ts";
import { planViews, type Fov, type PlanTarget } from "./src/parallax.ts";

const CELL = 0.2;
const FOV: Fov = { hfov: 80 * DEG, vfov: 50 * DEG };
const START: Vec3 = { x: 0.1, y: 1.5, z: 0.1 };
const settings = { ...DEFAULT_EXPLORE_SETTINGS, cellSize: CELL, shotsPerRound: 10, minShotGain: 4 };

/** An 8 x 3 x 8 m room: seen floor, ceiling and walls around seen-free space, with a far tower outside. */
function room(): SpaceMap {
  const map = new SpaceMap(CELL);
  const c = (i: number) => (i + 0.5) * CELL;
  for (let ix = -20; ix < 20; ix++) {
    for (let iz = -20; iz < 20; iz++) {
      for (let iy = 0; iy < 15; iy++) {
        const p = { x: c(ix), y: c(iy), z: c(iz) };
        const shell = ix === -20 || ix === 19 || iz === -20 || iz === 19 || iy === 0 || iy === 14;
        if (shell) map.addOccupied(p);
        else map.addFree(p);
      }
    }
  }
  map.addOccupied({ x: 60.1, y: 5.1, z: 0.1 });
  return map;
}

const IDENTITY: Quat = { x: 0, y: 0, z: 0, w: 1 };
/** One depth pixel looking along +Z from `from`, hitting a surface `distance` away. */
function look(map: SpaceMap, from: Vec3, distance: number) {
  const depth = new Float32Array([distance]);
  map.integrate({ width: 1, height: 1, depth }, { photoPos: from, photoRot: IDENTITY, k: { fx: 1, fy: 1, cx: 0.25, cy: 0.25 } }, 1, 12, 5);
}

const wall: Vec3 = { x: 0.1, y: 1.5, z: 3.9 };

test("a surface's level is how many directions it was seen from up close", () => {
  const map = room();
  const before = new Coverage(map, [START], START, settings);
  expect(before.directions(wall)).toBe(0); // reachable, but never seen up close
  expect(before.directions({ x: 60.1, y: 5.1, z: 0.1 })).toBe(NOT_COUNTED); // out of the camera's reach
  look(map, { x: 0.1, y: 1.5, z: 0.9 }, 3);
  const after = new Coverage(map, [START], START, settings);
  expect(after.directions(wall)).toBe(1);
  expect(after.summary.surfaces).toBe(before.summary.surfaces);
  expect(after.summary.byDirections.reduce((a, b) => a + b, 0)).toBe(after.summary.surfaces);
});

test("zones decide which surfaces count", () => {
  const map = room();
  const box = (mode: Zone["mode"], center: Vec3): Zone => ({ id: 1, mode, center, size: { x: 2, y: 2, z: 2 } });
  expect(new Coverage(map, [START], START, settings, [box("exclude", wall)]).directions(wall)).toBe(NOT_COUNTED);
  const inside = new Coverage(map, [START], START, settings, [box("include", { x: 0, y: 1, z: 0 })]);
  expect(inside.directions(wall)).toBe(NOT_COUNTED);
  expect(inside.directions({ x: 0.1, y: 0.1, z: 0.1 })).toBe(0);
});

test("shots of a spot all point at it, from different directions, and stay in the room", () => {
  const map = room();
  const target: PlanTarget = { center: wall, radius: 1 };
  const views = planViews(map, START, [START], FOV, settings, [], [], 1, undefined, target);
  expect(views.length).toBe(10);
  const from = new Set<string>();
  for (const v of views) {
    const to = sub(target.center, v.position);
    const distance = length(to);
    const f = unityForward(v.pitch, v.yaw);
    expect((f.x * to.x + f.y * to.y + f.z * to.z) / distance).toBeGreaterThan(0.999);
    expect(distance).toBeGreaterThanOrEqual(0.8);
    expect(distance).toBeLessThanOrEqual(settings.viewDistance);
    expect(Math.abs(v.position.x) < 3.8 && v.position.z < 3.8 && v.position.y > 0.2 && v.position.y < 2.8).toBe(true);
    from.add([to.x, to.y, to.z].map((c) => Math.round((c / distance) * 2)).join());
  }
  expect(from.size).toBeGreaterThanOrEqual(5);
});

test("explore goes for the weakest surfaces first", () => {
  const map = room();
  // The same number of new directions is left to see on both sides; the +x one has been seen from fewer.
  for (const key of map.occupied.keys()) map.views.set(key, cellFromKey(key).ix < 0 ? 0b111 : 0b1);
  const views = planViews(map, START, [START], FOV, settings, [], [], 1);
  expect(views.length).toBe(10);
  const towardsWeak = views.filter((v) => v.position.x + unityForward(v.pitch, v.yaw).x * 2 > 0);
  expect(towardsWeak.length).toBeGreaterThanOrEqual(8);
});

/** Open air 10 m high over a floor, with a wall across it at z 2.1. */
function tower(): SpaceMap {
  const map = new SpaceMap(CELL);
  const c = (i: number) => (i + 0.5) * CELL;
  for (let ix = -20; ix < 20; ix++) {
    for (let iz = -20; iz < 20; iz++) {
      for (let iy = 0; iy < 50; iy++) {
        const p = { x: c(ix), y: c(iy), z: c(iz) };
        if (iy === 0 || iz === 10) map.addOccupied(p);
        else map.addFree(p);
      }
    }
  }
  return map;
}
const high: Vec3 = { x: 0.1, y: 8.9, z: 2.1 };
const around: Zone = { id: 1, mode: "include", center: { x: 0, y: 5, z: 0 }, size: { x: 7.9, y: 9.9, z: 7.9 } };

test("the camera flies only inside an explore box", () => {
  const map = tower();
  // The floor is done, so only the wall is left to shoot.
  for (const key of map.occupied.keys()) if (cellFromKey(key).iy === 0) map.views.set(key, (1 << 26) - 1);
  const plan = (zones: Zone[], target?: PlanTarget) => planViews(map, START, [START], FOV, settings, zones, [], 1, undefined, target);
  const low = plan([]);
  expect(low.length).toBe(10);
  expect(Math.max(...low.map((v) => v.position.y))).toBeLessThan(2.8);
  const flown = plan([around]);
  expect(Math.max(...flown.map((v) => v.position.y))).toBeGreaterThan(5);
  // Still in the box, and still on the start's side of the wall.
  for (const { position: p } of flown) expect(p.y < 9.95 && Math.abs(p.x) < 3.95 && p.z > -3.95 && p.z < 2).toBe(true);
  const target: PlanTarget = { center: high, radius: 1 };
  expect(plan([], target)).toEqual([]);
  expect(plan([around], target).length).toBeGreaterThan(0);
});

test("a weak surface counts only when the camera can get a view of it", () => {
  const map = tower();
  const level = (zones: Zone[], p: Vec3) => new Coverage(map, [START], START, settings, zones).directions(p);
  expect(level([], { ...high, y: 1.5 })).toBe(0);
  expect(level([], high)).toBe(NOT_COUNTED); // too high up without a box
  expect(level([around], high)).toBe(0);
  // Close to the camera, but behind the wall.
  const behind: Vec3 = { x: 0.1, y: 1.5, z: 2.9 };
  map.addOccupied(behind);
  expect(level([around], behind)).toBe(NOT_COUNTED);
  // Seen from two directions, it counts wherever it is.
  map.views.set(map.key(behind), 0b11);
  expect(level([around], behind)).toBe(2);
});

test("a spot nothing can reach, or already seen from everywhere, gets no shots", () => {
  const map = room();
  const plan = (center: Vec3) => planViews(map, START, [START], FOV, settings, [], [], 1, undefined, { center, radius: 1 });
  expect(plan({ x: 60.1, y: 5.1, z: 0.1 })).toEqual([]);
  // Every direction bin of every cell around the wall spot.
  const all = (1 << 26) - 1;
  for (const key of map.occupied.keys()) map.views.set(key, all);
  expect(plan(wall)).toEqual([]);
  expect(coverageAround(map, wall, 1).directions).toBe(26);
});
