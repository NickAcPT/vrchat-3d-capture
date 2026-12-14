// Simulated comparison of the two Explore strategies in a furnished room:
// depth frames are ray-cast against a ground-truth voxel scene and fed to the
// real SpaceMap, then coverage is measured per shot.
import { expect, test } from "bun:test";
import { chooseNextStation, DEFAULT_EXPLORE_SETTINGS, SpaceMap, type ExploreSettings } from "./src/explore.ts";
import { cameraToUnity, DEG, sub, unityForward, type Quat, type Vec3 } from "./src/geometry.ts";
import { planViews, type Fov } from "./src/parallax.ts";
import { DEFAULT_PANORAMA_SETTINGS, panoramaOrientations } from "./src/plan.ts";

const CELL = 0.2;
const W = 160;
const H = 90;
const K = { fx: 80 / Math.tan(35 * DEG), fy: 80 / Math.tan(35 * DEG), cx: 80, cy: 45 };
const FOV: Fov = { hfov: 2 * Math.atan(W / 2 / K.fx), vfov: 2 * Math.atan(H / 2 / K.fy) };

type Box = { min: Vec3; max: Vec3 };
// 10 x 3.2 x 8 m room (walls 0.2 thick) floating in a void, like many VRChat
// worlds, with an open window in the +x wall; a table, a pillar, a shelf and a sofa.
const SOLIDS: Box[] = [
  { min: { x: -5.2, y: -0.2, z: -4.2 }, max: { x: 5.2, y: 0, z: 4.2 } }, // floor
  { min: { x: -5.2, y: 3.2, z: -4.2 }, max: { x: 5.2, y: 3.4, z: 4.2 } }, // ceiling
  { min: { x: -5.2, y: 0, z: -4.2 }, max: { x: -5, y: 3.2, z: 4.2 } },
  // +x wall with a 1.6 x 1.4 m window (z -0.8..0.8, y 0.9..2.3) onto the void.
  { min: { x: 5, y: 0, z: -4.2 }, max: { x: 5.2, y: 3.2, z: -0.8 } },
  { min: { x: 5, y: 0, z: 0.8 }, max: { x: 5.2, y: 3.2, z: 4.2 } },
  { min: { x: 5, y: 0, z: -0.8 }, max: { x: 5.2, y: 0.9, z: 0.8 } },
  { min: { x: 5, y: 2.3, z: -0.8 }, max: { x: 5.2, y: 3.2, z: 0.8 } },
  { min: { x: -5.2, y: 0, z: -4.2 }, max: { x: 5.2, y: 3.2, z: -4 } },
  { min: { x: -5.2, y: 0, z: 4 }, max: { x: 5.2, y: 3.2, z: 4.2 } },
  { min: { x: 1, y: 0, z: -1 }, max: { x: 2.6, y: 0.8, z: 0.2 } }, // table
  { min: { x: -2, y: 0, z: 1 }, max: { x: -1.4, y: 3.2, z: 1.6 } }, // pillar
  { min: { x: -4.9, y: 0, z: -3.9 }, max: { x: -3.2, y: 2.0, z: -3.4 } }, // shelf
  { min: { x: 2, y: 0, z: 2.6 }, max: { x: 4.8, y: 0.9, z: 3.9 } }, // sofa
];
const solid = (p: Vec3) => SOLIDS.some((b) => p.x >= b.min.x && p.x < b.max.x && p.y >= b.min.y && p.y < b.max.y && p.z >= b.min.z && p.z < b.max.z);

function quatFromPitchYaw(pitch: number, yaw: number): Quat {
  // Unity Euler (x = pitch, y = yaw): q = qy * qx.
  const hy = (yaw * DEG) / 2;
  const hx = (pitch * DEG) / 2;
  const qy = { x: 0, y: Math.sin(hy), z: 0, w: Math.cos(hy) };
  const qx = { x: Math.sin(hx), y: 0, z: 0, w: Math.cos(hx) };
  return { w: qy.w * qx.w, x: qy.w * qx.x, y: qy.y * qx.w, z: -qy.y * qx.x };
}

/** Ray-casts a depth frame (OpenCV z-depth) from the pose. */
function render(pos: Vec3, pitch: number, yaw: number) {
  const rot = quatFromPitchYaw(pitch, yaw);
  const depth = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dir = { x: (x + 0.25 - K.cx) / K.fx, y: (y + 0.25 - K.cy) / K.fy, z: 1 };
      const end = cameraToUnity(pos, rot, dir);
      const d = sub(end, pos);
      let hit = Infinity;
      for (let t = 0.02; t < 30; t += 0.02) {
        if (solid({ x: pos.x + d.x * t, y: pos.y + d.y * t, z: pos.z + d.z * t })) {
          hit = t;
          break;
        }
      }
      depth[y * W + x] = hit;
    }
  }
  return { frame: { width: W, height: H, depth }, view: { k: K, photoPos: pos, photoRot: rot } };
}

/** Surface cells found, and how many direction bins (~45° apart) the close-up ones have been seen from. */
function coverage(map: SpaceMap) {
  let seen = 0;
  let twoPlus = 0;
  let threePlus = 0;
  let fourPlus = 0;
  let pairs = 0;
  for (const mask of map.views.values()) {
    let n = 0;
    for (let v = mask; v; v &= v - 1) n++;
    seen++;
    pairs += n;
    if (n >= 2) twoPlus++;
    if (n >= 3) threePlus++;
    if (n >= 4) fourPlus++;
  }
  return { surfaces: map.occupied.size, closeUp: seen, pairs, twoPlus, threePlus, fourPlus };
}

function settings(strategy: ExploreSettings["strategy"]): ExploreSettings {
  return { ...DEFAULT_EXPLORE_SETTINGS, strategy, cellSize: CELL, rayStride: 4, viewHeights: [...DEFAULT_EXPLORE_SETTINGS.viewHeights] };
}

const START: Vec3 = { x: -3, y: 1.5, z: 2 };

function integrateShot(map: SpaceMap, s: ExploreSettings, pos: Vec3, pitch: number, yaw: number) {
  const { frame, view } = render(pos, pitch, yaw);
  map.integrate(frame, view, s.rayStride, s.maxRayLength, s.viewDistance);
}

function seed360(map: SpaceMap, s: ExploreSettings, at: Vec3): number {
  const pano = { ...DEFAULT_PANORAMA_SETTINGS, heights: [0] };
  let shots = 0;
  for (const o of panoramaOrientations(K, W, H, pano)) {
    const f = unityForward(o.pitch, o.yaw);
    const r = pano.parallaxOffset;
    const pos = { x: at.x + f.x * r, y: at.y + f.y * r, z: at.z + f.z * r };
    integrateShot(map, s, pos, o.pitch, o.yaw);
    map.carveSegment(at, pos);
    shots++;
  }
  return shots;
}

function runPanorama(budget: number) {
  const s = settings("panorama");
  const map = new SpaceMap(CELL);
  let shots = seed360(map, s, START);
  const stations = [START];
  const pano = { ...DEFAULT_PANORAMA_SETTINGS };
  const sphere = panoramaOrientations(K, W, H, pano);
  while (shots < budget) {
    const next = chooseNextStation(map, stations, stations.at(-1)!, s);
    if (!next) break;
    stations.push(next.position);
    for (const h of pano.heights) {
      for (const o of sphere) {
        if (shots >= budget) break;
        const f = unityForward(o.pitch, o.yaw);
        const r = pano.parallaxOffset;
        const pos = { x: next.position.x + f.x * r, y: next.position.y + h + f.y * r, z: next.position.z + f.z * r };
        if (solid(pos)) continue;
        integrateShot(map, s, pos, o.pitch, o.yaw);
        map.carveSegment(next.position, pos);
        shots++;
      }
    }
  }
  return { shots, ...coverage(map) };
}

function runParallax(budget: number) {
  const s = settings("parallax");
  const map = new SpaceMap(CELL);
  let shots = seed360(map, s, START);
  const heights = new Set<string>();
  const outside: Vec3[] = [];
  let seed = 1;
  while (shots < budget) {
    const plan = planViews(map, START, [START], FOV, s, [], [], seed++);
    if (!plan.length) break;
    for (const v of plan.slice(0, budget - shots)) {
      expect(solid(v.position)).toBe(false);
      const p = v.position;
      if (p.x < -5 || p.x > 5 || p.y < 0 || p.y > 3.2 || p.z < -4 || p.z > 4) outside.push(p);
      heights.add(p.y.toFixed(1));
      integrateShot(map, s, v.position, v.pitch, v.yaw);
      shots++;
    }
  }
  return { shots, heights: heights.size, outside: outside.length, ...coverage(map) };
}

test("unity pitch/yaw quaternion matches unityForward", () => {
  for (const [p, y] of [[0, 0], [30, 90], [-45, 200], [70, 315]] as const) {
    const q = quatFromPitchYaw(p, y);
    const f = cameraToUnity({ x: 0, y: 0, z: 0 }, q, { x: 0, y: 0, z: 1 });
    const e = unityForward(p, y);
    expect(Math.abs(f.x - e.x) + Math.abs(f.y - e.y) + Math.abs(f.z - e.z)).toBeLessThan(1e-9);
  }
});

test("parallax explore sees more surfaces from more directions than 360s for the same shots", () => {
  const budget = 160;
  const t0 = performance.now();
  const pano = runPanorama(budget);
  const t1 = performance.now();
  const para = runParallax(budget);
  const t2 = performance.now();
  console.log("panorama", pano, `${((t1 - t0) / 1000).toFixed(1)} s`);
  console.log("parallax", para, `${((t2 - t1) / 1000).toFixed(1)} s`);
  expect(para.outside).toBe(0);
  expect(para.heights).toBeGreaterThanOrEqual(3);
  expect(para.closeUp).toBeGreaterThan(pano.closeUp);
  expect(para.pairs).toBeGreaterThan(pano.pairs);
  expect(para.threePlus).toBeGreaterThan(pano.threePlus);
}, 600_000);
