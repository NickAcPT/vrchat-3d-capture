// EXPERIMENTAL "parallax" Explore: plans every shot on its own instead of
// shooting full 360s at stations.
//
// 3DGS needs each surface seen from many directions with real baseline
// between the cameras. A 360 spends most of its shots on views that add
// little parallax: every shot shares one optical centre (give or take the
// parallax offset), and half of them look at things already well covered. So
// this treats the camera as a free-flying sensor (it is teleported, so moving
// costs nothing) and does a greedy "next best view" search:
//
//  1. Candidate spots are sampled at random from reachable space (see
//     reachableSpace: seen-free space connected to where the camera has
//     been, over a seen floor or inside an "only explore here" box), anywhere
//     in it rather than next to existing stations, then lifted to each of
//     viewHeights above that floor, clamped below the ceiling (with no floor
//     in range, it stays where it is). Every candidate is clear of surfaces
//     and keep-out zones.
//  2. From each spot, rays in ~800 directions are cast through the space
//     map. A ray is worth:
//       - 1 per unknown cell it passes (finding new space), and
//       - newAngleWeight for the nearby surface cell it hits, if that cell has
//         never been seen from this ray's direction bin (26 bins, ~45° apart,
//         including above / below). Cells seen from few directions count most
//         (see directionWeight); nearer surfaces count more (more pixels).
//  3. Each spot's best direction is the camera orientation (from a fixed set
//     of pitches and yaws) whose frustum, from the real FOV, holds the most
//     ray value.
//  4. Shots are picked greedily: after each pick, the cells and direction bins
//     it would see are marked as covered in an overlay, and the next pick is
//     re-scored against that (lazy greedy: a candidate's score only goes down,
//     so only the top of the list needs re-scoring). A spot can be picked
//     again for another direction, but re-seeing a surface from the same bin
//     is worth nothing, so picks spread out in position and height.
//
// A round's shots are taken, integrated into the space map, and the next
// round is planned from the updated map.

import { cellKey, cellOf, DEG, length, popcount, sub, unityForward, type Vec3 } from "./geometry.ts";
import { CellGrid } from "./cell-grid.ts";
import { directionBin, FREE, hasClearance, OCCUPIED, ZoneRules, type ExploreSettings, type SpaceMap, type Zone } from "./explore.ts";

export type PlannedView = {
  position: Vec3;
  /** Unity pitch (+ = down) and yaw, degrees. */
  pitch: number;
  yaw: number;
  gain: number;
  /** Unknown cells in view. */
  unknown: number;
  /** Nearby surface cells seen from a new direction. */
  newAngles: number;
};

export type ViewPlanSettings = Pick<
  ExploreSettings,
  | "maxRayLength"
  | "viewDistance"
  | "newAngleWeight"
  | "clearance"
  | "maxRadius"
  | "viewHeights"
  | "shotsPerRound"
  | "minShotGain"
  | "targetViews"
  | "candidates"
>;

/** Full field of view of the stored images, radians. */
export type Fov = { hfov: number; vfov: number };

/** A view that failed (e.g. no HUD in the frame): the same spot and direction isn't planned again. */
export type AvoidView = { position: Vec3; pitch: number; yaw: number };

/**
 * "Shoot this better": plan only for the surfaces within `radius` of `center`. Every camera
 * points at the centre, from where it is within viewDistance.
 */
export type PlanTarget = { center: Vec3; radius: number };

export type PlanStats = { reachable: number; sampled: number; candidates: number; bestGain: number; ms: number };

const RAY_COUNT = 800;
/** Camera pitches tried (Unity: + = looking down). Straight up / down are left to the floor / ceiling-facing tilts. */
const PITCHES = [-70, -45, -20, 0, 20, 45, 70];
/** Yaw steps at the horizon; fewer towards the poles. */
const YAWS_AT_HORIZON = 16;
/** Only rays this far inside the frustum count (the image edges are often cut by the HUD / grazing). */
const FRUSTUM_MARGIN = 0.9;
/**
 * Weight of a new direction on a surface: most while it has been seen from less than half of
 * targetViews directions, so the weakest surfaces go first, and least once it has them all.
 * In the simulated room, 160 shots leave about a third fewer surfaces seen from a single
 * direction than with the same weight up to targetViews, for a few less seen from 4 or more.
 */
const WEAK_WEIGHT = 2;
const HALFWAY_WEIGHT = 0.6;
const SATURATED_WEIGHT = 0.35;
function directionWeight(directions: number, targetViews: number): number {
  return directions * 2 < targetViews ? WEAK_WEIGHT : directions < targetViews ? HALFWAY_WEIGHT : SATURATED_WEIGHT;
}
/**
 * Unknown space only counts for this far along a ray (metres): beyond that it
 * is as likely to be behind a surface that hasn't been seen yet (or a wall
 * seen only in patches, with the void outside it) as to be visible.
 */
export const UNKNOWN_RUN = 1.0;
/** A failed view blocks directions within this angle from spots within AVOID_RADIUS. */
const AVOID_COS = Math.cos(35 * DEG);
const AVOID_RADIUS = 0.75;
/** A target isn't shot from closer than this (metres): so near, a photo shows little of what is around it. */
const MIN_TARGET_DISTANCE = 0.8;
/** Steepest pitch used to point at a target: straight up / down leaves the yaw undefined. */
const MAX_TARGET_PITCH = 85;

/** `count` near-uniform directions (a Fibonacci sphere). */
export function sphereDirections(count: number): Vec3[] {
  const out: Vec3[] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (2 * (i + 0.5)) / count;
    const r = Math.sqrt(1 - y * y);
    const a = i * golden;
    out.push({ x: Math.cos(a) * r, y, z: Math.sin(a) * r });
  }
  return out;
}

const RAYS = sphereDirections(RAY_COUNT);

/** Per ray, the bit of the direction bin a surface it hits is seen from. */
const RAY_BITS = RAYS.map((d) => 1 << directionBin({ x: -d.x, y: -d.y, z: -d.z }));

type Orientation = { pitch: number; yaw: number; forward: Vec3; rays: Uint16Array };

const orientationCache = new Map<string, Orientation[]>();

/** Camera orientations, each with the RAYS inside its frustum. */
export function orientations(fov: Fov): Orientation[] {
  const cacheKey = `${fov.hfov.toFixed(4)},${fov.vfov.toFixed(4)}`;
  const cached = orientationCache.get(cacheKey);
  if (cached) return cached;
  const tanX = Math.tan(fov.hfov / 2) * FRUSTUM_MARGIN;
  const tanY = Math.tan(fov.vfov / 2) * FRUSTUM_MARGIN;
  const out: Orientation[] = [];
  for (const pitch of PITCHES) {
    const count = Math.max(4, Math.round(YAWS_AT_HORIZON * Math.cos(pitch * DEG)));
    const stagger = (PITCHES.indexOf(pitch) % 2) * (180 / count);
    for (let i = 0; i < count; i++) out.push(orientation(pitch, (stagger + (i * 360) / count) % 360, tanX, tanY));
  }
  orientationCache.set(cacheKey, out);
  return out;
}

/** An orientation and the RAYS inside its frustum. */
function orientation(pitch: number, yaw: number, tanX: number, tanY: number): Orientation {
  const f = unityForward(pitch, yaw);
  const right = { x: Math.cos(yaw * DEG), y: 0, z: -Math.sin(yaw * DEG) };
  const up = { x: f.y * right.z - f.z * right.y, y: f.z * right.x - f.x * right.z, z: f.x * right.y - f.y * right.x };
  const rays: number[] = [];
  RAYS.forEach((d, idx) => {
    const z = d.x * f.x + d.y * f.y + d.z * f.z;
    if (z <= 0) return;
    const x = d.x * right.x + d.y * right.y + d.z * right.z;
    const y = d.x * up.x + d.y * up.y + d.z * up.z;
    if (Math.abs(x / z) <= tanX && Math.abs(y / z) <= tanY) rays.push(idx);
  });
  return { pitch, yaw, forward: f, rays: Uint16Array.from(rays) };
}

/** The orientation at `p` that points at `at`. */
function orientationTowards(p: Vec3, at: Vec3, fov: Fov): Orientation {
  const d = sub(at, p);
  const pitch = Math.atan2(-d.y, Math.hypot(d.x, d.z)) / DEG;
  const yaw = (Math.atan2(d.x, d.z) / DEG + 360) % 360;
  return orientation(
    Math.max(-MAX_TARGET_PITCH, Math.min(MAX_TARGET_PITCH, pitch)),
    yaw,
    Math.tan(fov.hfov / 2) * FRUSTUM_MARGIN,
    Math.tan(fov.vfov / 2) * FRUSTUM_MARGIN,
  );
}

/** What the views picked so far this round would see. */
class Overlay {
  /** Unknown cells already in view of a picked shot. */
  readonly unknown = new Set<number>();
  /** Surface cell -> direction bins picked shots see it from. */
  readonly bins = new Map<number, number>();
  version = 0;
}

type RayScores = { value: Float32Array; unknown: Uint16Array; newAngles: Uint16Array };

/**
 * Traces every ray from `p` and scores it. With `commit`, instead adds what
 * the rays in `commit` see to the overlay. With `target`, only its surfaces count.
 */
function traceRays(
  map: SpaceMap,
  p: Vec3,
  settings: ViewPlanSettings,
  zones: ZoneRules,
  overlay: Overlay,
  commit?: Uint16Array,
  target?: PlanTarget,
): RayScores {
  const s = map.cellSize;
  const step = s * 0.75;
  const cells = map.cells;
  const value = new Float32Array(RAY_COUNT);
  const unknown = new Uint16Array(RAY_COUNT);
  const newAngles = new Uint16Array(RAY_COUNT);
  // Each cell counts once per spot, for the first ray that reaches it.
  const seen = new Set<number>();
  const targetViews = Math.max(1, settings.targetViews);
  const rayIndices = commit ?? RAYS.keys();
  for (const i of rayIndices) {
    const d = RAYS[i]!;
    let unknownStart = -1;
    for (let t = step; t < settings.maxRayLength; t += step) {
      const q = { x: p.x + d.x * t, y: p.y + d.y * t, z: p.z + d.z * t };
      const ix = cellOf(q.x, s), iy = cellOf(q.y, s), iz = cellOf(q.z, s);
      const flags = cells.get(ix, iy, iz);
      if (flags & OCCUPIED) {
        const key = cellKey(ix, iy, iz);
        if (t <= settings.viewDistance && !seen.has(key) && zones.wanted(q) && (!target || length(sub(q, target.center)) <= target.radius)) {
          seen.add(key);
          const bit = RAY_BITS[i]!;
          const mask = (map.views.get(key) ?? 0) | (overlay.bins.get(key) ?? 0);
          if (commit) overlay.bins.set(key, (overlay.bins.get(key) ?? 0) | bit);
          else if (!(mask & bit)) {
            const weight = directionWeight(popcount(mask), targetViews);
            value[i]! += settings.newAngleWeight * weight * (1 - (0.4 * t) / settings.viewDistance);
            newAngles[i]!++;
          }
        }
        break;
      }
      if (zones.blocked(q)) break;
      if (flags & FREE) continue;
      if (unknownStart < 0) unknownStart = t;
      else if (t - unknownStart > UNKNOWN_RUN) break;
      const key = cellKey(ix, iy, iz);
      if (!target && !seen.has(key) && !overlay.unknown.has(key) && zones.wanted(q)) {
        seen.add(key);
        if (commit) overlay.unknown.add(key);
        else {
          value[i]! += 1;
          unknown[i]!++;
        }
      }
    }
  }
  return { value, unknown, newAngles };
}

type Scored = { position: Vec3; best: { view: PlannedView; rays: Uint16Array } | null; version: number };

function bestView(
  map: SpaceMap,
  p: Vec3,
  settings: ViewPlanSettings,
  zones: ZoneRules,
  overlay: Overlay,
  dirs: Orientation[],
  avoid: readonly AvoidView[],
  target?: PlanTarget,
): Scored["best"] {
  const scores = traceRays(map, p, settings, zones, overlay, undefined, target);
  const nearbyFailures = avoid.filter((a) => length(sub(a.position, p)) < AVOID_RADIUS).map((a) => unityForward(a.pitch, a.yaw));
  let best: Scored["best"] = null;
  for (const o of dirs) {
    if (nearbyFailures.some((f) => f.x * o.forward.x + f.y * o.forward.y + f.z * o.forward.z > AVOID_COS)) continue;
    let gain = 0;
    let unknown = 0;
    let newAngles = 0;
    for (const i of o.rays) {
      gain += scores.value[i]!;
      unknown += scores.unknown[i]!;
      newAngles += scores.newAngles[i]!;
    }
    if (!best || gain > best.view.gain) best = { view: { position: p, pitch: o.pitch, yaw: o.yaw, gain, unknown, newAngles }, rays: o.rays };
  }
  return best;
}

/** Simple deterministic PRNG (mulberry32), so a plan can be reproduced in tests. */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Cells the camera may be planned in, in the order they were reached, each with the height of the floor under it (NaN: none in range). */
export class ReachedCells {
  readonly ix: number[] = [];
  readonly iy: number[] = [];
  readonly iz: number[] = [];
  /** Centre height of the floor cell under it, NaN when there is none in range. */
  readonly floor: number[] = [];
  private readonly grid = new CellGrid();

  get size(): number {
    return this.ix.length;
  }
  has(ix: number, iy: number, iz: number): boolean {
    return this.grid.get(ix, iy, iz) !== 0;
  }
  add(ix: number, iy: number, iz: number, floor: number): void {
    this.grid.set(ix, iy, iz, 1, true);
    this.ix.push(ix);
    this.iy.push(iy);
    this.iz.push(iz);
    this.floor.push(floor);
  }
}

/**
 * Where a camera may be planned: seen-free cells connected (6-neighbour flood
 * fill through seen-free cells) to an anchor, every one of them standing over
 * a seen floor no further below than the highest viewHeight (plus a cell for
 * rounding). Anchors are stations you placed and 360 stations, never shots
 * the planner chose: the fill is redone every round on the latest map, so it
 * already covers whatever planned shots revealed, and one bad shot can't
 * become a foothold. That's the premise of viewHeights:
 * shots are taken at those heights above a floor. Free space seen out of a
 * window or over a balcony into a world's void has no floor under it, so the
 * fill stops there instead of leaking out (and rooftops or ledges seen only
 * through a window aren't connected to the inside by supported space).
 *
 * With "only explore here" boxes no floor is needed: the fill can't leave the
 * boxes, so the camera may fly in them, up beside a tall wall for example.
 */
export function reachableSpace(
  map: SpaceMap,
  anchors: readonly Vec3[],
  origin: Vec3,
  settings: Pick<ViewPlanSettings, "viewHeights" | "maxRadius">,
  zones: ZoneRules,
): ReachedCells {
  const s = map.cellSize;
  const cells = map.cells;
  const maxGap = Math.max(0, ...settings.viewHeights) + s;
  const steps = Math.ceil(maxGap / s);
  const centre = (ix: number, iy: number, iz: number): Vec3 => ({ x: (ix + 0.5) * s, y: (iy + 0.5) * s, z: (iz + 0.5) * s });
  const isFree = (ix: number, iy: number, iz: number) => cells.get(ix, iy, iz) === FREE;
  /**
   * Height of the seen floor under a cell, or null when no surface has been seen
   * close enough below. (Cells in between may be unseen: depth rays are
   * sampled sparsely, so a column is rarely seen through in full.)
   */
  const floorUnder = (ix: number, iy: number, iz: number): number | null => {
    for (let k = 1; k <= steps; k++) if (cells.get(ix, iy - k, iz) & OCCUPIED) return (iy - k + 0.5) * s;
    return null;
  };
  const flying = zones.include.length > 0;
  /** The floor under a free cell (NaN: none, but it may fly there), or null when the camera may not be there. */
  const passable = (ix: number, iy: number, iz: number): number | null => {
    const c = centre(ix, iy, iz);
    return length(sub(c, origin)) <= settings.maxRadius && zones.allowed(c) ? (floorUnder(ix, iy, iz) ?? (flying ? NaN : null)) : null;
  };

  const reached = new ReachedCells();
  /** Free cells found not passable, so they aren't worked out again from each neighbour. */
  const rejected = new CellGrid();
  const visit = (ix: number, iy: number, iz: number) => {
    if (!isFree(ix, iy, iz) || reached.has(ix, iy, iz) || rejected.get(ix, iy, iz)) return;
    const floor = passable(ix, iy, iz);
    if (floor === null) rejected.set(ix, iy, iz, 1, true);
    else reached.add(ix, iy, iz, floor);
  };
  for (const a of anchors) {
    const ix = cellOf(a.x, s), iy = cellOf(a.y, s), iz = cellOf(a.z, s);
    visit(ix, iy, iz);
    // A station held higher than the view heights: drop down its column to where it is supported.
    if (!reached.has(ix, iy, iz)) {
      for (let y = iy - 1; isFree(ix, y, iz); y--) {
        visit(ix, y, iz);
        if (reached.has(ix, y, iz)) break;
      }
    }
  }
  // Cells are visited in the order they were added, so the list is also the flood fill's queue.
  for (let head = 0; head < reached.size; head++) {
    const ix = reached.ix[head]!, iy = reached.iy[head]!, iz = reached.iz[head]!;
    visit(ix + 1, iy, iz);
    visit(ix - 1, iy, iz);
    visit(ix, iy + 1, iz);
    visit(ix, iy - 1, iz);
    visit(ix, iy, iz + 1);
    visit(ix, iy, iz - 1);
  }
  return reached;
}

/**
 * Candidate camera spots: reachable cells sampled uniformly at random, each
 * lifted to every viewHeight above its floor, kept below the ceiling. Cells
 * with no floor in range are spots as they are, and get half of the candidates.
 * With `target`, only spots at a useful distance from it.
 */
export function candidateSpots(
  map: SpaceMap,
  reached: ReachedCells,
  settings: ViewPlanSettings,
  zones: ZoneRules,
  random: () => number,
  target?: PlanTarget,
): { spots: Vec3[]; sampled: number } {
  const s = map.cellSize;
  const heights = settings.viewHeights.length ? settings.viewHeights : [0];
  const maxHeight = Math.max(...heights);
  // How many base cells to sample so roughly `candidates` spots come out.
  const flying = reached.floor.some(Number.isNaN);
  const onFloor = flying ? settings.candidates / 2 : settings.candidates;
  const want = Math.max(1, Math.ceil(onFloor / Math.max(1, heights.length * 0.6)));
  const wantFlying = Math.ceil(settings.candidates / 2);
  const sample: Array<{ c: Vec3; floor: number }> = [];
  const air: Vec3[] = [];
  let eligible = 0;
  let eligibleAir = 0;
  for (let i = 0; i < reached.size; i++) {
    const c = { x: (reached.ix[i]! + 0.5) * s, y: (reached.iy[i]! + 0.5) * s, z: (reached.iz[i]! + 0.5) * s };
    if (target && Math.hypot(c.x - target.center.x, c.z - target.center.z) > settings.viewDistance) continue;
    if (Number.isNaN(reached.floor[i]!)) {
      if (target && length(sub(c, target.center)) > settings.viewDistance) continue;
      eligibleAir++;
      const pick = air.length < wantFlying ? air.length : Math.floor(random() * eligibleAir);
      if (pick < wantFlying) air[pick] = c;
      continue;
    }
    eligible++;
    const pick = sample.length < want ? sample.length : Math.floor(random() * eligible);
    if (pick >= want) continue;
    sample[pick] = { c, floor: reached.floor[i]! };
  }
  const spots: Vec3[] = [];
  const taken = new Set<number>();
  // Ceiling: the lowest surface above the spot in any column within the
  // clearance of it (a ceiling seen at a distance is only hit here and there),
  // up to where the highest shot plus its clearance would reach.
  const reach = Math.ceil((settings.clearance + s * 0.5) / s);
  const ceilingOver = (c: Vec3, floor: number): number | null => {
    const ix = cellOf(c.x, s), iz = cellOf(c.z, s);
    const top = cellOf(floor + maxHeight + settings.clearance + s, s);
    for (let iy = cellOf(c.y, s); iy <= top; iy++) {
      for (let dx = -reach; dx <= reach; dx++) {
        for (let dz = -reach; dz <= reach; dz++) {
          if (Math.hypot(dx, dz) > reach) continue;
          if (map.cells.get(ix + dx, iy, iz + dz) & OCCUPIED) return (iy + 0.5) * s;
        }
      }
    }
    return null;
  };
  const add = (p: Vec3) => {
    if (target) {
      const distance = length(sub(p, target.center));
      if (distance < MIN_TARGET_DISTANCE || distance > settings.viewDistance) return;
    }
    const key = map.key(p);
    if (taken.has(key) || !reached.has(cellOf(p.x, s), cellOf(p.y, s), cellOf(p.z, s)) || !zones.allowed(p) || !hasClearance(map, p, settings.clearance)) return;
    taken.add(key);
    spots.push(p);
  };
  for (const { c, floor } of sample) {
    const ceiling = ceilingOver(c, floor);
    for (const h of heights) {
      let y = floor + h;
      if (ceiling !== null) y = Math.min(y, ceiling - settings.clearance);
      if (y <= floor + settings.clearance) continue;
      add({ x: c.x, y, z: c.z });
    }
  }
  for (const c of air) add(c);
  return { spots, sampled: sample.length + air.length };
}

/**
 * Plans up to shotsPerRound shots that together add the most: unknown space
 * plus nearby surfaces seen from new directions. Empty when nothing is worth
 * at least minShotGain. With `target`, the shots all point at that spot, and
 * only surfaces around it seen from new directions count.
 */
export function planViews(
  map: SpaceMap,
  origin: Vec3,
  anchors: readonly Vec3[],
  fov: Fov,
  settings: ViewPlanSettings,
  zoneList: readonly Zone[] = [],
  avoid: readonly AvoidView[] = [],
  seed = Date.now(),
  stats: PlanStats = { reachable: 0, sampled: 0, candidates: 0, bestGain: 0, ms: 0 },
  target?: PlanTarget,
): PlannedView[] {
  const t0 = performance.now();
  const zones = new ZoneRules(zoneList);
  const dirs = target ? [] : orientations(fov);
  const overlay = new Overlay();
  const reached = reachableSpace(map, anchors, origin, settings, zones);
  const { spots, sampled } = candidateSpots(map, reached, settings, zones, rng(seed), target);
  stats.reachable = reached.size;
  stats.sampled = sampled;
  stats.candidates = spots.length;

  const score = (s: Scored) => {
    s.best = bestView(map, s.position, settings, zones, overlay, target ? [orientationTowards(s.position, target.center, fov)] : dirs, avoid, target);
    s.version = overlay.version;
  };
  let queue: Scored[] = spots.map((position) => ({ position, best: null, version: -1 }));
  const gainOf = (s: Scored) => s.best?.view.gain ?? 0;
  for (const s of queue) score(s);
  stats.bestGain = Math.max(0, ...queue.map(gainOf));
  const byGain = (a: Scored, b: Scored) => gainOf(b) - gainOf(a);
  queue = queue.filter((s) => gainOf(s) >= settings.minShotGain).sort(byGain);

  const picks: PlannedView[] = [];
  const wanted = Math.max(1, Math.floor(settings.shotsPerRound));
  while (picks.length < wanted && queue.length) {
    const top = queue[0]!;
    if (top.version !== overlay.version) {
      // Stale: re-score against what's been picked; scores only go down.
      score(top);
      queue.shift();
      if (gainOf(top) >= settings.minShotGain) insertSorted(queue, top, byGain);
      continue;
    }
    queue.shift();
    const { view, rays } = top.best!;
    picks.push(view);
    traceRays(map, view.position, settings, zones, overlay, rays, target);
    overlay.version++;
    // The spot may still be worth another direction.
    insertSorted(queue, top, byGain);
  }
  stats.ms = performance.now() - t0;
  return picks;
}

function insertSorted<T>(list: T[], item: T, compare: (a: T, b: T) => number): void {
  let lo = 0;
  let hi = list.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (compare(list[mid]!, item) <= 0) lo = mid + 1;
    else hi = mid;
  }
  list.splice(lo, 0, item);
}

/** Orders shots as a nearest-neighbour tour from `start` (shorter camera jumps). */
export function tourOrder(views: PlannedView[], start: Vec3): PlannedView[] {
  const left = [...views];
  const out: PlannedView[] = [];
  let at = start;
  while (left.length) {
    let bi = 0;
    for (let i = 1; i < left.length; i++) if (length(sub(left[i]!.position, at)) < length(sub(left[bi]!.position, at))) bi = i;
    const [next] = left.splice(bi, 1);
    out.push(next!);
    at = next!.position;
  }
  return out;
}
