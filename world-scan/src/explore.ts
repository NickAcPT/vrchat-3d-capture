// EXPERIMENTAL autonomous exploration.
//
// A coarse 3D grid (Unity world) records which cells hold surfaces
// ("occupied") and which cells a camera has seen through ("free": carved
// along each depth ray up to just before the surface it hit). Cells in
// neither set are unknown. The next station is a known-free cell near an
// existing station, clear of surfaces, that sees the most unknown cells.
//
// The camera is moved by setting its pose, so it never has to "walk"; only
// cells a camera has actually seen through are candidates, which keeps
// stations out of walls and closed-off voids.

import type { LidarFrame } from "../../extract-frames-to-colmap.ts";
import { CellGrid } from "./cell-grid.ts";
import { cameraToUnity, cellFromKey, cellKey, cellOf, DEG, length, sub, type Vec3 } from "./geometry.ts";
import type { CaptureView } from "./pointcloud.ts";

export type ExploreSettings = {
  /** Grid cell edge in metres. */
  cellSize: number;
  /** Stop after this many stations in one run. */
  maxStations: number;
  /** Candidate distances from an existing station, metres. */
  minStep: number;
  maxStep: number;
  /** New stations must be at least this far from every existing one. */
  minSpacing: number;
  /** No occupied cell within this distance of a station, metres. */
  clearance: number;
  /** Never go further than this from the first station, metres. */
  maxRadius: number;
  /** Height offsets (metres) tried relative to the station a candidate grows from. */
  heightOffsets: number[];
  /** Stop when the best candidate's gain (unknown cells + weighted new viewing angles) is below this. */
  minGain: number;
  /** Surfaces closer than this (metres) are recorded with the direction they were seen from. */
  viewDistance: number;
  /** Gain for each nearby surface cell a candidate would see from a direction it hasn't been seen from yet. */
  newAngleWeight: number;
  /** Rays traced per depth image to carve free space (every Nth pixel). */
  rayStride: number;
  /** Free space is carved at most this far along a ray, metres. */
  maxRayLength: number;
  /** Stations further than this from the nearest seen surface are scored down (metres). */
  preferredSurfaceDistance: number;

  // --- strategy -------------------------------------------------------------
  /**
   * "panorama": pick a station, shoot full 360s there (at the 360 heights).
   * "parallax" (experimental): plan every shot on its own (position, height and
   * direction), for the most new viewing angles on surfaces; see parallax.ts.
   */
  strategy: ExploreStrategy;
  /** Parallax: camera heights tried above the floor under each spot (metres). */
  viewHeights: number[];
  /** Parallax: shots planned together before the space map is updated with them. */
  shotsPerRound: number;
  /** Parallax: stop after this many shots in one run. */
  maxShots: number;
  /** Parallax: stop when no shot would add at least this much gain. */
  minShotGain: number;
  /** Directions a surface should be seen from: the fewer it has of them, the more another one is worth to Parallax. */
  targetViews: number;
  /** Parallax: candidate camera spots sampled from seen-free space per round. */
  candidates: number;

  // --- "Shoot this better" (a spot picked in the viewer) ----------------------
  /** Shots taken of the spot. */
  spotShots: number;
  /** Surfaces within this distance of the picked point are the ones to see from new directions (metres). */
  spotRadius: number;
};

export type ExploreStrategy = "panorama" | "parallax";
export const EXPLORE_STRATEGIES: readonly ExploreStrategy[] = ["panorama", "parallax"];

export const DEFAULT_EXPLORE_SETTINGS: ExploreSettings = {
  cellSize: 0.2,
  maxStations: 20,
  minStep: 0.5,
  maxStep: 1.6,
  minSpacing: 0.6,
  clearance: 0.3,
  maxRadius: 40,
  heightOffsets: [0],
  minGain: 25,
  viewDistance: 5,
  newAngleWeight: 4,
  rayStride: 12,
  maxRayLength: 12,
  preferredSurfaceDistance: 0.9,
  strategy: "parallax",
  viewHeights: [0.4, 1.0, 1.6, 2.3],
  shotsPerRound: 12,
  maxShots: 240,
  minShotGain: 20,
  targetViews: 5,
  candidates: 300,
  spotShots: 10,
  spotRadius: 1,
};

/**
 * Box in Unity world, rotated by `rotation`: Euler angles in degrees, as
 * Unity's Transform.eulerAngles (applied Z, then X, then Y; absent = axis-
 * aligned). "include": when any exist, explore only places stations (and only
 * counts unexplored space) inside them. "exclude": no stations or paths
 * inside, and they block the gain rays like a wall.
 */
export type Zone = {
  id: number;
  mode: "include" | "exclude";
  center: Vec3;
  size: Vec3;
  rotation?: Vec3;
  /**
   * Keep-out boxes only: something that has since gone (people) was in here up to and including
   * this shot. Later shots get the pixels that look through it masked (see subject-mask.ts).
   */
  subjectUntil?: number;
  /**
   * With subjectUntil: they moved while the shots were taken, so they are to be left out. The
   * shots up to that one get their pixels masked, and the later ones nothing.
   */
  subjectMoved?: boolean;
};

/**
 * Unity's rotation matrix for Euler angles in degrees (Quaternion.Euler:
 * R = Ry * Rx * Rz), row-major: world = R * local.
 */
export function eulerMatrix(r: Vec3 | undefined): number[] {
  const rad = Math.PI / 180;
  const [cx, sx] = [Math.cos((r?.x ?? 0) * rad), Math.sin((r?.x ?? 0) * rad)];
  const [cy, sy] = [Math.cos((r?.y ?? 0) * rad), Math.sin((r?.y ?? 0) * rad)];
  const [cz, sz] = [Math.cos((r?.z ?? 0) * rad), Math.sin((r?.z ?? 0) * rad)];
  return [
    cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx,
    cx * sz, cx * cz, -sx,
    -sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx,
  ];
}

/** A point in a zone's own axes (its centre at 0) to Unity world. */
export function zoneToWorld(z: Zone, local: Vec3): Vec3 {
  const m = eulerMatrix(z.rotation);
  return {
    x: z.center.x + m[0]! * local.x + m[1]! * local.y + m[2]! * local.z,
    y: z.center.y + m[3]! * local.x + m[4]! * local.y + m[5]! * local.z,
    z: z.center.z + m[6]! * local.x + m[7]! * local.y + m[8]! * local.z,
  };
}

/** A zone with its rotation worked out once (inZone runs for every ray step). */
type CompiledZone = { c: Vec3; m: number[]; half: Vec3 };
function compileZone(z: Zone): CompiledZone {
  return { c: z.center, m: eulerMatrix(z.rotation), half: { x: Math.abs(z.size.x) / 2, y: Math.abs(z.size.y) / 2, z: Math.abs(z.size.z) / 2 } };
}
function insideCompiled({ c, m, half }: CompiledZone, p: Vec3): boolean {
  const dx = p.x - c.x;
  const dy = p.y - c.y;
  const dz = p.z - c.z;
  // World to the zone's own axes: the inverse (transpose) of its rotation.
  return (
    Math.abs(m[0]! * dx + m[3]! * dy + m[6]! * dz) <= half.x &&
    Math.abs(m[1]! * dx + m[4]! * dy + m[7]! * dz) <= half.y &&
    Math.abs(m[2]! * dx + m[5]! * dy + m[8]! * dz) <= half.z
  );
}

export function inZone(z: Zone, p: Vec3): boolean {
  return insideCompiled(compileZone(z), p);
}

/**
 * A zone's rotation as Euler degrees. Zones saved before they could tilt
 * stored only a turn about Y, as a number.
 */
export function zoneRotation(value: unknown): Vec3 {
  if (typeof value === "number" && Number.isFinite(value)) return { x: 0, y: value, z: 0 };
  const v = value as Partial<Record<"x" | "y" | "z", unknown>> | null | undefined;
  const axis = (a: unknown) => (typeof a === "number" && Number.isFinite(a) ? a : 0);
  return { x: axis(v?.x), y: axis(v?.y), z: axis(v?.z) };
}

export class ZoneRules {
  readonly include: Zone[];
  readonly exclude: Zone[];
  private readonly includeBoxes: CompiledZone[];
  private readonly excludeBoxes: CompiledZone[];
  constructor(zones: readonly Zone[]) {
    this.include = zones.filter((z) => z.mode === "include");
    this.exclude = zones.filter((z) => z.mode === "exclude");
    this.includeBoxes = this.include.map(compileZone);
    this.excludeBoxes = this.exclude.map(compileZone);
  }
  blocked(p: Vec3): boolean {
    // Plain loops: these run for every ray step.
    for (const z of this.excludeBoxes) if (insideCompiled(z, p)) return true;
    return false;
  }
  /** Inside an include zone, or there are none. */
  wanted(p: Vec3): boolean {
    for (const z of this.includeBoxes) if (insideCompiled(z, p)) return true;
    return this.includeBoxes.length === 0;
  }
  allowed(p: Vec3): boolean {
    return this.wanted(p) && !this.blocked(p);
  }
}

/**
 * 26 viewing-direction bins (the cube's faces, edges and corners, ~45° apart),
 * as a bit index. A direction component counts as + or - beyond sin(22.5°).
 */
export function directionBin(d: Vec3): number {
  const len = Math.hypot(d.x, d.y, d.z) || 1;
  const q = (c: number) => (c / len > 0.383 ? 2 : c / len < -0.383 ? 0 : 1);
  const i = q(d.x) * 9 + q(d.y) * 3 + q(d.z); // 0..26, 13 (all zero) can't happen for a unit vector
  return i > 13 ? i - 1 : i;
}

/** Saved space-map format; older ones are rebuilt from the captures on open. */
const MAP_FORMAT = -4;
const BINS = 26;

/** SpaceMap.cells flags. */
export const FREE = 1;
export const OCCUPIED = 2;

/**
 * Counts rather than sets, so a capture can be taken back out exactly (deleting
 * shots subtracts them instead of rebuilding everything). A cell is occupied /
 * free while its count is above zero; entries are dropped when they reach zero.
 */
export class SpaceMap {
  /** Surface cell -> number of depth hits in it. */
  readonly occupied: ReadonlyMap<number, number> = new Map<number, number>();
  /** Cell -> number of ray steps that passed through it. */
  readonly free: ReadonlyMap<number, number> = new Map<number, number>();
  /** FREE / OCCUPIED flags per cell: which of the two maps above hold it, for fast lookups. Kept in step by setCount. */
  readonly cells = new CellGrid();
  /** Surface cell -> bitmask of directionBin()s (surface towards camera) it was seen from up close. */
  readonly views = new Map<number, number>();
  /** Surface cell -> per-bin count behind `views`. */
  private readonly viewCounts = new Map<number, Uint16Array>();
  /** False for maps saved in an older format: they need a rebuild. */
  hasViews = true;

  /** Goes up with every change, so what was worked out from the map can be kept until then. */
  revision = 0;

  constructor(readonly cellSize: number) {}

  /** Bitmask of directions the surface cell at `p` has been seen from. */
  viewMask(p: Vec3): number {
    return this.views.get(this.key(p)) ?? 0;
  }

  get viewedCells(): number {
    return this.views.size;
  }

  /** Grid key of the cell holding `p`. */
  key(p: Vec3): number {
    const s = this.cellSize;
    return cellKey(cellOf(p.x, s), cellOf(p.y, s), cellOf(p.z, s));
  }

  /** The only place `occupied` and `free` change, so `cells` always matches them. */
  private setCount(flag: typeof FREE | typeof OCCUPIED, key: number, before: number, after: number): void {
    const map = (flag === FREE ? this.free : this.occupied) as Map<number, number>;
    if (after > 0) map.set(key, after);
    else map.delete(key);
    if (after > 0 !== before > 0) {
      const { ix, iy, iz } = cellFromKey(key);
      this.cells.set(ix, iy, iz, flag, after > 0);
    }
  }

  private bump(flag: typeof FREE | typeof OCCUPIED, key: number, delta: number): void {
    const before = (flag === FREE ? this.free : this.occupied).get(key) ?? 0;
    this.setCount(flag, key, before, before + delta);
  }

  private bumpView(key: number, bin: number, delta: number): void {
    let counts = this.viewCounts.get(key);
    if (!counts) {
      if (delta < 0) return;
      counts = new Uint16Array(BINS);
      this.viewCounts.set(key, counts);
    }
    counts[bin] = Math.max(0, Math.min(65535, counts[bin]! + delta));
    const bit = 1 << bin;
    const mask = counts[bin]! > 0 ? (this.views.get(key) ?? 0) | bit : (this.views.get(key) ?? 0) & ~bit;
    if (mask) this.views.set(key, mask);
    else {
      this.views.delete(key);
      this.viewCounts.delete(key);
    }
  }

  /** FREE / OCCUPIED flags of the cell holding `p`. */
  private flags(p: Vec3): number {
    const s = this.cellSize;
    return this.cells.get(cellOf(p.x, s), cellOf(p.y, s), cellOf(p.z, s));
  }

  isOccupied(p: Vec3): boolean {
    return (this.flags(p) & OCCUPIED) !== 0;
  }

  isFree(p: Vec3): boolean {
    return this.flags(p) === FREE;
  }

  isUnknown(p: Vec3): boolean {
    return this.flags(p) === 0;
  }

  /** Adds a capture's depth (sign +1), or takes exactly that back out (sign -1). */
  integrate(
    frame: Pick<LidarFrame, "width" | "height" | "depth">,
    view: CaptureView,
    rayStride: number,
    maxRayLength: number,
    viewDistance: number,
    sign: 1 | -1 = 1,
  ): void {
    this.revision++;
    const { width, height, depth } = frame;
    const { k, photoPos, photoRot } = view;
    const step = this.cellSize * 0.5;
    const stride = Math.max(1, Math.floor(rayStride));
    for (let y = 0; y < height; y += stride) {
      for (let x = 0; x < width; x += stride) {
        const d = depth[y * width + x]!;
        if (Number.isNaN(d)) continue;
        // Direction at unit depth, then the Euclidean length of the ray to the surface.
        const dir = { x: (x + 0.25 - k.cx) / k.fx, y: (y + 0.25 - k.cy) / k.fy, z: 1 };
        const dirLen = Math.hypot(dir.x, dir.y, 1);
        const hit = Number.isFinite(d) ? d * dirLen : Infinity;
        if (Number.isFinite(hit) && hit <= maxRayLength * 2) {
          const surface = cameraToUnity(photoPos, photoRot, { x: dir.x * d, y: dir.y * d, z: d });
          const key = this.key(surface);
          this.bump(OCCUPIED, key, sign);
          if (hit <= viewDistance) this.bumpView(key, directionBin(sub(photoPos, surface)), sign);
        }
        const carve = Math.min(hit - this.cellSize, maxRayLength);
        for (let t = 0; t < carve; t += step) {
          const z = t / dirLen;
          this.bump(FREE, this.key(cameraToUnity(photoPos, photoRot, { x: dir.x * z, y: dir.y * z, z })), sign);
        }
      }
    }
  }

  /** Marks every cell along a -> b as seen-through free space (sign -1 takes it back). */
  carveSegment(a: Vec3, b: Vec3, sign: 1 | -1 = 1): void {
    this.revision++;
    const delta = sub(b, a);
    const distance = length(delta);
    const step = this.cellSize * 0.25;
    for (let t = 0; t <= distance + 1e-9; t += step) {
      const f = distance > 0 ? t / distance : 0;
      this.bump(FREE, this.key({ x: a.x + delta.x * f, y: a.y + delta.y * f, z: a.z + delta.z * f }), sign);
    }
  }

  /** Marks a surface cell (tests / tools). */
  addOccupied(p: Vec3): void {
    this.bump(OCCUPIED, this.key(p), 1);
  }

  /** Marks a free cell (tests / tools). */
  addFree(p: Vec3): void {
    this.bump(FREE, this.key(p), 1);
  }

  // Format -4: f64 [-4, cellSize, nOccupied, nFree, nViews], f64 keys (occupied, free,
  // views), u32 counts (occupied, free), u16 per-bin view counts (26 per view cell).
  serialize(): Uint8Array {
    const header = new Float64Array([MAP_FORMAT, this.cellSize, this.occupied.size, this.free.size, this.viewCounts.size]);
    const occupiedKeys = Float64Array.from(this.occupied.keys());
    const freeKeys = Float64Array.from(this.free.keys());
    const viewKeys = Float64Array.from(this.viewCounts.keys());
    const occupiedCounts = Uint32Array.from(this.occupied.values());
    const freeCounts = Uint32Array.from(this.free.values());
    const viewCounts = new Uint16Array(this.viewCounts.size * BINS);
    let i = 0;
    for (const counts of this.viewCounts.values()) viewCounts.set(counts, BINS * i++);
    const parts: ArrayBufferView[] = [header, occupiedKeys, freeKeys, viewKeys, occupiedCounts, freeCounts, viewCounts];
    const out = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
    let offset = 0;
    for (const part of parts) {
      out.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset);
      offset += part.byteLength;
    }
    return out;
  }

  static deserialize(bytes: Uint8Array): SpaceMap {
    const copy = bytes.slice().buffer;
    const first = new Float64Array(copy, 0, 1)[0]!;
    if (first !== MAP_FORMAT) {
      // Older format (sets, no counts): only the cell size is useful; the caller rebuilds.
      const map = new SpaceMap(first < 0 ? new Float64Array(copy, 8, 1)[0]! : first);
      map.hasViews = false;
      return map;
    }
    const [, cellSize, nOcc, nFree, nViews] = new Float64Array(copy, 0, 5) as unknown as number[];
    const map = new SpaceMap(cellSize!);
    let offset = 40;
    const occupiedKeys = new Float64Array(copy, offset, nOcc!); offset += nOcc! * 8;
    const freeKeys = new Float64Array(copy, offset, nFree!); offset += nFree! * 8;
    const viewKeys = new Float64Array(copy, offset, nViews!); offset += nViews! * 8;
    const occupiedCounts = new Uint32Array(copy, offset, nOcc!); offset += nOcc! * 4;
    const freeCounts = new Uint32Array(copy, offset, nFree!); offset += nFree! * 4;
    const viewCounts = new Uint16Array(copy, offset, nViews! * BINS);
    for (let i = 0; i < nOcc!; i++) map.setCount(OCCUPIED, occupiedKeys[i]!, 0, occupiedCounts[i]!);
    for (let i = 0; i < nFree!; i++) map.setCount(FREE, freeKeys[i]!, 0, freeCounts[i]!);
    for (let i = 0; i < nViews!; i++) {
      const counts = viewCounts.slice(i * BINS, (i + 1) * BINS);
      let mask = 0;
      for (let b = 0; b < BINS; b++) if (counts[b]! > 0) mask |= 1 << b;
      if (!mask) continue;
      map.viewCounts.set(viewKeys[i]!, counts);
      map.views.set(viewKeys[i]!, mask);
    }
    return map;
  }
}

export type Candidate = { position: Vec3; gain: number; unknown?: number; newAngles?: number; from: number; score: number };

// Directions used to measure how much unknown space a candidate would see.
const GAIN_DIRECTIONS: Vec3[] = (() => {
  const dirs: Vec3[] = [];
  for (const pitch of [-50, -25, 0, 25, 50]) {
    const count = Math.max(8, Math.round(32 * Math.cos(pitch * DEG)));
    for (let i = 0; i < count; i++) {
      const yaw = (i / count) * 360 + (pitch % 50 === 0 ? 0 : 180 / count);
      dirs.push({ x: Math.sin(yaw * DEG) * Math.cos(pitch * DEG), y: Math.sin(pitch * DEG), z: Math.cos(yaw * DEG) * Math.cos(pitch * DEG) });
    }
  }
  dirs.push({ x: 0, y: 1, z: 0 }, { x: 0, y: -1, z: 0 });
  return dirs;
})();

export type Gain = {
  /** unknown + newAngleWeight * newAngles */
  gain: number;
  /** Unknown cells the camera would see. */
  unknown: number;
  /** Nearby surface cells it would see from a direction they haven't been seen from yet. */
  newAngles: number;
  nearestSurface: number;
};

/**
 * What a camera at `p` would add: unknown cells it would see, plus nearby
 * surface cells it would see from a new direction (3DGS needs every surface
 * from several angles, so re-seeing a surface from a new side is worth as much
 * as finding new space). Rays stop at the first surface or exclude zone; when
 * there are include zones, only cells inside them count.
 */
export function estimateGain(
  map: SpaceMap,
  p: Vec3,
  settings: Pick<ExploreSettings, "maxRayLength" | "viewDistance" | "newAngleWeight">,
  zones = new ZoneRules([]),
): Gain {
  const step = map.cellSize * 0.75;
  const counted = new Set<string>();
  const surfaces = new Set<string>();
  let unknown = 0;
  let newAngles = 0;
  let nearestSurface = Infinity;
  for (const d of GAIN_DIRECTIONS) {
    for (let t = step; t < settings.maxRayLength; t += step) {
      const q = { x: p.x + d.x * t, y: p.y + d.y * t, z: p.z + d.z * t };
      if (map.isOccupied(q)) {
        nearestSurface = Math.min(nearestSurface, t);
        const id = `${Math.floor(q.x / map.cellSize)},${Math.floor(q.y / map.cellSize)},${Math.floor(q.z / map.cellSize)}`;
        if (t <= settings.viewDistance && zones.wanted(q) && !surfaces.has(id)) {
          surfaces.add(id);
          const bit = 1 << directionBin({ x: -d.x, y: -d.y, z: -d.z });
          if (!(map.viewMask(q) & bit)) newAngles++;
        }
        break;
      }
      if (zones.blocked(q)) break;
      if (map.isUnknown(q) && zones.wanted(q)) {
        const id = `${Math.floor(q.x / map.cellSize)},${Math.floor(q.y / map.cellSize)},${Math.floor(q.z / map.cellSize)}`;
        if (!counted.has(id)) {
          counted.add(id);
          unknown++;
        }
      }
    }
  }
  return { gain: unknown + settings.newAngleWeight * newAngles, unknown, newAngles, nearestSurface };
}

export function hasClearance(map: SpaceMap, p: Vec3, clearance: number): boolean {
  const s = map.cellSize;
  const r = Math.ceil(clearance / s);
  for (let dx = -r; dx <= r; dx++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dz = -r; dz <= r; dz++) {
        if (Math.hypot(dx, dy, dz) * s > clearance + s * 0.5) continue;
        if (map.isOccupied({ x: p.x + dx * s, y: p.y + dy * s, z: p.z + dz * s })) return false;
      }
    }
  }
  return true;
}

/** Every sample along a -> b is in known free space and outside exclude zones (unless a itself is in one). */
function pathIsFree(map: SpaceMap, a: Vec3, b: Vec3, zones: ZoneRules): boolean {
  const startBlocked = zones.blocked(a);
  const delta = sub(b, a);
  const distance = length(delta);
  const step = map.cellSize * 0.5;
  for (let t = 0; t <= distance; t += step) {
    const f = t / distance;
    const q = { x: a.x + delta.x * f, y: a.y + delta.y * f, z: a.z + delta.z * f };
    if (!map.isFree(q) || (!startBlocked && zones.blocked(q))) return false;
  }
  return true;
}

/** Why candidate spots were turned down (for the log when nothing is left). */
export type RejectStats = {
  tried: number;
  tooFar: number;
  tooClose: number;
  zone: number;
  notSeenFree: number;
  nearSurface: number;
  noFreePath: number;
  lowGain: number;
  bestGain: number;
};

export function describeRejects(s: RejectStats, minGain: number): string {
  const parts = [
    [s.notSeenFree, "not in seen-through space"],
    [s.nearSurface, "too close to a surface"],
    [s.noFreePath, "no seen-free path from a station"],
    [s.tooClose, "too close to an existing station"],
    [s.zone, "outside include / inside keep-out zones"],
    [s.tooFar, "beyond max distance"],
    [s.lowGain, `gain below ${minGain} (best ${s.bestGain})`],
  ] as const;
  return `${s.tried} spots tried: ${parts.filter(([n]) => n > 0).map(([n, what]) => `${n} ${what}`).join(", ") || "none"}`;
}

/** Picks the next station, or null when nothing worthwhile is left. */
export function chooseNextStation(
  map: SpaceMap,
  stations: Vec3[],
  current: Vec3,
  settings: ExploreSettings,
  zoneList: readonly Zone[] = [],
  stats: RejectStats = { tried: 0, tooFar: 0, tooClose: 0, zone: 0, notSeenFree: 0, nearSurface: 0, noFreePath: 0, lowGain: 0, bestGain: 0 },
): Candidate | null {
  if (stations.length === 0) return null;
  const zones = new ZoneRules(zoneList);
  const origin = stations[0]!;
  const candidates: Candidate[] = [];
  const yawSteps = 24;
  const distanceSteps = 4;
  for (const [from, station] of stations.entries()) {
    for (const dh of settings.heightOffsets) {
      for (let i = 0; i < yawSteps; i++) {
        const yaw = (i / yawSteps) * Math.PI * 2;
        for (let j = 0; j < distanceSteps; j++) {
          const distance = settings.minStep + ((settings.maxStep - settings.minStep) * j) / Math.max(1, distanceSteps - 1);
          const p = { x: station.x + Math.sin(yaw) * distance, y: station.y + dh, z: station.z + Math.cos(yaw) * distance };
          stats.tried++;
          if (length(sub(p, origin)) > settings.maxRadius) { stats.tooFar++; continue; }
          if (stations.some((s) => length(sub(s, p)) < settings.minSpacing)) { stats.tooClose++; continue; }
          if (!zones.allowed(p)) { stats.zone++; continue; }
          if (!map.isFree(p)) { stats.notSeenFree++; continue; }
          if (!hasClearance(map, p, settings.clearance)) { stats.nearSurface++; continue; }
          if (!pathIsFree(map, station, p, zones)) { stats.noFreePath++; continue; }
          candidates.push({ position: p, gain: 0, from, score: 0 });
        }
      }
    }
  }
  // Include zones may be out of step range of every station; the camera is
  // teleported, so also try a lattice of seen-free spots inside each of them.
  for (const z of zones.include) {
    const volume = Math.max(1e-6, z.size.x * z.size.y * z.size.z);
    const spacing = Math.max(settings.minSpacing, map.cellSize, Math.cbrt(volume / 1500));
    // In the zone's own axes, so a turned box is filled, not its bounding box.
    const axis = (size: number) => {
      const n = Math.max(1, Math.floor(size / spacing));
      return Array.from({ length: n }, (_, i) => -size / 2 + (size * (i + 0.5)) / n);
    };
    for (const x of axis(z.size.x)) {
      for (const y of axis(z.size.y)) {
        for (const zz of axis(z.size.z)) {
          const p = zoneToWorld(z, { x, y, z: zz });
          stats.tried++;
          if (!zones.allowed(p)) { stats.zone++; continue; }
          if (length(sub(p, origin)) > settings.maxRadius) { stats.tooFar++; continue; }
          if (stations.some((s) => length(sub(s, p)) < settings.minSpacing)) { stats.tooClose++; continue; }
          if (!map.isFree(p)) { stats.notSeenFree++; continue; }
          if (!hasClearance(map, p, settings.clearance)) { stats.nearSurface++; continue; }
          candidates.push({ position: p, gain: 0, from: -1, score: 0 });
        }
      }
    }
  }
  let best: Candidate | null = null;
  for (const candidate of candidates) {
    const { gain, unknown, newAngles, nearestSurface } = estimateGain(map, candidate.position, settings, zones);
    candidate.gain = gain;
    candidate.unknown = unknown;
    candidate.newAngles = newAngles;
    stats.bestGain = Math.max(stats.bestGain, gain);
    if (gain < settings.minGain) {
      stats.lowGain++;
      continue;
    }
    // Prefer informative spots, mildly prefer ones close to where the camera is,
    // and score down spots out in open space far from every surface.
    const openSpace = Math.max(0, Math.min(nearestSurface, settings.maxRayLength) - settings.preferredSurfaceDistance);
    candidate.score = gain / (1 + 0.1 * length(sub(candidate.position, current))) / (1 + openSpace);
    if (!best || candidate.score > best.score) best = candidate;
  }
  return best;
}
