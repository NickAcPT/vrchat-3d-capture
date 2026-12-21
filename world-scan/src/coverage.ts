// How well each surface has been photographed: from how many of the 26 viewing
// directions (directionBin) it has been seen up close. 3DGS trains badly on
// surfaces seen from only one or two. Shown by the viewer's coverage view.

import { CellGrid } from "./cell-grid.ts";
import { FREE, hasClearance, OCCUPIED, ZoneRules, type SpaceMap, type Zone } from "./explore.ts";
import { cellFromKey, cellOf, popcount, type Vec3 } from "./geometry.ts";
import { reachableSpace, sphereDirections, UNKNOWN_RUN, type ReachedCells, type ViewPlanSettings } from "./parallax.ts";

/** A surface that doesn't count: outside the zones, or weak with nowhere the camera can be planned to see it from. */
export const NOT_COUNTED = 255;
/** Reachable space is first looked up in blocks this big (metres), to skip surfaces far from all of it. */
const BLOCK = 2;
/** Directions tried when looking for a place to see a surface from. */
const SIGHT_LINES = sphereDirections(200);
/** Surfaces seen from more directions than this always count: they were seen, whatever Explore can reach now. */
const WEAK = 1;

export type CoverageSummary = {
  /** Surface cells that count. */
  surfaces: number;
  /** How many of them were seen from exactly N directions, N being the index. */
  byDirections: number[];
};

export class Coverage {
  private readonly zones: ZoneRules;
  private readonly reachable = new CellGrid();
  /** Per block: 1 = near reachable space, 2 = not (0 = not worked out yet). */
  private readonly near = new CellGrid();
  private readonly reached: ReachedCells;
  /** Per cell: 1 = the camera can be planned somewhere that sees it, 2 = not (0 = not worked out yet). */
  private readonly sight = new CellGrid();
  /** Per cell: 1 = the camera fits there, 2 = not (0 = not worked out yet). */
  private readonly fits = new CellGrid();
  readonly summary: CoverageSummary;

  constructor(
    private readonly map: SpaceMap,
    anchors: readonly Vec3[],
    origin: Vec3,
    private readonly settings: Pick<ViewPlanSettings, "viewHeights" | "maxRadius" | "viewDistance" | "clearance">,
    zones: readonly Zone[] = [],
  ) {
    this.zones = new ZoneRules(zones);
    const s = map.cellSize;
    const reached = (this.reached = reachableSpace(map, anchors, origin, settings, this.zones));
    const block = (i: number) => cellOf((i + 0.5) * s, BLOCK);
    for (let i = 0; i < reached.size; i++) this.reachable.set(block(reached.ix[i]!), block(reached.iy[i]!), block(reached.iz[i]!), 1, true);

    const byDirections: number[] = [];
    let surfaces = 0;
    for (const key of map.occupied.keys()) {
      const { ix, iy, iz } = cellFromKey(key);
      const n = this.directions({ x: (ix + 0.5) * s, y: (iy + 0.5) * s, z: (iz + 0.5) * s });
      if (n === NOT_COUNTED) continue;
      surfaces++;
      byDirections[n] = (byDirections[n] ?? 0) + 1;
    }
    this.summary = { surfaces, byDirections: Array.from(byDirections, (n) => n ?? 0) };
  }

  /** Directions the surface at `p` has been seen from up close, or NOT_COUNTED. */
  directions(p: Vec3): number {
    if (!this.zones.allowed(p)) return NOT_COUNTED;
    const s = this.map.cellSize;
    let n = popcount(this.map.viewMask(p));
    // The space map samples fewer pixels than the cloud, so a point can sit just inside a cell no ray ended in.
    if (n === 0) {
      for (const [dx, dy, dz] of [[s, 0, 0], [-s, 0, 0], [0, s, 0], [0, -s, 0], [0, 0, s], [0, 0, -s]] as const) {
        n = Math.max(n, popcount(this.map.viewMask({ x: p.x + dx, y: p.y + dy, z: p.z + dz })));
      }
    }
    return n > WEAK || (this.nearReachable(p) && this.inSight(p)) ? n : NOT_COUNTED;
  }

  /** Whether a camera could be planned within viewDistance of the cell at `p` with nothing in between. */
  private inSight(p: Vec3): boolean {
    const s = this.map.cellSize;
    const cells = this.map.cells;
    const cx = cellOf(p.x, s), cy = cellOf(p.y, s), cz = cellOf(p.z, s);
    const known = this.sight.get(cx, cy, cz);
    if (known) return known === 1;
    const step = s * 0.75;
    let found = false;
    for (const d of SIGHT_LINES) {
      let unknownStart = -1;
      for (let t = step; t < this.settings.viewDistance && !found; t += step) {
        const q = { x: (cx + 0.5) * s + d.x * t, y: (cy + 0.5) * s + d.y * t, z: (cz + 0.5) * s + d.z * t };
        const ix = cellOf(q.x, s), iy = cellOf(q.y, s), iz = cellOf(q.z, s);
        if (ix === cx && iy === cy && iz === cz) continue;
        const flags = cells.get(ix, iy, iz);
        if (flags & OCCUPIED || this.zones.blocked(q)) break;
        if (flags & FREE) found = this.reached.has(ix, iy, iz) && this.cameraFits(ix, iy, iz);
        else if (unknownStart < 0) unknownStart = t;
        else if (t - unknownStart > UNKNOWN_RUN) break;
      }
      if (found) break;
    }
    this.sight.set(cx, cy, cz, found ? 1 : 2, true);
    return found;
  }

  private cameraFits(ix: number, iy: number, iz: number): boolean {
    let known = this.fits.get(ix, iy, iz);
    if (!known) {
      const s = this.map.cellSize;
      known = hasClearance(this.map, { x: (ix + 0.5) * s, y: (iy + 0.5) * s, z: (iz + 0.5) * s }, this.settings.clearance) ? 1 : 2;
      this.fits.set(ix, iy, iz, known, true);
    }
    return known === 1;
  }

  /** Whether a camera could be planned within viewDistance of `p`, to the nearest block or so. */
  private nearReachable(p: Vec3): boolean {
    const x = cellOf(p.x, BLOCK), y = cellOf(p.y, BLOCK), z = cellOf(p.z, BLOCK);
    const known = this.near.get(x, y, z);
    if (known) return known === 1;
    const reach = this.settings.viewDistance / BLOCK;
    const r = Math.ceil(reach);
    let found = false;
    for (let dx = -r; dx <= r && !found; dx++) {
      for (let dy = -r; dy <= r && !found; dy++) {
        for (let dz = -r; dz <= r && !found; dz++) {
          found = Math.hypot(dx, dy, dz) <= reach && this.reachable.get(x + dx, y + dy, z + dz) !== 0;
        }
      }
    }
    this.near.set(x, y, z, found ? 1 : 2, true);
    return found;
  }
}

/** The surface cells within `radius` of a spot, and from how many directions they were seen on average. */
export function coverageAround(map: SpaceMap, center: Vec3, radius: number): { surfaces: number; directions: number } {
  const s = map.cellSize;
  const r = Math.ceil(radius / s);
  const cx = cellOf(center.x, s), cy = cellOf(center.y, s), cz = cellOf(center.z, s);
  let surfaces = 0;
  let total = 0;
  for (let ix = cx - r; ix <= cx + r; ix++) {
    for (let iy = cy - r; iy <= cy + r; iy++) {
      for (let iz = cz - r; iz <= cz + r; iz++) {
        if (!(map.cells.get(ix, iy, iz) & OCCUPIED)) continue;
        const p = { x: (ix + 0.5) * s, y: (iy + 0.5) * s, z: (iz + 0.5) * s };
        if (Math.hypot(p.x - center.x, p.y - center.y, p.z - center.z) > radius) continue;
        surfaces++;
        total += popcount(map.viewMask(p));
      }
    }
  }
  return { surfaces, directions: surfaces ? total / surfaces : 0 };
}
