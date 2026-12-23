// Keeps the cameras of orbit.ts out of walls and floors: what is around the subject is
// mapped from a few photos, and cameras only go where those showed there is nothing.
import type { UserCameraPose } from "../capture-path-with-usercamera-pose";
import type { Vec3 } from "../extract-frames-to-colmap";
import type { Subject } from "./subject";
import { GROUND_CELL_METERS } from "./subject";
import { inView } from "./view";
import { cellKey, cellOf, DEG, unityForward } from "../world-scan/src/geometry";

const CELL_METERS = 0.1;
const MIN_POINTS_PER_CELL = 3;
/** Surfaces this close to where someone is are taken to be them: they move a little. */
const PEOPLE_MARGIN_METERS = 0.2;
/** Cameras stay this far from walls, and this far from people. */
const WALL_CLEARANCE_METERS = 0.2;
const PEOPLE_CLEARANCE_METERS = 0.3;
/**
 * Cameras stay this far above floors. Less is not enough even where the height of the floor is
 * exact: from 9 cm above one, VRChat left all of it out of half the photos. From 18 cm, of none.
 */
export const FLOOR_CLEARANCE_METERS = 0.2;
/** The floor people stand on is looked for this far above and below their feet. */
const FLOOR_REACH_METERS = 0.3;
const FLOOR_BIN_METERS = 0.02;
const MIN_RADIUS_METERS = 0.5;
const STEP_METERS = 0.1;
/** Moving a camera up or down by the subject's height is as bad as this much of its distance. */
const HEIGHT_COST = 0.5;

/** A camera around the subject: how far from its middle, and how far above its feet. */
export type Spot = { radius: number; up: number };

/** What a photo shows: the surfaces in it, and points far off in directions with none (sky). */
export type View = { from: Vec3; surfaces: readonly Vec3[]; sky: readonly Vec3[] };

/** Every this many surfaces, what is in front of one is marked as empty. */
const EMPTY_STRIDE = 7;

export class Walls {
  private readonly nx: number;
  private readonly ny: number;
  private readonly origin: Vec3;
  private readonly points: Uint8Array;
  private readonly empty: Uint8Array;
  /** The highest surface in each cell. */
  private readonly tops: Float32Array;
  private readonly floorBins = new Map<number, number>();
  private floor: number;
  private readonly near: (p: { x: number; z: number }, meters: number) => boolean;

  /** Maps as far as `reach` from the subject's middle, and as high above its feet as `height`. */
  constructor(private readonly subject: Subject, reach: number, height: number) {
    const { people, x, z, halfWidth, bottom } = subject;
    this.floor = bottom;
    this.origin = { x: x - reach - 0.5, y: bottom - 1, z: z - reach - 0.5 };
    this.nx = Math.ceil((2 * reach + 1) / CELL_METERS);
    this.ny = Math.ceil((height + 1.5) / CELL_METERS);
    const cells = this.nx * this.ny * this.nx;
    this.points = new Uint8Array(cells);
    this.empty = new Uint8Array(cells);
    this.tops = new Float32Array(cells).fill(-Infinity);
    this.near = (p, meters) => {
      if (!people) return Math.hypot(p.x - x, p.z - z) < halfWidth + meters;
      const cellReach = Math.ceil(meters / GROUND_CELL_METERS);
      const ix = cellOf(p.x, GROUND_CELL_METERS);
      const iz = cellOf(p.z, GROUND_CELL_METERS);
      for (let dx = -cellReach; dx <= cellReach; dx++) {
        for (let dz = -cellReach; dz <= cellReach; dz++) {
          if (Math.hypot(dx, dz) <= cellReach && people.has(cellKey(ix + dx, 0, iz + dz))) return true;
        }
      }
      return false;
    };
  }

  /** The cell `p` is in, or -1 outside of the map. */
  private cell(x: number, y: number, z: number): number {
    const ix = Math.floor((x - this.origin.x) / CELL_METERS);
    const iy = Math.floor((y - this.origin.y) / CELL_METERS);
    const iz = Math.floor((z - this.origin.z) / CELL_METERS);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= this.nx || iy >= this.ny || iz >= this.nx) return -1;
    return (ix * this.ny + iy) * this.nx + iz;
  }

  /** Adds what a photo shows: its surfaces, other than the subject's own, and the space in front. */
  add({ from, surfaces, sky }: View): void {
    const { bottom, top } = this.subject;
    for (const p of surfaces) {
      const cell = this.cell(p.x, p.y, p.z);
      if (cell < 0) continue;
      if (p.y > bottom + FLOOR_CLEARANCE_METERS / 2 && p.y < top + PEOPLE_MARGIN_METERS && this.near(p, PEOPLE_MARGIN_METERS)) continue;
      if (this.points[cell]! < 255) this.points[cell]!++;
      if (p.y > this.tops[cell]!) this.tops[cell] = p.y;
      if (Math.abs(p.y - bottom) < FLOOR_REACH_METERS) {
        const bin = Math.round(p.y / FLOOR_BIN_METERS);
        this.floorBins.set(bin, (this.floorBins.get(bin) ?? 0) + 1);
      }
    }
    let most = 0;
    for (const [bin, count] of this.floorBins) if (count > most) [most, this.floor] = [count, bin * FLOOR_BIN_METERS];
    for (let i = 0; i < surfaces.length; i += EMPTY_STRIDE) this.clearUpTo(from, surfaces[i]!);
    for (let i = 0; i < sky.length; i += EMPTY_STRIDE) this.clearUpTo(from, sky[i]!);
  }

  private clearUpTo(from: Vec3, to: Vec3): void {
    const length = Math.hypot(to.x - from.x, to.y - from.y, to.z - from.z);
    const step = CELL_METERS / 2;
    const [dx, dy, dz] = [((to.x - from.x) / length) * step, ((to.y - from.y) / length) * step, ((to.z - from.z) / length) * step];
    // Not the last bit, which is in the surface's own cell. The map is at most this wide.
    const steps = Math.min((length - CELL_METERS) / step, (2 * Math.hypot(this.nx, this.ny, this.nx) * CELL_METERS) / step);
    for (let i = 0; i < steps; i++) {
      const cell = this.cell(from.x + dx * i, from.y + dy * i, from.z + dz * i);
      if (cell >= 0) this.empty[cell] = 1;
    }
  }

  private solid(x: number, y: number, z: number): boolean {
    const cell = this.cell(x, y, z);
    return cell >= 0 && this.points[cell]! >= MIN_POINTS_PER_CELL;
  }

  /** Whether the photos so far show what is at `p`, be it nothing or a wall. */
  knows(p: Vec3): boolean {
    const cell = this.cell(p.x, p.y, p.z);
    return cell >= 0 && (this.empty[cell] === 1 || this.points[cell]! >= MIN_POINTS_PER_CELL);
  }

  /**
   * Whether `p` is in or right next to someone who is not in the capture. Not left to the photos
   * looking for walls: those can have people missing, who then look like empty space.
   */
  private nearBystander(p: Vec3): boolean {
    const { bystanders } = this.subject;
    if (!bystanders?.size) return false;
    const reach = Math.ceil(PEOPLE_CLEARANCE_METERS / GROUND_CELL_METERS);
    const ix = cellOf(p.x, GROUND_CELL_METERS);
    const iz = cellOf(p.z, GROUND_CELL_METERS);
    for (let dx = -reach; dx <= reach; dx++) {
      for (let dz = -reach; dz <= reach; dz++) {
        if (Math.hypot(dx, dz) <= reach && p.y < (bystanders.get(cellKey(ix + dx, 0, iz + dz)) ?? -Infinity) + PEOPLE_CLEARANCE_METERS) return true;
      }
    }
    return false;
  }

  /** Whether a camera fits at `p`: in space a photo showed to be empty, and not too near anything. */
  fits(p: Vec3): boolean {
    const cell = this.cell(p.x, p.y, p.z);
    if (cell < 0 || this.empty[cell] !== 1) return false;
    if (p.y < this.floor + FLOOR_CLEARANCE_METERS - FLOOR_BIN_METERS || this.nearBystander(p)) return false;
    const reach = Math.ceil(WALL_CLEARANCE_METERS / CELL_METERS);
    for (let dx = -reach; dx <= reach; dx++) {
      for (let dy = -reach; dy <= reach; dy++) {
        for (let dz = -reach; dz <= reach; dz++) {
          if (Math.hypot(dx, dy, dz) > reach) continue;
          const [x, y, z] = [p.x + dx * CELL_METERS, p.y + dy * CELL_METERS, p.z + dz * CELL_METERS];
          if (!this.solid(x, y, z)) continue;
          // The height of what is below is known better than to a cell.
          if (dy < 0 && this.tops[this.cell(x, y, z)]! <= p.y - FLOOR_CLEARANCE_METERS + FLOOR_BIN_METERS) continue;
          return false;
        }
      }
    }
    return true;
  }

  /** Whether `to` can be seen from `from`, as far as is known. The subject is in the way too. */
  sees(from: Vec3, to: Vec3): boolean {
    const { bottom, top } = this.subject;
    const length = Math.hypot(to.x - from.x, to.y - from.y, to.z - from.z);
    const steps = Math.ceil(length / CELL_METERS);
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const p = { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t, z: from.z + (to.z - from.z) * t };
      if (this.solid(p.x, p.y, p.z) || (p.y > bottom && p.y < top && this.near(p, 0))) return false;
    }
    return true;
  }

  /** Whether a camera fits there, with nothing between it and the subject's middle at the height aimed at. */
  private clear(yaw: number, { radius, up }: Spot, aimUp: number): boolean {
    const { x, z, bottom } = this.subject;
    const forward = unityForward(0, yaw);
    if (!this.fits({ x: x - forward.x * radius, y: bottom + up, z: z - forward.z * radius })) return false;
    const steps = Math.ceil((radius + Math.abs(up - aimUp)) / (CELL_METERS / 3));
    for (let i = 0; i <= steps; i++) {
      const r = (i / steps) * radius;
      if (this.solid(x - forward.x * r, bottom + aimUp + (up - aimUp) * (i / steps), z - forward.z * r)) return false;
    }
    return true;
  }

  /**
   * Where to put the camera that looks in the direction `yaw` at `aimUp`: at `wanted` if it is
   * clear, or else the nearest to that closer by and towards the height aimed at. Null when there
   * is no room on that side.
   */
  place(yaw: number, wanted: Spot, aimUp: number): Spot | null {
    if (this.clear(yaw, wanted, aimUp)) return wanted;
    const { x, z, bottom, top } = this.subject;
    const forward = unityForward(0, yaw);
    const rise = aimUp - wanted.up;
    const heights = Math.ceil(Math.abs(rise) / STEP_METERS);
    let best: Spot | null = null;
    let bestCost = Infinity;
    for (let h = 0; h <= heights; h++) {
      const up = wanted.up + (heights === 0 ? 0 : (rise * h) / heights);
      for (let radius = wanted.radius; radius >= MIN_RADIUS_METERS; radius -= STEP_METERS) {
        const cost = (wanted.radius - radius) / wanted.radius + (HEIGHT_COST * Math.abs(up - wanted.up)) / (top - bottom);
        if (cost >= bestCost) break;
        if (this.near({ x: x - forward.x * radius, z: z - forward.z * radius }, PEOPLE_CLEARANCE_METERS)) continue;
        if (this.clear(yaw, { radius, up }, aimUp)) [best, bestCost] = [{ radius, up }, cost];
      }
    }
    return best;
  }
}

/** Photos looking around: at most this many, stopping earlier once few cameras would be added. */
const SURVEY_PHOTOS = 14;
const MIN_SEEN_PER_PHOTO = 2;
const MAX_SURVEY_FAILURES = 4;
const SURVEY_SIDES = 16;
const SURVEY_HEIGHTS = [0.5, 0.95, 1.4]; // of the subject's
const SURVEY_DISTANCES = [0, 0.33, 0.67, 1]; // from next to the subject to as far as the cameras go
function lookingAt(from: Vec3, to: Vec3): UserCameraPose {
  const [x, z] = [to.x - from.x, to.z - from.z];
  return [from.x, from.y, from.z, Math.atan2(from.y - to.y, Math.hypot(x, z)) / DEG, (Math.atan2(x, z) / DEG + 360) % 360, 0];
}

/**
 * Looks around for where cameras can go, to find out about all the `wanted` places. The first
 * photo is from `start`, where the user holds the camera. Each one after it is from a place seen
 * to be empty by then, and is the one that shows the most wanted places not seen before. `player`
 * (the middle of their avatar) has to be in all of them: the HUD is not drawn without it.
 */
export async function survey(
  walls: Walls,
  subject: Subject,
  start: UserCameraPose,
  wanted: readonly Vec3[],
  player: Vec3 | null,
  look: (pose: UserCameraPose) => Promise<View | null>,
): Promise<{ photos: number; failed: number; unseen: number }> {
  const { x, z, bottom, top, halfWidth } = subject;
  const middle = { x, y: (bottom + top) / 2, z };
  const furthest = Math.max(...wanted.map((p) => Math.hypot(p.x - x, p.z - z)));
  const closest = Math.min(furthest, halfWidth + PEOPLE_CLEARANCE_METERS);
  const candidates = Array.from({ length: SURVEY_SIDES }, (_, i) => unityForward(0, (i * 360) / SURVEY_SIDES)).flatMap((side) =>
    SURVEY_DISTANCES.flatMap((d) =>
      SURVEY_HEIGHTS.flatMap((height) => {
        const radius = closest + (furthest - closest) * d;
        const from = { x: x + side.x * radius, y: bottom + height * (top - bottom), z: z + side.z * radius };
        const aims = player ? [middle, player, { x: (x + player.x) / 2, y: (middle.y + player.y) / 2, z: (z + player.z) / 2 }] : [middle];
        return aims.map((aim) => lookingAt(from, aim));
      }),
    ),
  ).filter((pose) => !player || inView(pose, player));

  let photos = 0;
  let failed = 0;
  let next: UserCameraPose | undefined = start;
  while (next && photos + failed < SURVEY_PHOTOS && failed < MAX_SURVEY_FAILURES) {
    const view = await look(next);
    if (view) {
      walls.add(view);
      photos++;
    } else {
      failed++;
    }
    const tried: UserCameraPose = next;
    candidates.splice(0, candidates.length, ...candidates.filter((pose) => pose !== tried));
    const unseen = wanted.filter((p) => !walls.knows(p));
    let most = MIN_SEEN_PER_PHOTO - 1;
    next = undefined;
    for (const pose of candidates) {
      const from = { x: pose[0], y: pose[1], z: pose[2] };
      const visible = unseen.filter((p) => inView(pose, p));
      if (visible.length <= most || !walls.fits(from)) continue;
      const seen = visible.filter((p) => walls.sees(from, p)).length;
      if (seen > most) [most, next] = [seen, pose];
    }
  }
  return { photos, failed, unseen: wanted.filter((p) => !walls.knows(p)).length };
}
