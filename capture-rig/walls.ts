// Keeps the cameras of orbit.ts out of walls and floors: what is around the subject is
// mapped from a few photos, and every camera is put where nothing is between it and them.
import type { Vec3 } from "../extract-frames-to-colmap";
import type { Subject } from "./subject";
import { GROUND_CELL_METERS } from "./subject";
import { cellKey, cellOf, unityForward } from "../world-scan/src/geometry";

const CELL_METERS = 0.1;
const MIN_POINTS_PER_CELL = 3;
/** Surfaces this close to where someone is are taken to be them: they move a little. */
const PEOPLE_MARGIN_METERS = 0.2;
/** Cameras stay this far from walls, and this far from people. */
const WALL_CLEARANCE_METERS = 0.2;
const PEOPLE_CLEARANCE_METERS = 0.3;
const FLOOR_CLEARANCE_METERS = 0.05;
const MIN_RADIUS_METERS = 0.5;
const STEP_METERS = 0.1;
/** Moving a camera up or down by the subject's height is as bad as this much of its distance. */
const HEIGHT_COST = 0.5;

/** A camera around the subject: how far from its middle, and how far above its feet. */
export type Spot = { radius: number; up: number };

export class Walls {
  private readonly points = new Map<number, number>();
  private readonly near: (p: Vec3 | { x: number; z: number }, meters: number) => boolean;

  constructor(private readonly subject: Subject) {
    const { people, x, z, halfWidth } = subject;
    this.near = (p, meters) => {
      if (!people) return Math.hypot(p.x - x, p.z - z) < halfWidth + meters;
      const reach = Math.ceil(meters / GROUND_CELL_METERS);
      const ix = cellOf(p.x, GROUND_CELL_METERS);
      const iz = cellOf(p.z, GROUND_CELL_METERS);
      for (let dx = -reach; dx <= reach; dx++) {
        for (let dz = -reach; dz <= reach; dz++) {
          if (Math.hypot(dx, dz) <= reach && people.has(cellKey(ix + dx, 0, iz + dz))) return true;
        }
      }
      return false;
    };
  }

  /** Adds the surfaces in a photo, other than the subject's own. */
  add(surfaces: readonly Vec3[]): void {
    const { bottom, top } = this.subject;
    for (const p of surfaces) {
      if (p.y > bottom && p.y < top + PEOPLE_MARGIN_METERS && this.near(p, PEOPLE_MARGIN_METERS)) continue;
      const key = cellKey(cellOf(p.x, CELL_METERS), cellOf(p.y, CELL_METERS), cellOf(p.z, CELL_METERS));
      this.points.set(key, (this.points.get(key) ?? 0) + 1);
    }
  }

  private solid(x: number, y: number, z: number): boolean {
    const key = cellKey(cellOf(x, CELL_METERS), cellOf(y, CELL_METERS), cellOf(z, CELL_METERS));
    return (this.points.get(key) ?? 0) >= MIN_POINTS_PER_CELL;
  }

  /** Whether nothing is between the subject's middle, at the height aimed at, and a camera. */
  private clear(yaw: number, { radius, up }: Spot, aimUp: number): boolean {
    const { x, z, bottom } = this.subject;
    const forward = unityForward(0, yaw);
    const length = radius + WALL_CLEARANCE_METERS;
    const steps = Math.ceil((length + Math.abs(up - aimUp)) / (CELL_METERS / 3));
    for (let i = 0; i <= steps; i++) {
      const r = (i / steps) * length;
      const y = bottom + aimUp + (up - aimUp) * Math.min(1, r / radius);
      if (this.solid(x - forward.x * r, y, z - forward.z * r)) return false;
    }
    const at = { x: x - forward.x * radius, z: z - forward.z * radius };
    if (this.solid(at.x, bottom + up - FLOOR_CLEARANCE_METERS, at.z)) return false;
    for (let angle = 0; angle < 2 * Math.PI; angle += Math.PI / 4) {
      if (this.solid(at.x + Math.cos(angle) * WALL_CLEARANCE_METERS, bottom + up, at.z + Math.sin(angle) * WALL_CLEARANCE_METERS)) return false;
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
