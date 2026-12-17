// Shots of the world taken after the people (or anything else that moves) in it left:
// finds the pixels that look through where they were, so training can ignore those.
//
// A "subject" zone is a keep-out box around them plus the last shot they are in. The shots up
// to that one say which cells of the box had a surface, the later ones which still do (floor,
// furniture). The difference is the subject: its real shape rather than the whole box, so later
// shots still train the world right around it.
//
// With subjectMoved it is the other way around: someone who was in a different place in every
// shot can't be trained, so the shots they are in get the pixels that show them ignored.
import { eulerMatrix, type Zone } from "./explore.ts";
import { rotate, type Vec3 } from "./geometry.ts";
import type { CaptureView } from "./pointcloud.ts";

export type SubjectZone = Zone & { subjectUntil: number };
export const isSubjectZone = (z: Zone): z is SubjectZone => z.mode === "exclude" && z.subjectUntil !== undefined;

export const SUBJECT_CELL_METERS = 0.04;
/** Depth pixels read per shot to find the subject: every Nth, both ways. */
const SCAN_STRIDE = 2;
/** Fewer hits than this in a cell are depth noise along silhouettes. */
const MIN_HITS = 2;
/** Cells the subject is grown by: for gaps between samples, and soft or antialiased edges. */
const GROW_CELLS = 1;
/** Pixels around someone who moved that are ignored with them: soft edges, and unreadable depth there. */
const EDGE_PIXELS = 4;
/** A shot's mask is worked out for blocks of this many pixels. */
const BLOCK = 2;

/**
 * Levels of LichtFeld Studio's and Spirula Studio's segment_and_ignore mask mode (the same in
 * both: keep is 251 and up, segment 128 to 250). Without sky masks only the first and last are
 * used, which plain ignore mode reads the same way.
 */
export const MASK_IGNORE = 0; // no loss at all
export const MASK_SEGMENT = 128; // trained to be empty: the sky
export const MASK_KEEP = 255;

/** One shot's mask: `ignored` pixels, then `sky` (a skyMask(), when those are on), then the rest. */
export function combineMask(sky: Uint8Array | null, ignored: Uint8Array): Uint8Array {
  return ignored.map((on, i) => (on ? MASK_IGNORE : sky?.[i] === 0 ? MASK_SEGMENT : MASK_KEEP));
}

const WORLD = 1;
const SUBJECT = 2;

type Depth = { width: number; height: number; depth: Float32Array };

/** Rays of a capture in a box's own axes, with the box's lowest corner at 0. */
function raysIn(box: { m: number[]; center: Vec3; half: Vec3 }, view: CaptureView): { origin: [number, number, number]; toLocal: (x: number, y: number, out: Float64Array) => void } {
  const { m, center: c, half } = box;
  const local = (v: Vec3): [number, number, number] => [
    m[0]! * v.x + m[3]! * v.y + m[6]! * v.z,
    m[1]! * v.x + m[4]! * v.y + m[7]! * v.z,
    m[2]! * v.x + m[5]! * v.y + m[8]! * v.z,
  ];
  const { photoPos: p, photoRot: q, k } = view;
  const o = local({ x: p.x - c.x, y: p.y - c.y, z: p.z - c.z });
  const right = local(rotate(q, { x: 1, y: 0, z: 0 }));
  const down = local(rotate(q, { x: 0, y: -1, z: 0 }));
  const forward = local(rotate(q, { x: 0, y: 0, z: 1 }));
  return {
    origin: [o[0] + half.x, o[1] + half.y, o[2] + half.z],
    // Per metre of z-depth, so a pixel's surface is at origin + direction * depth.
    toLocal: (x, y, out) => {
      const u = (x + 0.5 - k.cx) / k.fx;
      const v = (y + 0.5 - k.cy) / k.fy;
      for (let a = 0; a < 3; a++) out[a] = forward[a]! + right[a]! * u + down[a]! * v;
    },
  };
}

/** Where a ray is inside the box, as z-depths; false when it misses it. */
function clip(origin: readonly number[], dir: Float64Array, size: readonly number[], out: Float64Array): boolean {
  let near = 0;
  let far = Infinity;
  for (let a = 0; a < 3; a++) {
    const d = dir[a]!;
    const o = origin[a]!;
    if (Math.abs(d) < 1e-12) {
      if (o < 0 || o >= size[a]!) return false;
      continue;
    }
    const t0 = -o / d;
    const t1 = (size[a]! - o) / d;
    near = Math.max(near, Math.min(t0, t1));
    far = Math.min(far, Math.max(t0, t1));
  }
  out[0] = near;
  out[1] = far;
  return near < far;
}

/** The cells a subject took up inside its zone. */
export class SubjectVolume {
  private readonly box: { m: number[]; center: Vec3; half: Vec3 };
  private readonly size: [number, number, number];
  private readonly n: [number, number, number];
  private readonly before: Uint8Array;
  private readonly after: Uint8Array;
  private cells: Uint8Array | null = null;

  constructor(readonly zone: SubjectZone, readonly cell = SUBJECT_CELL_METERS) {
    const { x, y, z } = zone.size;
    this.box = { m: eulerMatrix(zone.rotation), center: zone.center, half: { x: x / 2, y: y / 2, z: z / 2 } };
    this.size = [x, y, z];
    this.n = [Math.ceil(x / cell) || 1, Math.ceil(y / cell) || 1, Math.ceil(z / cell) || 1];
    const total = this.n[0] * this.n[1] * this.n[2];
    if (total > 200_000_000) throw new Error(`The box is too large to mask (${x.toFixed(1)} x ${y.toFixed(1)} x ${z.toFixed(1)} m)`);
    this.before = new Uint8Array(total);
    this.after = new Uint8Array(total);
  }

  /**
   * Adds the surfaces a shot sees in the box: with the subject there, or of the world without it.
   * Those of people who moved (`skip`, per pixel) are no part of a subject that stayed.
   */
  add({ width, height, depth }: Depth, view: CaptureView, id: number, skip?: Uint8Array): void {
    const hits = id <= this.zone.subjectUntil ? this.before : this.after;
    const { origin, toLocal } = raysIn(this.box, view);
    const { size, cell, n } = this;
    const dir = new Float64Array(3);
    for (let y = 0; y < height; y += SCAN_STRIDE) {
      for (let x = 0; x < width; x += SCAN_STRIDE) {
        const d = depth[y * width + x]!;
        if (!(d > 0) || d === Infinity || skip?.[y * width + x]) continue;
        toLocal(x, y, dir);
        const px = origin[0] + dir[0]! * d;
        const py = origin[1] + dir[1]! * d;
        const pz = origin[2] + dir[2]! * d;
        if (!(px >= 0 && px < size[0] && py >= 0 && py < size[1] && pz >= 0 && pz < size[2])) continue;
        const i = (Math.floor(py / cell) * n[2] + Math.floor(pz / cell)) * n[0] + Math.floor(px / cell);
        if (hits[i]! < 255) hits[i]!++;
      }
    }
    this.cells = null;
  }

  /** Grows the cells that are `value` in `from` by one cell each way. */
  private grown(from: Uint8Array, value: number): Uint8Array<ArrayBuffer> {
    const [nx, ny, nz] = this.n;
    const out = new Uint8Array(from);
    for (let y = 0, i = 0; y < ny; y++) {
      for (let z = 0; z < nz; z++) {
        for (let x = 0; x < nx; x++, i++) {
          if (from[i] !== value) continue;
          for (let dy = y ? -1 : 0; dy <= (y < ny - 1 ? 1 : 0); dy++) {
            for (let dz = z ? -1 : 0; dz <= (z < nz - 1 ? 1 : 0); dz++) {
              for (let dx = x ? -1 : 0; dx <= (x < nx - 1 ? 1 : 0); dx++) out[i + (dy * nz + dz) * nx + dx] = value;
            }
          }
        }
      }
    }
    return out;
  }

  private build(): Uint8Array {
    if (this.cells) return this.cells;
    // A surface can fall in the next cell over from one shot to another, so the world is grown too.
    const world = this.grown(this.after.map((hits) => (hits >= MIN_HITS ? WORLD : 0)), WORLD);
    let cells: Uint8Array = this.before.map((hits, i) => (hits >= MIN_HITS && world[i] !== WORLD ? SUBJECT : 0));
    for (let i = 0; i < GROW_CELLS; i++) cells = this.grown(cells, SUBJECT);
    return (this.cells = cells);
  }

  /** How many cells the subject takes up. */
  count(): number {
    return this.build().reduce((sum, v) => sum + (v === SUBJECT ? 1 : 0), 0);
  }

  /** Sets `out` to 1 for the pixels whose surface is in the box and, unless `any`, the subject's. */
  markSurfaces({ width, height, depth }: Depth, view: CaptureView, out: Uint8Array, any = false): number {
    const cells = any ? null : this.build();
    const { origin, toLocal } = raysIn(this.box, view);
    const { size, cell, n } = this;
    const dir = new Float64Array(3);
    let marked = 0;
    for (let y = 0, i = 0; y < height; y++) {
      for (let x = 0; x < width; x++, i++) {
        const d = depth[i]!;
        if (!(d > 0) || d === Infinity || out[i]) continue;
        toLocal(x, y, dir);
        const px = origin[0] + dir[0]! * d;
        const py = origin[1] + dir[1]! * d;
        const pz = origin[2] + dir[2]! * d;
        if (!(px >= 0 && px < size[0] && py >= 0 && py < size[1] && pz >= 0 && pz < size[2])) continue;
        if (cells && cells[(Math.floor(py / cell) * n[2] + Math.floor(pz / cell)) * n[0] + Math.floor(px / cell)] !== SUBJECT) continue;
        out[i] = 1;
        marked++;
      }
    }
    return marked;
  }

  /**
   * Sets `out` to 1 for the pixels of a later shot that look through the subject before they
   * reach a surface. Unreadable depth counts as no surface. Returns how many were set.
   */
  mark({ width, height, depth }: Depth, view: CaptureView, out: Uint8Array): number {
    const cells = this.build();
    const { origin, toLocal } = raysIn(this.box, view);
    const { size, cell, n } = this;
    const dir = new Float64Array(3);
    const range = new Float64Array(2);
    let marked = 0;
    for (let by = 0; by < height; by += BLOCK) {
      for (let bx = 0; bx < width; bx += BLOCK) {
        toLocal(bx + (BLOCK - 1) / 2, by + (BLOCK - 1) / 2, dir);
        if (!clip(origin, dir, size, range)) continue;
        const endX = Math.min(width, bx + BLOCK);
        const endY = Math.min(height, by + BLOCK);
        let surface = 0;
        for (let y = by; y < endY; y++) {
          for (let x = bx; x < endX; x++) {
            const d = depth[y * width + x]!;
            surface = Math.max(surface, d > 0 ? d : Infinity); // NaN too
          }
        }
        const end = Math.min(range[1]!, surface);
        const step = (cell * 0.7) / Math.hypot(dir[0]!, dir[1]!, dir[2]!);
        for (let t = range[0]! + step / 2; t < end; t += step) {
          const ix = Math.floor((origin[0] + dir[0]! * t) / cell);
          const iy = Math.floor((origin[1] + dir[1]! * t) / cell);
          const iz = Math.floor((origin[2] + dir[2]! * t) / cell);
          if (ix < 0 || iy < 0 || iz < 0 || ix >= n[0] || iy >= n[1] || iz >= n[2]) continue;
          if (cells[(iy * n[2] + iz) * n[0] + ix] !== SUBJECT) continue;
          for (let y = by; y < endY; y++) {
            for (let x = bx; x < endX; x++) {
              if (!out[y * width + x]) marked++;
              out[y * width + x] = 1;
            }
          }
          break;
        }
      }
    }
    return marked;
  }
}

/** Grows the pixels set in `mask` by EDGE_PIXELS each way. */
export function growEdges(mask: Uint8Array, width: number, height: number): Uint8Array {
  const pass = (from: Uint8Array, lines: number, length: number, line: number, step: number): Uint8Array => {
    const out = new Uint8Array(from.length);
    for (let l = 0; l < lines; l++) {
      let last = -Infinity; // the last set pixel before this one
      for (let i = 0; i < length; i++) {
        if (from[l * line + i * step]) last = i;
        if (i - last <= EDGE_PIXELS) out[l * line + i * step] = 1;
      }
      last = Infinity;
      for (let i = length - 1; i >= 0; i--) {
        if (from[l * line + i * step]) last = i;
        if (last - i <= EDGE_PIXELS) out[l * line + i * step] = 1;
      }
    }
    return out;
  };
  return pass(pass(mask, height, width, width, 1), width, height, 1, width);
}

/** The pixels of shot `id` to ignore, for all the boxes. */
export function ignoredPixels(volumes: readonly SubjectVolume[], frame: Depth, view: CaptureView, id: number): { ignored: Uint8Array; count: number } {
  let ignored: Uint8Array = new Uint8Array(frame.depth.length);
  let people = 0;
  for (const v of volumes) if (v.zone.subjectMoved && id <= v.zone.subjectUntil) people += v.markSurfaces(frame, view, ignored);
  if (people) ignored = growEdges(ignored, frame.width, frame.height);
  for (const v of volumes) if (!v.zone.subjectMoved && id > v.zone.subjectUntil) v.mark(frame, view, ignored);
  return { ignored, count: ignored.reduce((n, on) => n + on, 0) };
}

/** Adds a shot to all the boxes. */
export function addShot(volumes: readonly SubjectVolume[], frame: Depth, view: CaptureView, id: number): void {
  const moved = volumes.filter((v) => v.zone.subjectMoved && id <= v.zone.subjectUntil);
  const skip = moved.length ? new Uint8Array(frame.depth.length) : undefined;
  for (const v of moved) v.markSurfaces(frame, view, skip!, true);
  for (const v of volumes) v.add(frame, view, id, v.zone.subjectMoved ? undefined : skip);
}
