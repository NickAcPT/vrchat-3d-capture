// Fills the depth / normal pixels that Lidar Mode frames lose to colour levels
// the camera's post-processing squashes together, writing repaired copies next
// to the originals (which are left untouched):
//
//   depth_m/  -> depth_m_filled/     depths/ -> depths_filled/     normals/ -> normals_filled/
//
//   bun src/fill-depth.ts <slug> [--root <dir>] [--max-gap 96] [--passes 1] [--only 12,13] [--limit 20]
//
// Why the gaps look like stripes: depth is a 15-bit code written as three 32-level
// colour digits (Gray coded). The brightest levels (28-31 by default) of every
// channel come out of the post-processing too close together to tell apart, so
// any pixel whose code has such a digit is dropped. On a smooth surface the code
// climbs steadily, so the dropped codes form bands along lines of equal depth.
//
// How a gap is filled: along four directions (horizontal, vertical, both
// diagonals), each run of unreadable pixels is bridged between the readable
// pixels at its two ends. Inverse depth is affine across a plane in the image,
// so it is interpolated linearly. A run is only bridged when the codes between
// its two ends are (almost) all unreadable ones -- i.e. the run really is a
// dropped band, not a jump to another surface. The estimate is then snapped to
// the nearest unreadable code, since the true value must be one of those.

import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { scansRoot } from "./args.ts";
import { linearDepth16, readDepthMeters, withinCutoff } from "./outputs.ts";
import { LIDAR_DEPTH_MAX_METERS, LIDAR_DEPTH_MIN_METERS, writeNpyFloat32 } from "../../extract-frames-to-colmap.ts";

const CODES = 32768;
const CODE_SPAN = 32766;
const LOG_RANGE = Math.log(LIDAR_DEPTH_MAX_METERS / LIDAR_DEPTH_MIN_METERS);

export function codeOfMeters(m: number): number {
  return Math.min(CODES - 1, Math.max(1, Math.round((Math.log(m / LIDAR_DEPTH_MIN_METERS) / LOG_RANGE) * CODE_SPAN) + 1));
}

export function metersOfCode(code: number): number {
  return LIDAR_DEPTH_MIN_METERS * Math.exp(((code - 1) / CODE_SPAN) * LOG_RANGE);
}

/** (r, g, b) colour levels of a 15-bit code (inverse of the extractor's lidarLevelsToCode). */
export function levelsOfCode(code: number): [number, number, number] {
  const d2 = code >> 10, d1 = (code >> 5) & 31, d0 = code & 31;
  return [d2, d2 & 1 ? 31 - d1 : d1, (code >> 5) & 1 ? 31 - d0 : d0];
}

/** Which codes can't be decoded: any digit at one of `badLevels`. */
export class CodeTable {
  readonly unreadable = new Uint8Array(CODES);
  /** readableBefore[c] = number of readable codes < c. */
  private readonly readableBefore = new Int32Array(CODES + 1);

  constructor(badLevels: Iterable<number>) {
    const bad = new Set(badLevels);
    for (let c = 0; c < CODES; c++) {
      const [r, g, b] = levelsOfCode(c);
      this.unreadable[c] = bad.has(r) || bad.has(g) || bad.has(b) ? 1 : 0;
      this.readableBefore[c + 1] = this.readableBefore[c]! + (this.unreadable[c] ? 0 : 1);
    }
  }

  /** Readable codes strictly between a and b. */
  readableBetween(a: number, b: number): number {
    const lo = Math.min(a, b), hi = Math.max(a, b);
    return hi - lo < 2 ? 0 : this.readableBefore[hi]! - this.readableBefore[lo + 1]!;
  }

  /** Nearest unreadable code to `code` within `radius`, or `code` if none. */
  snap(code: number, radius = 96): number {
    if (this.unreadable[code]) return code;
    for (let r = 1; r <= radius; r++) {
      if (code - r >= 1 && this.unreadable[code - r]) return code - r;
      if (code + r < CODES && this.unreadable[code + r]) return code + r;
    }
    return code;
  }
}

export type FillOptions = { maxGap: number; passes: number; snapRadius: number };
// One pass: a second pass fills from pixels it just filled and roughly doubles the share of badly-off fills.
export const DEFAULT_FILL: FillOptions = { maxGap: 96, passes: 1, snapRadius: 96 };

const DIRECTIONS: Array<[number, number]> = [[1, 0], [0, 1], [1, 1], [1, -1]];

/**
 * Returns a copy of `depth` (metres; NaN = unreadable, Infinity = no surface)
 * with unreadable pixels filled where they can be bridged confidently.
 */
export function fillDepth(depth: Float32Array, width: number, height: number, table: CodeTable, options: FillOptions = DEFAULT_FILL): Float32Array {
  const out = depth.slice();
  const n = width * height;
  const code = new Int32Array(n);
  const sumW = new Float32Array(n);
  const sumInv = new Float64Array(n);
  const line = new Int32Array(width + height);

  for (let pass = 0; pass < options.passes; pass++) {
    for (let i = 0; i < n; i++) {
      const v = out[i]!;
      code[i] = Number.isNaN(v) ? -1 : Number.isFinite(v) ? codeOfMeters(v) : -2;
    }
    sumW.fill(0);
    sumInv.fill(0);

    const processLine = (length: number) => {
      let i = 0;
      while (i < length) {
        if (code[line[i]!] !== -1) { i++; continue; }
        let j = i;
        while (j + 1 < length && code[line[j + 1]!] === -1) j++;
        const left = i - 1, right = j + 1, gap = j - i + 1;
        i = j + 1;
        if (left < 0 || right >= length || gap > options.maxGap) continue;
        const ca = code[line[left]!]!, cb = code[line[right]!]!;
        if (ca < 0 || cb < 0) continue; // a run that ends in sky / the image edge isn't bridged
        // Code change per pixel just outside the run, on each side.
        const outA = left > 0 ? code[line[left - 1]!]! : -1;
        const outB = right + 1 < length ? code[line[right + 1]!]! : -1;
        const slope = Math.max(outA >= 0 ? Math.abs(ca - outA) : 0, outB >= 0 ? Math.abs(cb - outB) : 0, 1);
        // A dropped band has (almost) only unreadable codes between its ends...
        if (table.readableBetween(ca, cb) > slope * 2 + 2) continue;
        // ...and, like a continuous surface, changes about as fast across the run as just outside it.
        if (Math.abs(cb - ca) > (gap + 1) * slope * 3 + 8) continue;
        const invA = 1 / out[line[left]!]!, invB = 1 / out[line[right]!]!;
        const w = 1 / (gap + 1);
        for (let k = 1; k <= gap; k++) {
          const idx = line[left + k]!;
          const t = k / (gap + 1);
          sumW[idx]! += w;
          sumInv[idx]! += w * (invA + (invB - invA) * t);
        }
      }
    };

    for (const [dx, dy] of DIRECTIONS) {
      // Every line in this direction, by its starting pixel.
      const starts: Array<[number, number]> = [];
      if (dx === 1 && dy === 0) for (let y = 0; y < height; y++) starts.push([0, y]);
      else if (dx === 0) for (let x = 0; x < width; x++) starts.push([x, 0]);
      else if (dy === 1) {
        for (let x = 0; x < width; x++) starts.push([x, 0]);
        for (let y = 1; y < height; y++) starts.push([0, y]);
      } else {
        for (let x = 0; x < width; x++) starts.push([x, height - 1]);
        for (let y = 0; y < height - 1; y++) starts.push([0, y]);
      }
      for (const [sx, sy] of starts) {
        let length = 0;
        for (let x = sx, y = sy; x < width && y >= 0 && y < height; x += dx, y += dy) line[length++] = y * width + x;
        processLine(length);
      }
    }

    let filled = 0;
    for (let i = 0; i < n; i++) {
      if (code[i] !== -1 || sumW[i] === 0) continue;
      const inv = sumInv[i]! / sumW[i]!;
      if (!(inv > 0)) continue;
      out[i] = metersOfCode(table.snap(codeOfMeters(1 / inv), options.snapRadius));
      filled++;
    }
    if (filled === 0) break;
  }
  return out;
}

/**
 * Fills missing normals (128,128,128) on pixels that have depth, from the
 * average of neighbouring normals, growing outwards up to `passes` pixels.
 */
export function fillNormals(normals: Uint8Array, depth: Float32Array, width: number, height: number, passes = 8): Uint8Array {
  const out = Uint8Array.from(normals);
  const missing = (i: number) => out[i * 3] === 128 && out[i * 3 + 1] === 128 && out[i * 3 + 2] === 128;
  for (let pass = 0; pass < passes; pass++) {
    const updates: Array<[number, number, number, number]> = [];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        if (!Number.isFinite(depth[i]!) || !missing(i)) continue;
        let sx = 0, sy = 0, sz = 0, count = 0;
        for (let oy = -1; oy <= 1; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            const nx = x + ox, ny = y + oy;
            if ((ox === 0 && oy === 0) || nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
            const j = ny * width + nx;
            if (missing(j)) continue;
            sx += (out[j * 3]! / 255) * 2 - 1;
            sy += (out[j * 3 + 1]! / 255) * 2 - 1;
            sz += (out[j * 3 + 2]! / 255) * 2 - 1;
            count++;
          }
        }
        if (count < 2) continue;
        const len = Math.hypot(sx, sy, sz);
        if (len < 1e-6) continue;
        updates.push([i, sx / len, sy / len, sz / len]);
      }
    }
    if (!updates.length) break;
    for (const [i, nx, ny, nz] of updates) {
      out[i * 3] = Math.round(((nx + 1) / 2) * 255);
      out[i * 3 + 1] = Math.round(((ny + 1) / 2) * 255);
      out[i * 3 + 2] = Math.round(((nz + 1) / 2) * 255);
      // Keep a filled normal from reading as "missing".
      if (out[i * 3] === 128 && out[i * 3 + 1] === 128 && out[i * 3 + 2] === 128) out[i * 3 + 2] = 129;
    }
  }
  return out;
}

export type Intrinsics = { fx: number; fy: number; cx: number; cy: number };

/**
 * Normals computed from depth: the cross product of the 3D points `radius`
 * pixels left/right and up/down, in the same OpenCV camera space and byte
 * encoding as normals/ ((128,128,128) where it can't be computed). Facing the camera.
 */
export function normalsFromDepth(depth: Float32Array, width: number, height: number, k: Intrinsics, radius = 3): Uint8Array {
  const out = new Uint8Array(width * height * 3).fill(128);
  const point = (x: number, y: number): [number, number, number] | null => {
    const d = depth[y * width + x]!;
    if (!Number.isFinite(d)) return null;
    return [((x + 0.25 - k.cx) / k.fx) * d, ((y + 0.25 - k.cy) / k.fy) * d, d];
  };
  for (let y = radius; y < height - radius; y++) {
    for (let x = radius; x < width - radius; x++) {
      const c = point(x, y);
      if (!c) continue;
      type P = [number, number, number];
      // Both sides when they're on the same surface; otherwise the side nearest in depth (one crosses an edge).
      const span = (a: P | null, b: P | null): [P, P] | null => {
        const near = (p: P | null) => p !== null && Math.abs(p[2] - c[2]) < c[2] * 0.05;
        if (near(a) && near(b)) return [a!, b!];
        if (near(a)) return [a!, c];
        if (near(b)) return [c, b!];
        return null;
      };
      const h = span(point(x - radius, y), point(x + radius, y));
      const v = span(point(x, y - radius), point(x, y + radius));
      if (!h || !v) continue;
      const [h0, h1] = h, [v0, v1] = v;
      const ax = h1[0]! - h0[0]!, ay = h1[1]! - h0[1]!, az = h1[2]! - h0[2]!;
      const bx = v1[0]! - v0[0]!, by = v1[1]! - v0[1]!, bz = v1[2]! - v0[2]!;
      let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      const len = Math.hypot(nx, ny, nz);
      if (len < 1e-12) continue;
      nx /= len; ny /= len; nz /= len;
      if (nx * c[0] + ny * c[1] + nz * c[2] > 0) { nx = -nx; ny = -ny; nz = -nz; } // face the camera
      const i = (y * width + x) * 3;
      out[i] = Math.round(((nx + 1) / 2) * 255);
      out[i + 1] = Math.round(((ny + 1) / 2) * 255);
      out[i + 2] = Math.round(((nz + 1) / 2) * 255);
      if (out[i] === 128 && out[i + 1] === 128 && out[i + 2] === 128) out[i + 2] = 129;
    }
  }
  return out;
}

/** `primary` where it has a normal, `fallback` where it doesn't. */
export function mergeNormals(primary: Uint8Array, fallback: Uint8Array): Uint8Array {
  const out = Uint8Array.from(primary);
  for (let i = 0; i < out.length; i += 3) {
    if (out[i] === 128 && out[i + 1] === 128 && out[i + 2] === 128) {
      out[i] = fallback[i]!;
      out[i + 1] = fallback[i + 1]!;
      out[i + 2] = fallback[i + 2]!;
    }
  }
  return out;
}

// --- I/O ----------------------------------------------------------------------------

export function readNpyFloat32(path: string): Float32Array {
  const bytes = readFileSync(path);
  const start = 10 + bytes.readUInt16LE(8);
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset + start, bytes.byteOffset + bytes.byteLength));
}

let tempId = 0;
const tempPath = (ext: string) => join(tmpdir(), `world-scan-fill-${process.pid}-${tempId++}.${ext}`);

async function ffmpeg(args: string[]): Promise<void> {
  const proc = Bun.spawn(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", ...args], { stdout: "ignore", stderr: "pipe" });
  const [err, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
  if (code !== 0) throw new Error(`ffmpeg ${args.join(" ")}: ${err.trim()}`);
}

export async function readRgb(path: string, width: number, height: number): Promise<Uint8Array> {
  const out = tempPath("rgb");
  try {
    await ffmpeg(["-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", out]);
    const data = readFileSync(out);
    if (data.byteLength !== width * height * 3) throw new Error(`${path}: expected ${width}x${height}`);
    return data;
  } finally {
    rmSync(out, { force: true });
  }
}

export async function writePng(path: string, data: Uint8Array, width: number, height: number, pixFmt: "rgb24" | "gray16be"): Promise<void> {
  const raw = tempPath("raw");
  try {
    writeFileSync(raw, data);
    await ffmpeg(["-f", "rawvideo", "-pix_fmt", pixFmt, "-s", `${width}x${height}`, "-i", raw, "-frames:v", "1", "-update", "1", path]);
  } finally {
    rmSync(raw, { force: true });
  }
}

/** 16-bit inverse depth like the extractor's depths/ PNGs (same per-frame scale). */
export function inverseDepth16(depth: Float32Array, inverseScale: number): Buffer {
  const out = Buffer.alloc(depth.length * 2);
  for (let i = 0; i < depth.length; i++) {
    const m = depth[i]!;
    const v = Number.isFinite(m) ? Math.min(65535, Math.round((1 / m / inverseScale) * 65535)) : 0;
    out.writeUInt16BE(v, i * 2);
  }
  return out;
}

// --- CLI ----------------------------------------------------------------------------

type Capture = { id: number; width: number; height: number; k: Intrinsics; scale?: { png16_inverse_scale?: number; png16_linear_scale?: number; png16_max_depth?: number } };

function flag(name: string): string | undefined {
  const i = Bun.argv.indexOf(`--${name}`);
  return i >= 0 ? Bun.argv[i + 1] : undefined;
}

async function main(): Promise<void> {
  const slug = Bun.argv.slice(2).find((a, i, all) => !a.startsWith("--") && !all[i - 1]?.startsWith("--"));
  if (!slug) {
    console.error("Usage: bun src/fill-depth.ts <slug> [--root <dir>] [--max-gap 96] [--passes 1] [--bad-levels 28,29,30,31] [--only 12,13] [--limit 20]");
    process.exit(1);
  }
  const root = join(scansRoot(flag("root")), slug);
  const state = JSON.parse(readFileSync(join(root, "world-scan.json"), "utf8")) as { captures: Capture[] };
  const only = flag("only")?.split(",").map(Number);
  let captures = only ? state.captures.filter((c) => only.includes(c.id)) : state.captures;
  if (flag("limit")) captures = captures.slice(0, Number(flag("limit")));
  const badLevels = (flag("bad-levels") ?? "28,29,30,31").split(",").map(Number);
  const options: FillOptions = { ...DEFAULT_FILL, maxGap: Number(flag("max-gap") ?? DEFAULT_FILL.maxGap), passes: Number(flag("passes") ?? DEFAULT_FILL.passes) };
  const table = new CodeTable(badLevels);
  for (const dir of ["depth_m_filled", "depths_filled", "normals_filled"]) mkdirSync(join(root, dir), { recursive: true });

  const name = (id: number) => `frame_${String(id).padStart(6, "0")}`;
  const report: Array<{ id: number; nanBefore: number; nanAfter: number; normalsMissingBefore: number; normalsMissingAfter: number }> = [];
  const started = performance.now();
  let next = 0;
  let done = 0;
  const concurrency = Math.max(2, Math.min(8, navigator.hardwareConcurrency - 2));
  const work = async () => {
    while (next < captures.length) {
      const c = captures[next++]!;
      const n = name(c.id);
      const depth = readDepthMeters(join(root, "depth_m"), n);
      const normals = await readRgb(join(root, "normals", `${n}.png`), c.width, c.height);
      const filled = fillDepth(depth, c.width, c.height, table, options);
      // Decoded normals where readable; else from the (filled) depth; else averaged from neighbours.
      const normalsFilled = fillNormals(mergeNormals(normals, normalsFromDepth(filled, c.width, c.height, c.k)), filled, c.width, c.height);
      const countNaN = (d: Float32Array) => d.reduce((s, v) => s + (Number.isNaN(v) ? 1 : 0), 0);
      const countMissing = (nm: Uint8Array, d: Float32Array) => {
        let k = 0;
        for (let i = 0; i < d.length; i++) if (Number.isFinite(d[i]!) && nm[i * 3] === 128 && nm[i * 3 + 1] === 128 && nm[i * 3 + 2] === 128) k++;
        return k;
      };
      writeNpyFloat32(join(root, "depth_m_filled", `${n}.npy`), filled, c.height, c.width);
      await Promise.all([
        writePng(join(root, "depths_filled", `${n}.png`), c.scale?.png16_linear_scale ? linearDepth16(withinCutoff(filled, c.scale.png16_max_depth ?? 0), c.scale.png16_linear_scale) : inverseDepth16(filled, c.scale?.png16_inverse_scale ?? 1), c.width, c.height, "gray16be"),
        writePng(join(root, "normals_filled", `${n}.png`), normalsFilled, c.width, c.height, "rgb24"),
      ]);
      report.push({
        id: c.id,
        nanBefore: countNaN(depth) / depth.length,
        nanAfter: countNaN(filled) / depth.length,
        normalsMissingBefore: countMissing(normals, depth) / depth.length,
        normalsMissingAfter: countMissing(normalsFilled, filled) / depth.length,
      });
      done++;
      const rate = (performance.now() - started) / 1000 / done;
      process.stdout.write(`\r${done}/${captures.length}  ${rate.toFixed(2)} s/frame, ~${Math.round(rate * (captures.length - done))} s left   `);
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, captures.length) }, work));
  report.sort((a, b) => a.id - b.id);
  const mean = (k: keyof (typeof report)[number]) => report.reduce((s, r) => s + (r[k] as number), 0) / Math.max(1, report.length);
  writeFileSync(join(root, "depth_m_filled", "fill-report.json"), JSON.stringify({ badLevels, options, frames: report }, null, 2));
  console.log(
    `\nDone: unreadable depth ${(mean("nanBefore") * 100).toFixed(1)}% -> ${(mean("nanAfter") * 100).toFixed(1)}% of pixels, ` +
      `missing normals ${(mean("normalsMissingBefore") * 100).toFixed(1)}% -> ${(mean("normalsMissingAfter") * 100).toFixed(1)}% (mean per frame). ` +
      `Report: ${join(root, "depth_m_filled", "fill-report.json")}`,
  );
}

if (import.meta.main) await main();
