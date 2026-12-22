// Writes one decoded Lidar frame into the COLMAP workspace: images/, depths/,
// depth_m/, normals/ and (optionally) masks/. Like the extractor's
// writeLidarFrameOutputs, plus a choice of depth encoding, image format and a
// sky mask. The ffmpeg encodes of a frame run at once.
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { writeNpyFloat32Zstd } from "../../extract-frames-to-colmap.ts";

// --- depth_m/: float32 .npy, zstd-compressed ----------------------------------------
// New shots write depth_m/<name>.npy.zst (as the extractor does): a standard .npy
// file compressed with zstd (level 3, ~40x smaller; lossless, inf / NaN kept).
// Readers take either it or a plain depth_m/<name>.npy (older shots). In Python:
//   np.load(io.BytesIO(zstandard.ZstdDecompressor().decompress(path.read_bytes())))

const ZSTD_LEVEL = 3;

export function parseNpyFloat32(bytes: Uint8Array): Float32Array {
  const view = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.toString("latin1", 0, 6) !== "\x93NUMPY") throw new Error("Not a .npy file");
  const start = 10 + view.readUInt16LE(8);
  if (!view.toString("latin1", 10, start).includes("'<f4'")) throw new Error("Expected a float32 .npy");
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset + start, bytes.byteOffset + bytes.byteLength));
}

/** Both names a frame's depth_m file can have, compressed first. */
export function depthMetersFiles(name: string): [string, string] {
  return [`depth_m/${name}.npy.zst`, `depth_m/${name}.npy`];
}

/** Reads `<dir>/<name>.npy.zst`, or `<dir>/<name>.npy` when there is no compressed one. */
export function readDepthMeters(dir: string, name: string): Float32Array {
  const compressed = join(dir, `${name}.npy.zst`);
  if (existsSync(compressed)) return parseNpyFloat32(Bun.zstdDecompressSync(readFileSync(compressed)));
  return parseNpyFloat32(readFileSync(join(dir, `${name}.npy`)));
}

/** Writes `<dir>/<name>.npy.zst` (atomically) and removes a plain `<name>.npy` left from before. */
export function writeDepthMeters(dir: string, name: string, data: Float32Array, height: number, width: number): void {
  mkdirSync(dir, { recursive: true });
  writeNpyFloat32Zstd(join(dir, `${name}.npy.zst`), data, height, width);
  rmSync(join(dir, `${name}.npy`), { force: true });
}

/**
 * Compresses one plain `<dir>/<name>.npy` to `<name>.npy.zst`. The .npy is deleted
 * only after the written file has been read back and matches it byte for byte.
 * Returns the sizes, or null when there was nothing to compress.
 */
export function compressDepthMetersFile(dir: string, name: string): { before: number; after: number } | null {
  const plain = join(dir, `${name}.npy`);
  if (!existsSync(plain)) return null;
  const original = readFileSync(plain);
  parseNpyFloat32(original); // refuse anything that isn't a float32 .npy
  const path = join(dir, `${name}.npy.zst`);
  const compressed = Bun.zstdCompressSync(original, { level: ZSTD_LEVEL });
  writeFileSync(`${path}.tmp`, compressed);
  const check = Bun.zstdDecompressSync(readFileSync(`${path}.tmp`));
  if (Buffer.compare(Buffer.from(check), original) !== 0) {
    rmSync(`${path}.tmp`, { force: true });
    throw new Error(`${plain}: compressed copy did not read back identical; left as is`);
  }
  renameSync(`${path}.tmp`, path);
  rmSync(plain);
  return { before: original.length, after: compressed.length };
}

/**
 * images/: PNG (lossless) or JPEG (lossy, q≈95, far smaller). No WebP: Spirula
 * Studio's trainer decodes through stb_image, which can't read it.
 */
export type ImageFormat = "png" | "jpg";
export const IMAGE_FORMATS: readonly ImageFormat[] = ["png", "jpg"];

/**
 * depths/*.png (16-bit):
 *  - lichtfeld: inverse depth, v = (1/d) / png16_inverse_scale * 65535 (the frame's nearest surface = 65535)
 *  - spirula:   linear z-depth, v = d / png16_linear_scale * 65535 (scale = the frame's 99.9th-percentile depth; clamped)
 * Both: 0 = no surface or unreadable; Spirula also has 0 beyond `depthCutoff`.
 */
export type DepthFormat = "lichtfeld" | "spirula";
export const DEPTH_FORMATS: readonly DepthFormat[] = ["lichtfeld", "spirula"];

/**
 * Where (0, 0, 0) of the COLMAP output is (Unity world positions are shifted, then Y flipped):
 *  - world:     Unity's own origin
 *  - centroid:  the cameras' centroid in X/Z, the lowest camera at Y 0 (like extract-frames-to-colmap.ts)
 *  - firstShot: the first shot's position in X/Z, the floor under it at Y 0 (its camera height when no floor is found)
 */
export type OriginMode = "world" | "centroid" | "firstShot";
export const ORIGIN_MODES: readonly OriginMode[] = ["world", "centroid", "firstShot"];

export type OutputSettings = {
  imageFormat: ImageFormat;
  depthFormat: DepthFormat;
  /**
   * Spirula depths/ only: surfaces farther than this (metres) are written as 0, which its trainer
   * ignores; 0 = no limit. Its depth loss is one correlation per photo over plain metres, so water
   * or hills hundreds of metres away drown out the walls nearby. depth_m/ keeps everything.
   */
  depthCutoff: number;
  /** Write masks/<name>.png: black where there is no surface (sky, void), white elsewhere. */
  skyMask: boolean;
  origin: OriginMode;
};

export const DEFAULT_OUTPUT_SETTINGS: OutputSettings = { imageFormat: "png", depthFormat: "lichtfeld", depthCutoff: 30, skyMask: false, origin: "firstShot" };

export type DepthScaleEntry = {
  depth_fraction: number;
  /** LichtFeld depths/: metres = 1 / (v / 65535 * png16_inverse_scale). */
  png16_inverse_scale?: number;
  /** Spirula depths/: metres = v / 65535 * png16_linear_scale. */
  png16_linear_scale?: number;
  /** Spirula depths/: surfaces farther than this (metres) were written as 0. Not set without a cutoff. */
  png16_max_depth?: number;
};

/** The settings that decide what depths/ and masks/ hold. */
export type DepthOutputSettings = Pick<OutputSettings, "depthFormat" | "depthCutoff" | "skyMask">;

export const DEPTH_SCALES_NOTE =
  "depths/<name>.png, 0 = no surface or unreadable. Frames with png16_inverse_scale (LichtFeld): metres = 1 / (v / 65535 * png16_inverse_scale). " +
  "Frames with png16_linear_scale (Spirula; z-depth, so input_depth_is_ray_depth = false): metres = v / 65535 * png16_linear_scale; surfaces beyond png16_max_depth metres, if set, are 0 too. " +
  "depth_m/<name>.npy.zst is a zstd-compressed float32 .npy (older shots: plain <name>.npy) in metres, inf = no surface, NaN = unreadable pixel. " +
  "masks/<name>.png: 0 = no surface.";

/** ffmpeg encoder arguments by output extension. `-pred mixed` makes PNGs ~10% smaller, losslessly. */
function encoderArgs(path: string): string[] {
  // Full-resolution chroma: the default 4:2:0 blurs colour edges.
  if (path.endsWith(".jpg")) return ["-q:v", "2", "-pix_fmt", "yuvj444p"];
  return ["-pred", "mixed"];
}

async function encodeImage(path: string, data: Uint8Array, width: number, height: number, pixFmt: "rgb24" | "gray16be" | "gray"): Promise<void> {
  mkdirSync(dirname(path), { recursive: true });
  // A random name: this runs in several decode workers at once, which share the
  // process id, so a per-worker counter would hand two of them the same file.
  const raw = join(tmpdir(), `world-scan-out-${crypto.randomUUID()}.raw`);
  writeFileSync(raw, data);
  try {
    const proc = Bun.spawn(
      [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", pixFmt, "-s", `${width}x${height}`, "-i", raw,
        "-frames:v", "1", "-update", "1", ...encoderArgs(path), path,
      ],
      { stdout: "ignore", stderr: "pipe" },
    );
    const [err, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
    if (code !== 0) throw new Error(`ffmpeg failed writing ${path}: ${err.trim()}`);
  } finally {
    // A temp file another program still holds (antivirus) is left behind rather than failing the shot.
    try {
      rmSync(raw, { force: true });
    } catch {}
  }
}

/** 16-bit big-endian inverse depth, LichtFeld style. */
export function inverseDepth16(depth: Float32Array, inverseScale: number): Buffer {
  const out = Buffer.alloc(depth.length * 2);
  for (let i = 0; i < depth.length; i++) {
    const m = depth[i]!;
    out.writeUInt16BE(Number.isFinite(m) ? Math.min(65535, Math.round((1 / m / inverseScale) * 65535)) : 0, i * 2);
  }
  return out;
}

/** The depth without surfaces farther than `cutoff` metres (0 = no limit): they become "no surface". */
export function withinCutoff(depth: Float32Array, cutoff: number): Float32Array {
  return cutoff > 0 ? depth.map((d) => (d > cutoff ? Infinity : d)) : depth;
}

/** The frame's 99.9th-percentile finite depth (1 when it has none). */
export function linearDepthScale(depth: Float32Array): number {
  const finite = depth.filter((d) => Number.isFinite(d));
  if (finite.length === 0) return 1;
  finite.sort();
  return finite[Math.min(finite.length - 1, Math.floor(finite.length * 0.999))]! || 1;
}

/** 16-bit big-endian linear depth, Spirula style: 1..65535 on surfaces, 0 elsewhere. */
export function linearDepth16(depth: Float32Array, scale: number): Buffer {
  const out = Buffer.alloc(depth.length * 2);
  for (let i = 0; i < depth.length; i++) {
    const d = depth[i]!;
    out.writeUInt16BE(Number.isFinite(d) ? Math.min(65535, Math.max(1, Math.round((d / scale) * 65535))) : 0, i * 2);
  }
  return out;
}

/**
 * 8-bit mask: 255 on surfaces, 0 where there is no surface (depth = inf).
 * Unreadable pixels (NaN) take the value of the nearest readable one (a
 * breadth-first fill), so speckles on a wall stay white and speckles in the
 * sky stay black, like make-depth-masks.py.
 */
export function skyMask(depth: Float32Array, width: number): Uint8Array {
  const n = depth.length;
  const out = new Uint8Array(n);
  const known = new Uint8Array(n);
  const queue = new Int32Array(n);
  let tail = 0;
  for (let i = 0; i < n; i++) {
    const d = depth[i]!;
    if (Number.isNaN(d)) continue;
    out[i] = d === Infinity || !(d > 0) ? 0 : 255;
    known[i] = 1;
    queue[tail++] = i;
  }
  for (let head = 0; head < tail && tail < n; head++) {
    const i = queue[head]!;
    const x = i % width;
    for (const j of [x > 0 ? i - 1 : -1, x < width - 1 ? i + 1 : -1, i - width, i + width]) {
      if (j < 0 || j >= n || known[j]) continue;
      known[j] = 1;
      out[j] = out[i]!;
      queue[tail++] = j;
    }
  }
  return out;
}

export function writeMask(root: string, name: string, width: number, height: number, mask: Uint8Array): Promise<void> {
  return encodeImage(join(root, "masks", `${name}.png`), mask, width, height, "gray");
}

/** depths/ PNG data and scales.json entry for one frame's depth. */
export function encodeDepth(depth: Float32Array, { depthFormat, depthCutoff }: Pick<OutputSettings, "depthFormat" | "depthCutoff">): { entry: DepthScaleEntry; depth16: Buffer } {
  let peakInverse = 0;
  let depthPixels = 0;
  for (const d of depth) {
    if (!Number.isFinite(d)) continue;
    depthPixels++;
    peakInverse = Math.max(peakInverse, 1 / d);
  }
  const entry: DepthScaleEntry = { depth_fraction: depthPixels / depth.length };
  if (depthFormat === "spirula") {
    // The scale comes from what is left, so near surfaces get the full 16 bits.
    const near = withinCutoff(depth, depthCutoff);
    entry.png16_linear_scale = linearDepthScale(near);
    if (depthCutoff > 0) entry.png16_max_depth = depthCutoff;
    return { entry, depth16: linearDepth16(near, entry.png16_linear_scale) };
  }
  entry.png16_inverse_scale = peakInverse > 0 ? peakInverse : 1;
  return { entry, depth16: inverseDepth16(depth, entry.png16_inverse_scale) };
}

async function writeDepthOutputs(root: string, name: string, width: number, height: number, depth: Float32Array, depth16: Buffer, mask: boolean): Promise<void> {
  await Promise.all([
    encodeImage(join(root, "depths", `${name}.png`), depth16, width, height, "gray16be"),
    mask ? encodeImage(join(root, "masks", `${name}.png`), skyMask(depth, width), width, height, "gray") : undefined,
  ]);
}

export type FrameToWrite = { width: number; height: number; rgb: Uint8Array; depth: Float32Array; normals: Uint8Array };

/**
 * Writes `imagePath` (format from its extension), depths/<name>.png,
 * depth_m/<name>.npy.zst, normals/<name>.png and, with `skyMask`, masks/<name>.png.
 * Returns the frame's scales.json entry.
 */
export async function writeFrameOutputs(
  root: string,
  imagePath: string,
  name: string,
  frame: FrameToWrite,
  settings: DepthOutputSettings,
): Promise<DepthScaleEntry> {
  const { width, height, depth } = frame;
  const { entry, depth16 } = encodeDepth(depth, settings);
  writeDepthMeters(join(root, "depth_m"), name, depth, height, width);
  await Promise.all([
    encodeImage(imagePath, frame.rgb, width, height, "rgb24"),
    encodeImage(join(root, "normals", `${name}.png`), frame.normals, width, height, "rgb24"),
    writeDepthOutputs(root, name, width, height, depth, depth16, settings.skyMask),
  ]);
  return entry;
}

/** Rewrites depths/ (and, with `skyMask`, masks/) of one frame from its depth_m, e.g. after switching depth format. */
export async function rewriteDepthOutputs(
  root: string,
  name: string,
  width: number,
  height: number,
  depth: Float32Array,
  settings: DepthOutputSettings,
): Promise<DepthScaleEntry> {
  const { entry, depth16 } = encodeDepth(depth, settings);
  await writeDepthOutputs(root, name, width, height, depth, depth16, settings.skyMask);
  return entry;
}
