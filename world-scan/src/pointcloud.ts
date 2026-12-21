import type { LidarFrame } from "../../extract-frames-to-colmap.ts";
import { cameraToUnity, cellKey, cellOf, rotate, type Quat, type Vec3 } from "./geometry.ts";

export type Intrinsics = { fx: number; fy: number; cx: number; cy: number };

export type CloudSettings = {
  /** Voxel edge in metres; every voxel becomes one point (averaged). */
  voxelSize: number;
  /** Surfaces further than this from the camera are ignored (metres). */
  maxDepth: number;
  /** Use every Nth pixel in each direction. */
  pixelStride: number;
  /** Drop a pixel when a neighbour's depth differs by more than this fraction (depth edges). */
  edgeThreshold: number;
  /** Drop surfaces seen nearly edge-on (|cos| between normal and view ray below this). */
  minGrazingCos: number;
  /** Most points written to points3D.txt/.ply (0 = no limit); the cloud is merged into coarser voxels to fit. */
  maxPoints: number;
};

export const DEFAULT_CLOUD_SETTINGS: CloudSettings = {
  voxelSize: 0.015,
  maxDepth: 25,
  pixelStride: 2,
  edgeThreshold: 0.04,
  minGrazingCos: 0.06,
  maxPoints: 500_000,
};

export type CaptureView = {
  photoPos: Vec3;
  photoRot: Quat;
  /** Intrinsics of the decoded quadrant. */
  k: Intrinsics;
};

/** Calls `visit` for each usable surface pixel of a decoded capture, in Unity world space. */
export function forEachSurfacePoint(
  frame: Pick<LidarFrame, "width" | "height" | "depth" | "normals" | "rgb">,
  view: CaptureView,
  settings: CloudSettings,
  visit: (p: Vec3, n: Vec3 | null, rgbOffset: number) => void,
): void {
  const { width, height, depth, normals } = frame;
  const { k, photoPos, photoRot } = view;
  const stride = Math.max(1, Math.floor(settings.pixelStride));
  for (let y = 0; y < height - 1; y += stride) {
    for (let x = 0; x < width - 1; x += stride) {
      const i = y * width + x;
      const d = depth[i]!;
      if (!Number.isFinite(d) || d > settings.maxDepth) continue;
      const dr = depth[i + 1]!;
      const dd = depth[i + width]!;
      if (!(Math.abs(dr - d) <= d * settings.edgeThreshold) || !(Math.abs(dd - d) <= d * settings.edgeThreshold)) continue;

      // Depth samples the full-res texel (2x, 2y): quadrant coordinate x + 0.25.
      const px = ((x + 0.25 - k.cx) / k.fx) * d;
      const py = ((y + 0.25 - k.cy) / k.fy) * d;
      let n: Vec3 | null = null;
      const nb = i * 3;
      const nx = (normals[nb]! / 255) * 2 - 1;
      const ny = (normals[nb + 1]! / 255) * 2 - 1;
      const nz = (normals[nb + 2]! / 255) * 2 - 1;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen > 0.5) {
        const rayLen = Math.hypot(px, py, d);
        const cos = Math.abs(nx * px + ny * py + nz * d) / (nLen * rayLen);
        if (cos < settings.minGrazingCos) continue;
        const w = rotate(photoRot, { x: nx / nLen, y: -ny / nLen, z: nz / nLen });
        n = w;
      }
      visit(cameraToUnity(photoPos, photoRot, { x: px, y: py, z: d }), n, nb);
    }
  }
}

/** Mixes a cellKey (an integer below 2^51) into 32 bits. */
function hashKey(key: number): number {
  let h = Math.imul(key >>> 0, 0x9e3779b1) ^ Math.imul(((key / 4294967296) | 0) + 0x7f4a7c15, 0x85ebca6b);
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b);
  return h ^ (h >>> 16);
}

/** Most of `table` that may be in use before it doubles. */
const MAX_LOAD = 0.6;

/** Voxel-averaged coloured point cloud with normals, in Unity world space. */
export class VoxelCloud {
  /**
   * Voxel key -> slot, open addressing with linear probing: each entry is slot + 1 (0 =
   * empty) and its key is keyOf[slot]. Not a JS Map: Bun's throws "Out of memory" at
   * about 50M entries, which a fine voxel size reaches on a large world.
   */
  private table = new Int32Array(2048);
  count = 0;
  private capacity = 0;
  private weight = new Float32Array(0);
  private pos = new Float64Array(0);
  private col = new Float32Array(0);
  private nrm = new Float32Array(0);
  /** Voxel key of each slot (so a moved slot can be re-indexed exactly). */
  private keyOf = new Float64Array(0);

  constructor(readonly voxelSize: number) {}

  get size(): number {
    return this.count;
  }

  /** The slot of voxel `key`, or -1. */
  private find(key: number): number {
    const table = this.table;
    const mask = table.length - 1;
    for (let p = hashKey(key) & mask; ; p = (p + 1) & mask) {
      const v = table[p]!;
      if (v === 0) return -1;
      if (this.keyOf[v - 1] === key) return v - 1;
    }
  }

  /** Where `key` sits in the table (it must be there). */
  private position(key: number): number {
    const table = this.table;
    const mask = table.length - 1;
    for (let p = hashKey(key) & mask; ; p = (p + 1) & mask) {
      const v = table[p]!;
      if (v === 0) throw new Error(`Voxel ${key} is not indexed`);
      if (this.keyOf[v - 1] === key) return p;
    }
  }

  private place(key: number, slot: number): void {
    const table = this.table;
    const mask = table.length - 1;
    let p = hashKey(key) & mask;
    while (table[p] !== 0) p = (p + 1) & mask;
    table[p] = slot + 1;
  }

  /** Indexes `slot` (keyOf[slot] already set, slot < count). */
  private link(slot: number): void {
    if (this.count > this.table.length * MAX_LOAD) this.reindex();
    else this.place(this.keyOf[slot]!, slot);
  }

  /** Rebuilds the table for slots 0..count-1, sized for count. */
  private reindex(): void {
    let size = 2048;
    while (this.count > size * MAX_LOAD) size *= 2;
    this.table = new Int32Array(size);
    for (let i = 0; i < this.count; i++) this.place(this.keyOf[i]!, i);
  }

  /** Takes `key` out of the table, shifting later entries of its probe run back. */
  private unlink(key: number): void {
    const table = this.table;
    const mask = table.length - 1;
    let hole = this.position(key);
    table[hole] = 0;
    for (let j = (hole + 1) & mask; table[j] !== 0; j = (j + 1) & mask) {
      const v = table[j]!;
      const home = hashKey(this.keyOf[v - 1]!) & mask;
      // It moves into the hole unless its home lies cyclically in (hole, j].
      const stays = hole <= j ? home > hole && home <= j : home > hole || home <= j;
      if (!stays) {
        table[hole] = v;
        table[j] = 0;
        hole = j;
      }
    }
  }

  private grow(): void {
    const capacity = Math.max(1024, this.capacity * 2);
    const resize = <T extends Float32Array | Float64Array>(a: T, n: number, make: (n: number) => T): T => {
      const b = make(capacity * n);
      b.set(a);
      return b;
    };
    this.weight = resize(this.weight, 1, (n) => new Float32Array(n));
    this.pos = resize(this.pos, 3, (n) => new Float64Array(n));
    this.col = resize(this.col, 3, (n) => new Float32Array(n));
    this.nrm = resize(this.nrm, 3, (n) => new Float32Array(n));
    this.keyOf = resize(this.keyOf, 1, (n) => new Float64Array(n));
    this.capacity = capacity;
  }

  add(p: Vec3, r: number, g: number, b: number, n: Vec3 | null): void {
    const s = this.voxelSize;
    const key = cellKey(cellOf(p.x, s), cellOf(p.y, s), cellOf(p.z, s));
    let i = this.find(key);
    if (i < 0) {
      if (this.count === this.capacity) this.grow();
      i = this.count++;
      this.keyOf[i] = key;
      this.link(i);
    }
    this.weight[i]! += 1;
    this.pos[i * 3]! += p.x;
    this.pos[i * 3 + 1]! += p.y;
    this.pos[i * 3 + 2]! += p.z;
    this.col[i * 3]! += r;
    this.col[i * 3 + 1]! += g;
    this.col[i * 3 + 2]! += b;
    if (n) {
      this.nrm[i * 3]! += n.x;
      this.nrm[i * 3 + 1]! += n.y;
      this.nrm[i * 3 + 2]! += n.z;
    }
  }

  /** Adds pre-summed data (weight plus summed position, colour and normal) for one point. */
  private addSums(px: number, py: number, pz: number, w: number, col: ArrayLike<number>, nrm: ArrayLike<number>): void {
    const s = this.voxelSize;
    const key = cellKey(cellOf(px / w, s), cellOf(py / w, s), cellOf(pz / w, s));
    let i = this.find(key);
    if (i < 0) {
      if (this.count === this.capacity) this.grow();
      i = this.count++;
      this.keyOf[i] = key;
      this.link(i);
    }
    this.weight[i]! += w;
    this.pos[i * 3]! += px;
    this.pos[i * 3 + 1]! += py;
    this.pos[i * 3 + 2]! += pz;
    for (let c = 0; c < 3; c++) {
      this.col[i * 3 + c]! += col[c]!;
      this.nrm[i * 3 + c]! += nrm[c]!;
    }
  }

  /** The same cloud merged into voxels of `voxelSize` (weighted, so averages stay exact). */
  coarsened(voxelSize: number): VoxelCloud {
    const out = new VoxelCloud(voxelSize);
    for (let i = 0; i < this.count; i++) {
      out.addSums(
        this.pos[i * 3]!,
        this.pos[i * 3 + 1]!,
        this.pos[i * 3 + 2]!,
        this.weight[i]!,
        this.col.subarray(i * 3, i * 3 + 3),
        this.nrm.subarray(i * 3, i * 3 + 3),
      );
    }
    return out;
  }

  /**
   * Returns this cloud, or a coarser copy with at most `maxPoints` points.
   * Scanned surfaces are 2D, so the count falls roughly with the voxel size
   * squared; the size is raised until the cloud fits.
   */
  withinBudget(maxPoints: number): VoxelCloud {
    if (!(maxPoints > 0) || this.count <= maxPoints) return this;
    let size = this.voxelSize * Math.sqrt(this.count / maxPoints);
    for (let attempt = 0; attempt < 12; attempt++) {
      const out = this.coarsened(size);
      if (out.count <= maxPoints) return out;
      size *= Math.max(1.05, Math.sqrt(out.count / maxPoints));
    }
    return this.coarsened(size);
  }

  addFrame(frame: Pick<LidarFrame, "width" | "height" | "depth" | "normals" | "rgb">, view: CaptureView, settings: CloudSettings): number {
    const before = this.count;
    const rgb = frame.rgb;
    forEachSurfacePoint(frame, view, settings, (p, n, o) => this.add(p, rgb[o]!, rgb[o + 1]!, rgb[o + 2]!, n));
    return this.count - before;
  }

  /**
   * Takes back exactly what addFrame added for this frame (voxels hold sums, so
   * this is the same as never having added it). Used when shots are deleted.
   */
  removeFrame(frame: Pick<LidarFrame, "width" | "height" | "depth" | "normals" | "rgb">, view: CaptureView, settings: CloudSettings): void {
    const rgb = frame.rgb;
    forEachSurfacePoint(frame, view, settings, (p, n, o) => this.remove(p, rgb[o]!, rgb[o + 1]!, rgb[o + 2]!, n));
  }

  private remove(p: Vec3, r: number, g: number, b: number, n: Vec3 | null): void {
    const s = this.voxelSize;
    const key = cellKey(cellOf(p.x, s), cellOf(p.y, s), cellOf(p.z, s));
    const i = this.find(key);
    if (i < 0) return;
    this.weight[i]! -= 1;
    this.pos[i * 3]! -= p.x;
    this.pos[i * 3 + 1]! -= p.y;
    this.pos[i * 3 + 2]! -= p.z;
    this.col[i * 3]! -= r;
    this.col[i * 3 + 1]! -= g;
    this.col[i * 3 + 2]! -= b;
    if (n) {
      this.nrm[i * 3]! -= n.x;
      this.nrm[i * 3 + 1]! -= n.y;
      this.nrm[i * 3 + 2]! -= n.z;
    }
    if (this.weight[i]! < 0.5) this.removeVoxel(i, key);
  }

  /** Drops voxel i by moving the last voxel into its slot. */
  private removeVoxel(i: number, key: number): void {
    const last = this.count - 1;
    this.unlink(key);
    if (i !== last) {
      const w = this.weight[last]!;
      this.weight[i] = w;
      for (let c = 0; c < 3; c++) {
        this.pos[i * 3 + c] = this.pos[last * 3 + c]!;
        this.col[i * 3 + c] = this.col[last * 3 + c]!;
        this.nrm[i * 3 + c] = this.nrm[last * 3 + c]!;
      }
      const lastKey = this.keyOf[last]!;
      this.table[this.position(lastKey)] = i + 1;
      this.keyOf[i] = lastKey;
    }
    this.weight[last] = 0;
    for (let c = 0; c < 3; c++) {
      this.pos[last * 3 + c] = 0;
      this.col[last * 3 + c] = 0;
      this.nrm[last * 3 + c] = 0;
    }
    this.count--;
  }

  /** Visits every point as averaged Unity-world position, 0..255 colour and unit normal (or zero). */
  forEach(visit: (p: Vec3, rgb: [number, number, number], n: Vec3) => void, step = 1): void {
    for (let i = 0; i < this.count; i += step) {
      const w = this.weight[i]!;
      const nx = this.nrm[i * 3]!, ny = this.nrm[i * 3 + 1]!, nz = this.nrm[i * 3 + 2]!;
      const nl = Math.hypot(nx, ny, nz) || 1;
      visit(
        { x: this.pos[i * 3]! / w, y: this.pos[i * 3 + 1]! / w, z: this.pos[i * 3 + 2]! / w },
        [Math.round(this.col[i * 3]! / w), Math.round(this.col[i * 3 + 1]! / w), Math.round(this.col[i * 3 + 2]! / w)],
        { x: nx / nl, y: ny / nl, z: nz / nl },
      );
    }
  }

  // Binary snapshot: magic, voxelSize, count, then per point weight, pos(3 f64), col(3 f32), nrm(3 f32).
  serialize(): Uint8Array {
    const header = 16;
    const per = 4 + 24 + 12 + 12;
    const buffer = new ArrayBuffer(header + this.count * per);
    const view = new DataView(buffer);
    view.setUint32(0, 0x57534331, true); // "WSC1"
    view.setFloat64(4, this.voxelSize, true);
    view.setUint32(12, this.count, true);
    let o = header;
    for (let i = 0; i < this.count; i++) {
      view.setFloat32(o, this.weight[i]!, true); o += 4;
      for (let c = 0; c < 3; c++) { view.setFloat64(o, this.pos[i * 3 + c]!, true); o += 8; }
      for (let c = 0; c < 3; c++) { view.setFloat32(o, this.col[i * 3 + c]!, true); o += 4; }
      for (let c = 0; c < 3; c++) { view.setFloat32(o, this.nrm[i * 3 + c]!, true); o += 4; }
    }
    return new Uint8Array(buffer);
  }

  static deserialize(bytes: Uint8Array): VoxelCloud {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint32(0, true) !== 0x57534331) throw new Error("Not a world-scan cloud snapshot");
    const cloud = new VoxelCloud(view.getFloat64(4, true));
    const count = view.getUint32(12, true);
    while (cloud.capacity < count) cloud.grow();
    let o = 16;
    const s = cloud.voxelSize;
    for (let i = 0; i < count; i++) {
      const w = view.getFloat32(o, true); o += 4;
      cloud.weight[i] = w;
      for (let c = 0; c < 3; c++) { cloud.pos[i * 3 + c] = view.getFloat64(o, true); o += 8; }
      for (let c = 0; c < 3; c++) { cloud.col[i * 3 + c] = view.getFloat32(o, true); o += 4; }
      for (let c = 0; c < 3; c++) { cloud.nrm[i * 3 + c] = view.getFloat32(o, true); o += 4; }
      const x = cloud.pos[i * 3]! / w, y = cloud.pos[i * 3 + 1]! / w, z = cloud.pos[i * 3 + 2]! / w;
      cloud.keyOf[i] = cellKey(cellOf(x, s), cellOf(y, s), cellOf(z, s));
    }
    cloud.count = count;
    cloud.reindex();
    return cloud;
  }
}

/** Maps a Unity-world point into the project's COLMAP world. */
export type ToColmap = (p: Vec3) => Vec3;

export async function writePoints3DTxt(path: string, cloud: VoxelCloud, toColmap: ToColmap): Promise<void> {
  const writer = Bun.file(path).writer();
  writer.write(
    "# 3D point list with one line of data per point:\n" +
      "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n" +
      `# Number of points: ${cloud.size}\n`,
  );
  let id = 1;
  let chunk: string[] = [];
  cloud.forEach((p, [r, g, b]) => {
    const c = toColmap(p);
    chunk.push(`${id++} ${c.x.toFixed(5)} ${c.y.toFixed(5)} ${c.z.toFixed(5)} ${r} ${g} ${b} 0\n`);
    if (chunk.length >= 50000) {
      writer.write(chunk.join(""));
      chunk = [];
    }
  });
  if (chunk.length) writer.write(chunk.join(""));
  await writer.end();
}

/** Binary PLY with normals, in COLMAP world (same frame as points3D.txt). */
export async function writePly(path: string, cloud: VoxelCloud, toColmap: ToColmap): Promise<void> {
  const header =
    "ply\nformat binary_little_endian 1.0\n" +
    `element vertex ${cloud.size}\n` +
    "property float x\nproperty float y\nproperty float z\n" +
    "property float nx\nproperty float ny\nproperty float nz\n" +
    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
  const per = 27;
  const body = new ArrayBuffer(cloud.size * per);
  const view = new DataView(body);
  let o = 0;
  cloud.forEach((p, rgb, n) => {
    const c = toColmap(p);
    view.setFloat32(o, c.x, true);
    view.setFloat32(o + 4, c.y, true);
    view.setFloat32(o + 8, c.z, true);
    // Normals are directions: the Y flip applies, the centre shift does not.
    view.setFloat32(o + 12, n.x, true);
    view.setFloat32(o + 16, -n.y, true);
    view.setFloat32(o + 20, n.z, true);
    view.setUint8(o + 24, rgb[0]);
    view.setUint8(o + 25, rgb[1]);
    view.setUint8(o + 26, rgb[2]);
    o += per;
  });
  await Bun.write(path, new Blob([header, body]));
}

/** Compact preview for the viewer: float32 xyz (Unity world) uint8 rgb, `pointByte` if given and int8 normal, at most `maxPoints`. */
export function previewBuffer(cloud: VoxelCloud, maxPoints: number, pointByte?: (p: Vec3) => number): Uint8Array<ArrayBuffer> {
  const step = Math.max(1, Math.ceil(cloud.size / maxPoints));
  const n = Math.ceil(cloud.size / step);
  const out = new Uint8Array(4 + n * (pointByte ? 19 : 18));
  const view = new DataView(out.buffer);
  view.setUint32(0, n, true);
  const colours = 4 + n * 12;
  const extra = colours + n * 3;
  const normals = extra + (pointByte ? n : 0);
  let i = 0;
  cloud.forEach((p, rgb, normal) => {
    if (i >= n) return;
    view.setFloat32(4 + i * 12, p.x, true);
    view.setFloat32(8 + i * 12, p.y, true);
    view.setFloat32(12 + i * 12, p.z, true);
    out[colours + i * 3] = rgb[0];
    out[colours + i * 3 + 1] = rgb[1];
    out[colours + i * 3 + 2] = rgb[2];
    if (pointByte) out[extra + i] = pointByte(p);
    view.setInt8(normals + i * 3, Math.round(normal.x * 127));
    view.setInt8(normals + i * 3 + 1, Math.round(normal.y * 127));
    view.setInt8(normals + i * 3 + 2, Math.round(normal.z * 127));
    i++;
  }, step);
  return out;
}
