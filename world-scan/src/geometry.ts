import type { Quat, Vec3 } from "../../extract-frames-to-colmap.ts";

export type { Quat, Vec3 };

export const DEG = Math.PI / 180;

export function rotate(q: Quat, v: Vec3): Vec3 {
  const { x, y, z, w } = q;
  const tx = 2 * (y * v.z - z * v.y);
  const ty = 2 * (z * v.x - x * v.z);
  const tz = 2 * (x * v.y - y * v.x);
  return {
    x: v.x + w * tx + (y * tz - z * ty),
    y: v.y + w * ty + (z * tx - x * tz),
    z: v.z + w * tz + (x * ty - y * tx),
  };
}

export function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function length(v: Vec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

/** Number of set bits. */
export function popcount(v: number): number {
  let n = 0;
  for (; v; v &= v - 1) n++;
  return n;
}

/** Unity forward (+Z) for a camera at the given pitch (+ = down) and yaw, in degrees. */
export function unityForward(pitchDeg: number, yawDeg: number): Vec3 {
  const p = pitchDeg * DEG;
  const y = yawDeg * DEG;
  return { x: Math.sin(y) * Math.cos(p), y: -Math.sin(p), z: Math.cos(y) * Math.cos(p) };
}

/**
 * Coordinate frames used by world-scan:
 *  - Unity world: VRChat's world space (left-handed, Y up). Poses, the point
 *    cloud and the exploration grids are kept here.
 *  - COLMAP world: Unity world with Y negated, then shifted by the project's
 *    centre offset, exactly as extract-frames-to-colmap.ts writes images.txt.
 *  - Camera (OpenCV): x right, y down, z forward; the decoded depth is z.
 * A camera-space point p maps to Unity world as photoPos + photoRot * (p.x, -p.y, p.z).
 */
export function cameraToUnity(photoPos: Vec3, photoRot: Quat, p: Vec3): Vec3 {
  const r = rotate(photoRot, { x: p.x, y: -p.y, z: p.z });
  return { x: r.x + photoPos.x, y: r.y + photoPos.y, z: r.z + photoPos.z };
}

/** Packs integer cell coordinates (each within +-65535) into one safe integer key. */
export function cellKey(ix: number, iy: number, iz: number): number {
  return ((ix + 65536) * 131072 + (iy + 65536)) * 131072 + (iz + 65536);
}

export function cellOf(v: number, size: number): number {
  return Math.floor(v / size);
}

/** Inverse of cellKey. */
export function cellFromKey(key: number): { ix: number; iy: number; iz: number } {
  const iz = (key % 131072) - 65536;
  const rest = Math.floor(key / 131072);
  const iy = (rest % 131072) - 65536;
  const ix = Math.floor(rest / 131072) - 65536;
  return { ix, iy, iz };
}
