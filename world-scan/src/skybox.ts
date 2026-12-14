// Skybox capture (from ../capture-skybox.ts): 14 wide plain photos from a spot far
// from the world's geometry, stitched into one equirectangular PNG.
//
// Orientation: the panorama is in the scan's own frame. Its centre column looks
// along Unity +Z, moving right turns towards +X, and the top row is straight up
// (+Y). That is the frame apply-skybox-mask.ts reads from the COLMAP images.txt
// world-scan writes (COLMAP world = Unity with Y negated), so it lines up with the
// scan at sky yaw / pitch / roll 0.

import type { RgbImage } from "../../extract-frames-to-colmap.ts";

export type SkyboxSettings = {
  /** Unity world position the faces are shot from: far enough out that no geometry is drawn. */
  position: number[];
  /** Width of the equirectangular PNG (height is half). */
  width: number;
};

export const DEFAULT_SKYBOX_SETTINGS: SkyboxSettings = { position: [0, 0, 5000], width: 4096 };

/**
 * The user camera's Zoom for the faces. Reference Player captures report
 * fy = 4937.143 px at Zoom 90 on 2160-row photos, linear in Zoom, so Zoom 20
 * gives fy = 1097.143 and a vertical field of view of about 89°.
 */
export const SKYBOX_ZOOM = 20;
export const SKYBOX_TAN_HALF_VFOV = 1080 / ((4937.14306640625 * SKYBOX_ZOOM) / 90);

/** Camera parameters pinned while the faces are shot, then put back. Exposure is left as it is, so the sky matches the scan's images. */
export const SKYBOX_CAMERA_PARAMETERS: ReadonlyArray<readonly [string, number | boolean]> = [
  ["/usercamera/OrientationIsLandscape", true],
  ["/usercamera/AutoLevelPitch", false],
  ["/usercamera/AutoLevelRoll", false],
  ["/usercamera/LookAtMe", false],
  ["/usercamera/SmoothMovement", false],
  ["/usercamera/Zoom", SKYBOX_ZOOM],
  ["/usercamera/Aperture", 32],
  ["/usercamera/FocalDistance", 10],
];

export type SkyboxFace = { name: string; pitch: number; yaw: number };

/** Pitch is Unity X (+ = down), yaw Unity Y. */
export const SKYBOX_FACES: readonly SkyboxFace[] = [
  { name: "front", pitch: 0, yaw: 0 },
  { name: "right", pitch: 0, yaw: 90 },
  { name: "back", pitch: 0, yaw: 180 },
  { name: "left", pitch: 0, yaw: 270 },
  { name: "up", pitch: -90, yaw: 0 },
  { name: "down", pitch: 90, yaw: 0 },
  { name: "up-front", pitch: -45, yaw: 0 },
  { name: "up-right", pitch: -45, yaw: 90 },
  { name: "up-back", pitch: -45, yaw: 180 },
  { name: "up-left", pitch: -45, yaw: 270 },
  { name: "down-front", pitch: 45, yaw: 0 },
  { name: "down-right", pitch: 45, yaw: 90 },
  { name: "down-back", pitch: 45, yaw: 180 },
  { name: "down-left", pitch: 45, yaw: 270 },
];

/** Width and height from a PNG's IHDR chunk. */
export function pngSize(png: Uint8Array): { width: number; height: number } {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  if (png.length < 24 || view.getUint32(0) !== 0x89504e47 || view.getUint32(12) !== 0x49484452) {
    throw new Error("Skybox face is not a PNG");
  }
  return { width: view.getUint32(16), height: view.getUint32(20) };
}

/**
 * Stitches the faces (RGB24, shot at their pitch / yaw with SKYBOX_ZOOM) into a
 * `width` x `width / 2` equirectangular RGB24 image. Each output pixel blends
 * every face that sees it, weighted towards face centres so seams don't show.
 * Yields to the event loop every 32 rows so the server stays responsive.
 */
export async function stitchEquirect(
  faces: ReadonlyArray<SkyboxFace & { image: RgbImage }>,
  width: number,
  onRows?: (done: number, total: number) => void,
): Promise<Buffer> {
  const height = width / 2;
  if (!Number.isInteger(height) || width < 2) throw new Error("Skybox width must be an even number of pixels");
  const D = Math.PI / 180;
  const bases = faces.map(({ pitch, yaw, image }) => {
    const p = pitch * D;
    const y = yaw * D;
    const f = [Math.sin(y) * Math.cos(p), -Math.sin(p), Math.cos(y) * Math.cos(p)];
    const r = [Math.cos(y), 0, -Math.sin(y)];
    // Camera up = forward x right (Unity is left-handed).
    const u = [f[1]! * r[2]! - f[2]! * r[1]!, f[2]! * r[0]! - f[0]! * r[2]!, f[0]! * r[1]! - f[1]! * r[0]!];
    const tanV = SKYBOX_TAN_HALF_VFOV;
    const tanH = (tanV * image.width) / image.height;
    return { f, r, u, tanV, tanH, image };
  });

  const out = Buffer.alloc(width * height * 3);
  for (let row = 0; row < height; row++) {
    const lat = Math.PI / 2 - ((row + 0.5) * Math.PI) / height;
    const cosLat = Math.cos(lat);
    const dy = Math.sin(lat);
    for (let col = 0; col < width; col++) {
      const lon = ((col + 0.5) * 2 * Math.PI) / width - Math.PI;
      const dx = Math.sin(lon) * cosLat;
      const dz = Math.cos(lon) * cosLat;
      let total = 0;
      let red = 0;
      let green = 0;
      let blue = 0;
      for (const b of bases) {
        const z = dx * b.f[0]! + dy * b.f[1]! + dz * b.f[2]!;
        if (z <= 0) continue;
        const x = (dx * b.r[0]! + dy * b.r[1]! + dz * b.r[2]!) / z / b.tanH;
        const y = (dx * b.u[0]! + dy * b.u[1]! + dz * b.u[2]!) / z / b.tanV;
        const ax = Math.abs(x);
        const ay = Math.abs(y);
        if (ax > 1 || ay > 1) continue;
        const { data, width: w, height: h } = b.image;
        // Bilinear sample at pixel-centre coordinates.
        const sx = Math.min(w - 1, Math.max(0, (0.5 + x / 2) * w - 0.5));
        const sy = Math.min(h - 1, Math.max(0, (0.5 - y / 2) * h - 0.5));
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const x1 = Math.min(w - 1, x0 + 1);
        const y1 = Math.min(h - 1, y0 + 1);
        const tx = sx - x0;
        const ty = sy - y0;
        const i00 = (y0 * w + x0) * 3;
        const i10 = (y0 * w + x1) * 3;
        const i01 = (y1 * w + x0) * 3;
        const i11 = (y1 * w + x1) * 3;
        const w00 = (1 - tx) * (1 - ty);
        const w10 = tx * (1 - ty);
        const w01 = (1 - tx) * ty;
        const w11 = tx * ty;
        const weight = 0.05 + Math.min(1 - ax, 1 - ay) ** 2;
        total += weight;
        red += weight * (data[i00]! * w00 + data[i10]! * w10 + data[i01]! * w01 + data[i11]! * w11);
        green += weight * (data[i00 + 1]! * w00 + data[i10 + 1]! * w10 + data[i01 + 1]! * w01 + data[i11 + 1]! * w11);
        blue += weight * (data[i00 + 2]! * w00 + data[i10 + 2]! * w10 + data[i01 + 2]! * w01 + data[i11 + 2]! * w11);
      }
      if (total === 0) continue; // no face sees it (can't happen with the 14 faces); left black
      const o = (row * width + col) * 3;
      out[o] = Math.round(red / total);
      out[o + 1] = Math.round(green / total);
      out[o + 2] = Math.round(blue / total);
    }
    if (row % 32 === 31) {
      onRows?.(row + 1, height);
      await Bun.sleep(0);
    }
  }
  onRows?.(height, height);
  return out;
}
