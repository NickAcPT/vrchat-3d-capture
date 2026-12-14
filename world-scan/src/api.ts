// Client for the User Camera Pose API (http://localhost:3000/swagger-ui/).
import type { RgbImage } from "../../extract-frames-to-colmap.ts";

export const API_BASE_URL = process.env.USERCAMERA_API ?? "http://localhost:3000";

/** [x, y, z, pitch (Unity X, + = down), yaw (Unity Y), roll (Unity Z)] in Unity world metres / degrees. */
export type UserCameraPose = [number, number, number, number, number, number];

function oscUrl(path: string): string {
  return `${API_BASE_URL}/osc/${path.slice(1).split("/").map(encodeURIComponent).join("/")}`;
}

async function failure(what: string, response: Response): Promise<Error> {
  return new Error(`${what} failed (${response.status} ${response.statusText}): ${await response.text()}`);
}

export async function getOscTree(): Promise<unknown> {
  const response = await fetch(`${API_BASE_URL}/osc`);
  if (!response.ok) throw await failure("Getting the OSC tree", response);
  return response.json();
}

export async function getParameter<T>(path: string): Promise<T> {
  const response = await fetch(oscUrl(path));
  if (!response.ok) throw await failure(`Getting ${path}`, response);
  return (await response.json()) as T;
}

export async function setParameter(path: string, value: unknown): Promise<void> {
  const response = await fetch(oscUrl(path), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(value),
  });
  if (!response.ok) throw await failure(`Setting ${path} to ${JSON.stringify(value)}`, response);
}

/**
 * The user camera's Exposure, in stops: a real exposure (it scales linear light by
 * 2^value before the 8-bit sRGB encode), not a brightness offset.
 */
export const EXPOSURE_PARAMETER = "/usercamera/Exposure";

export async function getExposure(): Promise<number> {
  const value = await getParameter<unknown>(EXPOSURE_PARAMETER);
  const v = Array.isArray(value) ? value[0] : value;
  if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${EXPOSURE_PARAMETER} is not a number: ${JSON.stringify(value)}`);
  return v;
}

export async function setExposure(value: number): Promise<void> {
  await setParameter(EXPOSURE_PARAMETER, value);
}

function isPose(value: unknown): value is UserCameraPose {
  return Array.isArray(value) && value.length === 6 && value.every((v) => typeof v === "number" && Number.isFinite(v));
}

export async function getPose(): Promise<UserCameraPose> {
  const response = await fetch(`${API_BASE_URL}/usercamera/pose`);
  if (!response.ok) throw await failure("Getting the camera pose", response);
  const pose: unknown = await response.json();
  if (!isPose(pose)) throw new Error(`Camera pose is not six finite numbers: ${JSON.stringify(pose)}`);
  return pose;
}

export async function setPose(pose: UserCameraPose): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/usercamera/pose`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(pose),
  });
  if (!response.ok) throw await failure("Setting the camera pose", response);
}

const PAM_TYPE = "image/x-portable-arbitrarymap";

/**
 * Moves the camera to `pose` and returns the frame captured there as RGB. It is fetched
 * uncompressed (`format=pam`), so neither the API nor world-scan spends time on PNG.
 */
export async function capture(pose: UserCameraPose): Promise<RgbImage> {
  const response = await fetch(`${API_BASE_URL}/usercamera/capture?format=pam`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(pose),
  });
  if (!response.ok) throw await failure("Capture", response);
  const type = response.headers.get("content-type")?.split(";", 1)[0];
  if (type !== PAM_TYPE) {
    throw new Error(`Capture returned ${type ?? "no content type"}, expected ${PAM_TYPE}. Is the User Camera Pose API up to date?`);
  }
  return parsePam(new Uint8Array(await response.arrayBuffer()));
}

/**
 * RGB pixels of a binary PAM (Netpbm P7) image with TUPLTYPE RGB or RGB_ALPHA, MAXVAL 255.
 * RGB shares `bytes`' buffer; alpha (only there with the world masked) is dropped.
 */
export function parsePam(bytes: Uint8Array): RgbImage {
  const end = "ENDHDR\n";
  const headerEnd = Buffer.from(bytes.buffer, bytes.byteOffset, Math.min(bytes.byteLength, 256)).indexOf(end);
  if (headerEnd < 0) throw new Error("Capture is not a PAM image (no ENDHDR)");
  const lines = new TextDecoder().decode(bytes.subarray(0, headerEnd)).split("\n");
  if (lines[0] !== "P7") throw new Error(`Capture is not a PAM image (starts ${JSON.stringify(lines[0])})`);
  const fields = new Map(lines.slice(1).map((line) => line.trim().split(/\s+/, 2) as [string, string]));
  const width = Number(fields.get("WIDTH"));
  const height = Number(fields.get("HEIGHT"));
  const depth = Number(fields.get("DEPTH"));
  if (!(width > 0 && height > 0) || fields.get("MAXVAL") !== "255" || (depth !== 3 && depth !== 4)) {
    throw new Error(`Unsupported PAM capture: ${lines.slice(1).join(", ")}`);
  }
  const offset = bytes.byteOffset + headerEnd + end.length;
  const pixels = width * height;
  if (bytes.byteOffset + bytes.byteLength - offset !== pixels * depth) {
    throw new Error(`PAM capture of ${width}x${height}x${depth} has ${bytes.byteLength - headerEnd - end.length} bytes of pixels`);
  }
  if (depth === 3) return { data: Buffer.from(bytes.buffer, offset, pixels * 3), width, height };
  const rgba = Buffer.from(bytes.buffer, offset, pixels * 4);
  const data = Buffer.allocUnsafe(pixels * 3);
  for (let i = 0, o = 0; i < rgba.length; i += 4, o += 3) {
    data[o] = rgba[i]!;
    data[o + 1] = rgba[i + 1]!;
    data[o + 2] = rgba[i + 2]!;
  }
  return { data, width, height };
}

// --- Camera_Data_HUD avatar toggles -----------------------------------------
// The VFxxx prefix changes with every avatar upload, so the paths are looked up
// in the OSCQuery tree by suffix.

export const HUD_TOGGLES = {
  hud: "Toggle",
  lidar: "Lidar_Mode",
  hideSelf: "Hide_Self_in_Camera_(Local)",
} as const;
export type HudToggle = keyof typeof HUD_TOGGLES;
export type HudTogglePaths = Record<HudToggle, string>;

type OscNode = { FULL_PATH?: unknown; TYPE?: unknown; CONTENTS?: Record<string, unknown> };

function collectPaths(node: unknown, out: string[] = []): string[] {
  if (node === null || typeof node !== "object") return out;
  const typed = node as OscNode;
  if (typeof typed.FULL_PATH === "string" && typed.TYPE === "T") out.push(typed.FULL_PATH);
  for (const child of Object.values(typed.CONTENTS ?? {})) collectPaths(child, out);
  return out;
}

/** OSC paths of the toggles in `keys` (default: all of them); throws unless each is found exactly once. */
export async function findHudTogglePaths(keys: readonly HudToggle[] = Object.keys(HUD_TOGGLES) as HudToggle[]): Promise<Partial<HudTogglePaths>> {
  const paths = collectPaths(await getOscTree());
  const result: Partial<HudTogglePaths> = {};
  for (const key of keys) {
    const suffix = HUD_TOGGLES[key];
    const matches = paths.filter((path) =>
      /^\/avatar\/parameters\/VF[^/]+_Extras\/Camera_Data_HUD\//.test(path) && path.endsWith(`/Camera_Data_HUD/${suffix}`),
    );
    if (matches.length !== 1) {
      throw new Error(
        `Expected one Camera_Data_HUD/${suffix} toggle in the OSC tree, found ${matches.length}. Is the avatar with the Camera Data HUD loaded?`,
      );
    }
    result[key] = matches[0]!;
  }
  return result;
}

/**
 * Turns on the HUD, Lidar Mode and (unless `skip`ped) Hide Self, returning the
 * previous values so they can be restored. Skipped toggles are left alone.
 */
export async function enableLidarToggles(
  skip: readonly HudToggle[] = [],
): Promise<{ paths: Partial<HudTogglePaths>; previous: Partial<Record<HudToggle, boolean>> }> {
  const keys = (Object.keys(HUD_TOGGLES) as HudToggle[]).filter((key) => !skip.includes(key));
  const paths = await findHudTogglePaths(keys);
  const previous: Partial<Record<HudToggle, boolean>> = {};
  for (const key of keys) {
    const path = paths[key]!;
    try {
      const value = await getParameter<unknown>(path);
      previous[key] = Array.isArray(value) ? Boolean(value[0]) : Boolean(value);
    } catch {
      // Unknown: not restored.
    }
    await setParameter(path, true);
  }
  return { paths, previous };
}

export async function restoreToggles(paths: Partial<HudTogglePaths>, previous: Partial<Record<HudToggle, boolean>>): Promise<void> {
  for (const key of Object.keys(paths) as HudToggle[]) {
    const value = previous[key];
    if (value !== undefined) await setParameter(paths[key]!, value);
  }
}
