import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import {
  toColmapCameraDefinition,
  worldToCameraPose,
  type FrameMetadata,
  type Quat,
  type Vec3,
} from "./extract-frames-to-colmap";
import { generateCameraPath, type PathGeneratorConfig } from "./pathGenerator";
import type { CameraPath, CameraPathPoint } from "./cameraPath.types";

const API_BASE_URL = "http://localhost:3000";
const OUTPUT_ROOT = "usercamera-path-captures";
// Set to a count to capture evenly spaced samples along the generated path; null captures every generated point.
const SAMPLE_PATH_POINTS: number | null = null;

const SAMPLE_360_POINTS: boolean = true;
const ROTATE_EVERY_OTHER_LAYER: boolean = true;
const EVERY_OTHER_LAYER_ROTATION_DEGREES = 45;
const ROTATE_EVERY_OTHER_POINT_IN_HEIGHT_LAYER: boolean = true;
const EVERY_OTHER_POINT_IN_HEIGHT_LAYER_ROTATION_DEGREES = [
  -EVERY_OTHER_LAYER_ROTATION_DEGREES / 2,
  0,
  EVERY_OTHER_LAYER_ROTATION_DEGREES / 2,
] as const;




// Path settings live here so each capture set is reproducible from this script.
const pathConfig = {
  heightLevelCount: 2,
  centerDistance: 1.65,
  pointsPerLevel: 4,
  totalPathTimeSeconds: 2.5,
  anchorPointCount: 0,
  playerLookTargetY: 1.45,
  cameraAtPlayerLookTargetY: true,
  levelSpacing: 0.75,
  doPlayerLook: "highOnly",
  aimOutwards: false,
} satisfies Partial<PathGeneratorConfig>;

type PathModifier = (path: readonly CameraPathPoint[]) => readonly CameraPathPoint[];

export type UserCameraPose = readonly [number, number, number, number, number, number];

function frameFilename(frameIndex: number): string {
  return `frame_${String(frameIndex + 1).padStart(6, "0")}.png`;
}

const CALIBRATION_POSE: UserCameraPose = [0, 0, 0, 0, 0, 0];
const CALIBRATION_ATTEMPTS = 5;
const HUD_CAPTURE_DELAY_MILLISECONDS = 10;

type OscQueryNode = {
  FULL_PATH?: unknown;
  TYPE?: unknown;
  CONTENTS?: object;
};

function findCameraDataHudTogglePaths(node: unknown): string[] {
  if (node === null || typeof node !== "object") return [];

  const typedNode = node as OscQueryNode;
  const matches = typeof typedNode.FULL_PATH === "string"
    && /^\/avatar\/parameters\/VF[^/]+_Extras\/Camera_Data_HUD\/Toggle$/.test(typedNode.FULL_PATH)
    && typedNode.TYPE === "T"
    ? [typedNode.FULL_PATH]
    : [];
  const children = typedNode.CONTENTS === undefined ? [] : Object.values(typedNode.CONTENTS);
  return matches.concat(children.flatMap(findCameraDataHudTogglePaths));
}

export async function findCameraDataHudTogglePath(): Promise<string> {
  const treeResponse = await fetch(`${API_BASE_URL}/osc`);
  if (!treeResponse.ok) {
    throw new Error(`Getting OSC parameters failed (${treeResponse.status} ${treeResponse.statusText}): ${await treeResponse.text()}`);
  }

  const paths = findCameraDataHudTogglePaths(await treeResponse.json());
  if (paths.length !== 1) {
    throw new Error(`Expected one Camera_Data_HUD toggle in the OSC tree, found ${paths.length}`);
  }
  const path = paths[0];
  if (path === undefined) {
    throw new Error("Camera_Data_HUD toggle path was unexpectedly absent");
  }
  return path;
}

export async function getParameter<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}/osc/${path.slice(1).split("/").map(encodeURIComponent).join("/")}`);
  if (!response.ok) {
    throw new Error(`Getting parameter at ${path} failed (${response.status} ${response.statusText}): ${await response.text()}`);
  }
  return await response.json() as T;
}

export async function setParameter<T>(path: string, value: T): Promise<void> {
  const paramSetResponse = await fetch(`${API_BASE_URL}/osc/${path.slice(1).split("/").map(encodeURIComponent).join("/")}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(value),
  });
  if (!paramSetResponse.ok) {
    throw new Error(`Setting parameter at ${path} to ${value} failed (${paramSetResponse.status} ${paramSetResponse.statusText}): ${await paramSetResponse.text()}`);
  }
}

export async function setCameraDataHud(path: string, enabled: boolean): Promise<void> {
  const parameter = path.slice(1).split("/").map(encodeURIComponent).join("/");
  const toggleResponse = await fetch(`${API_BASE_URL}/osc/${parameter}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(enabled),
  });
  if (!toggleResponse.ok) {
    throw new Error(`Setting Camera_Data_HUD to ${enabled} failed (${toggleResponse.status} ${toggleResponse.statusText}): ${await toggleResponse.text()}`);
  }
}

function validateCalibrationMetadata(metadata: FrameMetadata): void {
  const { fx: fxOrig, fy: fyOrig, cx, cy } = metadata.photoIntrinsics;
  const {fx: fx, fy: fy} = {fx: Math.abs(fxOrig), fy: Math.abs(fyOrig)};
  if (![fx, fy, cx, cy].every(Number.isFinite) || fx <= 0 || fy <= 0) {
    throw new Error("Calibration frame did not contain valid camera intrinsics");
  }
}

function isUserCameraPose(value: unknown): value is UserCameraPose {
  return Array.isArray(value)
    && value.length === 6
    && value.every((part) => typeof part === "number" && Number.isFinite(part));
}

export async function getCurrentPose(): Promise<UserCameraPose> {
  const response = await fetch(`${API_BASE_URL}/usercamera/pose`);
  if (!response.ok) {
    throw new Error(`Getting current pose failed (${response.status} ${response.statusText}): ${await response.text()}`);
  }

  const pose: unknown = await response.json();
  if (!isUserCameraPose(pose)) {
    throw new Error("Current pose response is not a six-element finite-number array");
  }
  return pose;
}

export async function setCurrentPose(pose: UserCameraPose): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/usercamera/pose`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(pose),
  });
  if (!response.ok) {
    throw new Error(`Setting current pose failed (${response.status} ${response.statusText}): ${await response.text()}`);
  }
}

function centerPath(path: readonly CameraPathPoint[], center: UserCameraPose): CameraPath {
  const [centerX, centerY, centerZ] = center;
  return path.map((point) => ({
    ...point,
    Position: {
      X: point.Position.X + centerX,
      Y: point.Position.Y + centerY,
      Z: point.Position.Z + centerZ,
    },
  }));
}
function interpolateEulerDegrees(start: number, end: number, amount: number): number {
  const delta = ((end - start + 540) % 360) - 180;
  return start + delta * amount;
}

function interpolatePathPoint(
  start: CameraPathPoint,
  end: CameraPathPoint,
  amount: number,
): CameraPathPoint {
  const interpolatedPoint: CameraPathPoint = {
    ...start,
    IsLocal: amount < 0.5 ? start.IsLocal : end.IsLocal,
    Position: {
      X: start.Position.X + (end.Position.X - start.Position.X) * amount,
      Y: start.Position.Y + (end.Position.Y - start.Position.Y) * amount,
      Z: start.Position.Z + (end.Position.Z - start.Position.Z) * amount,
    },
    Rotation: {
      X: interpolateEulerDegrees(start.Rotation.X, end.Rotation.X, amount),
      Y: interpolateEulerDegrees(start.Rotation.Y, end.Rotation.Y, amount),
      Z: interpolateEulerDegrees(start.Rotation.Z, end.Rotation.Z, amount),
    },
    Index: Math.round(start.Index + (end.Index - start.Index) * amount),
    PathIndex: Math.round(start.PathIndex + (end.PathIndex - start.PathIndex) * amount),
  };
  return interpolatedPoint;
}

function samplePath(path: readonly CameraPathPoint[], samplePointCount: number | null): CameraPath {
  if (samplePointCount !== null && (!Number.isSafeInteger(samplePointCount) || samplePointCount < 1)) {
    throw new Error("SAMPLE_PATH_POINTS must be null or a positive integer");
  }
  if (samplePointCount === null || path.length < 2) {
    return [...path];
  }
  if (samplePointCount === 1) {
    return [interpolatePathPoint(path[0]!, path[0]!, 0)];
  }

  const segmentLengths = path.slice(1).map((point, index) => {
    const previous = path[index]!.Position;
    return Math.hypot(point.Position.X - previous.X, point.Position.Y - previous.Y, point.Position.Z - previous.Z);
  });
  const totalLength = segmentLengths.reduce((sum, length) => sum + length, 0);

  if (totalLength === 0) {
    return Array.from({ length: samplePointCount }, (_, sampleIndex) => {
      const pointIndex = (sampleIndex * (path.length - 1)) / (samplePointCount - 1);
      const startIndex = Math.floor(pointIndex);
      return interpolatePathPoint(path[startIndex]!, path[Math.ceil(pointIndex)]!, pointIndex - startIndex);
    });
  }

  const sampledPath: CameraPath = [];
  let segmentIndex = 0;
  let distanceBeforeSegment = 0;
  for (let sampleIndex = 0; sampleIndex < samplePointCount; sampleIndex++) {
    const targetDistance = (sampleIndex * totalLength) / (samplePointCount - 1);
    while (
      segmentIndex < segmentLengths.length - 1 &&
      distanceBeforeSegment + segmentLengths[segmentIndex]! < targetDistance
    ) {
      distanceBeforeSegment += segmentLengths[segmentIndex]!;
      segmentIndex++;
    }
    const segmentLength = segmentLengths[segmentIndex]!;
    const amount = segmentLength === 0 ? 0 : (targetDistance - distanceBeforeSegment) / segmentLength;
    sampledPath.push(interpolatePathPoint(path[segmentIndex]!, path[segmentIndex + 1]!, amount));
  }
  return sampledPath;
}


function toUserCameraPose(point: CameraPathPoint): UserCameraPose {
  return [
    point.Position.X,
    point.Position.Y,
    point.Position.Z,
    point.Rotation.X,
    point.Rotation.Y,
    point.Rotation.Z,
  ];
}

export async function capturePose(pose: UserCameraPose): Promise<Blob> {
  const response = await fetch(`${API_BASE_URL}/usercamera/capture`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(pose),
  });

  if (!response.ok) {
    throw new Error(`Capture failed (${response.status} ${response.statusText}): ${await response.text()}`);
  }
  if (response.headers.get("content-type")?.split(";", 1)[0] !== "image/png") {
    throw new Error(`Capture returned ${response.headers.get("content-type") ?? "no content type"}, expected image/png`);
  }

  return response.blob();
}


export type BulkFrame = { index: number; contentType: string; image: Uint8Array; waitMs: number; encodeMs: number };

/**
 * Captures every pose in one request to /usercamera/capture/bulk and yields the frames in
 * order as they arrive. The API encodes each frame while the camera is already moving to the
 * next pose, so this is faster than one /usercamera/capture per pose. `format` "pam" gives
 * uncompressed images. Breaking out of the loop stops the capture.
 */
export async function* captureBulk(poses: readonly UserCameraPose[], format: "png" | "pam" = "png"): AsyncGenerator<BulkFrame> {
  const response = await fetch(`${API_BASE_URL}/usercamera/capture/bulk?format=${format}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(poses),
  });
  if (!response.ok) {
    throw new Error(`Bulk capture failed (${response.status} ${response.statusText}): ${await response.text()}`);
  }
  const reader = response.body!.getReader();
  const chunks: Uint8Array[] = [];
  let buffered = 0;
  // Exactly n bytes, copying each chunk once; null at a clean end of the stream.
  const take = async (n: number): Promise<Uint8Array | null> => {
    while (buffered < n) {
      const { value, done } = await reader.read();
      if (done) {
        if (buffered === 0) return null;
        throw new Error("Bulk capture stream ended in the middle of a frame");
      }
      chunks.push(value);
      buffered += value.length;
    }
    const out = new Uint8Array(n);
    for (let filled = 0; filled < n; ) {
      const chunk = chunks[0]!;
      const used = Math.min(chunk.length, n - filled);
      out.set(chunk.subarray(0, used), filled);
      filled += used;
      if (used === chunk.length) chunks.shift();
      else chunks[0] = chunk.subarray(used);
    }
    buffered -= n;
    return out;
  };
  try {
    let expected = 0;
    for (;;) {
      const prefix = await take(4);
      if (!prefix) break;
      const headerBytes = await take(new DataView(prefix.buffer).getUint32(0, true));
      const header = JSON.parse(new TextDecoder().decode(headerBytes!)) as Omit<BulkFrame, "image"> & { length: number; error?: string };
      if (header.error !== undefined) throw new Error(`Bulk capture failed at pose ${header.index}: ${header.error}`);
      const image = (await take(header.length))!;
      expected++;
      yield { index: header.index, contentType: header.contentType, image, waitMs: header.waitMs, encodeMs: header.encodeMs };
    }
    if (expected !== poses.length) throw new Error(`Bulk capture ended after ${expected} of ${poses.length} poses`);
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export async function captureCalibration(): Promise<FrameMetadata['photoIntrinsics']> {
  
  const capture = await capturePose(await getCurrentPose());
  const imageDimensions = await readPngDimensions(capture);
  
  const zoom = await getParameter<number>("/usercamera/Zoom");
  
  const fx = imageDimensions.width * zoom / 70;
  const fy = fx;
  
  
  return {
    cx: imageDimensions.width / 2,
    cy: imageDimensions.height / 2,
    fx,
    fy,
  };
}

async function readPngDimensions(data: Blob): Promise<{ width: number; height: number }> {
  const bytes = new Uint8Array(await data.arrayBuffer());
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (bytes.length < 24 || signature.some((value, index) => bytes[index] !== value)) {
    throw new Error(`Calibration capture is not a PNG`);
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = view.getUint32(16, false);
  const height = view.getUint32(20, false);
  if (width === 0 || height === 0) {
    throw new Error(`Calibration capture has invalid dimensions: ${width}x${height}`);
  }
  return { width, height };
}

function unityEulerDegreesToQuaternion(rotation: CameraPathPoint["Rotation"]): Quat {
  const x = rotation.X * Math.PI / 360;
  const y = rotation.Y * Math.PI / 360;
  const z = rotation.Z * Math.PI / 360;
  const sx = Math.sin(x);
  const cx = Math.cos(x);
  const sy = Math.sin(y);
  const cy = Math.cos(y);
  const sz = Math.sin(z);
  const cz = Math.cos(z);
  return {
    x: cy * sx * cz + sy * cx * sz,
    y: sy * cx * cz - cy * sx * sz,
    z: cy * cx * sz - sy * sx * cz,
    w: cy * cx * cz + sy * sx * sz,
  };
}

async function writeColmapProject(
  outputDirectory: string,
  path: readonly CameraPathPoint[],
  calibration: FrameMetadata['photoIntrinsics'],
): Promise<void> {
  const cameraDefinition = toColmapCameraDefinition(
    calibration.cx * 2,
    calibration.cy * 2,
    60,
    calibration,
  );
  const center: Vec3 = {
    x: path.reduce((sum, point) => sum + point.Position.X, 0) / path.length,
    y: Math.min(...path.map((point) => point.Position.Y)),
    z: path.reduce((sum, point) => sum + point.Position.Z, 0) / path.length,
  };
  const imagesLines = [
    "# Image list with two lines of data per image:",
    "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
    "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    `# Number of images: ${path.length}`,
  ];
  const debugRows: Array<Record<string, unknown>> = [];

  for (const [frameIndex, point] of path.entries()) {
    const cameraPositionWorld: Vec3 = {
      x: point.Position.X - center.x,
      y: -(point.Position.Y - center.y),
      z: point.Position.Z - center.z,
    };
    const cameraRotationWorld = unityEulerDegreesToQuaternion(point.Rotation);
    const { qcw, tcw } = worldToCameraPose(cameraPositionWorld, cameraRotationWorld);
    const filename = frameFilename(frameIndex);
    imagesLines.push([
      frameIndex + 1,
      qcw.w.toFixed(10),
      qcw.x.toFixed(10),
      qcw.y.toFixed(10),
      qcw.z.toFixed(10),
      tcw.x.toFixed(10),
      tcw.y.toFixed(10),
      tcw.z.toFixed(10),
      1,
      `images/${filename}`,
    ].join(" "));
    imagesLines.push("");
    debugRows.push({
      frame: filename,
      requestedPose: toUserCameraPose(point),
      photoPos: cameraPositionWorld,
      photoRot: cameraRotationWorld,
      photoIntrinsics: calibration,
      centerOffset: center,
      colmapWorldToCamera: { qcw, tcw },
    });
  }

  const camerasTxt = [
    "# Camera list with one line of data per camera:",
    "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
    "# Number of cameras: 1",
    `1 ${cameraDefinition}`,
    "",
  ].join("\n");
  const points3DTxt = [
    "# 3D point list with one line of data per point:",
    "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    "# Number of points: 1",
    "1 0 0 0 255 255 255 0",
    "",
  ].join("\n");
  await Promise.all([
    Bun.write(join(outputDirectory, "cameras.txt"), camerasTxt),
    Bun.write(join(outputDirectory, "images.txt"), `${imagesLines.join("\n")}\n`),
    Bun.write(join(outputDirectory, "points3D.txt"), points3DTxt),
    Bun.write(join(outputDirectory, "captured.decoded.json"), JSON.stringify(debugRows, null, 2)),
  ]);
}

async function main(): Promise<void> {
  // Read this before calibration moves the camera to the origin.
  const center = await getCurrentPose();
  const outputDirectory = join(OUTPUT_ROOT, new Date().toISOString().replaceAll(":", "-"));
  await mkdir(outputDirectory, { recursive: true });
  
  const calibration = await captureCalibration();
  
  const path = applyPathModifiers(
    multiplePath(pathConfig),
    (path) => centerPath(path, center),
    (path) => samplePath(path, SAMPLE_PATH_POINTS),
    (path) => rotateEveryOtherPointInHeightLayer(path, center),
    cubeFaceRotations,
    (path) => rotateEveryOtherLayer(path, center),
  );
  await Bun.write(join(outputDirectory, "path.json"), JSON.stringify(path, null, 2));
  await capturePathToColmap(outputDirectory, path, calibration, center);
}

// Decides, before each pose, whether to capture it, skip it, or stop capturing (keeping what was captured so far).
export type BeforePoseHook = (pathIndex: number, point: CameraPathPoint) => Promise<"capture" | "skip" | "stop">;

// Captures the selected poses of `path` as PNGs, then writes the COLMAP project.
// The camera pose is restored to `restorePose` afterwards, even if capturing fails.
export async function capturePathToColmap(
  outputDirectory: string,
  path: readonly CameraPathPoint[],
  calibration: FrameMetadata['photoIntrinsics'],
  restorePose: UserCameraPose,
  beforePose?: BeforePoseHook,
): Promise<void> {
  const imagesDirectory = join(outputDirectory, "images");
  await mkdir(imagesDirectory, { recursive: true });
  const capturedPath: CameraPathPoint[] = [];
  const heightCount = new Set(path.map((point) => point.Position.Y)).size;
  console.log(
    `Camera_Data_HUD is off; capturing ${path.length} poses across ${heightCount} heights to ${outputDirectory}`,
  );
  await setCurrentPose(toUserCameraPose(path[0]!)); // Set the initial pose before the loop to get the camera in the right spot
  await Bun.sleep(HUD_CAPTURE_DELAY_MILLISECONDS * 2);
  try {
    if (beforePose === undefined) {
      // Every pose is known up front: one bulk request, so each PNG is encoded while the
      // camera moves on to the next pose.
      for await (const frame of captureBulk(path.map(toUserCameraPose))) {
        const filename = frameFilename(capturedPath.length);
        await Bun.write(join(imagesDirectory, filename), frame.image);
        capturedPath.push(path[frame.index]!);
        console.log(`[frame ${frame.index + 1}/${path.length}] ${filename}`);
      }
    } else {
      for (const [pathIndex, point] of path.entries()) {
        const decision = await beforePose(pathIndex, point);
        if (decision === "stop") break;
        if (decision === "skip") continue;
        const filename = frameFilename(capturedPath.length);
        await Bun.write(join(imagesDirectory, filename), await capturePose(toUserCameraPose(point)));
        capturedPath.push(point);
        console.log(`[frame ${pathIndex + 1}/${path.length}] ${filename}`);
      }
    }
  } finally {
    await setCurrentPose(restorePose);
  }
  if (capturedPath.length === 0) {
    console.log("No frames captured; skipping the COLMAP project");
    return;
  }
  await writeColmapProject(outputDirectory, capturedPath, calibration);
}

function multiplePath(pathConfig: Partial<PathGeneratorConfig>): readonly CameraPathPoint[] {
  const distanceOffset = 1.25;
  const distanceOffsetCount = 1; // n * -distanceOffset to n * +distanceOffset
  const offsets = Array.from({ length: distanceOffsetCount * 2 + 1 }, (_, i) => (i - distanceOffsetCount) * distanceOffset);
  return offsets.flatMap((offset) => generateCameraPath({ ...pathConfig, centerDistance: pathConfig.centerDistance! + offset }));
}
function applyPathModifiers(
  path: readonly CameraPathPoint[],
  ...modifiers: readonly PathModifier[]
): readonly CameraPathPoint[] {
  return modifiers.reduce((result, modifier) => modifier(result), path);
}


function rotatePointAroundCenter(
  point: CameraPathPoint,
  center: UserCameraPose,
  rotationDegrees: number,
): CameraPathPoint {
  if (rotationDegrees === 0) return point;

  const [centerX, , centerZ] = center;
  const rotationRadians = (rotationDegrees * Math.PI) / 180;
  const cosRotation = Math.cos(rotationRadians);
  const sinRotation = Math.sin(rotationRadians);
  const offsetX = point.Position.X - centerX;
  const offsetZ = point.Position.Z - centerZ;

  return {
    ...point,
    Position: {
      ...point.Position,
      X: centerX + offsetX * cosRotation - offsetZ * sinRotation,
      Z: centerZ + offsetX * sinRotation + offsetZ * cosRotation,
    },
    Rotation: {
      ...point.Rotation,
      Y: point.Rotation.Y + rotationDegrees,
    },
  };
}

function rotateEveryOtherPointInHeightLayer(
  path: readonly CameraPathPoint[],
  center: UserCameraPose,
): readonly CameraPathPoint[] {
  if (!ROTATE_EVERY_OTHER_POINT_IN_HEIGHT_LAYER) return path;

  const pointIndexesByHeight = new Map<number, number>();
  return path.map((point) => {
    const pointIndex = pointIndexesByHeight.get(point.Position.Y) ?? 0;
    pointIndexesByHeight.set(point.Position.Y, pointIndex + 1);
    const rotationDegrees = EVERY_OTHER_POINT_IN_HEIGHT_LAYER_ROTATION_DEGREES[
      pointIndex % EVERY_OTHER_POINT_IN_HEIGHT_LAYER_ROTATION_DEGREES.length
    ]!;
    return rotatePointAroundCenter(point, center, rotationDegrees);
  });
}

function rotateEveryOtherLayer(
  path: readonly CameraPathPoint[],
  center: UserCameraPose,
): readonly CameraPathPoint[] {
  if (!ROTATE_EVERY_OTHER_LAYER) return path;

  const layerIndexes = new Map<number, number>();
  return path.map((point) => {
    const layerIndex = layerIndexes.get(point.Position.Y) ?? layerIndexes.size;
    layerIndexes.set(point.Position.Y, layerIndex);
    return rotatePointAroundCenter(
      point,
      center,
      layerIndex % 2 === 0 ? 0 : EVERY_OTHER_LAYER_ROTATION_DEGREES,
    );
  });
}


export const CUBE_FACE_ROTATIONS: readonly CameraPathPoint["Rotation"][] = [
  { X: 0, Y: 0, Z: 0 },
  { X: 0, Y: 90, Z: 0 },
  { X: 0, Y: 180, Z: 0 },
  { X: 0, Y: 270, Z: 0 },
  { X: -90, Y: 0, Z: 0 },
  { X: 90, Y: 0, Z: 0 },
];

function cubeFaceRotations(path: readonly CameraPathPoint[]): readonly CameraPathPoint[] {
  if (!SAMPLE_360_POINTS) return path;

  return path.flatMap((point) => {
    return CUBE_FACE_ROTATIONS.map((Rotation) => ({
      ...point,
      Rotation,
    }));
  });
}

if (import.meta.main) await main();