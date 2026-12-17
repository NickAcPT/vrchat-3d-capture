// Finds who a capture is of (for orbit.ts): with the world hidden, a Lidar Mode photo
// has depth only where there are avatars.
import { decodeFrameMetadataStrip, decodeLidarFrame, lidarQuadrantIntrinsics, STRIP_HEIGHT, STRIP_WIDTH, type FrameMetadata, type RgbImage, type Vec3 } from "../extract-frames-to-colmap";
import type { UserCameraPose } from "../capture-path-with-usercamera-pose";
import { cameraToUnity, cellFromKey, cellKey, cellOf, DEG, unityForward } from "../world-scan/src/geometry";

/** An upright cylinder around everyone in the capture. */
export type Subject = {
  x: number;
  z: number;
  halfWidth: number;
  bottom: number;
  top: number;
  /** Ground cells (GROUND_CELL_METERS, as cellKey(x, 0, z)) they are in, when they were seen. */
  people?: ReadonlySet<number>;
};

type Shoot = (pose: UserCameraPose) => Promise<RgbImage | null>;

// Smallest quadrant that still fits the metadata strip and the codebook unscaled.
const PROBE_MIN_WIDTH = 640;
const PROBE_MIN_HEIGHT = 360;

export const GROUND_CELL_METERS = 0.1;
const MIN_POINTS_PER_CELL = 2;
/** People with a gap smaller than this between them are captured together. */
const GROUP_GAP_METERS = 0.8;
const PROBE_HEIGHT_METERS = 6; // above who the camera is aimed at; sees 2.6 m to either side or more
const PROBE_SIDE_METERS = 6;
/**
 * Pitch for looking down. VRChat's camera stops at about 85 when asked for 89, and at exactly 90
 * the photo has neither what is below nor the HUD.
 */
export const LOOK_DOWN_DEGREES = 80;
/** A chosen center with nobody this near is of something else. */
const CHOSEN_CENTER_REACH_METERS = 1;

/** The HUD's metadata strip (bottom left). */
export function readMetadata({ data, width, height }: RgbImage): FrameMetadata {
  const out = Buffer.alloc(STRIP_WIDTH * STRIP_HEIGHT * 4, 255);
  for (let y = 0; y < STRIP_HEIGHT; y++) {
    for (let x = 0; x < STRIP_WIDTH; x++) {
      const from = ((height - STRIP_HEIGHT + y) * width + x) * 3;
      data.copy(out, (y * STRIP_WIDTH + x) * 4, from, from + 3);
    }
  }
  return decodeFrameMetadataStrip(out, "probe");
}

type ProbePoint = Vec3 & { offAxis: number };

/** How far off the points of directions with nothing in them are put. */
const SKY_METERS = 50;

/**
 * World positions of the surfaces in a photo, from every `step`th pixel: a full 4K frame takes
 * 0.6 s to decode. The smaller frame keeps the strip and codebook (bottom left) as they are.
 */
export function probePoints(image: RgbImage): ProbePoint[] {
  return probeView(image).surfaces;
}

/** `probePoints`, with where the photo was taken and which directions have nothing in them. */
export function probeView(image: RgbImage): { from: Vec3; surfaces: ProbePoint[]; sky: Vec3[] } {
  const { width, height, data } = image;
  const fullWidth = width >> 1;
  const fullHeight = height >> 1;
  const step = Math.max(1, Math.floor(Math.min(fullWidth / PROBE_MIN_WIDTH, fullHeight / PROBE_MIN_HEIGHT)));
  const qw = Math.floor(fullWidth / step);
  const qh = Math.floor(fullHeight / step);
  const small = Buffer.alloc(qw * qh * 4 * 3);
  for (let y = 0; y < qh; y++) {
    const from = ((height - qh + y) * width) * 3;
    data.copy(small, (qh + y) * qw * 2 * 3, from, from + qw * 3);
    for (let x = 0; x < qw; x++) {
      const depth = (y * step * width + fullWidth + x * step) * 3;
      data.copy(small, (y * qw * 2 + qw + x) * 3, depth, depth + 3);
      const normal = ((fullHeight + y * step) * width + fullWidth + x * step) * 3;
      data.copy(small, ((qh + y) * qw * 2 + qw + x) * 3, normal, normal + 3);
    }
  }
  const { depth, ambiguousFraction, rejectedPixels } = decodeLidarFrame({ data: small, width: qw * 2, height: qh * 2 });
  // Same test as world-scan's for a frame that isn't readable as Lidar Mode.
  if (ambiguousFraction > 0.5 || rejectedPixels > depth.length * 0.5) throw new Error("Lidar Mode photos are unreadable here");

  const { photoPos, photoRot, photoIntrinsics } = readMetadata(image);
  const k = lidarQuadrantIntrinsics(photoIntrinsics);
  const surfaces: ProbePoint[] = [];
  const sky: Vec3[] = [];
  for (let i = 0; i < depth.length; i++) {
    const z = depth[i]!;
    if (Number.isNaN(z)) continue; // unreadable
    const x = ((i % qw) * step + 0.5 - k.cx) / k.fx;
    const y = (Math.floor(i / qw) * step + 0.5 - k.cy) / k.fy;
    if (z === Infinity) sky.push(cameraToUnity(photoPos, photoRot, { x: x * SKY_METERS, y: y * SKY_METERS, z: SKY_METERS }));
    else surfaces.push({ ...cameraToUnity(photoPos, photoRot, { x: x * z, y: y * z, z }), offAxis: Math.hypot(x, y) });
  }
  return { from: photoPos, surfaces, sky };
}

/** Ground cells with someone in them that are connected to the one nearest `target`. */
export function groupCells(points: readonly Vec3[], target: { x: number; z: number }): Set<number> {
  const counts = new Map<number, number>();
  for (const p of points) {
    const key = cellKey(cellOf(p.x, GROUND_CELL_METERS), 0, cellOf(p.z, GROUND_CELL_METERS));
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const left = new Set([...counts].filter(([, n]) => n >= MIN_POINTS_PER_CELL).map(([key]) => key));
  const tx = cellOf(target.x, GROUND_CELL_METERS);
  const tz = cellOf(target.z, GROUND_CELL_METERS);
  let nearest: number | undefined;
  let nearestDistance = Infinity;
  for (const key of left) {
    const { ix, iz } = cellFromKey(key);
    const d = Math.hypot(ix - tx, iz - tz);
    if (d < nearestDistance) [nearest, nearestDistance] = [key, d];
  }
  if (nearest === undefined) return new Set();

  const reach = Math.ceil(GROUP_GAP_METERS / GROUND_CELL_METERS);
  const group = new Set([nearest]);
  left.delete(nearest);
  for (const key of group) {
    const { ix, iz } = cellFromKey(key);
    for (let dx = -reach; dx <= reach; dx++) {
      for (let dz = -reach; dz <= reach; dz++) {
        const other = cellKey(ix + dx, 0, iz + dz);
        if (Math.hypot(dx, dz) <= reach && left.delete(other)) group.add(other);
      }
    }
  }
  return group;
}

const middle = (a: number, b: number) => (a + b) / 2;
function range(values: number[]): [number, number] {
  let [min, max] = [Infinity, -Infinity];
  for (const v of values) [min, max] = [Math.min(min, v), Math.max(max, v)];
  return [min, max];
}

/**
 * The subject from just the photo of it at the camera: everyone connected to who is nearest
 * `target`. Only the sides facing the camera are in it, and nothing outside of the photo.
 */
export function subjectInView(seen: readonly Vec3[], target: { x: number; z: number }): Subject | null {
  const cells = groupCells(seen, target);
  const group = seen.filter((p) => cells.has(cellKey(cellOf(p.x, GROUND_CELL_METERS), 0, cellOf(p.z, GROUND_CELL_METERS))));
  if (group.length === 0) return null;
  const x = middle(...range(group.map((p) => p.x)));
  const z = middle(...range(group.map((p) => p.z)));
  const halfWidth = range(group.map((p) => Math.hypot(p.x - x, p.z - z)))[1];
  const [bottom, top] = range(group.map((p) => p.y));
  return { x, z, halfWidth, bottom, top, people: cells };
}

/**
 * Who the camera is aimed at (or who is at `chosenCenter`), with everyone standing close to
 * them. Null when no avatar is in view there, or the photos of them failed (which is logged). The world has to be hidden, and is not needed for
 * the other two photos this takes, so walls and ceilings are never in the way of them.
 */
export async function findSubject(shoot: Shoot, cameraPose: UserCameraPose, chosenCenter: Vec3 | undefined, log: (message: string) => void): Promise<Subject | null> {
  let target = chosenCenter;
  let inView: Subject | null = null;
  if (target === undefined) {
    const image = await shoot(cameraPose);
    const seen = image === null ? [] : probePoints(image);
    if (seen.length === 0) return null;
    target = seen.reduce((best, p) => (p.offAxis < best.offAxis ? p : best));
    inView = subjectInView(seen, target);
  }

  const down = unityForward(LOOK_DOWN_DEGREES, 0);
  const up = PROBE_HEIGHT_METERS / -down.y; // along the view, so the target is in the middle
  const above = await shoot([target.x - down.x * up, target.y + PROBE_HEIGHT_METERS, target.z - down.z * up, LOOK_DOWN_DEGREES, 0, 0]);
  const fromAbove = above === null ? [] : probePoints(above);
  const cells = groupCells(fromAbove, target);
  const inGroup = (p: Vec3) => cells.has(cellKey(cellOf(p.x, GROUND_CELL_METERS), 0, cellOf(p.z, GROUND_CELL_METERS)));
  const group = fromAbove.filter(inGroup);
  if (group.length === 0) {
    if (above !== null) log("Nobody was in the photo from above");
    if (inView) log("Measuring from the camera's own photo instead; whatever is outside of it is missed");
    return inView;
  }
  if (chosenCenter && Math.min(...[...cells].map(cellFromKey).map(({ ix, iz }) => Math.hypot((ix + 0.5) * GROUND_CELL_METERS - target.x, (iz + 0.5) * GROUND_CELL_METERS - target.z))) > CHOSEN_CENTER_REACH_METERS) return null;

  const x = middle(...range(group.map((p) => p.x)));
  const z = middle(...range(group.map((p) => p.z)));
  const halfWidth = range(group.map((p) => Math.hypot(p.x - x, p.z - z)))[1];

  // From the side the camera is on, and level: from above, the feet are out of sight.
  const yaw = Math.atan2(x - cameraPose[0], z - cameraPose[2]);
  const back = PROBE_SIDE_METERS + halfWidth;
  const beside = await shoot([x - Math.sin(yaw) * back, target.y, z - Math.cos(yaw) * back, 0, yaw / DEG, 0]);
  const fromSide = beside === null ? [] : probePoints(beside).filter(inGroup);
  const [bottom, top] = range([...group, ...fromSide].map((p) => p.y));
  return { x, z, halfWidth, bottom, top, people: cells };
}
