// Finds who a capture is of (for orbit.ts): with the world hidden, a Lidar Mode photo
// has depth only where there are avatars.
import { decodeFrameMetadataStrip, decodeLidarFrame, isLidarReadable, lidarQuadrantIntrinsics, STRIP_HEIGHT, STRIP_WIDTH, type FrameMetadata, type RgbImage, type Vec3 } from "../extract-frames-to-colmap";
import type { UserCameraPose } from "../capture-path-with-usercamera-pose";
import { cameraToUnity, cellFromKey, cellKey, cellOf, DEG, unityForward } from "../world-scan/src/geometry";
import { HALF_VIEW_HEIGHT, HALF_VIEW_WIDTH, inView } from "./view";

/** An upright cylinder around everyone in the capture. */
export type Subject = {
  x: number;
  z: number;
  halfWidth: number;
  bottom: number;
  top: number;
  /** Ground cells (GROUND_CELL_METERS, as cellKey(x, 0, z)) they are in, when they were seen. */
  people?: ReadonlySet<number>;
  /** Cells that others seen nearby are in, and how high up they reach there. */
  bystanders?: ReadonlyMap<number, number>;
};

type ProbeKind = "camera" | "above" | "side";
/** The surfaces in a photo taken at `pose`; null when there was none, or it was not readable. */
export type Look = (kind: ProbeKind, pose: UserCameraPose) => Promise<ProbePoint[] | null>;

/** For debugging: how a photo compares to all of them together. */
export type ProbeReport = {
  kind: ProbeKind;
  pose: UserCameraPose;
  failed?: true;
  /** Surfaces, and ground cells with something in them. */
  points?: number;
  cells?: number;
  /** Cells of the people found that it should show, and the middles of those it has nothing in or near. */
  inViewCells?: number;
  missing?: [number, number][];
};

// Smallest quadrant that still fits the metadata strip and the codebook unscaled.
const PROBE_MIN_WIDTH = 640;
const PROBE_MIN_HEIGHT = 360;

export const GROUND_CELL_METERS = 0.1;
const MIN_POINTS_PER_CELL = 2;
/** People with a gap smaller than this between them are captured together. */
const GROUP_GAP_METERS = 0.8;
const PROBE_HEIGHT_METERS = 6; // above the people, or more to have all of them in view
const PROBE_SIDE_METERS = 6;
/** Photos from above are from these sides in turn: at least MIN_ABOVE, until one shows nobody new. */
const ABOVE_YAWS = [0, 180, 90, 270, 45, 225, 135, 315];
const MIN_ABOVE = 3;
const MAX_FAILED_ABOVE = 3;
/** Photos from the side, turned this much from the one the camera is on. The rest are spares. */
const SIDE_TURNS = [0, 90, 180, 270];
const SIDE_PHOTOS = 2;
/** Photos to measure from are at least this far from anyone seen so far. */
const PROBE_CLEARANCE_METERS = 0.5;
/** This many ground cells that were empty before are someone new, rather than someone moving. */
const PERSON_CELLS = 5;
const SAME_PERSON_CELLS = 2;
/** Photos that lack this much of the people in view are logged. */
const MISSING_FRACTION = 0.1;
/** The player is kept in view when they are at most this far away. */
const PLAYER_REACH_METERS = 8;
const PLAYER_MARGIN_METERS = 0.5;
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

export type ProbePoint = Vec3 & { offAxis: number };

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
  if (!isLidarReadable(ambiguousFraction, rejectedPixels / depth.length)) throw new Error("Lidar Mode photos are unreadable here");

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

/** Ground cells with something in them, from one photo. */
function occupiedCells(points: readonly Vec3[]): Set<number> {
  const counts = new Map<number, number>();
  for (const p of points) {
    const key = groundCell(p);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return new Set([...counts].filter(([, n]) => n >= MIN_POINTS_PER_CELL).map(([key]) => key));
}

const groundCell = (p: { x: number; z: number }) => cellKey(cellOf(p.x, GROUND_CELL_METERS), 0, cellOf(p.z, GROUND_CELL_METERS));

/** The ones of `cells` that are connected to the one nearest `target`. */
export function groupCells(cells: ReadonlySet<number>, target: { x: number; z: number }): Set<number> {
  const left = new Set(cells);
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

/** Those of `cells` with none of `known` in or right around them: more than someone moving a little. */
function newCells(cells: ReadonlySet<number>, known: ReadonlySet<number>): number[] {
  return [...cells].filter((key) => {
    const { ix, iz } = cellFromKey(key);
    for (let dx = -SAME_PERSON_CELLS; dx <= SAME_PERSON_CELLS; dx++) {
      for (let dz = -SAME_PERSON_CELLS; dz <= SAME_PERSON_CELLS; dz++) if (known.has(cellKey(ix + dx, 0, iz + dz))) return false;
    }
    return true;
  });
}

const middle = (a: number, b: number) => (a + b) / 2;
function range(values: Iterable<number>): [number, number] {
  let [min, max] = [Infinity, -Infinity];
  for (const v of values) [min, max] = [Math.min(min, v), Math.max(max, v)];
  return [min, max];
}

type Seen = { kind: ProbeKind; pose: UserCameraPose; points: readonly Vec3[]; cells: ReadonlySet<number> };

/**
 * The subject from all the photos of it together: everyone connected to who is nearest `target`.
 * Someone only has to be in one of the photos, because VRChat can leave people out of some.
 */
function measure(photos: readonly Seen[], target: { x: number; z: number }): (Subject & { people: ReadonlySet<number> }) | null {
  const all = new Set(photos.flatMap(({ cells }) => [...cells]));
  const people = groupCells(all, target);
  if (people.size === 0) return null;
  const group: Vec3[] = [];
  const bystanders = new Map<number, number>();
  for (const { points } of photos) {
    for (const p of points) {
      const key = groundCell(p);
      if (people.has(key)) group.push(p);
      else if (all.has(key)) bystanders.set(key, Math.max(bystanders.get(key) ?? -Infinity, p.y));
    }
  }
  const x = middle(...range(group.map((p) => p.x)));
  const z = middle(...range(group.map((p) => p.z)));
  const halfWidth = range(group.map((p) => Math.hypot(p.x - x, p.z - z)))[1];
  const [bottom, top] = range(group.map((p) => p.y));
  return { x, z, halfWidth, bottom, top, people, bystanders };
}

/** Whether the camera would be in or right next to someone, who is then cut open or not drawn. */
function isClipping(pose: UserCameraPose, photos: readonly Seen[]): boolean {
  return photos.some(({ points }) => points.some((p) => Math.hypot(p.x - pose[0], p.y - pose[1], p.z - pose[2]) < PROBE_CLEARANCE_METERS));
}

/** A photo looking down on all of `radius` around the target, from above everyone's heads. */
function poseAbove(x: number, z: number, top: number, radius: number, yaw: number): UserCameraPose {
  const height = Math.max(PROBE_HEIGHT_METERS, radius / HALF_VIEW_HEIGHT);
  const down = unityForward(LOOK_DOWN_DEGREES, yaw);
  const along = height / -down.y; // along the view, so the target is in the middle
  return [x - down.x * along, top + height, z - down.z * along, LOOK_DOWN_DEGREES, yaw, 0];
}

/**
 * Who the camera is aimed at (or who is at `chosenCenter`), with everyone standing close to
 * them. Null when no avatar is in view there, or the photos of them failed. The world has to be
 * hidden, and is not needed for the photos this takes, so walls and ceilings are never in the
 * way of them.
 *
 * One photo is not enough: VRChat now and then draws one without some of the people in it, and
 * whoever links two others then splits the group. So it looks from above from several sides, until
 * a photo shows nobody new, each time far enough away for everyone found so far and whoever may
 * stand next to them. `player` is kept in view as well, as the HUD is not drawn without them.
 */
export async function findSubject(
  look: Look,
  cameraPose: UserCameraPose,
  chosenCenter: Vec3 | undefined,
  player: Vec3 | null,
  log: (message: string) => void,
): Promise<{ subject: Subject | null; probes: ProbeReport[] }> {
  const photos: Seen[] = [];
  const failures: ProbeReport[] = [];
  const take = async (kind: ProbeKind, pose: UserCameraPose): Promise<ProbePoint[] | null> => {
    const points = await look(kind, pose);
    if (points) photos.push({ kind, pose, points, cells: occupiedCells(points) });
    else failures.push({ kind, pose, failed: true });
    return points;
  };
  const nobody = () => ({ subject: null, probes: [...report(photos, new Set()), ...failures] });

  let target = chosenCenter;
  if (target === undefined) {
    const seen = await take("camera", cameraPose);
    if (!seen?.length) return nobody();
    target = seen.reduce((best, p) => (p.offAxis < best.offAxis ? p : best));
  }
  const { x: targetX, y: targetY, z: targetZ } = target;
  let subject = measure(photos, target);

  // Everyone found so far, room for someone next to them, and the player if they are around.
  const radiusAround = (x: number, z: number): number => {
    const toPlayer = player ? Math.hypot(player.x - x, player.z - z) + PLAYER_MARGIN_METERS : 0;
    return Math.max((subject?.halfWidth ?? 0) + GROUP_GAP_METERS + PLAYER_MARGIN_METERS, toPlayer <= PLAYER_REACH_METERS ? toPlayer : 0);
  };

  let above = 0;
  let failed = 0;
  let settled = false;
  for (const yaw of ABOVE_YAWS) {
    if (settled || failed === MAX_FAILED_ABOVE) break;
    const { x, z } = subject ?? { x: targetX, z: targetZ };
    const pose = poseAbove(x, z, Math.max(subject?.top ?? targetY, targetY), radiusAround(x, z), yaw);
    if (isClipping(pose, photos)) continue;
    const before = subject?.people ?? new Set<number>();
    if (!(await take("above", pose))) {
      failed++;
      continue;
    }
    above++;
    subject = measure(photos, target);
    settled = above >= MIN_ABOVE && subject !== null && newCells(subject.people, before).length < PERSON_CELLS;
  }
  if (!subject) {
    if (above) log("Nobody was in the photos from above");
    return nobody();
  }
  if (above === 0) log("Measuring from the camera's own photo instead of from above; whoever is outside of it is missed");
  else if (!settled) log(`Only ${above} photos from above worked out, or the last one still showed someone new: someone may be missing`);
  if (chosenCenter && Math.min(...[...subject.people].map(cellFromKey).map(({ ix, iz }) => Math.hypot((ix + 0.5) * GROUND_CELL_METERS - targetX, (iz + 0.5) * GROUND_CELL_METERS - targetZ))) > CHOSEN_CENTER_REACH_METERS) return nobody();

  // From the side the camera is on and around the corner, level: from above, the feet are out of sight.
  const cameraYaw = Math.atan2(subject.x - cameraPose[0], subject.z - cameraPose[2]) / DEG;
  let beside = 0;
  for (const turn of SIDE_TURNS) {
    if (beside === SIDE_PHOTOS) break;
    const { x, z, halfWidth, bottom, top } = subject;
    const yaw = (cameraYaw + turn + 360) % 360;
    const back = halfWidth + Math.max(PROBE_SIDE_METERS, radiusAround(x, z) / HALF_VIEW_WIDTH, (top - bottom) / HALF_VIEW_HEIGHT);
    const forward = unityForward(0, yaw);
    const pose: UserCameraPose = [x - forward.x * back, middle(bottom, top), z - forward.z * back, 0, yaw, 0];
    if (isClipping(pose, photos)) continue;
    beside++;
    if (await take("side", pose)) subject = measure(photos, target) ?? subject;
  }

  const probes = report(photos, subject.people);
  for (const { kind, missing, inViewCells } of probes) {
    if (kind === "above" && missing!.length >= Math.max(PERSON_CELLS, inViewCells! * MISSING_FRACTION)) {
      log(`A photo from above was missing people that others show (${Math.round((100 * missing!.length) / inViewCells!)}% of them); going by all the photos together`);
    }
  }
  return { subject, probes: [...probes, ...failures] };
}

/** What each photo showed of the people found in all of them. */
function report(photos: readonly Seen[], people: ReadonlySet<number>): ProbeReport[] {
  return photos.map(({ kind, pose, points, cells }) => {
    const y = range(points.map((p) => p.y))[0];
    const expected = new Set([...people].filter((key) => {
      const { ix, iz } = cellFromKey(key);
      return inView(pose, { x: (ix + 0.5) * GROUND_CELL_METERS, y, z: (iz + 0.5) * GROUND_CELL_METERS });
    }));
    return { kind, pose, points: points.length, cells: cells.size, inViewCells: expected.size, missing: newCells(expected, cells).map(cellMiddle) };
  });
}

/** Where a ground cell is, for people to read. */
export function cellMiddle(key: number): [number, number] {
  const { ix, iz } = cellFromKey(key);
  return [ix, iz].map((i) => Number(((i + 0.5) * GROUND_CELL_METERS).toFixed(2))) as [number, number];
}
