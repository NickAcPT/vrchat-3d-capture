// Path and capture for capture-rig-listener.ts: rings of Lidar Mode photos around people,
// saved as a world-scan project (opens in world-scan's UI, same files as its scans).
import { join } from "node:path";
import { decodeLidarAvatarRoot, type FrameMetadata, type RgbImage, type Vec3 } from "../extract-frames-to-colmap";
import { captureBulk, type UserCameraPose } from "../capture-path-with-usercamera-pose";
import { CaptureDebug } from "./debug";
import { cellMiddle, findSubject, LOOK_DOWN_DEGREES, probePoints, probeView, readMetadata, type Look, type Subject } from "./subject";
import { FLOOR_CLEARANCE_METERS, survey, Walls, type Spot } from "./walls";
import { enableLidarToggles, findHudTogglePaths, getParameter, getPose, parsePam, restoreToggles, setParameter, setPose } from "../world-scan/src/api";
import { scansRoot } from "../world-scan/src/args";
import { decodePool } from "../world-scan/src/decode-pool";
import { DEG, rotate, unityForward } from "../world-scan/src/geometry";
import { chooseLidarColours, getSoftColours, setSoftColours } from "../world-scan/src/lidar-colours";
import { Project } from "../world-scan/src/project";

const CAMERA_OPEN_TIMEOUT_MILLISECONDS = 60_000;

const CAMERA_MOVE_TIMEOUT_MILLISECONDS = 3000;

/** Shooting stops after this long with whatever it has. The toggles before it take 0.7 s more. */
const MAX_SHOOTING_MILLISECONDS = 4200;
/** Then, this long at most goes to the poses that repeated photos took the place of. */
const MAX_RETAKING_MILLISECONDS = 1500;
const RETAKE_ROUNDS = 3;
const TOGGLE_SETTLE_MILLISECONDS = 600; // as in world-scan

/** The camera's own switch for the world; avatars stay in view without it. */
const SHOW_WORLD = "/usercamera/Environment";
/** Keeps photos upright. VRChat ignores the roll in a pose: held in VR, the camera keeps its own. */
const LEVEL_ROLL = "/usercamera/AutoLevelRoll";
const LEVEL_TOLERANCE_DEGREES = 0.5;
const WORLD_SETTLE_MILLISECONDS = 150; // it was back in the next photo, 60 ms later

/**
 * A ring of photos around the subject. `height` and `aim` (where the photos are centred) are
 * fractions of the subject's height. `gap` is the distance from the subject's side, as a
 * fraction of the distance at which the subject fills the photo; "camera" is where the camera
 * was when the capture started, which no other ring is further away than.
 */
type Ring = { gap: number | "camera"; height: number; aim: number; count: number };

/**
 * Found by scoring paths on a dense scan of an avatar, alone and as two people side by side:
 * how many photos see each bit of the surface, from how different angles and how sharply.
 * Compared with even rings at the camera's distance, the best ones had far more photos from the
 * floor (under chins, arms, tails) and from above, and were closer.
 */
const RINGS: readonly Ring[] = [
  { gap: 0.85, height: 0.05, aim: 0.47, count: 18 },
  { gap: 0.4, height: 0.05, aim: 0.55, count: 6 },
  { gap: "camera", height: 0.6, aim: 0.5, count: 12 },
  { gap: 0.38, height: 0.8, aim: 0.8, count: 6 }, // faces
  { gap: 0.8, height: 1.05, aim: 0.54, count: 10 },
  { gap: 0.42, height: 1.4, aim: 0.58, count: 8 },
];
const PHOTOS_PER_PASS = RINGS.reduce((sum, ring) => sum + ring.count, 0);
/** Turns each ring relative to the one before, so their photos aren't all from the same sides. */
const RING_TURN = 0.382;
/**
 * The order photos are taken in: every 37th of a pass, wrapping around. It has no factor in
 * common with the 60 of them, so all get their turn, and stopping anywhere leaves the photos
 * spread over every side and height.
 */
const PHOTO_STRIDE = 37;
/**
 * One pass takes about as long as MAX_SHOOTING_MILLISECONDS. The second, halfway between the
 * first's photos, is for what is left. At most 120 x 25 MB = 3 GB in memory until saved.
 */
const PASSES = 2;

/** Half the photo's height and width at a distance of 1 (the camera's default zoom). */
const HALF_VIEW_HEIGHT = 0.4375;
const HALF_VIEW_WIDTH = 0.778;

const SURVEY_TIMEOUT_MILLISECONDS = 1000;
/** Poses this alike would be the same photo twice, once walls have pushed them together. */
const SAME_SPOT_METERS = 0.15;
const SAME_SPOT_DEGREES = 10;

/** Photos are at least this far from the subject's side (metres). */
const MIN_GAP_METERS = 0.3;
/** Avatars whose feet are this close to the height of the player's are on the same floor. */
const SAME_FLOOR_METERS = 0.5;

const MIN_DISTANCE_METERS = 0.1;
/** Assumed when no avatar is seen: size of the player, as a fraction of their eye height. */
const TOP_OF_HEAD = 1.15;
const PLAYER_HALF_WIDTH = 0.3;

type Photo = { pam: Uint8Array; pose: UserCameraPose };

/** The pose at `spot`, looking in the direction `yaw` at `aimUp` above the subject's feet. */
function poseAt({ x, z, bottom }: Subject, yaw: number, { radius, up }: Spot, aimUp: number): UserCameraPose {
  const from = unityForward(0, yaw);
  return [x - from.x * radius, bottom + up, z - from.z * radius, Math.atan2(up - aimUp, radius) / DEG, yaw, 0];
}

function sameSpot(a: UserCameraPose, b: UserCameraPose): boolean {
  const turn = Math.abs(((a[4] - b[4] + 540) % 360) - 180);
  return turn < SAME_SPOT_DEGREES && Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < SAME_SPOT_METERS;
}

/**
 * The photos to take, in order. `distance` is the camera's, from the subject's middle. Where
 * `walls` are in the way, or might be, photos are taken from in front of them, or not at all.
 */
export function subjectPoses(subject: Subject, distance: number, walls?: Walls): UserCameraPose[] {
  const { halfWidth, bottom, top } = subject;
  const size = top - bottom;
  const fit = Math.max(size / 2 / HALF_VIEW_HEIGHT, halfWidth / HALF_VIEW_WIDTH);
  const pass = (turn: number): (UserCameraPose | null)[] => {
    const poses = RINGS.flatMap(({ gap, height, aim, count }, ring) => {
      const wanted = gap === "camera" ? distance : Math.min(distance, halfWidth + gap * fit);
      const radius = Math.max(wanted, halfWidth + MIN_GAP_METERS);
      const up = Math.max(FLOOR_CLEARANCE_METERS, height * size);
      return Array.from({ length: count }, (_, i): UserCameraPose | null => {
        const yaw = (((i + turn + ring * RING_TURN) / count) * 360) % 360;
        const spot = walls ? walls.place(yaw, { radius, up }, aim * size) : { radius, up };
        return spot && poseAt(subject, yaw, spot, aim * size);
      });
    });
    return poses.map((_, i) => poses[(i * PHOTO_STRIDE) % PHOTOS_PER_PASS]!);
  };
  const poses = Array.from({ length: PASSES }, (_, i) => pass(i / PASSES)).flat();
  const kept: UserCameraPose[] = [];
  for (const pose of poses) if (pose && !(walls && kept.some((other) => sameSpot(pose, other)))) kept.push(pose);
  return kept;
}

/**
 * Looks around for where the cameras in `ideal` can go. `player` is where the player stands, and
 * null when unknown.
 */
async function findWalls(
  subject: Subject,
  startPose: UserCameraPose,
  ideal: readonly UserCameraPose[],
  player: Vec3 | null,
  signal: AbortSignal,
  log: (message: string) => void,
  debug: CaptureDebug,
): Promise<Walls> {
  const wanted = ideal.map(([x, y, z]) => ({ x, y, z }));
  const reach = Math.max(...wanted.map((p) => Math.hypot(p.x - subject.x, p.z - subject.z)));
  const walls = new Walls(subject, reach, Math.max(...wanted.map((p) => p.y)) - subject.bottom);
  const waist = player && { ...player, y: player.y + (await getParameter<number>("/avatar/eyeheight")) / 2 };
  const { photos, failed, unseen } = await survey(walls, subject, startPose, wanted, waist, async (pose) => {
    const image = await shootAt(pose, signal, () => {}, SURVEY_TIMEOUT_MILLISECONDS, debug);
    if (image) debug.photo("walls", pose, image);
    try {
      return image && probeView(image);
    } catch {
      return null; // not readable as Lidar Mode
    }
  });
  debug.data.walls = { photos, failed, unseen };
  if (photos === 0) throw new Error("could not look around for walls: all the photos for it failed");
  if (failed) log(`${failed} of the ${photos + failed} photos looking for walls failed`);
  if (unseen) log(`Could not see ${unseen} of the ${wanted.length} places for the camera: keeping it out of there`);
  return walls;
}

const FLOOR_BIN_METERS = 0.05;
const FLOOR_MIN_FRACTION = 0.05;

/**
 * Distance to the floor in a photo taken looking down, from how far below the camera each pixel
 * is. That is the furthest one that covers a fair part of the photo: whatever is being scanned
 * is usually in the way in the middle.
 */
export function floorDistance(depth: Float32Array): number | null {
  const bins = new Map<number, number>();
  let surfaces = 0;
  for (const d of depth) {
    if (!Number.isFinite(d)) continue;
    const bin = Math.floor(d / FLOOR_BIN_METERS);
    bins.set(bin, (bins.get(bin) ?? 0) + 1);
    surfaces++;
  }
  // Two bins at a time, so a floor on the line between two counts in full.
  const share = (bin: number) => ((bins.get(bin) ?? 0) + (bins.get(bin - 1) ?? 0)) / surfaces;
  const floor = [...bins.keys()].sort((a, b) => b - a).find((bin) => share(bin) >= FLOOR_MIN_FRACTION);
  if (floor === undefined) return null;
  const both = depth.filter((d) => d >= (floor - 1) * FLOOR_BIN_METERS && d < (floor + 1) * FLOOR_BIN_METERS);
  return both.sort()[both.length >> 1]!;
}

/** rig-20261216-013045 (local time): sorts by date and can't clash with a named scan. */
function projectName(): string {
  const now = new Date();
  const two = (v: number) => String(v).padStart(2, "0");
  return `rig-${now.getFullYear()}${two(now.getMonth() + 1)}${two(now.getDate())}-${two(now.getHours())}${two(now.getMinutes())}${two(now.getSeconds())}`;
}

/**
 * Waits for the user to open the camera if it is closed, which on desktop it always is when
 * Capture is pressed: the expressions menu closes it. Setting Mode over OSC is no help there.
 * VRChat then says the camera is open, but the stream stays where it was and ignores poses.
 */
async function waitForCamera(signal: AbortSignal, log: (message: string) => void): Promise<void> {
  const isClosed = async () => (await getParameter<number>("/usercamera/Mode")) === 0;
  if (!(await isClosed())) return;
  log("Open the camera to start the capture");
  const deadline = performance.now() + CAMERA_OPEN_TIMEOUT_MILLISECONDS;
  while (await isClosed()) {
    if (signal.aborted) throw new Error("stopped");
    if (performance.now() > deadline) throw new Error("the camera was not opened");
    await Bun.sleep(100);
  }
}

/** How far a photo is tilted to the side, in degrees. */
export function rollDegrees({ photoRot }: FrameMetadata): number {
  return Math.atan2(rotate(photoRot, { x: 1, y: 0, z: 0 }).y, rotate(photoRot, { x: 0, y: 1, z: 0 }).y) / DEG;
}

/** Whether a photo was taken at `pose`, according to its HUD. */
function isTakenAt({ photoPos: p, photoRot }: FrameMetadata, pose: UserCameraPose): boolean {
  const wanted = unityForward(pose[3], pose[4]);
  const forward = rotate(photoRot, { x: 0, y: 0, z: 1 });
  const aligned = forward.x * wanted.x + forward.y * wanted.y + forward.z * wanted.z > 0.999;
  return aligned && Math.hypot(p.x - pose[0], p.y - pose[1], p.z - pose[2]) < 0.02;
}

/**
 * Gives each photo the pose it was really taken at, and leaves out repeats. The API can only
 * tell from the picture changing that the camera has moved. One change too many and every photo
 * after it is of an earlier pose than the one asked for, so the order says nothing. The HUD does.
 * Photos from none of the `poses` keep theirs: adding them to the project says what is wrong.
 */
export function matchPoses<T extends { pose: UserCameraPose }>(
  photos: readonly T[],
  poses: readonly UserCameraPose[],
  metadata: (photo: T) => FrameMetadata,
): T[] {
  const taken = new Set<UserCameraPose>();
  return photos.flatMap((photo) => {
    let pose: UserCameraPose | undefined;
    try {
      const meta = metadata(photo);
      pose = poses.find((candidate) => isTakenAt(meta, candidate));
    } catch {
      // No readable HUD in it.
    }
    if (pose === undefined) return [photo];
    if (taken.has(pose)) return [];
    taken.add(pose);
    return [{ ...photo, pose }];
  });
}

/**
 * Shoots those of `poses` again that none of `photos` was taken at, and returns the photos that
 * now were. They can be late like the first ones, which leaves out others, so this goes on for a
 * few rounds, until `done`. Poses that have no HUD in view are among them, and fail again.
 */
export async function retakeLost<T extends { pose: UserCameraPose }>(
  photos: readonly T[],
  poses: readonly UserCameraPose[],
  metadata: (photo: T) => FrameMetadata,
  shoot: (poses: readonly UserCameraPose[]) => AsyncIterable<T>,
  done: () => boolean,
): Promise<T[]> {
  const lost = new Set(poses);
  const find = (photo: T): UserCameraPose | undefined => {
    try {
      const meta = metadata(photo);
      return [...lost].find((pose) => isTakenAt(meta, pose));
    } catch {
      return undefined; // no readable HUD in it
    }
  };
  for (const photo of photos) lost.delete(find(photo)!);
  const retaken: T[] = [];
  for (let round = 0; round < RETAKE_ROUNDS && lost.size > 0 && !done(); round++) {
    const before = lost.size;
    for await (const photo of shoot([...lost])) {
      const pose = find(photo);
      if (pose !== undefined) {
        lost.delete(pose);
        retaken.push({ ...photo, pose });
      }
      if (done()) break;
    }
    if (lost.size === before) break;
  }
  return retaken;
}

/**
 * Shoots `pose` until a frame really was taken there, and returns that one. Just after the
 * camera opens, frames can fail or still come from where it was before. Null when none was,
 * after logging what was wrong with the last one.
 */
async function shootAt(
  pose: UserCameraPose,
  signal: AbortSignal,
  log: (message: string) => void,
  timeout = CAMERA_MOVE_TIMEOUT_MILLISECONDS,
  debug?: CaptureDebug,
): Promise<RgbImage | null> {
  let problem = "no frame came";
  let rejected: RgbImage | undefined;
  const deadline = performance.now() + timeout;
  while (!signal.aborted && performance.now() < deadline) {
    try {
      for await (const frame of captureBulk([pose], "pam")) {
        const image = parsePam(frame.image);
        rejected = image;
        const meta = readMetadata(image);
        if (isTakenAt(meta, pose)) return image;
        const { x, y, z } = meta.photoPos;
        const forward = rotate(meta.photoRot, { x: 0, y: 0, z: 1 });
        const angles = [-Math.asin(Math.max(-1, Math.min(1, forward.y))) / DEG, Math.atan2(forward.x, forward.z) / DEG];
        problem = x === 0 && y === 0 && z === 0
          ? "its HUD is missing"
          : `its HUD says it was taken at ${[x, y, z].map((v) => v.toFixed(2)).join(", ")} (pitch ${angles[0]!.toFixed(2)}, yaw ${angles[1]!.toFixed(2)})`;
      }
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
    await Bun.sleep(50);
  }
  if (rejected) debug?.photo("photo", pose, rejected, problem);
  if (!signal.aborted) {
    const [x, y, z, pitch, yaw] = pose.map((v) => v.toFixed(2));
    log(`No photo from ${x}, ${y}, ${z} (pitch ${pitch}, yaw ${yaw}): ${problem}`);
  }
  return null;
}

/**
 * Where the player stands, from the avatar's HUD shader: the y is that of their feet. Any
 * frame has it, so the camera stays where it is. Null when the avatar has an older HUD.
 */
async function findPlayer(cameraPose: UserCameraPose, signal: AbortSignal, log: (message: string) => void): Promise<Vec3 | null> {
  const image = await shootAt(cameraPose, signal, log);
  if (image === null) throw new Error("the camera is not sending frames with the HUD in them (is it open?)");
  return decodeLidarAvatarRoot(image);
}

/** Looks down from `from`. Null when there is no floor to be seen. */
async function findFloor(from: Vec3, signal: AbortSignal, log: (message: string) => void): Promise<number | null> {
  const image = await shootAt([from.x, from.y, from.z, LOOK_DOWN_DEGREES, 0, 0], signal, log);
  if (image === null) return null;
  let below: Float32Array;
  try {
    below = Float32Array.from(probePoints(image), (p) => from.y - p.y);
  } catch {
    return null; // not readable as Lidar Mode
  }
  const distance = floorDistance(below);
  return distance === null ? null : from.y - distance;
}

/**
 * The subject when no avatar is in view of the camera (or at `chosenCenter`): whatever is at
 * `chosenCenter`, or else the player.
 */
async function assumeSubject(
  chosenCenter: Vec3 | undefined,
  player: Vec3 | null,
  camera: Vec3,
  signal: AbortSignal,
  log: (message: string) => void,
): Promise<Subject> {
  if (chosenCenter) {
    const floor = player?.y ?? (await findFloor(camera, signal, log));
    const half = floor !== null && chosenCenter.y > floor ? chosenCenter.y - floor : PLAYER_HALF_WIDTH;
    return { x: chosenCenter.x, z: chosenCenter.z, halfWidth: PLAYER_HALF_WIDTH, bottom: chosenCenter.y - half, top: chosenCenter.y + half };
  }
  if (player === null) throw new Error("no avatar in view of the camera; point it at who you want to capture");
  const height = TOP_OF_HEAD * (await getParameter<number>("/avatar/eyeheight"));
  return { x: player.x, z: player.z, halfWidth: PLAYER_HALF_WIDTH, bottom: player.y, top: player.y + height };
}

/**
 * How far away the camera is, for the rings: from the subject's middle, or if that is more, as far
 * from the outside of the group as it is from whoever is nearest. Next to a wide group, the first
 * can be less than the group's own width, which put every ring right up against people.
 */
export function ringDistance({ x, z, halfWidth, people }: Subject, camera: { x: number; z: number }): number {
  const fromMiddle = Math.hypot(camera.x - x, camera.z - z);
  if (!people?.size) return fromMiddle;
  const nearest = Math.min(...[...people].map(cellMiddle).map(([px, pz]) => Math.hypot(camera.x - px, camera.z - pz)));
  return Math.max(fromMiddle, halfWidth + nearest);
}

/**
 * Captures who the camera is aimed at when this starts and everyone standing close to them, or
 * who or what is at `chosenCenter`. One ring is as far away as the camera is, the others closer.
 *
 * Shoots the rings, then puts the HUD toggles, the world and the camera pose back. Only then
 * are the photos decoded and written (`saved`): doing it while shooting takes CPU from VRChat,
 * which cost a third of the photos. Until then they are in memory, about 25 MB each at 4K.
 *
 * What it went by is saved too (see debug.ts): in the project's rig-debug/, or when there is no
 * project because the capture failed, in rig-debug/<name>/ next to the projects.
 */
export async function captureOrbit(
  chosenCenter: Vec3 | undefined,
  signal: AbortSignal,
  logLine: (message: string) => void,
): Promise<{ saved: Promise<void> }> {
  const debug = new CaptureDebug();
  const log = debug.logTo(logLine);
  try {
    return await shootOrbit(chosenCenter, signal, log, debug);
  } catch (error) {
    if (debug.hasPhotos) {
      debug.data.error = error instanceof Error ? error.message : String(error);
      const dir = join(scansRoot(), "rig-debug", projectName());
      await debug.save(dir, log);
      log(`What it went by is in ${dir}`);
    }
    throw error;
  }
}

async function shootOrbit(
  chosenCenter: Vec3 | undefined,
  signal: AbortSignal,
  log: (message: string) => void,
  debug: CaptureDebug,
): Promise<{ saved: Promise<void> }> {
  await waitForCamera(signal, log);
  const startPose = await getPose();
  if (startPose.every((v) => v === 0)) throw new Error("no camera position yet; move the camera a little and try again");
  const camera: Vec3 = { x: startPose[0], y: startPose[1], z: startPose[2] };
  const started = performance.now();
  let subject: Subject | null = null;
  let poses: UserCameraPose[] = [];
  let photos: Photo[] = [];
  const metadata = ({ pam }: Photo): FrameMetadata => readMetadata(parsePam(pam));

  // Unlike world-scan, the avatar stays visible: it can be what is being scanned.
  const { hideSelf } = await findHudTogglePaths(["hideSelf"]);
  const wasHidden = (await getParameter<unknown>(hideSelf!)) === true;
  const worldWasShown = (await getParameter<unknown>(SHOW_WORLD)) === true;
  const wasLevel = (await getParameter<unknown>(LEVEL_ROLL)) === true;
  const softColours = await getSoftColours();
  const toggles = await enableLidarToggles(["hideSelf"]);
  try {
    if (!wasLevel) await setParameter(LEVEL_ROLL, true);
    if (wasHidden) await setParameter(hideSelf!, false);
    if (worldWasShown) await setParameter(SHOW_WORLD, false);
    await Bun.sleep(TOGGLE_SETTLE_MILLISECONDS);
    if (softColours !== undefined) await chooseLidarColours(softColours, () => shootAt(startPose, signal, log), log);
    const player = await findPlayer(startPose, signal, log);
    Object.assign(debug.data, { startPose, chosenCenter, player });
    const look: Look = async (kind, pose) => {
      const image = await shootAt(pose, signal, log, kind === "camera" ? undefined : SURVEY_TIMEOUT_MILLISECONDS, debug);
      if (image === null) return null;
      debug.photo(kind, pose, image);
      try {
        return probePoints(image);
      } catch (error) {
        if (kind === "camera") throw error;
        return null; // the other photos can do without it
      }
    };
    const { subject: seen, probes } = await findSubject(look, startPose, chosenCenter, player, log);
    subject = seen;
    debug.data.probes = probes;
    if (worldWasShown) {
      await setParameter(SHOW_WORLD, true);
      await Bun.sleep(WORLD_SETTLE_MILLISECONDS);
    }
    const found = subject !== null;
    subject ??= await assumeSubject(chosenCenter, player, camera, signal, log);
    // Feet can be a little in the floor or above it.
    if (player && Math.abs(subject.bottom - player.y) < SAME_FLOOR_METERS) subject.bottom = player.y;

    const distance = ringDistance(subject, camera);
    const { people, bystanders, ...size } = subject;
    debug.data.subject = { ...size, found, distance, people: [...(people ?? [])].map(cellMiddle), bystanders: [...(bystanders ?? [])].map(([key, top]) => [...cellMiddle(key), top]) };
    if (distance < MIN_DISTANCE_METERS) throw new Error(`the camera is only ${distance.toFixed(2)} m from the center; move it further away`);
    const who = found ? "who the camera is aimed at" : chosenCenter ? "the center" : "you, as if standing (no avatar was found in view of the camera, yours included)";
    log(
      `Capturing at ${distance.toFixed(2)} m around ${who}: ${(subject.halfWidth * 2).toFixed(2)} m wide, ` +
        `${(subject.top - subject.bottom).toFixed(2)} m tall at ${subject.x.toFixed(2)}, ${subject.bottom.toFixed(2)}, ${subject.z.toFixed(2)}`,
    );
    const ideal = subjectPoses(subject, distance);
    debug.data.idealPoses = ideal;
    const walls = await findWalls(subject, startPose, ideal, player, signal, log, debug);
    poses = subjectPoses(subject, distance, walls);
    debug.data.poses = poses;
    const moved = poses.filter((pose) => !ideal.some((other) => other.every((v, i) => v === pose[i]))).length;
    if (moved || poses.length < ideal.length) log(`Walls: moved ${moved} of ${ideal.length} photos out of them, left out ${ideal.length - poses.length}`);
    if (poses.length === 0) throw new Error("there is no room for the camera around them");
    const first = await shootAt(poses[0]!, signal, log);
    if (first === null) throw new Error("the camera is not following the path (is it open?)");
    const roll = rollDegrees(readMetadata(first));
    if (Math.abs(roll) > LEVEL_TOLERANCE_DEGREES) log(`The photos are tilted by ${roll.toFixed(1)} degrees: Auto Level Roll did not level the camera`);

    const shoot = async function* (wanted: readonly UserCameraPose[]): AsyncGenerator<Photo> {
      for await (const frame of captureBulk(wanted, "pam")) yield { pam: frame.image, pose: wanted[frame.index]! };
    };
    const deadline = performance.now() + MAX_SHOOTING_MILLISECONDS;
    for await (const photo of shoot(poses)) {
      photos.push(photo);
      if (signal.aborted || performance.now() > deadline) break;
    }
    const reached = poses.slice(0, photos.length); // the rest had no time, rather than being lost
    const shot = photos.length;
    photos = matchPoses(photos, poses, metadata);
    const repeats = shot - photos.length;
    if (repeats) {
      const retakeDeadline = performance.now() + MAX_RETAKING_MILLISECONDS;
      try {
        const retaken = await retakeLost(photos, reached, metadata, shoot, () => signal.aborted || performance.now() > retakeDeadline);
        photos.push(...retaken);
        log(`${repeats} photos were repeats (something moved before the camera did); took ${retaken.length} more of places they left out`);
      } catch (error) {
        log(`${repeats} photos were repeats, and retaking failed: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
  } finally {
    // One failing must not keep the others from being put back.
    const restored = await Promise.allSettled([
      restoreToggles(toggles.paths, toggles.previous),
      softColours === undefined ? undefined : setSoftColours(softColours),
      wasHidden ? setParameter(hideSelf!, true) : undefined,
      worldWasShown ? setParameter(SHOW_WORLD, true) : undefined,
      // In this order, or the pose would be levelled too.
      (wasLevel ? Promise.resolve() : setParameter(LEVEL_ROLL, false)).finally(() => setPose(startPose)),
    ]);
    for (const r of restored) if (r.status === "rejected") log(`Could not restore the camera: ${r.reason}`);
  }
  if (subject === null || photos.length === 0) throw new Error("No photos were taken");
  log(`Shot ${photos.length} photos in ${((performance.now() - started) / 1000).toFixed(1)} s, saving...`);
  const center = { x: subject.x, y: (subject.bottom + subject.top) / 2, z: subject.z };
  return { saved: save(photos, center, subject.bottom, log, debug) };
}

async function save(photos: Photo[], center: Vec3, floorY: number, log: (message: string) => void, debug: CaptureDebug): Promise<void> {
  const total = photos.length;
  const project = Project.create(projectName());
  project.state.settings.output.origin = "centroid"; // the rings' middle, not one of the photos
  project.state.floor = floorY; // Y 0 of the COLMAP files
  // "views": every photo has its own position, so the centre isn't taken for walkable space.
  const station = project.addStation("explore", center, true);

  const dropped: string[] = [];
  try {
    await addPhotos();
  } finally {
    await debug.save(join(project.root, "rig-debug"), log); // last, so the log is complete
  }

  async function addPhotos(): Promise<void> {
    const worker = async (): Promise<void> => {
      // Taken off the list so each photo's memory is freed once it is written.
      for (let photo = photos.shift(); photo; photo = photos.shift()) {
        try {
          await project.addCapture(parsePam(photo.pam), [...photo.pose], station.id);
        } catch (error) {
          dropped.push(error instanceof Error ? error.message : String(error));
        }
      }
    };
    await Promise.all(Array.from({ length: decodePool.size }, worker));

    for (const reason of new Set(dropped)) log(`Dropped a photo: ${reason}`);
    if (dropped.length === total) throw new Error(`None of the photos were usable (${project.root})`);
    const { images, points } = await project.writeColmap();
    log(`Saved ${images} photos and ${points} points to ${project.root}${dropped.length ? ` (${dropped.length} dropped)` : ""}`);
  }
}
