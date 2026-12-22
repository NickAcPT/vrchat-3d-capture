import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  decodeFrameMetadataStrip,
  decodeLidarFrame,
  extractMetadataStripRaw,
  isLidarReadable,
  LIDAR_MAX_AMBIGUOUS_FRACTION,
  lidarQuadrantIntrinsics,
  readRgb24,
  runOrThrow,
  toColmapCameraDefinition,
  worldToCameraPose,
  type LidarFrame,
  type RgbImage,
} from "../../extract-frames-to-colmap.ts";
import type { UserCameraPose } from "./api.ts";
import { scansRoot } from "./args.ts";
import { Coverage } from "./coverage.ts";
import { decodePool } from "./decode-pool.ts";
import { DEFAULT_EXPLORE_SETTINGS, SpaceMap, zoneRotation, type ExploreSettings, type Zone } from "./explore.ts";
import { DEG, length, rotate, sub, unityForward, type Quat, type Vec3 } from "./geometry.ts";
import { compressDepthMetersFile, DEFAULT_OUTPUT_SETTINGS, DEPTH_SCALES_NOTE, depthMetersFiles, readDepthMeters, rewriteDepthOutputs, skyMask, writeMask, type DepthScaleEntry, type OutputSettings } from "./outputs.ts";
import { addShot, combineMask, ignoredPixels, isSubjectZone, SubjectVolume } from "./subject-mask.ts";
import { DEFAULT_PANORAMA_SETTINGS, type PanoramaSettings } from "./plan.ts";
import { writeRoi, type RoiResult } from "./roi.ts";
import { DEFAULT_SKYBOX_SETTINGS, type SkyboxSettings } from "./skybox.ts";
import {
  DEFAULT_CLOUD_SETTINGS,
  VoxelCloud,
  writePly,
  writePoints3DTxt,
  type CaptureView,
  type CloudSettings,
  type Intrinsics,
} from "./pointcloud.ts";

const STATE_FILE = "world-scan.json";
/** In STATE_DIR: which shots the saved cloud and space map hold. */
const SAVED_SHOTS_FILE = "maps.json";
/** A job that leaves the saved maps lacking at most this many shots doesn't rewrite them. */
const MAX_UNSAVED_SHOTS = 24;
const STATE_DIR = ".world-scan";

export type HdrSettings = {
  /** Shoot every pose at each exposure in `brackets` and merge them into images_hdr/<name>.exr. */
  enabled: boolean;
  /** Stops from the camera's Exposure at the start of the job (always includes 0). */
  brackets: number[];
};

export const DEFAULT_HDR_SETTINGS: HdrSettings = { enabled: false, brackets: [-2, 0, 2] };

/** Sorted, distinct, sane EV offsets that include 0 (the shot the pose and depth come from). */
export function normalizeBrackets(brackets: readonly number[]): number[] {
  const kept = brackets.filter((v) => Number.isFinite(v) && Math.abs(v) <= 10).map((v) => Math.round(v * 100) / 100);
  return [...new Set([0, ...kept])].sort((a, b) => a - b);
}

export type ProjectSettings = {
  cloud: CloudSettings;
  explore: ExploreSettings;
  panorama: PanoramaSettings;
  hdr: HdrSettings;
  /** Where the skybox faces are shot from and how wide the stitched panorama is. */
  skybox: SkyboxSettings;
  /**
   * images/ format, depths/ encoding and sky masks (apply to new shots; `rewriteDepths`
   * redoes depths/ and masks/), and where the COLMAP output's origin is.
   */
  output: OutputSettings;
  /** Keep the full 2x2 capture PNGs in raw/ (large; not needed for rebuilds). */
  keepRaw: boolean;
  /** Leave the avatar's Hide Self toggle alone during jobs (it is turned on by default). */
  skipHideSelf: boolean;
};

export type StationKind = "360" | "single" | "explore";

export type Station = {
  id: number;
  kind: StationKind;
  /** Unity world position. */
  position: Vec3;
  createdAt: string;
  /**
   * Parallax Explore round: each shot was planned and taken from its own
   * position (`position` is the first one's), so the camera never stood
   * between the station and a shot.
   */
  views?: boolean;
};

export type CaptureRecord = {
  id: number;
  station: number;
  /** Relative to the project root, e.g. images/frame_000001.png. */
  image: string;
  requestedPose: UserCameraPose;
  photoPos: Vec3;
  photoRot: Quat;
  /** Intrinsics of the stored (quadrant) image. */
  k: Intrinsics;
  width: number;
  height: number;
  capturedAt: string;
  scale: DepthScaleEntry;
  rejectedFraction: number;
  /** HDR shots: the merged linear EXR (e.g. images_hdr/frame_000001.exr), in EV 0 units. */
  hdrImage?: string;
  /** HDR shots: the EV offsets that were merged (0 is `image`). */
  exposures?: number[];
};

export type ProjectState = {
  version: 1;
  name: string;
  slug: string;
  createdAt: string;
  settings: ProjectSettings;
  stations: Station[];
  captures: CaptureRecord[];
  /** Next capture id; ids of deleted shots are not reused. */
  nextCaptureId?: number;
  /** Unity-world point the last COLMAP export put at (0, 0, 0) (the viewer shows the scene relative to it). */
  originOffset?: Vec3;
  /** Settings the saved cloud / space map were built with (deleting subtracts only while they match). */
  mapSettings?: string;
  /** Include / exclude boxes for Explore. */
  zones?: Zone[];
  /**
   * masks/ was written for subject zones: which boxes (`key`), whether with the sky, and the
   * shots that have theirs. `true` in projects saved before that was kept.
   */
  subjectMasks?: true | { key: string; sky: boolean; done: number[] };
  /** Unity-world Y picked in the viewer as the floor: the COLMAP output's Y 0, whatever `output.origin` is. */
  floor?: number;
  /** Size of the last points3D export (after the point budget). */
  lastExport?: { points: number; voxelSize: number };
};

export type SubjectMaskResult = {
  /** Cells the people take up. */
  subject: number;
  written: number;
  /** Of those, the shots with anything ignored, and how much of them that is on average. */
  masked: number;
  fraction: number;
  /** Shots still without their mask, after a stop. */
  left: number;
};

/** The frame was not taken at the requested pose (the camera had not moved yet, or ignored the move). */
export class StaleFrameError extends Error {}

/** Most of the frame's depth can't be decoded (Lidar Mode off, or something odd in view). */
export class BadFrameError extends Error {}

/**
 * The frame has no Camera Data HUD at all. The HUD is a mesh on the avatar, so
 * it is not drawn when the avatar's bounds are outside the camera's view.
 */
export class HudMissingError extends Error {}

export function slugify(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
}

export function defaultSettings(): ProjectSettings {
  return {
    cloud: { ...DEFAULT_CLOUD_SETTINGS },
    explore: {
      ...DEFAULT_EXPLORE_SETTINGS,
      heightOffsets: [...DEFAULT_EXPLORE_SETTINGS.heightOffsets],
      viewHeights: [...DEFAULT_EXPLORE_SETTINGS.viewHeights],
    },
    panorama: { ...DEFAULT_PANORAMA_SETTINGS, heights: [...DEFAULT_PANORAMA_SETTINGS.heights] },
    hdr: { ...DEFAULT_HDR_SETTINGS, brackets: [...DEFAULT_HDR_SETTINGS.brackets] },
    output: { ...DEFAULT_OUTPUT_SETTINGS },
    skybox: { ...DEFAULT_SKYBOX_SETTINGS, position: [...DEFAULT_SKYBOX_SETTINGS.position] },
    keepRaw: false,
    skipHideSelf: false,
  };
}

export function listProjects(): Array<Pick<ProjectState, "name" | "slug" | "createdAt"> & { stations: number; captures: number }> {
  const root = scansRoot();
  if (!existsSync(root)) return [];
  const out = [];
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const file = join(root, entry.name, STATE_FILE);
    if (!existsSync(file)) continue;
    try {
      const state = JSON.parse(readFileSync(file, "utf8")) as ProjectState;
      out.push({ name: state.name, slug: state.slug, createdAt: state.createdAt, stations: state.stations.length, captures: state.captures.length });
    } catch {
      // Unreadable state file: not listed.
    }
  }
  return out.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

function frameName(id: number): string {
  return `frame_${String(id).padStart(6, "0")}`;
}

/** An extra exposure of one shot: the full 2x2 capture at `ev` stops from the EV 0 one. */
export type ExposureBracket = { ev: number; image: RgbImage };

/** raw/<name>_ev+2.png (kept only with keepRaw). */
function bracketRawFile(name: string, ev: number): string {
  return `raw/${name}_ev${ev > 0 ? "+" : ""}${ev}.png`;
}

type Progress = (done: number, total: number) => void;
type LoadedFrame = Pick<LidarFrame, "width" | "height" | "depth" | "normals" | "rgb">;

/** ffmpeg runs (PNG decodes) in flight at once when reading captures back. */
const LOAD_CONCURRENCY = Math.max(2, Math.min(16, navigator.hardwareConcurrency - 2));

let rawTempId = 0;

/**
 * Like readRgb24, but without blocking, so many can run at once. ffmpeg writes
 * to a temp file rather than a pipe: a pipe stalls ffmpeg whenever the main
 * thread is busy adding another frame to the cloud and isn't reading it.
 */
async function readRgb24Async(path: string, width: number, height: number): Promise<Buffer> {
  const out = join(tmpdir(), `world-scan-${process.pid}-${rawTempId++}.rgb`);
  try {
    const proc = Bun.spawn(
      ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", out],
      { stdout: "ignore", stderr: "pipe" },
    );
    const [err, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
    if (code !== 0) throw new Error(`ffmpeg failed reading ${path}: ${err.trim()}`);
    const data = readFileSync(out);
    if (data.byteLength !== width * height * 3) throw new Error(`Expected ${width}x${height} RGB from ${path}, got ${data.byteLength} bytes`);
    return data;
  } finally {
    rmSync(out, { force: true });
  }
}


export class Project {
  cloud: VoxelCloud;
  space: SpaceMap;
  /** The cloud / space map don't reflect the captures yet and need a rebuild (or catchUp, when `missing` has shots). */
  stale = false;
  /** Shots taken after the maps were last saved, and not in the loaded ones yet (the server stopped before saving). */
  missing: CaptureRecord[] = [];
  /** Shots in the maps on disk; null when those can't be added to and have to be written again. */
  private savedShots: ReadonlySet<number> | null = null;

  private constructor(
    readonly root: string,
    public state: ProjectState,
  ) {
    this.cloud = new VoxelCloud(state.settings.cloud.voxelSize);
    this.space = new SpaceMap(state.settings.explore.cellSize);
  }

  get slug(): string {
    return this.state.slug;
  }

  static create(name: string, slugInput?: string): Project {
    const slug = slugify(slugInput || name);
    if (!slug) throw new Error("Project name needs at least one letter or digit");
    const root = join(scansRoot(), slug);
    if (existsSync(root) && readdirSync(root).length > 0) {
      throw new Error(`${root} already exists and is not empty; pick another name`);
    }
    mkdirSync(join(root, STATE_DIR), { recursive: true });
    const project = new Project(root, {
      version: 1,
      name: name.trim() || slug,
      slug,
      createdAt: new Date().toISOString(),
      settings: defaultSettings(),
      stations: [],
      captures: [],
    });
    project.state.mapSettings = project.mapSettingsKey();
    project.saveState();
    return project;
  }

  static open(slug: string): Project {
    const root = join(scansRoot(), slug);
    const file = join(root, STATE_FILE);
    if (!existsSync(file)) throw new Error(`No world-scan project at ${root}`);
    const state = JSON.parse(readFileSync(file, "utf8")) as ProjectState;
    // Zones saved as yaw-only stored their rotation as a number.
    if (state.zones) state.zones = state.zones.map((z) => ({ ...z, rotation: zoneRotation(z.rotation) }));
    const defaults = defaultSettings();
    // Projects from before `output.origin` had a centerData switch (off = Unity's origin).
    const { centerData, ...saved } = (state.settings ?? {}) as Partial<ProjectSettings> & { centerData?: boolean };
    state.settings = {
      ...defaults,
      ...saved,
      cloud: { ...defaults.cloud, ...saved.cloud },
      explore: { ...defaults.explore, ...saved.explore },
      panorama: { ...defaults.panorama, ...saved.panorama },
      hdr: { ...defaults.hdr, ...saved.hdr },
      skybox: { ...defaults.skybox, ...saved.skybox },
      output: { ...defaults.output, ...(centerData === false ? { origin: "world" as const } : {}), ...saved.output },
    };
    const project = new Project(root, state);
    const cloudFile = join(root, STATE_DIR, "cloud.bin");
    const spaceFile = join(root, STATE_DIR, "space.bin");
    if (existsSync(cloudFile) && existsSync(spaceFile)) {
      const cloud = VoxelCloud.deserialize(readFileSync(cloudFile));
      const space = SpaceMap.deserialize(readFileSync(spaceFile));
      if (cloud.voxelSize === state.settings.cloud.voxelSize && space.cellSize === state.settings.explore.cellSize && space.hasViews) {
        const saved = project.readSavedShots();
        const taken = new Set(state.captures.map((c) => c.id));
        if (saved && [...saved].every((id) => taken.has(id))) {
          project.cloud = cloud;
          project.space = space;
          project.savedShots = saved;
          project.missing = state.captures.filter((c) => !saved.has(c.id));
          project.stale = project.missing.length > 0;
          return project;
        }
      }
    }
    // Saved maps are missing, from another version, built with other sizes, or hold shots since deleted:
    // the caller rebuilds them (server: as a job, so the UI shows progress).
    project.stale = state.captures.length > 0;
    return project;
  }

  saveState(): void {
    const file = join(this.root, STATE_FILE);
    const temp = `${file}.tmp`;
    writeFileSync(temp, JSON.stringify(this.state, null, 2));
    renameSync(temp, file);
  }

  /**
   * Writes the cloud and space map. Both are written whole (gigabytes for a big
   * scan), so this is not for after every few shots: shots are on disk as soon as
   * they are taken, and catchUp adds the ones a saved map lacks.
   */
  async saveMaps(): Promise<void> {
    const dir = join(this.root, STATE_DIR);
    mkdirSync(dir, { recursive: true });
    const shots = this.state.captures.map((c) => c.id);
    const files = [["cloud.bin", this.cloud.serialize()], ["space.bin", this.space.serialize()]] as const;
    for (const [name, bytes] of files) await Bun.write(join(dir, `${name}.tmp`), bytes);
    // Renamed only once complete; without its list of shots, a half-replaced pair is rebuilt.
    this.writeSavedShots(null);
    for (const [name] of files) renameSync(join(dir, `${name}.tmp`), join(dir, name));
    this.writeSavedShots(shots);
    this.savedShots = new Set(shots);
  }

  /** Saves the maps unless the saved ones lack only a few shots, which catchUp adds quickly. */
  private async saveMapsIfNeeded(): Promise<void> {
    const saved = this.savedShots;
    if (saved && this.state.captures.filter((c) => !saved.has(c.id)).length <= MAX_UNSAVED_SHOTS) return;
    await this.saveMaps();
  }

  /** Records which shots cloud.bin / space.bin hold (null: they are being replaced). */
  private writeSavedShots(shots: readonly number[] | null): void {
    const file = join(this.root, STATE_DIR, SAVED_SHOTS_FILE);
    writeFileSync(`${file}.tmp`, JSON.stringify({ shots }));
    renameSync(`${file}.tmp`, file);
  }

  private readSavedShots(): Set<number> | null {
    const file = join(this.root, STATE_DIR, SAVED_SHOTS_FILE);
    if (!existsSync(file)) {
      // Saved before this list was kept, when the maps were written after every round. Written
      // now, so shots taken from here on are known to be missing from them.
      const shots = this.state.captures.map((c) => c.id);
      this.writeSavedShots(shots);
      return new Set(shots);
    }
    try {
      const { shots } = JSON.parse(readFileSync(file, "utf8")) as { shots: number[] | null };
      return shots && new Set(shots);
    } catch {
      return null;
    }
  }

  /** Adds the `missing` shots to the loaded maps, from their files. */
  async catchUp(onProgress?: Progress): Promise<void> {
    try {
      await this.forEachFrame(this.missing, (frame, record) => this.integrate(frame, record, 1), onProgress);
    } catch {
      // Some may be in already, so trying again would add those twice.
      await this.rebuild(onProgress);
      return;
    }
    this.missing = [];
    this.stale = false;
  }

  addStation(kind: StationKind, position: Vec3, views = false): Station {
    const station: Station = {
      id: (this.state.stations.at(-1)?.id ?? 0) + 1,
      kind,
      position,
      createdAt: new Date().toISOString(),
      ...(views ? { views: true } : {}),
    };
    this.state.stations.push(station);
    this.saveState();
    return station;
  }

  stationPositions(): Vec3[] {
    return this.state.stations.map((s) => s.position);
  }

  /** Stations you placed and 360s: what reachable space is connected to (planned shots never are). */
  anchorPositions(): Vec3[] {
    return this.state.stations.filter((s) => !s.views).map((s) => s.position);
  }

  private coverageCache: { space: SpaceMap; key: string; coverage: Coverage } | null = null;

  /** How well the surfaces have been photographed; worked out again only when something it depends on changed. */
  coverage(): Coverage {
    const { viewHeights, maxRadius, viewDistance, clearance } = this.state.settings.explore;
    const zones = this.state.zones ?? [];
    const anchors = this.anchorPositions();
    const key = JSON.stringify([this.space.revision, viewHeights, maxRadius, viewDistance, clearance, zones, anchors]);
    if (this.coverageCache?.space !== this.space || this.coverageCache.key !== key) {
      const origin = this.stationPositions()[0] ?? { x: 0, y: 0, z: 0 };
      this.coverageCache = { space: this.space, key, coverage: new Coverage(this.space, anchors, origin, { viewHeights, maxRadius, viewDistance, clearance }, zones) };
    }
    return this.coverageCache.coverage;
  }

  /**
   * Decodes a capture (in a worker, so several can be in flight while the
   * camera keeps shooting), checks it was taken at the requested pose, writes the
   * COLMAP-workspace files for it and adds it to the point cloud and the space map.
   */
  async addCapture(capture: RgbImage, requestedPose: UserCameraPose, stationId: number, brackets: readonly ExposureBracket[] = []): Promise<CaptureRecord> {
    // Ids are never reused, so a deleted shot's files can't be mistaken for a new one.
    const id = Math.max(this.state.nextCaptureId ?? 1, (this.state.captures.at(-1)?.id ?? 0) + 1);
    this.state.nextCaptureId = id + 1;
    const name = frameName(id);
    const rawDir = join(this.root, "raw");
    const rawPath = join(rawDir, `${name}.png`);
    const rejectedPath = join(rawDir, "rejected", `${name}.png`);
    const keepRaw = this.state.settings.keepRaw;
    const output = this.state.settings.output;
    const image = `images/${name}.${output.imageFormat}`;
    const hdrImage = brackets.length ? `images_hdr/${name}.exr` : undefined;
    const bracketRaws = brackets.map((b) => ({ ev: b.ev, rawPath: join(this.root, bracketRawFile(name, b.ev)) }));
    const pixels = (i: RgbImage) => new Uint8Array(i.data.buffer, i.data.byteOffset, i.data.byteLength);
    let keepFiles = false;
    try {
      // The pixels are handed to the worker, not copied; nothing here uses them afterwards.
      const result = await decodePool.decode(
        {
          root: this.root,
          imagePath: join(this.root, image),
          pixels: pixels(capture),
          width: capture.width,
          height: capture.height,
          rejectedPath,
          ...(keepRaw ? { rawPath } : {}),
          ...(hdrImage
            ? {
                brackets: brackets.map((b, i) => ({ ev: b.ev, pixels: pixels(b.image), ...(keepRaw ? { rawPath: bracketRaws[i]!.rawPath } : {}) })),
                hdrPath: join(this.root, hdrImage),
              }
            : {}),
          output: { depthFormat: output.depthFormat, depthCutoff: output.depthCutoff, skyMask: output.skyMask },
        },
        [...new Set([capture, ...brackets.map((b) => b.image)].map((i) => i.data.buffer as ArrayBuffer))],
      );
      if (!result.ok) throw new Error(result.error);
      const { meta } = result;
      if (result.hudMissing) {
        throw new HudMissingError("No Camera Data HUD in this frame (the avatar was probably culled out of the camera's view)");
      }
      if (result.exposureError) throw new BadFrameError(result.exposureError);

      // The API returns the first frame after the move; check it really is from there.
      const p = meta.photoPos;
      const positionError = length(sub(p, { x: requestedPose[0], y: requestedPose[1], z: requestedPose[2] }));
      const forward = rotate(meta.photoRot, { x: 0, y: 0, z: 1 });
      const wanted = unityForward(requestedPose[3], requestedPose[4]);
      const angleError = Math.acos(Math.min(1, forward.x * wanted.x + forward.y * wanted.y + forward.z * wanted.z)) / DEG;
      if (!Number.isFinite(positionError) || positionError > 0.02 || !(angleError < 1)) {
        throw new StaleFrameError(
          `Frame was not taken at the requested pose (off by ${positionError.toFixed(3)} m, ${angleError.toFixed(2)} deg; ` +
            `camera was at ${[p.x, p.y, p.z].map((v) => v.toFixed(2)).join(", ")}). ` +
            "Is the camera free to move (not held, and accepting OSC poses)?",
        );
      }
      if (!isLidarReadable(result.ambiguousFraction, result.rejectedFraction)) {
        // The worker kept the frame so it can be inspected (codebook strip bottom-left, depth top-right).
        const kept = rejectedPath;
        const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
        const cause =
          result.ambiguousFraction > LIDAR_MAX_AMBIGUOUS_FRACTION
            ? "the codebook colours are squeezed together, so post-processing (bloom, tonemapping, colour grading, " +
              "a world post-process volume) is distorting the Lidar output, or Lidar Mode is off"
            : "the depth quadrant doesn't match the codebook: Lidar Mode is off, or something is drawn over the " +
              "depth quadrant (HUD, another camera overlay, bloom/blur/AA smearing the codes)";
        throw new BadFrameError(
          `Capture does not look like a Lidar Mode frame (${pct(result.rejectedFraction)} of depth pixels unreadable, ` +
            `${pct(result.ambiguousFraction)} of codebook colours merged): ${cause}. Frame kept at ${kept}.`,
        );
      }
      const record: CaptureRecord = {
        id,
        station: stationId,
        image,
        requestedPose,
        photoPos: meta.photoPos,
        photoRot: meta.photoRot,
        k: lidarQuadrantIntrinsics(meta.photoIntrinsics),
        width: result.width,
        height: result.height,
        capturedAt: new Date().toISOString(),
        scale: result.scale,
        rejectedFraction: result.rejectedFraction,
        ...(hdrImage ? { hdrImage, exposures: normalizeBrackets(brackets.map((b) => b.ev)) } : {}),
      };
      const asBuffer = (a: Uint8Array) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
      this.integrate(
        { width: result.width, height: result.height, rgb: asBuffer(result.rgb), normals: asBuffer(result.normals), depth: result.depth },
        record,
      );
      // Shots finish out of order when decoded in parallel; keep the list sorted by id.
      this.state.captures.push(record);
      this.state.captures.sort((a, b) => a.id - b.id);
      this.saveState();
      keepFiles = true;
      return record;
    } finally {
      if (!this.state.settings.keepRaw || !keepFiles) {
        for (const path of [rawPath, ...bracketRaws.map((b) => b.rawPath)]) rmSync(path, { force: true });
      }
      if (!keepFiles) {
        for (const file of [image, `depths/${name}.png`, ...depthMetersFiles(name), `normals/${name}.png`, `masks/${name}.png`, ...(hdrImage ? [hdrImage] : [])]) {
          rmSync(join(this.root, file), { force: true });
        }
      }
    }
  }

  /** Adds a capture to the cloud and space map (sign -1 takes exactly that back out). */
  private integrate(frame: LoadedFrame, record: CaptureRecord, sign: 1 | -1 = 1): void {
    const view: CaptureView = { photoPos: record.photoPos, photoRot: record.photoRot, k: record.k };
    if (sign > 0) this.cloud.addFrame(frame, view, this.state.settings.cloud);
    else this.cloud.removeFrame(frame, view, this.state.settings.cloud);
    const { rayStride, maxRayLength, viewDistance } = this.state.settings.explore;
    this.space.integrate(frame, view, rayStride, maxRayLength, viewDistance, sign);
    // Shots are taken up to parallaxOffset (+ height) away from the station, so the
    // depth rays never pass through the station itself. The camera was there, so
    // mark the way from the station to the shot free; otherwise Explore can't plan
    // any path out of the station.
    // (Parallax Explore shots were each taken from their own spot: nothing to carve.)
    const station = this.state.stations.find((s) => s.id === record.station);
    if (station && !station.views) this.space.carveSegment(station.position, record.photoPos, sign);
  }

  /** Files written for one capture, relative to the project root. */
  private captureFiles(record: CaptureRecord): string[] {
    const name = frameName(record.id);
    return [
      record.image,
      `depths/${name}.png`,
      ...depthMetersFiles(name),
      `normals/${name}.png`,
      `masks/${name}.png`,
      `raw/${name}.png`,
      `${STATE_DIR}/thumbs/${name}.jpg`,
      ...(record.hdrImage ? [record.hdrImage] : []),
      ...(record.exposures ?? []).filter((ev) => ev !== 0).map((ev) => bracketRawFile(name, ev)),
    ];
  }

  /**
   * Deletes the given shots (their image, depth, normal and raw files) and drops
   * stations left without any. The caller rebuilds the cloud and COLMAP files.
   * Returns the ids actually deleted.
   */
  deleteCaptures(ids: readonly number[]): number[] {
    const wanted = new Set(ids);
    const doomed = this.state.captures.filter((c) => wanted.has(c.id));
    if (doomed.length === 0) return [];
    const highestId = Math.max(...this.state.captures.map((c) => c.id));
    this.state.nextCaptureId = Math.max(this.state.nextCaptureId ?? 1, highestId + 1);
    for (const record of doomed) {
      for (const file of this.captureFiles(record)) rmSync(join(this.root, file), { force: true });
    }
    this.state.captures = this.state.captures.filter((c) => !wanted.has(c.id));
    const used = new Set(this.state.captures.map((c) => c.station));
    this.state.stations = this.state.stations.filter((s) => used.has(s.id));
    this.saveState();
    return doomed.map((c) => c.id);
  }

  captureImagePath(id: number): string | undefined {
    const record = this.state.captures.find((c) => c.id === id);
    return record && join(this.root, record.image);
  }

  /** A small JPEG of a shot's RGB image, cached under .world-scan/thumbs. */
  thumbnail(id: number): string | undefined {
    const record = this.state.captures.find((c) => c.id === id);
    if (!record) return undefined;
    const thumb = join(this.root, STATE_DIR, "thumbs", `${frameName(id)}.jpg`);
    if (!existsSync(thumb)) {
      mkdirSync(join(this.root, STATE_DIR, "thumbs"), { recursive: true });
      runOrThrow(
        "ffmpeg",
        ["-hide_banner", "-loglevel", "error", "-y", "-i", join(this.root, record.image), "-vf", "scale=240:-2", "-q:v", "5", thumb],
        false,
      );
    }
    return thumb;
  }

  /** Rebuilds the point cloud and space map from the decoded files on disk (after a settings change). */
  async rebuild(onProgress?: Progress): Promise<void> {
    const cloud = new VoxelCloud(this.state.settings.cloud.voxelSize);
    const space = new SpaceMap(this.state.settings.explore.cellSize);
    this.cloud = cloud;
    this.space = space;
    this.savedShots = null;
    this.missing = [];
    this.stale = true; // until every shot is in, so a failed rebuild isn't taken for a finished one
    await this.forEachFrame(this.state.captures, (frame, record) => this.integrate(frame, record, 1), onProgress);
    this.stale = false;
    this.state.mapSettings = this.mapSettingsKey();
  }

  /**
   * Deletes shots and takes them out of the cloud and space map. Their own files
   * are read and subtracted (both hold sums / counts, so this is exact), which
   * only costs as much as the shots being deleted; a full rebuild is the
   * fallback when the maps were built with other settings or a file is missing.
   */
  async removeCaptures(ids: readonly number[], onProgress?: Progress): Promise<{ deleted: number[]; rebuilt: boolean }> {
    const wanted = new Set(ids);
    const doomed = this.state.captures.filter((c) => wanted.has(c.id));
    let subtracted = false;
    if (this.missing.length) await this.catchUp(onProgress);
    if (doomed.length) this.savedShots = null; // the saved maps hold shots that are about to go
    if (!this.stale && this.state.mapSettings === this.mapSettingsKey()) {
      try {
        await this.forEachFrame(doomed, (frame, record) => this.integrate(frame, record, -1), onProgress);
        subtracted = true;
      } catch {
        // Partly subtracted maps are fixed by the rebuild below.
      }
    }
    const deleted = this.deleteCaptures(ids);
    if (!subtracted) await this.rebuild(onProgress);
    return { deleted, rebuilt: !subtracted };
  }

  /** Deletes a station and all its shots (also works for a station with none). */
  async removeStation(id: number, onProgress?: Progress): Promise<{ deleted: number[]; rebuilt: boolean }> {
    if (!this.state.stations.some((s) => s.id === id)) throw new Error(`No station ${id}`);
    const result = await this.removeCaptures(this.state.captures.filter((c) => c.station === id).map((c) => c.id), onProgress);
    this.state.stations = this.state.stations.filter((s) => s.id !== id);
    this.saveState();
    return result;
  }

  /** The settings the cloud and space map depend on; subtracting only matches when these haven't changed. */
  private mapSettingsKey(): string {
    const { cellSize, rayStride, maxRayLength, viewDistance } = this.state.settings.explore;
    return JSON.stringify({ cloud: { ...this.state.settings.cloud, maxPoints: undefined }, cellSize, rayStride, maxRayLength, viewDistance });
  }

  /**
   * Reads captures' RGB, normals and depth from disk, many at once, calling
   * `visit` (in order of arrival) for each. Reads run ahead of `visit` into a
   * small buffer, so the main thread (adding frames to the cloud) never waits
   * on ffmpeg and ffmpeg never waits on the main thread.
   */
  private async forEachFrame(records: readonly CaptureRecord[], visit: (frame: LoadedFrame, record: CaptureRecord) => void, onProgress?: Progress): Promise<void> {
    const maxBuffered = LOAD_CONCURRENCY * 2; // decoded frames are ~20 MB each
    const ready: Array<[LoadedFrame, CaptureRecord]> = [];
    let next = 0;
    let done = 0;
    let inFlight = 0;
    let failure: unknown = null;
    let wake: (() => void) | null = null;
    const pump = () => {
      while (failure === null && next < records.length && inFlight < LOAD_CONCURRENCY && inFlight + ready.length < maxBuffered) {
        const record = records[next++]!;
        inFlight++;
        this.loadFrame(record)
          .then((frame) => void ready.push([frame, record]), (error: unknown) => void (failure ??= error))
          .finally(() => {
            inFlight--;
            pump();
            wake?.();
          });
      }
    };
    pump();
    while (done < records.length) {
      if (failure !== null) throw failure;
      const item = ready.shift();
      if (!item) {
        await new Promise<void>((resolve) => (wake = resolve));
        wake = null;
        continue;
      }
      visit(item[0], item[1]);
      done++; // not inside onProgress?.(...): an optional call skips its arguments too
      onProgress?.(done, records.length);
      pump();
      // Let finished reads report in (and start the next ones) between frames.
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }

  private async loadFrame(record: CaptureRecord): Promise<LoadedFrame> {
    const name = frameName(record.id);
    const [rgb, normals] = await Promise.all([
      readRgb24Async(join(this.root, record.image), record.width, record.height),
      readRgb24Async(join(this.root, "normals", `${name}.png`), record.width, record.height),
    ]);
    const depth = readDepthMeters(join(this.root, "depth_m"), name);
    return { width: record.width, height: record.height, rgb, normals, depth };
  }

  /**
   * Rewrites every shot's depths/ PNG (and masks/ PNG when sky masks are on)
   * from its depth_m/ with the current output settings, e.g. after switching
   * between LichtFeld and Spirula depth. Updates the scales and scales.json.
   * `masks` false leaves masks/ alone, for a change that only affects depths/.
   */
  async rewriteDepths(onProgress?: Progress, masks = true): Promise<void> {
    const output = { ...this.state.settings.output };
    if (!masks) output.skyMask = false;
    const queue = [...this.state.captures];
    let done = 0;
    const worker = async () => {
      for (let record = queue.shift(); record; record = queue.shift()) {
        const name = frameName(record.id);
        const depth = readDepthMeters(join(this.root, "depth_m"), name);
        record.scale = await rewriteDepthOutputs(this.root, name, record.width, record.height, depth, output);
        onProgress?.(++done, this.state.captures.length);
      }
    };
    await Promise.all(Array.from({ length: LOAD_CONCURRENCY }, worker));
    this.saveState();
    mkdirSync(join(this.root, "depth_m"), { recursive: true });
    await Bun.write(join(this.root, "depth_m", "scales.json"), this.scalesJson());
  }

  /** Whether some shots' Spirula depths/ were written with another cutoff, e.g. before there was one. */
  get depthCutoffOutdated(): boolean {
    const { depthFormat, depthCutoff } = this.state.settings.output;
    return depthFormat === "spirula" && this.state.captures.some(({ scale }) => scale?.png16_linear_scale !== undefined && (scale.png16_max_depth ?? 0) !== depthCutoff);
  }

  /** Whether masks/ depends on subject zones, or did and has to be put back. */
  get needsSubjectMasks(): boolean {
    return this.state.subjectMasks !== undefined || (this.state.zones ?? []).some(isSubjectZone);
  }

  /** The subject zones' volumes and the shots already added to them, kept so a new shot only adds itself. */
  private subjects: { key: string; volumes: SubjectVolume[]; added: Set<number> } | null = null;

  /**
   * Writes masks/ PNGs: what later shots see through a subject zone's people is ignored (0), as
   * are people who moved in the shots they are in, and the sky is 128 instead of 0 when sky masks are on (see combineMask). Without subject
   * zones (any more), masks/ goes back to just the sky masks, or to nothing.
   *
   * Only shots without a mask for the current boxes get one, unless `all`. Later shots also
   * show more of what was there anyway, so `all` can make the older masks tighter.
   */
  async writeSubjectMasks(all: boolean, signal: AbortSignal, onProgress?: Progress): Promise<SubjectMaskResult> {
    const zones = (this.state.zones ?? []).filter(isSubjectZone);
    const captures = [...this.state.captures];
    const sky = this.state.settings.output.skyMask;
    const result: SubjectMaskResult = { subject: 0, written: 0, masked: 0, fraction: 0, left: 0 };
    if (zones.length === 0 && !sky) {
      for (const c of captures) rmSync(join(this.root, "masks", `${frameName(c.id)}.png`), { force: true });
      delete this.state.subjectMasks;
      this.subjects = null;
      this.saveState();
      return result;
    }
    const key = JSON.stringify(zones.map((z) => [z.subjectUntil, z.center, z.size, z.rotation, z.subjectMoved === true]));
    const before = this.state.subjectMasks;
    const ids = new Set(captures.map((c) => c.id));
    const done = new Set(!all && typeof before === "object" && before.key === key && before.sky === sky ? before.done.filter((id) => ids.has(id)) : []);
    const queue = captures.filter((c) => !done.has(c.id));
    if (queue.length === 0) return result;

    if (this.subjects?.key !== key || [...this.subjects.added].some((id) => !ids.has(id))) {
      this.subjects = { key, volumes: zones.map((z) => new SubjectVolume(z)), added: new Set() };
    }
    const { volumes, added } = this.subjects;
    const load = (c: CaptureRecord) => ({ width: c.width, height: c.height, depth: readDepthMeters(join(this.root, "depth_m"), frameName(c.id)) });
    const unread = volumes.length ? captures.filter((c) => !added.has(c.id)) : [];
    const total = unread.length + queue.length;
    let progress = 0;
    for (const c of unread) {
      if (signal.aborted) break;
      const frame = load(c);
      addShot(volumes, frame, c, c.id);
      added.add(c.id);
      onProgress?.(++progress, total);
      await new Promise<void>((resolve) => setImmediate(resolve)); // the server keeps answering
    }
    let pixels = 0;
    const worker = async () => {
      while (!signal.aborted) {
        const c = queue.shift();
        if (!c) break;
        const frame = load(c);
        const { ignored, count } = ignoredPixels(volumes, frame, c, c.id);
        const skyPixels = sky ? skyMask(frame.depth, c.width) : null;
        await writeMask(this.root, frameName(c.id), c.width, c.height, !zones.length && skyPixels ? skyPixels : combineMask(skyPixels, ignored));
        done.add(c.id);
        result.written++;
        if (count) result.masked++;
        pixels += count / ignored.length;
        onProgress?.(++progress, total);
        await new Promise<void>((resolve) => setImmediate(resolve));
      }
    };
    try {
      await Promise.all(Array.from({ length: LOAD_CONCURRENCY }, worker));
    } finally {
      // Shots that were not reached, or failed, stay out of `done`, so the next run does them.
      if (zones.length || done.size < captures.length) this.state.subjectMasks = { key, sky, done: [...done].sort((x, y) => x - y) };
      else delete this.state.subjectMasks;
      this.saveState();
    }
    result.subject = volumes.reduce((n, v) => n + v.count(), 0);
    result.fraction = result.masked ? pixels / result.masked : 0;
    result.left = captures.length - done.size;
    return result;
  }

  /**
   * Compresses the plain depth_m/<name>.npy of every shot to <name>.npy.zst
   * (each original is deleted only after its compressed copy reads back identical).
   */
  compressDepths(onProgress?: Progress): { files: number; before: number; after: number } {
    const dir = join(this.root, "depth_m");
    const total = { files: 0, before: 0, after: 0 };
    this.state.captures.forEach((record, i) => {
      const sizes = compressDepthMetersFile(dir, frameName(record.id));
      if (sizes) {
        total.files++;
        total.before += sizes.before;
        total.after += sizes.after;
      }
      onProgress?.(i + 1, this.state.captures.length);
    });
    return total;
  }

  /** depth_m/scales.json: how to read each frame's depths/ PNG. */
  private scalesJson(): string {
    const frames: Record<string, DepthScaleEntry> = {};
    for (const c of this.state.captures) frames[c.image.split("/").at(-1)!] = c.scale;
    return JSON.stringify({ note: DEPTH_SCALES_NOTE, frames }, null, 2);
  }

  /**
   * Height (Unity world Y) of the floor under `p`, from the point cloud: points
   * within FLOOR_RADIUS sideways, 5 cm to FLOOR_DEPTH below `p`, whose normal
   * points up. Their heights are binned (2 cm), and the highest bin that holds
   * a real surface (with its neighbours, at least 10 points and a quarter of the
   * busiest bin, so stray points don't count) wins: a table right under the shot
   * counts as its floor. Returns the weighted mean height around that bin, or
   * null when nothing up-facing was seen below.
   */
  floorBelow(p: Vec3): number | null {
    const FLOOR_RADIUS = 0.5;
    const FLOOR_DEPTH = 3;
    const BIN = 0.02;
    const bins = new Map<number, number>();
    this.cloud.forEach((q, _rgb, n) => {
      if (n.y < 0.8) return;
      const below = p.y - q.y;
      if (below < 0.05 || below > FLOOR_DEPTH || Math.hypot(q.x - p.x, q.z - p.z) > FLOOR_RADIUS) return;
      const b = Math.floor(q.y / BIN);
      bins.set(b, (bins.get(b) ?? 0) + 1);
    });
    const around = (b: number) => (bins.get(b - 1) ?? 0) + (bins.get(b) ?? 0) + (bins.get(b + 1) ?? 0);
    let busiest = 0;
    for (const b of bins.keys()) busiest = Math.max(busiest, around(b));
    let best: number | null = null;
    for (const b of bins.keys()) {
      if (around(b) >= Math.max(10, busiest * 0.25) && (best === null || b > best)) best = b;
    }
    if (best === null) return null;
    let sum = 0;
    let count = 0;
    for (let b = best - 1; b <= best + 1; b++) {
      const c = bins.get(b) ?? 0;
      sum += (b + 0.5) * BIN * c;
      count += c;
    }
    return sum / count;
  }

  /**
   * Height (Unity world Y) of the surface around a point picked on it: the
   * median height of the up-facing cloud points within FLOOR_PICK_RADIUS
   * sideways and FLOOR_PICK_HEIGHT up or down, so one stray or wall point
   * doesn't set it. `refined` is false when too few were found and the
   * picked point's own height is returned.
   */
  floorAt(p: Vec3): { y: number; refined: boolean; points: number } {
    const FLOOR_PICK_RADIUS = 0.3;
    const FLOOR_PICK_HEIGHT = 0.15;
    const heights: number[] = [];
    this.cloud.forEach((q, _rgb, n) => {
      if (n.y < 0.7 || Math.abs(q.y - p.y) > FLOOR_PICK_HEIGHT || Math.hypot(q.x - p.x, q.z - p.z) > FLOOR_PICK_RADIUS) return;
      heights.push(q.y);
    });
    if (heights.length < 5) return { y: p.y, refined: false, points: heights.length };
    heights.sort((a, b) => a - b);
    return { y: heights[Math.floor(heights.length / 2)]!, refined: true, points: heights.length };
  }

  /**
   * Offset subtracted from Unity-world positions before the Y flip, per
   * `output.origin`; a picked floor (`state.floor`) replaces its Y in every
   * mode. `floor` is the floor height found under the first shot (firstShot
   * without a picked floor only; null when none was found and its camera
   * height was used).
   */
  centerOffset(): { offset: Vec3; floor?: number | null } {
    const positions = this.state.captures.map((c) => c.photoPos);
    const mode = this.state.settings.output.origin;
    const picked = this.state.floor;
    if (mode === "world" || positions.length === 0) return { offset: { x: 0, y: picked ?? 0, z: 0 } };
    if (mode === "firstShot") {
      const first = positions[0]!; // captures are kept sorted by id
      if (picked !== undefined) return { offset: { x: first.x, y: picked, z: first.z } };
      const floor = this.floorBelow(first);
      return { offset: { x: first.x, y: floor ?? first.y, z: first.z }, floor };
    }
    return {
      offset: {
        x: positions.reduce((s, p) => s + p.x, 0) / positions.length,
        y: picked ?? Math.min(...positions.map((p) => p.y)),
        z: positions.reduce((s, p) => s + p.z, 0) / positions.length,
      },
    };
  }

  /** Writes cameras.txt, images.txt, points3D.txt/.ply and the side files, like extract-frames-to-colmap.ts. */
  async writeColmap(): Promise<{ images: number; points: number; voxelSize: number; fullPoints: number; origin: string; roi: RoiResult }> {
    const { offset, floor } = this.centerOffset();
    const toColmap = (p: Vec3): Vec3 => ({ x: p.x - offset.x, y: -(p.y - offset.y), z: p.z - offset.z });

    const cameraIds = new Map<string, number>();
    const cameraLines: string[] = [];
    const imagesLines = [
      "# Image list with two lines of data per image:",
      "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
      "#   POINTS2D[] as (X, Y, POINT3D_ID)",
      `# Number of images: ${this.state.captures.length}`,
    ];
    const debugRows: Array<Record<string, unknown>> = [];
    for (const capture of this.state.captures) {
      const definition = toColmapCameraDefinition(capture.width, capture.height, 60, capture.k);
      let cameraId = cameraIds.get(definition);
      if (cameraId === undefined) {
        cameraId = cameraLines.length + 1;
        cameraIds.set(definition, cameraId);
        cameraLines.push(`${cameraId} ${definition}`);
      }
      const position = toColmap(capture.photoPos);
      const { qcw, tcw } = worldToCameraPose(position, capture.photoRot);
      imagesLines.push(
        [
          capture.id,
          qcw.w.toFixed(10),
          qcw.x.toFixed(10),
          qcw.y.toFixed(10),
          qcw.z.toFixed(10),
          tcw.x.toFixed(10),
          tcw.y.toFixed(10),
          tcw.z.toFixed(10),
          cameraId,
          capture.image,
        ].join(" "),
        "",
      );
      const name = capture.image.split("/").at(-1)!;
      debugRows.push({
        frame: name,
        station: capture.station,
        requestedPose: capture.requestedPose,
        photoPos: capture.photoPos,
        photoRot: capture.photoRot,
        photoIntrinsics: capture.k,
        centerOffset: offset,
        origin: this.state.settings.output.origin,
        ...(floor !== undefined ? { originFloorFound: floor !== null } : {}),
        colmapWorldToCamera: { qcw, tcw },
        ...(capture.hdrImage ? { hdrImage: capture.hdrImage, exposuresEv: capture.exposures } : {}),
      });
    }
    const camerasTxt = [
      "# Camera list with one line of data per camera:",
      "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
      `# Number of cameras: ${cameraLines.length}`,
      ...cameraLines,
      "",
    ].join("\n");

    mkdirSync(join(this.root, "depth_m"), { recursive: true });
    const exported = this.cloud.withinBudget(this.state.settings.cloud.maxPoints);
    await Promise.all([
      Bun.write(join(this.root, "cameras.txt"), camerasTxt),
      Bun.write(join(this.root, "images.txt"), `${imagesLines.join("\n")}\n`),
      Bun.write(join(this.root, `${this.slug}.decoded.json`), JSON.stringify(debugRows, null, 2)),
      Bun.write(join(this.root, "depth_m", "scales.json"), this.scalesJson()),
      writePoints3DTxt(join(this.root, "points3D.txt"), exported, toColmap),
      writePly(join(this.root, "points3D.ply"), exported, toColmap),
    ]);
    await this.saveMapsIfNeeded();
    this.state.lastExport = { points: exported.size, voxelSize: exported.voxelSize };
    this.state.originOffset = offset;
    this.saveState();
    const roi = this.writeRoi();
    const mode = this.state.settings.output.origin;
    const at = `Unity (${[offset.x, offset.y, offset.z].map((v) => v.toFixed(3)).join(", ")})`;
    const origin =
      this.state.floor !== undefined
        ? `origin: ${mode === "world" ? "Unity's own X/Z" : mode === "centroid" ? "camera centroid in X/Z" : "first shot in X/Z"}, picked floor at Y 0 = ${at}`
        : mode === "world"
          ? "origin: Unity's own"
          : mode === "centroid"
            ? `origin: camera centroid, lowest camera at Y 0 = ${at}`
            : floor === null
              ? `origin: first shot; no floor found under it, so its camera height is Y 0 = ${at}`
              : `origin: first shot, floor under it at Y 0 (${((this.state.captures[0]!.photoPos.y - offset.y) * 100).toFixed(0)} cm below the camera) = ${at}`;
    return { images: this.state.captures.length, points: exported.size, voxelSize: exported.voxelSize, fullPoints: this.cloud.size, origin, roi };
  }

  /**
   * Writes the include zones as a Spirula region of interest (see roi.ts), in the last
   * export's frame. Before the first export there is no frame yet: the export writes it.
   */
  writeRoi(): RoiResult {
    if (!this.state.originOffset || !existsSync(join(this.root, "images.txt"))) return "none";
    return writeRoi(this.root, this.state.zones ?? [], this.state.originOffset);
  }

  /**
   * The Unity-world point shown as (0, 0, 0): the last export's, or (for a project
   * not exported since this was added) worked out now and kept until the next export.
   */
  originOffset(): Vec3 {
    if (!this.state.originOffset && this.state.captures.length && !this.stale) this.state.originOffset = this.centerOffset().offset;
    return this.state.originOffset ?? { x: 0, y: 0, z: 0 };
  }

  summary() {
    return {
      name: this.state.name,
      slug: this.slug,
      root: this.root,
      createdAt: this.state.createdAt,
      settings: this.state.settings,
      origin: this.originOffset(),
      zones: this.state.zones ?? [],
      floor: this.state.floor ?? null,
      stations: this.state.stations.map((s) => ({
        ...s,
        captures: this.state.captures.filter((c) => c.station === s.id).length,
      })),
      captures: this.state.captures.map((c) => ({
        id: c.id,
        station: c.station,
        photoPos: c.photoPos,
        photoRot: c.photoRot,
        image: c.image,
        pitch: c.requestedPose[3],
        yaw: c.requestedPose[4],
        capturedAt: c.capturedAt,
      })),
      points: this.cloud.size,
      exported: this.state.lastExport ?? null,
      space: { occupied: this.space.occupied.size, free: this.space.free.size, cellSize: this.space.cellSize },
    };
  }
}
