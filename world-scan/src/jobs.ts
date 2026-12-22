import { mkdir, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import { writeRawImage, type RgbImage } from "../../extract-frames-to-colmap.ts";
import {
  capture,
  enableLidarToggles,
  findHudTogglePaths,
  getExposure,
  getParameter,
  getPose,
  restoreToggles,
  setExposure,
  setParameter,
  setPose,
  type HudToggle,
  type HudTogglePaths,
  type UserCameraPose,
} from "./api.ts";
import { decodePool } from "./decode-pool.ts";
import { coverageAround } from "./coverage.ts";
import { chooseNextStation, describeRejects, ZoneRules, type RejectStats } from "./explore.ts";
import { unityForward } from "./geometry.ts";
import { chooseLidarColours, getSoftColours, setSoftColours } from "./lidar-colours.ts";
import { planViews, tourOrder, type AvoidView, type Fov, type PlannedView, type PlanStats, type PlanTarget } from "./parallax.ts";
import type { Vec3 } from "./geometry.ts";
import { panoramaOrientations, poseAt } from "./plan.ts";
import { SKYBOX_CAMERA_PARAMETERS, SKYBOX_FACES, stitchEquirect, type SkyboxFace } from "./skybox.ts";
import { BadFrameError, HudMissingError, normalizeBrackets, Project, StaleFrameError, type CaptureRecord, type ExposureBracket, type StationKind } from "./project.ts";
import { ROI_FILE, type RoiResult } from "./roi.ts";

export type JobKind = "360" | "single" | "explore" | "rebuild" | "delete" | "depths" | "export" | "skybox" | "masks" | "improve";

export type ScanEvent =
  | { type: "log"; level: "info" | "warn" | "error"; message: string; t: number }
  | { type: "job"; job: JobStatus | null; t: number }
  | { type: "project"; slug: string; t: number };

export type JobStatus = {
  kind: JobKind;
  slug: string;
  startedAt: number;
  progress: { done: number; total: number };
  message: string;
};

/** Jobs that add shots: those get their subject masks after them. */
const MASKS_AFTER: ReadonlySet<JobKind> = new Set(["360", "single", "explore", "improve"]);

const TOGGLE_SETTLE_MS = 600;
const CAPTURE_ATTEMPTS = 3;
/** Heights closer than this (metres) to one already shot at a station are skipped. */
const MIN_HEIGHT_GAP = 0.1;
/** A station stops after this many shots in a row fail even after retries. */
const MAX_FAILED_IN_A_ROW = 5;
/** "Shoot this better" plans again for the shots that didn't come out, at most this many times in all. */
const MAX_SPOT_ROUNDS = 3;

/** Errors that only spoil one shot; anything else (API down, decode crash) stops the job. */
function isShotError(error: unknown): boolean {
  return error instanceof HudMissingError || error instanceof StaleFrameError || error instanceof BadFrameError;
}

/** Runs one camera job at a time (the camera is a single shared resource). */
export class Scanner {
  job: JobStatus | null = null;
  private abort: AbortController | null = null;
  private listeners = new Set<(event: ScanEvent) => void>();

  on(listener: (event: ScanEvent) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private emit(event: ScanEvent): void {
    for (const listener of this.listeners) listener(event);
  }

  log(message: string, level: "info" | "warn" | "error" = "info"): void {
    console[level === "info" ? "log" : level](`[world-scan] ${message}`);
    this.emit({ type: "log", level, message, t: Date.now() });
  }

  private update(patch: Partial<JobStatus>): void {
    if (!this.job) return;
    Object.assign(this.job, patch);
    this.emit({ type: "job", job: { ...this.job }, t: Date.now() });
  }

  private masking = false;
  /** The boxes changed while a masks job ran. */
  private redoMasks = false;

  stop(): boolean {
    if (!this.abort) return false;
    this.abort.abort();
    this.log(this.masking ? "Stopping the masks..." : "Stopping after the current photo...", "warn");
    return true;
  }

  /** `masksAfter`: whether subject zones' masks/ need work once the job ends. */
  start(kind: JobKind, project: Project, run: (signal: AbortSignal) => Promise<void>, masksAfter = MASKS_AFTER.has(kind)): void {
    if (this.job) throw new Error(`A ${this.job.kind} job is already running for ${this.job.slug}`);
    if (project.stale && kind !== "rebuild" && kind !== "delete" && kind !== "depths" && kind !== "skybox" && kind !== "masks") {
      throw new Error("This project's point cloud and space map are out of date; rebuild them first (Rebuild cloud)");
    }
    this.abort = new AbortController();
    this.job = { kind, slug: project.slug, startedAt: Date.now(), progress: { done: 0, total: 0 }, message: "Starting" };
    this.emit({ type: "job", job: { ...this.job }, t: Date.now() });
    const signal = this.abort.signal;
    const logError = (error: unknown) => this.log(error instanceof Error ? error.message : String(error), "error");
    run(signal)
      .catch(logError)
      // After a failed or stopped job too: the shots it did take need their masks.
      .then(() => {
        // A depths job rewrites masks/ without the people (with sky masks on), so all of them are redone.
        if (!project.needsSubjectMasks || !masksAfter) return;
        // Its own signal: Stop ends the capture, and a second Stop the masks.
        this.abort = new AbortController();
        return this.writeMasks(project, kind === "depths", this.abort.signal);
      })
      .catch(logError)
      .finally(() => {
        this.job = null;
        this.abort = null;
        this.emit({ type: "job", job: null, t: Date.now() });
        this.emit({ type: "project", slug: project.slug, t: Date.now() });
      });
  }

  // --- camera session helpers ------------------------------------------------

  /**
   * Turns the Lidar toggles on for the duration of `body` (Hide Self only
   * without the project's skipHideSelf), then restores them and the camera pose.
   */
  private async withLidar<T>(project: Project, body: (startPose: UserCameraPose) => Promise<T>): Promise<T> {
    const startPose = await getPose();
    const skipHideSelf = project.state.settings.skipHideSelf;
    const toggles = await enableLidarToggles(skipHideSelf ? ["hideSelf"] : []);
    this.log(skipHideSelf ? "Camera Data HUD and Lidar Mode turned on (Hide Self left as it is)" : "Camera Data HUD, Lidar Mode and Hide Self turned on");
    await Bun.sleep(TOGGLE_SETTLE_MS);
    this.exposure = null;
    const softColours = await getSoftColours();
    try {
      if (softColours !== undefined) await chooseLidarColours(softColours, () => capture(startPose), (message) => this.log(message));
      return await body(startPose);
    } finally {
      try {
        await setPose(startPose);
        await restoreToggles(toggles.paths, toggles.previous);
        if (softColours !== undefined) await setSoftColours(softColours);
        // (Set by shootPose while body ran; the cast undoes TS narrowing from the reset above.)
        const exposure = this.exposure as Scanner["exposure"];
        if (exposure && exposure.current !== exposure.base) await setExposure(exposure.base);
        this.log(`Camera pose${exposure ? ", exposure" : ""} and HUD toggles restored`);
      } catch (error) {
        this.log(`Could not restore the camera: ${error instanceof Error ? error.message : String(error)}`, "warn");
      } finally {
        this.exposure = null;
      }
    }
  }

  /** The camera's Exposure when the job's first HDR shot started (EV 0), and what it is set to now. */
  private exposure: { base: number; current: number } | null = null;

  private async exposeAt(ev: number): Promise<void> {
    let exposure = this.exposure;
    if (!exposure) {
      const base = await getExposure();
      exposure = this.exposure = { base, current: base };
    }
    const value = exposure.base + ev;
    if (value === exposure.current) return;
    await setExposure(value);
    // Measured: the next capture already has the new exposure, so there is no settle delay.
    // The decode worker checks each bracket's brightness and retries the shot if it didn't apply.
    exposure.current = value;
  }

  /**
   * Shoots one pose: EV 0 first (it moves the camera, and its strip proves where the
   * frame was taken), then with HDR on, the other brackets from the same spot.
   */
  private async shootPose(project: Project, pose: UserCameraPose): Promise<{ image: RgbImage; brackets: ExposureBracket[] }> {
    const hdr = project.state.settings.hdr;
    if (!hdr.enabled) {
      if (this.exposure) await this.exposeAt(0); // HDR turned off mid-job
      return { image: await capture(pose), brackets: [] };
    }
    await this.exposeAt(0);
    const image = await capture(pose);
    const brackets: ExposureBracket[] = [];
    for (const ev of normalizeBrackets(hdr.brackets)) {
      if (ev === 0) continue;
      await this.exposeAt(ev);
      brackets.push({ ev, image: await capture(pose) });
    }
    return { image, brackets };
  }

  private async captureInto(project: Project, pose: UserCameraPose, stationId: number): Promise<void> {
    for (let attempt = 1; ; attempt++) {
      try {
        const { image, brackets } = await this.shootPose(project, pose);
        await project.addCapture(image, pose, stationId, brackets);
        this.emit({ type: "project", slug: project.slug, t: Date.now() });
        return;
      } catch (error) {
        if (!(error instanceof StaleFrameError || error instanceof BadFrameError) || attempt >= CAPTURE_ATTEMPTS) throw error;
        this.log(`${error.message} Retrying (${attempt}/${CAPTURE_ATTEMPTS - 1})`, "warn");
        await Bun.sleep(150 * attempt);
      }
    }
  }

  /**
   * Captures a full-sphere set of photos around `position`. Each shot's camera is
   * moved `parallaxOffset` metres along its own viewing direction, so overlapping
   * shots come from different optical centres (parallax for 3DGS) instead of
   * re-sampling the same rays. The camera keeps shooting while earlier shots are
   * decoded in workers. Returns false when stopped early.
   */
  private async capturePanorama(project: Project, kind: StationKind, position: Vec3, signal: AbortSignal, label: string): Promise<boolean> {
    const station = project.addStation(kind, position);
    const settings = project.state.settings.panorama;
    const heights = settings.heights.length ? [...new Set(settings.heights)] : [0];
    const shotPose = (h: number, pitch: number, yaw: number): UserCameraPose => {
      const f = unityForward(pitch, yaw);
      const r = Math.max(0, settings.parallaxOffset);
      return poseAt([position.x + f.x * r, position.y + h + f.y * r, position.z + f.z * r], pitch, yaw);
    };
    const describe = (h: number, pitch: number, yaw: number) =>
      `${heights.length > 1 ? `height ${h >= 0 ? "+" : ""}${h.toFixed(2)}, ` : ""}pitch ${pitch.toFixed(0)}, yaw ${yaw.toFixed(0)}`;

    // The first good capture gives the real intrinsics; plan the rest from it.
    const h0 = heights[0]!;
    let seedYaw: number | undefined;
    let lastSeedError: unknown = null;
    for (const yaw of [0, 90, 180, 270]) {
      if (signal.aborted) return false;
      try {
        await this.captureInto(project, shotPose(h0, 0, yaw), station.id);
        seedYaw = yaw;
        break;
      } catch (error) {
        if (!isShotError(error)) throw error;
        lastSeedError = error;
        this.log(`Skipped ${describe(h0, 0, yaw)}: ${(error as Error).message}`, "warn");
      }
    }
    if (seedYaw === undefined) {
      if (!(lastSeedError instanceof HudMissingError)) throw lastSeedError;
      throw new HudMissingError(
        "No horizontal shot from this spot had the Camera Data HUD. The avatar must be in view of the camera, " +
          "or its HUD renderer needs bounds large enough that it is never culled.",
      );
    }
    const record = project.state.captures.at(-1)!;
    const sphere = panoramaOrientations(record.k, record.width, record.height, settings);
    const total = sphere.length * heights.length;
    let done = 1;
    let skipped = 0;
    this.update({ progress: { done, total }, message: `${label}: ${done}/${total}` });

    type Shot = { h: number; pitch: number; yaw: number };
    const inFlight = new Set<Promise<void>>();
    const attempts = new Map<Shot, number>();
    let retry: Shot[] = [];
    let fatal: unknown = null;
    let failedInARow = 0;
    const maxInFlight = decodePool.size * 2;

    const shoot = async (o: Shot): Promise<void> => {
      const attempt = (attempts.get(o) ?? 0) + 1;
      attempts.set(o, attempt);
      const pose = shotPose(o.h, o.pitch, o.yaw);
      const { image, brackets } = await this.shootPose(project, pose); // the camera is serial; decoding is not
      const task = project.addCapture(image, pose, station.id, brackets).then(
        () => {
          done++;
          failedInARow = 0;
          this.update({ progress: { done, total }, message: `${label}: ${done}/${total}` });
          this.emit({ type: "project", slug: project.slug, t: Date.now() });
        },
        (error: unknown) => {
          if (error instanceof HudMissingError) {
            skipped++;
            done++;
            this.log(`Skipped ${describe(o.h, o.pitch, o.yaw)}: ${error.message}`, "warn");
          } else if ((error instanceof StaleFrameError || error instanceof BadFrameError) && attempt < CAPTURE_ATTEMPTS) {
            this.log(`${describe(o.h, o.pitch, o.yaw)}: ${error.message} Will retry.`, "warn");
            retry.push(o);
          } else if (error instanceof StaleFrameError || error instanceof BadFrameError) {
            // One shot that won't come out right shouldn't cost the rest of the station
            // (the other heights especially); only a run of them means something is wrong.
            skipped++;
            done++;
            failedInARow++;
            this.log(`Gave up on ${describe(o.h, o.pitch, o.yaw)} after ${attempt} tries: ${error.message}`, "warn");
            if (failedInARow >= MAX_FAILED_IN_A_ROW) {
              fatal ??= new Error(`${failedInARow} shots in a row failed; stopping. Last: ${error.message}`);
            }
          } else {
            fatal ??= error;
          }
        },
      );
      inFlight.add(task);
      void task.finally(() => inFlight.delete(task));
      if (inFlight.size >= maxInFlight) await Promise.race(inFlight);
    };

    // One height at a time, so the space map from the earlier ones shows where
    // the floor / ceiling is. A height that would go through a surface or into
    // an exclude zone is shortened to stop before it, never dropped (3DGS needs
    // the vertical parallax), unless it ends up on top of a height already shot.
    const fmt = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} m`;
    const shotHeights: number[] = [];
    for (const wanted of heights) {
      if (fatal || signal.aborted) break;
      let h = wanted;
      if (h !== h0) {
        h = this.clampHeight(project, position, h0, wanted);
        const taken = (v: number) => shotHeights.some((s) => Math.abs(s - v) < MIN_HEIGHT_GAP);
        if (taken(h)) {
          // No room that way (or it lands on a level already shot): try the other
          // way, then half the distance either way.
          const d = wanted - h0;
          for (const alt of [h0 - d, h0 + d / 2, h0 - d / 2]) {
            const v = this.clampHeight(project, position, h0, alt);
            if (!taken(v)) {
              this.log(`${label}: no room for height ${fmt(wanted)}, shooting at ${fmt(v)} instead`);
              h = v;
              break;
            }
          }
        }
        if (taken(h)) {
          this.log(`${label}: no room for height ${fmt(wanted)} in either direction, skipped`, "warn");
          done += sphere.length;
          this.update({ progress: { done, total }, message: `${label}: ${done}/${total}` });
          continue;
        } else if (Math.abs(h - wanted) > 1e-3 && Math.sign(h - h0) === Math.sign(wanted - h0)) {
          this.log(`${label}: height ${fmt(wanted)} shortened to ${fmt(h)} to stay clear of a surface`);
        }
      }
      shotHeights.push(h);
      let queue: Shot[] = sphere
        .filter((o) => !(h === h0 && o.pitch === 0 && Math.abs(o.yaw - seedYaw) < 1e-6))
        .map((o) => ({ h, ...o }));
      while (queue.length && !fatal && !signal.aborted) {
        for (const o of queue) {
          if (fatal || signal.aborted) break;
          await shoot(o);
        }
        await Promise.all(inFlight);
        queue = retry;
        retry = [];
        if (queue.length) await Bun.sleep(200);
      }
    }
    await Promise.all(inFlight);
    if (fatal) throw fatal;
    if (skipped > 0) this.log(`${label}: ${skipped} of ${total} shots were skipped (see warnings above)`, "warn");
    return !signal.aborted;
  }

  /**
   * The furthest offset from h0 towards `wanted` that keeps the camera (plus
   * its up/down parallax shots) clear of seen surfaces and exclude zones.
   */
  private clampHeight(project: Project, position: Vec3, h0: number, wanted: number): number {
    const zones = new ZoneRules(project.state.zones ?? []);
    const startBlocked = zones.blocked({ ...position, y: position.y + h0 });
    const dir = Math.sign(wanted - h0);
    // Clearance ahead of the camera: half a cell for the grid's coarseness, plus the
    // vertical parallax offset the straight up/down shots move by.
    const margin = project.space.cellSize * 0.5 + Math.max(0, project.state.settings.panorama.parallaxOffset);
    const step = project.space.cellSize * 0.25;
    const blocked = (h: number) => {
      const p = { x: position.x, y: position.y + h, z: position.z };
      return project.space.isOccupied(p) || (!startBlocked && zones.blocked(p));
    };
    let safe = h0;
    for (let h = h0 + dir * step; dir * (h - wanted) <= 1e-9; h += dir * step) {
      // Everything from h up to h + margin must be clear.
      let clear = true;
      for (let m = 0; m <= margin + 1e-9; m += step) if (blocked(h + dir * m)) clear = false;
      if (!clear) break;
      safe = h;
    }
    // The loop stops on step boundaries; take the exact target when it is clear.
    if (safe !== wanted && dir * (wanted - safe) < step) {
      let clear = true;
      for (let m = 0; m <= margin + 1e-9; m += step) if (blocked(wanted + dir * m)) clear = false;
      if (clear) safe = wanted;
    }
    return safe;
  }

  private async finish(project: Project): Promise<void> {
    this.update({ message: "Writing COLMAP workspace" });
    const { images, points, voxelSize, fullPoints, origin, roi } = await project.writeColmap();
    const merged = points < fullPoints ? ` (merged from ${fullPoints.toLocaleString()} at ${(voxelSize * 100).toFixed(1)} cm spacing to fit the point budget)` : "";
    this.log(`Wrote ${images} images and ${points.toLocaleString()} points${merged} to ${project.root}; ${origin}`);
    this.logRoi(roi);
  }

  /** Says what happened to the Spirula region (roi.ts), when anything did. */
  logRoi(result: RoiResult): void {
    if (result === "written") this.log(`Wrote the "only explore here" boxes to ${ROI_FILE}, for Spirula's region of interest`);
    else if (result === "removed") this.log(`No "only explore here" boxes left: removed ${ROI_FILE}`);
    else if (result === "kept") this.log(`${ROI_FILE} was edited outside world-scan, so it was left as it is; delete it to get the boxes again`, "warn");
  }

  // --- jobs -----------------------------------------------------------------------

  run360(project: Project, position?: Vec3): void {
    this.start("360", project, async (signal) => {
      await this.withLidar(project, async (startPose) => {
        const at = position ?? { x: startPose[0], y: startPose[1], z: startPose[2] };
        this.log(`360 capture at (${at.x.toFixed(2)}, ${at.y.toFixed(2)}, ${at.z.toFixed(2)})`);
        try {
          await this.capturePanorama(project, "360", at, signal, "360");
        } finally {
          await this.finish(project);
        }
      });
    });
  }

  runSingle(project: Project): void {
    this.start("single", project, async () => {
      await this.withLidar(project, async (startPose) => {
        const station = project.addStation("single", { x: startPose[0], y: startPose[1], z: startPose[2] });
        this.update({ progress: { done: 0, total: 1 }, message: "Photo" });
        try {
          await this.captureInto(project, startPose, station.id);
          this.update({ progress: { done: 1, total: 1 } });
        } finally {
          await this.finish(project);
        }
      });
    });
  }

  runExplore(project: Project): void {
    this.start("explore", project, async (signal) => {
      await this.withLidar(project, async (startPose) => {
        const settings = project.state.settings.explore;
        try {
          if (project.state.stations.length === 0) {
            this.log("EXPERIMENTAL explore: no stations yet, starting with a 360 at the camera");
            await this.capturePanorama(project, "explore", { x: startPose[0], y: startPose[1], z: startPose[2] }, signal, "Seed 360");
          }
          if (signal.aborted) return;
          if (settings.strategy === "parallax") {
            await this.exploreParallax(project, signal);
            return;
          }
          let current: Vec3 = project.state.stations.at(-1)!.position;
          for (let n = 1; n <= settings.maxStations && !signal.aborted; n++) {
            this.update({ message: `Planning station ${n}/${settings.maxStations}` });
            // Read live so zones edited during a run apply from the next station.
            const stats: RejectStats = { tried: 0, tooFar: 0, tooClose: 0, zone: 0, notSeenFree: 0, nearSurface: 0, noFreePath: 0, lowGain: 0, bestGain: 0 };
            const next = chooseNextStation(project.space, project.stationPositions(), current, settings, project.state.zones ?? [], stats);
            if (!next) {
              this.log(`Explore finished: no reachable spot sees enough unexplored space or new angles (${describeRejects(stats, settings.minGain)})`);
              break;
            }
            const p = next.position;
            this.log(
              `Station ${n}/${settings.maxStations} at (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}), ` +
                `sees ~${next.unknown ?? 0} unknown cells and ~${next.newAngles ?? 0} surface cells from a new angle`,
            );
            const complete = await this.capturePanorama(project, "explore", p, signal, `Station ${n}/${settings.maxStations}`);
            current = p;
            this.emit({ type: "project", slug: project.slug, t: Date.now() });
            if (!complete) break;
          }
        } finally {
          await this.finish(project);
        }
      });
    });
  }

  /**
   * Shoots the skybox faces (plain photos, HUD and Lidar Mode off) from
   * `settings.skybox.position` and stitches them into skybox-equirectangular.png
   * in the project root; the faces go in skybox/. No captures, cloud or COLMAP
   * changes, and no HDR brackets / EXR. The camera pose, the pinned camera
   * parameters and the HUD toggles are put back afterwards.
   */
  runSkybox(project: Project): void {
    this.start("skybox", project, async (signal) => {
      const { position, width } = project.state.settings.skybox;
      const [x, y, z] = position as [number, number, number];
      const faceDir = join(project.root, "skybox");
      const outputPath = join(project.root, "skybox-equirectangular.png");
      const startPose = await getPose();

      // The HUD would be drawn over the sky; on an avatar without one, carry on.
      let toggles: { paths: Partial<HudTogglePaths>; previous: Partial<Record<HudToggle, boolean>> } | null = null;
      try {
        const paths = await findHudTogglePaths(["hud", "lidar"]);
        const previous: Partial<Record<HudToggle, boolean>> = {};
        toggles = { paths, previous };
        for (const key of ["hud", "lidar"] as const) {
          const value = await getParameter<unknown>(paths[key]!).catch(() => undefined);
          if (value !== undefined) previous[key] = Array.isArray(value) ? Boolean(value[0]) : Boolean(value);
          await setParameter(paths[key]!, false);
        }
      } catch (error) {
        this.log(`Camera Data HUD toggles not changed: ${error instanceof Error ? error.message : String(error)}`, "warn");
      }

      const pinned: Array<[string, unknown]> = [];
      try {
        for (const [path, value] of SKYBOX_CAMERA_PARAMETERS) {
          const before = await getParameter<unknown>(path).catch(() => undefined);
          if (before !== undefined) pinned.push([path, Array.isArray(before) ? before[0] : before]);
          else this.log(`Could not read ${path}; it will be left at ${value}`, "warn");
          await setParameter(path, value);
        }
        await Bun.sleep(TOGGLE_SETTLE_MS);

        await mkdir(faceDir, { recursive: true });
        this.log(`Skybox: ${SKYBOX_FACES.length} faces from Unity (${x}, ${y}, ${z})`);
        const total = SKYBOX_FACES.length + 1;
        const faces: Array<SkyboxFace & { image: RgbImage }> = [];
        for (const face of SKYBOX_FACES) {
          if (signal.aborted) {
            this.log("Skybox stopped before every face was shot; nothing stitched", "warn");
            return;
          }
          this.update({ progress: { done: faces.length, total }, message: `Skybox face ${face.name}` });
          const image = await capture(poseAt([x, y, z], face.pitch, face.yaw));
          writeRawImage(join(faceDir, `${face.name}.png`), image.data, image.width, image.height, "rgb24");
          faces.push({ ...face, image });
        }

        this.update({ progress: { done: SKYBOX_FACES.length, total }, message: "Stitching skybox" });
        const t = performance.now();
        const rgb = await stitchEquirect(faces, width, (rows, of) =>
          this.update({ message: `Stitching skybox ${Math.round((rows / of) * 100)}%` }),
        );
        // Written beside it and renamed, so nothing ever reads half a PNG.
        const temporary = join(project.root, "skybox-equirectangular.tmp.png");
        writeRawImage(temporary, rgb, width, width / 2, "rgb24");
        await rm(outputPath, { force: true });
        await rename(temporary, outputPath);
        this.update({ progress: { done: total, total }, message: "Skybox done" });
        this.log(`Wrote ${outputPath} (${width}x${width / 2}, stitched in ${seconds(t)}); faces in ${faceDir}`);
      } finally {
        try {
          for (const [path, value] of pinned) await setParameter(path, value);
          await setPose(startPose);
          if (toggles) await restoreToggles(toggles.paths, toggles.previous);
          this.log("Camera pose, settings and HUD toggles restored");
        } catch (error) {
          this.log(`Could not restore the camera: ${error instanceof Error ? error.message : String(error)}`, "warn");
        }
      }
    });
  }

  /**
   * EXPERIMENTAL parallax Explore (see parallax.ts): rounds of individually
   * planned shots, each round integrated before the next is planned.
   */
  private async exploreParallax(project: Project, signal: AbortSignal): Promise<void> {
    const avoid: AvoidView[] = [];
    let shots = 0;
    let emptyRounds = 0;
    for (let round = 1; !signal.aborted; round++) {
      // Read live, so edits (and zones) apply from the next round.
      const settings = project.state.settings.explore;
      const maxShots = Math.max(1, Math.floor(settings.maxShots));
      if (shots >= maxShots) {
        this.log(`Parallax explore: reached ${maxShots} shots`);
        break;
      }
      const last = project.state.captures.at(-1);
      if (!last) throw new Error("No captures to plan from");
      const fov = photoFov(last);
      this.update({ progress: { done: shots, total: maxShots }, message: `Planning round ${round}` });
      await Bun.sleep(0); // let the status reach the UI before the (CPU-bound) planning
      const stats: PlanStats = { reachable: 0, sampled: 0, candidates: 0, bestGain: 0, ms: 0 };
      const plan = planViews(project.space, project.stationPositions()[0]!, project.anchorPositions(), fov, settings, project.state.zones ?? [], avoid, Date.now(), stats);
      if (!plan.length) {
        this.log(
          stats.reachable === 0
            ? `Parallax explore: no reachable space (${noSpace(project)}); nothing to plan`
            : `Parallax explore finished: no shot adds ${settings.minShotGain} gain (best ${stats.bestGain.toFixed(0)}, ` +
                `${stats.candidates} spots in ${stats.reachable.toLocaleString()} reachable cells)`,
        );
        break;
      }
      const views = tourOrder(plan.slice(0, maxShots - shots), last.photoPos);
      const heights = [...new Set(views.map((v) => v.position.y.toFixed(1)))].length;
      const sum = (f: (v: PlannedView) => number) => views.reduce((n, v) => n + f(v), 0);
      this.log(
        `Round ${round}: ${views.length} shots from ${new Set(views.map((v) => `${v.position.x},${v.position.z}`)).size} spots at ${heights} heights ` +
          `(planned in ${(stats.ms / 1000).toFixed(1)} s from ${stats.candidates} spots in ${stats.reachable.toLocaleString()} reachable cells), ~${sum((v) => v.newAngles)} surface cells from new angles, ` +
          `~${sum((v) => v.unknown)} unknown cells`,
      );
      const station = project.addStation("explore", views[0]!.position, true);
      const label = `Round ${round}`;
      const { taken, failed } = await this.shootViews(project, views, station.id, signal, (n) =>
        this.update({ progress: { done: shots + n, total: maxShots }, message: `${label}: ${n}/${views.length} (${shots + n}/${maxShots} shots)` }),
      );
      shots += taken;
      avoid.push(...failed);
      this.emit({ type: "project", slug: project.slug, t: Date.now() });
      if (signal.aborted) break;
      emptyRounds = taken === 0 ? emptyRounds + 1 : 0;
      if (emptyRounds >= 2) {
        this.log("Parallax explore stopped: two rounds in a row with no usable shot (see warnings above; HUD culling?)", "warn");
        break;
      }
      if (taken === 0) this.log(`${label}: no usable shot; planning around them`, "warn");
    }
  }

  /**
   * "Shoot this better": shots of one spot (Unity world) from directions it hasn't been
   * seen from, planned like Parallax Explore's but all pointing at it.
   */
  runImprove(project: Project, center: Vec3): void {
    const { spotShots, spotRadius } = project.state.settings.explore;
    this.start("improve", project, async (signal) => {
      const target: PlanTarget = { center, radius: spotRadius };
      const at = `(${center.x.toFixed(2)}, ${center.y.toFixed(2)}, ${center.z.toFixed(2)})`;
      const avoid: AvoidView[] = [];
      const stats: PlanStats = { reachable: 0, sampled: 0, candidates: 0, bestGain: 0, ms: 0 };
      const plan = async (shots: number): Promise<PlannedView[]> => {
        const last = project.state.captures.at(-1);
        if (!last) throw new Error("No shots yet to plan from: take a 360° or a single photo first");
        await Bun.sleep(0); // let the status reach the UI before the (CPU-bound) planning
        const explore = project.state.settings.explore;
        // A spot is a small part of a view, so it never adds up to what a whole Explore shot must.
        const settings = { ...explore, shotsPerRound: shots, minShotGain: Math.min(explore.minShotGain, explore.newAngleWeight) };
        const views = planViews(project.space, project.stationPositions()[0]!, project.anchorPositions(), photoFov(last), settings, project.state.zones ?? [], avoid, Date.now(), stats, target);
        return tourOrder(views, last.photoPos);
      };

      // Planned before the avatar or the camera is touched: there may be nothing to shoot.
      this.update({ progress: { done: 0, total: spotShots }, message: "Planning" });
      let views = await plan(spotShots);
      if (!views.length) {
        throw new Error(
          stats.reachable === 0
            ? `Can't plan shots: ${noSpace(project)}. Take a 360° near the spot first`
            : stats.candidates === 0
              ? `Can't reach the spot at ${at}: there is nowhere the camera may go within ${project.state.settings.explore.viewDistance} m that is known to be free. Draw an Explore here box around it if it is high up, or take a 360° or a single photo near it first`
              : `Nothing to add at ${at}: it has been seen from every direction the camera can reach`,
        );
      }
      const before = coverageAround(project.space, center, spotRadius);
      await this.withLidar(project, async () => {
        const station = project.addStation("explore", views[0]!.position, true);
        let taken = 0;
        try {
          for (let round = 1; views.length && !signal.aborted; round++) {
            this.log(`Shooting the spot at ${at}: ${views.length} shot${views.length === 1 ? "" : "s"} from new directions`);
            const start = taken;
            const result = await this.shootViews(project, views, station.id, signal, (n) =>
              this.update({ progress: { done: start + n, total: start + views.length }, message: `Spot: ${start + n}/${start + views.length}` }),
            );
            taken += result.taken;
            avoid.push(...result.failed);
            if (!result.failed.length || round >= MAX_SPOT_ROUNDS || signal.aborted) break;
            views = await plan(result.failed.length);
          }
        } finally {
          const after = coverageAround(project.space, center, spotRadius);
          this.log(
            `Spot at ${at}: ${taken} shot${taken === 1 ? "" : "s"} taken, surfaces within ${spotRadius} m seen from ` +
              `${after.directions.toFixed(1)} directions on average (was ${before.directions.toFixed(1)})`,
            taken ? "info" : "warn",
          );
          await this.finish(project);
        }
      });
    });
  }

  /**
   * Shoots individually planned views, decoding in workers while the camera
   * keeps going. A view whose frame has no HUD is returned in `failed` (so it
   * isn't planned again); stale / bad frames are retried.
   */
  private async shootViews(
    project: Project,
    views: PlannedView[],
    stationId: number,
    signal: AbortSignal,
    onProgress: (done: number) => void,
  ): Promise<{ taken: number; failed: AvoidView[] }> {
    const inFlight = new Set<Promise<void>>();
    const attempts = new Map<PlannedView, number>();
    const failed: AvoidView[] = [];
    let retry: PlannedView[] = [];
    let fatal: unknown = null;
    let failedInARow = 0;
    let taken = 0;
    let done = 0;
    const maxInFlight = decodePool.size * 2;
    const describe = (v: PlannedView) =>
      `(${v.position.x.toFixed(2)}, ${v.position.y.toFixed(2)}, ${v.position.z.toFixed(2)}) pitch ${v.pitch.toFixed(0)}, yaw ${v.yaw.toFixed(0)}`;
    const shoot = async (v: PlannedView): Promise<void> => {
      const attempt = (attempts.get(v) ?? 0) + 1;
      attempts.set(v, attempt);
      const pose = poseAt([v.position.x, v.position.y, v.position.z], v.pitch, v.yaw);
      const { image, brackets } = await this.shootPose(project, pose);
      const task = project.addCapture(image, pose, stationId, brackets).then(
        () => {
          taken++;
          done++;
          failedInARow = 0;
          onProgress(done);
          this.emit({ type: "project", slug: project.slug, t: Date.now() });
        },
        (error: unknown) => {
          const retryable = error instanceof StaleFrameError || error instanceof BadFrameError;
          if (error instanceof HudMissingError) {
            done++;
            failed.push(v);
            this.log(`Skipped ${describe(v)}: ${error.message}`, "warn");
          } else if (retryable && attempt < CAPTURE_ATTEMPTS) {
            this.log(`${describe(v)}: ${error.message} Will retry.`, "warn");
            retry.push(v);
          } else if (retryable) {
            done++;
            failed.push(v);
            failedInARow++;
            this.log(`Gave up on ${describe(v)} after ${attempt} tries: ${error.message}`, "warn");
            if (failedInARow >= MAX_FAILED_IN_A_ROW) fatal ??= new Error(`${failedInARow} shots in a row failed; stopping. Last: ${error.message}`);
          } else {
            fatal ??= error;
          }
          onProgress(done);
        },
      );
      inFlight.add(task);
      void task.finally(() => inFlight.delete(task));
      if (inFlight.size >= maxInFlight) await Promise.race(inFlight);
    };
    let queue = views;
    while (queue.length && !fatal && !signal.aborted) {
      for (const v of queue) {
        if (fatal || signal.aborted) break;
        await shoot(v);
      }
      await Promise.all(inFlight);
      queue = retry;
      retry = [];
      if (queue.length) await Bun.sleep(200);
    }
    await Promise.all(inFlight);
    if (fatal) throw fatal;
    return { taken, failed };
  }

  private progress(verb: string): (done: number, total: number) => void {
    return (done, total) => this.update({ progress: { done, total }, message: `${verb} ${done}/${total}` });
  }

  /** Deletes shots, takes them out of the cloud and space map, and rewrites the COLMAP files. */
  runDelete(project: Project, ids: readonly number[]): void {
    this.start("delete", project, async () => {
      const t = performance.now();
      const { deleted, rebuilt } = await project.removeCaptures(ids, this.progress(project.stale ? "Rebuilding" : "Removing"));
      this.log(`Deleted ${deleted.length} shot${deleted.length === 1 ? "" : "s"} (${rebuilt ? "full rebuild" : "subtracted"}, ${seconds(t)})`);
      await this.finish(project);
    });
  }

  /** Deletes a station and its shots, takes them out of the cloud and space map, and rewrites the COLMAP files. */
  runDeleteStation(project: Project, id: number): void {
    this.start("delete", project, async () => {
      const t = performance.now();
      const { deleted, rebuilt } = await project.removeStation(id, this.progress(project.stale ? "Rebuilding" : "Removing"));
      this.log(`Deleted station ${id} and its ${deleted.length} shot${deleted.length === 1 ? "" : "s"} (${rebuilt ? "full rebuild" : "subtracted"}, ${seconds(t)})`);
      await this.finish(project);
    });
  }

  /** Rewrites the COLMAP files (cameras, images, points) from the current cloud, e.g. after moving the origin. */
  runExport(project: Project): void {
    this.start("export", project, () => this.finish(project));
  }

  /** Rewrites every shot's depths/ (and, unless `masks` is false, masks/) from depth_m/ with the current output settings. */
  runRewriteDepths(project: Project, masks = true): void {
    this.start("depths", project, async () => {
      const t = performance.now();
      const { depthFormat, depthCutoff, skyMask } = project.state.settings.output;
      await project.rewriteDepths(this.progress("Rewriting depths"), masks);
      this.log(
        `Rewrote depths/ of ${project.state.captures.length} shots as ${depthFormat === "spirula" ? "Spirula linear" : "LichtFeld inverse"} depth` +
          `${depthFormat === "spirula" && depthCutoff > 0 ? ` up to ${depthCutoff} m` : ""}${skyMask && masks ? " plus masks/" : ""} in ${seconds(t)}`,
      );
    }, masks);
  }

  /** Redoes masks/ for the subject zones (people who were only there in the earlier shots). */
  runMasks(project: Project): void {
    if (this.job?.kind === "masks" && this.job.slug === project.slug) {
      // The boxes changed under it: start over with the new ones.
      this.redoMasks = true;
      this.abort?.abort();
      return;
    }
    this.start("masks", project, async (signal) => {
      for (;;) {
        this.redoMasks = false;
        await this.writeMasks(project, true, signal);
        if (!this.redoMasks) return;
        this.abort = new AbortController();
        signal = this.abort.signal;
      }
    });
  }

  private async writeMasks(project: Project, all: boolean, signal: AbortSignal): Promise<void> {
    const t = performance.now();
    this.masking = true;
    try {
      const { subject, written, masked, fraction, left } = await project.writeSubjectMasks(all, signal, this.progress("Masking people"));
      const shots = (n: number) => `${n} shot${n === 1 ? "" : "s"}`;
      if (this.redoMasks) return;
      if (left) this.log(`Masks stopped: ${shots(left)} still without theirs. The next capture or Update masks does them`, "warn");
      else if (!project.needsSubjectMasks) this.log("No box has people in it any more: masks/ put back");
      else if (written === 0) return;
      else if (subject === 0) this.log("Masks: no people found in the box in the shots they should be in; check the box and the shot number", "warn");
      else {
        const mode = project.state.settings.output.skyMask ? "segment_and_ignore" : "ignore (or segment_and_ignore)";
        this.log(
          `Wrote masks/ of ${shots(written)}: ${masked} have people to ignore${masked ? ` (${(fraction * 100).toFixed(1)}% of their pixels on average)` : ""}, ${seconds(t)}. ` +
            (all ? `Train with mask mode ${mode}` : "Use Update masks once before training"),
        );
      }
    } finally {
      this.masking = false;
    }
  }

  /** Adds the shots the saved cloud and space map lack (the server stopped before saving them). */
  runCatchUp(project: Project): void {
    this.start("rebuild", project, async () => {
      const t = performance.now();
      const shots = project.missing.length;
      await project.catchUp(this.progress("Adding unsaved shots"));
      this.log(`${project.slug}: added ${shots} shot${shots === 1 ? "" : "s"} taken since the cloud and space map were last saved, in ${seconds(t)}`);
      await this.finish(project);
    });
  }

  runRebuild(project: Project, reason?: string): void {
    this.start("rebuild", project, async () => {
      if (reason) this.log(reason);
      const t = performance.now();
      await project.rebuild(this.progress("Rebuilding"));
      this.log(`Rebuilt the cloud and space map from ${project.state.captures.length} shots in ${seconds(t)}`);
      await this.finish(project);
    });
  }
}

/** Field of view of a stored photo. */
function photoFov(shot: Pick<CaptureRecord, "width" | "height" | "k">): Fov {
  return { hfov: 2 * Math.atan(shot.width / 2 / shot.k.fx), vfov: 2 * Math.atan(shot.height / 2 / shot.k.fy) };
}

function seconds(since: number): string {
  return `${((performance.now() - since) / 1000).toFixed(1)} s`;
}

/** Why the planner found nowhere the camera may go. */
function noSpace(project: Project): string {
  return (project.state.zones ?? []).some((z) => z.mode === "include")
    ? "no 360° or single photo you placed is in free space inside an Explore here box"
    : "no floor has been seen close under any 360° or single photo you placed";
}
