import index from "../ui/index.html";
import { API_BASE_URL, getPose } from "./api.ts";
import { PORT_FLAG, scansRoot } from "./args.ts";
import { Scanner, type ScanEvent } from "./jobs.ts";
import { previewBuffer } from "./pointcloud.ts";
import { DEFAULT_EXPLORE_SETTINGS, EXPLORE_STRATEGIES, ZoneRules, zoneRotation, type Zone } from "./explore.ts";
import { DEFAULT_OUTPUT_SETTINGS, DEPTH_FORMATS, IMAGE_FORMATS, ORIGIN_MODES } from "./outputs.ts";
import { DEFAULT_SKYBOX_SETTINGS } from "./skybox.ts";
import { isSubjectZone } from "./subject-mask.ts";
import { defaultSettings, listProjects, normalizeBrackets, Project, type ProjectSettings } from "./project.ts";

const PORT = Number(PORT_FLAG ?? process.env.PORT ?? 3210);
const REBUILD_SETTINGS = /^cloud\.|^explore\.(cellSize|rayStride|maxRayLength|viewDistance)$/;
/** Changing these rewrites the existing shots' depths/ and masks/ (as a job). */
const REWRITE_DEPTH_SETTINGS = /^output\.(depthFormat|skyMask)$/;

function parseVec(value: unknown, what: string, owner = "Zone"): { x: number; y: number; z: number } {
  const v = value as Record<string, unknown> | null;
  const ok = v && ["x", "y", "z"].every((k) => typeof v[k] === "number" && Number.isFinite(v[k]));
  if (!ok) throw new Error(`${owner} ${what} must be {x, y, z} numbers`);
  return { x: v.x as number, y: v.y as number, z: v.z as number };
}

function parseZone(value: unknown, index: number): Zone {
  const z = value as Record<string, unknown> | null;
  if (!z || (z.mode !== "include" && z.mode !== "exclude")) throw new Error(`Zone ${index + 1}: mode must be "include" or "exclude"`);
  const size = parseVec(z.size, "size");
  return {
    id: Number.isSafeInteger(z.id) ? (z.id as number) : index + 1,
    mode: z.mode,
    center: parseVec(z.center, "center"),
    size: { x: Math.abs(size.x), y: Math.abs(size.y), z: Math.abs(size.z) },
    rotation: normalizeRotation(zoneRotation(z.rotation)),
    ...(z.mode === "exclude" && Number.isSafeInteger(z.subjectUntil) ? { subjectUntil: Math.max(1, z.subjectUntil as number), ...(z.subjectMoved === true ? { subjectMoved: true } : {}) } : {}),
  };
}

function normalizeRotation(r: { x: number; y: number; z: number }): { x: number; y: number; z: number } {
  return { x: normalizeDegrees(r.x), y: normalizeDegrees(r.y), z: normalizeDegrees(r.z) };
}

/** An angle in degrees as (-180, 180], to 0.01°. */
function normalizeDegrees(a: number): number {
  const r = Math.round(((((a % 360) + 540) % 360) - 180) * 100) / 100;
  return r === -180 ? 180 : r + 0; // + 0 turns -0 into 0
}
const scanner = new Scanner();
const projects = new Map<string, Project>();
const autoRebuilt = new Set<string>();
const autoCut = new Set<string>();

function project(slug: string): Project {
  let p = projects.get(slug);
  if (!p) {
    p = Project.open(slug);
    projects.set(slug, p);
  }
  // Saved maps from an older version (or missing): rebuild them as a job, so the UI shows progress.
  if (p.stale && !scanner.job && !autoRebuilt.has(slug)) {
    autoRebuilt.add(slug); // once per server run; after a failure, "Rebuild cloud" retries
    if (p.missing.length) scanner.runCatchUp(p);
    else scanner.runRebuild(p, `${slug}: the saved point cloud / space map are out of date; rebuilding them from the captures`);
  }
  // Spirula depths/ from before the cutoff (or written with another one): bring them in line, leaving masks/ alone.
  if (p.depthCutoffOutdated && !scanner.job && !autoCut.has(slug)) {
    autoCut.add(slug);
    const { depthCutoff } = p.state.settings.output;
    scanner.log(`${slug}: rewriting Spirula depths/ ${depthCutoff > 0 ? `without surfaces beyond ${depthCutoff} m` : "without a distance limit"} (Settings → Output)`);
    scanner.runRewriteDepths(p, false);
  }
  return p;
}

function errorResponse(error: unknown, status = 400): Response {
  return Response.json({ error: error instanceof Error ? error.message : String(error) }, { status });
}

async function handle(run: () => Response | Promise<Response>): Promise<Response> {
  try {
    return await run();
  } catch (error) {
    return errorResponse(error);
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Copies known keys of matching type from `patch` onto `target` (one level of nesting). */
function mergeSettings(target: ProjectSettings, patch: unknown): string[] {
  const changed: string[] = [];
  if (!isRecord(patch)) return changed;
  const t = target as unknown as Record<string, unknown>;
  for (const [key, value] of Object.entries(patch)) {
    if (!(key in t)) continue;
    const current = t[key];
    if (isRecord(current) && isRecord(value)) {
      for (const [inner, innerValue] of Object.entries(value)) {
        const before = current[inner];
        if (before === undefined) continue;
        const ok = Array.isArray(before)
          ? Array.isArray(innerValue) && innerValue.every((v) => typeof v === "number" && Number.isFinite(v))
          : typeof before === typeof innerValue && (typeof innerValue !== "number" || Number.isFinite(innerValue));
        if (ok && JSON.stringify(before) !== JSON.stringify(innerValue)) {
          current[inner] = innerValue;
          changed.push(`${key}.${inner}`);
        }
      }
    } else if (typeof current === typeof value && current !== value) {
      t[key] = value;
      changed.push(key);
    }
  }
  return changed;
}

const sockets = new Set<Bun.ServerWebSocket<unknown>>();
scanner.on((event: ScanEvent) => {
  const text = JSON.stringify(event);
  for (const ws of sockets) ws.send(text);
});

const server = Bun.serve({
  port: PORT,
  development: process.env.NODE_ENV !== "production",
  routes: {
    "/": index,

    "/api/status": async () => {
      let pose: number[] | null = null;
      let apiError: string | null = null;
      try {
        pose = await getPose();
      } catch (error) {
        apiError = error instanceof Error ? error.message : String(error);
      }
      return Response.json({ job: scanner.job, api: API_BASE_URL, apiError, pose, scansRoot: scansRoot() });
    },

    "/api/projects": {
      GET: () => handle(() => Response.json(listProjects())),
      POST: (req) =>
        handle(async () => {
          const body = (await req.json()) as { name?: unknown; slug?: unknown };
          if (typeof body.name !== "string") throw new Error("name is required");
          const p = Project.create(body.name, typeof body.slug === "string" ? body.slug : undefined);
          projects.set(p.slug, p);
          scanner.log(`Created project ${p.slug} at ${p.root}`);
          return Response.json(p.summary(), { status: 201 });
        }),
    },

    "/api/projects/:slug": (req) => handle(() => Response.json(project(req.params.slug).summary())),

    "/api/projects/:slug/settings": {
      PATCH: (req) =>
        handle(async () => {
          const p = project(req.params.slug);
          const patch: unknown = await req.json();
          // Most settings are read live by a running job; these change how data is stored, so they wait.
          const trial = structuredClone(p.state.settings);
          const changed = mergeSettings(trial, patch);
          const needsRebuild = changed.some((c) => REBUILD_SETTINGS.test(c));
          const rewriteDepths = changed.some((c) => REWRITE_DEPTH_SETTINGS.test(c));
          // Only Spirula depths/ have a cutoff, and it doesn't change masks/.
          const cutoffChanged = trial.output.depthFormat === "spirula" && Math.max(0, trial.output.depthCutoff) !== p.state.settings.output.depthCutoff;
          const blocked = changed.filter((c) => REBUILD_SETTINGS.test(c) || REWRITE_DEPTH_SETTINGS.test(c) || (cutoffChanged && c === "output.depthCutoff"));
          if (scanner.job && blocked.length) throw new Error(`Wait for the running job to finish before changing ${blocked.join(", ")}`);
          mergeSettings(p.state.settings, patch);
          const s = p.state.settings;
          s.explore.minStep = Math.max(0.1, s.explore.minStep);
          s.explore.maxStep = Math.max(s.explore.minStep, s.explore.maxStep);
          if (!s.explore.heightOffsets.length) s.explore.heightOffsets = [0];
          if (!EXPLORE_STRATEGIES.includes(s.explore.strategy)) s.explore.strategy = "panorama";
          if (!s.explore.viewHeights.length) s.explore.viewHeights = [...DEFAULT_EXPLORE_SETTINGS.viewHeights];
          s.explore.shotsPerRound = Math.max(1, Math.round(s.explore.shotsPerRound));
          s.explore.maxShots = Math.max(1, Math.round(s.explore.maxShots));
          s.explore.targetViews = Math.min(26, Math.max(1, Math.round(s.explore.targetViews)));
          s.explore.candidates = Math.min(3000, Math.max(20, Math.round(s.explore.candidates)));
          s.explore.spotShots = Math.min(100, Math.max(1, Math.round(s.explore.spotShots)));
          s.explore.spotRadius = Math.min(5, Math.max(0.2, s.explore.spotRadius));
          if (!s.panorama.heights.length) s.panorama.heights = [0];
          s.hdr.brackets = normalizeBrackets(s.hdr.brackets);
          if (s.skybox.position.length !== 3) s.skybox.position = [...DEFAULT_SKYBOX_SETTINGS.position];
          s.skybox.width = Math.min(16384, Math.max(256, Math.round(s.skybox.width / 2) * 2));
          if (!IMAGE_FORMATS.includes(s.output.imageFormat)) s.output.imageFormat = DEFAULT_OUTPUT_SETTINGS.imageFormat;
          if (!DEPTH_FORMATS.includes(s.output.depthFormat)) s.output.depthFormat = DEFAULT_OUTPUT_SETTINGS.depthFormat;
          s.output.depthCutoff = Math.max(0, s.output.depthCutoff);
          if (!ORIGIN_MODES.includes(s.output.origin)) s.output.origin = DEFAULT_OUTPUT_SETTINGS.origin;
          if (changed.length) {
            p.saveState();
            scanner.log(`Saved ${changed.join(", ")}${needsRebuild ? " (rebuild to apply to existing captures)" : ""}`);
          }
          // Keep depths/ in one encoding: redo the existing shots' depths/ and masks/ now.
          if ((rewriteDepths || cutoffChanged) && p.state.captures.length) scanner.runRewriteDepths(p, rewriteDepths);
          // A new origin moves every camera and point: rewrite the COLMAP files now.
          else if (changed.includes("output.origin") && p.state.captures.length && !scanner.job && !p.stale) scanner.runExport(p);
          return Response.json({ changed, needsRebuild, settings: s });
        }),
    },

    "/api/projects/:slug/settings/reset": {
      POST: (req) =>
        handle(() => {
          const p = project(req.params.slug);
          if (scanner.job) throw new Error("Wait for the running job to finish");
          const defaults = defaultSettings();
          const needsRebuild =
            JSON.stringify(defaults.cloud) !== JSON.stringify(p.state.settings.cloud) ||
            defaults.explore.cellSize !== p.state.settings.explore.cellSize ||
            defaults.explore.viewDistance !== p.state.settings.explore.viewDistance;
          p.state.settings = defaults;
          p.saveState();
          scanner.log(`Settings reset to defaults${needsRebuild ? " (rebuild to apply to existing captures)" : ""}`);
          return Response.json({ needsRebuild, settings: p.state.settings });
        }),
    },

    // Body: { point: {x, y, z} } (Unity world, a point picked on the floor) or { point: null } to clear.
    // The floor becomes the COLMAP output's Y 0; the files are rewritten now, or when the running job ends.
    "/api/projects/:slug/floor": {
      POST: (req) =>
        handle(async () => {
          const p = project(req.params.slug);
          const body = (await req.json()) as { point?: unknown };
          if (body.point === null) {
            delete p.state.floor;
            scanner.log("Cleared the picked floor");
          } else {
            const point = parseVec(body.point, "point", "Floor");
            const { y, refined, points } = p.floorAt(point);
            p.state.floor = y;
            scanner.log(
              refined
                ? `Floor set to Unity Y ${y.toFixed(3)} (median of ${points} up-facing points around the picked one)`
                : `Floor set to Unity Y ${y.toFixed(3)} (the picked point's height: too few up-facing points around it to refine it)`,
            );
          }
          // Show the new origin now; the files follow.
          if (p.state.captures.length && !p.stale) p.state.originOffset = p.centerOffset().offset;
          p.saveState();
          if (p.state.captures.length && !scanner.job && !p.stale) scanner.runExport(p);
          return Response.json(p.summary());
        }),
    },

    // Body: Zone[] (replaces the list). Allowed during a job; Explore re-reads it per station.
    "/api/projects/:slug/zones": {
      PUT: (req) =>
        handle(async () => {
          const p = project(req.params.slug);
          const body: unknown = await req.json();
          if (!Array.isArray(body)) throw new Error("Send an array of zones");
          const subjects = () => (p.state.zones ?? []).filter(isSubjectZone).map((z) => `${z.id}:${z.subjectUntil}:${z.subjectMoved === true}`).join();
          const before = subjects();
          const included = () => JSON.stringify((p.state.zones ?? []).filter((z) => z.mode === "include"));
          const includedBefore = included();
          p.state.zones = body.map(parseZone);
          p.saveState();
          if (included() !== includedBefore) scanner.logRoi(p.writeRoi());
          // Moving a box doesn't redo the masks each time: the button does, and so does the next capture.
          if (subjects() !== before && p.state.captures.length && (!scanner.job || scanner.job.kind === "masks")) scanner.runMasks(p);
          return Response.json({ zones: p.state.zones });
        }),
    },

    // With coverage=1: a byte more per point (directions seen from, 255 = not counted), and a summary in x-coverage.
    "/api/projects/:slug/preview.bin": (req) =>
      handle(() => {
        const query = new URL(req.url).searchParams;
        const max = Math.min(2_000_000, Number(query.get("max") ?? 400_000));
        const p = project(req.params.slug);
        const headers: Record<string, string> = { "content-type": "application/octet-stream" };
        if (query.get("coverage") !== "1") return new Response(previewBuffer(p.cloud, max), { headers });
        const coverage = p.coverage();
        headers["x-coverage"] = JSON.stringify(coverage.summary);
        return new Response(previewBuffer(p.cloud, max, (at) => coverage.directions(at)), { headers });
      }),

    "/api/projects/:slug/capture-360": {
      POST: (req) =>
        handle(async () => {
          const body = (await req.json().catch(() => ({}))) as { position?: unknown };
          const pos = body.position;
          const position =
            Array.isArray(pos) && pos.length === 3 && pos.every((v) => typeof v === "number" && Number.isFinite(v))
              ? { x: pos[0] as number, y: pos[1] as number, z: pos[2] as number }
              : undefined;
          scanner.run360(project(req.params.slug), position);
          return Response.json({ started: true });
        }),
    },
    "/api/projects/:slug/capture-single": {
      POST: (req) => handle(() => (scanner.runSingle(project(req.params.slug)), Response.json({ started: true }))),
    },
    "/api/projects/:slug/skybox": {
      POST: (req) => handle(() => (scanner.runSkybox(project(req.params.slug)), Response.json({ started: true }))),
    },
    "/api/projects/:slug/explore": {
      POST: (req) => handle(() => (scanner.runExplore(project(req.params.slug)), Response.json({ started: true }))),
    },
    // Body: { point: {x, y, z} } (Unity world): shoot the surfaces around it from new directions.
    "/api/projects/:slug/improve": {
      POST: (req) =>
        handle(async () => {
          const p = project(req.params.slug);
          const body = (await req.json()) as { point?: unknown };
          const point = parseVec(body.point, "point", "Spot");
          const zones = new ZoneRules(p.state.zones ?? []);
          if (zones.blocked(point)) throw new Error('That spot is inside a "Keep out" box');
          if (!zones.wanted(point)) throw new Error('That spot is outside the "Only explore here" boxes');
          scanner.runImprove(p, point);
          return Response.json({ started: true });
        }),
    },
    "/api/projects/:slug/masks": {
      POST: (req) => handle(() => (scanner.runMasks(project(req.params.slug)), Response.json({ started: true }))),
    },
    "/api/projects/:slug/rebuild": {
      POST: (req) => handle(() => (scanner.runRebuild(project(req.params.slug)), Response.json({ started: true }))),
    },
    // Body: { ids: number[] } or { all: true }.
    "/api/projects/:slug/captures/delete": {
      POST: (req) =>
        handle(async () => {
          const p = project(req.params.slug);
          const body = (await req.json()) as { ids?: unknown; all?: unknown };
          const ids =
            body.all === true
              ? p.state.captures.map((c) => c.id)
              : Array.isArray(body.ids) && body.ids.every((v) => Number.isSafeInteger(v))
                ? (body.ids as number[])
                : null;
          if (!ids) throw new Error("Send { ids: number[] } or { all: true }");
          if (ids.length === 0) throw new Error("No shots selected");
          scanner.runDelete(p, ids);
          return Response.json({ started: true, count: ids.length });
        }),
    },

    "/api/projects/:slug/stations/:id/delete": {
      POST: (req) =>
        handle(() => {
          const id = Number(req.params.id);
          if (!Number.isSafeInteger(id)) throw new Error("Bad station id");
          scanner.runDeleteStation(project(req.params.slug), id);
          return Response.json({ started: true });
        }),
    },

    "/api/projects/:slug/captures/:id/thumb.jpg": (req) =>
      handle(() => {
        const file = project(req.params.slug).thumbnail(Number(req.params.id));
        if (!file) return new Response("Not found", { status: 404 });
        return new Response(Bun.file(file), { headers: { "cache-control": "max-age=3600" } });
      }),

    "/api/projects/:slug/captures/:id/image.png": (req) =>
      handle(() => {
        const file = project(req.params.slug).captureImagePath(Number(req.params.id));
        if (!file) return new Response("Not found", { status: 404 });
        return new Response(Bun.file(file));
      }),

    "/api/stop":{ POST: () => Response.json({ stopping: scanner.stop() }) },
  },

  fetch(req, srv) {
    if (new URL(req.url).pathname === "/api/events") {
      if (srv.upgrade(req)) return undefined;
      return new Response("Expected a WebSocket", { status: 400 });
    }
    return new Response("Not found", { status: 404 });
  },

  websocket: {
    open(ws) {
      sockets.add(ws);
      ws.send(JSON.stringify({ type: "job", job: scanner.job, t: Date.now() } satisfies ScanEvent));
    },
    message() {},
    close(ws) {
      sockets.delete(ws);
    },
  },
});

console.log(`world-scan UI: http://localhost:${server.port}  (scans in ${scansRoot()}, camera API ${API_BASE_URL})`);
