import { mkdir, rename, stat } from "node:fs/promises";
import { basename, dirname, extname, isAbsolute, join, resolve } from "node:path";

type Calibration = {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
};

type RegisteredImage = {
  id: number;
  qw: number;
  qx: number;
  qy: number;
  qz: number;
  cameraId: number;
  name: string;
};

type Options = {
  projectRoot: string;
  skyboxPath: string;
  tolerance: number;
  yaw: number;
  pitch: number;
  roll: number;
  x: number;
  y: number;
  z: number;
  horizon: number;
  cleanup: boolean;
  preview: boolean;
};

type DepthAnchor = {
  scale: number;
  shift: number;
};

type DepthMap = {
  path: string;
  anchor?: DepthAnchor;
};

type MaskTask = {
  imageUrl: string;
  maskUrls: string[];
  depthUrl?: string;
  depthAnchor?: DepthAnchor;
  skyUrl: string;
  calibration: Calibration;
  cameraToThreeWorld: number[];
  tolerance: number;
  yaw: number;
  pitch: number;
  roll: number;
  x: number;
  y: number;
  z: number;
  horizon: number;
  cleanup: boolean;
};

type MaskResult = {
  dataUrl: string;
  skyMaskedPixels: number;
  mergedMaskedPixels: number;
  pixels: number;
};

type ColmapFiles = {
  camerasPath: string;
  imagesPath: string;
};

type SkyboxRenderTask = Pick<Options, "yaw" | "pitch" | "roll" | "x" | "y" | "z">;


async function findColmapFiles(projectRoot: string): Promise<ColmapFiles> {
  const candidates = [
    projectRoot,
    join(projectRoot, "sparse", "0"),
  ];
  for (const directory of candidates) {
    const camerasPath = join(directory, "cameras.txt");
    const imagesPath = join(directory, "images.txt");
    if (await existing(camerasPath) && await existing(imagesPath)) return { camerasPath, imagesPath };
  }
  return {
    camerasPath: join(projectRoot, "cameras.txt"),
    imagesPath: join(projectRoot, "images.txt"),
  };
}

async function registeredImagePath(projectRoot: string, imageName: string): Promise<string | undefined> {
  const segments = imageName.split(/[\\/]/);
  const candidates = [
    join(projectRoot, ...segments),
    join(projectRoot, "images", ...segments),
  ];
  for (const path of candidates) if (await existing(path)) return path;
  return undefined;
}


const DEFAULT_SKYBOX_NAME = "skybox-equirectangular.png";
const FINAL_SKYBOX_BASENAME = "skybox-equirectangular-final";
const DEFAULT_TOLERANCE = 0.12;
const MASK_SUFFIX = ".mask.png";

function usage(message?: string): never {
  if (message) console.error(`Error: ${message}\n`);
  console.error(`Usage: bun apply-skybox-mask.ts <colmap-project-folder> [skybox-file] [options]

Options:
  --preview             Serve an interactive projection preview before applying masks.
  --skybox <path>       Skybox filename in the project folder, or an absolute path.
  --tolerance <0..1>    Normalized RGB distance; default: ${DEFAULT_TOLERANCE}.
  --sky-yaw <degrees>   Equirectangular skybox rotation; default: 0.
  --sky-pitch <degrees> Equirectangular skybox rotation; default: 0.
  --sky-roll <degrees>  Equirectangular skybox rotation; default: 0.
  --sky-x <unit>        Fine skybox X displacement; default: 0.
  --sky-y <unit>        Fine skybox Y displacement; default: 0.
  --sky-z <unit>        Fine skybox Z displacement; default: 0.
  --sky-horizon <degrees> Sky latitude cutoff for masks; default: 0.
  --cleanup-matches     Remove isolated sky-match speckles; default: off.

Outputs:
  skybox-equirectangular-final.png, .webp, and .exr in the project folder.
  Image masks beside each image and matching copies in <project>/masks.
  The final skybox applies yaw, pitch, roll, and XYZ offsets; --sky-horizon affects masks only.
  ffmpeg must be available in PATH to write the WebP and EXR files.`);
  process.exit(1);
}

function numberOption(name: string, value: string | undefined, minimum: number, maximum: number): number {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < minimum || parsed > maximum) usage(`${name} must be a number between ${minimum} and ${maximum}.`);
  return parsed;
}

function parseOptions(arguments_: string[]): Options {
  const [projectArgument, ...rest] = arguments_;
  if (!projectArgument || projectArgument.startsWith("-")) usage("A COLMAP project folder is required.");

  let skyboxName = DEFAULT_SKYBOX_NAME;
  let tolerance = DEFAULT_TOLERANCE;
  let yaw = 0;
  let pitch = 0;
  let roll = 0;
  let x = 0;
  let y = 0;
  let z = 0;
  let horizon = 0;
  let cleanup = false;
  let preview = false;
  let positionalSkyboxConsumed = false;

  for (let index = 0; index < rest.length; index++) {
    const argument = rest[index];
    if (!argument.startsWith("-")) {
      if (positionalSkyboxConsumed) usage(`Unexpected argument: ${argument}`);
      skyboxName = argument;
      positionalSkyboxConsumed = true;
      continue;
    }
    if (argument === "--preview") {
      preview = true;
      continue;
    }
    if (argument === "--cleanup-matches") {
      cleanup = true;
      continue;
    }
    const value = rest[++index];
    switch (argument) {
      case "--skybox": skyboxName = value ?? usage("--skybox requires a path."); break;
      case "--tolerance": tolerance = numberOption(argument, value, 0, 1); break;
      case "--sky-yaw": yaw = numberOption(argument, value, -360, 360); break;
      case "--sky-pitch": pitch = numberOption(argument, value, -180, 180); break;
      case "--sky-roll": roll = numberOption(argument, value, -180, 180); break;
      case "--sky-x": x = numberOption(argument, value, -0.1, 0.1); break;
      case "--sky-y": y = numberOption(argument, value, -0.1, 0.1); break;
      case "--sky-z": z = numberOption(argument, value, -0.1, 0.1); break;
      case "--sky-horizon": horizon = numberOption(argument, value, -89, 89); break;
      default: usage(`Unknown option: ${argument}`);
    }
  }

  const projectRoot = resolve(projectArgument);
  return {
    projectRoot,
    skyboxPath: isAbsolute(skyboxName) ? skyboxName : join(projectRoot, skyboxName),
    tolerance,
    yaw,
    pitch,
    roll,
    x,
    y,
    z,
    horizon,
    cleanup,
    preview,
  };
}

function parseCameras(text: string): Map<number, Calibration> {
  const calibrations = new Map<number, Calibration>();
  for (const line of text.split(/\r?\n/)) {
    if (!line || line.startsWith("#")) continue;
    const [id, model, width, height, ...parameterStrings] = line.trim().split(/\s+/);
    const parameters = parameterStrings.map(Number);
    let fx: number;
    let fy: number;
    let cx: number;
    let cy: number;
    if (model === "SIMPLE_PINHOLE") {
      [fx, cx, cy] = parameters;
      fy = fx;
    } else if (model === "PINHOLE") {
      [fx, fy, cx, cy] = parameters;
    } else {
      throw new Error(`Camera ${id} uses ${model}; this script requires undistorted SIMPLE_PINHOLE or PINHOLE cameras.`);
    }
    if (![Number(id), Number(width), Number(height), fx, fy, cx, cy].every(Number.isFinite)) {
      throw new Error(`Camera ${id} has invalid calibration values.`);
    }
    calibrations.set(Number(id), { width: Number(width), height: Number(height), fx, fy, cx, cy });
  }
  return calibrations;
}

function parseImages(text: string): RegisteredImage[] {
  const images: RegisteredImage[] = [];
  const lines = text.split(/\r?\n/);
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index].trim();
    if (!line || line.startsWith("#")) continue;
    const fields = line.split(/\s+/);
    if (fields.length < 10) continue;
    const [id, qw, qx, qy, qz, , , , cameraId, ...name] = fields;
    const numeric = [id, qw, qx, qy, qz, cameraId].map(Number);
    if (!numeric.every(Number.isFinite)) throw new Error(`Invalid image record: ${line}`);
    images.push({
      id: Number(id),
      qw: Number(qw),
      qx: Number(qx),
      qy: Number(qy),
      qz: Number(qz),
      cameraId: Number(cameraId),
      name: name.join(" "),
    });
    index++; // Skip the associated POINTS2D line, which may be empty.
  }
  return images;
}

function cameraToThreeWorld({ qw, qx, qy, qz }: RegisteredImage): number[] {
  // R_cw rotates COLMAP world coordinates into camera coordinates. Its transpose rotates rays into COLMAP world.
  const r00 = 1 - 2 * (qy * qy + qz * qz);
  const r01 = 2 * (qx * qy - qz * qw);
  const r02 = 2 * (qx * qz + qy * qw);
  const r10 = 2 * (qx * qy + qz * qw);
  const r11 = 1 - 2 * (qx * qx + qz * qz);
  const r12 = 2 * (qy * qz - qx * qw);
  const r20 = 2 * (qx * qz - qy * qw);
  const r21 = 2 * (qy * qz + qx * qw);
  const r22 = 1 - 2 * (qx * qx + qy * qy);

  // COLMAP camera/world convention is +Y down, +Z forward; the equirectangular sampler uses +Y up, -Z forward.
  return [r00, r10, r20, -r01, -r11, -r21, -r02, -r12, -r22];
}

type PreviewSettings = Pick<Options, "tolerance" | "yaw" | "pitch" | "roll" | "x" | "y" | "z" | "horizon" | "cleanup">;

function previewSettings(value: unknown): PreviewSettings | null {
  if (!value || typeof value !== "object") return null;
  const candidate = value as Record<string, unknown>;
  const tolerance = Number(candidate.tolerance);
  const yaw = Number(candidate.yaw);
  const pitch = Number(candidate.pitch);
  const roll = Number(candidate.roll);
  const x = Number(candidate.x);
  const y = Number(candidate.y);
  const z = Number(candidate.z);
  const horizon = Number(candidate.horizon);
  const cleanup = candidate.cleanup;
  if (!Number.isFinite(tolerance) || tolerance < 0 || tolerance > 1) return null;
  if (!Number.isFinite(yaw) || yaw < -360 || yaw > 360) return null;
  if (!Number.isFinite(pitch) || pitch < -180 || pitch > 180) return null;
  if (!Number.isFinite(roll) || roll < -180 || roll > 180) return null;
  if (![x, y, z].every(Number.isFinite) || Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) > 0.1) return null;
  if (!Number.isFinite(horizon) || horizon < -89 || horizon > 89) return null;
  if (typeof cleanup !== "boolean") return null;
  return { tolerance, yaw, pitch, roll, x, y, z, horizon, cleanup };
}
async function confirmPreview(
  options: Options,
  calibrations: Map<number, Calibration>,
  images: RegisteredImage[],
  depthMapsByImage: Map<string, DepthMap> | undefined,
): Promise<Options> {
  const { promise: confirmed, resolve: confirm } = Promise.withResolvers<PreviewSettings>();
  const server = Bun.serve({
    port: Number(process.env.SKYBOX_MASK_PREVIEW_PORT ?? 4173),
    fetch: async (request) => {
      const url = new URL(request.url);
      if (request.method === "GET" && url.pathname === "/") return new Response(Bun.file(join(import.meta.dir, "apply-skybox-mask", "preview.html")), { headers: { "content-type": "text/html; charset=utf-8" } });
      if (request.method === "GET" && url.pathname === "/preview.js") return new Response(Bun.file(join(import.meta.dir, "apply-skybox-mask", "preview.js")), { headers: { "content-type": "text/javascript; charset=utf-8" } });
      if (request.method === "GET" && url.pathname === "/api/project") {
        return Response.json({
          settings: { tolerance: options.tolerance, yaw: options.yaw, pitch: options.pitch, roll: options.roll, x: options.x, y: options.y, z: options.z, horizon: options.horizon, cleanup: options.cleanup },
          images: images.map((image) => {
            const depth = depthMapsByImage?.get(image.name);
            return {
              name: image.name,
              calibration: calibrations.get(image.cameraId),
              cameraToThreeWorld: cameraToThreeWorld(image),
              hasDepth: depth !== undefined,
              depthAnchor: depth?.anchor,
            };
          }),
        });
      }
      if (request.method === "GET" && url.pathname === "/asset/skybox") return new Response(Bun.file(options.skyboxPath));
      const asset = url.pathname.match(/^\/asset\/image\/(\d+)$/);
      if (request.method === "GET" && asset) {
        const image = images[Number(asset[1])];
        if (!image) return new Response("Image not found.", { status: 404 });
        const imagePath = await registeredImagePath(options.projectRoot, image.name);
        return imagePath ? new Response(Bun.file(imagePath)) : new Response("Image not found.", { status: 404 });
      }
      const depthAsset = url.pathname.match(/^\/asset\/depth\/(\d+)$/);
      if (request.method === "GET" && depthAsset) {
        const image = images[Number(depthAsset[1])];
        const depth = image && depthMapsByImage?.get(image.name);
        if (!depth) return new Response("Depth map not found.", { status: 404 });
        return new Response(Bun.file(depth.path));
      }
      if (request.method === "POST" && url.pathname === "/api/confirm") {
        const settings = previewSettings(await request.json().catch(() => null));
        if (!settings) return new Response("Invalid preview settings.", { status: 400 });
        confirm(settings);
        return Response.json({ accepted: true });
      }
      return new Response("Not found.", { status: 404 });
    },
  });
  console.log(`Preview ready: http://localhost:${server.port}/ — confirm in the page to apply masks.`);
  const settings = await confirmed;
  server.stop();
  return { ...options, ...settings, preview: false };
}

async function existing(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isFile();
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
    throw error;
  }
}

async function directoryExists(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory();
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
    throw error;
  }
}

function depthPath(projectRoot: string, imageName: string): string {
  return join(projectRoot, "depth", basename(imageName).replaceAll(/frame_/g, "depth_"));
}

function parseDepthAnchor(value: unknown): DepthAnchor | undefined {
  if (!value || typeof value !== "object") return undefined;
  const anchor = value as Record<string, unknown>;
  if (anchor.valid !== true || ![0, 1].includes(Number(anchor.model))) return undefined;
  const scale = Number(anchor.scale);
  const shift = Number(anchor.shift);
  return Number.isFinite(scale) && Number.isFinite(shift) ? { scale, shift } : undefined;
}

async function depthMaps(projectRoot: string, images: RegisteredImage[]): Promise<Map<string, DepthMap> | undefined> {
  const directory = join(projectRoot, "depth");
  if (!await directoryExists(directory)) return undefined;

  const anchorPath = join(directory, "depth_anchors.json");
  let anchors: Record<string, unknown> = {};
  if (await existing(anchorPath)) {
    const document = JSON.parse(await Bun.file(anchorPath).text()) as Record<string, unknown>;
    if (document.schema_version !== 1 || !document.anchors || typeof document.anchors !== "object") {
      throw new Error(`Invalid depth anchor sidecar: ${anchorPath}`);
    }
    anchors = document.anchors as Record<string, unknown>;
  }

  const maps = new Map<string, DepthMap>();
  for (const image of images) {
    const path = depthPath(projectRoot, image.name);
    if (!await existing(path)) throw new Error(`Depth folder is present but ${image.name} has no matching depth map: ${path}`);
    maps.set(image.name, { path, anchor: parseDepthAnchor(anchors[image.name]) });
  }
  return maps;
}

function maskPaths(projectRoot: string, imagePath: string): string[] {
  const siblingMask = join(dirname(imagePath), `${basename(imagePath, extname(imagePath))}${MASK_SUFFIX}`);
  const rootMask = join(projectRoot, "masks", basename(imagePath));
  return rootMask === siblingMask ? [siblingMask] : [siblingMask, rootMask];
}

async function writeAtomically(path: string, bytes: Uint8Array): Promise<void> {
  const temporary = `${path}.skybox-mask-${process.pid}.tmp`;
  await Bun.write(temporary, bytes);
  await rename(temporary, path);
}

async function runFfmpeg(args: string[]): Promise<void> {
  const ffmpeg = (() => {
    try {
      return Bun.spawn(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", ...args], {
        stdout: "pipe",
        stderr: "pipe",
      });
    } catch (error) {
      throw new Error(`ffmpeg is required to write final skybox formats: ${(error as Error).message}`);
    }
  })();
  if (await ffmpeg.exited === 0) return;
  throw new Error(`ffmpeg failed while writing a final skybox format:\n${await new Response(ffmpeg.stderr).text()}`);
}

async function writeFinalSkyboxFormats(projectRoot: string, png: Uint8Array): Promise<void> {
  const pngPath = join(projectRoot, `${FINAL_SKYBOX_BASENAME}.png`);
  const webpPath = join(projectRoot, `${FINAL_SKYBOX_BASENAME}.webp`);
  await writeAtomically(pngPath, png);
  await Promise.all([
    runFfmpeg(["-i", pngPath, "-frames:v", "1", "-c:v", "libwebp", "-lossless", "1", webpPath]),
  ]);
}

async function createMaskView(skyboxPath: string): Promise<{ view: Bun.WebView; assetUrl: (path: string) => string; close: () => Promise<void> }> {
  const assets = new Map<string, string>();
  let assetId = 0;
  const server = Bun.serve({
    port: 0,
    fetch(request) {
      const url = new URL(request.url);
      if (url.pathname === "/") return new Response(Bun.file(join(import.meta.dir, "apply-skybox-mask", "mask.html")), { headers: { "content-type": "text/html; charset=utf-8" } });
      if (url.pathname === "/mask.js") return new Response(Bun.file(join(import.meta.dir, "apply-skybox-mask", "mask.js")), { headers: { "content-type": "text/javascript; charset=utf-8" } });
      if (url.pathname === "/asset/skybox") return new Response(Bun.file(skyboxPath));
      const path = assets.get(url.pathname.slice("/asset/file/".length));
      return path ? new Response(Bun.file(path)) : new Response("Not found.", { status: 404 });
    },
  });
  const view = new Bun.WebView({ width: 1, height: 1, backend: { type: "chrome", url: false, argv: ["--disable-gpu=false", "--enable-gpu"] } });
  await view.navigate(`http://127.0.0.1:${server.port}/`);
  await view.evaluate("skyboxMaskReady");
  return {
    view,
    assetUrl(path) {
      const id = String(assetId++);
      assets.set(id, path);
      return `http://127.0.0.1:${server.port}/asset/file/${id}`;
    },
    async close() {
      await view.close();
      server.stop();
    },
  };
}

async function main(): Promise<void> {
  let options = parseOptions(process.argv.slice(2));
  const colmapFiles = await findColmapFiles(options.projectRoot);
  if (!await existing(colmapFiles.camerasPath)) usage(`Missing ${colmapFiles.camerasPath}`);
  if (!await existing(colmapFiles.imagesPath)) usage(`Missing ${colmapFiles.imagesPath}`);
  if (!await existing(options.skyboxPath)) usage(`Missing skybox ${options.skyboxPath}`);
  const calibrations = parseCameras(await Bun.file(colmapFiles.camerasPath).text());
  const images = parseImages(await Bun.file(colmapFiles.imagesPath).text());
  if (!images.length) throw new Error("images.txt contains no registered images.");
  const depthMapsByImage = await depthMaps(options.projectRoot, images);
  const anchoredDepthMaps = depthMapsByImage
    ? [...depthMapsByImage.values()].filter((depth) => depth.anchor !== undefined).length
    : 0;
  if (options.preview) options = await confirmPreview(options, calibrations, images, depthMapsByImage);
  await mkdir(join(options.projectRoot, "masks"), { recursive: true });


  const { view, assetUrl, close } = await createMaskView(options.skyboxPath);
  try {
    console.log("Rendering final oriented skybox...");
    const finalDataUrl = await view.evaluate(`renderSkybox(${JSON.stringify({
      yaw: options.yaw,
      pitch: options.pitch,
      roll: options.roll,
      x: options.x,
      y: options.y,
      z: options.z,
    } satisfies SkyboxRenderTask)})`) as string;
    const finalComma = finalDataUrl.indexOf(",");
    if (finalComma < 0) throw new Error("Skybox renderer returned invalid PNG data.");
    await writeFinalSkyboxFormats(options.projectRoot, Buffer.from(finalDataUrl.slice(finalComma + 1), "base64"));
    const finalPngPath = join(options.projectRoot, `${FINAL_SKYBOX_BASENAME}.png`);
    const finalMetadata = await Bun.file(finalPngPath).image().metadata();
    if (!finalMetadata.width || !finalMetadata.height) throw new Error(`Could not decode final skybox ${finalPngPath}.`);
    console.log(`Final skybox: ${finalPngPath} (${finalMetadata.width}x${finalMetadata.height}; PNG, WebP, EXR).`);

    console.log(`Applying skybox masks to ${images.length} image(s); tolerance ${options.tolerance.toFixed(2)}${depthMapsByImage ? `; depth gated${anchoredDepthMaps ? `; ${anchoredDepthMaps} anchored` : ""}` : ""}.`);
    for (const [index, image] of images.entries()) {
      const calibration = calibrations.get(image.cameraId);
      if (!calibration) throw new Error(`Image ${image.name} references missing camera ${image.cameraId}.`);
      const imagePath = await registeredImagePath(options.projectRoot, image.name);
      if (!imagePath) throw new Error(`Registered image is missing: ${join(options.projectRoot, "images", ...image.name.split(/[\\/]/))}`);
      const outputPaths = await maskPaths(options.projectRoot, imagePath);
      const existingMaskPaths: string[] = [];
      for (const path of outputPaths) if (await existing(path)) existingMaskPaths.push(path);
      const depth = depthMapsByImage?.get(image.name);
      const task: MaskTask = {
        imageUrl: assetUrl(imagePath),
        maskUrls: existingMaskPaths.map(assetUrl),
        calibration,
        ...(depth ? { depthUrl: assetUrl(depth.path), depthAnchor: depth.anchor } : {}),
        skyUrl: "/asset/skybox",
        cameraToThreeWorld: cameraToThreeWorld(image),
        tolerance: options.tolerance,
        yaw: options.yaw,
        pitch: options.pitch,
        roll: options.roll,
        x: options.x,
        y: options.y,
        z: options.z,
        horizon: options.horizon,
        cleanup: options.cleanup,
      };
      const result = await view.evaluate(`applySkyboxMask(${JSON.stringify(task)})`) as MaskResult;
      const comma = result.dataUrl.indexOf(",");
      if (comma < 0) throw new Error(`Mask renderer returned invalid PNG data for ${image.name}.`);
      const png = Buffer.from(result.dataUrl.slice(comma + 1), "base64");
      await Promise.all(outputPaths.map((path) => writeAtomically(path, png)));
      const percent = (100 * result.skyMaskedPixels / result.pixels).toFixed(1);
      const mergedPercent = (100 * result.mergedMaskedPixels / result.pixels).toFixed(1);
      console.log(`[${index + 1}/${images.length}] ${image.name}: sky ${percent}% · merged mask ${mergedPercent}%`);
    }
  } finally {
    await close();
  }
}

await main();
