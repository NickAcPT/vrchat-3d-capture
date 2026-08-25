import { mkdir, readdir, rename, stat, unlink } from "node:fs/promises";
import { basename, dirname, extname, join, relative } from "node:path";
import { pathToFileURL } from "node:url";
import osc from "osc";

type OscArgument = { type: "i" | "f" | "T" | "F"; value?: number | boolean };

type UserCameraPose = readonly [number, number, number, number, number, number];

type UserCameraPosition = readonly [number, number, number];

type SkyboxFace = {
  name: string;
  rotation: readonly [number, number, number];
};
type CapturedFace = SkyboxFace & {
  path: string;
  width: number;
  height: number;
};

type CapturedPhoto = {
  path: string;
  size: number;
  width: number;
  height: number;
};

const VRCHAT_HOST = "127.0.0.1";
const VRCHAT_PORT = 9000;
const PHOTO_EXTENSIONS: Record<string, true> = { ".png": true, ".jpg": true, ".jpeg": true, ".webp": true };

// Reference Player captures report fy=2468.572 at Zoom=45 and fy=4937.143
// at Zoom=90. Use Zoom=20, projected to fy=1097.143, for near-90° vertical coverage.
const SKYBOX_ZOOM = 20;
const SKYBOX_TAN_VERTICAL = 1080 / (4937.14306640625 * SKYBOX_ZOOM / 90);
const SKYBOX_PROJECTION_OVERSCAN = 1;
const SKYBOX_CAMERA_MODE = 1;
const SKYBOX_APERTURE = 32;
const SKYBOX_FOCAL_DISTANCE = 10;
const SKYBOX_EXPOSURE = 0;

const SKYBOX_FACES: readonly SkyboxFace[] = [
  { name: "front", rotation: [0, 0, 0] },
  { name: "right", rotation: [0, 90, 0] },
  { name: "back", rotation: [0, 180, 0] },
  { name: "left", rotation: [0, 270, 0] },
  { name: "up", rotation: [-90, 0, 0] },
  { name: "down", rotation: [90, 0, 0] },
  { name: "up-front", rotation: [-45, 0, 0] },
  { name: "up-right", rotation: [-45, 90, 0] },
  { name: "up-back", rotation: [-45, 180, 0] },
  { name: "up-left", rotation: [-45, 270, 0] },
  { name: "down-front", rotation: [45, 0, 0] },
  { name: "down-right", rotation: [45, 90, 0] },
  { name: "down-back", rotation: [45, 180, 0] },
  { name: "down-left", rotation: [45, 270, 0] },
];

function option(name: string, fallback: number): number {
  const value = Bun.argv.find((argument) => argument.startsWith(`--${name}=`));
  if (!value) return fallback;

  const parsed = Number(value.slice(name.length + 3));
  if (!Number.isFinite(parsed) || parsed < 0) {
    throw new Error(`--${name} must be a non-negative number; received ${value}`);
  }
  return parsed;
}

function positionOption(): UserCameraPosition {
  const option = Bun.argv.find((argument) => argument.startsWith("--position="));
  const values = (option?.slice("--position=".length) ?? "0,0,5000").split(",").map(Number) as [number, number, number];
  if (values.length !== 3 || values.some((value) => !Number.isFinite(value))) {
    throw new Error("--position must contain three finite comma-separated x,y,z values.");
  }
  return values as UserCameraPosition;
}


async function listPhotos(root: string): Promise<Map<string, number>> {
  const photos = new Map<string, number>();

  async function scan(directory: string): Promise<void> {
    const entries = await readdir(directory, { withFileTypes: true });
    await Promise.all(entries.map(async (entry) => {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) {
        await scan(path);
      } else if (entry.isFile() && PHOTO_EXTENSIONS[extname(entry.name).toLowerCase()]) {
        photos.set(path, (await stat(path)).size);
      }
    }));
  }

  await scan(root);
  return photos;
}

async function findNewPhoto(root: string, before: Map<string, number>, timeoutMilliseconds: number): Promise<CapturedPhoto> {
  const deadline = Date.now() + timeoutMilliseconds;

  while (Date.now() < deadline) {
    const after = await listPhotos(root);
    for (const [path, size] of after) {
      if (before.get(path) === size || size === 0) continue;

      // VRChat writes PNGs asynchronously. A successful native decode proves the write completed.
      try {
        const { width, height } = await Bun.file(path).image().metadata();
        if (width > 0 && height > 0) return { path, size, width, height };
      } catch {
        // The file is visible before its final bytes have been written; keep polling.
      }
    }
    await Bun.sleep(250);
  }

  throw new Error(`No new VRChat photo appeared in ${root} within ${timeoutMilliseconds / 1000} seconds.`);
}

function connectOsc(): Promise<osc.UDPPort> {
  const { promise, resolve, reject } = Promise.withResolvers<osc.UDPPort>();
  const port = new osc.UDPPort({
    localAddress: "127.0.0.1",
    localPort: 0,
    remoteAddress: VRCHAT_HOST,
    remotePort: VRCHAT_PORT,
  });
  port.once("ready", () => resolve(port));
  port.once("error", reject);
  port.open();
  return promise;
}

function send(port: osc.UDPPort, address: string, ...args: OscArgument[]): void {
  port.send({ address, args });
}

async function captureFace(
  port: osc.UDPPort,
  photoRoot: string,
  outputDirectory: string,
  position: UserCameraPosition,
  face: SkyboxFace,
  photoTimeout: number,
): Promise<CapturedFace> {
  const pose: UserCameraPose = [...position, ...face.rotation] as UserCameraPose;
  const before = await listPhotos(photoRoot);
  send(port, "/usercamera/Pose", ...pose.map((value) => ({ type: "f" as const, value })));
  await Bun.sleep(500);
  send(port, "/usercamera/Capture", { type: "T", value: true });
  await Bun.sleep(50);
  send(port, "/usercamera/Capture", { type: "F", value: false });

  const photo = await findNewPhoto(photoRoot, before, photoTimeout);
  const path = join(outputDirectory, `${face.name}${extname(photo.path).toLowerCase()}`);
  await rename(photo.path, path);
  await Bun.sleep(1_000);
  return { ...face, path, width: photo.width, height: photo.height };
}

async function stitchSkybox(captures: readonly CapturedFace[], outputPath: string, width: number): Promise<void> {
  const height = width / 2;
  if (!Number.isInteger(height)) throw new Error("--width must be even.");
  const faces = captures.map(({ name, path, rotation }) => ({ name, rotation, url: pathToFileURL(path).href }));

  const stitchInputPath = join(dirname(outputPath), "stitch-input.html");
  await Bun.write(stitchInputPath, "<!doctype html><body style='margin:0;overflow:hidden'></body>");
  await using view = new Bun.WebView({
    width,
    height,
    backend: { type: "chrome", url: false, argv: ["--allow-file-access-from-files"] },
  });
  await view.navigate(pathToFileURL(stitchInputPath).href);
  await view.evaluate(`(async () => {
    const faces = ${JSON.stringify(faces)};
    const images = await Promise.all(faces.map(({ url }) => new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error(\`Could not load \${url}\`));
      image.src = url;
    })));
    const source = images.map((image) => {
      const canvas = document.createElement("canvas");
      canvas.width = image.width;
      canvas.height = image.height;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(image, 0, 0);
      return { width: image.width, height: image.height, pixels: context.getImageData(0, 0, image.width, image.height).data };
    });
    const output = document.createElement("canvas");
    output.width = ${width};
    output.height = ${height};
    document.body.append(output);
    const context = output.getContext("2d");
    const result = context.createImageData(output.width, output.height);
    const tanVertical = ${SKYBOX_TAN_VERTICAL * SKYBOX_PROJECTION_OVERSCAN};
    const bases = faces.map(({ rotation: [pitch, yaw] }) => {
      const pitchRadians = pitch * Math.PI / 180;
      const yawRadians = yaw * Math.PI / 180;
      const forward = [
        Math.sin(yawRadians) * Math.cos(pitchRadians),
        -Math.sin(pitchRadians),
        Math.cos(yawRadians) * Math.cos(pitchRadians),
      ];
      const right = [Math.cos(yawRadians), 0, -Math.sin(yawRadians)];
      const up = [
        forward[1] * right[2] - forward[2] * right[1],
        forward[2] * right[0] - forward[0] * right[2],
        forward[0] * right[1] - forward[1] * right[0],
      ];
      return { forward, up, right };
    });
    for (let y = 0; y < output.height; y++) {
      const latitude = Math.PI / 2 - (y + 0.5) * Math.PI / output.height;
      const cosLatitude = Math.cos(latitude);
      for (let x = 0; x < output.width; x++) {
        const longitude = (x + 0.5) * Math.PI * 2 / output.width - Math.PI;
        const direction = [Math.sin(longitude) * cosLatitude, Math.sin(latitude), Math.cos(longitude) * cosLatitude];
        const resultOffset = (y * output.width + x) * 4;
        let weightTotal = 0;
        let red = 0;
        let green = 0;
        let blue = 0;
        for (let face = 0; face < bases.length; face++) {
          const basis = bases[face];
          const localX = direction[0] * basis.right[0] + direction[1] * basis.right[1] + direction[2] * basis.right[2];
          const localY = direction[0] * basis.up[0] + direction[1] * basis.up[1] + direction[2] * basis.up[2];
          const localZ = direction[0] * basis.forward[0] + direction[1] * basis.forward[1] + direction[2] * basis.forward[2];
          if (localZ <= 0) continue;
          const image = source[face];
          const tanHorizontal = tanVertical * image.width / image.height;
          const horizontal = Math.abs(localX / localZ) / tanHorizontal;
          const vertical = Math.abs(localY / localZ) / tanVertical;
          if (horizontal > 1 || vertical > 1) continue;
          const u = Math.round((0.5 + localX / localZ / (2 * tanHorizontal)) * (image.width - 1));
          const v = Math.round((0.5 - localY / localZ / (2 * tanVertical)) * (image.height - 1));
          const sourceOffset = (v * image.width + u) * 4;
          const weight = 0.05 + Math.min(1 - horizontal, 1 - vertical) ** 2;
          weightTotal += weight;
          red += image.pixels[sourceOffset] * weight;
          green += image.pixels[sourceOffset + 1] * weight;
          blue += image.pixels[sourceOffset + 2] * weight;
        }
        result.data[resultOffset] = red / weightTotal;
        result.data[resultOffset + 1] = green / weightTotal;
        result.data[resultOffset + 2] = blue / weightTotal;
        result.data[resultOffset + 3] = 255;
      }
    }
    context.putImageData(result, 0, 0);
    return true;
  })()`);
  const dataUrl = await view.evaluate(`document.querySelector("canvas").toDataURL("image/png")`) as string;
  const png = Buffer.from(dataUrl.slice(dataUrl.indexOf(",") + 1), "base64");
  await new Bun.Image(png).png().write(outputPath);
  await unlink(stitchInputPath);
}

async function main(): Promise<void> {
  const position = positionOption();
  const photoTimeout = option("photo-timeout", 30_000);
  const width = option("width", 4096);
  const home = process.env.USERPROFILE;
  if (!home) throw new Error("USERPROFILE is not set; provide a Windows user profile before running this script.");

  const photoRoot = join(home, "Pictures", "VRChat");
  const outputDirectory = join(
    process.cwd(),
    "skybox-captures",
    new Date().toISOString().replace(/[.:]/g, "-"),
  );
  await mkdir(outputDirectory, { recursive: true });
  const port = await connectOsc();

  try {
    // Pin every projection-affecting camera setting before any face is captured.
    send(port, "/usercamera/Mode", { type: "i", value: SKYBOX_CAMERA_MODE });
    send(port, "/usercamera/OrientationIsLandscape", { type: "T", value: true });
    send(port, "/usercamera/AutoLevelPitch", { type: "F", value: false });
    send(port, "/usercamera/AutoLevelRoll", { type: "F", value: false });
    send(port, "/usercamera/LookAtMe", { type: "F", value: false });
    send(port, "/usercamera/SmoothMovement", { type: "F", value: false });
    send(port, "/usercamera/Zoom", { type: "f", value: SKYBOX_ZOOM });
    send(port, "/usercamera/Aperture", { type: "f", value: SKYBOX_APERTURE });
    send(port, "/usercamera/FocalDistance", { type: "f", value: SKYBOX_FOCAL_DISTANCE });
    send(port, "/usercamera/Exposure", { type: "f", value: SKYBOX_EXPOSURE });
    await Bun.sleep(150);

    const captures: CapturedFace[] = [];
    for (const face of SKYBOX_FACES) {
      console.log(`Capturing ${face.name} at rotation ${face.rotation.join(", ")}...`);
      const capture = await captureFace(port, photoRoot, outputDirectory, position, face, photoTimeout);
      captures.push(capture);
      console.log(`  ${relative(process.cwd(), capture.path)} (${capture.width}x${capture.height})`);
    }

    const outputPath = join(outputDirectory, "skybox-equirectangular.png");
    console.log(`Stitching ${captures.length} camera faces...`);
    await stitchSkybox(captures, outputPath, width);
    const output = await Bun.file(outputPath).image().metadata();
    console.log(`Skybox confirmed: ${relative(process.cwd(), outputPath)} (${output.width}x${output.height})`);
  } finally {
    port.close();
  }
}

await main();
