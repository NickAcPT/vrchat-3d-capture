import { copyFileSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, isAbsolute, join, parse, relative, resolve } from "node:path";
import { spawn, spawnSync } from "node:child_process";

export type Vec3 = { x: number; y: number; z: number };
export type Quat = { x: number; y: number; z: number; w: number };

export type FrameMetadata = {
  photoPos: Vec3;
  photoRot: Quat;
  photoIntrinsics: {
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
};

type Pose = {
  cameraPositionWorld: Vec3;
  cameraRotationWorld: Quat;
};

type CliOptions = {
  inputPath: string;
  cleanFrames: boolean;
  fovDeg: number;
  debug: boolean;
  debugDir?: string;
  centerData: boolean;
  extractDepth: boolean;
  extractNormals: boolean;
  fps?: number | undefined;
  greenscreenColor?: string;
  weirdColourFix: boolean;
  extractAllCameras: boolean;
  // Decode the lidar capture layout (CameraDataHUD with _LidarMode on)
  // instead of the HUD metadata strip.
  lidar: boolean;
};

type FrameSet = {
  kind: "video" | "image-folder";
  framesDir: string;
  framePaths: readonly string[];
  imagePaths: readonly string[];
};

// ===========================================================================
// HUD mode (default) layout
// ===========================================================================
// Pixel and cell layout for the metadata strip (bottom of each frame).
// Each cell is an NxN pixel block that encodes one bit/byte across rows.
export const CELL_SIZE = 8; // pixels per cell side

// Payload layout (how many floats/bytes/bits are encoded in a strip)
export const PAYLOAD_FLOAT_COUNT = 11; // position + quaternion + intrinsics
export const PAYLOAD_BYTE_COUNT = PAYLOAD_FLOAT_COUNT * 4; // bytes
export const PAYLOAD_BIT_COUNT = PAYLOAD_BYTE_COUNT * 8; // bits

// Bitgrid geometry (columns correspond to bits per byte row)
export const BIT_COLUMNS = 8; // bits per byte
export const BIT_ROWS = PAYLOAD_BYTE_COUNT; // number of byte-rows in the strip

// Cell/grid derived values
export const CELL_COUNT = BIT_COLUMNS; // cells across per row
export const STRIP_WIDTH = CELL_SIZE * CELL_COUNT; // pixels across the strip
export const STRIP_ROW_COUNT = BIT_ROWS; // rows of cells in the strip
export const STRIP_HEIGHT = CELL_SIZE * STRIP_ROW_COUNT; // pixels tall the strip

// Packed map panel reconstruction layout (segments packed horizontally when extracting maps)
export const DEPTH_SEGMENT_COUNT = 3;
export const DEPTH_CROP_FRACTION = 1 / DEPTH_SEGMENT_COUNT; // fraction of width used per reconstructed map


// Depth is a 12-bit logarithmic value. The upper eight bits are carried in
// luma; the lower four bits are carried by a zero-luma red/blue residual.
// Chroma loss therefore degrades precision to eight bits instead of destroying
// the depth signal.
function decodeSrgbChannel(value: number): number {
  const srgb = Math.max(0, Math.min(255, value)) / 255;
  return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
}

export function decodeDepthRgb12(red: number, green: number, blue: number): number {
  const linearRed = decodeSrgbChannel(red);
  const linearGreen = decodeSrgbChannel(green);
  const linearBlue = decodeSrgbChannel(blue);
  const luma = Math.max(0, Math.min(1, 0.2126 * linearRed + 0.7152 * linearGreen + 0.0722 * linearBlue));
  const highByte = Math.round(luma * 255);
  if (highByte === 0) return 0;
  if (highByte === 255) return 1;

  const chromaAmplitude = Math.min(luma, 1 - luma) / 2.94459833795;
  if (chromaAmplitude <= 0) return highByte * 16 / 4095;

  const chroma = Math.max(-1, Math.min(1, (linearRed - linearGreen) / chromaAmplitude));
  const lowNibble = Math.round((chroma * 0.5 + 0.5) * 15);
  return (highByte * 16 + lowNibble) / 4095;
}

// Position/quat/intrinsics byte layout within the decoded payload bytes
const POSITION_COMPONENT_COUNT = 3; // x,y,z
const POSITION_COMPONENT_STRIDE = 4; // bytes per float
const POSITION_BYTE_OFFSET = 0; // position starts at byte 0 in payload
const POSITION_BYTE_COUNT = POSITION_COMPONENT_COUNT * POSITION_COMPONENT_STRIDE;
const PHOTO_QUAT_BYTE_OFFSET = POSITION_BYTE_OFFSET + POSITION_BYTE_COUNT; // quaternion follows position
const QUAT_COMPONENT_COUNT = 4; // x,y,z,w
const PHOTO_QUAT_BYTE_COUNT = QUAT_COMPONENT_COUNT * POSITION_COMPONENT_STRIDE;
const PHOTO_INTRINSICS_BYTE_OFFSET = PHOTO_QUAT_BYTE_OFFSET + PHOTO_QUAT_BYTE_COUNT; // intrinsics follow quaternion
const SUPPORTED_IMAGE_EXTENSIONS: Record<string, true> = {
  ".png": true,
  ".jpg": true,
  ".jpeg": true,
  ".webp": true,
  ".bmp": true,
  ".tif": true,
  ".tiff": true,
};

let DEBUG_MODE = false;
let GLOBAL_FRAME_RATE: number | undefined = undefined;
const DEFAULT_GREENSCREEN_COLOR = "#00ff00";
const textDecoder = new TextDecoder();

function usage(): never {
  console.error(
    [
      "Usage:",
      "  bun run extract-frames-to-colmap.ts <video-or-images-folder> [--clean-frames] [--fov-deg 60] [--debug] [--debug-dir strips_debug] [--no-center-data] [--extract-depth] [--extract-normals] [--extract-all-cameras] [--greenscreen ['#00ff00']] [--weird-colour-fix] [--lidar]",
      "",
      "Modes:",
      "  (default)  HUD capture: metadata strip + optional depth/normal panels.",
      "  --lidar    Lidar capture (CameraDataHUD with Lidar Mode on): 2x2 layout of RGB +",
      "             encoded depth samples; also writes the samples to points3D.txt.",
      "             Not combinable with --extract-depth, --extract-normals or --debug-dir.",
      "",
      "Requirements:",
      "  - ffmpeg in PATH",
      "  - ffprobe in PATH",
    ].join("\n")
  );
  process.exit(1);
}

function parseArgs(argv: string[]): CliOptions {
  if (argv.length < 3) {
    usage();
  }

  const inputPathArg = argv[2];
  if (!inputPathArg) {
    usage();
  }
  const inputPath = resolve(inputPathArg);
  let cleanFrames = true;
  let fovDeg = 60;
  let debug = false;
  let debugDir: string | undefined;
  let centerData = true;
  let extractDepth = false;
  let extractNormals = false;
  let fps: number | undefined;
  let greenscreenColor: string | undefined;
  let weirdColourFix = false;
  let extractAllCameras = false;
  let lidar = false;

  for (let i = 3; i < argv.length; i++) {
    const arg = argv[i];

    if (arg === "--clean-frames") {
      cleanFrames = true;
      continue;
    }

    if (arg === "--debug") {
      debug = true;
      continue;
    }

    if (arg === "--no-center-data") {
      centerData = false;
      continue;
    }

    if (arg === "--extract-depth") {
      extractDepth = true;
      continue;
    }

    if (arg === "--extract-normals") {
      extractNormals = true;
      continue;
    }

    if (arg === "--extract-all-cameras") {
      extractAllCameras = true;
      continue;
    }

    if (arg === "--lidar") {
      lidar = true;
      continue;
    }

    if (arg === "--weird-colour-fix") {
      weirdColourFix = true;
      continue;
    }

    if (arg === "--greenscreen") {
      const next = argv[i + 1];
      if (next && !next.startsWith("--")) {
        if (!/^#[0-9a-fA-F]{6}$/.test(next)) {
          throw new Error("--greenscreen color must use #RRGGBB format");
        }
        greenscreenColor = next.toLowerCase();
        i++;
      } else {
        greenscreenColor = DEFAULT_GREENSCREEN_COLOR;
      }
      continue;
    }

    if (arg === "--debug-dir") {
      const next = argv[i + 1];
      if (!next) {
        throw new Error("Missing value for --debug-dir");
      }
      debugDir = next;
      i++;
      continue;
    }

    if (arg === "--fov-deg") {
      const next = argv[i + 1];
      if (!next) {
        throw new Error("Missing value for --fov-deg");
      }
      const parsed = Number(next);
      if (!Number.isFinite(parsed) || parsed <= 0 || parsed >= 179) {
        throw new Error("--fov-deg must be a number between 0 and 179");
      }
      fovDeg = parsed;
      i++;
      continue;
    }

    if (arg === "--fps") {
      const next = argv[i + 1];
      if (!next) {
        throw new Error("Missing value for --fps");
      }
      const parsed = Number(next);
      if (!Number.isFinite(parsed) || parsed <= 0) {
        throw new Error("--fps must be a positive number");
      }
      // allow fractional fps
      fps = parsed;
      i++;
      continue;
    }

    throw new Error(`Unknown argument: ${arg}`);
  }

  return {
    inputPath,
    cleanFrames,
    fovDeg,
    debug,
    debugDir,
    centerData,
    extractDepth,
    extractNormals,
    fps,
    greenscreenColor,
    weirdColourFix,
    extractAllCameras,
    lidar,
  };
}

export function runOrThrow(command: string, args: string[], captureStdout = true): Buffer {
  const printableCmd = [command, ...args.map((a) => (a.includes(" ") ? `"${a}"` : a))].join(" ");
  if (DEBUG_MODE) {
    console.log(`[exec] ${printableCmd}`);
  }

  const toBytes = (output: string | Uint8Array | null | undefined): Uint8Array =>
    typeof output === "string" ? Buffer.from(output) : new Uint8Array(output ?? new Uint8Array());

  let stdout: Uint8Array;
  let stderr: Uint8Array;
  let status: number | null;
  let spawnError: unknown;

  if (typeof Bun !== "undefined") {
    const proc = Bun.spawnSync([command, ...args], {
      stdout: "pipe",
      stderr: "pipe",
    });
    stdout = toBytes(proc.stdout);
    stderr = toBytes(proc.stderr);
    status = proc.exitCode;
  } else {
    const result = spawnSync(command, args, {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: null,
      maxBuffer: 64 * 1024 * 1024,
    });
    stdout = toBytes(result.stdout);
    stderr = toBytes(result.stderr);
    status = result.status;
    spawnError = result.error;
  }

  const stderrText = textDecoder.decode(stderr);
  const stdoutText = textDecoder.decode(stdout);

  if (DEBUG_MODE) {
    if (stderrText.trim().length > 0) {
      console.log(`[stderr:${command}]\n${stderrText}`);
    }

    if (!captureStdout && stdoutText.trim().length > 0) {
      console.log(`[stdout:${command}]\n${stdoutText}`);
    }
  }

  if (spawnError) {
    throw spawnError;
  }

  if (status !== 0) {
    throw new Error(
      `${command} failed with code ${status}.\nCommand: ${printableCmd}\nStderr:\n${stderrText}\nStdout:\n${stdoutText}`
    );
  }

  return Buffer.from(captureStdout ? stdout : new Uint8Array());
}

function runText(command: string, args: string[]): string {
  const output = runOrThrow(command, args, true);
  return output.toString("utf8").trim();
}

function getInputKind(inputPath: string): "video" | "image-folder" {
  const st = statSync(inputPath, { throwIfNoEntry: false });
  if (st?.isFile()) {
    return "video";
  }
  if (st?.isDirectory()) {
    return "image-folder";
  }
  throw new Error(`Input must be a video file or image folder: ${inputPath}`);
}

export function getMediaDimensions(mediaPath: string): { width: number; height: number } {
  const out = runText("ffprobe", [
    "-v",
    "error",
    "-select_streams",
    "v:0",
    "-show_entries",
    "stream=width,height",
    "-of",
    "csv=s=x:p=0",
    mediaPath,
  ]);

  const [wStr, hStr] = out.split("x");
  const width = Number(wStr);
  const height = Number(hStr);

  if (!Number.isFinite(width) || !Number.isFinite(height)) {
    throw new Error(`Could not parse media dimensions for ${mediaPath} from ffprobe output: ${out}`);
  }

  return { width, height };
}

// ---------------------------------------------------------------------------
// ffmpeg / frame-file helpers (shared by both modes)
// ---------------------------------------------------------------------------
const FFMPEG_QUIET_ARGS = ["-hide_banner", "-loglevel", "error"] as const;
// Extracted video frames are always named like this inside their directory.
const FRAME_SEQUENCE_PATTERN = "frame_%06d.png";

function frameRateArgs(): string[] {
  return GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
}

function removeMatchingFiles(dir: string, matches: (name: string) => boolean): void {
  for (const name of readdirSync(dir)) {
    if (matches(name)) {
      rmSync(join(dir, name));
    }
  }
}

const endsWithIgnoreCase = (suffix: string) => (name: string) => name.toLowerCase().endsWith(suffix);

function cleanImageFiles(dir: string): void {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.isFile() && SUPPORTED_IMAGE_EXTENSIONS[extname(entry.name).toLowerCase()]) {
      rmSync(join(dir, entry.name));
    }
  }
}

function extractFrames(
  videoPath: string,
  framesDir: string,
  cleanFrames: boolean,
  weirdColourFix: boolean
): void {
  mkdirSync(framesDir, { recursive: true });

  if (cleanFrames) {
    removeMatchingFiles(framesDir, endsWithIgnoreCase(".png"));
  }

  const filters = [
    ...(weirdColourFix
      ? ["scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=pc:out_range=pc,format=rgb24"]
      : []),
    ...(GLOBAL_FRAME_RATE ? [`fps=${GLOBAL_FRAME_RATE}`] : []),
  ];
  const vfArgs = filters.length > 0 ? ["-vf", filters.join(",")] : [];
  const pixelFormatArgs = weirdColourFix ? ["-pix_fmt", "rgb24"] : [];

  runOrThrow(
    "ffmpeg",
    [
      ...FFMPEG_QUIET_ARGS,
      "-y",
      "-i",
      videoPath,
      ...vfArgs,
      ...pixelFormatArgs,
      "-fps_mode",
      "passthrough",
      join(framesDir, FRAME_SEQUENCE_PATTERN),
    ],
    false
  );
}

// Extracts a video into `framesDir` and lists the extracted frames.
function extractVideoFrames(opts: CliOptions, framesDir: string): string[] {
  extractFrames(opts.inputPath, framesDir, opts.cleanFrames, opts.weirdColourFix);
  const framePaths = listFramePaths(framesDir);
  if (framePaths.length === 0) {
    throw new Error("No frames were found.");
  }
  return framePaths;
}

function runSingleImageFfmpeg(inputPath: string, outputPath: string, processingArgs: readonly string[]): void {
  runOrThrow(
    "ffmpeg",
    [...FFMPEG_QUIET_ARGS, "-y", "-i", inputPath, ...processingArgs, "-frames:v", "1", outputPath],
    false
  );
}

// Runs the same ffmpeg processing over the extracted frame_%06d.png sequence
// in `sequenceDir`, once per output pattern.
function runFrameSequenceFfmpeg(
  sequenceDir: string,
  processingArgs: readonly string[],
  outputPatterns: readonly string[]
): void {
  for (const outputPattern of outputPatterns) {
    runOrThrow(
      "ffmpeg",
      [
        ...FFMPEG_QUIET_ARGS,
        "-y",
        ...frameRateArgs(),
        "-start_number",
        "1",
        "-i",
        join(sequenceDir, FRAME_SEQUENCE_PATTERN),
        "-fps_mode",
        "passthrough",
        ...processingArgs,
        outputPattern,
      ],
      false
    );
  }
}

// Image folders: runs ffmpeg once per image, writing the first of
// `outputPaths(image)` and copying it to the rest.
function runPerImageFfmpeg(
  inputPaths: readonly string[],
  processingArgs: readonly string[],
  outputPaths: (inputPath: string) => readonly string[]
): void {
  for (const inputPath of inputPaths) {
    const [renderedPath, ...copyPaths] = outputPaths(inputPath);
    if (!renderedPath) {
      continue;
    }
    runSingleImageFfmpeg(inputPath, renderedPath, processingArgs);
    for (const copyPath of copyPaths) {
      copyFileSync(renderedPath, copyPath);
    }
  }
}

function getMapPackedDimensionsExpressions(): { width: string; height: string } {
  return {
    width: `ceil(iw*${DEPTH_CROP_FRACTION / DEPTH_SEGMENT_COUNT})`,
    height: `ih`,
  };
}

function getMapPanelXExpression(panelOffsetFromRight: number): string {
  if (!Number.isInteger(panelOffsetFromRight) || panelOffsetFromRight < 0) {
    throw new Error(`Map panel offset must be a non-negative integer, got ${panelOffsetFromRight}`);
  }

  const dims = getMapPackedDimensionsExpressions();
  return `iw-${panelOffsetFromRight + 1}*${dims.width}`;
}

function getMapReconstructionFilterGraph(
  finalWidth: number,
  finalHeight: number,
  panelOffsetFromRight: number,
  labelBase: string,
  scaleFlags: "bilinear" | "neighbor"
): string {
  if (!Number.isInteger(finalWidth) || finalWidth <= 0 || !Number.isInteger(finalHeight) || finalHeight <= 0) {
    throw new Error(`Map output dimensions must be positive integers, got ${finalWidth}x${finalHeight}`);
  }

  const dims = getMapPackedDimensionsExpressions();
  const sourceX = getMapPanelXExpression(panelOffsetFromRight);
  const packedLabels = Array.from({ length: DEPTH_SEGMENT_COUNT }, (_, index) => `[${labelBase}Packed${index}]`).join("");
  const segmentFilters = Array.from({ length: DEPTH_SEGMENT_COUNT }, (_, index) => {
    const segmentHeight = `floor(ih/${DEPTH_SEGMENT_COUNT})`;
    const sourceY = `(${DEPTH_SEGMENT_COUNT - 1 - index})*${segmentHeight}`;
    return `[${labelBase}Packed${index}]crop=iw:${segmentHeight}:0:${sourceY}[${labelBase}Segment${index}]`;
  });
  const segmentOutputs = Array.from({ length: DEPTH_SEGMENT_COUNT }, (_, index) => `[${labelBase}Segment${index}]`).join("");

  return [
    `[0:v]crop=${dims.width}:${dims.height}:${sourceX}:0,split=${DEPTH_SEGMENT_COUNT}${packedLabels}`,
    ...segmentFilters,
    `${segmentOutputs}hstack=inputs=${DEPTH_SEGMENT_COUNT}[${labelBase}]`,
    `[${labelBase}]scale=${finalWidth}:${finalHeight}:flags=${scaleFlags}[out]`,
  ].join(";");
}

function greenscreenKeyFilters(greenscreenColor: string): string[] {
  return [
    "format=rgba",
    `colorkey=color=0x${greenscreenColor.slice(1)}:similarity=0.01:blend=0`,
    "alphaextract",
  ];
}

// HUD mode mask: greenscreen key (or all white), with the metadata strip and
// any extracted map panels blacked out.
function buildMaskFilter(excludedMapPanelCount: number, greenscreenColor?: string): string {
  if (!Number.isInteger(excludedMapPanelCount) || excludedMapPanelCount < 0) {
    throw new Error(`Excluded map panel count must be a non-negative integer, got ${excludedMapPanelCount}`);
  }

  const filters = greenscreenColor
    ? greenscreenKeyFilters(greenscreenColor)
    : ["format=rgba", "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill"];

  filters.push(`drawbox=x=0:y=ih-${STRIP_HEIGHT}:w=${STRIP_WIDTH}:h=${STRIP_HEIGHT}:color=black:t=fill`);

  if (excludedMapPanelCount > 0) {
    const dims = getMapPackedDimensionsExpressions();
    filters.push(
      `drawbox=x=iw-${excludedMapPanelCount}*${dims.width}:y=0:w=${excludedMapPanelCount}*${dims.width}:h=${dims.height}:color=black:t=fill`
    );
  }

  return filters.join(",");
}

// Writes one mask per COLMAP image, both next to the image (`<name>.mask.png`)
// and into `masksDir`. `imagesDir` holds the images; for video input it holds
// them as the frame_%06d.png sequence.
function exportMasks(
  kind: "video" | "image-folder",
  imagesDir: string,
  imagePaths: readonly string[],
  masksDir: string,
  cleanExisting: boolean,
  maskFilter: string
): void {
  mkdirSync(masksDir, { recursive: true });

  if (cleanExisting) {
    removeMatchingFiles(imagesDir, endsWithIgnoreCase(".mask.png"));
    removeMatchingFiles(masksDir, endsWithIgnoreCase(kind === "image-folder" ? ".mask.png" : ".png"));
  }

  if (kind === "image-folder") {
    runPerImageFfmpeg(imagePaths, ["-vf", maskFilter], (imagePath) => {
      const maskName = `${basename(imagePath)}.mask.png`;
      return [join(imagesDir, maskName), join(masksDir, maskName)];
    });
    return;
  }

  runFrameSequenceFfmpeg(imagesDir, ["-vf", maskFilter], [
    join(imagesDir, "frame_%06d.mask.png"),
    join(masksDir, "frame_%06d.png"),
  ]);
}

// Reconstructs one packed depth/normal panel per frame into `outputDir`
// (`<name>.<mapName>.png` for image folders, `<mapName>_%06d.png` for video).
// With `alsoBesideFrames`, video frames also get `frame_%06d.<mapName>.png`
// next to them.
function exportPackedPanelMaps(
  frameSet: FrameSet,
  outputDir: string,
  cleanExisting: boolean,
  finalWidth: number,
  finalHeight: number,
  panelOffsetFromRight: number,
  mapName: string,
  scaleFlags: "bilinear" | "neighbor",
  alsoBesideFrames: boolean
): void {
  mkdirSync(outputDir, { recursive: true });
  const processingArgs = [
    "-filter_complex",
    getMapReconstructionFilterGraph(finalWidth, finalHeight, panelOffsetFromRight, mapName, scaleFlags),
    "-map",
    "[out]",
  ];

  if (frameSet.kind === "image-folder") {
    if (cleanExisting) {
      removeMatchingFiles(outputDir, endsWithIgnoreCase(`.${mapName}.png`));
    }
    runPerImageFfmpeg(frameSet.framePaths, processingArgs, (framePath) => [
      join(outputDir, `${basename(framePath)}.${mapName}.png`),
    ]);
    return;
  }

  if (cleanExisting) {
    if (alsoBesideFrames) {
      removeMatchingFiles(frameSet.framesDir, endsWithIgnoreCase(`.${mapName}.png`));
    }
    removeMatchingFiles(outputDir, (name) => name.startsWith(`${mapName}_`) && name.toLowerCase().endsWith(".png"));
  }

  runFrameSequenceFfmpeg(frameSet.framesDir, processingArgs, [
    ...(alsoBesideFrames ? [join(frameSet.framesDir, `frame_%06d.${mapName}.png`)] : []),
    join(outputDir, `${mapName}_%06d.png`),
  ]);
}

function listFramePaths(framesDir: string): string[] {
  return readdirSync(framesDir)
    .filter((name) => name.startsWith("frame_") && /\.png$/i.test(name) && !/\.(mask|depth|normal)\.png$/i.test(name))
    .sort((a, b) => a.localeCompare(b))
    .map((name) => join(framesDir, name));
}

function listFolderFramePaths(folderPath: string): string[] {
  const framePaths = readdirSync(folderPath, { withFileTypes: true })
    .filter((entry) => entry.isFile() && SUPPORTED_IMAGE_EXTENSIONS[extname(entry.name).toLowerCase()])
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b))
    .map((name) => join(folderPath, name));

  if (framePaths.length === 0) {
    throw new Error(`No supported image files found in folder: ${folderPath}`);
  }
  return framePaths;
}

function exportFolderFrames(sourceFramePaths: readonly string[], framesDir: string, cleanExisting: boolean): string[] {
  mkdirSync(framesDir, { recursive: true });

  if (cleanExisting) {
    cleanImageFiles(framesDir);
  }

  return sourceFramePaths.map((sourceFramePath) => {
    const imagePath = join(framesDir, basename(sourceFramePath));
    copyFileSync(sourceFramePath, imagePath);
    return imagePath;
  });
}

function sampleCellRgba(rawRgba: Buffer, cellIndex: number, rowIndex: number): [number, number, number, number] {
  // Average the center of the cell to reduce macroblock/compression noise.
  const startX = cellIndex * CELL_SIZE + 2;
  const endX = cellIndex * CELL_SIZE + 6;
  const rowStart = rowIndex * CELL_SIZE;
  const startY = rowStart + 2;
  const endY = rowStart + 6;

  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let aSum = 0;
  let count = 0;

  for (let y = startY; y < endY; y++) {
    for (let x = startX; x < endX; x++) {
      const idx = (y * STRIP_WIDTH + x) * 4;
      rSum += rawRgba[idx] ?? 0;
      gSum += rawRgba[idx + 1] ?? 0;
      bSum += rawRgba[idx + 2] ?? 0;
      aSum += rawRgba[idx + 3] ?? 0;
      count++;
    }
  }

  const denom = Math.max(1, count * 255);
  return [rSum / denom, gSum / denom, bSum / denom, aSum / denom];
}

function sampleCellByte(rawRgba: Buffer, cellIndex: number, rowIndex: number): number {
  const c = sampleCellRgba(rawRgba, cellIndex, rowIndex);
  const gray01Srgb = (c[0] + c[1] + c[2]) / 3;
  const gray01Linear = gray01Srgb <= 0.04045 ? gray01Srgb / 12.92 : Math.pow((gray01Srgb + 0.055) / 1.055, 2.4);
  return Math.max(0, Math.min(255, Math.round(gray01Linear * 255)));
}

function sampleCellBit(rawRgba: Buffer, cellIndex: number, rowIndex: number): 0 | 1 {
  return sampleCellByte(rawRgba, cellIndex, rowIndex) >= 128 ? 1 : 0;
}


function sampleVirtualCellByte(rawRgba: Buffer, rowIndex: number, cellIndex: number, cellsX: number): number {
  const rowStart = rowIndex * CELL_SIZE;
  const x0 = (cellIndex * STRIP_WIDTH) / cellsX;
  const x1 = ((cellIndex + 1) * STRIP_WIDTH) / cellsX;

  const startX = Math.max(0, Math.floor(x0 + (x1 - x0) * 0.25));
  const endX = Math.min(STRIP_WIDTH, Math.ceil(x0 + (x1 - x0) * 0.75));
  const startY = rowStart + 2;
  const endY = rowStart + 6;

  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let count = 0;

  for (let y = startY; y < endY; y++) {
    for (let x = startX; x < endX; x++) {
      const idx = (y * STRIP_WIDTH + x) * 4;
      rSum += rawRgba[idx] ?? 0;
      gSum += rawRgba[idx + 1] ?? 0;
      bSum += rawRgba[idx + 2] ?? 0;
      count++;
    }
  }

  if (count <= 0) {
    return 0;
  }

  const gray01 = (rSum + gSum + bSum) / (count * 3 * 255);
  return Math.max(0, Math.min(255, Math.round(gray01 * 255)));
}

function sampleRowBytes(rawRgba: Buffer, rowIndex: number, cellsX: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < cellsX; i++) {
    out.push(sampleVirtualCellByte(rawRgba, rowIndex, i, cellsX));
  }
  return out;
}

function decodeFloatFromBytes(b0: number, b1: number, b2: number, b3: number): number {
  const buf = Buffer.from([b0 & 0xff, b1 & 0xff, b2 & 0xff, b3 & 0xff]);
  return buf.readFloatBE(0);
}

function normalizeQuat(q: Quat): Quat {
  const n = Math.hypot(q.x, q.y, q.z, q.w);
  if (n <= 1e-12) {
    return { x: 0, y: 0, z: 0, w: 1 };
  }
  return {
    x: q.x / n,
    y: q.y / n,
    z: q.z / n,
    w: q.w / n,
  };
}

function conjQuat(q: Quat): Quat {
  return { x: -q.x, y: -q.y, z: -q.z, w: q.w };
}

function rotateVecByQuat(v: Vec3, q: Quat): Vec3 {
  const qv: Quat = { x: v.x, y: v.y, z: v.z, w: 0 };
  const qConj = conjQuat(q);
  const r = mulQuat(mulQuat(q, qv), qConj);
  return { x: r.x, y: r.y, z: r.z };
}

function mulQuat(a: Quat, b: Quat): Quat {
  return {
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}

export type DecodedStripDebug = {
  metadata: FrameMetadata;
  payloadBits: number[];
  payloadBytes: number[];
  rowBytes: number[][];
};

export function decodeFrameMetadataStripDebug(raw: Buffer, sourceName: string): DecodedStripDebug {
  const expectedLength = STRIP_WIDTH * STRIP_HEIGHT * 4;
  if (raw.length !== expectedLength) {
    throw new Error(
      `Unexpected metadata strip byte count for ${sourceName}. Expected ${expectedLength}, got ${raw.length}`
    );
  }

  const rowBytesDense: number[][] = [];
  for (let row = 0; row < STRIP_ROW_COUNT; row++) {
    rowBytesDense.push(sampleRowBytes(raw, row, CELL_COUNT));
  }

  const payloadBits: number[] = new Array(PAYLOAD_BIT_COUNT).fill(0);
  const payloadBytes: number[] = new Array(PAYLOAD_BYTE_COUNT).fill(0);

  for (let row = 0; row < BIT_ROWS; row++) {
    const payloadRow = BIT_ROWS - 1 - row;
    let byteValue = 0;
    for (let column = 0; column < BIT_COLUMNS; column++) {
      const bitIndex = payloadRow * BIT_COLUMNS + column;
      const bit = sampleCellBit(raw, column, row);
      payloadBits[bitIndex] = bit;
      byteValue = (byteValue << 1) | bit;
    }
    payloadBytes[payloadRow] = byteValue;
  }

  const bytes = payloadBytes;

  const readFloatComp = (base: number): number => {
    return decodeFloatFromBytes(
      bytes[base] ?? 0,
      bytes[base + 1] ?? 0,
      bytes[base + 2] ?? 0,
      bytes[base + 3] ?? 0
    );
  };

  const readPositionFloat = (componentIndex: number): number => {
    return readFloatComp(POSITION_BYTE_OFFSET + componentIndex * POSITION_COMPONENT_STRIDE);
  };

  const readQuatComp = (quatByteOffset: number, compIndex: number): number => {
    return readFloatComp(quatByteOffset + compIndex * POSITION_COMPONENT_STRIDE);
  };

  const photoQuatRaw: Quat = {
    x: readQuatComp(PHOTO_QUAT_BYTE_OFFSET, 0),
    y: readQuatComp(PHOTO_QUAT_BYTE_OFFSET, 1),
    z: readQuatComp(PHOTO_QUAT_BYTE_OFFSET, 2),
    w: readQuatComp(PHOTO_QUAT_BYTE_OFFSET, 3),
  };

  const metadata: FrameMetadata = {
    photoPos: {
      x: readPositionFloat(0),
      y: readPositionFloat(1),
      z: readPositionFloat(2),
    },
    photoRot: normalizeQuat(photoQuatRaw),
    photoIntrinsics: {
      fx: readFloatComp(PHOTO_INTRINSICS_BYTE_OFFSET + 0 * POSITION_COMPONENT_STRIDE),
      fy: readFloatComp(PHOTO_INTRINSICS_BYTE_OFFSET + 1 * POSITION_COMPONENT_STRIDE),
      cx: readFloatComp(PHOTO_INTRINSICS_BYTE_OFFSET + 2 * POSITION_COMPONENT_STRIDE),
      cy: readFloatComp(PHOTO_INTRINSICS_BYTE_OFFSET + 3 * POSITION_COMPONENT_STRIDE),
    },
  };

  return {
    metadata,
    payloadBits,
    payloadBytes,
    rowBytes: rowBytesDense,
  };
}

export function decodeFrameMetadataStrip(raw: Buffer, sourceName: string): FrameMetadata {
  return decodeFrameMetadataStripDebug(raw, sourceName).metadata;
}

const STRIP_CROP_FILTER = `crop=${STRIP_WIDTH}:${STRIP_HEIGHT}:0:ih-${STRIP_HEIGHT}`;

export function extractMetadataStripRaw(imagePath: string): Buffer {
  return runOrThrow("ffmpeg", [
    ...FFMPEG_QUIET_ARGS,
    "-i",
    imagePath,
    "-vf",
    `${STRIP_CROP_FILTER},format=rgba`,
    "-frames:v",
    "1",
    "-f",
    "rawvideo",
    "pipe:1",
  ]);
}

export function exportMetadataStripImage(imagePath: string, outputPath: string): void {
  runOrThrow("ffmpeg", [...FFMPEG_QUIET_ARGS, "-y", "-i", imagePath, "-vf", STRIP_CROP_FILTER, outputPath], false);
}

function decodeAllFrameMetadata(frameSet: FrameSet): FrameMetadata[] {
  if (frameSet.kind === "image-folder") {
    return frameSet.framePaths.map((framePath) =>
      decodeFrameMetadataStrip(extractMetadataStripRaw(framePath), basename(framePath))
    );
  }

  const raw = runOrThrow(
    "ffmpeg",
    [
      ...FFMPEG_QUIET_ARGS,
      ...frameRateArgs(),
      "-start_number",
      "1",
      "-i",
      join(frameSet.framesDir, FRAME_SEQUENCE_PATTERN),
      "-vf",
      `${STRIP_CROP_FILTER},format=rgba`,
      "-f",
      "rawvideo",
      "pipe:1",
    ]
  );

  const stripBytes = STRIP_WIDTH * STRIP_HEIGHT * 4;
  if (raw.length % stripBytes !== 0) {
    throw new Error(
      `Unexpected metadata stream byte count. Expected a multiple of ${stripBytes}, got ${raw.length}`
    );
  }

  const decodedCount = Math.floor(raw.length / stripBytes);
  if (decodedCount !== frameSet.framePaths.length) {
    throw new Error(
      `Decoded metadata frame count (${decodedCount}) does not match frame count (${frameSet.framePaths.length}).`
    );
  }

  const rows: FrameMetadata[] = [];
  for (let i = 0; i < decodedCount; i++) {
    const start = i * stripBytes;
    const end = start + stripBytes;
    rows.push(decodeFrameMetadataStrip(raw.subarray(start, end), `frameIndex=${i + 1}`));
  }
  return rows;
}

function exportDebugStrips(frameSet: FrameSet, debugDir: string, cleanExisting: boolean): void {
  const stripDir = join(debugDir, "strips");
  mkdirSync(stripDir, { recursive: true });
  const processingArgs = ["-vf", STRIP_CROP_FILTER];

  if (frameSet.kind === "image-folder") {
    if (cleanExisting) {
      removeMatchingFiles(stripDir, endsWithIgnoreCase(".strip.png"));
    }
    runPerImageFfmpeg(frameSet.framePaths, processingArgs, (framePath) => [
      join(stripDir, `${basename(framePath)}.strip.png`),
    ]);
    return;
  }

  if (cleanExisting) {
    removeMatchingFiles(stripDir, endsWithIgnoreCase(".png"));
  }
  runFrameSequenceFfmpeg(frameSet.framesDir, processingArgs, [join(stripDir, "strip_%06d.png")]);
}

// ===========================================================================
// Lidar mode (--lidar)
// ===========================================================================
// Frame layout written by NickAc/CameraDataHUD (CameraShader.shader) with
// _LidarMode on; keep in sync.
// The frame is split 2x2: top-left is the RGB view (full FOV, half resolution),
// the other three quadrants each carry the same bitstream. Every bit is a
// horizontal Manchester pair of cells, (bright, dark) = 1, so decoding only
// compares neighbouring cells and survives any monotonic colour grading.
export const QUADRANT_CELLS_X = 240;
export const QUADRANT_CELLS_Y = 136;
export const DATA_MARGIN_CELLS = 8;
export const TILE_CELLS = 8; // 8x8 cells = 8 rows x 4 Manchester pairs
export const TILE_BITS = 32;
export const DATA_TILES_X = 28;
export const DATA_TILES_Y = 15; // row 0: header, rows 1..14: point records
export const POINT_GRID_X = DATA_TILES_X;
export const POINT_GRID_Y = DATA_TILES_Y - 1;
export const POINTS_PER_FRAME = POINT_GRID_X * POINT_GRID_Y;
export const HEADER_WORD_COUNT = 15;
export const HEADER_MAGIC = 0x56504301; // "VPC", version 1
export const DEPTH_MIN_METERS = 0.01;
export const DEPTH_MAX_METERS = 100000;
export const DEPTH_CODE_MAX = 0xffffff;
const DATA_QUADRANT_COUNT = 3;
const RGB_QUADRANT_CROP_FILTER = "crop=trunc(iw/2):trunc(ih/2):0:0";

export type LidarFrameMetadata = FrameMetadata & {
  // photoIntrinsics are in pixels of the extracted RGB (top-left quadrant) image.
  // Upright (un-flipped) projection terms of the render camera.
  projection: { p00: number; p11: number; p02: number; p12: number };
  renderWidth: number;
  renderHeight: number;
  scanSeed: number;
};

export type DecodedCapturePoint = {
  index: number;
  // Sample position in normalized image coordinates (origin top-left, 0..1).
  imageU: number;
  imageV: number;
  depth: number;
  positionWorld: Vec3;
  color: [number, number, number];
};

export type CaptureDecodeStats = {
  headerSource: string;
  inverted: boolean;
  pointsWithDepth: number;
  pointsEmpty: number;
  pointsRejected: number;
};

export type CaptureFrameDecode =
  | { ok: true; metadata: LidarFrameMetadata; points: DecodedCapturePoint[]; stats: CaptureDecodeStats }
  | { ok: false; reason: string };

export type RgbFrame = { data: Buffer; width: number; height: number };

type LidarFrameSet = {
  kind: "video" | "image-folder";
  // Full 2x2 capture frames (RGB + data quadrants).
  captureFramesDir: string;
  captureFramePaths: readonly string[];
  // Cropped RGB quadrant images written for COLMAP.
  imagesDir: string;
  imagePaths: readonly string[];
};

// Writes the top-left RGB quadrant of every capture frame as a lossless PNG.
function exportRgbQuadrantImages(
  kind: LidarFrameSet["kind"],
  captureFramesDir: string,
  captureFramePaths: readonly string[],
  imagesDir: string,
  cleanExisting: boolean
): string[] {
  mkdirSync(imagesDir, { recursive: true });
  if (cleanExisting) {
    cleanImageFiles(imagesDir);
  }
  const processingArgs = ["-vf", RGB_QUADRANT_CROP_FILTER];

  if (kind === "video") {
    runFrameSequenceFfmpeg(captureFramesDir, processingArgs, [join(imagesDir, FRAME_SEQUENCE_PATTERN)]);
    return captureFramePaths.map((framePath) => join(imagesDir, basename(framePath)));
  }

  const seenNames = new Set<string>();
  return captureFramePaths.map((framePath) => {
    const imageName = `${parse(framePath).name}.png`;
    if (seenNames.has(imageName.toLowerCase())) {
      throw new Error(`Two input images map to the same output image name: ${imageName}`);
    }
    seenNames.add(imageName.toLowerCase());
    const imagePath = join(imagesDir, imageName);
    runSingleImageFfmpeg(framePath, imagePath, processingArgs);
    return imagePath;
  });
}
// lowbias32; mirrors Hash() in the shader.
function hash32(value: number): number {
  let x = value >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

function crc32Words(words: readonly number[]): number {
  let crc = 0xffffffff;
  for (const word of words) {
    for (let shift = 24; shift >= 0; shift -= 8) {
      crc = (crc ^ ((word >>> shift) & 0xff)) >>> 0;
      for (let bit = 0; bit < 8; bit++) {
        crc = ((crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0)) >>> 0;
      }
    }
  }
  return (~crc) >>> 0;
}

function pointRecordCrc8(pointIndex: number, depthCode: number): number {
  let crc = 0xff;
  for (const value of [pointIndex >>> 8, pointIndex, depthCode >>> 16, depthCode >>> 8, depthCode]) {
    crc ^= value & 0xff;
    for (let bit = 0; bit < 8; bit++) {
      crc = (crc & 0x80 ? (crc << 1) ^ 0x1d : crc << 1) & 0xff;
    }
  }
  return crc;
}

function floatFromBits(bits: number): number {
  const buf = Buffer.allocUnsafe(4);
  buf.writeUInt32BE(bits >>> 0, 0);
  return buf.readFloatBE(0);
}

function depthFromCode(code: number): number {
  const t = (code - 1) / (DEPTH_CODE_MAX - 1);
  return DEPTH_MIN_METERS * (DEPTH_MAX_METERS / DEPTH_MIN_METERS) ** t;
}

// Top-origin texel the shader sampled for point `pointIndex`.
export function getPointSampleTexel(
  pointIndex: number,
  scanSeed: number,
  renderWidth: number,
  renderHeight: number
): { x: number; y: number } {
  const gridX = pointIndex % POINT_GRID_X;
  const gridY = Math.floor(pointIndex / POINT_GRID_X);
  const hashX = hash32((scanSeed ^ Math.imul(pointIndex, 0x9e3779b9)) >>> 0);
  const hashY = hash32((hashX ^ 0x68e31da4) >>> 0);
  return {
    x: Math.floor((gridX * renderWidth + (hashX % renderWidth)) / POINT_GRID_X),
    y: Math.floor((gridY * renderHeight + (hashY % renderHeight)) / POINT_GRID_Y),
  };
}

type QuadrantRect = { x0: number; y0: number; width: number; height: number };

function getQuadrantRects(width: number, height: number): { rgb: QuadrantRect; data: QuadrantRect[] } {
  const halfWidth = Math.floor(width / 2);
  const halfHeight = Math.floor(height / 2);
  return {
    rgb: { x0: 0, y0: 0, width: halfWidth, height: halfHeight },
    data: [
      { x0: halfWidth, y0: 0, width: width - halfWidth, height: halfHeight },
      { x0: 0, y0: halfHeight, width: halfWidth, height: height - halfHeight },
      { x0: halfWidth, y0: halfHeight, width: width - halfWidth, height: height - halfHeight },
    ],
  };
}

// Pixel index range whose centres lie in the central half of a cell.
function cellPixelRange(origin: number, cellSize: number, cellIndex: number): [number, number] {
  const start = Math.ceil(origin + (cellIndex + 0.25) * cellSize - 0.5);
  const end = Math.ceil(origin + (cellIndex + 0.75) * cellSize - 0.5);
  if (end > start) {
    return [start, end];
  }
  const centre = Math.floor(origin + (cellIndex + 0.5) * cellSize);
  return [centre, centre + 1];
}

// Equal-weight R+G+B: monotonic in every channel, so hue-shifting grades
// cannot reorder a bright cell below its dark partner.
function cellBrightness(frame: RgbFrame, rect: QuadrantRect, cellX: number, cellY: number, flipY: boolean): number {
  const [xStart, xEnd] = cellPixelRange(rect.x0, rect.width / QUADRANT_CELLS_X, cellX);
  const [yStart, yEnd] = cellPixelRange(rect.y0, rect.height / QUADRANT_CELLS_Y, cellY);
  let sum = 0;
  for (let y = yStart; y < yEnd; y++) {
    const row = flipY ? frame.height - 1 - y : y;
    let index = (row * frame.width + xStart) * 3;
    for (let x = xStart; x < xEnd; x++, index += 3) {
      sum += (frame.data[index] ?? 0) + (frame.data[index + 1] ?? 0) + (frame.data[index + 2] ?? 0);
    }
  }
  return sum / ((xEnd - xStart) * (yEnd - yStart));
}

// Soft Manchester values per data quadrant, indexed [tile * 32 + bit]. Each
// tile is normalised by its own mean contrast so a dimmed or low-contrast
// region (vignette, grading) votes with the same weight as a clean one.
// `rawContrast`, when given, receives per quadrant and tile the mean absolute
// pair difference before that normalisation (fraction of full-scale RGB sum).
function readSoftBits(frame: RgbFrame, flipY: boolean, rawContrast?: Float64Array[]): Float64Array[] {
  const tileCount = DATA_TILES_X * DATA_TILES_Y;
  return getQuadrantRects(frame.width, frame.height).data.map((rect, quadrant) => {
    const soft = new Float64Array(tileCount * TILE_BITS);
    const contrastOut = rawContrast ? (rawContrast[quadrant] = new Float64Array(tileCount)) : undefined;
    for (let tileY = 0; tileY < DATA_TILES_Y; tileY++) {
      for (let tileX = 0; tileX < DATA_TILES_X; tileX++) {
        const base = (tileY * DATA_TILES_X + tileX) * TILE_BITS;
        let contrast = 0;
        for (let bit = 0; bit < TILE_BITS; bit++) {
          const cellX = DATA_MARGIN_CELLS + tileX * TILE_CELLS + (bit % 4) * 2;
          const cellY = DATA_MARGIN_CELLS + tileY * TILE_CELLS + Math.floor(bit / 4);
          const value =
            cellBrightness(frame, rect, cellX, cellY, flipY) - cellBrightness(frame, rect, cellX + 1, cellY, flipY);
          soft[base + bit] = value;
          contrast += Math.abs(value);
        }
        contrast /= TILE_BITS;
        if (contrastOut) {
          contrastOut[tileY * DATA_TILES_X + tileX] = contrast / (3 * 255);
        }
        for (let bit = 0; bit < TILE_BITS; bit++) {
          soft[base + bit] = contrast > 0 ? (soft[base + bit] ?? 0) / contrast : 0;
        }
      }
    }
    return soft;
  });
}

type WordSource = "combined" | "majority" | "quadrant0" | "quadrant1" | "quadrant2";
const WORD_SOURCES: readonly WordSource[] = ["combined", "majority", "quadrant0", "quadrant1", "quadrant2"];

function readWord(soft: readonly Float64Array[], tileIndex: number, polarity: 1 | -1, source: WordSource): number {
  let word = 0;
  for (let bit = 0; bit < TILE_BITS; bit++) {
    const at = tileIndex * TILE_BITS + bit;
    let one: boolean;
    if (source === "combined") {
      one = soft.reduce((sum, plane) => sum + (plane[at] ?? 0), 0) * polarity > 0;
    } else if (source === "majority") {
      one = soft.filter((plane) => (plane[at] ?? 0) * polarity > 0).length >= 2;
    } else {
      one = (soft[Number(source.slice(-1))]?.[at] ?? 0) * polarity > 0;
    }
    word = ((word << 1) | (one ? 1 : 0)) >>> 0;
  }
  return word;
}

function decodeHeaderWords(
  soft: readonly Float64Array[]
): { words: number[]; source: WordSource; inverted: boolean } | undefined {
  for (const polarity of [1, -1] as const) {
    for (const source of WORD_SOURCES) {
      const words = Array.from({ length: HEADER_WORD_COUNT }, (_, tile) => readWord(soft, tile, polarity, source));
      if (words[0] === HEADER_MAGIC && crc32Words(words.slice(0, HEADER_WORD_COUNT - 1)) === words[HEADER_WORD_COUNT - 1]) {
        return { words, source, inverted: polarity === -1 };
      }
    }
  }
  return undefined;
}

function isValidPointRecord(word: number, pointIndex: number): boolean {
  return pointRecordCrc8(pointIndex, word >>> 8) === (word & 0xff);
}

// A record is trusted only if its CRC passes and at least one quadrant copy
// agrees exactly (soft-combined result), or two copies agree with each other.
function decodePointRecord(soft: readonly Float64Array[], pointIndex: number, polarity: 1 | -1): number | undefined {
  const tileIndex = DATA_TILES_X + pointIndex;
  const copies = [0, 1, 2].map((quadrant) => readWord(soft, tileIndex, polarity, `quadrant${quadrant}` as WordSource));
  const combined = readWord(soft, tileIndex, polarity, "combined");
  if (isValidPointRecord(combined, pointIndex) && copies.includes(combined)) {
    return combined;
  }
  return copies.find(
    (copy) => isValidPointRecord(copy, pointIndex) && copies.filter((other) => other === copy).length >= 2
  );
}

function sampleRgbBilinear(frame: RgbFrame, rect: QuadrantRect, x: number, y: number): [number, number, number] {
  const px = Math.min(Math.max(x - 0.5, 0), rect.width - 1);
  const py = Math.min(Math.max(y - 0.5, 0), rect.height - 1);
  const x0 = Math.floor(px);
  const y0 = Math.floor(py);
  const x1 = Math.min(x0 + 1, rect.width - 1);
  const y1 = Math.min(y0 + 1, rect.height - 1);
  const fx = px - x0;
  const fy = py - y0;
  const at = (sx: number, sy: number, channel: number) =>
    frame.data[((rect.y0 + sy) * frame.width + rect.x0 + sx) * 3 + channel] ?? 0;
  return [0, 1, 2].map((channel) =>
    Math.round(
      (at(x0, y0, channel) * (1 - fx) + at(x1, y0, channel) * fx) * (1 - fy) +
        (at(x0, y1, channel) * (1 - fx) + at(x1, y1, channel) * fx) * fy
    )
  ) as [number, number, number];
}

export function decodeCaptureFrame(frame: RgbFrame): CaptureFrameDecode {
  const soft = readSoftBits(frame, false);
  const header = decodeHeaderWords(soft);
  if (!header) {
    return {
      ok: false,
      reason: decodeHeaderWords(readSoftBits(frame, true))
        ? "header only decodes with the frame flipped vertically; the shader's render-target orientation assumption is wrong for this capture"
        : "no valid header (magic/CRC mismatch); is the CameraDataHUD visible in this frame with Lidar Mode on?",
    };
  }

  const word = (index: number) => header.words[index] ?? 0;
  const rgbRect = getQuadrantRects(frame.width, frame.height).rgb;
  const projection = {
    p00: floatFromBits(word(8)),
    p11: floatFromBits(word(9)),
    p02: floatFromBits(word(10)),
    p12: floatFromBits(word(11)),
  };
  const renderWidth = word(12) >>> 16;
  const renderHeight = word(12) & 0xffff;
  const scanSeed = word(13);
  const metadata: LidarFrameMetadata = {
    photoPos: { x: floatFromBits(word(1)), y: floatFromBits(word(2)), z: floatFromBits(word(3)) },
    photoRot: normalizeQuat({
      x: floatFromBits(word(4)),
      y: floatFromBits(word(5)),
      z: floatFromBits(word(6)),
      w: floatFromBits(word(7)),
    }),
    photoIntrinsics: {
      fx: (projection.p00 * rgbRect.width) / 2,
      fy: (projection.p11 * rgbRect.height) / 2,
      cx: ((1 - projection.p02) * rgbRect.width) / 2,
      cy: ((1 + projection.p12) * rgbRect.height) / 2,
    },
    projection,
    renderWidth,
    renderHeight,
    scanSeed,
  };
  if (renderWidth === 0 || renderHeight === 0) {
    return { ok: false, reason: `header has an invalid render size ${renderWidth}x${renderHeight}` };
  }

  const polarity = header.inverted ? -1 : 1;
  const points: DecodedCapturePoint[] = [];
  let pointsEmpty = 0;
  let pointsRejected = 0;
  for (let index = 0; index < POINTS_PER_FRAME; index++) {
    const record = decodePointRecord(soft, index, polarity);
    if (record === undefined) {
      pointsRejected++;
      continue;
    }
    const code = record >>> 8;
    if (code === 0) {
      pointsEmpty++;
      continue;
    }

    const texel = getPointSampleTexel(index, scanSeed, renderWidth, renderHeight);
    const imageU = (texel.x + 0.5) / renderWidth;
    const imageV = (texel.y + 0.5) / renderHeight;
    const depth = depthFromCode(code);
    // Unity camera space: x right, y up, z forward (eye depth).
    const local: Vec3 = {
      x: (depth * (2 * imageU - 1 + projection.p02)) / projection.p00,
      y: (depth * (1 - 2 * imageV + projection.p12)) / projection.p11,
      z: depth,
    };
    points.push({
      index,
      imageU,
      imageV,
      depth,
      positionWorld: addVec3(metadata.photoPos, rotateVecByQuat(local, metadata.photoRot)),
      color: sampleRgbBilinear(frame, rgbRect, imageU * rgbRect.width, imageV * rgbRect.height),
    });
  }

  return {
    ok: true,
    metadata,
    points,
    stats: {
      headerSource: header.source,
      inverted: header.inverted,
      pointsWithDepth: points.length,
      pointsEmpty,
      pointsRejected,
    },
  };
}

export type CaptureRecordStatus = "valid" | "empty" | "rejected";

export type CaptureRecordInspection = {
  index: number;
  status: CaptureRecordStatus;
  // Accepted 32-bit record word (depth code << 8 | CRC-8); undefined when rejected.
  word: number | undefined;
  // Polarity-corrected word read from each data quadrant on its own (0 = top-right, 1 = bottom-left, 2 = bottom-right).
  copies: [number, number, number];
  // Word obtained by soft-combining all three quadrants.
  combined: number;
};

// Health of one tile in each data quadrant, measured against the reference
// word: the accepted word, or the soft-combined word where nothing was accepted.
export type CaptureTileInspection = {
  // Bits whose hard decision differs from the reference word (0..32).
  bitErrors: [number, number, number];
  // Mean polarity-corrected soft value toward the reference bits, clamped to
  // -1..1 (1 = every bit decided cleanly, <= 0 = bits flipped).
  margin: [number, number, number];
  // Mean absolute Manchester pair difference before per-tile normalisation, as
  // a fraction of full scale (an undamaged tile reads about 0.5).
  contrast: [number, number, number];
};

export type CaptureFrameInspection = {
  decode: CaptureFrameDecode;
  // Header words as accepted by the decoder; undefined when no header decodes.
  header: { words: number[]; source: string; inverted: boolean } | undefined;
  // DATA_TILES_X * DATA_TILES_Y tiles, row-major (row 0 = header tiles).
  tiles: CaptureTileInspection[];
  // One entry per point index; empty when the header did not decode.
  records: CaptureRecordInspection[];
};

// Diagnostic companion of decodeCaptureFrame: same decode (returned verbatim)
// plus per-record status and per-tile quadrant health.
export function inspectCaptureFrame(frame: RgbFrame): CaptureFrameInspection {
  const decode = decodeCaptureFrame(frame);
  const rawContrast: Float64Array[] = [];
  const soft = readSoftBits(frame, false, rawContrast);
  const header = decodeHeaderWords(soft);
  const polarity = header?.inverted ? -1 : 1;
  const tileCount = DATA_TILES_X * DATA_TILES_Y;

  const reference = Array.from({ length: tileCount }, (_, tile) => readWord(soft, tile, polarity, "combined"));
  if (header) {
    for (let tile = 0; tile < DATA_TILES_X; tile++) {
      reference[tile] = header.words[tile] ?? 0;
    }
  }

  const records: CaptureRecordInspection[] = [];
  if (header && decode.ok) {
    for (let index = 0; index < POINTS_PER_FRAME; index++) {
      const tileIndex = DATA_TILES_X + index;
      const copies = [0, 1, 2].map((quadrant) =>
        readWord(soft, tileIndex, polarity, `quadrant${quadrant}` as WordSource)
      ) as [number, number, number];
      const combined = readWord(soft, tileIndex, polarity, "combined");
      const word = decodePointRecord(soft, index, polarity);
      records.push({
        index,
        status: word === undefined ? "rejected" : word >>> 8 === 0 ? "empty" : "valid",
        word,
        copies,
        combined,
      });
      reference[tileIndex] = word ?? combined;
    }
  }

  const tiles: CaptureTileInspection[] = [];
  for (let tile = 0; tile < tileCount; tile++) {
    const expected = reference[tile] ?? 0;
    const bitErrors: number[] = [];
    const margin: number[] = [];
    const contrast: number[] = [];
    for (let quadrant = 0; quadrant < DATA_QUADRANT_COUNT; quadrant++) {
      const plane = soft[quadrant];
      let errors = 0;
      let marginSum = 0;
      for (let bit = 0; bit < TILE_BITS; bit++) {
        const value = (plane?.[tile * TILE_BITS + bit] ?? 0) * polarity;
        const expectedOne = ((expected >>> (TILE_BITS - 1 - bit)) & 1) === 1;
        if ((value > 0) !== expectedOne) {
          errors++;
        }
        marginSum += Math.min(Math.max(expectedOne ? value : -value, -1), 1);
      }
      bitErrors.push(errors);
      margin.push(marginSum / TILE_BITS);
      contrast.push(rawContrast[quadrant]?.[tile] ?? 0);
    }
    tiles.push({
      bitErrors: bitErrors as [number, number, number],
      margin: margin as [number, number, number],
      contrast: contrast as [number, number, number],
    });
  }

  return {
    decode,
    header: header ? { words: header.words, source: header.source, inverted: header.inverted } : undefined,
    tiles,
    records,
  };
}

export function readRgbImage(imagePath: string): RgbFrame {
  const { width, height } = getMediaDimensions(imagePath);
  const data = runOrThrow("ffmpeg", [
    ...FFMPEG_QUIET_ARGS,
    "-i",
    imagePath,
    "-frames:v",
    "1",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "pipe:1",
  ]);
  if (data.length !== width * height * 3) {
    throw new Error(`Unexpected RGB byte count for ${imagePath}: expected ${width * height * 3}, got ${data.length}`);
  }
  return { data, width, height };
}

export function decodeCaptureImageFile(imagePath: string): CaptureFrameDecode {
  return decodeCaptureFrame(readRgbImage(imagePath));
}

// Streams every frame of an ffmpeg input as rgb24 without buffering the whole
// sequence. `onFrame` must not keep the buffer; it is reused.
export async function forEachRgbFrame(
  inputArgs: readonly string[],
  width: number,
  height: number,
  onFrame: (frame: RgbFrame, index: number) => void
): Promise<number> {
  const args = [...FFMPEG_QUIET_ARGS, ...inputArgs, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"];
  if (DEBUG_MODE) {
    console.log(`[exec] ffmpeg ${args.join(" ")}`);
  }
  const child = spawn("ffmpeg", args, { stdio: ["ignore", "pipe", "pipe"] });
  const closed = new Promise<number | null>((resolveClose, rejectClose) => {
    child.once("error", rejectClose);
    child.once("close", resolveClose);
  });
  const stderrChunks: Buffer[] = [];
  child.stderr.on("data", (chunk: Buffer) => stderrChunks.push(chunk));

  const frameBytes = width * height * 3;
  const frame: RgbFrame = { data: Buffer.allocUnsafe(frameBytes), width, height };
  let filled = 0;
  let frameCount = 0;
  for await (const chunk of child.stdout as AsyncIterable<Buffer>) {
    let offset = 0;
    while (offset < chunk.length) {
      const copied = chunk.copy(frame.data, filled, offset, Math.min(chunk.length, offset + frameBytes - filled));
      filled += copied;
      offset += copied;
      if (filled === frameBytes) {
        onFrame(frame, frameCount++);
        filled = 0;
      }
    }
  }

  const code = await closed;
  if (code !== 0) {
    throw new Error(`ffmpeg failed with code ${code}.\n${Buffer.concat(stderrChunks).toString("utf8")}`);
  }
  if (filled !== 0) {
    throw new Error(`ffmpeg produced a partial frame (${filled} of ${frameBytes} bytes)`);
  }
  return frameCount;
}

async function decodeAllCaptureFrames(
  frameSet: LidarFrameSet,
  width: number,
  height: number
): Promise<CaptureFrameDecode[]> {
  if (frameSet.kind === "image-folder") {
    return frameSet.captureFramePaths.map((framePath) => decodeCaptureImageFile(framePath));
  }

  const decodes: CaptureFrameDecode[] = [];
  const frameCount = await forEachRgbFrame(
    ["-start_number", "1", "-i", join(frameSet.captureFramesDir, FRAME_SEQUENCE_PATTERN)],
    width,
    height,
    (frame) => {
      decodes.push(decodeCaptureFrame(frame));
    }
  );
  if (frameCount !== frameSet.captureFramePaths.length) {
    throw new Error(`Decoded frame count (${frameCount}) does not match frame count (${frameSet.captureFramePaths.length}).`);
  }
  return decodes;
}

// ===========================================================================
// COLMAP export (shared by both modes)
// ===========================================================================

function choosePose(meta: FrameMetadata): Pose {
  return { cameraPositionWorld: meta.photoPos, cameraRotationWorld: meta.photoRot };
}

export function worldToCameraPose(camWorldPos: Vec3, camWorldRot: Quat): { qcw: Quat; tcw: Vec3 } {
  // COLMAP images.txt expects world-to-camera transform:
  // X_cam = R_cw * X_world + t_cw
  // Given camera world pose (R_wc, C), R_cw = R_wc^T and t_cw = -R_cw * C.
  const qwcRaw = normalizeQuat(camWorldRot);
  // Fix orientation for downstream viewer:
  // 1) local 180 X flip aligns vertical facing
  // 2) world-space 180 Y yaw turns cameras inward
  // 3) local 180 Z roll makes the image upright
  const localFlipX180: Quat = { x: 1, y: 0, z: 0, w: 0 };
  const worldYawY180: Quat = { x: 0, y: 1, z: 0, w: 0 };
  const localRollZ180: Quat = { x: 0, y: 0, z: 1, w: 0 };
  const qwcBase = normalizeQuat(mulQuat(qwcRaw, localFlipX180));
  const qwcFacing = normalizeQuat(mulQuat(worldYawY180, qwcBase));
  const qwc = normalizeQuat(mulQuat(qwcFacing, localRollZ180));
  const qcw = conjQuat(qwc);
  const rcwC = rotateVecByQuat(camWorldPos, qcw);
  const tcw = { x: -rcwC.x, y: -rcwC.y, z: -rcwC.z };
  return { qcw, tcw };
}

function addVec3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function subVec3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function scaleVec3(v: Vec3, s: number): Vec3 {
  return { x: v.x * s, y: v.y * s, z: v.z * s };
}

function isFiniteNumber(value: number): boolean {
  return Number.isFinite(value);
}

function isFiniteVec3(v: Vec3): boolean {
  return isFiniteNumber(v.x) && isFiniteNumber(v.y) && isFiniteNumber(v.z);
}

function isFiniteQuat(q: Quat): boolean {
  return isFiniteNumber(q.x) && isFiniteNumber(q.y) && isFiniteNumber(q.z) && isFiniteNumber(q.w);
}

function isNearlyZero(value: number, epsilon = 1e-6): boolean {
  return Math.abs(value) <= epsilon;
}

function isZeroVec3(v: Vec3, epsilon = 1e-6): boolean {
  return isNearlyZero(v.x, epsilon) && isNearlyZero(v.y, epsilon) && isNearlyZero(v.z, epsilon);
}

function isIdentityQuat(q: Quat, epsilon = 1e-6): boolean {
  return (
    isNearlyZero(q.x, epsilon) &&
    isNearlyZero(q.y, epsilon) &&
    isNearlyZero(q.z, epsilon) &&
    isNearlyZero(q.w - 1, epsilon)
  );
}

function shouldSkipDecodedPose(meta: FrameMetadata): { skip: true; reason: string } | { skip: false } {
  const pose = choosePose(meta);

  if (!isFiniteVec3(pose.cameraPositionWorld)) {
    return { skip: true, reason: "non-finite camera position" };
  }

  if (!isFiniteQuat(pose.cameraRotationWorld)) {
    return { skip: true, reason: "non-finite camera rotation" };
  }

  if (isZeroVec3(pose.cameraPositionWorld) && isIdentityQuat(pose.cameraRotationWorld)) {
    return { skip: true, reason: "zero position with identity rotation" };
  }

  return { skip: false };
}

function computeCentroid(points: Vec3[]): Vec3 {
  if (points.length === 0) {
    return { x: 0, y: 0, z: 0 };
  }
  let sum = { x: 0, y: 0, z: 0 };
  for (const p of points) {
    sum = addVec3(sum, p);
  }
  return scaleVec3(sum, 1 / points.length);
}

export function toColmapCameraDefinition(
  width: number,
  height: number,
  fovDeg: number,
  intrinsics?: FrameMetadata["photoIntrinsics"]
): string {
  const fovRad = (fovDeg * Math.PI) / 180.0;
  const fallbackFx = width / (2.0 * Math.tan(fovRad / 2.0));
  const fx = intrinsics && Number.isFinite(intrinsics.fx) && intrinsics.fx > 0 ? intrinsics.fx : fallbackFx;
  const fy = intrinsics && Number.isFinite(intrinsics.fy) && intrinsics.fy > 0 ? intrinsics.fy : fx;
  const cx = intrinsics && Number.isFinite(intrinsics.cx) ? intrinsics.cx : width / 2.0;
  const cy = intrinsics && Number.isFinite(intrinsics.cy) ? intrinsics.cy : height / 2.0;
  return `PINHOLE ${width} ${height} ${fx.toFixed(8)} ${fy.toFixed(8)} ${cx.toFixed(8)} ${cy.toFixed(8)}`;
}

function toColmapCameraLine(cameraId: number, definition: string): string {
  return `${cameraId} ${definition}`;
}

export function buildColmapCameraAssignments(
  metadataByFrame: ReadonlyArray<FrameMetadata | undefined>,
  keptFrameIndices: readonly number[],
  width: number,
  height: number,
  fovDeg: number,
  extractAllCameras: boolean
): { cameraLines: string[]; cameraIdByFrameIndex: Array<number | undefined> } {
  const cameraIdByFrameIndex: Array<number | undefined> = Array(metadataByFrame.length);

  for (const frameIndex of keptFrameIndices) {
    if (!metadataByFrame[frameIndex]) {
      throw new Error(`Missing decoded metadata for frame index ${frameIndex + 1}`);
    }
  }

  if (!extractAllCameras) {
    const firstKept = keptFrameIndices[0];
    const definition = toColmapCameraDefinition(
      width,
      height,
      fovDeg,
      firstKept === undefined ? undefined : metadataByFrame[firstKept]?.photoIntrinsics
    );
    for (const frameIndex of keptFrameIndices) {
      cameraIdByFrameIndex[frameIndex] = 1;
    }
    return {
      cameraLines: [toColmapCameraLine(1, definition)],
      cameraIdByFrameIndex,
    };
  }

  const cameraIdByDefinition = new Map<string, number>();
  const cameraLines: string[] = [];
  for (const frameIndex of keptFrameIndices) {
    const definition = toColmapCameraDefinition(
      width,
      height,
      fovDeg,
      metadataByFrame[frameIndex]?.photoIntrinsics
    );
    let cameraId = cameraIdByDefinition.get(definition);
    if (cameraId === undefined) {
      cameraId = cameraLines.length + 1;
      cameraIdByDefinition.set(definition, cameraId);
      cameraLines.push(toColmapCameraLine(cameraId, definition));
    }
    cameraIdByFrameIndex[frameIndex] = cameraId;
  }

  return { cameraLines, cameraIdByFrameIndex };
}

// ===========================================================================
// Pipeline
// ===========================================================================

// One decoded frame, independent of the capture mode.
type FrameDecodeResult =
  | { ok: true; metadata: FrameMetadata; points: readonly DecodedCapturePoint[]; stats?: CaptureDecodeStats }
  | { ok: false; reason: string };

// Everything the COLMAP export needs, produced by one of the mode pipelines.
type PreparedFrames = {
  kind: "video" | "image-folder";
  // Frames the metadata was decoded from, one per COLMAP image.
  sourceFramePaths: readonly string[];
  // Images referenced by images.txt, parallel to sourceFramePaths.
  imagePaths: readonly string[];
  imageWidth: number;
  imageHeight: number;
  decodes: FrameDecodeResult[];
};

type OutputDirs = {
  outputRoot: string;
  imagesDir: string;
  masksDir: string;
  depthDir: string;
  normalDir: string;
  // Lidar mode only: full 2x2 frames extracted from a video.
  captureFramesDir: string;
  debugDir: string | undefined;
};

function readFolderFrameDimensions(
  framePaths: readonly string[],
  minWidth: number,
  minHeight: number,
  layoutName: string
): { width: number; height: number } {
  let expectedWidth: number | undefined;
  let expectedHeight: number | undefined;
  for (const framePath of framePaths) {
    const dimensions = getMediaDimensions(framePath);
    if (
      !Number.isInteger(dimensions.width) ||
      !Number.isInteger(dimensions.height) ||
      dimensions.width < minWidth ||
      dimensions.height < minHeight
    ) {
      throw new Error(
        `Image is too small for the ${layoutName}: ${framePath} is ${dimensions.width}x${dimensions.height}; minimum is ${minWidth}x${minHeight}`
      );
    }
    if (expectedWidth === undefined || expectedHeight === undefined) {
      expectedWidth = dimensions.width;
      expectedHeight = dimensions.height;
    } else if (dimensions.width !== expectedWidth || dimensions.height !== expectedHeight) {
      throw new Error(
        `Image dimensions do not match first frame: ${framePath} is ${dimensions.width}x${dimensions.height}; expected ${expectedWidth}x${expectedHeight}`
      );
    }
  }
  if (expectedWidth === undefined || expectedHeight === undefined) {
    throw new Error("No frames were found.");
  }
  return { width: expectedWidth, height: expectedHeight };
}

// HUD mode: frames are used as-is; the metadata strip (and any depth/normal
// panels) are masked out.
function prepareHudFrames(
  opts: CliOptions,
  inputKind: "video" | "image-folder",
  dirs: OutputDirs,
  folderFramePaths: readonly string[] | undefined
): PreparedFrames {
  let width: number;
  let height: number;
  let frameSet: FrameSet;
  if (inputKind === "video") {
    ({ width, height } = getMediaDimensions(opts.inputPath));
    const framePaths = extractVideoFrames(opts, dirs.imagesDir);
    frameSet = { kind: "video", framesDir: dirs.imagesDir, framePaths, imagePaths: framePaths };
  } else {
    const framePaths = folderFramePaths as readonly string[];
    ({ width, height } = readFolderFrameDimensions(framePaths, STRIP_WIDTH, STRIP_HEIGHT, "metadata strip"));
    const imagePaths = exportFolderFrames(framePaths, dirs.imagesDir, opts.cleanFrames);
    frameSet = { kind: "image-folder", framesDir: dirs.imagesDir, framePaths, imagePaths };
  }

  // Packed map panels, counted from the right edge: depth (if any) is rightmost.
  const maps = [
    { enabled: opts.extractNormals, name: "normal", dir: dirs.normalDir, offset: opts.extractDepth ? 1 : 0, flags: "bilinear" },
    { enabled: opts.extractDepth, name: "depth", dir: dirs.depthDir, offset: 0, flags: "neighbor" },
  ] as const;
  const enabledMaps = maps.filter((map) => map.enabled);

  exportMasks(
    frameSet.kind,
    frameSet.framesDir,
    frameSet.imagePaths,
    dirs.masksDir,
    opts.cleanFrames,
    buildMaskFilter(enabledMaps.length, opts.greenscreenColor)
  );
  for (const map of enabledMaps) {
    exportPackedPanelMaps(frameSet, map.dir, opts.cleanFrames, width, height, map.offset, map.name, map.flags, true);
  }

  if (dirs.debugDir) {
    exportDebugStrips(frameSet, dirs.debugDir, opts.cleanFrames);
    for (const map of enabledMaps) {
      exportPackedPanelMaps(frameSet, join(dirs.debugDir, map.name), opts.cleanFrames, width, height, map.offset, map.name, map.flags, false);
    }
  }

  const decodes: FrameDecodeResult[] = decodeAllFrameMetadata(frameSet).map((metadata) => ({
    ok: true,
    metadata,
    points: [],
  }));

  return {
    kind: frameSet.kind,
    sourceFramePaths: frameSet.framePaths,
    imagePaths: frameSet.imagePaths,
    imageWidth: width,
    imageHeight: height,
    decodes,
  };
}

// Lidar mode: COLMAP images are the RGB quadrant (same FOV, half resolution);
// the data quadrants carry the pose and the sparse depth samples.
async function prepareLidarFrames(
  opts: CliOptions,
  inputKind: "video" | "image-folder",
  dirs: OutputDirs,
  folderFramePaths: readonly string[] | undefined
): Promise<PreparedFrames> {
  let width: number;
  let height: number;
  let captureFramesDir: string;
  let captureFramePaths: readonly string[];
  if (inputKind === "video") {
    ({ width, height } = getMediaDimensions(opts.inputPath));
    captureFramesDir = dirs.captureFramesDir;
    captureFramePaths = extractVideoFrames(opts, captureFramesDir);
  } else {
    captureFramesDir = opts.inputPath;
    captureFramePaths = folderFramePaths as readonly string[];
    ({ width, height } = readFolderFrameDimensions(
      captureFramePaths,
      QUADRANT_CELLS_X * 2,
      QUADRANT_CELLS_Y * 2,
      "lidar capture layout"
    ));
  }
  const imagePaths = exportRgbQuadrantImages(inputKind, captureFramesDir, captureFramePaths, dirs.imagesDir, opts.cleanFrames);
  const frameSet: LidarFrameSet = { kind: inputKind, captureFramesDir, captureFramePaths, imagesDir: dirs.imagesDir, imagePaths };

  // Masks are only needed for greenscreen keying: the RGB quadrant contains no
  // encoded data, so nothing else has to be masked out.
  if (opts.greenscreenColor) {
    exportMasks(
      frameSet.kind,
      frameSet.imagesDir,
      frameSet.imagePaths,
      dirs.masksDir,
      opts.cleanFrames,
      greenscreenKeyFilters(opts.greenscreenColor).join(",")
    );
  }

  const decodes = await decodeAllCaptureFrames(frameSet, width, height);
  return {
    kind: frameSet.kind,
    sourceFramePaths: frameSet.captureFramePaths,
    imagePaths: frameSet.imagePaths,
    imageWidth: Math.floor(width / 2),
    imageHeight: Math.floor(height / 2),
    decodes,
  };
}

function writeColmapOutput(opts: CliOptions, prepared: PreparedFrames, outputRoot: string, inputStem: string): void {
  const colmapDir = outputRoot;
  const { sourceFramePaths, imagePaths, imageWidth, imageHeight, decodes } = prepared;
  const metadataByFrame = decodes.map((decode) => (decode.ok ? decode.metadata : undefined));

  mkdirSync(colmapDir, { recursive: true });

  const debugRows: Array<Record<string, unknown>> = [];
  const skippedFrames: Array<{ index: number; frameName: string; reason: string }> = [];
  const validFrameIndices: number[] = [];
  const uncenteredCameraPositions: Vec3[] = [];

  for (let i = 0; i < decodes.length; i++) {
    const decode = decodes[i];
    const framePath = sourceFramePaths[i];
    if (!decode || !framePath) {
      continue;
    }
    if (!decode.ok) {
      skippedFrames.push({ index: i, frameName: basename(framePath), reason: decode.reason });
      continue;
    }

    const skipDecision = shouldSkipDecodedPose(decode.metadata);
    if (skipDecision.skip) {
      skippedFrames.push({
        index: i,
        frameName: basename(framePath),
        reason: skipDecision.reason ?? "invalid decoded pose",
      });
      continue;
    }

    const pose = choosePose(decode.metadata);
    validFrameIndices.push(i);
    uncenteredCameraPositions.push(pose.cameraPositionWorld);
  }

  if (validFrameIndices.length === 0) {
    throw new Error("No valid decoded frames remained after filtering undecodable frames and invalid poses.");
  }

  if (skippedFrames.length > 0) {
    console.warn(`Skipping ${skippedFrames.length} frame(s) without a usable decode:`);
    for (const skipped of skippedFrames) {
      console.warn(`  - ${skipped.frameName}: ${skipped.reason}`);
    }
  }

  const centerOffset = opts.centerData
    ? (() => {
        const centroid = computeCentroid(uncenteredCameraPositions);
        const minY =
          uncenteredCameraPositions.length > 0
            ? Math.min(...uncenteredCameraPositions.map((p) => p.y))
            : 0;
        // Keep horizontal recentering while anchoring vertical origin to the path's lowest point.
        return { x: centroid.x, y: minY, z: centroid.z };
      })()
    : { x: 0, y: 0, z: 0 };
  if (opts.centerData) {
    console.log(
      `Center offset: x=${centerOffset.x.toFixed(6)} y=${centerOffset.y.toFixed(6)} z=${centerOffset.z.toFixed(6)}`
    );
  }

  // Same transform as the camera centres: recentre, then negate Y
  // (negative-Y-up convention expected by the downstream viewer).
  const toColmapWorld = (p: Vec3): Vec3 => {
    const centered = opts.centerData ? subVec3(p, centerOffset) : p;
    return { x: centered.x, y: -centered.y, z: centered.z };
  };

  const keptFrameIndices = (() => {
    if (prepared.kind !== "video") {
      return [...validFrameIndices];
    }

    // Trim trailing frames that share the same camera pose (keep first of the stationary tail)
    const makePoseKey = (meta: FrameMetadata) => {
      const rawPose = choosePose(meta);
      const normalizedPos = toColmapWorld(rawPose.cameraPositionWorld);
      const q = normalizeQuat(rawPose.cameraRotationWorld);
      // stringify with limited precision to allow small numeric noise
      const pStr = `${normalizedPos.x.toFixed(6)},${normalizedPos.y.toFixed(6)},${normalizedPos.z.toFixed(6)}`;
      const qStr = `${q.x.toFixed(6)},${q.y.toFixed(6)},${q.z.toFixed(6)},${q.w.toFixed(6)}`;
      return `${pStr}|${qStr}`;
    };
    const allPoseKeys = validFrameIndices.map((frameIndex) => makePoseKey(metadataByFrame[frameIndex] as FrameMetadata));
    let trimFromIndex: number | null = null;
    if (allPoseKeys.length > 1) {
      let j = allPoseKeys.length - 1;
      while (j > 0 && allPoseKeys[j] === allPoseKeys[j - 1]) {
        j--;
      }
      if (j < allPoseKeys.length - 1) {
        trimFromIndex = j;
        if (DEBUG_MODE) {
          console.log(`Trimming ${allPoseKeys.length - 1 - j} trailing duplicate frames, keeping frame ${j + 1}`);
        }
      }
    }
    return trimFromIndex === null
      ? [...validFrameIndices]
      : validFrameIndices.slice(0, trimFromIndex + 1);
  })();

  const { cameraLines, cameraIdByFrameIndex } = buildColmapCameraAssignments(
    metadataByFrame,
    keptFrameIndices,
    imageWidth,
    imageHeight,
    opts.fovDeg,
    opts.extractAllCameras
  );
  const camerasTxt = [
    "# Camera list with one line of data per camera:",
    "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
    `# Number of cameras: ${cameraLines.length}`,
    ...cameraLines,
    "",
  ].join("\n");

  const imagesLines: string[] = [
    "# Image list with two lines of data per image:",
    "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
    "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    `# Number of images: ${keptFrameIndices.length}`,
  ];
  const points3DLines: string[] = [];

  for (const i of keptFrameIndices) {
    const framePath = sourceFramePaths[i];
    if (!framePath) {
      throw new Error(`Missing frame path for frame index ${i + 1}`);
    }
    if (DEBUG_MODE && (i < 3 || (i + 1) % 100 === 0)) {
      console.log(`Writing frame ${i + 1}/${sourceFramePaths.length}: ${framePath}`);
    }

    const frameName = basename(framePath);

    const decode = decodes[i];
    if (!decode?.ok) {
      throw new Error(`Missing decoded metadata for frame index ${i + 1}`);
    }
    const meta = decode.metadata;
    const rawPose = choosePose(meta);
    const pose: Pose = {
      cameraPositionWorld: toColmapWorld(rawPose.cameraPositionWorld),
      cameraRotationWorld: rawPose.cameraRotationWorld,
    };
    const { qcw, tcw } = worldToCameraPose(pose.cameraPositionWorld, pose.cameraRotationWorld);

    const imagePath = imagePaths[i];
    if (!imagePath) {
      throw new Error(`Missing output image path for frame index ${i + 1}`);
    }
    const imageId = i + 1;
    const imageName = relative(outputRoot, imagePath).split("\\").join("/");
    const cameraId = cameraIdByFrameIndex[i];
    if (cameraId === undefined) {
      throw new Error(`Missing camera ID for frame index ${i + 1}`);
    }

    imagesLines.push(
      [
        imageId,
        qcw.w.toFixed(10),
        qcw.x.toFixed(10),
        qcw.y.toFixed(10),
        qcw.z.toFixed(10),
        tcw.x.toFixed(10),
        tcw.y.toFixed(10),
        tcw.z.toFixed(10),
        cameraId,
        imageName,
      ].join(" ")
    );

    // Lidar mode: every decoded point is observed exactly once, at the texel
    // the shader sampled, in this image's pixel coordinates. HUD mode has none.
    const points2D: string[] = [];
    decode.points.forEach((point, point2DIndex) => {
      const point3DId = points3DLines.length + 1;
      const position = toColmapWorld(point.positionWorld);
      points2D.push(
        `${(point.imageU * imageWidth).toFixed(3)} ${(point.imageV * imageHeight).toFixed(3)} ${point3DId}`
      );
      points3DLines.push(
        [
          point3DId,
          position.x.toFixed(6),
          position.y.toFixed(6),
          position.z.toFixed(6),
          ...point.color,
          0,
          imageId,
          point2DIndex,
        ].join(" ")
      );
    });
    imagesLines.push(points2D.join(" "));

    debugRows.push({
      frame: frameName,
      photoPos: meta.photoPos,
      photoRot: meta.photoRot,
      photoIntrinsics: meta.photoIntrinsics,
      centerOffset,
      uncenteredPose: rawPose,
      chosenPose: pose,
      colmapWorldToCamera: {
        qcw,
        tcw,
      },
      metadata: meta,
      ...(decode.stats ? { pointDecode: decode.stats } : {}),
    });
  }

  if (opts.lidar && points3DLines.length === 0) {
    console.warn("No 3D points were decoded; points3D.txt will be empty.");
  }
  // HUD mode has no decoded points; COLMAP still gets a single placeholder point.
  const points3DTxt = [
    "# 3D point list with one line of data per point:",
    "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ...(opts.lidar
      ? [`# Number of points: ${points3DLines.length}, mean track length: 1`, ...points3DLines]
      : ["# Number of points: 1", "1 0 0 0 255 255 255 0"]),
    "",
  ].join("\n");

  writeFileSync(join(colmapDir, "cameras.txt"), camerasTxt, "utf8");
  writeFileSync(join(colmapDir, "images.txt"), `${imagesLines.join("\n")}\n`, "utf8");
  writeFileSync(join(colmapDir, "points3D.txt"), points3DTxt, "utf8");
  writeFileSync(join(colmapDir, `${inputStem}.decoded.json`), JSON.stringify(debugRows, null, 2), "utf8");

  console.log(
    `Processed ${sourceFramePaths.length} frames (wrote ${keptFrameIndices.length} images${opts.lidar ? `, ${points3DLines.length} points` : ""}).`
  );
  if (skippedFrames.length > 0) {
    console.log(`Skipped ${skippedFrames.length} frame(s) without a usable decode.`);
  }
}

async function main(): Promise<void> {
  const argv = typeof Bun !== "undefined" ? Bun.argv : process.argv;
  const opts = parseArgs(argv);
  const inputKind = getInputKind(opts.inputPath);
  if (inputKind === "image-folder" && opts.fps !== undefined) {
    throw new Error("--fps is only supported for video input.");
  }

  if (inputKind === "image-folder" && opts.weirdColourFix) {
    throw new Error("--weird-colour-fix is only supported for video input.");
  }

  if (opts.lidar) {
    const unsupported = [
      ...(opts.extractDepth ? ["--extract-depth"] : []),
      ...(opts.extractNormals ? ["--extract-normals"] : []),
      ...(opts.debugDir !== undefined ? ["--debug-dir"] : []),
    ];
    if (unsupported.length > 0) {
      throw new Error(`${unsupported.join(", ")} cannot be used with --lidar.`);
    }
  }

  DEBUG_MODE = opts.debug;
  GLOBAL_FRAME_RATE = opts.fps;

  const outputRoot = dirname(opts.inputPath);
  const inputStem =
    inputKind === "video" ? basename(opts.inputPath, extname(opts.inputPath)) : basename(opts.inputPath);
  const dirs: OutputDirs = {
    outputRoot,
    imagesDir: join(outputRoot, "images"),
    masksDir: join(outputRoot, "masks"),
    depthDir: join(outputRoot, "depth"),
    normalDir: join(outputRoot, "normal"),
    captureFramesDir: join(outputRoot, "capture-frames"),
    debugDir: opts.debugDir
      ? (isAbsolute(opts.debugDir) ? opts.debugDir : join(outputRoot, opts.debugDir))
      : undefined,
  };
  const folderFramePaths = inputKind === "image-folder" ? listFolderFramePaths(opts.inputPath) : undefined;

  if (inputKind === "image-folder") {
    const normalizedInputPath = resolve(opts.inputPath);
    const generatedDirs = opts.lidar
      ? [dirs.imagesDir, ...(opts.greenscreenColor ? [dirs.masksDir] : [])]
      : [
          dirs.imagesDir,
          dirs.masksDir,
          ...(opts.extractDepth ? [dirs.depthDir] : []),
          ...(opts.extractNormals ? [dirs.normalDir] : []),
          ...(dirs.debugDir ? [dirs.debugDir] : []),
        ];
    if (
      generatedDirs.some((generatedDir) => {
        const normalizedGeneratedDir = resolve(generatedDir);
        return process.platform === "win32"
          ? normalizedGeneratedDir.toLowerCase() === normalizedInputPath.toLowerCase()
          : normalizedGeneratedDir === normalizedInputPath;
      })
    ) {
      throw new Error(`Input image folder conflicts with generated output directory: ${opts.inputPath}`);
    }
  }

  console.log(`${inputKind === "video" ? "Input video" : "Input image folder"}: ${opts.inputPath}`);
  console.log(`Capture mode: ${opts.lidar ? "lidar" : "HUD"}`);
  if (opts.lidar && inputKind === "video") {
    console.log(`Capture frames dir: ${dirs.captureFramesDir}`);
  }
  console.log(`Images dir: ${dirs.imagesDir}`);
  console.log(`COLMAP dir: ${outputRoot}`);
  console.log(`Debug mode: ${opts.debug ? "on" : "off"}`);
  console.log(`Center data: ${opts.centerData ? "on" : "off"}`);
  if (!opts.lidar) {
    console.log(`Extract depth: ${opts.extractDepth ? "on" : "off"}`);
    console.log(`Extract normals: ${opts.extractNormals ? "on" : "off"}`);
  }
  console.log(`Extract all cameras: ${opts.extractAllCameras ? "on" : "off"}`);
  console.log(`Frame rate: ${GLOBAL_FRAME_RATE ?? "(process all frames)"}`);
  console.log(`Greenscreen mask: ${opts.greenscreenColor ?? "off"}`);
  console.log(`Weird colour fix: ${opts.weirdColourFix ? "BT.709 full-range" : "off"}`);
  if (dirs.debugDir) {
    console.log(`Debug strip export dir: ${dirs.debugDir}`);
  }

  const prepared = opts.lidar
    ? await prepareLidarFrames(opts, inputKind, dirs, folderFramePaths)
    : prepareHudFrames(opts, inputKind, dirs, folderFramePaths);

  writeColmapOutput(opts, prepared, outputRoot, inputStem);

  if (!opts.lidar && opts.extractDepth) {
    console.log(`Wrote depth maps to ${dirs.depthDir}`);
  }
  if (!opts.lidar && opts.extractNormals) {
    console.log(`Wrote normal maps to ${dirs.normalDir}`);
  }
  console.log(`Wrote ${join(outputRoot, "cameras.txt")}`);
  console.log(`Wrote ${join(outputRoot, "images.txt")}`);
  console.log(`Wrote ${join(outputRoot, "points3D.txt")}`);
  console.log(`Wrote ${join(outputRoot, `${inputStem}.decoded.json`)}`);
}

if (import.meta.main) {
  await main();
}
