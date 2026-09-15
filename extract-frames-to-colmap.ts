import { copyFileSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, isAbsolute, join, relative, resolve } from "node:path";
import { spawnSync } from "node:child_process";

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
  clipNear: number;
  clipFar: number;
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
};

type FrameSet = {
  kind: "video" | "image-folder";
  framesDir: string;
  framePaths: readonly string[];
  imagePaths: readonly string[];
};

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

// Position/quat/intrinsics/clip-plane byte layout within the decoded payload bytes
const POSITION_COMPONENT_COUNT = 3; // x,y,z
const POSITION_COMPONENT_STRIDE = 4; // bytes per float
const POSITION_BYTE_OFFSET = 0; // position starts at byte 0 in payload
const POSITION_BYTE_COUNT = POSITION_COMPONENT_COUNT * POSITION_COMPONENT_STRIDE;
const PHOTO_QUAT_BYTE_OFFSET = POSITION_BYTE_OFFSET + POSITION_BYTE_COUNT; // quaternion follows position
const QUAT_COMPONENT_COUNT = 4; // x,y,z,w
const PHOTO_QUAT_BYTE_COUNT = QUAT_COMPONENT_COUNT * POSITION_COMPONENT_STRIDE;
const PHOTO_INTRINSICS_BYTE_OFFSET = PHOTO_QUAT_BYTE_OFFSET + PHOTO_QUAT_BYTE_COUNT; // intrinsics follow quaternion
const CLIP_NEAR_BYTE_OFFSET = PHOTO_INTRINSICS_BYTE_OFFSET + 4 * POSITION_COMPONENT_STRIDE;
const CLIP_FAR_BYTE_OFFSET = CLIP_NEAR_BYTE_OFFSET + POSITION_COMPONENT_STRIDE;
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
      "  bun run extract-frames-to-colmap.ts <video-or-images-folder> [--clean-frames] [--fov-deg 60] [--debug] [--debug-dir strips_debug] [--no-center-data] [--extract-depth] [--extract-normals] [--extract-all-cameras] [--greenscreen ['#00ff00']] [--weird-colour-fix]",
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
  };
}

export function runOrThrow(command: string, args: string[], captureStdout = true): Buffer {
  const printableCmd = [command, ...args.map((a) => (a.includes(" ") ? `"${a}"` : a))].join(" ");
  if (DEBUG_MODE) {
    console.log(`[exec] ${printableCmd}`);
  }

  let stdout: Uint8Array = new Uint8Array();
  let stderr: Uint8Array = new Uint8Array();
  let status: number | null = null;
  let spawnError: unknown;

  if (typeof Bun !== "undefined") {
    const proc = Bun.spawnSync([command, ...args], {
      stdout: "pipe",
      stderr: "pipe",
    });
    const bunStdout = proc.stdout;
    const bunStderr = proc.stderr;
    if (typeof bunStdout === "string") {
      stdout = Buffer.from(bunStdout);
    } else {
      stdout = new Uint8Array(bunStdout);
    }
    if (typeof bunStderr === "string") {
      stderr = Buffer.from(bunStderr);
    } else {
      stderr = new Uint8Array(bunStderr);
    }
    status = proc.exitCode;
  } else {
    const result = spawnSync(command, args, {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: null,
      maxBuffer: 64 * 1024 * 1024,
    });
    const nodeStdout = result.stdout;
    const nodeStderr = result.stderr;
    if (typeof nodeStdout === "string") {
      stdout = Buffer.from(nodeStdout);
    } else {
      stdout = nodeStdout ?? new Uint8Array();
    }
    if (typeof nodeStderr === "string") {
      stderr = Buffer.from(nodeStderr);
    } else {
      stderr = nodeStderr ?? new Uint8Array();
    }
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

function getMediaDimensions(mediaPath: string): { width: number; height: number } {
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

function extractFrames(
  videoPath: string,
  framesDir: string,
  cleanFrames: boolean,
  weirdColourFix: boolean
): void {
  mkdirSync(framesDir, { recursive: true });

  if (cleanFrames) {
    for (const name of readdirSync(framesDir)) {
      if (name.toLowerCase().endsWith(".png")) {
        rmSync(join(framesDir, name));
      }
    }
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
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      "-i",
      videoPath,
      ...vfArgs,
      ...pixelFormatArgs,
      "-vsync",
      "0",
      join(framesDir, "frame_%06d.png"),
    ],
    false
  );
}

function runSingleImageFfmpeg(inputPath: string, outputPath: string, processingArgs: readonly string[]): void {
  runOrThrow(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      "-i",
      inputPath,
      ...processingArgs,
      "-frames:v",
      "1",
      outputPath,
    ],
    false
  );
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


function buildMaskFilter(excludedMapPanelCount: number, greenscreenColor?: string): string {
  if (!Number.isInteger(excludedMapPanelCount) || excludedMapPanelCount < 0) {
    throw new Error(`Excluded map panel count must be a non-negative integer, got ${excludedMapPanelCount}`);
  }

  const filters = greenscreenColor
    ? [
        "format=rgba",
        `colorkey=color=0x${greenscreenColor.slice(1)}:similarity=0.01:blend=0`,
        "alphaextract",
      ]
    : [
        "format=rgba",
        "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill",
      ];

  filters.push(`drawbox=x=0:y=ih-${STRIP_HEIGHT}:w=${STRIP_WIDTH}:h=${STRIP_HEIGHT}:color=black:t=fill`);

  if (excludedMapPanelCount > 0) {
    const dims = getMapPackedDimensionsExpressions();
    filters.push(
      `drawbox=x=iw-${excludedMapPanelCount}*${dims.width}:y=0:w=${excludedMapPanelCount}*${dims.width}:h=${dims.height}:color=black:t=fill`
    );
  }

  return filters.join(",");
}

function exportFrameMasks(
  frameSet: FrameSet,
  masksDir: string,
  cleanExisting: boolean,
  excludedMapPanelCount: number,
  greenscreenColor?: string
): void {
  mkdirSync(masksDir, { recursive: true });

  if (frameSet.kind === "image-folder") {
    if (cleanExisting) {
      for (const name of readdirSync(frameSet.framesDir)) {
        if (name.toLowerCase().endsWith(".mask.png")) {
          rmSync(join(frameSet.framesDir, name));
        }
      }
      for (const name of readdirSync(masksDir)) {
        if (name.toLowerCase().endsWith(".mask.png")) {
          rmSync(join(masksDir, name));
        }
      }
    }

    const maskFilter = buildMaskFilter(excludedMapPanelCount, greenscreenColor);
    for (const imagePath of frameSet.imagePaths) {
      const maskName = `${basename(imagePath)}.mask.png`;
      const imageMaskPath = join(frameSet.framesDir, maskName);
      runSingleImageFfmpeg(imagePath, imageMaskPath, ["-vf", maskFilter]);
      copyFileSync(imageMaskPath, join(masksDir, maskName));
    }
    return;
  }

  if (cleanExisting) {
    for (const name of readdirSync(frameSet.framesDir)) {
      if (name.toLowerCase().endsWith(".mask.png")) {
        rmSync(join(frameSet.framesDir, name));
      }
    }
    for (const name of readdirSync(masksDir)) {
      if (name.toLowerCase().endsWith(".png")) {
        rmSync(join(masksDir, name));
      }
    }
  }

  {
    const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
    const maskFilter = buildMaskFilter(excludedMapPanelCount, greenscreenColor);
    runOrThrow(
      "ffmpeg",
      [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        ...frArgs,
        "-start_number",
        "1",
        "-i",
        join(frameSet.framesDir, "frame_%06d.png"),
        "-vsync",
        "0",
        "-vf",
        maskFilter,
        join(frameSet.framesDir, "frame_%06d.mask.png"),
      ],
      false
    );
  }

  {
    const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
    const maskFilter = buildMaskFilter(excludedMapPanelCount, greenscreenColor);
    runOrThrow(
      "ffmpeg",
      [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        ...frArgs,
        "-start_number",
        "1",
        "-i",
        join(frameSet.framesDir, "frame_%06d.png"),
        "-vsync",
        "0",
        "-vf",
        maskFilter,
        join(masksDir, "frame_%06d.png"),
      ],
      false
    );
  }
}

function exportPackedPanelMaps(
  frameSet: FrameSet,
  outputDir: string,
  cleanExisting: boolean,
  finalWidth: number,
  finalHeight: number,
  panelOffsetFromRight: number,
  frameSuffix: string,
  outputPrefix: string,
  scaleFlags: "bilinear" | "neighbor"
): void {
  mkdirSync(outputDir, { recursive: true });

  if (frameSet.kind === "image-folder") {
    if (cleanExisting) {
      for (const name of readdirSync(outputDir)) {
        if (name.toLowerCase().endsWith(`.${frameSuffix}.png`)) {
          rmSync(join(outputDir, name));
        }
      }
    }

    const reconstructionFilter = getMapReconstructionFilterGraph(finalWidth, finalHeight, panelOffsetFromRight, outputPrefix, scaleFlags);
    for (const framePath of frameSet.framePaths) {
      runSingleImageFfmpeg(
        framePath,
        join(outputDir, `${basename(framePath)}.${frameSuffix}.png`),
        ["-filter_complex", reconstructionFilter, "-map", "[out]"]
      );
    }
    return;
  }

  if (cleanExisting) {
    for (const name of readdirSync(frameSet.framesDir)) {
      if (name.toLowerCase().endsWith(`.${frameSuffix}.png`)) {
        rmSync(join(frameSet.framesDir, name));
      }
    }

    for (const name of readdirSync(outputDir)) {
      if (name.startsWith(`${outputPrefix}_`) && name.toLowerCase().endsWith(".png")) {
        rmSync(join(outputDir, name));
      }
    }
  }

  const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
  const reconstructionFilter = getMapReconstructionFilterGraph(finalWidth, finalHeight, panelOffsetFromRight, outputPrefix, scaleFlags);
  runOrThrow(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      ...frArgs,
      "-start_number",
      "1",
      "-i",
      join(frameSet.framesDir, "frame_%06d.png"),
      "-vsync",
      "0",
      "-filter_complex",
      reconstructionFilter,
      "-map",
      "[out]",
      join(frameSet.framesDir, `frame_%06d.${frameSuffix}.png`),
    ],
    false
  );

  runOrThrow(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      ...frArgs,
      "-start_number",
      "1",
      "-i",
      join(frameSet.framesDir, "frame_%06d.png"),
      "-vsync",
      "0",
      "-filter_complex",
      reconstructionFilter,
      "-map",
      "[out]",
      join(outputDir, `${outputPrefix}_%06d.png`),
    ],
    false
  );
}

function listFramePaths(framesDir: string): string[] {
  return readdirSync(framesDir)
    .filter((name) => name.startsWith("frame_") && name.toLowerCase().endsWith(".png") && !name.toLowerCase().endsWith(".mask.png") && !name.toLowerCase().endsWith(".depth.png") && !name.toLowerCase().endsWith(".normal.png"))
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
    for (const entry of readdirSync(framesDir, { withFileTypes: true })) {
      if (entry.isFile() && SUPPORTED_IMAGE_EXTENSIONS[extname(entry.name).toLowerCase()]) {
        rmSync(join(framesDir, entry.name));
      }
    }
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
    clipNear: readFloatComp(CLIP_NEAR_BYTE_OFFSET),
    clipFar: readFloatComp(CLIP_FAR_BYTE_OFFSET),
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

export function extractMetadataStripRaw(imagePath: string): Buffer {
  return runOrThrow("ffmpeg", [
    "-hide_banner",
    "-loglevel",
    "error",
    "-i",
    imagePath,
    "-vf",
    `crop=${STRIP_WIDTH}:${STRIP_HEIGHT}:0:ih-${STRIP_HEIGHT},format=rgba`,
    "-frames:v",
    "1",
    "-f",
    "rawvideo",
    "pipe:1",
  ]);
}

export function exportMetadataStripImage(imagePath: string, outputPath: string): void {
  runOrThrow("ffmpeg", [
    "-hide_banner",
    "-loglevel",
    "error",
    "-y",
    "-i",
    imagePath,
    "-vf",
    `crop=${STRIP_WIDTH}:${STRIP_HEIGHT}:0:ih-${STRIP_HEIGHT}`,
    outputPath,
  ], false);
}

function decodeAllFrameMetadata(frameSet: FrameSet): FrameMetadata[] {
  if (frameSet.kind === "image-folder") {
    return frameSet.framePaths.map((framePath) =>
      decodeFrameMetadataStrip(extractMetadataStripRaw(framePath), basename(framePath))
    );
  }

  const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
  const raw = runOrThrow(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      ...frArgs,
      "-start_number",
      "1",
      "-i",
      join(frameSet.framesDir, "frame_%06d.png"),
      "-vf",
      `crop=${STRIP_WIDTH}:${STRIP_HEIGHT}:0:ih-${STRIP_HEIGHT},format=rgba`,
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

  if (cleanExisting) {
    for (const name of readdirSync(stripDir)) {
      if (
        frameSet.kind === "image-folder"
          ? name.toLowerCase().endsWith(".strip.png")
          : name.toLowerCase().endsWith(".png")
      ) {
        rmSync(join(stripDir, name));
      }
    }
  }

  if (frameSet.kind === "image-folder") {
    for (const framePath of frameSet.framePaths) {
      runSingleImageFfmpeg(
        framePath,
        join(stripDir, `${basename(framePath)}.strip.png`),
        ["-vf", `crop=${STRIP_WIDTH}:${STRIP_HEIGHT}:0:ih-${STRIP_HEIGHT}`]
      );
    }
    return;
  }

  const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
  runOrThrow(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      ...frArgs,
      "-start_number",
      "1",
      "-i",
      join(frameSet.framesDir, "frame_%06d.png"),
      "-vsync",
      "0",
      "-vf",
      `crop=${STRIP_WIDTH}:${STRIP_HEIGHT}:0:ih-${STRIP_HEIGHT}`,
      join(stripDir, "strip_%06d.png"),
    ],
    false
  );
}

function exportDebugPackedPanelMaps(
  frameSet: FrameSet,
  debugDir: string,
  cleanExisting: boolean,
  finalWidth: number,
  finalHeight: number,
  panelOffsetFromRight: number,
  mapName: string,
  scaleFlags: "bilinear" | "neighbor"
): void {
  const mapDir = join(debugDir, mapName);
  mkdirSync(mapDir, { recursive: true });

  if (cleanExisting) {
    for (const name of readdirSync(mapDir)) {
      if (
        frameSet.kind === "image-folder"
          ? name.toLowerCase().endsWith(`.${mapName}.png`)
          : name.startsWith(`${mapName}_`) && name.toLowerCase().endsWith(".png")
      ) {
        rmSync(join(mapDir, name));
      }
    }
  }

  const reconstructionFilter = getMapReconstructionFilterGraph(finalWidth, finalHeight, panelOffsetFromRight, mapName, scaleFlags);
  if (frameSet.kind === "image-folder") {
    for (const framePath of frameSet.framePaths) {
      runSingleImageFfmpeg(
        framePath,
        join(mapDir, `${basename(framePath)}.${mapName}.png`),
        ["-filter_complex", reconstructionFilter, "-map", "[out]"]
      );
    }
    return;
  }

  const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
  runOrThrow(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      ...frArgs,
      "-start_number",
      "1",
      "-i",
      join(frameSet.framesDir, "frame_%06d.png"),
      "-vsync",
      "0",
      "-filter_complex",
      reconstructionFilter,
      "-map",
      "[out]",
      join(mapDir, `${mapName}_%06d.png`),
    ],
    false
  );
}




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
  metadataByFrame: readonly FrameMetadata[],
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
    const definition = toColmapCameraDefinition(width, height, fovDeg, metadataByFrame[0]?.photoIntrinsics);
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

function main(): void {
  const argv = typeof Bun !== "undefined" ? Bun.argv : process.argv;
  const opts = parseArgs(argv);
  const inputKind = getInputKind(opts.inputPath);
  if (inputKind === "image-folder" && opts.fps !== undefined) {
    throw new Error("--fps is only supported for video input.");
  }

  if (inputKind === "image-folder" && opts.weirdColourFix) {
    throw new Error("--weird-colour-fix is only supported for video input.");
  }

  DEBUG_MODE = opts.debug;
  GLOBAL_FRAME_RATE = opts.fps;

  const outputRoot = dirname(opts.inputPath);
  const inputStem =
    inputKind === "video" ? basename(opts.inputPath, extname(opts.inputPath)) : basename(opts.inputPath);
  const framesDir = join(outputRoot, "images");
  const masksDir = join(outputRoot, "masks");
  const depthDir = join(outputRoot, "depth");
  const normalDir = join(outputRoot, "normal");
  const colmapDir = outputRoot;
  const debugDir = opts.debugDir
    ? (isAbsolute(opts.debugDir) ? opts.debugDir : join(outputRoot, opts.debugDir))
    : undefined;
  const folderFramePaths = inputKind === "image-folder" ? listFolderFramePaths(opts.inputPath) : undefined;

  if (inputKind === "image-folder") {
    const normalizedInputPath = resolve(opts.inputPath);
    const generatedDirs = [
      framesDir,
      masksDir,
      ...(opts.extractDepth ? [depthDir] : []),
      ...(opts.extractNormals ? [normalDir] : []),
      ...(debugDir ? [debugDir] : []),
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
  console.log(`Frames dir: ${framesDir}`);
  console.log(`COLMAP dir: ${colmapDir}`);
  console.log(`Debug mode: ${opts.debug ? "on" : "off"}`);
  console.log(`Center data: ${opts.centerData ? "on" : "off"}`);
  console.log(`Extract depth: ${opts.extractDepth ? "on" : "off"}`);
  console.log(`Extract normals: ${opts.extractNormals ? "on" : "off"}`);
  console.log(`Extract all cameras: ${opts.extractAllCameras ? "on" : "off"}`);
  console.log(`Frame rate: ${GLOBAL_FRAME_RATE ?? "(process all frames)"}`);
  console.log(`Greenscreen mask: ${opts.greenscreenColor ?? "off"}`);
  console.log(`Weird colour fix: ${opts.weirdColourFix ? "BT.709 full-range" : "off"}`);
  if (debugDir) {
    console.log(`Debug strip export dir: ${debugDir}`);
  }

  let width: number;
  let height: number;
  let frameSet: FrameSet;
  if (inputKind === "video") {
    ({ width, height } = getMediaDimensions(opts.inputPath));
    extractFrames(opts.inputPath, framesDir, opts.cleanFrames, opts.weirdColourFix);
    const framePaths = listFramePaths(framesDir);
    if (framePaths.length === 0) {
      throw new Error("No frames were found.");
    }
    frameSet = { kind: "video", framesDir, framePaths, imagePaths: framePaths };
  } else {
    let expectedWidth: number | undefined;
    let expectedHeight: number | undefined;
    for (const framePath of folderFramePaths as readonly string[]) {
      const dimensions = getMediaDimensions(framePath);
      if (
        !Number.isInteger(dimensions.width) ||
        !Number.isInteger(dimensions.height) ||
        dimensions.width < STRIP_WIDTH ||
        dimensions.height < STRIP_HEIGHT
      ) {
        throw new Error(
          `Image is too small for metadata strip: ${framePath} is ${dimensions.width}x${dimensions.height}; minimum is ${STRIP_WIDTH}x${STRIP_HEIGHT}`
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
    width = expectedWidth as number;
    height = expectedHeight as number;
    const framePaths = folderFramePaths as readonly string[];
    const imagePaths = exportFolderFrames(framePaths, framesDir, opts.cleanFrames);
    frameSet = { kind: "image-folder", framesDir, framePaths, imagePaths };
  }

  const framePaths = frameSet.framePaths;
  const imagePaths = frameSet.imagePaths;
  const normalPanelOffsetFromRight = opts.extractDepth ? 1 : 0;
  const extractedMapPanelCount = (opts.extractNormals ? 1 : 0) + (opts.extractDepth ? 1 : 0);

  exportFrameMasks(frameSet, masksDir, opts.cleanFrames, extractedMapPanelCount, opts.greenscreenColor);
  if (opts.extractNormals) {
    exportPackedPanelMaps(frameSet, normalDir, opts.cleanFrames, width, height, normalPanelOffsetFromRight, "normal", "normal", "bilinear");
  }
  if (opts.extractDepth) {
    exportPackedPanelMaps(frameSet, depthDir, opts.cleanFrames, width, height, 0, "depth", "depth", "neighbor");
  }

  if (debugDir) {
    exportDebugStrips(frameSet, debugDir, opts.cleanFrames);
    if (opts.extractNormals) {
      exportDebugPackedPanelMaps(frameSet, debugDir, opts.cleanFrames, width, height, normalPanelOffsetFromRight, "normal", "bilinear");
    }
    if (opts.extractDepth) {
      exportDebugPackedPanelMaps(frameSet, debugDir, opts.cleanFrames, width, height, 0, "depth", "neighbor");
    }
  }

  const metadataByFrame = decodeAllFrameMetadata(frameSet);

  mkdirSync(colmapDir, { recursive: true });

  // imagesLines will be created after trimming logic so header matches kept frames

  const debugRows: Array<Record<string, unknown>> = [];
  const skippedFrames: Array<{ index: number; frameName: string; reason: string }> = [];
  const validFrameIndices: number[] = [];
  const uncenteredCameraPositions: Vec3[] = [];

  for (let i = 0; i < metadataByFrame.length; i++) {
    const meta = metadataByFrame[i];
    const framePath = framePaths[i];
    if (!meta || !framePath) {
      continue;
    }

    const skipDecision = shouldSkipDecodedPose(meta);
    if (skipDecision.skip) {
      skippedFrames.push({
        index: i,
        frameName: basename(framePath),
        reason: skipDecision.reason ?? "invalid decoded pose",
      });
      continue;
    }

    const pose = choosePose(meta);
    validFrameIndices.push(i);
    uncenteredCameraPositions.push(pose.cameraPositionWorld);
  }

  if (validFrameIndices.length === 0) {
    throw new Error("No valid decoded frames remained after filtering invalid metadata poses.");
  }

  if (skippedFrames.length > 0) {
    console.warn(`Skipping ${skippedFrames.length} frame(s) with invalid decoded poses:`);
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

  const keptFrameIndices = (() => {
    if (frameSet.kind !== "video") {
      return [...validFrameIndices];
    }

    // Trim trailing frames that share the same camera pose (keep first of the stationary tail)
    const makePoseKey = (meta: FrameMetadata, centerOffsetLocal: Vec3) => {
      const rawPose = choosePose(meta);
      const centered = opts.centerData ? subVec3(rawPose.cameraPositionWorld, centerOffsetLocal) : rawPose.cameraPositionWorld;
      const normalizedPos = { x: centered.x, y: -centered.y, z: centered.z };
      const q = normalizeQuat(rawPose.cameraRotationWorld);
      // stringify with limited precision to allow small numeric noise
      const pStr = `${normalizedPos.x.toFixed(6)},${normalizedPos.y.toFixed(6)},${normalizedPos.z.toFixed(6)}`;
      const qStr = `${q.x.toFixed(6)},${q.y.toFixed(6)},${q.z.toFixed(6)},${q.w.toFixed(6)}`;
      return `${pStr}|${qStr}`;
    };
    const allPoseKeys = validFrameIndices.map((frameIndex) =>
      makePoseKey(metadataByFrame[frameIndex] as FrameMetadata, centerOffset)
    );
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
    width,
    height,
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
  

  for (const i of keptFrameIndices) {
    const framePath = framePaths[i];
    if (!framePath) {
      throw new Error(`Missing frame path for frame index ${i + 1}`);
    }
    if (DEBUG_MODE && (i < 3 || (i + 1) % 100 === 0)) {
      console.log(`Decoding frame ${i + 1}/${framePaths.length}: ${framePath}`);
    }

    const frameName = basename(framePath);

    const meta = metadataByFrame[i];
    if (!meta) {
      throw new Error(`Missing decoded metadata for frame index ${i + 1}`);
    }
    const rawPose = choosePose(meta);
    const centeredPosition = opts.centerData
      ? subVec3(rawPose.cameraPositionWorld, centerOffset)
      : rawPose.cameraPositionWorld;
    // Export with negative-Y-up convention expected by downstream viewer.
    const normalizedPosition = {
      x: centeredPosition.x,
      y: -centeredPosition.y,
      z: centeredPosition.z,
    };
    const pose: Pose = {
      cameraPositionWorld: normalizedPosition,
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
    imagesLines.push("");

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
    });
  }

  const points3DTxt = [
    "# 3D point list with one line of data per point:",
    "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    "# Number of points: 1",
    "1 0 0 0 255 255 255 0",
    "",
  ].join("\n");

  writeFileSync(join(colmapDir, "cameras.txt"), camerasTxt, "utf8");
  writeFileSync(join(colmapDir, "images.txt"), `${imagesLines.join("\n")}\n`, "utf8");
  writeFileSync(join(colmapDir, "points3D.txt"), points3DTxt, "utf8");
  writeFileSync(join(colmapDir, `${inputStem}.decoded.json`), JSON.stringify(debugRows, null, 2), "utf8");

  console.log(`Processed ${framePaths.length} frames (wrote ${keptFrameIndices.length} images).`);
  if (skippedFrames.length > 0) {
    console.log(`Skipped ${skippedFrames.length} frame(s) with invalid decoded poses.`);
  }
  if (opts.extractDepth) {
    console.log(`Wrote depth maps to ${depthDir}`);
  }
  if (opts.extractNormals) {
    console.log(`Wrote normal maps to ${normalDir}`);
  }
  console.log(`Wrote ${join(colmapDir, "cameras.txt")}`);
  console.log(`Wrote ${join(colmapDir, "images.txt")}`);
  console.log(`Wrote ${join(colmapDir, "points3D.txt")}`);
  console.log(`Wrote ${join(colmapDir, `${inputStem}.decoded.json`)}`);
}

if (import.meta.main) {
  main();
}
