import { copyFileSync, mkdirSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, isAbsolute, join, parse, relative, resolve } from "node:path";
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
  lidar: boolean;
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
      "  --lidar  Lidar Mode capture (CameraDataHUD with Lidar Mode on). Writes the RGB quadrant to images/,",
      "           depths/ (16-bit inverse depth PNG, LichtFeld format), depth_m/ (float32 metres, zstd-compressed .npy.zst)",
      "           and normals/ (8-bit OpenCV camera space), decoded through the frame's colour codebook so world",
      "           post-processing (tonemapping, grading) is undone. Not combinable with --extract-depth/--extract-normals.",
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
      "-fps_mode",
      "passthrough",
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


function buildMaskFilter(excludedMapPanelCount: number, greenscreenColor?: string, maskStrip = true): string {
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

  if (maskStrip) {
    filters.push(`drawbox=x=0:y=ih-${STRIP_HEIGHT}:w=${STRIP_WIDTH}:h=${STRIP_HEIGHT}:color=black:t=fill`);
  }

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
  greenscreenColor?: string,
  maskStrip = true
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

    const maskFilter = buildMaskFilter(excludedMapPanelCount, greenscreenColor, maskStrip);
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
    const maskFilter = buildMaskFilter(excludedMapPanelCount, greenscreenColor, maskStrip);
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
        "-fps_mode",
        "passthrough",
        "-vf",
        maskFilter,
        join(frameSet.framesDir, "frame_%06d.mask.png"),
      ],
      false
    );
  }

  {
    const frArgs = GLOBAL_FRAME_RATE ? ["-framerate", String(GLOBAL_FRAME_RATE)] : [];
    const maskFilter = buildMaskFilter(excludedMapPanelCount, greenscreenColor, maskStrip);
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
        "-fps_mode",
        "passthrough",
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
      "-fps_mode",
      "passthrough",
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
      "-fps_mode",
      "passthrough",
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
      "-fps_mode",
      "passthrough",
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
      "-fps_mode",
      "passthrough",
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

// ===========================================================================
// Lidar mode (--lidar). Layout written by CameraShader.shader with Lidar Mode
// on; keep in sync. 2x2 split, each quadrant floor(W/2) x floor(H/2):
//   top-left RGB              | top-right depth (15-bit code)
//   bottom-left strip+codebook | bottom-right normals (15-bit code)
// Codes are 3 base-32 digits (reflected Gray, R high) at 32 levels per channel.
// The codebook holds every level combination after the same post-processing
// as the data, so pixels are decoded by nearest codebook colour, which undoes
// any per-pixel colour mapping (tonemapping, grading, tint, dithering).
// ===========================================================================
export const LIDAR_DEPTH_MIN_METERS = 0.01;
export const LIDAR_DEPTH_MAX_METERS = 1000;
const LIDAR_DEPTH_CODE_SPAN = 32766; // depth codes 1..32767, 0 = no surface
const LIDAR_NORMAL_NONE = 32767;
const LIDAR_OCT_STEPS = 180; // normals: 181 x 181 octahedral grid
const LIDAR_LEVELS = 32;
const LIDAR_CODES = LIDAR_LEVELS ** 3;
const LIDAR_CODEBOOK_ORIGIN_X = 128; // from the bottom-left corner, y up
const LIDAR_CODEBOOK_CELL = 2;
const LIDAR_CODEBOOK_COLS = 256;
const LIDAR_CODEBOOK_ROWS = 128;
const LIDAR_MIN_WIDTH = LIDAR_CODEBOOK_ORIGIN_X + LIDAR_CODEBOOK_COLS * LIDAR_CODEBOOK_CELL;
const LIDAR_MIN_HEIGHT = Math.max(STRIP_HEIGHT, LIDAR_CODEBOOK_ROWS * LIDAR_CODEBOOK_CELL);
// A pixel decodes only when its nearest codebook colour is clearly nearer than
// the second nearest, and within this distance (8-bit units).
const LIDAR_MAX_MATCH_DISTANCE = 8;
const LIDAR_MATCH_RATIO = 0.6;
const LIDAR_MIN_CODEBOOK_SPACING = 2;

export type RgbImage = { data: Buffer; width: number; height: number };

export function readRgb24(imagePath: string, width: number, height: number): RgbImage {
  const data = runOrThrow("ffmpeg", [
    "-hide_banner", "-loglevel", "error",
    "-i", imagePath,
    "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
  ]);
  if (data.length !== width * height * 3) {
    throw new Error(`Expected ${width}x${height} RGB from ${imagePath}, got ${data.length} bytes`);
  }
  return { data, width, height };
}

export function writeRawImage(outputPath: string, data: Buffer, width: number, height: number, pixFmt: "rgb24" | "gray16be"): void {
  const rawPath = `${outputPath}.raw.tmp`;
  writeFileSync(rawPath, data);
  try {
    runOrThrow("ffmpeg", [
      "-hide_banner", "-loglevel", "error", "-y",
      "-f", "rawvideo", "-pix_fmt", pixFmt, "-s", `${width}x${height}`, "-i", rawPath,
      "-frames:v", "1", "-update", "1", outputPath,
    ], false);
  } finally {
    rmSync(rawPath, { force: true });
  }
}

/** A standard .npy file (v1.0, little-endian float32, C order) holding `data` as height x width. */
export function npyFloat32Bytes(data: Float32Array, height: number, width: number): Buffer {
  let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${height}, ${width}), }`;
  header += " ".repeat((64 - ((10 + header.length + 1) % 64)) % 64) + "\n";
  const preamble = Buffer.alloc(10);
  preamble.write("\x93NUMPY", 0, "latin1");
  preamble[6] = 1;
  preamble[7] = 0;
  preamble.writeUInt16LE(header.length, 8);
  return Buffer.concat([preamble, Buffer.from(header, "latin1"), Buffer.from(data.buffer, data.byteOffset, data.byteLength)]);
}

export function writeNpyFloat32(outputPath: string, data: Float32Array, height: number, width: number): void {
  writeFileSync(outputPath, npyFloat32Bytes(data, height, width));
}

/**
 * Writes `data` as a zstd-compressed .npy (`outputPath` should end in .npy.zst):
 * ~40x smaller than plain .npy for Lidar depth, lossless. In Python:
 *   np.load(io.BytesIO(zstandard.ZstdDecompressor().decompress(path.read_bytes())))
 */
export function writeNpyFloat32Zstd(outputPath: string, data: Float32Array, height: number, width: number): void {
  writeFileSync(`${outputPath}.tmp`, Bun.zstdCompressSync(npyFloat32Bytes(data, height, width), { level: 3 }));
  renameSync(`${outputPath}.tmp`, outputPath);
}

// Levels index (r * 1024 + g * 32 + b) -> 15-bit code (inverse reflected Gray).
function lidarLevelsToCode(levelsIndex: number): number {
  const d2 = levelsIndex >> 10;
  let d1 = (levelsIndex >> 5) & 31;
  let d0 = levelsIndex & 31;
  if (d2 & 1) d1 = 31 - d1;
  const prefix = (d2 << 5) | d1;
  if (prefix & 1) d0 = 31 - d0;
  return (prefix << 5) | d0;
}

// Codebook cell (x right, y up) -> levels index; mirrors LidarCodebookLevels.
function lidarCodebookLevelsIndex(cellX: number, cellY: number): number {
  const tileCol = cellX >> 5;
  const tileRow = cellY >> 5;
  const b = tileCol & 1 ? 31 - (cellX & 31) : cellX & 31;
  const g = tileRow & 1 ? 31 - (cellY & 31) : cellY & 31;
  const r = tileRow * 8 + (tileRow & 1 ? 7 - tileCol : tileCol);
  return (r << 10) | (g << 5) | b;
}

// Nearest-colour decoder built from one frame's codebook.
class LidarCodebook {
  private readonly colours = new Float32Array(LIDAR_CODES * 3);
  private readonly bucketStart = new Int32Array(32 ** 3 + 1);
  private readonly bucketEntries = new Int32Array(LIDAR_CODES);
  private readonly cache = new Map<number, number>();
  private readonly groupCache = new Map<number, number[]>();
  private readonly ambiguous = new Uint8Array(LIDAR_CODES);
  /** Fraction of codebook colours within LIDAR_MIN_CODEBOOK_SPACING of another one. */
  readonly ambiguousFraction: number;

  constructor(frame: RgbImage) {
    for (let cellY = 0; cellY < LIDAR_CODEBOOK_ROWS; cellY++) {
      for (let cellX = 0; cellX < LIDAR_CODEBOOK_COLS; cellX++) {
        const index = lidarCodebookLevelsIndex(cellX, cellY);
        for (let dy = 0; dy < LIDAR_CODEBOOK_CELL; dy++) {
          const row = frame.height - 1 - (cellY * LIDAR_CODEBOOK_CELL + dy);
          for (let dx = 0; dx < LIDAR_CODEBOOK_CELL; dx++) {
            const at = (row * frame.width + LIDAR_CODEBOOK_ORIGIN_X + cellX * LIDAR_CODEBOOK_CELL + dx) * 3;
            for (let c = 0; c < 3; c++) this.colours[index * 3 + c]! += frame.data[at + c]! / LIDAR_CODEBOOK_CELL ** 2;
          }
        }
      }
    }
    // Bucket the colours on an 8-unit grid (counting sort).
    const bucketOf = new Int32Array(LIDAR_CODES);
    for (let i = 0; i < LIDAR_CODES; i++) {
      bucketOf[i] = this.bucketIndex(this.colours[i * 3]!, this.colours[i * 3 + 1]!, this.colours[i * 3 + 2]!);
      this.bucketStart[bucketOf[i]! + 1]!++;
    }
    for (let b = 0; b < 32 ** 3; b++) this.bucketStart[b + 1]! += this.bucketStart[b]!;
    const fill = this.bucketStart.slice(0, 32 ** 3);
    for (let i = 0; i < LIDAR_CODES; i++) this.bucketEntries[fill[bucketOf[i]!]!++] = i;

    // Colours the post-processing squeezed next to another one cannot be
    // told apart from it under pixel noise, so they never decode.
    let ambiguous = 0;
    for (let i = 0; i < LIDAR_CODES; i++) {
      const [, , nearestOther] = this.nearestTwo(this.colours[i * 3]!, this.colours[i * 3 + 1]!, this.colours[i * 3 + 2]!, i);
      if (nearestOther < LIDAR_MIN_CODEBOOK_SPACING ** 2) {
        this.ambiguous[i] = 1;
        ambiguous++;
      }
    }
    this.ambiguousFraction = ambiguous / LIDAR_CODES;
  }

  private bucketIndex(r: number, g: number, b: number): number {
    const q = (v: number) => Math.min(31, Math.max(0, Math.floor(v / 8)));
    return (q(r) << 10) | (q(g) << 5) | q(b);
  }

  // [best entry, squared distance to the second best] within the 3x3x3
  // neighbouring buckets (exact up to 8 units); `skip` excludes one entry.
  private nearestTwo(r: number, g: number, b: number, skip = -1): [number, number, number] {
    let best = -1, bestD = Infinity, secondD = Infinity;
    const br = Math.floor(r / 8), bg = Math.floor(g / 8), bb = Math.floor(b / 8);
    for (let ir = Math.max(0, br - 1); ir <= Math.min(31, br + 1); ir++) {
      for (let ig = Math.max(0, bg - 1); ig <= Math.min(31, bg + 1); ig++) {
        for (let ib = Math.max(0, bb - 1); ib <= Math.min(31, bb + 1); ib++) {
          const bucket = (ir << 10) | (ig << 5) | ib;
          for (let k = this.bucketStart[bucket]!; k < this.bucketStart[bucket + 1]!; k++) {
            const e = this.bucketEntries[k]!;
            if (e === skip) continue;
            const d = (this.colours[e * 3]! - r) ** 2 + (this.colours[e * 3 + 1]! - g) ** 2 + (this.colours[e * 3 + 2]! - b) ** 2;
            if (d < bestD) { secondD = bestD; bestD = d; best = e; }
            else if (d < secondD) secondD = d;
          }
        }
      }
    }
    return [best, secondD, bestD];
  }

  /** Levels index of the codebook colour that 8-bit (r, g, b) clearly matches, or -1. */
  matchIndex(r: number, g: number, b: number): number {
    const key = (r << 16) | (g << 8) | b;
    const cached = this.cache.get(key);
    if (cached !== undefined) return cached;
    const [best, secondD, bestD] = this.nearestTwo(r, g, b);
    const ok = best >= 0 && !this.ambiguous[best] && bestD <= LIDAR_MAX_MATCH_DISTANCE ** 2 && bestD <= LIDAR_MATCH_RATIO ** 2 * secondD;
    const index = ok ? best : -1;
    this.cache.set(key, index);
    return index;
  }

  /**
   * When 8-bit (r, g, b) is nearest a codebook colour that another one merged
   * with (see `ambiguous`), every entry within LIDAR_MIN_CODEBOOK_SPACING of it:
   * the codes the pixel may hold. Empty otherwise.
   */
  mergedGroup(r: number, g: number, b: number): readonly number[] {
    const key = (r << 16) | (g << 8) | b;
    const cached = this.groupCache.get(key);
    if (cached) return cached;
    const [best, , bestD] = this.nearestTwo(r, g, b);
    let group: number[] = [];
    if (best >= 0 && this.ambiguous[best] && bestD <= LIDAR_MAX_MATCH_DISTANCE ** 2) {
      const cr = this.colours[best * 3]!, cg = this.colours[best * 3 + 1]!, cb = this.colours[best * 3 + 2]!;
      const br = Math.floor(cr / 8), bg = Math.floor(cg / 8), bb = Math.floor(cb / 8);
      for (let ir = Math.max(0, br - 1); ir <= Math.min(31, br + 1); ir++) {
        for (let ig = Math.max(0, bg - 1); ig <= Math.min(31, bg + 1); ig++) {
          for (let ib = Math.max(0, bb - 1); ib <= Math.min(31, bb + 1); ib++) {
            const bucket = (ir << 10) | (ig << 5) | ib;
            for (let k = this.bucketStart[bucket]!; k < this.bucketStart[bucket + 1]!; k++) {
              const e = this.bucketEntries[k]!;
              const d = (this.colours[e * 3]! - cr) ** 2 + (this.colours[e * 3 + 1]! - cg) ** 2 + (this.colours[e * 3 + 2]! - cb) ** 2;
              if (d < LIDAR_MIN_CODEBOOK_SPACING ** 2) group.push(e);
            }
          }
        }
      }
    }
    this.groupCache.set(key, group);
    return group;
  }

  colour(index: number, channel: number): number {
    return this.colours[index * 3 + channel]!;
  }

  /**
   * 15-bit code of the pixel at byte offset `at` after subtracting `bias`
   * (see LidarBias), or -1 when it matches no codebook colour clearly.
   */
  decode(data: Buffer, at: number, bias?: readonly [number, number, number]): number {
    const c = (i: number) => Math.min(255, Math.max(0, Math.round(data[at + i]! - (bias ? bias[i]! : 0))));
    const index = this.matchIndex(c(0), c(1), c(2));
    return index < 0 ? -1 : lidarLevelsToCode(index);
  }
}

// Some worlds' post-processing (bloom, vignette, lens effects) shifts colours
// smoothly across the frame, which the codebook in one corner doesn't see. The
// shift is estimated per tile from the pixels that already decode clearly
// (unwrapped outwards from the best tile, see the constructor) and subtracted
// before decoding; refined so more pixels join each pass.
const LIDAR_BIAS_TILE = 16;
const LIDAR_BIAS_PASSES = 3;
const LIDAR_BIAS_MIN_SAMPLES = 12;

class LidarBias {
  private readonly tilesX: number;
  private readonly tilesY: number;
  private field: Float32Array;
  private readonly out: [number, number, number] = [0, 0, 0];

  /** Quadrant at pixel (qx, qy) of `frame`, qw x qh. */
  constructor(codebook: LidarCodebook, frame: RgbImage, qx: number, qy: number, qw: number, qh: number) {
    const T = LIDAR_BIAS_TILE;
    const tilesX = (this.tilesX = Math.ceil(qw / T));
    const tilesY = (this.tilesY = Math.ceil(qh / T));
    const tiles = tilesX * tilesY;
    this.field = new Float32Array(tiles * 3);
    const samples = [new Float32Array(T * T), new Float32Array(T * T), new Float32Array(T * T)];
    const result: [number, number, number] = [0, 0, 0];

    // Median shift of one tile's clearly matching pixels after subtracting `guess`
    // (or the current field); the sample count, 0 if too few to trust.
    const estimate = (t: number, guess: readonly number[] | null): number => {
      const tx = t % tilesX, ty = Math.floor(t / tilesX);
      let n = 0;
      for (let y = ty * T; y < Math.min(qh, (ty + 1) * T); y += 2) {
        for (let x = tx * T; x < Math.min(qw, (tx + 1) * T); x += 2) {
          const at = ((qy + y) * frame.width + qx + x) * 3;
          const b = guess ?? this.at(x, y);
          const c = (i: number) => Math.min(255, Math.max(0, Math.round(frame.data[at + i]! - b[i]!)));
          const index = codebook.matchIndex(c(0), c(1), c(2));
          if (index < 0) continue;
          for (let i = 0; i < 3; i++) samples[i]![n] = frame.data[at + i]! - codebook.colour(index, i);
          n++;
        }
      }
      if (n < LIDAR_BIAS_MIN_SAMPLES) return 0;
      for (let i = 0; i < 3; i++) result[i] = samples[i]!.subarray(0, n).sort()[n >> 1]!;
      return n;
    };

    // A shift past half a level spacing matches the neighbouring level just as
    // clearly, so tiles estimated on their own can lock one level off (a whole
    // region then decodes at the wrong depth). Like phase unwrapping, tiles are
    // estimated outwards from the one matching best unshifted, each starting from
    // its estimated neighbours, so the shift can only change gradually.
    const zero = [0, 0, 0];
    let seed = 0, seedCount = -1;
    for (let t = 0; t < tiles; t++) {
      const n = estimate(t, zero);
      if (n > seedCount) { seedCount = n; seed = t; }
    }
    const known = new Uint8Array(tiles);
    const set = (t: number, v: readonly number[]) => { for (let i = 0; i < 3; i++) this.field[t * 3 + i] = v[i]!; known[t] = 1; };
    set(seed, estimate(seed, zero) ? result : zero);
    const queue = [seed];
    const guess = [0, 0, 0];
    for (let head = 0; head < queue.length; head++) {
      const t = queue[head]!;
      const tx = t % tilesX, ty = Math.floor(t / tilesX);
      for (const [nx, ny] of [[tx + 1, ty], [tx - 1, ty], [tx, ty + 1], [tx, ty - 1]] as const) {
        if (nx < 0 || ny < 0 || nx >= tilesX || ny >= tilesY) continue;
        const u = ny * tilesX + nx;
        if (known[u]) continue;
        // Guess: the mean of the neighbours estimated so far.
        guess.fill(0);
        let k = 0;
        for (const [mx, my] of [[nx + 1, ny], [nx - 1, ny], [nx, ny + 1], [nx, ny - 1]] as const) {
          if (mx < 0 || my < 0 || mx >= tilesX || my >= tilesY || !known[my * tilesX + mx]) continue;
          for (let i = 0; i < 3; i++) guess[i]! += this.field[(my * tilesX + mx) * 3 + i]!;
          k++;
        }
        for (let i = 0; i < 3; i++) guess[i]! /= k;
        set(u, estimate(u, guess) ? result : guess);
        queue.push(u);
      }
    }

    // Refine with the smooth (bilinear) field; tiles with too few samples keep their value.
    for (let pass = 1; pass < LIDAR_BIAS_PASSES; pass++) {
      const next = this.field.slice();
      for (let t = 0; t < tiles; t++) if (estimate(t, null)) for (let i = 0; i < 3; i++) next[t * 3 + i] = result[i]!;
      this.field = next;
    }
  }

  /** Bias at quadrant pixel (x, y), bilinear between tile centres. The result is reused. */
  at(x: number, y: number): readonly [number, number, number] {
    const fx = Math.min(this.tilesX - 1, Math.max(0, x / LIDAR_BIAS_TILE - 0.5));
    const fy = Math.min(this.tilesY - 1, Math.max(0, y / LIDAR_BIAS_TILE - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy);
    const x1 = Math.min(this.tilesX - 1, x0 + 1), y1 = Math.min(this.tilesY - 1, y0 + 1);
    const wx = fx - x0, wy = fy - y0;
    for (let i = 0; i < 3; i++) {
      const v = (tx: number, ty: number) => this.field[(ty * this.tilesX + tx) * 3 + i]!;
      this.out[i] = (v(x0, y0) * (1 - wx) + v(x1, y0) * wx) * (1 - wy) + (v(x0, y1) * (1 - wx) + v(x1, y1) * wx) * wy;
    }
    return this.out;
  }
}

/** Fraction of a Lidar Mode frame's codebook colours that its post-processing merged, without decoding the rest. */
export function lidarAmbiguousFraction(frame: RgbImage): number {
  assertLidarCaptureSize(frame.width, frame.height);
  return new LidarCodebook(frame).ambiguousFraction;
}

// Octahedral normal code -> OpenCV unit normal as bytes round((n + 1) / 2 * 255).
function lidarNormalBytes(code: number, out: Buffer, at: number): void {
  let x = (Math.floor(code / (LIDAR_OCT_STEPS + 1)) / LIDAR_OCT_STEPS) * 2 - 1;
  let y = ((code % (LIDAR_OCT_STEPS + 1)) / LIDAR_OCT_STEPS) * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    [x, y] = [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)];
  }
  const length = Math.hypot(x, y, z);
  out[at] = Math.round(((x / length + 1) / 2) * 255);
  out[at + 1] = Math.round(((y / length + 1) / 2) * 255);
  out[at + 2] = Math.round(((z / length + 1) / 2) * 255);
}

export type LidarFrame = {
  /** Quadrant size (half the capture). */
  width: number;
  height: number;
  /** RGB quadrant, rgb24. */
  rgb: Buffer;
  /** Eye (z) depth in metres per pixel; Infinity = no surface, NaN = unreadable pixel. */
  depth: Float32Array;
  /** OpenCV camera-space normals as bytes round((n + 1) / 2 * 255); (128, 128, 128) = none. */
  normals: Buffer;
  /** Largest 1 / depth in the frame (0 when there is no surface). */
  peakInverse: number;
  depthPixels: number;
  rejectedPixels: number;
  ambiguousFraction: number;
};

/**
 * More merged codebook colours than this and it isn't a Lidar Mode frame. A world with strong
 * colour grading merged 59% of them in frames whose depth still decoded (merged colours are
 * told apart by their neighbours); in photos without Lidar Mode it is 95% or more.
 */
export const LIDAR_MAX_AMBIGUOUS_FRACTION = 0.8;
const LIDAR_MAX_REJECTED_FRACTION = 0.5;

/** Whether a decoded frame was a readable Lidar Mode one, from its fractions of merged codebook colours and unreadable pixels. */
export function isLidarReadable(ambiguousFraction: number, rejectedFraction: number): boolean {
  return ambiguousFraction <= LIDAR_MAX_AMBIGUOUS_FRACTION && rejectedFraction <= LIDAR_MAX_REJECTED_FRACTION;
}

export function assertLidarCaptureSize(width: number, height: number): void {
  const qw = Math.floor(width / 2);
  const qh = Math.floor(height / 2);
  if (qw < LIDAR_MIN_WIDTH || qh < LIDAR_MIN_HEIGHT) {
    throw new Error(`Lidar capture ${width}x${height} is too small; each quadrant needs at least ${LIDAR_MIN_WIDTH}x${LIDAR_MIN_HEIGHT}.`);
  }
}

// Anti-aliasing in a world's post-processing blends the pixels where a code
// steps to the next one, leaving a colour between two codebook colours that
// matches neither. Such a pixel is resolved from the codes its decoded
// neighbours (5 x 5) hold: it takes the nearer end of the best-fitting blend of two of
// them (or the nearest one), if the pixel lies within the match distance of it.
// Repeated so thicker seams fill in from both sides.
// Where a world's grading paints two codes the same colour (a merged codebook
// group, e.g. two dark green levels crushed to 0), the colour says which group
// a pixel is in and its neighbours say which member: the one whose code is
// nearest the median of the decoded neighbours' codes (depth is continuous, and
// the members of a group are neighbouring levels). These bands can be wide, so
// this runs until nothing changes.
const LIDAR_RESOLVE_PASSES = 60;
const LIDAR_RESOLVE_RADIUS = 2; // neighbours within a 5 x 5 window

/** Codebook levels index per pixel of a code quadrant at (qx, qy), qw x qh; -1 = unreadable. */
function decodeLidarQuadrant(codebook: LidarCodebook, bias: LidarBias, frame: RgbImage, qx: number, qy: number, qw: number, qh: number): Int32Array {
  const index = new Int32Array(qw * qh);
  const colour = new Float32Array(qw * qh * 3); // bias-corrected
  const merged = new Map<number, readonly number[]>(); // pixel -> merged codebook group
  for (let y = 0; y < qh; y++) {
    for (let x = 0; x < qw; x++) {
      const at = ((qy + y) * frame.width + qx + x) * 3;
      const b = bias.at(x, y);
      const i = y * qw + x;
      for (let c = 0; c < 3; c++) colour[i * 3 + c] = frame.data[at + c]! - b[c]!;
      const q = (c: number) => Math.min(255, Math.max(0, Math.round(colour[i * 3 + c]!)));
      index[i] = codebook.matchIndex(q(0), q(1), q(2));
      if (index[i]! < 0) {
        const group = codebook.mergedGroup(q(0), q(1), q(2));
        if (group.length > 1) merged.set(i, group);
      }
    }
  }

  const maxD2 = LIDAR_MAX_MATCH_DISTANCE ** 2;
  const candidates: number[] = [];
  const codes: number[] = [];
  let pending: number[] = [];
  for (let i = 0; i < index.length; i++) if (index[i]! < 0) pending.push(i);
  // A pixel can only change once something in its window did: after the first
  // pass, only pixels near the last pass's resolutions are looked at again.
  let dirty = new Uint8Array(index.length).fill(1);
  for (let pass = 0; pass < LIDAR_RESOLVE_PASSES; pass++) {
    const resolved: Array<[number, number]> = [];
    for (const i of pending) {
      if (!dirty[i]) continue;
      const y = Math.floor(i / qw), x = i - y * qw;
      candidates.length = 0;
      for (let dy = -LIDAR_RESOLVE_RADIUS; dy <= LIDAR_RESOLVE_RADIUS; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= qh) continue;
        for (let dx = -LIDAR_RESOLVE_RADIUS; dx <= LIDAR_RESOLVE_RADIUS; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= qw) continue;
          const n = index[ny * qw + nx]!;
          if (n >= 0 && !candidates.includes(n)) candidates.push(n);
        }
      }
      if (!candidates.length) continue;
      const group = merged.get(i);
      if (group) {
        codes.length = 0;
        for (const n of candidates) codes.push(lidarLevelsToCode(n));
        codes.sort((a, b) => a - b);
        const target = codes[codes.length >> 1]!;
        let pick = group[0]!, pickGap = Infinity;
        for (const e of group) {
          const gap = Math.abs(lidarLevelsToCode(e) - target);
          if (gap < pickGap) { pickGap = gap; pick = e; }
        }
        resolved.push([i, pick]);
        continue;
      }
      const pr = colour[i * 3]!, pg = colour[i * 3 + 1]!, pb = colour[i * 3 + 2]!;
      let best = -1, bestD2 = Infinity;
      for (let a = 0; a < candidates.length; a++) {
        const ca = candidates[a]!;
        const ar = codebook.colour(ca, 0), ag = codebook.colour(ca, 1), ab = codebook.colour(ca, 2);
        const da = (pr - ar) ** 2 + (pg - ag) ** 2 + (pb - ab) ** 2;
        if (da < bestD2) { bestD2 = da; best = ca; }
        for (let k = a + 1; k < candidates.length; k++) {
          const ck = candidates[k]!;
          const er = codebook.colour(ck, 0) - ar, eg = codebook.colour(ck, 1) - ag, eb = codebook.colour(ck, 2) - ab;
          const len2 = er * er + eg * eg + eb * eb;
          if (len2 === 0) continue;
          const t = ((pr - ar) * er + (pg - ag) * eg + (pb - ab) * eb) / len2;
          if (t <= 0 || t >= 1) continue; // the ends are covered by the single-colour test
          const d = (pr - ar - t * er) ** 2 + (pg - ag - t * eg) ** 2 + (pb - ab - t * eb) ** 2;
          if (d < bestD2) { bestD2 = d; best = t < 0.5 ? ca : ck; }
        }
      }
      if (bestD2 <= maxD2) resolved.push([i, best]);
    }
    if (!resolved.length) break;
    dirty = new Uint8Array(index.length);
    for (const [i, value] of resolved) {
      index[i] = value;
      const y = Math.floor(i / qw), x = i - y * qw;
      for (let ny = Math.max(0, y - LIDAR_RESOLVE_RADIUS); ny <= Math.min(qh - 1, y + LIDAR_RESOLVE_RADIUS); ny++) {
        dirty.fill(1, ny * qw + Math.max(0, x - LIDAR_RESOLVE_RADIUS), ny * qw + Math.min(qw - 1, x + LIDAR_RESOLVE_RADIUS) + 1);
      }
    }
    pending = pending.filter((i) => index[i]! < 0);
  }
  return index;
}

// Decodes one full lidar capture frame (all four quadrants) into RGB, depth and normals.
export function decodeLidarFrame(frame: RgbImage): LidarFrame {
  const { width } = frame;
  assertLidarCaptureSize(frame.width, frame.height);
  const qw = Math.floor(frame.width / 2);
  const qh = Math.floor(frame.height / 2);
  const logRange = Math.log(LIDAR_DEPTH_MAX_METERS / LIDAR_DEPTH_MIN_METERS);
  const codebook = new LidarCodebook(frame);
  const depthBias = new LidarBias(codebook, frame, qw, 0, qw, qh);
  const normalBias = new LidarBias(codebook, frame, qw, qh, qw, qh);
  const px = frame.data;
  let rejected = 0;
  const depthIndex = decodeLidarQuadrant(codebook, depthBias, frame, qw, 0, qw, qh);
  const normalIndex = decodeLidarQuadrant(codebook, normalBias, frame, qw, qh, qw, qh);

  const rgb = Buffer.alloc(qw * qh * 3);
  const normals = Buffer.alloc(qw * qh * 3);
  const depth = new Float32Array(qw * qh);
  let peakInverse = 0;
  let depthPixels = 0;
  for (let y = 0; y < qh; y++) {
    for (let x = 0; x < qw; x++) {
      const out = (y * qw + x) * 3;
      const rgbAt = (y * width + x) * 3;
      px.copy(rgb, out, rgbAt, rgbAt + 3);

      normals.fill(128, out, out + 3);
      const index = depthIndex[out / 3]!;
      if (index < 0) {
        depth[out / 3] = NaN; // unreadable pixel
        rejected++;
        continue;
      }
      const code = lidarLevelsToCode(index);
      if (code === 0) {
        depth[out / 3] = Infinity;
        continue;
      }
      const meters = LIDAR_DEPTH_MIN_METERS * Math.exp(((code - 1) / LIDAR_DEPTH_CODE_SPAN) * logRange);
      depth[out / 3] = meters;
      peakInverse = Math.max(peakInverse, 1 / meters);
      depthPixels++;
      const normal = normalIndex[out / 3]!;
      const normalCode = normal < 0 ? -1 : lidarLevelsToCode(normal);
      if (normalCode >= 0 && normalCode !== LIDAR_NORMAL_NONE) lidarNormalBytes(normalCode, normals, out);
    }
  }
  return {
    width: qw,
    height: qh,
    rgb,
    depth,
    normals,
    peakInverse,
    depthPixels,
    rejectedPixels: rejected,
    ambiguousFraction: codebook.ambiguousFraction,
  };
}

export type LidarScaleEntry = { png16_inverse_scale: number; depth_fraction: number };
export const LIDAR_SCALES_NOTE =
  "depths/<name>.png value v -> metres = 1 / (v / 65535 * png16_inverse_scale), 0 = no surface or unreadable; depth_m/<name>.npy.zst is a zstd-compressed float32 .npy in metres, inf = no surface, NaN = unreadable pixel";

// Writes a decoded frame as imagePath (RGB) plus depths/<name>.png, depth_m/<name>.npy.zst
// and normals/<name>.png under outputRoot. Returns its scales.json entry.
export function writeLidarFrameOutputs(outputRoot: string, imagePath: string, frame: LidarFrame): LidarScaleEntry {
  const name = parse(imagePath).name;
  const { width: qw, height: qh, depth } = frame;
  const depthPngDir = join(outputRoot, "depths");
  const depthMetersDir = join(outputRoot, "depth_m");
  const normalsDir = join(outputRoot, "normals");
  for (const dir of [dirname(imagePath), depthPngDir, depthMetersDir, normalsDir]) mkdirSync(dir, { recursive: true });

  // LichtFeld format (same as depthpro2-run): 16-bit inverse depth scaled
  // per image, 0 = infinitely far.
  const inverseScale = frame.peakInverse > 0 ? frame.peakInverse : 1;
  const inverse16 = Buffer.alloc(qw * qh * 2);
  for (let i = 0; i < depth.length; i++) {
    const meters = depth[i]!;
    inverse16.writeUInt16BE(Number.isFinite(meters) ? Math.round((1 / meters / inverseScale) * 65535) : 0, i * 2);
  }

  writeRawImage(imagePath, frame.rgb, qw, qh, "rgb24");
  writeRawImage(join(depthPngDir, `${name}.png`), inverse16, qw, qh, "gray16be");
  writeRawImage(join(normalsDir, `${name}.png`), frame.normals, qw, qh, "rgb24");
  writeNpyFloat32Zstd(join(depthMetersDir, `${name}.npy.zst`), depth, qh, qw);
  rmSync(join(depthMetersDir, `${name}.npy`), { force: true }); // plain copy from an older run of the same frame
  return { png16_inverse_scale: inverseScale, depth_fraction: frame.depthPixels / depth.length };
}

// Strip intrinsics are for the full render; the quadrants are half size.
export function lidarQuadrantIntrinsics(k: FrameMetadata["photoIntrinsics"]): FrameMetadata["photoIntrinsics"] {
  return { fx: k.fx / 2, fy: Math.abs(k.fy) / 2, cx: k.cx / 2, cy: k.cy / 2 };
}

// Avatar root block, from the bottom-left corner, y up: one float per row of 32 one-bit cells.
const LIDAR_AVATAR_ROOT_ORIGIN_X = 136;
const LIDAR_AVATAR_ROOT_ORIGIN_Y = 272;
const LIDAR_AVATAR_ROOT_MARKER = 1234.5;

/**
 * World position of the avatar's root (the player's feet) in a lidar capture frame. Null when
 * the frame has none: the avatar's CameraHUD shader is from before it was added, or no HUD.
 */
export function decodeLidarAvatarRoot({ data, width, height }: RgbImage): Vec3 | null {
  const readRow = (row: number): number => {
    let bits = 0;
    for (let cell = 0; cell < 32; cell++) {
      const left = LIDAR_AVATAR_ROOT_ORIGIN_X + cell * CELL_SIZE;
      const bottom = LIDAR_AVATAR_ROOT_ORIGIN_Y + row * CELL_SIZE;
      let sum = 0;
      for (let dy = 2; dy < 6; dy++) {
        for (let dx = 2; dx < 6; dx++) {
          const at = ((height - 1 - bottom - dy) * width + left + dx) * 3;
          sum += (data[at] ?? 0) + (data[at + 1] ?? 0) + (data[at + 2] ?? 0);
        }
      }
      bits = (bits << 1) | (sum / (16 * 3) >= 128 ? 1 : 0);
    }
    return new Float32Array(new Int32Array([bits]).buffer)[0]!;
  };
  if (readRow(3) !== LIDAR_AVATAR_ROOT_MARKER) return null;
  const root = { x: readRow(0), y: readRow(1), z: readRow(2) };
  return isFiniteVec3(root) ? root : null;
}

// Splits every lidar capture frame into images/ (RGB quadrant), depths/,
// depth_m/ and normals/, and rescales the intrinsics to the quadrant size.
// Returns the quadrant size.
function exportLidarQuadrants(
  frameSet: FrameSet,
  metadataByFrame: FrameMetadata[],
  outputRoot: string,
  width: number,
  height: number
): { width: number; height: number } {
  assertLidarCaptureSize(width, height);
  const depthPngDir = join(outputRoot, "depths");
  const depthMetersDir = join(outputRoot, "depth_m");
  const normalsDir = join(outputRoot, "normals");
  mkdirSync(depthMetersDir, { recursive: true });

  const scales: Record<string, LidarScaleEntry> = {};
  let worstAmbiguousFraction = 0;
  let worstRejectedFraction = 0;

  frameSet.framePaths.forEach((framePath, frameIndex) => {
    const imagePath = frameSet.imagePaths[frameIndex] as string;
    const decoded = decodeLidarFrame(readRgb24(framePath, width, height));
    worstAmbiguousFraction = Math.max(worstAmbiguousFraction, decoded.ambiguousFraction);
    worstRejectedFraction = Math.max(worstRejectedFraction, decoded.rejectedPixels / decoded.depth.length);
    scales[`${parse(imagePath).name}.png`] = writeLidarFrameOutputs(outputRoot, imagePath, decoded);

    const meta = metadataByFrame[frameIndex];
    if (meta) meta.photoIntrinsics = lidarQuadrantIntrinsics(meta.photoIntrinsics);
  });

  writeFileSync(
    join(depthMetersDir, "scales.json"),
    JSON.stringify({ note: LIDAR_SCALES_NOTE, frames: scales }, null, 2),
    "utf8"
  );
  if (worstAmbiguousFraction > 0) {
    console.warn(
      `WARNING: the post-processing merges colours: up to ${(worstAmbiguousFraction * 100).toFixed(1)}% of codebook colours ` +
        `in a frame are under ${LIDAR_MIN_CODEBOOK_SPACING} levels from another. Pixels with those colours are dropped, ` +
        "and a few nearby ones may still decode wrong."
    );
  }
  if (worstRejectedFraction > 0.01) {
    console.warn(
      `WARNING: up to ${(worstRejectedFraction * 100).toFixed(1)}% of depth pixels in a frame matched no codebook colour ` +
        "clearly (merged colours, bloom, blur or lossy compression); they are NaN in depth_m/ and 0 in depths/."
    );
  }
  console.log(`Wrote RGB quadrants to ${frameSet.framesDir}, depth to ${depthPngDir} and ${depthMetersDir}, normals to ${normalsDir}`);
  return { width: Math.floor(width / 2), height: Math.floor(height / 2) };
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

  if (opts.lidar && (opts.extractDepth || opts.extractNormals)) {
    throw new Error("--extract-depth / --extract-normals read the HUD panels; --lidar always writes depth and normals.");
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
  console.log(`Capture mode: ${opts.lidar ? "lidar (RGB / depth / normal quadrants)" : "HUD"}`);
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

  if (!opts.lidar) {
    exportFrameMasks(frameSet, masksDir, opts.cleanFrames, extractedMapPanelCount, opts.greenscreenColor);
  }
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
  if (opts.lidar) {
    // After the strip is decoded: for video input this overwrites the frames.
    ({ width, height } = exportLidarQuadrants(frameSet, metadataByFrame, outputRoot, width, height));
    exportFrameMasks(frameSet, masksDir, opts.cleanFrames, 0, opts.greenscreenColor, false);
  }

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
