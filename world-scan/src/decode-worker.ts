// Decodes one Lidar capture off the main thread: metadata strip, RGB / depth /
// normal quadrants, and the workspace files (images/, depths/, depth_m/, normals/).
declare const self: Worker;

import {
  decodeFrameMetadataStrip,
  decodeLidarFrame,
  isLidarReadable,
  STRIP_HEIGHT,
  STRIP_WIDTH,
  writeRawImage,
  type FrameMetadata,
  type RgbImage,
} from "../../extract-frames-to-colmap.ts";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, parse } from "node:path";
import { writeFrameOutputs, type DepthScaleEntry, type OutputSettings } from "./outputs.ts";
import { encodeExr, measureEvOffset, mergeBrackets, type Bracket } from "./hdr.ts";

export type DecodeRequest = {
  job: number;
  root: string;
  imagePath: string;
  /** The full 2x2 capture, RGB. */
  pixels: Uint8Array;
  width: number;
  height: number;
  /** Keep raw: the full capture is written here as a PNG (when it is a Lidar frame). */
  rawPath?: string;
  /** A frame that doesn't look like Lidar Mode is kept here as a PNG to inspect. */
  rejectedPath: string;
  /** HDR: the other exposures of the same shot (full captures, `ev` stops from the main one), merged into hdrPath. */
  brackets?: Array<{ ev: number; pixels: Uint8Array; rawPath?: string }>;
  hdrPath?: string;
  /** depths/ encoding and whether to write masks/; images/ format comes from imagePath's extension. */
  output: Pick<OutputSettings, "depthFormat" | "skyMask">;
};

/** A bracket measured this far (stops) from its requested EV means the exposure change didn't apply. */
const EV_TOLERANCE = 0.3;

export type DecodeResult =
  | {
      job: number;
      ok: true;
      meta: FrameMetadata;
      width: number;
      height: number;
      rgb: Uint8Array;
      depth: Float32Array;
      normals: Uint8Array;
      scale: DepthScaleEntry;
      rejectedFraction: number;
      ambiguousFraction: number;
      hudMissing: boolean;
      /** Set when a bracket's brightness doesn't match its EV; no files were written. */
      exposureError?: string;
    }
  | { job: number; ok: false; error: string };

// The strip as the RGBA buffer decodeFrameMetadataStrip expects, cut from the decoded pixels
// (saves a second ffmpeg run per shot).
function stripRgba(data: Buffer, width: number, height: number): Buffer {
  const out = Buffer.alloc(STRIP_WIDTH * STRIP_HEIGHT * 4);
  for (let y = 0; y < STRIP_HEIGHT; y++) {
    const row = height - STRIP_HEIGHT + y;
    for (let x = 0; x < STRIP_WIDTH; x++) {
      const from = (row * width + x) * 3;
      const to = (y * STRIP_WIDTH + x) * 4;
      out[to] = data[from]!;
      out[to + 1] = data[from + 1]!;
      out[to + 2] = data[from + 2]!;
      out[to + 3] = 255;
    }
  }
  return out;
}

const asBuffer = (a: Uint8Array) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);

function writePng(path: string, image: RgbImage): void {
  mkdirSync(dirname(path), { recursive: true });
  writeRawImage(path, image.data, image.width, image.height, "rgb24");
}

self.onmessage = async (event: MessageEvent<DecodeRequest>) => {
  const { job, root, imagePath, width, height, rawPath, rejectedPath } = event.data;
  try {
    const image: RgbImage = { data: asBuffer(event.data.pixels), width, height };
    if (image.data.byteLength !== width * height * 3) throw new Error(`Expected ${width}x${height} RGB, got ${image.data.byteLength} bytes`);
    const meta = decodeFrameMetadataStrip(stripRgba(image.data, width, height), parse(imagePath).name);
    const p = meta.photoPos;
    const q = meta.photoRot;
    const hudMissing = p.x === 0 && p.y === 0 && p.z === 0 && q.x === 0 && q.y === 0 && q.z === 0;
    if (hudMissing) {
      const empty = { job, ok: true as const, meta, width: 0, height: 0, rgb: new Uint8Array(0), depth: new Float32Array(0), normals: new Uint8Array(0) };
      self.postMessage({ ...empty, scale: { depth_fraction: 0 }, rejectedFraction: 1, ambiguousFraction: 1, hudMissing });
      return;
    }
    const frame = decodeLidarFrame(image);
    // Only write files for frames that look like Lidar Mode; the main thread decides the rest.
    const looksLidar = isLidarReadable(frame.ambiguousFraction, frame.rejectedPixels / frame.depth.length);
    if (!looksLidar) writePng(rejectedPath, image);
    const { brackets: bracketFiles, hdrPath } = event.data;
    if (looksLidar && bracketFiles?.length && hdrPath) {
      // Pose, depth and normals come from the EV 0 shot (the strip and codebook clip at other
      // exposures); the other brackets only contribute their RGB quadrant.
      const brackets: Bracket[] = [{ ev: 0, rgb: frame.rgb }];
      for (const b of bracketFiles) {
        const full = { data: asBuffer(b.pixels) };
        const rgb = Buffer.alloc(frame.width * frame.height * 3);
        for (let y = 0; y < frame.height; y++) full.data.copy(rgb, y * frame.width * 3, y * width * 3, (y * width + frame.width) * 3);
        const measured = measureEvOffset(frame.rgb, rgb);
        if (measured !== null && Math.abs(measured - b.ev) > EV_TOLERANCE) {
          const sign = (v: number) => (v >= 0 ? "+" : "");
          const exposureError =
            `The ${sign(b.ev)}${b.ev} EV bracket measured ${sign(measured)}${measured.toFixed(2)} EV from the EV 0 shot ` +
            "(the exposure change didn't apply in time, or is outside the camera's Exposure range).";
          const empty = { job, ok: true as const, meta, width: 0, height: 0, rgb: new Uint8Array(0), depth: new Float32Array(0), normals: new Uint8Array(0) };
          self.postMessage({ ...empty, scale: { depth_fraction: 0 }, rejectedFraction: 0, ambiguousFraction: 0, hudMissing: false, exposureError });
          return;
        }
        brackets.push({ ev: b.ev, rgb });
      }
      mkdirSync(dirname(hdrPath), { recursive: true });
      writeFileSync(hdrPath, encodeExr(frame.width, frame.height, mergeBrackets(brackets, frame.width * frame.height)));
    }
    if (looksLidar && rawPath) {
      writePng(rawPath, image);
      for (const b of bracketFiles ?? []) if (b.rawPath) writePng(b.rawPath, { data: asBuffer(b.pixels), width, height });
    }
    const scale: DepthScaleEntry = looksLidar
      ? await writeFrameOutputs(root, imagePath, parse(imagePath).name, frame, event.data.output)
      : { depth_fraction: 0 };
    const rgb = new Uint8Array(frame.rgb.buffer, frame.rgb.byteOffset, frame.rgb.byteLength).slice();
    const normals = new Uint8Array(frame.normals.buffer, frame.normals.byteOffset, frame.normals.byteLength).slice();
    const result: DecodeResult = {
      job,
      ok: true,
      meta,
      width: frame.width,
      height: frame.height,
      rgb,
      depth: frame.depth,
      normals,
      scale,
      rejectedFraction: frame.rejectedPixels / frame.depth.length,
      ambiguousFraction: frame.ambiguousFraction,
      hudMissing: false,
    };
    self.postMessage(result, [rgb.buffer, frame.depth.buffer, normals.buffer]);
  } catch (error) {
    self.postMessage({ job, ok: false, error: error instanceof Error ? error.message : String(error) } satisfies DecodeResult);
  }
};
