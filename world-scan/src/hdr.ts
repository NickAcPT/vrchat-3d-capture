// HDR from exposure brackets.
//
// /usercamera/Exposure is a real photographic exposure: it multiplies linear
// light by exactly 2^EV before the frame is encoded as 8-bit sRGB (measured:
// -2 EV gives 0.250x, +1 EV 1.998x, in every brightness band). So each bracket,
// decoded from sRGB to linear and divided by 2^EV, is the same EV 0 scene; the
// brackets only differ in which parts are clipped or crushed by the 8 bits.
// Merging them gives scene-linear values in EV 0 units: what an EV 0 shot would
// record without the 8-bit ceiling, so highlights can go above 1.0.
//
// Colour space: the camera writes sRGB (Rec.709 primaries, D65 white, sRGB
// transfer). The EXR keeps the primaries and white and drops the transfer
// curve: linear Rec.709, tagged with chromaticities, so any viewer applying
// the usual sRGB display transform shows it exactly like the EV 0 PNG.

import { deflateSync } from "node:zlib";

/** 8-bit sRGB code value -> linear light (IEC 61966-2-1). */
export const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

/** A pixel whose brightest channel is above this code is treated as clipped in that bracket. */
const CLIP_CODE = 250;
/** Below this code a pixel's weight ramps down to 0 (8-bit quantisation dominates). */
const DARK_RAMP_CODE = 24;

/** One bracket's RGB quadrant (rgb24), `ev` stops from the EV 0 shot. */
export type Bracket = { ev: number; rgb: Uint8Array };

/**
 * Merges brackets of the same view into linear RGB (interleaved float32) in
 * EV 0 units. Every channel of a pixel uses the same weights (from its
 * brightest channel), so one channel clipping can't shift the hue. Weights
 * favour the brightest bracket that isn't clipped (2^EV: its 8-bit steps are
 * the finest in EV 0 units); pixels clipped in every bracket take the darkest
 * one, pixels black in every bracket stay 0.
 */
export function mergeBrackets(brackets: readonly Bracket[], pixelCount: number): Float32Array {
  const sorted = [...brackets].sort((a, b) => a.ev - b.ev);
  for (const b of sorted) {
    if (b.rgb.length !== pixelCount * 3) throw new Error(`Bracket EV ${b.ev} has ${b.rgb.length / 3} pixels, expected ${pixelCount}`);
  }
  const scales = sorted.map((b) => 2 ** -b.ev);
  const gains = sorted.map((b) => 2 ** b.ev);
  const out = new Float32Array(pixelCount * 3);
  for (let p = 0, i = 0; p < pixelCount; p++, i += 3) {
    let r = 0;
    let g = 0;
    let bl = 0;
    let wSum = 0;
    for (let k = 0; k < sorted.length; k++) {
      const px = sorted[k]!.rgb;
      const cr = px[i]!;
      const cg = px[i + 1]!;
      const cb = px[i + 2]!;
      const m = cr > cg ? (cr > cb ? cr : cb) : cg > cb ? cg : cb;
      if (m > CLIP_CODE || m === 0) continue;
      const w = gains[k]! * (m < DARK_RAMP_CODE ? m / DARK_RAMP_CODE : 1);
      const s = w * scales[k]!;
      r += SRGB_TO_LINEAR[cr]! * s;
      g += SRGB_TO_LINEAR[cg]! * s;
      bl += SRGB_TO_LINEAR[cb]! * s;
      wSum += w;
    }
    if (wSum > 0) {
      out[i] = r / wSum;
      out[i + 1] = g / wSum;
      out[i + 2] = bl / wSum;
    } else {
      // Clipped everywhere (best lower bound is the darkest bracket) or black everywhere (0 either way).
      const px = sorted[0]!.rgb;
      const s = scales[0]!;
      out[i] = SRGB_TO_LINEAR[px[i]!]! * s;
      out[i + 1] = SRGB_TO_LINEAR[px[i + 1]!]! * s;
      out[i + 2] = SRGB_TO_LINEAR[px[i + 2]!]! * s;
    }
  }
  return out;
}

/**
 * How many stops brighter `bracket` measures than `base` (median over pixels
 * well exposed in both), or null when too few pixels are usable to tell.
 * Catches a bracket shot before the exposure change applied, or an exposure
 * the camera clamped.
 */
export function measureEvOffset(base: Uint8Array, bracket: Uint8Array): number | null {
  const lo = 24;
  const hi = 240;
  const logs: number[] = [];
  const n = Math.min(base.length, bracket.length);
  for (let i = 0; i + 2 < n; i += 3 * 7) {
    const mb = Math.max(base[i]!, base[i + 1]!, base[i + 2]!);
    const mk = Math.max(bracket[i]!, bracket[i + 1]!, bracket[i + 2]!);
    if (mb < lo || mb > hi || mk < lo || mk > hi) continue;
    const a = SRGB_TO_LINEAR[base[i]!]! + SRGB_TO_LINEAR[base[i + 1]!]! + SRGB_TO_LINEAR[base[i + 2]!]!;
    const b = SRGB_TO_LINEAR[bracket[i]!]! + SRGB_TO_LINEAR[bracket[i + 1]!]! + SRGB_TO_LINEAR[bracket[i + 2]!]!;
    logs.push(Math.log2(b / a));
  }
  if (logs.length < 500) return null;
  logs.sort((a, b) => a - b);
  return logs[logs.length >> 1]!;
}

// --- OpenEXR writer --------------------------------------------------------------
// Single-part scanline file, R/G/B as HALF, ZIP compression (16-line blocks).

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** float32 -> IEEE half bits, round to nearest even; clamps to the finite half range. */
export function toHalf(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  f32[0] = Math.max(-65504, Math.min(65504, value));
  const x = u32[0]!;
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign; // below the smallest subnormal
    mant |= 0x800000;
    const shift = 14 - exp;
    let h = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (rem > half || (rem === half && h & 1)) h++;
    return sign | h;
  }
  let h = sign | (exp << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && h & 1)) h++; // a carry into the exponent is still correct
  return h;
}

class ByteWriter {
  private parts: Buffer[] = [];
  length = 0;
  push(b: Buffer): void {
    this.parts.push(b);
    this.length += b.length;
  }
  str(s: string): void {
    this.push(Buffer.from(`${s}\0`, "latin1"));
  }
  u8(v: number): void {
    this.push(Buffer.from([v]));
  }
  i32(...vs: number[]): void {
    const b = Buffer.alloc(4 * vs.length);
    vs.forEach((v, i) => b.writeInt32LE(v, i * 4));
    this.push(b);
  }
  f32(...vs: number[]): void {
    const b = Buffer.alloc(4 * vs.length);
    vs.forEach((v, i) => b.writeFloatLE(v, i * 4));
    this.push(b);
  }
  attr(name: string, type: string, body: (w: ByteWriter) => void): void {
    const inner = new ByteWriter();
    body(inner);
    this.str(name);
    this.str(type);
    this.i32(inner.length);
    for (const p of inner.parts) this.push(p);
  }
  concat(): Buffer {
    return Buffer.concat(this.parts, this.length);
  }
}

/** Rec.709 / sRGB primaries and D65 white, as EXR chromaticities (red, green, blue, white xy). */
const REC709_CHROMATICITIES = [0.64, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329];
const ZIP_LINES = 16;

/** Encodes interleaved linear RGB float32 as an OpenEXR file (half float, ZIP). */
export function encodeExr(width: number, height: number, rgb: Float32Array): Buffer {
  if (rgb.length !== width * height * 3) throw new Error(`EXR: expected ${width * height * 3} values, got ${rgb.length}`);
  const header = new ByteWriter();
  header.push(Buffer.from([0x76, 0x2f, 0x31, 0x01])); // magic
  header.i32(2); // version 2, single-part scanline
  header.attr("channels", "chlist", (w) => {
    for (const name of ["B", "G", "R"]) {
      // Alphabetical order is required.
      w.str(name);
      w.i32(1); // HALF
      w.push(Buffer.from([0, 0, 0, 0])); // pLinear + reserved
      w.i32(1, 1); // x / y sampling
    }
    w.u8(0);
  });
  header.attr("chromaticities", "chromaticities", (w) => w.f32(...REC709_CHROMATICITIES));
  header.attr("compression", "compression", (w) => w.u8(3)); // ZIP_COMPRESSION
  header.attr("dataWindow", "box2i", (w) => w.i32(0, 0, width - 1, height - 1));
  header.attr("displayWindow", "box2i", (w) => w.i32(0, 0, width - 1, height - 1));
  header.attr("lineOrder", "lineOrder", (w) => w.u8(0)); // INCREASING_Y
  header.attr("pixelAspectRatio", "float", (w) => w.f32(1));
  header.attr("screenWindowCenter", "v2f", (w) => w.f32(0, 0));
  header.attr("screenWindowWidth", "float", (w) => w.f32(1));
  header.u8(0); // end of header

  const chunkCount = Math.ceil(height / ZIP_LINES);
  const headerBytes = header.concat();
  const chunks: Buffer[] = [];
  const offsets = Buffer.alloc(chunkCount * 8);
  let offset = headerBytes.length + offsets.length;
  const channelOrder = [2, 1, 0]; // B, G, R from interleaved RGB
  for (let c = 0; c < chunkCount; c++) {
    const y0 = c * ZIP_LINES;
    const lines = Math.min(ZIP_LINES, height - y0);
    const raw = Buffer.alloc(lines * width * 3 * 2);
    let o = 0;
    for (let y = y0; y < y0 + lines; y++) {
      for (const ch of channelOrder) {
        for (let x = 0, i = (y * width) * 3 + ch; x < width; x++, i += 3) {
          raw.writeUInt16LE(toHalf(rgb[i]!), o);
          o += 2;
        }
      }
    }
    // OpenEXR's ZIP filter: split even / odd bytes, then delta-encode, then zlib.
    const tmp = Buffer.alloc(raw.length);
    const half = (raw.length + 1) >> 1;
    for (let i = 0, a = 0, b = half; i < raw.length; i += 2) {
      tmp[a++] = raw[i]!;
      if (i + 1 < raw.length) tmp[b++] = raw[i + 1]!;
    }
    let prev = tmp[0]!;
    for (let i = 1; i < tmp.length; i++) {
      const cur = tmp[i]!;
      tmp[i] = (cur - prev + 128 + 256) & 0xff;
      prev = cur;
    }
    const packed = deflateSync(tmp, { level: 4 });
    const data = packed.length < raw.length ? packed : raw; // readers treat an uncompressed-size chunk as raw
    const chunk = Buffer.alloc(8 + data.length);
    chunk.writeInt32LE(y0, 0);
    chunk.writeInt32LE(data.length, 4);
    data.copy(chunk, 8);
    offsets.writeBigUInt64LE(BigInt(offset), c * 8);
    offset += chunk.length;
    chunks.push(chunk);
  }
  return Buffer.concat([headerBytes, offsets, ...chunks]);
}
