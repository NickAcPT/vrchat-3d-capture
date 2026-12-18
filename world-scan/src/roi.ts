// Writes the "only explore here" boxes as a Spirula Studio region of interest:
// <dataset>/roi/world-scan.json, a region JSON in the COLMAP output's frame,
// with the "editor" list that lets Spirula's region editor open it again
// (docs/notes/roi-editor.md in spirula-studio).
//
// Training uses the first file in roi/ by name unless told otherwise, so this
// name also keeps a region drawn in Spirula ("region.json") ahead of it.
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { eulerMatrix, type Zone } from "./explore.ts";
import type { Vec3 } from "./geometry.ts";

export const ROI_FILE = "roi/world-scan.json";
/** Top-level key that marks the file as ours. Spirula drops it when it saves, so an edited file is left alone. */
const MARKER = "generatedBy";

type Box = { type: "box"; center: number[]; half: number[]; rotation: number[] };

/** A zone as a box in the COLMAP frame (Unity shifted by `offset`, then Y negated). */
function zoneBox(z: Zone, offset: Vec3): Box {
  const m = eulerMatrix(z.rotation);
  // Rows are the box's axes: the columns of its Unity rotation with Y negated. That mirrors
  // them, so its own Y axis is turned round to keep a rotation (the box is symmetric).
  const axis = (i: number, sign: number) => [sign * m[i]!, -sign * m[3 + i]!, sign * m[6 + i]!];
  return {
    type: "box",
    center: [z.center.x - offset.x, -(z.center.y - offset.y), z.center.z - offset.z],
    half: [Math.abs(z.size.x) / 2, Math.abs(z.size.y) / 2, Math.abs(z.size.z) / 2],
    rotation: [...axis(0, 1), ...axis(1, -1), ...axis(2, 1)].map((v) => v + 0), // + 0 turns -0 into 0
  };
}

/**
 * The union of the include zones, or null without any. Keep-out zones are not cut
 * from it: they only say where the camera can't go, and what is in them was still shot.
 */
export function zonesToRoi(zones: readonly Zone[], offset: Vec3): Record<string, unknown> | null {
  const include = zones.filter((z) => z.mode === "include");
  if (include.length === 0) return null;
  const boxes = include.map((z) => zoneBox(z, offset));
  return {
    ...(boxes.length === 1 ? boxes[0]! : { type: "union", children: boxes }),
    [MARKER]: "world-scan",
    editor: {
      version: 1,
      shapes: boxes.map((b, i) => ({
        name: `Explore here ${include[i]!.id}`,
        kind: "box",
        op: "add",
        enabled: true,
        origin: b.center,
        rotation: b.rotation,
        lo: b.half.map((h) => -h),
        hi: b.half,
      })),
    },
  };
}

/** "kept": the file there was not written by world-scan (edited in Spirula), so it was not touched. */
export type RoiResult = "written" | "removed" | "kept" | "none";

/** Writes ROI_FILE under `root`, or removes it when there are no include zones (any more). */
export function writeRoi(root: string, zones: readonly Zone[], offset: Vec3): RoiResult {
  const file = join(root, ROI_FILE);
  const roi = zonesToRoi(zones, offset);
  const exists = existsSync(file);
  if (exists && !isOurs(file)) return roi ? "kept" : "none";
  if (!roi) {
    if (exists) rmSync(file);
    return exists ? "removed" : "none";
  }
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(`${file}.tmp`, `${JSON.stringify(roi, null, 2)}\n`);
  renameSync(`${file}.tmp`, file);
  return "written";
}

function isOurs(file: string): boolean {
  try {
    return (JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown>)[MARKER] === "world-scan";
  } catch {
    return false;
  }
}
