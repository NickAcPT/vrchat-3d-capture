import type { UserCameraPose } from "./api.ts";
import type { Intrinsics } from "./pointcloud.ts";

export type PanoramaSettings = {
  /** Fraction of each photo that overlaps its neighbours (0..0.8). */
  overlap: number;
  /** Include straight up and straight down. */
  poles: boolean;
  /** Each shot is taken this far (metres) along its own viewing direction from the station, for parallax. 0 = all from one point. */
  parallaxOffset: number;
  /** Height offsets (metres) from the station; a full sphere is shot at each. The first is shot first. */
  heights: number[];
};

export const DEFAULT_PANORAMA_SETTINGS: PanoramaSettings = { overlap: 0.3, poles: true, parallaxOffset: 0.3, heights: [0, -0.5, 0.5] };

const RAD = 180 / Math.PI;
const UP_POLE_PITCH = 89;

/**
 * Orientations covering the full sphere from one point: rings of yaw at
 * several pitches, spaced from the camera's field of view, plus the poles.
 * Pitch follows Unity (X rotation, + = looking down).
 */
export function panoramaOrientations(
  k: Intrinsics,
  width: number,
  height: number,
  settings: PanoramaSettings,
): Array<{ pitch: number; yaw: number }> {
  const hfov = 2 * Math.atan(width / 2 / k.fx) * RAD;
  const vfov = 2 * Math.atan(height / 2 / k.fy) * RAD;
  const overlap = Math.min(0.8, Math.max(0, settings.overlap));
  const pitchStep = vfov * (1 - overlap);
  // Rings up to where the pole shots take over.
  const poleReach = settings.poles ? 90 - vfov / 2 + pitchStep * 0.25 : 90;
  const ringCount = Math.max(0, Math.ceil(poleReach / pitchStep - 0.5));
  const pitches = [0];
  for (let i = 1; i <= ringCount; i++) {
    const p = Math.min(90 - (settings.poles ? vfov / 2 - pitchStep * 0.25 : 0), i * pitchStep);
    pitches.push(p, -p);
  }
  const out: Array<{ pitch: number; yaw: number }> = [];
  pitches.forEach((pitch, ringIndex) => {
    // A ring's widest circle is at the edge nearest the horizon.
    const nearHorizon = Math.max(0, Math.abs(pitch) - vfov / 2);
    const count = Math.max(3, Math.ceil((360 * Math.cos(nearHorizon / RAD)) / (hfov * (1 - overlap))));
    const offset = ringIndex % 4 >= 1 && ringIndex % 4 <= 2 ? 180 / count : 0; // stagger alternate rings
    for (let i = 0; i < count; i++) out.push({ pitch, yaw: offset + (i * 360) / count });
  });
  if (settings.poles) {
    // Straight up is 1° short of vertical: exactly -90 was never taken (the frame
    // came back from the camera's old pose), while straight down at 90 works.
    out.push({ pitch: 90, yaw: 0 }, { pitch: -UP_POLE_PITCH, yaw: 0 });
  }
  return out;
}

export function poseAt(position: readonly [number, number, number], pitch: number, yaw: number): UserCameraPose {
  return [position[0], position[1], position[2], pitch, ((yaw % 360) + 360) % 360, 0];
}
