// What a camera pose has in view.
import type { UserCameraPose } from "../capture-path-with-usercamera-pose";
import type { Vec3 } from "../extract-frames-to-colmap";
import { unityForward } from "../world-scan/src/geometry";

/**
 * Half the photo's width and height at a distance of 1. Less than the actual 0.778 and 0.4375, so
 * what has to be in it isn't cut off at its edge.
 */
export const HALF_VIEW_WIDTH = 0.7;
export const HALF_VIEW_HEIGHT = 0.38;

export function inView(pose: UserCameraPose, p: Vec3): boolean {
  const forward = unityForward(pose[3], pose[4]);
  const right = unityForward(0, pose[4] + 90);
  const up = unityForward(pose[3] - 90, pose[4]);
  const d = { x: p.x - pose[0], y: p.y - pose[1], z: p.z - pose[2] };
  const along = d.x * forward.x + d.y * forward.y + d.z * forward.z;
  return along > 0 && Math.abs(d.x * right.x + d.z * right.z) < HALF_VIEW_WIDTH * along && Math.abs(d.x * up.x + d.y * up.y + d.z * up.z) < HALF_VIEW_HEIGHT * along;
}
