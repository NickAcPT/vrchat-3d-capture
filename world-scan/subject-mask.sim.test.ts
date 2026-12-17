// A person (a box) stands on a floor in front of a wall for the first shots, then leaves.
import { expect, test } from "bun:test";
import type { Quat, Vec3 } from "./src/geometry.ts";
import { rotate } from "./src/geometry.ts";
import { addShot, combineMask, ignoredPixels, SubjectVolume, type SubjectZone } from "./src/subject-mask.ts";

const W = 320, H = 180;
const K = { fx: 160, fy: 160, cx: W / 2, cy: H / 2 };
const PERSON = { min: { x: -0.3, y: 0, z: -0.3 }, max: { x: 0.3, y: 1.7, z: 0.3 } };
const yaw = (deg: number): Quat => ({ x: 0, y: Math.sin((deg * Math.PI) / 360), z: 0, w: Math.cos((deg * Math.PI) / 360) });

/** Depth of the floor (y 0), a wall at z 4 and, when there, the person; and which pixels are the person. */
function shoot(photoPos: Vec3, photoRot: Quat, withPerson: boolean) {
  const depth = new Float32Array(W * H).fill(Infinity);
  const person = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const d = rotate(photoRot, { x: (x + 0.5 - K.cx) / K.fx, y: -(y + 0.5 - K.cy) / K.fy, z: 1 });
      let t = Infinity;
      if (d.y < 0) t = -photoPos.y / d.y;
      if (d.z > 0) t = Math.min(t, (4 - photoPos.z) / d.z);
      let near = 0, far = Infinity;
      for (const a of ["x", "y", "z"] as const) {
        const t0 = (PERSON.min[a] - photoPos[a]) / d[a], t1 = (PERSON.max[a] - photoPos[a]) / d[a];
        near = Math.max(near, Math.min(t0, t1));
        far = Math.min(far, Math.max(t0, t1));
      }
      const i = y * W + x;
      if (near < far && near < t) { person[i] = 1; if (withPerson) t = near; }
      depth[i] = t;
    }
  }
  return { frame: { width: W, height: H, depth }, view: { photoPos, photoRot, k: K }, person };
}
const around = (deg: number, r: number, y = 1.2) => {
  const a = (deg * Math.PI) / 180;
  return [{ x: -Math.sin(a) * r, y, z: -Math.cos(a) * r }, yaw(deg)] as const;
};

for (const turn of [0, 30]) {
  test(`later shots ignore the person and little else (box turned ${turn} degrees)`, () => {
    const zone: SubjectZone = { id: 1, mode: "exclude", center: { x: 0, y: 1, z: 0 }, size: { x: 2, y: 2.2, z: 2 }, rotation: { x: 0, y: turn, z: 0 }, subjectUntil: 24 };
    const volume = new SubjectVolume(zone);
    for (let i = 0; i < 24; i++) { const s = shoot(...around(i * 15, 2), true); volume.add(s.frame, s.view, i + 1); }
    for (let i = 0; i < 12; i++) { const s = shoot(...around(i * 30 + 7, 2.5), false); volume.add(s.frame, s.view, 25 + i); }
    for (const deg of [0, 50, 100, 170, 260]) {
      const s = shoot(...around(deg, 2.2, 1.4), false);
      const out = new Uint8Array(W * H);
      const marked = volume.mark(s.frame, s.view, out);
      const total = s.person.reduce((a, b) => a + b, 0);
      const missed = s.person.reduce((a, b, i) => a + (b && !out[i] ? 1 : 0), 0);
      expect(missed / total).toBeLessThan(0.02);
      expect(marked / total).toBeLessThan(1.6);
    }
    // Looking away from them, or with a wall in between: nothing.
    const away = shoot({ x: 0, y: 1.2, z: -2 }, yaw(180), false);
    expect(volume.mark(away.frame, away.view, new Uint8Array(W * H))).toBe(0);
    const blocked = shoot(...around(0, 2.5), false);
    blocked.frame.depth.fill(0.5);
    expect(volume.mark(blocked.frame, blocked.view, new Uint8Array(W * H))).toBe(0);
  });
}

test("levels: ignored 0, sky 128, the rest 255", () => {
  expect([...combineMask(Uint8Array.of(0, 0, 255, 255), Uint8Array.of(0, 1, 0, 1))]).toEqual([128, 0, 255, 0]);
  expect([...combineMask(null, Uint8Array.of(0, 1))]).toEqual([255, 0]);
});

test("someone who moved is ignored in the shots they are in, and nowhere else", () => {
  const zone = { id: 1, mode: "exclude" as const, center: { x: 0, y: 1, z: 0 }, size: { x: 2, y: 2.2, z: 2 }, subjectUntil: 12 };
  const moved = new SubjectVolume({ ...zone, subjectMoved: true });
  const stayed = new SubjectVolume({ ...zone, size: { x: 3, y: 2.2, z: 3 } });
  const volumes = [moved, stayed];
  // In the first 8 of the 12 shots only, then gone; 12 more of the world without them.
  const shots = Array.from({ length: 24 }, (_, i) => ({ ...shoot(...around(i * 30 + (i > 11 ? 7 : 0), 2.5), i < 8), id: i + 1, there: i < 8 }));
  for (const s of shots) addShot(volumes, s.frame, s.view, s.id);
  expect(stayed.count()).toBe(0); // they are not protected by the other box
  for (const s of shots) {
    const { ignored, count } = ignoredPixels(volumes, s.frame, s.view, s.id);
    if (!s.there) { expect(count).toBe(0); continue; }
    const total = s.person.reduce((a, b) => a + b, 0);
    expect(s.person.reduce((a, b, i) => a + (b && !ignored[i] ? 1 : 0), 0) / total).toBeLessThan(0.02);
    expect(count / total).toBeLessThan(1.5);
  }
});
