import { expect, test } from "bun:test";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { UserCameraPose } from "../capture-path-with-usercamera-pose.ts";
import { CaptureDebug } from "../capture-rig/debug.ts";
import { ringDistance, subjectPoses } from "../capture-rig/orbit.ts";
import { findSubject, type Look, type ProbePoint } from "../capture-rig/subject.ts";
import { Walls } from "../capture-rig/walls.ts";

type Person = { name: string; x: number; z: number };
// As in rig-20261223-014725: only the deer is close enough to both sides to link them.
const dragon = { name: "dragon", x: 0, z: 0 };
const deer = { name: "deer", x: 1.1, z: 0 };
const maroon = { name: "maroon", x: 2.2, z: 0 };
const stranger = { name: "stranger", x: 0, z: 3 };
const RADIUS = 0.25;
const HEIGHT = 1.8;

/** Actual half width and height of a photo at a distance of 1. */
const [HALF_WIDTH, HALF_HEIGHT] = [0.778, 0.4375];

/** The surfaces of `people` in a photo from `pose`; nobody hides anybody. */
function photo(people: readonly Person[], [x, y, z, pitch, yaw]: UserCameraPose): ProbePoint[] {
  const [p, w] = [(pitch * Math.PI) / 180, (yaw * Math.PI) / 180];
  const forward = [Math.sin(w) * Math.cos(p), -Math.sin(p), Math.cos(w) * Math.cos(p)];
  const right = [Math.cos(w), 0, -Math.sin(w)];
  const up = [Math.sin(w) * Math.sin(p), Math.cos(p), Math.cos(w) * Math.sin(p)];
  const out: ProbePoint[] = [];
  for (const person of people) {
    for (let a = 0; a < 360; a += 5) {
      for (const r of [RADIUS, RADIUS / 2]) {
        for (let h = 0; h <= HEIGHT; h += 0.05) {
          const q = { x: person.x + r * Math.cos(a), y: h, z: person.z + r * Math.sin(a) };
          const d = [q.x - x, q.y - y, q.z - z];
          const dot = (v: number[]) => v[0]! * d[0]! + v[1]! * d[1]! + v[2]! * d[2]!;
          const [u, v] = [dot(right) / dot(forward), dot(up) / dot(forward)];
          if (dot(forward) > 0 && Math.abs(u) < HALF_WIDTH && Math.abs(v) < HALF_HEIGHT) out.push({ ...q, offAxis: Math.hypot(u, v) });
        }
      }
    }
  }
  return out;
}

const camera: UserCameraPose = [0, 1, -4.5, 0, 0, 0];

/** `missing`: who is not drawn in the nth photo. */
function run(people: readonly Person[], missing: (n: number, kind: string) => readonly Person[], log: string[] = [], from = camera, player: { x: number; y: number; z: number } | null = null) {
  const poses: UserCameraPose[] = [];
  const look: Look = async (kind, pose) => {
    const left = missing(poses.push(pose) - 1, kind);
    return photo(people.filter((p) => !left.includes(p)), pose);
  };
  return findSubject(look, from, undefined, player, (line) => log.push(line)).then((result) => ({ ...result, poses }));
}

const expectEveryone = (s: { x: number; halfWidth: number } | null) => {
  expect(s!.x).toBeCloseTo(1.1, 1);
  expect(s!.halfWidth).toBeCloseTo(1.35, 1);
};

test("everyone is found when nobody is missing", async () => {
  const log: string[] = [];
  const { subject, poses } = await run([dragon, deer, maroon], () => [], log);
  expectEveryone(subject);
  expect(poses.length).toBeLessThanOrEqual(6);
  expect(log).toEqual([]);
});

test("someone left out of any photo, or of the first three, is still found", async () => {
  for (let n = 0; n < 6; n++) expectEveryone((await run([dragon, deer, maroon], (i) => (i === n ? [deer] : []))).subject);
  const log: string[] = [];
  expectEveryone((await run([dragon, deer, maroon], (i) => (i < 3 ? [deer] : []), log)).subject);
  expect(log.some((line) => line.includes("was missing people"))).toBe(true);
});

test("photos keep going until a group wider than the first photo fits", async () => {
  const row = Array.from({ length: 9 }, (_, i) => ({ name: `${i}`, x: i * 1.2, z: 0 }));
  const { subject } = await run(row, (_, kind) => (kind === "camera" ? row.slice(1) : []));
  expect(subject!.x).toBeCloseTo(4.8, 1);
  expect(subject!.halfWidth).toBeCloseTo(5.05, 1);
});

test("the player is in view of the photos from above", async () => {
  const player = { x: -5, y: 0, z: 2 };
  const { poses } = await run([dragon], () => [], [], camera, player);
  const above = poses.filter((p) => p[3] > 0);
  expect(above.length).toBeGreaterThanOrEqual(3);
  for (const pose of above) expect(photo([{ name: "player", ...player }], pose).length).toBeGreaterThan(0);
});

test("no measuring photo is from inside someone", async () => {
  // The stranger stands where the first photo from the side would be taken.
  const side = { name: "side", x: 0, z: -6.25 };
  const { poses } = await run([dragon, side], () => [], [], [0, 1, -10, 0, 0, 0]);
  for (const [x, , z, pitch] of poses.slice(1)) if (pitch === 0) expect(Math.hypot(x - side.x, z - side.z)).toBeGreaterThan(0.5);
});

test("cameras stay out of bystanders, even when the photos of the walls lack them", async () => {
  const { subject } = await run([dragon, stranger], () => []);
  expect(subject!.halfWidth).toBeLessThan(0.4);
  expect(subject!.bystanders!.size).toBeGreaterThan(0);
  const walls = new Walls(subject!, 5, 4);
  // All of it seen to be empty.
  const sky = [];
  for (let x = -6; x <= 6; x += 0.05) for (let y = 0.05; y < 4; y += 0.1) sky.push({ x, y, z: 6 });
  walls.add({ from: { x: 0, y: 1.5, z: -5.4 }, surfaces: [], sky });
  const at = { x: stranger.x, y: 1.5, z: stranger.z };
  expect(walls.fits({ ...at, z: at.z - 1 })).toBe(true);
  expect(walls.fits(at)).toBe(false);
  expect(walls.fits({ ...at, z: at.z - RADIUS - 0.2 })).toBe(false);
});

test("next to a wide group the rings still keep their distance", async () => {
  const { subject } = await run([dragon, deer, maroon], () => []);
  const next = { x: 1.1, z: -1.2 }; // 1.2 m from the middle, which is less than the group's half width
  const distance = ringDistance(subject!, next);
  expect(distance).toBeGreaterThan(subject!.halfWidth + 0.8);
  for (const [x, , z] of subjectPoses(subject!, distance)) {
    for (const p of [dragon, deer, maroon]) expect(Math.hypot(x - p.x, z - p.z)).toBeGreaterThan(RADIUS + 0.3);
  }
  expect(ringDistance({ ...subject!, people: undefined }, next)).toBeCloseTo(1.2, 1);
});

test("debug information is saved with its photos and log", async () => {
  const dir = mkdtempSync(join(tmpdir(), "rig-debug-"));
  try {
    const debug = new CaptureDebug();
    const log = debug.logTo(() => {});
    const image = { data: Buffer.alloc(64 * 36 * 3, 90), width: 64, height: 36 };
    debug.photo("above", camera, image);
    debug.photo("photo", camera, image, "its HUD is missing");
    debug.data.subject = { x: 1 };
    log("hello");
    await debug.save(dir, (line) => { throw new Error(line); });
    expect(readdirSync(dir).sort()).toEqual(["01-above.png", "02-photo-rejected.png", "capture.json"]);
    const saved = JSON.parse(readFileSync(join(dir, "capture.json"), "utf8"));
    expect(saved.subject).toEqual({ x: 1 });
    expect(saved.log[0].message).toBe("hello");
    expect(saved.photos[1].problem).toBe("its HUD is missing");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
