import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";

type Vec3 = { x: number; y: number; z: number };
type Station = { id: number; kind: "360" | "single" | "explore"; position: Vec3; captures: number; views?: boolean };
type Settings = Record<string, Record<string, unknown> | boolean>;
type Shot = { id: number; station: number; pitch: number; yaw: number; image: string; photoPos: Vec3 };
/** `rotation`: Euler degrees, as Unity's Transform.eulerAngles. */
type Zone = { id: number; mode: "include" | "exclude"; center: Vec3; size: Vec3; rotation?: Vec3; subjectUntil?: number; subjectMoved?: boolean };
type Summary = {
  name: string;
  slug: string;
  root: string;
  settings: Settings;
  zones: Zone[];
  /** Unity-world Y picked as the floor (the COLMAP output's Y 0), or null. */
  floor: number | null;
  stations: Station[];
  captures: Shot[];
  points: number;
  /** Unity-world point the COLMAP export puts at (0, 0, 0); the viewer shows everything relative to it. */
  origin: Vec3;
  exported: { points: number; voxelSize: number } | null;
  space: { occupied: number; free: number; cellSize: number };
};
type Job = { kind: string; slug: string; startedAt: number; progress: { done: number; total: number }; message: string } | null;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

// --- 3D viewer ----------------------------------------------------------------
// Unity is left-handed; three.js is right-handed. Show Unity (x, y, z) as (x, y, -z).
const toThree = (p: Vec3) => new THREE.Vector3(p.x, p.y, -p.z);
const fromThree = (v: THREE.Vector3): Vec3 => ({ x: v.x, y: v.y, z: -v.z });

const viewer = $("viewer");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
viewer.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111316);
const camera = new THREE.PerspectiveCamera(60, 1, 0.05, 2000);
camera.position.set(4, 4, 4);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const grid = new THREE.GridHelper(40, 40, 0x2a2f37, 0x1d2127);
scene.add(grid);
const axes = new THREE.AxesHelper(0.5);
// Drawn over everything: at y 0 its X / Z lines lie exactly on the grid's and would z-fight.
(axes.material as THREE.Material).depthTest = false;
axes.renderOrder = 1;
scene.add(axes);

// Everything placed in Unity-world coordinates lives in `world`, which is moved
// so the project's origin (the COLMAP export's (0, 0, 0)) sits at the scene's.
// Children keep Unity positions, so zones and stations still edit / save as before.
const world = new THREE.Group();
scene.add(world);
let originMode = "";
/** Unity-world Y picked as the floor, or null. */
let pickedFloor: number | null = null;
/** Unity-world Y the grid sits at when no floor is at Y 0 (the cloud's bottom, set when framing). */
let gridAnchor = 0;

/** The grid marks the floor: a picked one, Y 0 with the first-shot origin (its floor), else the cloud's bottom. */
function placeGrid(): void {
  grid.position.y = pickedFloor !== null ? pickedFloor + world.position.y : originMode === "firstShot" ? 0 : gridAnchor + world.position.y;
}

function applyOrigin(summary: Summary | null): void {
  const o = summary?.origin ?? { x: 0, y: 0, z: 0 };
  const next = toThree(o).negate();
  const shift = next.clone().sub(world.position);
  const gridBefore = grid.position.y;
  world.position.copy(next);
  originMode = String((summary?.settings.output as Record<string, unknown> | undefined)?.origin ?? "");
  pickedFloor = summary?.floor ?? null;
  placeGrid();
  // Move the view with the content sideways and with the floor grid up and down,
  // so a new origin or floor height doesn't take the grid out of view.
  const move = new THREE.Vector3(shift.x, grid.position.y - gridBefore, shift.z);
  camera.position.add(move);
  controls.target.add(move);
}

const cloudMaterial = new THREE.PointsMaterial({ size: 0.02, vertexColors: true, sizeAttenuation: true });
/** "See inside": leave out surfaces that face away from the view, so a ceiling or near wall doesn't cover the room. */
const seeInside = { value: localStorage.getItem("world-scan:see-inside") !== "off" };
/** How far past edge-on (cosine) a surface has to face away before it is left out. Also used by pickCloudPoint. */
const AWAY_COS = 0.05;
cloudMaterial.onBeforeCompile = (shader) => {
  shader.uniforms.seeInside = seeInside;
  shader.vertexShader = `uniform bool seeInside;\n${shader.vertexShader}`.replace(
    "#include <project_vertex>",
    `#include <project_vertex>
    // Outside the clip volume, so it isn't drawn. A point without a normal always is.
    if (seeInside && dot(normalMatrix * normal, normalize(mvPosition.xyz)) > ${AWAY_COS}) gl_Position = vec4(0.0, 0.0, 2.0, 1.0);`,
  );
};
/** The project's points, or null while it has none. */
let cloud: THREE.Points | null = null;
const stationGroup = new THREE.Group();
world.add(stationGroup);
const stationColours: Record<Station["kind"], number> = { "360": 0x5aa9ff, single: 0xf2c14e, explore: 0xc77dff };

// The VRChat camera: a view frustum drawn over everything at a constant size on screen,
// a line down to the floor grid, and an HTML tag that follows it (or
// sits at the viewer's edge pointing at it when it's out of view).
const LIVE_COLOUR = 0x6fdc8c;
/** On-screen size of the camera marker, as a fraction of its distance from the view. */
const LIVE_SCALE = 0.05;
/** Placed and turned like the VRChat camera (looking down its -Z). */
const liveCamera = new THREE.Group();
/** liveCamera's shapes, scaled each frame to keep their size on screen. */
const liveMarker = new THREE.Group();
/** From the camera straight down to the grid. */
const liveDrop = new THREE.Line(
  new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 0], 3)),
  new THREE.LineBasicMaterial({ color: LIVE_COLOUR, opacity: 0.35 }),
);
/** Where the drop line meets the grid. */
const liveFoot = new THREE.Mesh(new THREE.CircleGeometry(1, 24), new THREE.MeshBasicMaterial({ color: LIVE_COLOUR, opacity: 0.35 }));
{
  // A 16:9 frustum, apex at the lens.
  const hw = 0.8, hh = 0.45, d = 1.2;
  const corners: Array<[number, number]> = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
  const edges: number[] = [];
  const sides: number[] = [];
  corners.forEach(([x, y], i) => {
    const [nx, ny] = corners[(i + 1) % 4]!;
    edges.push(0, 0, 0, x, y, -d, x, y, -d, nx, ny, -d);
    sides.push(0, 0, 0, x, y, -d, nx, ny, -d);
  });
  // A triangle over the top edge, so which way is up reads at a glance.
  edges.push(-0.25, hh + 0.08, -d, 0, hh + 0.35, -d, 0, hh + 0.35, -d, 0.25, hh + 0.08, -d, 0.25, hh + 0.08, -d, -0.25, hh + 0.08, -d);
  const geometry = (v: number[]) => new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  liveMarker.add(
    new THREE.Mesh(geometry(sides), new THREE.MeshBasicMaterial({ color: LIVE_COLOUR, opacity: 0.12, side: THREE.DoubleSide })),
    new THREE.LineSegments(geometry(edges), new THREE.LineBasicMaterial({ color: LIVE_COLOUR })),
    new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 12), new THREE.MeshBasicMaterial({ color: LIVE_COLOUR })),
  );
  liveCamera.add(liveMarker);
  liveFoot.rotation.x = -Math.PI / 2;
  // Over the cloud and everything else, so the camera is never lost inside it.
  for (const o of [...liveMarker.children, liveDrop, liveFoot] as Array<THREE.Mesh | THREE.Line>) {
    const m = o.material as THREE.Material;
    m.depthTest = false;
    m.depthWrite = false;
    m.transparent = true;
    o.renderOrder = 10;
  }
  for (const o of [liveCamera, liveDrop, liveFoot]) {
    o.visible = false;
    world.add(o);
  }
}
const cameraTag = $("camera-tag");
const cameraTagArrow = cameraTag.querySelector<HTMLElement>(".arrow")!;
const cameraTagText = cameraTag.querySelector<HTMLElement>(".text")!;

function showLiveCamera(visible: boolean): void {
  for (const o of [liveCamera, liveDrop, liveFoot]) o.visible = visible;
  cameraTag.classList.toggle("hidden", !visible);
  $<HTMLButtonElement>("camera-find").disabled = !visible;
}

/** Keeps the marker's size on screen and places the tag. */
function updateLiveCamera(): void {
  if (!liveCamera.visible) return;
  const at = liveCamera.getWorldPosition(new THREE.Vector3());
  const distance = at.distanceTo(camera.position);
  const size = Math.max(0.05, distance * LIVE_SCALE);
  liveMarker.scale.setScalar(size);

  // The grid is in scene space; the drop line lives in `world`.
  const floorY = grid.position.y - world.position.y;
  const p = liveCamera.position;
  const drop = liveDrop.geometry.getAttribute("position") as THREE.BufferAttribute;
  drop.setXYZ(0, p.x, p.y, p.z);
  drop.setXYZ(1, p.x, floorY, p.z);
  drop.needsUpdate = true;
  liveDrop.geometry.computeBoundingSphere();
  liveFoot.position.set(p.x, floorY, p.z);
  liveFoot.scale.setScalar(size * 0.15);

  // The tag: over the marker when it's in view, else on the edge, pointing at it.
  const w = viewer.clientWidth;
  const h = viewer.clientHeight;
  const ndc = at.clone().project(camera);
  const behind = ndc.z > 1;
  const margin = 28;
  let x = ((ndc.x + 1) / 2) * w;
  let y = ((1 - ndc.y) / 2) * h;
  const inView = !behind && x >= margin && x <= w - margin && y >= margin && y <= h - margin;
  cameraTag.classList.toggle("edge", !inView);
  // In view, the frustum says where it is; out of view, say how far as well.
  const name = apiOnline === false ? "Camera (last seen)" : "Camera";
  cameraTagText.textContent = inView ? name : `${name} · ${distance < 10 ? distance.toFixed(1) : distance.toFixed(0)} m`;
  if (inView) {
    y -= 14; // just above the marker
  } else {
    // Behind the view, the projection is mirrored through the centre.
    let dx = x - w / 2;
    let dy = y - h / 2;
    if (behind) [dx, dy] = [-dx, -dy];
    if (dx === 0 && dy === 0) dy = 1;
    const k = Math.min((w / 2 - margin * 2.5) / Math.abs(dx || 1e-9), (h / 2 - margin) / Math.abs(dy || 1e-9));
    x = w / 2 + dx * k;
    y = h / 2 + dy * k;
    cameraTagArrow.style.transform = `rotate(${Math.atan2(dy, dx)}rad)`;
  }
  // The arrow goes on the side of the label that faces the camera.
  cameraTag.style.flexDirection = !inView && x > w / 2 ? "row-reverse" : "row";
  cameraTag.style.left = `${x}px`;
  cameraTag.style.top = `${y}px`;
}

/** Pans the view so it orbits the VRChat camera. */
function focusLiveCamera(): void {
  if (!liveCamera.visible) return;
  glideBy(liveCamera.getWorldPosition(new THREE.Vector3()).sub(controls.target), 450);
}

function resize(): void {
  const { clientWidth: w, clientHeight: h } = viewer;
  renderer.setSize(w, h);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();
/**
 * A smooth pan of the view (camera and orbit target moved together by `shift`
 * over `duration` ms, eased in and out). Grabbing the view cancels it where it is.
 */
let glide: { start: number; duration: number; shift: THREE.Vector3; done: number } | null = null;
function glideBy(shift: THREE.Vector3, duration = 200): void {
  glide = { start: performance.now(), duration, shift, done: 0 };
  if (framedFirstScan) followFirstScan = false;
}
controls.addEventListener("start", () => {
  glide = null;
  if (framedFirstScan) followFirstScan = false;
});
function stepGlide(now: number): void {
  if (!glide) return;
  const t = Math.min(1, (now - glide.start) / glide.duration);
  const eased = 1 - (1 - t) ** 3; // ease-out cubic: moves at once, settles gently
  const step = glide.shift.clone().multiplyScalar(eased - glide.done);
  camera.position.add(step);
  controls.target.add(step);
  glide.done = eased;
  if (t >= 1) glide = null;
}

renderer.setAnimationLoop((now) => {
  stepGlide(now);
  controls.update();
  scaleHandles();
  updateLiveCamera();
  renderer.render(scene, camera);
});

function frameCloud(): void {
  const box = new THREE.Box3();
  if (cloud) box.expandByObject(cloud);
  for (const child of stationGroup.children) box.expandByObject(child);
  if (box.isEmpty()) return;
  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(centre);
  camera.position.copy(centre).add(new THREE.Vector3(0.6, 0.5, 0.6).multiplyScalar(Math.max(2, size)));
  // Without a floor at y 0 (picked, or the first-shot origin's), the grid sits under everything.
  gridAnchor = box.min.y - world.position.y;
  placeGrid();
}
window.addEventListener("keydown", (e) => {
  const typing = (e.target instanceof HTMLInputElement && e.target.type !== "checkbox") || e.target instanceof HTMLSelectElement;
  // Ctrl+C, Ctrl+F and the like belong to the browser.
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (typing) {
    // Out of the field first, so that the viewer's keys work again.
    if (e.key === "Escape") (e.target as HTMLElement).blur();
    return;
  }
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key; // Caps Lock
  if (key === "f") frameCloud();
  else if (key === "c") focusLiveCamera();
  else if (key === "v") toggleCoverage();
  else if (key === "b") togglePicking("spot");
  else if (key === "i") toggleSeeInside();
  else if (key === "?") toggleHelp();
  else if (key === "w" && selectedZone !== null) setGizmoMode("translate");
  else if (key === "e" && selectedZone !== null) setGizmoMode("rotate");
  else if (key === "r" && selectedZone !== null) setGizmoMode("resize");
  else if (key === "x" && selectedZone !== null) toggleGizmoSpace();
  else if ((key === "Delete" || key === "Backspace") && selectedStation !== null) void deleteSelectedStation();
  else if ((key === "Delete" || key === "Backspace") && selectedZone !== null && !faceDrag && !gizmo.dragging) deleteZone(selectedZone);
  else if (e.key === "Escape") {
    // One step back at a time: a face drag, then floor picking, then the selection.
    if (faceDrag) endFaceDrag(true);
    else if (picking) setPicking(null);
    else if (!$("viewer-help").classList.contains("hidden")) toggleHelp();
    else {
      selectZone(null);
      selectStation(null);
      selectSpot(null);
    }
  }
});

/** What the loaded cloud's points look like, per point: their colour, and the directions they were seen from. */
let preview: { rgb: Uint8Array; directions: Uint8Array | null } | null = null;
type CoverageSummary = { surfaces: number; byDirections: number[] };
let coverage: CoverageSummary | null = null;
let previewRequest = 0;

/** The project opened empty and the view hasn't been touched since: frame its first scan. */
let followFirstScan = false;
let framedFirstScan = false;

function removeCloud(): void {
  if (!cloud) return;
  cloud.geometry.dispose();
  world.remove(cloud);
  cloud = null;
}

async function loadPreview(slug: string, reframe: boolean): Promise<void> {
  const request = ++previewRequest;
  // Working the coverage out takes the server a moment on a big scan, so not between a job's photos unless it's shown.
  const withCoverage = coverageOn || !job;
  const response = await fetch(`/api/projects/${slug}/preview.bin?max=600000${withCoverage ? "&coverage=1" : ""}`);
  if (!response.ok) throw new Error(`Could not load the point cloud (${response.status})`);
  const buffer = await response.arrayBuffer();
  if (request !== previewRequest || current?.slug !== slug) return; // a newer one is on its way
  const n = new DataView(buffer).getUint32(0, true);
  const positions = new Float32Array(buffer, 4, n * 3).slice();
  for (let i = 2; i < positions.length; i += 3) positions[i] = -positions[i]!;
  const colours = 4 + n * 12;
  preview = {
    rgb: new Uint8Array(buffer, colours, n * 3),
    directions: withCoverage ? new Uint8Array(buffer, colours + n * 3, n) : null,
  };
  const summary = response.headers.get("x-coverage");
  coverage = summary ? (JSON.parse(summary) as CoverageSummary) : null;
  const normals = new Int8Array(buffer, colours + n * (withCoverage ? 4 : 3), n * 3).slice();
  for (let i = 2; i < normals.length; i += 3) normals[i] = -normals[i]!;
  removeCloud();
  if (n) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("normal", new THREE.BufferAttribute(normals, 3, true));
    geometry.setAttribute("color", new THREE.Uint16BufferAttribute(new Uint16Array(n * 3), 3, true));
    cloud = new THREE.Points(geometry, cloudMaterial);
    world.add(cloud);
  } else {
    preview = null;
    followFirstScan = true;
    framedFirstScan = false;
    if (picking) setPicking(null);
  }
  colourCloud();
  if (reframe) {
    frameCloud();
    followFirstScan = !n;
  } else if (n && followFirstScan) {
    // The first photos show where the scan is; the finished job, how big it is.
    if (!framedFirstScan || !job) frameCloud();
    framedFirstScan = true;
    if (!job) followFirstScan = false;
  }
  renderFloorBar();
  renderSpot();
  renderStats();
}

// --- coverage view --------------------------------------------------------------
// Colours each surface by how many directions it was photographed from: red for
// one or none, through yellow, to green at the project's targetViews.

const NOT_COUNTED = 255;
const RAMP: Array<[number, number, number]> = [[232, 60, 72], [250, 204, 64], [52, 199, 123]];
const GREY: [number, number, number] = [89, 96, 107];
let coverageOn = false;
/** 8-bit sRGB to 16-bit linear light, which three.js takes vertex colours as. */
const LINEAR = Uint16Array.from({ length: 256 }, (_, v) => Math.round(new THREE.Color().setRGB(v / 255, 0, 0, THREE.SRGBColorSpace).r * 65535));

const exploreSetting = (key: string, fallback: number) => Number((current?.settings.explore as Record<string, unknown> | undefined)?.[key] ?? fallback);

function levelColour(directions: number, target: number): [number, number, number] {
  if (directions === NOT_COUNTED) return GREY;
  const t = directions >= target ? 1 : Math.max(0, (directions - 1) / Math.max(1, target - 1));
  const [from, to, f] = t < 0.5 ? [RAMP[0]!, RAMP[1]!, t * 2] : [RAMP[1]!, RAMP[2]!, t * 2 - 1];
  return [0, 1, 2].map((c) => Math.round(from[c]! + (to[c]! - from[c]!) * f)) as [number, number, number];
}

function colourCloud(): void {
  if (cloud && preview) {
    const attribute = cloud.geometry.getAttribute("color") as THREE.BufferAttribute;
    const out = attribute.array as Uint16Array;
    const { rgb, directions } = preview;
    if (coverageOn && directions) {
      const target = exploreSetting("targetViews", 5);
      const levels = Array.from({ length: 256 }, (_, n) => levelColour(n, target));
      for (let i = 0; i < directions.length; i++) {
        const at = i * 3;
        // Keep some of the photo's light and dark, so shapes stay readable.
        const light = (rgb[at]! * 0.3 + rgb[at + 1]! * 0.59 + rgb[at + 2]! * 0.11) / 255;
        const shade = 0.5 + 0.5 * Math.sqrt(light);
        const colour = levels[directions[i]!]!;
        for (let c = 0; c < 3; c++) out[at + c] = LINEAR[Math.round(colour[c]! * shade)]!;
      }
    } else for (let i = 0; i < rgb.length; i++) out[i] = LINEAR[rgb[i]!]!;
    attribute.needsUpdate = true;
  }
  renderCoverage();
}

/** Share of the counted surfaces seen from at least `directions` directions, as a percentage. */
function coverageShare(directions: number): string {
  if (!coverage?.surfaces) return "–";
  const seen = coverage.byDirections.reduce((n, count, i) => (i >= directions ? n + count : n), 0);
  return `${Math.round((seen / coverage.surfaces) * 100)}%`;
}

function renderCoverage(): void {
  const button = $<HTMLButtonElement>("coverage-toggle");
  button.disabled = !cloud;
  button.classList.toggle("active", coverageOn);
  button.setAttribute("aria-pressed", String(coverageOn));
  $("coverage-legend").classList.toggle("hidden", !coverageOn || !cloud);
  const target = exploreSetting("targetViews", 5);
  $("coverage-legend").querySelector<HTMLElement>(".ramp")!.style.background = `linear-gradient(90deg, ${RAMP.map((c) => `rgb(${c.join()})`).join()})`;
  $("ramp-good").textContent = `${target}+`;
  $("coverage-share").textContent = !coverage
    ? "Working it out…"
    : coverage.surfaces
      ? `${coverageShare(3)} of surfaces seen from 3+ directions`
      : "No surfaces to count yet";
}

function reloadPreview(): void {
  if (current) loadPreview(current.slug, false).catch((e: unknown) => log((e as Error).message, "error"));
}

function toggleCoverage(): void {
  if (!cloud) return;
  coverageOn = !coverageOn;
  colourCloud();
  if (coverageOn && !preview?.directions) reloadPreview();
}

// --- "Shoot this better" ----------------------------------------------------------

/** The picked spot, in Unity world. */
let spot: Vec3 | null = null;
const spotMarker = new THREE.Group();
{
  const material = (opacity: number, wireframe: boolean) =>
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity, wireframe, depthWrite: false });
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.04, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false }));
  dot.renderOrder = 3;
  // The unit spheres are scaled to spotRadius: the surfaces inside are the ones the shots are planned for.
  spotMarker.add(dot, new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), material(0.08, false)), new THREE.Mesh(new THREE.SphereGeometry(1, 16, 10), material(0.16, true)));
  spotMarker.visible = false;
  world.add(spotMarker);
}

/** Directions the cloud point nearest `p` was seen from, or null when not known. */
function directionsAt(p: Vec3): number | null {
  if (!cloud || !preview?.directions) return null;
  const pos = cloud.geometry.getAttribute("position").array as Float32Array;
  let best = -1;
  let bestD = Infinity;
  for (let i = 0; i < pos.length; i += 3) {
    const d = (pos[i]! - p.x) ** 2 + (pos[i + 1]! - p.y) ** 2 + (pos[i + 2]! + p.z) ** 2;
    if (d < bestD) [best, bestD] = [i / 3, d];
  }
  return best < 0 ? null : preview.directions[best]!;
}

function selectSpot(p: Vec3 | null): void {
  if (p) {
    selectZone(null);
    selectStation(null);
  }
  if (!p && !spot) return;
  spot = p;
  renderSpot();
}

function renderSpot(): void {
  spotMarker.visible = spot !== null;
  $("spot-bar").classList.toggle("hidden", !spot);
  if (!spot) return;
  spotMarker.position.copy(toThree(spot));
  const radius = exploreSetting("spotRadius", 1);
  spotMarker.children.slice(1).forEach((o) => o.scale.setScalar(radius));
  const n = directionsAt(spot);
  const seen =
    n === null ? "" : n === NOT_COUNTED ? " · outside your boxes, or where the camera can't get a view of it" : n === 0 ? " · not seen up close yet" : ` · seen from ${n} direction${n === 1 ? "" : "s"}`;
  $("spot-label").textContent = `Spot (${spot.x.toFixed(2)}, ${spot.y.toFixed(2)}, ${spot.z.toFixed(2)})${seen}`;
  updateButtons();
}

async function shootSpot(): Promise<void> {
  if (!current || !spot) return;
  try {
    await post(`/api/projects/${current.slug}/improve`, { point: spot });
  } catch (error) {
    log((error as Error).message, "error");
  }
}

function toggleSeeInside(): void {
  seeInside.value = !seeInside.value;
  localStorage.setItem("world-scan:see-inside", seeInside.value ? "on" : "off");
  renderSeeInside();
}

function renderSeeInside(): void {
  const button = $("see-inside");
  button.classList.toggle("active", seeInside.value);
  button.setAttribute("aria-pressed", String(seeInside.value));
}

function toggleHelp(): void {
  const hidden = $("viewer-help").classList.toggle("hidden");
  $("help-toggle").setAttribute("aria-expanded", String(!hidden));
}

let selectedStation: number | null = null;
const stationPickGeometry = new THREE.SphereGeometry(0.2, 8, 6);
const stationPickMaterial = new THREE.MeshBasicMaterial({ visible: false });

// Each 360 is shot at several heights; show them so it's visible in the viewer:
// a horizontal ring per height level, a vertical mast through them, and a dot
// at every shot's camera position.
const HEIGHT_RING_RADIUS = 0.18;
const unitRing = new THREE.BufferGeometry().setFromPoints(
  Array.from({ length: 33 }, (_, i) => new THREE.Vector3(Math.cos((i / 32) * Math.PI * 2), 0, Math.sin((i / 32) * Math.PI * 2))),
);
const shotDotMaterial = new THREE.PointsMaterial({ size: 5, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 0.85 });
let shotDots: THREE.Points | null = null;
/** Shots ticked in the list, in the red they are outlined with there. */
const selectedDot = new THREE.Color(0xff6b6b);
let drawnSelection = "";

/**
 * Height level of each of a station's shots, relative to the station. Shots are
 * pushed `parallaxOffset` along their view direction, so that part is taken back
 * out; the offset is estimated from the shots themselves (it may have changed).
 */
function stationHeights(station: Station, shots: Shot[]): { levels: number[]; byShot: Map<number, number> } {
  const deg = Math.PI / 180;
  const offsets: number[] = [];
  for (const s of shots) {
    const cos = Math.cos(s.pitch * deg);
    if (cos > 0.3) offsets.push(Math.hypot(s.photoPos.x - station.position.x, s.photoPos.z - station.position.z) / cos);
  }
  offsets.sort((a, b) => a - b);
  const r = offsets.length ? offsets[Math.floor(offsets.length / 2)]! : 0;
  const byShot = new Map<number, number>();
  const levels: number[] = [];
  for (const s of shots) {
    const h = s.photoPos.y - station.position.y + Math.sin(s.pitch * deg) * r; // forward.y = -sin(pitch)
    const level = levels.find((l) => Math.abs(l - h) < 0.08) ?? h;
    if (!levels.includes(level)) levels.push(level);
    byShot.set(s.id, level);
  }
  return { levels: levels.sort((a, b) => a - b), byShot };
}

function drawStations(stations: Station[]): void {
  for (const child of [...stationGroup.children]) {
    stationGroup.remove(child);
    if (child instanceof THREE.Line && child.geometry !== unitRing) child.geometry.dispose();
  }
  if (shotDots) {
    shotDots.geometry.dispose();
    shotDots = null;
  }
  if (selectedStation !== null && !stations.some((s) => s.id === selectedStation)) selectedStation = null;
  const points: THREE.Vector3[] = [];
  const dotPositions: number[] = [];
  const dotColours: number[] = [];
  const shotsByStation = new Map<number, Shot[]>();
  for (const shot of current?.captures ?? []) shotsByStation.set(shot.station, [...(shotsByStation.get(shot.station) ?? []), shot]);
  for (const s of stations) {
    const shots = shotsByStation.get(s.id) ?? [];
    const { levels } = s.views ? { levels: [] as number[] } : stationHeights(s, shots);
    const colour = new THREE.Color(stationColours[s.kind]);
    const base = toThree(s.position);
    for (const level of levels) {
      const ring = new THREE.LineLoop(unitRing, new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: Math.abs(level) < 0.04 ? 0.9 : 0.6 }));
      ring.scale.setScalar(HEIGHT_RING_RADIUS);
      ring.position.set(base.x, base.y + level, base.z);
      stationGroup.add(ring);
    }
    if (levels.length > 1) {
      const mast = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(base.x, base.y + levels[0]!, base.z),
          new THREE.Vector3(base.x, base.y + levels.at(-1)!, base.z),
        ]),
        new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: 0.6 }),
      );
      stationGroup.add(mast);
    }
    for (const shot of shots) {
      const p = toThree(shot.photoPos);
      dotPositions.push(p.x, p.y, p.z);
      const dot = selectedShots.has(shot.id) ? selectedDot : colour;
      dotColours.push(dot.r, dot.g, dot.b);
    }
  }
  if (dotPositions.length) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(dotPositions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(dotColours, 3));
    shotDots = new THREE.Points(geometry, shotDotMaterial);
    stationGroup.add(shotDots);
  }
  for (const s of stations) {
    const selected = s.id === selectedStation;
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(selected ? 0.12 : 0.08), new THREE.MeshBasicMaterial({ color: stationColours[s.kind] }));
    mesh.position.copy(toThree(s.position));
    stationGroup.add(mesh);
    // A larger invisible sphere so the small markers are easy to click.
    const pick = new THREE.Mesh(stationPickGeometry, stationPickMaterial);
    pick.position.copy(mesh.position);
    pick.userData.stationId = s.id;
    stationGroup.add(pick);
    if (selected) {
      const ring = new THREE.Mesh(new THREE.SphereGeometry(0.2, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
      ring.position.copy(mesh.position);
      stationGroup.add(ring);
    }
    points.push(mesh.position.clone());
  }
  if (points.length > 1) {
    stationGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color: 0x444b55 })));
  }
  renderStationBar();
}

function selectStation(id: number | null): void {
  if (id !== null) {
    selectZone(null);
    selectSpot(null);
  }
  if (id === selectedStation) return;
  selectedStation = id;
  drawStations(current?.stations ?? []);
}

function renderStationBar(): void {
  const station = current?.stations.find((s) => s.id === selectedStation);
  $("station-bar").classList.toggle("hidden", !station);
  if (!station) return;
  const p = station.position;
  const shots = (current?.captures ?? []).filter((s) => s.station === station.id);
  const { levels, byShot } = stationHeights(station, shots);
  const fmt = (v: number) => (Math.abs(v) < 0.005 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`);
  const perLevel = levels.map((l) => `${fmt(l)} m (${shots.filter((s) => byShot.get(s.id) === l).length})`);
  $("station-label").textContent =
    `Station ${station.id} · ${station.kind} · ${station.captures} shot${station.captures === 1 ? "" : "s"} · ` +
    // Planned shots each have their own height.
    (station.views || !levels.length ? "" : `${levels.length} height${levels.length === 1 ? "" : "s"}: ${perLevel.join(", ")} · `) +
    `(${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)})`;
  $<HTMLButtonElement>("station-delete").disabled = job !== null;
}

async function deleteSelectedStation(): Promise<void> {
  const station = current?.stations.find((s) => s.id === selectedStation);
  if (!current || !station) return;
  if (job) return log("Wait for the running job to finish before deleting a station", "warn");
  const shots = `${station.captures} shot${station.captures === 1 ? "" : "s"}`;
  if (!confirm(`Delete station ${station.id} and its ${shots}? Their files are removed from disk; this can't be undone.`)) return;
  try {
    await post(`/api/projects/${current.slug}/stations/${station.id}/delete`);
    selectStation(null);
  } catch (error) {
    log((error as Error).message, "error");
  }
}

const zoneGroup = new THREE.Group();
world.add(zoneGroup);
const zoneColours = { include: 0x6fdc8c, exclude: 0xff6b6b } as const;
const DEG = Math.PI / 180;
const MIN_ZONE_SIZE = 0.05;
/** Size step (m) and turn step (°) while Ctrl is held. */
const SNAP_SIZE = 0.1;
const SNAP_TURN = 15;

/**
 * Unity Euler angles (degrees; applied Z, X, Y) to a three.js Euler. Z is
 * flipped between the two, which flips the X and Y turns and keeps Z's;
 * three's "YXZ" order is the same Ry * Rx * Rz product as Unity's.
 */
const unityEulerToThree = (r: Vec3 | undefined) => new THREE.Euler(-(r?.x ?? 0) * DEG, -(r?.y ?? 0) * DEG, (r?.z ?? 0) * DEG, "YXZ");
/** The inverse of unityEulerToThree, from a quaternion. */
function threeToUnityEuler(q: THREE.Quaternion): Vec3 {
  const e = new THREE.Euler().setFromQuaternion(q, "YXZ");
  return { x: normalizeDegrees(-e.x / DEG), y: normalizeDegrees(-e.y / DEG), z: normalizeDegrees(e.z / DEG) };
}
/** An angle in degrees as (-180, 180], to 0.01°. */
function normalizeDegrees(a: number): number {
  const r = Math.round(((((a % 360) + 540) % 360) - 180) * 100) / 100;
  return r === -180 ? 180 : r + 0;
}

// Zone editing: click a box (or its card) to select it. The arrows move it
// (W), the rings rotate it about each axis (E), and the square handle on each
// face drags just that face (R hides the arrows / rings to leave only those).
// X switches the arrows / rings between the box's own axes and the world's.
// Shift-drag a handle to resize both sides at once; hold Ctrl to snap.
// Saved on release.
const gizmo = new TransformControls(camera, renderer.domElement);
gizmo.setSize(0.9);
scene.add(gizmo.getHelper());
let selectedZone: number | null = null;
type GizmoMode = "translate" | "rotate" | "resize";
let gizmoMode: GizmoMode = "translate";

gizmo.addEventListener("dragging-changed", (event) => {
  controls.enabled = !event.value;
  if (!event.value) void saveZones();
});
gizmo.addEventListener("objectChange", () => {
  const object = gizmo.object;
  const zone = current?.zones.find((z) => z.id === selectedZone);
  if (!object || !zone) return;
  zone.center = fromThree(object.position);
  zone.rotation = threeToUnityEuler(object.quaternion);
  showZoneValues(zone);
});

// Shared unit box, scaled per zone.
const unitBox = new THREE.BoxGeometry(1, 1, 1);
const unitEdges = new THREE.EdgesGeometry(unitBox);
const handleGeometry = new THREE.BoxGeometry(1, 1, 1);
const HANDLE_COLOUR = 0xffffff;
const HANDLE_HOVER = 0xf2c14e;
/** On-screen handle size, as a fraction of the distance to the camera. */
const HANDLE_SCALE = 0.022;
type Face = { axis: "x" | "y" | "z"; sign: 1 | -1 };
const FACES: Face[] = [
  { axis: "x", sign: 1 },
  { axis: "x", sign: -1 },
  { axis: "y", sign: 1 },
  { axis: "y", sign: -1 },
  { axis: "z", sign: 1 },
  { axis: "z", sign: -1 },
];
/** The selected zone's face handles (children of its group). */
let handles: THREE.Mesh[] = [];
let hoveredHandle: THREE.Mesh | null = null;

/** Puts a zone's group (fill, edges, handles) at the zone's centre, turn and size. */
function layoutZone(group: THREE.Group, zone: Zone): void {
  const size = new THREE.Vector3(
    Math.max(0.01, zone.size.x),
    Math.max(0.01, zone.size.y),
    Math.max(0.01, zone.size.z),
  );
  group.position.copy(toThree(zone.center));
  group.rotation.copy(unityEulerToThree(zone.rotation));
  group.children[0]!.scale.copy(size);
  group.children[1]!.scale.copy(size);
  for (const handle of group.children.slice(2)) {
    const { axis, sign } = handle.userData.face as Face;
    handle.position.set(0, 0, 0);
    handle.position[axis] = (sign * size[axis]) / 2;
  }
}

function drawZones(zones: Zone[]): void {
  gizmo.detach();
  handles = [];
  hoveredHandle = null;
  for (const child of [...zoneGroup.children]) {
    zoneGroup.remove(child);
    child.traverse((o) => {
      if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) (o.material as THREE.Material).dispose();
    });
  }
  if (selectedZone !== null && !zones.some((z) => z.id === selectedZone)) selectedZone = null;
  for (const z of zones) {
    const colour = zoneColours[z.mode];
    const selected = z.id === selectedZone;
    const fill = new THREE.Mesh(
      unitBox,
      new THREE.MeshBasicMaterial({
        color: colour,
        transparent: true,
        opacity: (z.mode === "exclude" ? 0.16 : 0.07) + (selected ? 0.12 : 0),
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    );
    fill.userData.zoneId = z.id;
    const edges = new THREE.LineSegments(unitEdges, new THREE.LineBasicMaterial({ color: selected ? 0xffffff : colour }));
    const group = new THREE.Group();
    group.add(fill, edges);
    group.userData = { zoneId: z.id };
    if (selected) {
      for (const face of FACES) {
        // Drawn over everything, so a handle behind the box can still be grabbed.
        const handle = new THREE.Mesh(handleGeometry, new THREE.MeshBasicMaterial({ color: HANDLE_COLOUR, depthTest: false, transparent: true, opacity: 0.9 }));
        handle.renderOrder = 2;
        handle.userData.face = face;
        group.add(handle);
        handles.push(handle);
      }
    }
    layoutZone(group, z);
    zoneGroup.add(group);
    if (selected && gizmoMode !== "resize") {
      gizmo.setMode(gizmoMode);
      gizmo.attach(group);
    }
  }
  renderGizmoBar();
}

/** Keeps the handles the same size on screen. */
function scaleHandles(): void {
  const at = new THREE.Vector3();
  for (const handle of handles) {
    handle.getWorldPosition(at);
    handle.scale.setScalar(Math.max(0.01, at.distanceTo(camera.position) * HANDLE_SCALE));
  }
}

function selectZone(id: number | null): void {
  if (id !== null && selectedStation !== null) selectStation(null);
  if (id !== null) selectSpot(null);
  if (id === selectedZone) return;
  selectedZone = id;
  drawZones(current?.zones ?? []);
  for (const card of document.querySelectorAll<HTMLElement>(".zone")) {
    card.classList.toggle("selected", Number(card.dataset.zone) === selectedZone);
  }
  if (id !== null) {
    $<HTMLDetailsElement>("zones-details").open = true;
    document.querySelector(`.zone[data-zone="${id}"]`)?.scrollIntoView({ block: "nearest" });
  }
}

function setGizmoMode(mode: GizmoMode): void {
  gizmoMode = mode;
  const group = zoneGroup.children.find((g) => g.userData.zoneId === selectedZone);
  if (mode === "resize") gizmo.detach();
  else {
    gizmo.setMode(mode);
    if (group && gizmo.object !== group) gizmo.attach(group);
  }
  renderGizmoBar();
}

/** Arrows and rings along the box's own axes ("local", the default) or the world's. */
function toggleGizmoSpace(): void {
  gizmo.setSpace(gizmo.space === "local" ? "world" : "local");
  renderGizmoBar();
}
gizmo.setSpace("local");

function renderGizmoBar(): void {
  const bar = $("gizmo-bar");
  bar.classList.toggle("hidden", selectedZone === null);
  $("gizmo-move").classList.toggle("active", gizmoMode === "translate");
  $("gizmo-rotate").classList.toggle("active", gizmoMode === "rotate");
  $("gizmo-resize").classList.toggle("active", gizmoMode === "resize");
  $("gizmo-space").firstChild!.textContent = gizmo.space === "local" ? "Local " : "World ";
  const zone = current?.zones.find((z) => z.id === selectedZone);
  const r = zone?.rotation ?? { x: 0, y: 0, z: 0 };
  $("gizmo-dims").textContent = zone
    ? `${zone.size.x.toFixed(2)} × ${zone.size.y.toFixed(2)} × ${zone.size.z.toFixed(2)} m · ` +
      `${r.x.toFixed(0)}°, ${r.y.toFixed(0)}°, ${r.z.toFixed(0)}°`
    : "";
}

/** Mirrors a zone's values into its card (and the gizmo bar) while it is dragged. */
function showZoneValues(zone: Zone): void {
  for (const input of document.querySelectorAll<HTMLInputElement>(`.zone[data-zone="${zone.id}"] input[data-field]`)) {
    const field = input.dataset.field as "center" | "size" | "rotation";
    const axis = input.dataset.axis as "x" | "y" | "z";
    const value = field === "rotation" ? (zone.rotation ?? { x: 0, y: 0, z: 0 })[axis] : zone[field][axis];
    input.value = String(Number(value.toFixed(field === "rotation" ? 2 : 3)));
  }
  renderGizmoBar();
}

// Ctrl snaps moves to 10 cm and turns to 15° (TransformControls reads these as it drags).
function setSnap(on: boolean): void {
  gizmo.setTranslationSnap(on ? SNAP_SIZE : null);
  gizmo.setRotationSnap(on ? SNAP_TURN * DEG : null);
}
window.addEventListener("keydown", (e) => e.key === "Control" && setSnap(true));
window.addEventListener("keyup", (e) => e.key === "Control" && setSnap(false));
window.addEventListener("blur", () => setSnap(false));

function pointerRay(e: { clientX: number; clientY: number }): THREE.Raycaster {
  const rect = renderer.domElement.getBoundingClientRect();
  const pointer = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  const raycaster = new THREE.Raycaster();
  raycaster.setFromCamera(pointer, camera);
  return raycaster;
}

function handleUnder(e: { clientX: number; clientY: number }): THREE.Mesh | null {
  if (!handles.length || gizmo.axis !== null || gizmo.dragging) return null;
  scaleHandles();
  return (pointerRay(e).intersectObjects(handles, false)[0]?.object as THREE.Mesh | undefined) ?? null;
}

function setHoveredHandle(handle: THREE.Mesh | null): void {
  if (handle === hoveredHandle) return;
  if (hoveredHandle) (hoveredHandle.material as THREE.MeshBasicMaterial).color.setHex(HANDLE_COLOUR);
  hoveredHandle = handle;
  if (handle) (handle.material as THREE.MeshBasicMaterial).color.setHex(HANDLE_HOVER);
  renderer.domElement.style.cursor = handle ? "grab" : picking ? "crosshair" : "";
}

/**
 * Where along the line `origin + t * dir` the pointer ray passes closest, or
 * null when the line points (nearly) straight at the camera.
 */
function alongLine(origin: THREE.Vector3, dir: THREE.Vector3, ray: THREE.Ray): number | null {
  const b = dir.dot(ray.direction);
  const denom = 1 - b * b;
  if (denom < 1e-4) return null;
  const w = origin.clone().sub(ray.origin);
  return (b * ray.direction.dot(w) - dir.dot(w)) / denom;
}

/** A face handle being dragged: the face moves along its outward direction `dir` (scene space). */
let faceDrag: {
  pointerId: number;
  zone: Zone;
  group: THREE.Group;
  axis: Face["axis"];
  dir: THREE.Vector3;
  facePoint: THREE.Vector3;
  t0: number;
  size0: number;
  centre0: Vec3;
} | null = null;

// Capture phase, so a grab on a handle never reaches the orbit controls or the gizmo.
renderer.domElement.addEventListener(
  "pointerdown",
  (e) => {
    // A press on the view leaves the field being edited, so the viewer's keys work.
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    if (e.button !== 0 || picking) return;
    const handle = handleUnder(e);
    const zone = current?.zones.find((z) => z.id === selectedZone);
    const group = handle?.parent as THREE.Group | undefined;
    if (!handle || !zone || !group) return;
    const { axis, sign } = handle.userData.face as Face;
    const dir = new THREE.Vector3();
    dir[axis] = sign;
    dir.applyQuaternion(group.getWorldQuaternion(new THREE.Quaternion())).normalize();
    const facePoint = handle.getWorldPosition(new THREE.Vector3());
    const t0 = alongLine(facePoint, dir, pointerRay(e).ray);
    if (t0 === null) return log("That face points straight at the view: turn the view a little to drag it", "warn");
    e.stopImmediatePropagation();
    e.preventDefault();
    renderer.domElement.setPointerCapture(e.pointerId);
    faceDrag = { pointerId: e.pointerId, zone, group, axis, dir, facePoint, t0, size0: zone.size[axis], centre0: { ...zone.center } };
    gizmo.enabled = false;
    renderer.domElement.style.cursor = "grabbing";
  },
  { capture: true },
);

renderer.domElement.addEventListener("pointermove", (e) => {
  if (!faceDrag) {
    if (e.buttons === 0) setHoveredHandle(picking ? null : handleUnder(e));
    return;
  }
  if (e.pointerId !== faceDrag.pointerId) return;
  const { zone, group, axis, dir, facePoint, t0, size0, centre0 } = faceDrag;
  const t = alongLine(facePoint, dir, pointerRay(e).ray);
  if (t === null) return;
  // Shift: both sides move, the centre stays. Otherwise the opposite face stays put.
  const both = e.shiftKey;
  let size = size0 + (t - t0) * (both ? 2 : 1);
  if (e.ctrlKey) size = Math.round(size / SNAP_SIZE) * SNAP_SIZE;
  size = Math.max(MIN_ZONE_SIZE, size);
  const centre = toThree(centre0).add(dir.clone().multiplyScalar(both ? 0 : (size - size0) / 2));
  zone.size[axis] = size;
  zone.center = fromThree(centre);
  layoutZone(group, zone);
  showZoneValues(zone);
});

function endFaceDrag(cancel: boolean): void {
  if (!faceDrag) return;
  const { zone, group, axis, size0, centre0, pointerId } = faceDrag;
  faceDrag = null;
  gizmo.enabled = true;
  if (renderer.domElement.hasPointerCapture(pointerId)) renderer.domElement.releasePointerCapture(pointerId);
  renderer.domElement.style.cursor = hoveredHandle ? "grab" : "";
  if (cancel) {
    zone.size[axis] = size0;
    zone.center = centre0;
    layoutZone(group, zone);
    showZoneValues(zone);
  } else {
    void saveZones();
  }
}
renderer.domElement.addEventListener("pointerup", (e) => faceDrag?.pointerId === e.pointerId && endFaceDrag(false));
renderer.domElement.addEventListener("pointercancel", (e) => faceDrag?.pointerId === e.pointerId && endFaceDrag(true));

// --- floor picking ------------------------------------------------------------
// "Set floor", then click a point on the floor: its height (refined on the
// server from the up-facing points around it) becomes the output's Y 0.

/** What the next click on the cloud picks: the floor, or a spot to shoot better. */
let picking: "floor" | "spot" | null = null;
const floorMarker = new THREE.Group();
{
  const ring = new THREE.LineLoop(unitRing, new THREE.LineBasicMaterial({ color: HANDLE_HOVER, depthTest: false }));
  ring.scale.setScalar(0.3); // the radius the server refines over
  const disc = new THREE.Mesh(
    new THREE.CircleGeometry(0.3, 32).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: HANDLE_HOVER, transparent: true, opacity: 0.2, depthTest: false, side: THREE.DoubleSide }),
  );
  ring.renderOrder = disc.renderOrder = 3;
  floorMarker.add(ring, disc);
  floorMarker.visible = false;
  scene.add(floorMarker);
}

function setPicking(mode: typeof picking): void {
  picking = cloud ? mode : null;
  floorMarker.visible = false;
  if (picking) {
    selectZone(null);
    selectStation(null);
    selectSpot(null);
  }
  renderer.domElement.style.cursor = picking ? "crosshair" : "";
  renderFloorBar();
}

function togglePicking(mode: "floor" | "spot"): void {
  if (mode === "spot" && !cloud) return;
  setPicking(picking === mode ? null : mode);
}

function renderFloorBar(): void {
  const button = $<HTMLButtonElement>("floor-pick");
  button.classList.toggle("active", picking === "floor");
  button.textContent = picking === "floor" ? "Click the floor… (Esc)" : "Set floor";
  button.disabled = !current || !cloud;
  const spotButton = $<HTMLButtonElement>("spot-pick");
  spotButton.classList.toggle("active", picking === "spot");
  spotButton.firstChild!.textContent = picking === "spot" ? "Click a surface… (Esc) " : "Shoot this better ";
  spotButton.disabled = !current || !cloud;
  const clear = $<HTMLButtonElement>("floor-clear");
  clear.classList.toggle("hidden", current?.floor == null);
  $("floor-label").textContent = current?.floor != null ? `Floor: Unity Y ${current.floor.toFixed(3)}` : "";
}

// Follow the pointer with the marker (once per frame: picking scans the whole cloud).
{
  let pending: { clientX: number; clientY: number } | null = null;
  renderer.domElement.addEventListener("pointermove", (e) => {
    if (!picking) return;
    if (!pending) requestAnimationFrame(() => {
      const at = pending;
      pending = null;
      if (!at || !picking) return;
      const point = pickCloudPoint(at.clientX, at.clientY, picking === "floor");
      floorMarker.visible = point !== null;
      if (point) floorMarker.position.copy(point);
    });
    pending = { clientX: e.clientX, clientY: e.clientY };
  });
  renderer.domElement.addEventListener("pointerleave", () => (floorMarker.visible = false));
}

async function pickFloor(e: { clientX: number; clientY: number }): Promise<void> {
  const point = pickCloudPoint(e.clientX, e.clientY, true);
  if (!point || !current) return log("No floor there: click a surface that faces up", "warn");
  setPicking(null);
  await setFloor(fromThree(world.worldToLocal(point)));
}

async function setFloor(point: Vec3 | null): Promise<void> {
  if (!current) return;
  try {
    const next = await post<Summary>(`/api/projects/${current.slug}/floor`, { point });
    if (current?.slug !== next.slug) return;
    // Keep the local zones / settings: they may be mid-edit.
    current = { ...next, zones: current.zones, settings: current.settings };
    applyOrigin(current);
    renderStats();
  } catch (error) {
    log((error as Error).message, "error");
  }
  renderFloorBar();
}

$("floor-pick").addEventListener("click", () => togglePicking("floor"));
$("spot-pick").addEventListener("click", () => togglePicking("spot"));
$("coverage-toggle").addEventListener("click", toggleCoverage);
$("spot-shoot").addEventListener("click", () => void shootSpot());
$("spot-done").addEventListener("click", () => selectSpot(null));
$("help-toggle").addEventListener("click", toggleHelp);
$("see-inside").addEventListener("click", toggleSeeInside);
renderSeeInside();
$("floor-clear").addEventListener("click", () => void setFloor(null));

// Click (not drag) in the viewer: pick the floor, or the zone under the pointer, or clear the selection.
{
  let down: { x: number; y: number } | null = null;
  renderer.domElement.addEventListener("pointerdown", (e) => {
    down = { x: e.clientX, y: e.clientY };
  });
  renderer.domElement.addEventListener("pointerup", (e) => {
    const start = down;
    down = null;
    if (!start || e.button !== 0 || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 4) return;
    if (picking === "floor") return void pickFloor(e);
    if (picking === "spot") {
      const point = pickCloudPoint(e.clientX, e.clientY);
      if (!point) return log("No surface there: click on the cloud", "warn");
      setPicking(null);
      return selectSpot(fromThree(world.worldToLocal(point)));
    }
    if (gizmo.dragging || gizmo.axis !== null) return; // a click on the gizmo itself
    const raycaster = pointerRay(e);
    // Stations first: they sit inside zone boxes.
    const stationHit = raycaster.intersectObjects(stationGroup.children.filter((o) => o.userData.stationId !== undefined), false)[0];
    if (stationHit) return selectStation(stationHit.object.userData.stationId as number);
    selectStation(null);
    // In the coverage view a click picks the surface to shoot better; boxes are selected from their cards.
    const point = coverageOn ? pickCloudPoint(e.clientX, e.clientY) : null;
    if (point) return selectSpot(fromThree(world.worldToLocal(point)));
    selectSpot(null);
    const meshes = zoneGroup.children.map((g) => g.children[0]!);
    const hits = raycaster.intersectObjects(meshes, false);
    // Boxes often overlap (a keep-out wall inside an explore box): pick the
    // smallest one under the pointer, and cycle through them on repeated clicks.
    const zones = current?.zones ?? [];
    const volume = (id: number) => {
      const z = zones.find((zone) => zone.id === id);
      return z ? z.size.x * z.size.y * z.size.z : Infinity;
    };
    const ids = [...new Set(hits.map((h) => h.object.userData.zoneId as number))].sort((a, b) => volume(a) - volume(b));
    if (!ids.length) return selectZone(null);
    const at = selectedZone === null ? -1 : ids.indexOf(selectedZone);
    selectZone(ids[(at + 1) % ids.length]!);
  });
}

/**
 * The cloud point under a screen position, or null. The cloud is sparse, so a
 * click usually lands between points: look within a small pixel radius and
 * widen it until something is there. Within the radius, keep only the front
 * surface (points within 5% + 5 cm of the nearest one's depth), so a far wall
 * showing through a gap never wins over the surface in front, then take the
 * one nearest the cursor. Points that "See inside" leaves out are never picked;
 * with `upFacing` (the floor), neither are walls and ceilings.
 */
function pickCloudPoint(clientX: number, clientY: number, upFacing = false): THREE.Vector3 | null {
  if (!cloud) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  const px = clientX - rect.left;
  const py = clientY - rect.top;
  cloud.updateMatrixWorld();
  camera.updateMatrixWorld();
  const m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(cloud.matrixWorld).elements;
  const pos = cloud.geometry.getAttribute("position").array as Float32Array;
  const normals = cloud.geometry.getAttribute("normal").array as Int8Array;
  const eye = cloud.worldToLocal(camera.position.clone());
  const n = pos.length / 3;
  // Screen offset (pixels) and depth of every point near the cursor, once.
  const maxRadius = 48;
  const near: number[] = []; // triples: index, squared pixel distance, depth
  for (let i = 0; i < n; i++) {
    const x = pos[i * 3]!, y = pos[i * 3 + 1]!, z = pos[i * 3 + 2]!;
    const w = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
    if (w <= camera.near) continue; // behind the camera
    const sx = ((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / w * 0.5 + 0.5) * rect.width;
    const sy = (0.5 - (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / w * 0.5) * rect.height;
    const d2 = (sx - px) ** 2 + (sy - py) ** 2;
    if (d2 > maxRadius * maxRadius) continue;
    const nx = normals[i * 3]! / 127, ny = normals[i * 3 + 1]! / 127, nz = normals[i * 3 + 2]! / 127;
    if (upFacing && ny < 0.7 && (nx || ny || nz)) continue;
    const vx = x - eye.x, vy = y - eye.y, vz = z - eye.z;
    if (seeInside.value && nx * vx + ny * vy + nz * vz > AWAY_COS * Math.hypot(vx, vy, vz)) continue;
    near.push(i, d2, w);
  }
  for (let radius = 3; radius <= maxRadius; radius *= 2) {
    let front = Infinity;
    for (let k = 0; k < near.length; k += 3) if (near[k + 1]! <= radius * radius) front = Math.min(front, near[k + 2]!);
    if (front === Infinity) continue;
    let best = -1;
    let bestD2 = Infinity;
    for (let k = 0; k < near.length; k += 3) {
      if (near[k + 1]! > radius * radius || near[k + 2]! > front * 1.05 + 0.05) continue;
      if (near[k + 1]! < bestD2) {
        bestD2 = near[k + 1]!;
        best = near[k]!;
      }
    }
    return new THREE.Vector3(pos[best * 3]!, pos[best * 3 + 1]!, pos[best * 3 + 2]!).applyMatrix4(cloud.matrixWorld);
  }
  return null;
}

// Double-click: glide the view to centre on the cloud point under the pointer
// (the camera moves with it, keeping its angle and distance).
renderer.domElement.addEventListener("dblclick", (e) => {
  if (picking || hoveredHandle) return;
  const point = pickCloudPoint(e.clientX, e.clientY);
  if (!point) return;
  // From where an unfinished glide has got to, not from its end point.
  glideBy(point.sub(controls.target));
});

// --- state & UI ---------------------------------------------------------------

let current: Summary | null = null;
let job: Job = null;
let livePose: [number, number, number, number, number] | null = null;

const select = $<HTMLSelectElement>("project-select");

/** Adds a line to the log. What goes wrong is also shown over the viewer: the log is often scrolled out of view. */
function log(message: string, level = "info"): void {
  addLog(message, level);
  if (level !== "info") toast(message, level);
}

function toast(message: string, level = "info", action?: { label: string; run: () => void }): void {
  const list = $("toasts");
  if (!action) for (const old of [...list.children]) if (old.textContent === message) old.remove();
  const item = document.createElement("button");
  item.type = "button";
  item.className = `toast ${level}`;
  item.textContent = message;
  item.title = action?.label ?? "Dismiss";
  if (action) {
    const label = document.createElement("strong");
    label.textContent = action.label;
    item.append(label);
  }
  item.addEventListener("click", () => {
    item.remove();
    action?.run();
  });
  list.append(item);
  while (list.children.length > 4) list.firstElementChild!.remove();
  setTimeout(() => item.remove(), level === "error" || action ? 12_000 : 6_000);
}

function addLog(message: string, level: string): void {
  const li = document.createElement("li");
  li.className = level;
  li.textContent = `${new Date().toLocaleTimeString()} ${message}`;
  const list = $("log");
  list.prepend(li);
  while (list.children.length > 200) list.lastElementChild?.remove();
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const body = (await response.json().catch(() => ({}))) as T & { error?: string };
  if (!response.ok) throw new Error(body.error ?? `${response.status} ${response.statusText}`);
  return body;
}

async function post<T>(path: string, body?: unknown): Promise<T> {
  return api<T>(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body ?? {}) });
}

function updateButtons(): void {
  const has = current !== null;
  const busy = job !== null;
  const offline = apiOnline === false;
  for (const id of ["btn-360", "btn-single", "btn-skybox", "btn-explore"]) $<HTMLButtonElement>(id).disabled = !has || busy || offline;
  const shoot = $<HTMLButtonElement>("spot-shoot");
  const spotShots = exploreSetting("spotShots", 10);
  shoot.disabled = !has || busy || offline;
  shoot.textContent = busy ? "Wait for the running job" : offline ? "Camera offline" : `Shoot ${spotShots} shot${spotShots === 1 ? "" : "s"}`;
  $("capture-hint").textContent = !has
    ? "Open or create a project first."
    : offline
      ? "The camera API isn't answering. Start VRChat and the User Camera Pose API."
      : busy
        ? "Wait for the running job to finish, or stop it."
        : "Move the VRChat camera where you want it, then:";
  renderEmptyState();
  $<HTMLButtonElement>("btn-rebuild").disabled = !has || busy || !current?.captures.length;
  $<HTMLButtonElement>("btn-reset-settings").disabled = !has || busy;
  $<HTMLButtonElement>("btn-zone-include").disabled = !has;
  $<HTMLButtonElement>("btn-zone-exclude").disabled = !has;
  const stop = $<HTMLButtonElement>("btn-stop");
  stop.disabled = !busy || stopping;
  stop.textContent = stopping ? "Stopping…" : "Stop";
  const shots = current?.captures.length ?? 0;
  $<HTMLButtonElement>("btn-select-all").disabled = busy || shots === 0;
  $<HTMLButtonElement>("btn-select-none").disabled = busy || selectedShots.size === 0;
  const deleteSelected = $<HTMLButtonElement>("btn-delete-selected");
  deleteSelected.disabled = busy || selectedShots.size === 0;
  deleteSelected.textContent = selectedShots.size ? `Delete selected (${selectedShots.size})` : "Delete selected";
  $<HTMLButtonElement>("btn-delete-all").disabled = busy || shots === 0;
  select.disabled = busy;
}

/** What to do next, over the viewer while there is nothing in it. */
function renderEmptyState(): void {
  const box = $("empty-state");
  box.classList.toggle("hidden", current !== null && (current.captures.length > 0 || job !== null));
  const [title, text] = current
    ? ["Nothing scanned yet", "Move the VRChat camera into the room, then press 360° here."]
    : ["No project open", "Pick a project on the left, or name a new one and press Create."];
  box.querySelector("strong")!.textContent = title!;
  box.querySelector("span")!.textContent = text!;
}

// --- shots list -----------------------------------------------------------------

const selectedShots = new Set<number>();
let lastClickedShot: number | null = null;

function renderShots(): void {
  const container = $("shots");
  const shots = current?.captures ?? [];
  // Drop selections for shots that no longer exist.
  const existing = new Set(shots.map((s) => s.id));
  for (const id of [...selectedShots]) if (!existing.has(id)) selectedShots.delete(id);
  $("shots-count").textContent = shots.length ? `(${shots.length})` : "";
  const selection = [...selectedShots].sort((a, b) => a - b).join();
  if (selection !== drawnSelection) drawStations(current?.stations ?? []);
  drawnSelection = selection;
  updateButtons();
  // Built when the list is opened, and only then kept up to date.
  if (!current || !$<HTMLDetailsElement>("shots-details").open) return container.replaceChildren();
  if (tilesOf !== current.slug) {
    tiles.clear();
    tilesOf = current.slug;
  }
  for (const id of [...tiles.keys()]) if (!existing.has(id)) tiles.delete(id);
  // Moving the tiles below scrolls the list back to the top and drops the keyboard focus.
  const { scrollTop } = container;
  const focused = container.contains(document.activeElement) ? document.activeElement!.id : "";
  const content: HTMLElement[] = [];

  const byStation = new Map<number, Shot[]>();
  for (const shot of shots) byStation.set(shot.station, [...(byStation.get(shot.station) ?? []), shot]);
  for (const station of current.stations) {
    const stationShots = byStation.get(station.id) ?? [];
    if (!stationShots.length) continue;
    const head = document.createElement("label");
    head.className = "station-head";
    const all = document.createElement("input");
    all.type = "checkbox";
    all.id = `station-${station.id}-all`;
    const picked = stationShots.filter((s) => selectedShots.has(s.id)).length;
    all.checked = picked === stationShots.length;
    all.indeterminate = picked > 0 && picked < stationShots.length;
    all.addEventListener("change", () => {
      for (const s of stationShots) all.checked ? selectedShots.add(s.id) : selectedShots.delete(s.id);
      renderShots();
    });
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = `#${stationColours[station.kind].toString(16).padStart(6, "0")}`;
    head.append(all, swatch, `Station ${station.id} · ${station.kind} · ${stationShots.length} shots`);

    const grid = document.createElement("div");
    grid.className = "shot-grid";
    grid.append(...stationShots.map(shotTile));
    content.push(head, grid);
  }
  container.replaceChildren(...content);
  container.scrollTop = scrollTop;
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
}

/** Tiles by shot id, reused so the thumbnails don't flicker while a job adds shots. */
const tiles = new Map<number, HTMLElement>();
let tilesOf = "";

function shotTile(shot: Shot): HTMLElement {
  let tile = tiles.get(shot.id);
  if (!tile) {
    tile = document.createElement("div");
    tile.title = `#${shot.id} · pitch ${shot.pitch.toFixed(0)}°, yaw ${shot.yaw.toFixed(0)}° · click to select, shift-click for a range, double-click to open`;
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = `Shot ${shot.id}`;
    img.src = `/api/projects/${tilesOf}/captures/${shot.id}/thumb.jpg`;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.id = `shot-${shot.id}`;
    box.setAttribute("aria-label", `Select shot ${shot.id}`);
    const label = document.createElement("span");
    label.className = "label";
    label.textContent = `#${shot.id} ${shot.pitch.toFixed(0)}/${shot.yaw.toFixed(0)}`;
    tile.append(img, box, label);
    tile.addEventListener("click", (e) => toggleShot(shot.id, e.shiftKey));
    tile.addEventListener("dblclick", () => window.open(`/api/projects/${current!.slug}/captures/${shot.id}/image.png`, "_blank"));
    tiles.set(shot.id, tile);
  }
  const selected = selectedShots.has(shot.id);
  tile.className = `shot${selected ? " selected" : ""}`;
  tile.querySelector("input")!.checked = selected;
  return tile;
}
$("shots-details").addEventListener("toggle", renderShots);

function toggleShot(id: number, range: boolean): void {
  const order = (current?.captures ?? []).map((s) => s.id);
  if (range && lastClickedShot !== null && order.includes(lastClickedShot)) {
    const [a, b] = [order.indexOf(lastClickedShot), order.indexOf(id)].sort((x, y) => x - y) as [number, number];
    const select = !selectedShots.has(id);
    for (const shotId of order.slice(a, b + 1)) select ? selectedShots.add(shotId) : selectedShots.delete(shotId);
  } else if (selectedShots.has(id)) {
    selectedShots.delete(id);
  } else {
    selectedShots.add(id);
  }
  lastClickedShot = id;
  renderShots();
}

async function deleteShots(body: { ids: number[] } | { all: true }, count: number): Promise<void> {
  if (!current) return;
  const what = "all" in body ? `ALL ${count} shots` : `${count} shot${count === 1 ? "" : "s"}`;
  if (!confirm(`Delete ${what} from "${current.name}"? Their image, depth and normal files are removed from disk; this can't be undone.`)) return;
  try {
    await post(`/api/projects/${current.slug}/captures/delete`, body);
    selectedShots.clear();
    lastClickedShot = null;
  } catch (error) {
    log((error as Error).message, "error");
  }
}

const JOB_NAMES: Record<string, string> = {
  "360": "360°",
  single: "Single photo",
  explore: "Explore",
  improve: "Shoot this better",
  skybox: "Skybox",
  rebuild: "Rebuild",
  delete: "Delete",
  depths: "Depths",
  export: "Export",
  masks: "Masks",
};
/** Jobs worth saying they ended; the others are quick, or follow from something you just did. */
const ANNOUNCED = new Set(["360", "single", "explore", "improve", "skybox", "rebuild"]);
let stopping = false;
let jobFailed = false;
/** Stop was pressed during this job. */
let stopped = false;
/** Where the current count started, to tell how fast it goes. */
let pace: { startedAt: number; total: number; done: number; t: number } | null = null;

function timeLeft(): string {
  if (!job || !job.progress.total) return "";
  const { done, total } = job.progress;
  const now = Date.now();
  if (!pace || pace.startedAt !== job.startedAt || pace.total !== total || done < pace.done) pace = { startedAt: job.startedAt, total, done, t: now };
  if (done - pace.done < 3 || done >= total) return "";
  const seconds = ((total - done) * (now - pace.t)) / 1000 / (done - pace.done);
  if (seconds < 60) return "Less than a minute left";
  // Explore stops earlier when it runs out of useful shots.
  return `${job.kind === "explore" ? "Up to" : "About"} ${Math.round(seconds / 60)} min left`;
}

function renderJob(): void {
  $("job").classList.toggle("hidden", !job);
  if (job) {
    $("job-label").textContent = `${JOB_NAMES[job.kind] ?? job.kind}: ${job.message.replace(/^(360|Spot): /, "")}`;
    const bar = $<HTMLProgressElement>("job-progress");
    const { done, total } = job.progress;
    bar.max = Math.max(1, total);
    bar.value = done;
    $("job-eta").textContent = timeLeft();
    document.title = `${total ? `${Math.round((done / total) * 100)}% ` : ""}${JOB_NAMES[job.kind] ?? job.kind} · World Scan`;
  } else document.title = "World Scan";
  updateButtons();
  renderStationBar();
}

/** Shots the open project had when the job started; null for another project's job, or one already running when the page opened. */
let shotsBefore: number | null = null;

async function announceEnd(kind: string, slug: string, wasStopped: boolean, failed: boolean): Promise<void> {
  const before = shotsBefore;
  const list = await refreshProjects().catch(() => []);
  if (!ANNOUNCED.has(kind)) return;
  const after = list.find((p) => p.slug === slug)?.captures;
  const taken = before === null || after === undefined || kind === "skybox" || kind === "rebuild" ? null : after - before;
  const count = taken === null ? "" : `${taken || "no"} new shot${taken === 1 ? "" : "s"}`;
  // The error has its own pop-up; say what was kept.
  if (failed) return void (taken && toast(`${JOB_NAMES[kind]} failed, but its ${count} ${taken === 1 ? "is" : "are"} saved`, "warn"));
  toast(`${JOB_NAMES[kind]} ${wasStopped ? "stopped" : "finished"}${count && ` · ${count}`}`);
}

function setJob(next: Job): void {
  const ended = job && !next ? job : null;
  if (!job && next) {
    jobFailed = stopped = false;
    shotsBefore = next.slug === current?.slug ? current.captures.length : null;
  }
  if (stopping) stopped = true;
  // Masks are written after a capture is stopped, and take their own Stop.
  if (!next || next.message.startsWith("Masking")) stopping = false;
  job = next;
  renderJob();
  if (!ended) return;
  void announceEnd(ended.kind, ended.slug, stopped, jobFailed);
  // The boxes' controls depend on the shots; leave them alone while one is being edited.
  if (!$("zones").contains(document.activeElement)) renderZones();
}

function renderStats(): void {
  const stats = $("project-stats");
  $("project-path").textContent = current?.root ?? "";
  if (!current) {
    stats.innerHTML = "";
    return;
  }
  const rows: Array<[string, string]> = [
    ["Stations", String(current.stations.length)],
    ["Photos", String(current.captures.length)],
    ["Points", current.points.toLocaleString()],
    ...(current.exported && current.exported.points < current.points
      ? ([["Exported", `${current.exported.points.toLocaleString()} (${(current.exported.voxelSize * 100).toFixed(1)} cm)`]] as Array<[string, string]>)
      : []),
    ...(coverage?.surfaces ? ([["Coverage", `${coverageShare(3)} seen from 3+ directions`]] as Array<[string, string]>) : []),
    ["Seen free", `${current.space.free.toLocaleString()} cells`],
    ...(current.floor !== null ? ([["Floor (Y 0)", `picked, Unity Y ${current.floor.toFixed(3)}`]] as Array<[string, string]>) : []),
  ];
  stats.replaceChildren(
    ...rows.flatMap(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      return [dt, dd];
    }),
  );
}

// Settings form, generated from a field list.
/** `group` "_" = a top-level setting; `section` overrides the heading it is listed under. */
type Field = { group: string; key: string; label: string; step?: number; kind?: "bool" | "list" | "select"; options?: Array<[string, string]>; section?: string; /** Only for this Explore strategy. */ strategy?: "panorama" | "parallax"; /** Only for this depths/ format. */ depthFormat?: "lichtfeld" | "spirula" };
const FIELDS: Field[] = [
  { group: "panorama", key: "overlap", label: "Photo overlap (0–0.8)", step: 0.05 },
  { group: "panorama", key: "parallaxOffset", label: "Parallax offset (m)", step: 0.05 },
  { group: "panorama", key: "poles", label: "Straight up / down shots", kind: "bool" },
  { group: "panorama", key: "heights", label: "Heights (m offsets, comma list)", kind: "list" },
  { group: "cloud", key: "voxelSize", label: "Point spacing (m)", step: 0.005 },
  { group: "cloud", key: "maxPoints", label: "Point budget (0 = no limit)", step: 100000 },
  { group: "cloud", key: "maxDepth", label: "Max depth (m)", step: 1 },
  { group: "cloud", key: "pixelStride", label: "Pixel stride", step: 1 },
  { group: "cloud", key: "edgeThreshold", label: "Depth edge cut (fraction)", step: 0.01 },
  { group: "cloud", key: "minGrazingCos", label: "Grazing angle cut (cos)", step: 0.01 },
  {
    group: "explore",
    key: "strategy",
    label: "Strategy",
    kind: "select",
    options: [
      ["panorama", "360s at stations"],
      ["parallax", "Parallax (per shot)"],
    ],
  },
  { group: "explore", key: "maxStations", label: "Stations per run (360s)", step: 1, strategy: "panorama" },
  { group: "explore", key: "minStep", label: "Min step (m)", step: 0.1, strategy: "panorama" },
  { group: "explore", key: "maxStep", label: "Max step (m)", step: 0.1, strategy: "panorama" },
  { group: "explore", key: "minSpacing", label: "Min station spacing (m)", step: 0.1, strategy: "panorama" },
  { group: "explore", key: "clearance", label: "Clearance from surfaces (m)", step: 0.05 },
  { group: "explore", key: "preferredSurfaceDistance", label: "Stay within this of surfaces (m)", step: 0.1, strategy: "panorama" },
  { group: "explore", key: "maxRadius", label: "Max distance from start (m)", step: 1 },
  { group: "explore", key: "heightOffsets", label: "Height offsets (m, comma list)", kind: "list", strategy: "panorama" },
  { group: "explore", key: "minGain", label: "Stop below gain (cells)", step: 5, strategy: "panorama" },
  { group: "explore", key: "newAngleWeight", label: "Gain per surface seen from a new angle", step: 0.5 },
  { group: "explore", key: "viewDistance", label: "Track viewing angles within (m)", step: 0.5 },
  { group: "explore", key: "cellSize", label: "Space grid cell (m)", step: 0.05 },
  { group: "explore", key: "maxShots", label: "Parallax: shots per run", step: 10, strategy: "parallax" },
  { group: "explore", key: "shotsPerRound", label: "Parallax: shots planned per round", step: 1, strategy: "parallax" },
  { group: "explore", key: "viewHeights", label: "Camera heights above floor (m, comma list)", kind: "list" },
  { group: "explore", key: "minShotGain", label: "Parallax: stop below gain per shot", step: 5, strategy: "parallax" },
  { group: "explore", key: "targetViews", label: "Directions a surface needs (green in Coverage)", step: 1 },
  { group: "explore", key: "candidates", label: "Camera spots tried per plan", step: 50 },
  { group: "explore", key: "spotShots", label: "Shots per spot", step: 1, section: "Shoot this better" },
  { group: "explore", key: "spotRadius", label: "Size of the spot (radius, m)", step: 0.1, section: "Shoot this better" },
  { group: "hdr", key: "enabled", label: "Exposure-bracketed HDR (EXR in images_hdr/)", kind: "bool" },
  { group: "hdr", key: "brackets", label: "Brackets (EV, comma list; 0 always shot)", kind: "list" },
  {
    group: "output",
    key: "imageFormat",
    label: "Image format (new shots)",
    kind: "select",
    options: [
      ["png", "PNG (lossless)"],
      ["jpg", "JPEG q95 (lossy, far smaller)"],
    ],
  },
  {
    group: "output",
    key: "depthFormat",
    label: "depths/ format (rewrites existing shots)",
    kind: "select",
    options: [
      ["lichtfeld", "LichtFeld (16-bit inverse)"],
      ["spirula", "Spirula (16-bit linear)"],
    ],
  },
  { group: "output", key: "depthCutoff", label: "Ignore depth beyond (m, 0 = no limit; rewrites existing shots)", step: 5, depthFormat: "spirula" },
  { group: "output", key: "skyMask", label: "Sky masks in masks/ (black = no surface)", kind: "bool" },
  { group: "_", key: "keepRaw", label: "Keep raw 2×2 captures", kind: "bool" },
  {
    group: "output",
    key: "origin",
    label: "COLMAP origin (0, 0, 0) · a picked floor sets Y 0 in every mode",
    kind: "select",
    options: [
      ["firstShot", "First shot, floor under it at 0"],
      ["centroid", "Camera centroid, lowest camera at 0"],
      ["world", "Unity world origin"],
    ],
  },
  { group: "skybox", key: "position", label: "Shoot from (Unity x, y, z; far from the world)", kind: "list" },
  { group: "skybox", key: "width", label: "Panorama width (px, height is half)", step: 512 },
  { group: "_", key: "skipHideSelf", label: "Don't turn on Hide Self during jobs", kind: "bool", section: "Avatar" },
];
const GROUP_TITLES: Record<string, string> = { panorama: "360 capture", cloud: "Point cloud", explore: "Explore (experimental)", hdr: "HDR", skybox: "Skybox", output: "Output", _: "Output" };

function renderSettings(): void {
  const form = $("settings-form");
  form.after($("settings-status")); // out of the fields, which are made anew
  form.replaceChildren();
  if (!current) return;
  const open = new Set(JSON.parse(localStorage.getItem("world-scan:settings-open") ?? "[]") as string[]);
  const strategy = (current.settings.explore as Record<string, unknown>).strategy;
  const depthFormat = (current.settings.output as Record<string, unknown>).depthFormat;
  let lastTitle = "";
  let body = document.createElement("div");
  for (const f of FIELDS) {
    if (f.strategy && f.strategy !== strategy) continue;
    if (f.depthFormat && f.depthFormat !== depthFormat) continue;
    const title = f.section ?? GROUP_TITLES[f.group] ?? f.group;
    if (title !== lastTitle) {
      const group = document.createElement("details");
      group.open = open.has(title);
      group.addEventListener("toggle", () => {
        if (group.open) open.add(title);
        else open.delete(title);
        localStorage.setItem("world-scan:settings-open", JSON.stringify([...open]));
      });
      const summary = document.createElement("summary");
      summary.textContent = title;
      body = document.createElement("div");
      body.className = "settings-group";
      group.append(summary, body);
      form.append(group);
      lastTitle = title;
    }
    const source = f.group === "_" ? current.settings : (current.settings[f.group] as Record<string, unknown>);
    const value = (source as Record<string, unknown>)[f.key];
    const label = document.createElement("label");
    label.textContent = f.label;
    const input = f.kind === "select" ? document.createElement("select") : document.createElement("input");
    input.dataset.group = f.group;
    input.dataset.key = f.key;
    input.dataset.kind = f.kind ?? "number";
    if (input instanceof HTMLSelectElement) {
      for (const [v, text] of f.options ?? []) input.append(new Option(text, v));
      input.value = String(value);
    } else if (f.kind === "bool") {
      input.type = "checkbox";
      input.checked = Boolean(value);
    } else if (f.kind === "list") {
      input.value = (value as number[]).join(", ");
    } else {
      input.type = "number";
      input.step = String(f.step ?? "any");
      input.value = String(value);
    }
    if (f.kind === "select") label.className = input.className = "wide"; // the options don't fit the narrow column
    label.htmlFor = input.id = `set-${f.group}-${f.key}`;
    input.addEventListener("change", () => void saveSetting(input));
    body.append(label, input);
  }
}

type SettingInput = HTMLInputElement | HTMLSelectElement;

function inputPatch(input: SettingInput): Record<string, unknown> | null {
  const { group, key, kind } = input.dataset as { group: string; key: string; kind: string };
  let value: unknown;
  if (kind === "select") value = input.value;
  else if (kind === "bool") value = (input as HTMLInputElement).checked;
  else if (kind === "list") {
    value = input.value.split(",").map((s) => s.trim()).filter(Boolean).map(Number);
    if ((value as number[]).some((v) => !Number.isFinite(v))) return null;
  } else {
    if (input.value.trim() === "" || !Number.isFinite(Number(input.value))) return null;
    value = Number(input.value);
  }
  return group === "_" ? { [key]: value } : { [group]: { [key]: value } };
}

/** Says how saving went: under the field, which can be far from the end of the form, or at the end. */
function settingsStatus(text: string, level: "ok" | "error", field: HTMLElement | null = null): void {
  const status = $("settings-status");
  status.textContent = text;
  status.className = `muted ${level}`;
  if (field) field.after(status);
  else $("settings-form").after(status);
}

// Each field is saved as soon as it changes (on blur / Enter for text, at once for checkboxes and spinners).
async function saveSetting(input: SettingInput): Promise<void> {
  if (!current) return;
  const patch = inputPatch(input);
  const say = (text: string, level: "ok" | "error") => settingsStatus(text, level, input);
  let saved = "";
  if (!patch) return say(input.dataset.kind === "list" ? "Not saved: use numbers with commas between them" : "Not saved: not a number", "error");
  try {
    const result = await api<{ changed: string[]; needsRebuild: boolean; settings: Settings }>(`/api/projects/${current.slug}/settings`, {
      method: "PATCH",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(patch),
    });
    current.settings = result.settings;
    saved = result.needsRebuild && current.captures.length ? "Saved · press Rebuild cloud to apply it to existing shots" : "Saved";
    say(saved, "ok");
  } catch (error) {
    say((error as Error).message, "error");
  }
  // Show the stored (clamped / normalised) value.
  if (saved && (input.dataset.key === "strategy" || input.dataset.key === "depthFormat")) {
    renderSettings(); // the other strategy or format has other fields
    settingsStatus(saved, "ok", document.getElementById(input.id));
    document.getElementById(input.id)?.focus();
  } else renderSettingValue(input);
  if (input.dataset.group === "explore") exploreSettingsChanged();
}

/** The coverage view and the spot follow some of the Explore settings. */
function exploreSettingsChanged(): void {
  colourCloud();
  renderSpot();
  updateButtons();
  if (coverageOn) reloadPreview();
}

function renderSettingValue(input: SettingInput): void {
  if (!current) return;
  const { group, key, kind } = input.dataset as { group: string; key: string; kind: string };
  const source = (group === "_" ? current.settings : current.settings[group]) as Record<string, unknown>;
  const value = source[key];
  if (kind === "bool") (input as HTMLInputElement).checked = Boolean(value);
  else if (kind === "list") input.value = (value as number[]).join(", ");
  else input.value = String(value);
}

// --- explore zones --------------------------------------------------------------

function span(text: string, className = "muted"): HTMLSpanElement {
  const s = document.createElement("span");
  s.textContent = text;
  s.className = className;
  return s;
}

function renderZones(): void {
  const list = $("zones");
  list.replaceChildren();
  const zones = current?.zones ?? [];
  $("zones-count").textContent = zones.length ? `(${zones.length})` : "";
  drawZones(zones);
  if (!current) return;
  zones.forEach((zone) => {
    const card = document.createElement("div");
    card.className = `zone ${zone.mode}${zone.id === selectedZone ? " selected" : ""}`;
    card.dataset.zone = String(zone.id);
    // Clicking the card (not one of its controls) selects the box for the gizmo.
    card.addEventListener("click", (e) => {
      if (!(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.target instanceof HTMLButtonElement)) selectZone(zone.id);
    });
    card.addEventListener("focusin", () => selectZone(zone.id));
    const head = document.createElement("div");
    head.className = "zone-head";
    const mode = document.createElement("select");
    mode.append(new Option("Only explore here", "include"), new Option("Keep out (wall)", "exclude"));
    mode.value = zone.mode;
    mode.addEventListener("change", () => {
      zone.mode = mode.value as Zone["mode"];
      if (zone.mode === "include") {
        delete zone.subjectUntil;
        delete zone.subjectMoved;
      }
      void saveZones();
    });
    const here = document.createElement("button");
    here.type = "button";
    here.textContent = "To camera";
    here.title = "Centre this box on the VRChat camera";
    here.disabled = !livePose;
    here.addEventListener("click", () => {
      if (!livePose) return;
      zone.center = { x: livePose[0], y: livePose[1], z: livePose[2] };
      void saveZones();
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "danger";
    remove.textContent = "✕";
    remove.title = "Delete this box (Del)";
    remove.addEventListener("click", () => deleteZone(zone.id));
    head.append(mode, here, remove);
    const grid = document.createElement("div");
    grid.className = "zone-grid";
    grid.append(span(""), span("x"), span("y"), span("z"));
    // Rotation: Euler degrees, as Unity's Transform rotation fields.
    zone.rotation ??= { x: 0, y: 0, z: 0 };
    for (const field of ["center", "size", "rotation"] as const) {
      grid.append(span(field === "center" ? "Centre" : field === "size" ? "Size" : "Rot °"));
      for (const axis of ["x", "y", "z"] as const) {
        const input = document.createElement("input");
        input.type = "number";
        input.step = field === "rotation" ? "15" : "0.1";
        input.dataset.field = field;
        input.dataset.axis = axis;
        if (field === "size") input.min = "0";
        if (field === "rotation") input.title = "Degrees, as Unity's rotation (E in the viewer to drag the rings; Ctrl snaps to 15°)";
        const vec = () => (field === "rotation" ? (zone.rotation ??= { x: 0, y: 0, z: 0 }) : zone[field]);
        input.value = String(Number(vec()[axis].toFixed(field === "rotation" ? 2 : 3)));
        input.addEventListener("change", () => {
          const v = Number(input.value);
          if (input.value.trim() === "" || !Number.isFinite(v)) return;
          vec()[axis] = field === "size" ? Math.abs(v) : field === "rotation" ? normalizeDegrees(v) : v;
          void saveZones();
        });
        grid.append(input);
      }
    }
    card.append(head, grid);
    if (zone.mode === "exclude") card.append(subjectRow(zone));
    list.append(card);
  });
}

/**
 * "People were here up to shot N": later shots get what they see through them masked, or, for
 * people who moved, the shots up to that one get them masked.
 */
function subjectRow(zone: Zone): HTMLElement {
  const row = document.createElement("div");
  row.className = "zone-subject";
  const label = document.createElement("label");
  const on = document.createElement("input");
  on.type = "checkbox";
  on.checked = zone.subjectUntil !== undefined;
  on.disabled = !current?.captures.length;
  on.addEventListener("change", () => {
    // The same shot as in the other boxes, when there are any: the people tend to leave together.
    const other = current!.zones.find((z) => z !== zone && z.subjectUntil !== undefined)?.subjectUntil;
    if (on.checked) zone.subjectUntil = other ?? Math.max(...current!.captures.map((c) => c.id));
    else {
      delete zone.subjectUntil;
      delete zone.subjectMoved;
    }
    void saveZones();
  });
  label.append(on, " People were here up to shot");
  label.title = "For people (or anything else) who are gone in the shots taken since. Later shots get masks, so training ignores the pixels that look through where they were";
  const until = document.createElement("input");
  until.type = "number";
  until.min = "1";
  until.step = "1";
  until.disabled = !on.checked;
  until.value = String(zone.subjectUntil ?? "");
  until.addEventListener("change", () => {
    const v = Math.round(Number(until.value));
    if (!(v >= 1)) return;
    zone.subjectUntil = v;
    void saveZones();
  });
  const what = document.createElement("select");
  what.append(new Option("They stayed: keep them", "stayed"), new Option("They moved: leave them out", "moved"));
  what.value = zone.subjectMoved ? "moved" : "stayed";
  what.disabled = !on.checked;
  what.title =
    "Stayed: later shots ignore what they see through them. " +
    "Moved: the shots they are in ignore them, so they don't train as a ghost. Keep this box clear of people who stayed";
  what.addEventListener("change", () => {
    if (what.value === "moved") zone.subjectMoved = true;
    else delete zone.subjectMoved;
    void saveZones();
  });
  const redo = document.createElement("button");
  redo.type = "button";
  redo.textContent = "Update masks";
  redo.title = "Redo all of masks/: after moving the box, and once before training. Captures only mask their own shots";
  redo.disabled = !on.checked;
  redo.addEventListener("click", () => {
    api(`/api/projects/${current!.slug}/masks`, { method: "POST" }).catch((error: unknown) => log((error as Error).message, "error"));
  });
  row.append(label, until, what, redo);
  return row;
}

/** No question asked: the pop-up can put it back. */
function deleteZone(id: number): void {
  const zone = current?.zones.find((z) => z.id === id);
  if (!current || !zone) return;
  const slug = current.slug;
  current.zones = current.zones.filter((z) => z !== zone);
  void saveZones();
  toast(`Deleted the "${zone.mode === "include" ? "Only explore here" : "Keep out"}" box`, "info", {
    label: "Undo",
    run: () => {
      if (current?.slug !== slug) return log("Open the box's project first to put it back", "warn");
      const taken = current.zones.some((z) => z.id === zone.id);
      current.zones.push(taken ? { ...zone, id: Math.max(...current.zones.map((z) => z.id)) + 1 } : zone);
      void saveZones();
    },
  });
}

let coverageTimer: ReturnType<typeof setTimeout> | null = null;
/** The boxes decide which surfaces count: drop the old numbers, and get new ones once the editing pauses. */
function zonesChangedCoverage(): void {
  if (coverageOn) return reloadPreview();
  coverage = null;
  if (preview) preview.directions = null;
  renderStats();
  renderSpot();
  if (coverageTimer) clearTimeout(coverageTimer);
  coverageTimer = setTimeout(() => !job && cloud && !preview?.directions && reloadPreview(), 1000);
}

async function saveZones(): Promise<void> {
  if (!current) return;
  try {
    const result = await api<{ zones: Zone[] }>(`/api/projects/${current.slug}/zones`, {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(current.zones),
    });
    if (faceDrag || gizmo.dragging) return; // letting go saves again
    current.zones = result.zones;
    zonesChangedCoverage();
  } catch (error) {
    log((error as Error).message, "error");
    current = await api<Summary>(`/api/projects/${current.slug}`);
  }
  renderZones();
}

function addZone(mode: Zone["mode"]): void {
  if (!current) return;
  const at = livePose ? { x: livePose[0], y: livePose[1], z: livePose[2] } : { x: 0, y: 0, z: 0 };
  if (!livePose) log("Camera pose unknown; the new box is at the origin", "warn");
  const id = Math.max(0, ...current.zones.map((z) => z.id)) + 1;
  current.zones.push({ id, mode, center: at, size: mode === "include" ? { x: 4, y: 3, z: 4 } : { x: 2, y: 3, z: 0.5 }, rotation: { x: 0, y: 0, z: 0 } });
  $<HTMLDetailsElement>("zones-details").open = true;
  selectedZone = id;
  void saveZones();
}

$("gizmo-move").addEventListener("click", () => setGizmoMode("translate"));
$("gizmo-rotate").addEventListener("click", () => setGizmoMode("rotate"));
$("gizmo-space").addEventListener("click", () => toggleGizmoSpace());
$("gizmo-resize").addEventListener("click", () => setGizmoMode("resize"));
$("gizmo-done").addEventListener("click", () => selectZone(null));
$("station-delete").addEventListener("click", () => void deleteSelectedStation());
$("station-done").addEventListener("click", () => selectStation(null));

async function refreshProjects(selectSlug?: string): Promise<Array<{ slug: string; name: string; captures: number }>> {
  const list = await api<Array<{ slug: string; name: string; captures: number }>>("/api/projects");
  const wanted = selectSlug ?? select.value;
  select.replaceChildren(new Option("No project", ""), ...list.map((p) => new Option(`${p.name} (${p.captures} photos)`, p.slug)));
  if (list.some((p) => p.slug === wanted)) select.value = wanted;
  return list;
}

async function openProject(slug: string, reframe = true): Promise<void> {
  if (slug !== current?.slug) {
    selectedShots.clear();
    lastClickedShot = null;
    selectedZone = null;
    selectedStation = null;
    selectSpot(null);
    coverage = null;
  }
  if (slug !== current?.slug) framedFirstScan = false;
  if (slug !== current?.slug && picking) setPicking(null);
  if (!slug) {
    current = null;
    localStorage.removeItem("world-scan:project");
    applyOrigin(null);
    drawStations([]);
    removeCloud();
    preview = null;
    colourCloud();
  } else {
    current = await api<Summary>(`/api/projects/${slug}`);
    localStorage.setItem("world-scan:project", slug);
    applyOrigin(current);
    drawStations(current.stations);
    await loadPreview(slug, reframe);
  }
  renderStats();
  renderShots();
  renderSettings();
  renderZones();
  renderFloorBar();
  $("settings-status").textContent = "";
  updateButtons();
}

// Live reloads during a job are throttled: the preview can be large.
let reloadTimer: ReturnType<typeof setTimeout> | null = null;
function scheduleReload(): void {
  if (!current) return;
  if (reloadTimer) {
    if (job) return;
    clearTimeout(reloadTimer);
  }
  reloadTimer = setTimeout(
    () => {
      reloadTimer = null;
      reload().catch((e: unknown) => log((e as Error).message, "error"));
    },
    job ? 1500 : 0,
  );
}

async function reload(): Promise<void> {
  if (!current) return;
  const slug = current.slug;
  const next = await api<Summary>(`/api/projects/${slug}`);
  if (current?.slug !== slug) return;
  // Keep the local settings / zones: they may be mid-edit and are saved by their own requests.
  current = { ...next, zones: current.zones, settings: current.settings };
  applyOrigin(current);
  drawStations(current.stations);
  renderStats();
  renderShots();
  await loadPreview(slug, false);
}

function connectEvents(reconnected = false): void {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/events`);
  // Whatever happened while the connection was down was missed.
  ws.onopen = () => reconnected && scheduleReload();
  ws.onmessage = (message) => {
    const event = JSON.parse(String(message.data)) as
      | { type: "log"; level: string; message: string }
      | { type: "job"; job: Job }
      | { type: "project"; slug: string };
    if (event.type === "log") {
      addLog(event.message, event.level);
      if (event.level === "error") {
        jobFailed = true;
        toast(event.message, "error");
      }
    } else if (event.type === "job") setJob(event.job);
    else if (event.slug === current?.slug) scheduleReload();
  };
  ws.onclose = () => setTimeout(() => connectEvents(true), 1500);
}

/** Whether the camera API answers; null until the first check. */
let apiOnline: boolean | null = null;

function showApiStatus(text: string, ok: boolean, title = ""): void {
  const pill = $("api-status");
  pill.textContent = text;
  pill.className = `pill ${ok ? "ok" : "bad"}`;
  pill.title = title;
  if (apiOnline === ok) return;
  apiOnline = ok;
  cameraTag.classList.toggle("offline", !ok);
  for (const o of [...liveMarker.children, liveDrop, liveFoot] as Array<THREE.Mesh | THREE.Line>) (o.material as THREE.MeshBasicMaterial).color.setHex(ok ? LIVE_COLOUR : 0x8b939e);
  updateButtons();
}

async function pollStatus(): Promise<void> {
  try {
    const status = await api<{ apiError: string | null; pose: number[] | null; job: Job }>("/api/status");
    showApiStatus(status.apiError ? "Camera offline" : "Camera online", !status.apiError, status.apiError ?? "");
    if (status.pose) {
      const [x, y, z, pitch, yaw] = status.pose as [number, number, number, number, number];
      const hadPose = livePose !== null;
      livePose = [x, y, z, pitch, yaw];
      if (!hadPose) renderZones();
      showLiveCamera(true);
      liveCamera.position.copy(toThree({ x, y, z }));
      // Unity yaw/pitch (left-handed) to three.js: yaw negated, pitch + = down.
      liveCamera.rotation.set(0, 0, 0);
      liveCamera.rotateY(-(yaw * Math.PI) / 180);
      liveCamera.rotateX(-(pitch * Math.PI) / 180);
    }
  } catch {
    // Server restarting; try again next tick.
    showApiStatus("World Scan server offline", false);
  }
  setTimeout(pollStatus, 500);
}

// --- wiring ---------------------------------------------------------------------

select.addEventListener("change", () => void openProject(select.value).catch((e) => log(String(e), "error")));
$("camera-find").addEventListener("click", focusLiveCamera);
cameraTag.addEventListener("click", focusLiveCamera);

$("create-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = $<HTMLInputElement>("new-name");
  try {
    const created = await post<Summary>("/api/projects", { name: input.value });
    input.value = "";
    await refreshProjects(created.slug);
    await openProject(created.slug);
  } catch (error) {
    log((error as Error).message, "error");
  }
});

function action(id: string, path: () => string): void {
  $(id).addEventListener("click", async () => {
    if (!current) return;
    try {
      await post(path());
    } catch (error) {
      log((error as Error).message, "error");
    }
  });
}
action("btn-360", () => `/api/projects/${current!.slug}/capture-360`);
action("btn-single", () => `/api/projects/${current!.slug}/capture-single`);
action("btn-skybox", () => `/api/projects/${current!.slug}/skybox`);
action("btn-explore", () => `/api/projects/${current!.slug}/explore`);
action("btn-rebuild", () => `/api/projects/${current!.slug}/rebuild`);
$("btn-stop").addEventListener("click", async () => {
  stopping = true;
  updateButtons();
  try {
    await post("/api/stop");
  } catch (error) {
    stopping = false;
    updateButtons();
    log((error as Error).message, "error");
  }
});

$("btn-select-all").addEventListener("click", () => {
  for (const shot of current?.captures ?? []) selectedShots.add(shot.id);
  renderShots();
});
$("btn-select-none").addEventListener("click", () => {
  selectedShots.clear();
  renderShots();
});
$("btn-delete-selected").addEventListener("click", () => void deleteShots({ ids: [...selectedShots] }, selectedShots.size));
$("btn-delete-all").addEventListener("click", () => void deleteShots({ all: true }, current?.captures.length ?? 0));

$("btn-reset-settings").addEventListener("click", async () => {
  if (!current || !confirm(`Reset all settings of "${current.name}" to the defaults?`)) return;
  try {
    const result = await post<{ settings: Settings; needsRebuild: boolean }>(`/api/projects/${current.slug}/settings/reset`);
    current.settings = result.settings;
    renderSettings();
    exploreSettingsChanged();
    settingsStatus(result.needsRebuild && current.captures.length ? "Defaults restored · press Rebuild cloud to apply them to existing shots" : "Defaults restored", "ok");
  } catch (error) {
    log((error as Error).message, "error");
  }
});
$("btn-zone-include").addEventListener("click", () => addZone("include"));
$("btn-zone-exclude").addEventListener("click", () => addZone("exclude"));

updateButtons();
connectEvents();
void pollStatus();
void refreshProjects().then(() => {
  const saved = localStorage.getItem("world-scan:project");
  if (saved && [...select.options].some((o) => o.value === saved)) {
    select.value = saved;
    void openProject(saved).catch((e) => log(String(e), "error"));
  }
});
