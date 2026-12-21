// Keeps the avatar's "Extras/3D Capture Rig/Connected" toggle on while running, and
// acts on its buttons, then turns them back off (Capture once the photos are taken):
//   Capture       photos all around who the camera is aimed at and anyone close to them (or
//                 you, if it sees nobody), from as far away as the camera is and closer, saved
//                 as a world-scan project named rig-<date>-<time>
//   Set Center    optional: the camera's position is where to capture, whoever is there,
//                 wherever the camera is aimed. Press again without moving it to undo
//
//   bun capture-rig-listener.ts [--root <scans folder>] [--exit-with-parent]
//
// --exit-with-parent stops it when what started it exits. SteamVR needs that: Steam counts
// SteamVR as running, and will not start it again, until everything it started is gone too.
import { join } from "node:path";
import { parseEnv } from "node:util";
import { captureOrbit } from "./capture-rig/orbit";
import { onParentExit } from "./capture-rig/parent-process";
import type { Vec3 } from "./extract-frames-to-colmap";
import { API_BASE_URL, getOscTree, getPose, setParameter } from "./world-scan/src/api";

// Scans go where world-scan puts them: --root, else WORLD_SCAN_ROOT, else world-scan/world-scans/.
// Bun only reads world-scan/.env when run from that folder, so get it from there.
const worldScanEnv = Bun.file(join(import.meta.dir, "world-scan", ".env"));
if (await worldScanEnv.exists()) {
  const { WORLD_SCAN_ROOT } = parseEnv(await worldScanEnv.text());
  if (WORLD_SCAN_ROOT) process.env.WORLD_SCAN_ROOT ??= WORLD_SCAN_ROOT;
}

// Toggles with a VRCFury global parameter have a fixed name. The others get
// VF<number>_<menu path>, whose number can change with every avatar build.
const MENUS = {
  connected: { label: "Connected", pattern: /^\/avatar\/parameters\/(3dCaptureRig_Connected|VF\d+_Extras\/3D_Capture_Rig\/Connected)$/ },
  setCenter: { label: "Set Center", pattern: /^\/avatar\/parameters\/(3dCaptureRig_SetCenter|VF\d+_Extras\/3D_Capture_Rig\/Set_Center)$/ },
  capture: { label: "Capture", pattern: /^\/avatar\/parameters\/(3dCaptureRig_Capture|VF\d+_Extras\/3D_Capture_Rig\/Capture)$/ },
} as const;
type Menu = keyof typeof MENUS;
type Button = Exclude<Menu, "connected">;
/** Set Center is optional: an avatar without it is always the center itself. */
type MenuPaths = Record<Exclude<Menu, "setCenter">, string> & { setCenter?: string };

type LiveOscEvent =
  | { type: "snapshot"; t: number; values: Record<string, unknown> }
  | { type: "message"; t: number; address: string; value: unknown };

const RETRY_MILLISECONDS = 2000;
// VRChat sends every change twice, a frame or so apart. Writing the parameter in between
// makes the second copy look like a new press, so wait for it first.
const RESET_DELAY_MILLISECONDS = 100;
const SAME_PLACE_METERS = 0.01;

// Something that starts this by itself, like SteamVR, may not stop it, so it may already be
// running. Two would each take every capture. Holding a port is a lock that a crash releases.
const SINGLE_INSTANCE_PORT = 39573;
try {
  Bun.listen({ hostname: "127.0.0.1", port: SINGLE_INSTANCE_PORT, exclusive: true, socket: { data() {} } });
} catch {
  console.error("capture-rig-listener is already running");
  process.exit(1);
}

let stopping = false;

function log(message: string): void {
  console.log(`[${new Date().toLocaleTimeString()}] ${message}`);
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function boolParameterPaths(node: unknown): string[] {
  if (node === null || typeof node !== "object") return [];
  const { FULL_PATH, TYPE, CONTENTS } = node as { FULL_PATH?: unknown; TYPE?: unknown; CONTENTS?: object };
  const own = typeof FULL_PATH === "string" && (TYPE === "T" || TYPE === "F") ? [FULL_PATH] : [];
  return [...own, ...Object.values(CONTENTS ?? {}).flatMap(boolParameterPaths)];
}

async function findMenuPaths(): Promise<MenuPaths> {
  const paths = boolParameterPaths(await getOscTree());
  const matching = (menu: Menu) => paths.filter((path) => MENUS[menu].pattern.test(path));
  const find = (menu: Menu): string => {
    const { label } = MENUS[menu];
    const matches = matching(menu);
    if (matches.length !== 1) {
      throw new Error(`Expected one "3D Capture Rig/${label}" parameter, found ${matches.length}. Is the avatar with the rig loaded?`);
    }
    return matches[0]!;
  };
  const setCenter = matching("setCenter").length ? { setCenter: find("setCenter") } : {};
  return { connected: find("connected"), ...setCenter, capture: find("capture") };
}

async function set(menu: Menu, path: string, value: boolean): Promise<void> {
  try {
    await setParameter(path, value);
  } catch (error) {
    log(`Could not turn ${MENUS[menu].label} ${value ? "on" : "off"}: ${errorText(error)}`);
  }
}

let center: Vec3 | undefined; // from Set Center; undefined = who the camera is aimed at
let capturing: Promise<void> | undefined;
const saving = new Set<Promise<void>>();
const abort = new AbortController();

async function cameraPosition(): Promise<Vec3> {
  // On desktop the camera closes while the expressions menu is open, so it is normally closed
  // when a button is pressed. Its last position is still there, and is the one that is meant.
  const [x, y, z, ...rotation] = await getPose();
  if ([x, y, z, ...rotation].every((v) => v === 0)) throw new Error("no camera position yet; open the camera and move it a little");
  return { x, y, z };
}

function formatPosition(p: Vec3): string {
  return [p.x, p.y, p.z].map((v) => v.toFixed(2)).join(", ");
}

async function capture(): Promise<void> {
  const { saved } = await captureOrbit(center, abort.signal, log);
  const task = saved.catch((error: unknown) => log(`Saving failed: ${errorText(error)}`)).finally(() => saving.delete(task));
  saving.add(task);
}

const BUTTONS: Record<Button, () => Promise<void>> = {
  async setCenter() {
    const position = await cameraPosition();
    if (center && Math.hypot(position.x - center.x, position.y - center.y, position.z - center.z) < SAME_PLACE_METERS) {
      center = undefined;
      log("Center cleared: captures are of who the camera is aimed at");
    } else {
      center = position;
      log(`Center set to ${formatPosition(center)} (press again without moving the camera to clear it)`);
    }
  },
  async capture() {
    capturing = capture().finally(() => (capturing = undefined));
    await capturing;
  },
};

async function press(button: Button): Promise<void> {
  const { label } = MENUS[button];
  log(`${label} pressed`);
  // The camera is being moved along the path: its position means nothing now.
  if (capturing && button !== "capture") return log(`${label} ignored: capturing`);
  try {
    await BUTTONS[button]();
  } catch (error) {
    log(`${label} failed: ${errorText(error)}`);
  }
}

/** Opens a live OSC WebSocket for just the parameter at `path`. */
function openParameterSocket(path: string): WebSocket {
  const url = new URL(`/osc/ws/${path.slice(1).split("/").map(encodeURIComponent).join("/")}`, API_BASE_URL);
  url.protocol = url.protocol.replace("http", "ws");
  return new WebSocket(url);
}

/**
 * Turns a button back off. Capture stays on for as long as it takes, the others only until
 * VRChat's second copy of the press has come in (see RESET_DELAY_MILLISECONDS).
 */
async function pressAndRelease(button: Button): Promise<void> {
  if (button === "capture" && capturing) return log("Capture ignored: already capturing"); // that one turns it off
  const pressed = press(button);
  await Bun.sleep(RESET_DELAY_MILLISECONDS);
  if (button === "capture") await pressed;
  // Looked up now: a capture can outlast a reconnect, or the avatar.
  const path = currentPaths?.[button];
  if (!stopping && path) await set(button, path, false);
}

/** Watches the toggles until a connection closes or the avatar changes; resolves to the reason. */
function listen(paths: MenuPaths): Promise<string> {
  return new Promise((resolve) => {
    const sockets: WebSocket[] = [];
    let finished = false;
    const finish = (reason: string): void => {
      if (finished) return;
      finished = true;
      resolve(reason);
      for (const socket of sockets) socket.close();
    };
    const subscribe = (path: string, onEvent: (event: LiveOscEvent) => void): void => {
      const socket = openParameterSocket(path);
      sockets.push(socket);
      socket.onmessage = ({ data }) => {
        if (!finished && !stopping) onEvent(JSON.parse(String(data)) as LiveOscEvent);
      };
      socket.onclose = () => finish("Live OSC connection closed");
    };

    for (const menu of Object.keys(paths) as Menu[]) {
      const path = paths[menu]!; // only the menus that were found are keys
      const { label } = MENUS[menu];
      const wanted = menu === "connected";
      let current: boolean | undefined;

      subscribe(path, (event) => {
        const fromSnapshot = event.type === "snapshot";
        const value = (fromSnapshot ? event.values[path] : event.value) === true;
        if (value === current) return;
        current = value;

        if (value === wanted) {
          if (menu === "connected") log("Connected is on");
          return;
        }
        if (menu === "connected") {
          if (!fromSnapshot) log("Connected was turned off, turning it back on");
        } else if (menu === "capture" && capturing) {
          return; // Reconnected during a capture, which turns it off when done.
        } else if (fromSnapshot) {
          // Left on from before we were listening, not a press.
          log(`${label} was already on, turning it off`);
        } else {
          void pressAndRelease(menu);
          return;
        }
        setTimeout(() => {
          if (!finished && !stopping && current !== wanted) void set(menu, path, wanted);
        }, RESET_DELAY_MILLISECONDS);
      });
    }

    // Another avatar has other parameters, possibly under other names: look them up again.
    subscribe("/avatar/change", (event) => {
      if (event.type === "message") finish("Avatar changed");
    });
  });
}

async function stop(): Promise<void> {
  if (stopping) process.exit(1); // Second Ctrl+C: do not wait.
  stopping = true;
  abort.abort();
  if (currentPaths !== undefined) {
    log("Stopping, turning Connected off");
    await set("connected", currentPaths.connected, false);
  }
  // Let a running capture put the camera back, and its photos finish saving.
  await capturing?.catch(() => {});
  if (currentPaths !== undefined) await set("capture", currentPaths.capture, false);
  if (saving.size) log("Waiting for photos to finish saving (Ctrl+C again to quit now)");
  await Promise.all(saving);
  process.exit(0);
}

let currentPaths: MenuPaths | undefined;
process.on("SIGINT", () => void stop());
process.on("SIGTERM", () => void stop());
if (process.argv.includes("--exit-with-parent")) {
  onParentExit(() => {
    if (!stopping) void stop();
  });
}

let lastProblem: string | undefined;
while (!stopping) {
  try {
    currentPaths = await findMenuPaths();
    lastProblem = undefined;
    for (const menu of Object.keys(currentPaths) as Menu[]) log(`${MENUS[menu].label}: ${currentPaths[menu]}`);
    log(`${await listen(currentPaths)}, looking the parameters up again`);
  } catch (error) {
    const problem = errorText(error);
    if (problem !== lastProblem) log(`${problem} Retrying...`);
    lastProblem = problem;
  }
  await Bun.sleep(RETRY_MILLISECONDS);
}
