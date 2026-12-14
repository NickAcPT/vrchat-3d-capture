// Command-line flags shared by the server and CLI: --root <dir>, --port <n>.
import { join } from "node:path";

function flag(name: string): string | undefined {
  const i = Bun.argv.indexOf(`--${name}`);
  return i >= 0 ? Bun.argv[i + 1] : undefined;
}

export const ROOT_FLAG = flag("root");
export const PORT_FLAG = flag("port");

/** Where scans go when neither --root nor WORLD_SCAN_ROOT is set: world-scan/world-scans/. */
const DEFAULT_SCANS_ROOT = join(import.meta.dir, "..", "world-scans");

/**
 * Where scan projects are saved: --root, else WORLD_SCAN_ROOT (Bun reads it from
 * world-scan/.env, which is git-ignored; see .env.example), else world-scan/world-scans/.
 */
export function scansRoot(rootFlag = ROOT_FLAG): string {
  return rootFlag ?? process.env.WORLD_SCAN_ROOT ?? DEFAULT_SCANS_ROOT;
}
