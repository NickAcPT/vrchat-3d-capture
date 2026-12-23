// Keeps what a capture based its decisions on, to find out afterwards why someone was missed or
// a camera went where it did: the photos it measured from, what was found in each, the poses it
// planned, and the log. In memory until the photos are taken, about 25 MB per photo at 4K.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { UserCameraPose } from "../capture-path-with-usercamera-pose";
import type { RgbImage } from "../extract-frames-to-colmap";

/** Photos kept that were not taken where they should have been. */
const MAX_REJECTED = 6;
const WRITERS = 3;

type Photo = { name: string; pose: UserCameraPose; at: number; problem?: string; image: RgbImage };

export class CaptureDebug {
  /** Written to capture.json as it is. */
  readonly data: Record<string, unknown> = {};
  private readonly startedAt = new Date().toISOString();
  private readonly started = performance.now();
  private readonly lines: { at: number; message: string }[] = [];
  private photos: Photo[] = [];
  private rejected = 0;

  private now(): number {
    return Math.round(performance.now() - this.started);
  }

  /** `log` that also keeps what is logged. */
  logTo(log: (message: string) => void): (message: string) => void {
    return (message) => {
      this.lines.push({ at: this.now(), message });
      log(message);
    };
  }

  get hasPhotos(): boolean {
    return this.photos.length > 0;
  }

  photo(kind: string, pose: UserCameraPose, image: RgbImage, problem?: string): void {
    if (problem !== undefined && ++this.rejected > MAX_REJECTED) return;
    const number = String(this.photos.length + 1).padStart(2, "0");
    this.photos.push({ name: `${number}-${kind}${problem === undefined ? "" : "-rejected"}.png`, pose, at: this.now(), problem, image });
  }

  /** Writes it all to `dir`. Never throws: a capture must not fail over this. */
  async save(dir: string, log: (message: string) => void): Promise<void> {
    try {
      mkdirSync(dir, { recursive: true });
      const photos = this.photos.map(({ image: _, ...rest }) => rest);
      writeFileSync(join(dir, "capture.json"), `${JSON.stringify({ startedAt: this.startedAt, ...this.data, photos, log: this.lines }, null, 1)}\n`);
      const left = this.photos;
      this.photos = [];
      const worker = async (): Promise<void> => {
        for (let photo = left.shift(); photo; photo = left.shift()) await writePng(join(dir, photo.name), photo.image);
      };
      await Promise.all(Array.from({ length: WRITERS }, worker));
    } catch (error) {
      log(`Could not save the debug information: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
}

async function writePng(path: string, { data, width, height }: RgbImage): Promise<void> {
  const proc = Bun.spawn(
    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${width}x${height}`, "-i", "pipe:0", "-frames:v", "1", "-update", "1", path],
    { stdin: data, stdout: "ignore", stderr: "pipe" },
  );
  const [problem, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
  if (code !== 0) throw new Error(`ffmpeg failed writing ${path}: ${problem.trim()}`);
}
