// Chooses the colours Lidar Mode is shown in. A world with strong colour grading merges many of
// the normal ones; the HUD shader's soft colours survive that better, and are worse elsewhere.
// Both decode the same way, from the codebook in the photo.
import { lidarAmbiguousFraction, type RgbImage } from "../../extract-frames-to-colmap.ts";
import { getParameter, setParameter } from "./api.ts";

/** A toggle that is in no menu. Avatars with an older HUD don't have it. */
const SOFT_COLOURS = "/avatar/parameters/CameraDataHUD_SoftColours";
const SETTLE_MILLISECONDS = 600; // as for the other HUD toggles
/** With no more merged colours than this, the normal ones are kept without trying the others. */
const FINE_FRACTION = 0.02;

/** Whether soft colours are on; undefined when the avatar has no such toggle. */
export async function getSoftColours(): Promise<boolean | undefined> {
  try {
    const value = await getParameter<unknown>(SOFT_COLOURS);
    const on = Array.isArray(value) ? value[0] : value;
    return typeof on === "boolean" ? on : undefined;
  } catch {
    return undefined;
  }
}

export async function setSoftColours(on: boolean): Promise<void> {
  await setParameter(SOFT_COLOURS, on);
}

/**
 * Leaves on whichever colours the world's grading merges fewer of, going by a photo with each.
 * Lidar Mode has to be on. `soft` is what getSoftColours said; the caller puts that back.
 * Photos decode with either, so a failure here is only logged.
 */
export async function chooseLidarColours(
  soft: boolean,
  shoot: () => Promise<RgbImage | null>,
  log: (message: string) => void,
  settle = SETTLE_MILLISECONDS,
): Promise<void> {
  const use = async (on: boolean): Promise<void> => {
    if (on === soft) return;
    await setSoftColours(on);
    soft = on;
    await Bun.sleep(settle);
  };
  const merged = async (on: boolean): Promise<number | null> => {
    await use(on);
    const image = await shoot();
    return image && lidarAmbiguousFraction(image);
  };
  const percent = (v: number | null) => (v === null ? "no photo" : `${(v * 100).toFixed(0)}%`);
  try {
    const normal = await merged(false);
    if (normal === null || normal <= FINE_FRACTION) return;
    const softened = await merged(true);
    const better = softened !== null && softened < normal;
    if (!better) await use(false);
    log(`This world's colour grading merges Lidar colours: ${percent(normal)} of the normal ones, ${percent(softened)} of the soft ones. Using the ${better ? "soft" : "normal"} ones`);
  } catch (error) {
    log(`Could not choose the Lidar colours: ${error instanceof Error ? error.message : String(error)}`);
  }
}
