# world-scan

3D scans of VRChat worlds using the Camera Data HUD's **Lidar Mode**. Each project
is a normal COLMAP workspace in `<scans folder>\<slug>`, laid out like
`extract-frames-to-colmap.ts --lidar` output, plus a point cloud built from the
captured depth and normals.

## Run

```powershell
cd world-scan
bun install
bun start            # http://localhost:3210
```

Needs the User Camera Pose API on http://localhost:3000 (`USERCAMERA_API` to
change), ffmpeg on PATH, and the avatar with the Camera Data HUD loaded.
Flags: `--port <n>`, `--root <dir>` (or `PORT`, `WORLD_SCAN_ROOT`).

The scans folder is `--root`, else `WORLD_SCAN_ROOT`, else `world-scan\world-scans`.
To set it once, copy `.env.example` to `.env` (git-ignored) and set
`WORLD_SCAN_ROOT` there; Bun reads `.env` when run from this folder.

## What it does

For every job it turns on these avatar toggles over OSC (looked up in the
OSCQuery tree, so the `VFxxx_` prefix doesn't matter), then restores them and
the camera pose afterwards:

- `Camera_Data_HUD/Toggle`
- `Camera_Data_HUD/Lidar_Mode`
- `Camera_Data_HUD/Hide_Self_in_Camera_(Local)` (left alone, and not needed on
  the avatar, with *Don't turn on Hide Self during jobs* in Settings → Avatar)

- **360° here**: a full-sphere set of photos from the camera's current position
  (rings of yaw at several pitches plus straight up/down, spaced from the real
  field of view; about 35 photos at 30% overlap).
- **Single photo**: one Lidar capture at the camera's current pose.
- **Skybox**: 14 plain photos (HUD and Lidar Mode turned off) at Zoom 20
  (~89° vertical) from *Shoot from* in Settings → Skybox (default Unity
  (0, 0, 5000), far enough out that the world isn't drawn), stitched into
  `skybox-equirectangular.png` (*Panorama width*, default 4096×2048). It is in
  the scan's own frame: the centre column looks along Unity +Z, right is +X,
  the top row is straight up. That is the frame of the COLMAP output, so
  `../apply-skybox-mask.ts` lines it up with the scan at sky yaw/pitch/roll 0.
  The faces are kept in `skybox/`. It adds no shots, leaves the cloud and
  COLMAP files alone, and never shoots HDR brackets (no EXR). The camera's
  Exposure is left as it is, so the sky matches the scan's images; the pose,
  the other camera settings it pins and the HUD toggles are put back.
  Each 360 is shot at every height in *Heights* (default 0, -0.5, +0.5 m from
  the station). A height that would put the camera (plus its up/down parallax
  shots) through a seen surface or into a keep-out box is shortened to stop
  short of it; if there's no room that way it goes the other way or half as
  far, so every station gets several heights whenever there's any room.
- **Explore (experimental)**: keeps a coarse 3D grid of seen surfaces and
  seen-through free space, then repeatedly picks a known-free spot near an
  existing station that would see the most unexplored space, and does a 360
  there. Each surface cell within *Track viewing angles within* (5 m) also
  records which of 26 directions (~45° apart) it has been seen from, and a spot
  that would see nearby surfaces from a new direction scores *Gain per surface
  seen from a new angle* (4) per cell, so Explore keeps adding viewpoints on
  already-seen areas instead of stopping once nothing is unknown. Spots far out
  in open space are scored down (*Stay within this of surfaces*), so it works
  along walls and objects. Space maps saved before angles were tracked are
  rebuilt from the captures when the project is opened.
- **Explore strategy: Parallax (per shot)** (experimental, *Strategy* in the
  Explore settings; the default for new projects): instead of full 360s at stations, plans every shot on its
  own for 3DGS: where, how high and which way. Each round it samples
  *Parallax: spots tried per round* (300) spots from reachable space: seen
  free space connected to a station you placed (or a 360 station), with a
  seen floor under every cell of the way no further down than the highest
  *Parallax: heights above floor*. Space seen out of a window or over an edge
  into a world's void has no floor, so it is never planned into (planned
  shots don't extend this space themselves; it is recomputed each round from
  the latest map). Each spot is lifted to every *Parallax: heights above
  floor* (0.4, 1.0, 1.6, 2.3 m, kept *Clearance from surfaces* under any
  ceiling seen within that distance), traces ~800 rays from each and picks the
  camera direction whose frustum sees the most unexplored space (up to 1 m
  into it per ray) and nearby surfaces from a direction bin they haven't
  been seen from (worth a third once seen from *directions per surface
  before it counts less*, 5). *Shots planned per round* (12) are picked
  greedily, each re-scored against what the earlier picks will see, so they
  spread over positions and heights instead of re-seeing the same angles.
  The round is shot, the space map updated, and the next round planned,
  until *Parallax: shots per run* (240) or no shot reaches *stop below gain
  per shot* (20). With no stations yet it starts with one 360. Each round is
  one station (no height rings in the viewer; its shots are the dots). A
  view whose frame has no HUD isn't planned again. Zones and *Max distance
  from start* still apply. In `parallax.sim.test.ts` (a ray-cast furnished
  room floating in a void, with a window onto it; 160 shots) no shot leaves
  the room, and it sees 57%
  more surface cells up close than 360 stations, and 5× as many from 3+
  directions.
- **Explore zones**: optional boxes. "Only explore here" boxes limit Explore's
  stations (and what counts as unexplored) to their insides; "Keep out" boxes
  act as walls (no stations, paths or gain rays through them). Boxes can be
  rotated about all three axes (*Rot °*: Euler degrees, the same as Unity's
  Transform rotation, so values can be copied across). Edited in the
  sidebar or in the viewer: click a box (or its card) to select it. Each face
  has a square handle: drag it to move just that face (Shift: both sides at
  once; Ctrl: 10 cm steps). W shows the move arrows, E the rotation rings
  (Ctrl: 15° steps), R hides both to leave only the handles; X switches the
  arrows and rings between the box's own axes (Local, the default) and the
  world's. Esc deselects (or cancels a handle drag). Zones saved with only a
  turn about Y load as that Y rotation. Clicking where boxes
  overlap picks the smallest, again to cycle. Saved per project when you let
  go, and re-read before every station so you can change them mid-run.

- **HDR (off by default)**: shoots every pose at each exposure in *Brackets*
  (default −2, 0, +2 EV, relative to the camera's Exposure when the job
  starts) and merges them into `images_hdr/frame_NNNNNN.exr`. EV 0 is shot
  first and is still the source of pose, depth, normals and `images/*.png`;
  the other brackets only add their RGB. `/usercamera/Exposure` scales linear
  light by exactly 2^EV before the 8-bit sRGB encode, so each bracket is
  decoded to linear, divided by 2^EV and blended (clipped and near-black
  pixels left out). The EXR is half-float, **scene-linear Rec.709 / sRGB
  primaries, D65** (tagged with chromaticities), in EV 0 units: shown with a
  normal sRGB view transform it matches the EV 0 PNG, and highlights that
  clipped at EV 0 go above 1.0. A bracket whose brightness doesn't match its
  EV (the change didn't apply, or the camera clamped it) fails the shot and
  it is retried. The Exposure is restored when the job ends.

The viewer shows the scene relative to the *COLMAP origin* (the axes and, with
*First shot* or a picked floor, the grid mark (0, 0, 0)); zone and station
values stay in Unity coordinates. Double-click a point to centre the view on it
(F frames everything). When the origin or floor moves, the view follows the
grid up and down (and the scene sideways), so a grid you were looking at stays
in view.

**Set floor** (bottom right of the viewer), then click a point on the floor:
its height becomes Y 0 of the COLMAP output in every *COLMAP origin* mode (the
mode still sets X/Z). The height is the median of the up-facing points within
30 cm sideways and 15 cm up or down of the picked one (the point's own height
when there are fewer than 5). The COLMAP files are rewritten at once (or when
the running job ends). *Clear floor* goes back to the mode's own Y 0.

Settings save as soon as a field changes. Most apply to a running job from its
next shot/station; point-cloud and space-grid settings wait for the job to end.
New defaults only apply to new projects; *Reset to defaults* updates an
existing one.

Each capture is decoded with `../extract-frames-to-colmap.ts`
(`decodeLidarFrame`, `decodeFrameMetadataStrip`), so pose and intrinsics come
from the frame's own metadata strip. A frame that wasn't taken at the
requested pose is retried, then the job stops. A frame without the HUD (the
avatar was culled out of the camera's view) is skipped.

Frames are fetched uncompressed (`/usercamera/capture?format=pam`) and handed to the
decode worker in memory, so no PNG is encoded by the API or decoded by ffmpeg per shot.
PNGs are only written for *Keep raw* (`raw/`) and for rejected frames (`raw/rejected/`),
in the worker. This needs a User Camera Pose API with `format=pam`.

## Output (`<scans folder>\<slug>`)

| Path | Contents |
|---|---|
| `images/frame_NNNNNN.png` | RGB quadrant; *Image format* can make new shots `.jpg` (q≈95, 4:4:4, lossy, ~20× smaller; no WebP, since Spirula Studio can't train on it) |
| `images_hdr/frame_NNNNNN.exr` | HDR mode: merged brackets, linear Rec.709, EV 0 = 1.0 white |
| `depths/` | 16-bit PNG, 0 = no surface/unreadable. *depths/ format*: **LichtFeld** (default, inverse depth, as `extract-frames-to-colmap.ts --lidar`) or **Spirula** (linear z-depth, `v / 65535 * png16_linear_scale` m, scale = the frame's 99.9th-percentile depth; set `input_depth_is_ray_depth = false`). Changing it rewrites every shot's `depths/` from `depth_m/` as a job (or `bun src/cli.ts rewrite-depths <slug>`); per-frame scales in `depth_m/scales.json` |
| `depth_m/frame_NNNNNN.npy.zst` | float32 metres (inf = no surface, NaN = unreadable), a standard `.npy` compressed with zstd: ~40× smaller, lossless. Python: `np.load(io.BytesIO(zstandard.ZstdDecompressor().decompress(path.read_bytes())))`. Older shots' plain `.npy` still read; `bun src/cli.ts compress-depths <slug>` converts them (each original deleted only after its copy reads back identical) |
| `normals/` | same format as `extract-frames-to-colmap.ts --lidar` |
| `masks/frame_NNNNNN.png` | *Sky masks*: 8-bit, black where depth is infinite (no surface), white elsewhere; unreadable pixels take the nearest readable one, like `make-depth-masks.py` |
| `cameras.txt`, `images.txt` | COLMAP, same conventions as the extractor. *COLMAP origin* sets (0, 0, 0): **first shot** (default; its X/Z; Y 0 is the floor under it: the highest up-facing surface in the point cloud within 0.5 m sideways and 3 m below, so a table right under it counts; the first shot's camera height when none is found), **camera centroid** (as the extractor: centroid in X/Z, lowest camera at Y 0), or **Unity world**; a picked floor replaces Y 0 in all three. Changing it rewrites the COLMAP files; the log says where the origin ended up |
| `points3D.txt`, `points3D.ply` | voxel-averaged cloud from all depth maps (PLY has normals) |
| `<slug>.decoded.json` | per-frame poses |
| `skybox-equirectangular.png`, `skybox/` | *Skybox*: the stitched panorama (8-bit sRGB PNG) and the 14 faces it was made from |
| `world-scan.json`, `.world-scan/` | project state, cloud and space-map snapshots |

`bun src/cli.ts rebuild <slug>` rebuilds the cloud and COLMAP files from the
saved captures (after changing point-cloud settings).

## Limitation: HUD culling

The HUD is a mesh on the avatar. When the avatar's bounds are outside the
camera's view, Unity doesn't draw it and the frame has no strip, depth or
normals. Those shots are skipped, so 360s away from the avatar (and most of
Explore) need the HUD renderer's bounds made large enough that it is never
culled.
