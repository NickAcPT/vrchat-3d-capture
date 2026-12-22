# world-scan

Scans VRChat worlds in 3D with the Camera Data HUD's **Lidar Mode**, from a
browser UI. Each project is a COLMAP workspace in `<scans folder>\<slug>`, laid
out like the output of `extract-frames-to-colmap.ts --lidar`, plus a point cloud
built from the captured depth and normals.

## Run

```powershell
cd world-scan
bun install
bun start            # http://localhost:3210
```

You need:

- the User Camera Pose API on http://localhost:3000 (set `USERCAMERA_API` to
  change it), with `format=pam` support;
- ffmpeg on PATH;
- the avatar with the Camera Data HUD loaded in VRChat.

Flags: `--port <n>` (or `PORT`) and `--root <dir>`.

The scans folder is `--root`, else `WORLD_SCAN_ROOT`, else `world-scan\world-scans`.
To set it once, copy `.env.example` to `.env` (git-ignored) and set
`WORLD_SCAN_ROOT`. Bun reads `.env` when you run it from this folder.

## Avatar toggles

Each job turns these on over OSC, then puts them and the camera pose back when
it ends. They are found in the OSCQuery tree by suffix, so the `VFxxx_` prefix
doesn't matter.

- `Camera_Data_HUD/Toggle`
- `Camera_Data_HUD/Lidar_Mode`
- `Camera_Data_HUD/Hide_Self_in_Camera_(Local)`. With *Don't turn on Hide Self
  during jobs* (Settings → Avatar) it is left alone and the avatar doesn't need it.
- `CameraDataHUD_SoftColours`, optional and in no menu: shows Lidar Mode in duller
  colours. Where a world's colour grading merges some of the normal ones, a job
  takes a photo with each at the start and uses the better.

## Jobs

### 360° here

A full sphere of photos from the camera's current position: rings of yaw at
several pitches, plus straight up and down, spaced from the real field of view
(about 35 photos at 30% overlap).

Each 360 is shot at every height in *Heights* (default 0, −0.5 and +0.5 m from
the station). If a height would put the camera, or its up/down parallax shots,
through a seen surface or into a keep-out box, it is shortened. If there is no
room that way, it goes the other way or half as far. So a station gets several
heights whenever there is any room.

### Single photo

One Lidar capture at the camera's current pose.

### Skybox

14 plain photos (HUD and Lidar Mode off) at Zoom 20 (about 89° vertical), shot
from *Shoot from* in Settings → Skybox. The default is Unity (0, 0, 5000), far
enough out that the world isn't drawn. They are stitched into
`skybox-equirectangular.png` (*Panorama width*, default 4096×2048), and the
faces are kept in `skybox/`.

The panorama is in the scan's own frame: the centre column looks along Unity
+Z, right is +X and the top row is straight up. That is the frame of the COLMAP
output, so `../apply-skybox-mask.ts` lines it up with the scan at sky
yaw/pitch/roll 0.

A Skybox job adds no shots, leaves the cloud and COLMAP files alone, and never
shoots HDR brackets. It leaves the camera's Exposure as it is, so the sky
matches the scan's images. The pose, the other camera settings it pins and the
HUD toggles are put back.

### Explore (experimental)

Explore keeps a coarse 3D grid of seen surfaces and seen-through free space. It
keeps picking a known-free spot near an existing station that would see the
most unexplored space, and does a 360 there.

It also keeps adding viewpoints on areas it has already seen. Each surface cell
within *Track viewing angles within* (5 m) records which of 26 directions (about
45° apart) it has been seen from. A spot that would see a nearby surface from a
new direction scores *Gain per surface seen from a new angle* (4) per cell.

Spots far out in open space score lower (*Stay within this of surfaces*), so it
works along walls and objects. Space maps saved before angles were tracked are
rebuilt from the captures when the project is opened.

### Explore strategy: Parallax (per shot)

Experimental, and the default *Strategy* for new projects. Instead of full 360s
at stations, it plans every shot on its own for 3DGS: where, how high and which
way to look.

Each round:

1. It samples *Camera spots tried per plan* (300) spots from reachable
   space. That is seen free space connected to a station you placed (or a 360
   station), with a seen floor under every cell of the way, no lower than the
   highest *Camera heights above floor*. Space seen out of a window or over
   an edge into the world's void has no floor, so it is never planned into.
   With an *Only explore here* box, no floor is needed: the camera may fly
   anywhere in the box that is connected to a station in it, such as up beside a
   tall building's walls. Half of the spots are then picked in the air.
   Reachable space is recomputed each round from the latest map; planned shots
   don't extend it themselves.
2. It lifts each spot over a floor to every *Camera heights above floor* (0.4, 1.0, 1.6
   and 2.3 m), staying *Clearance from surfaces* below any ceiling seen within
   that distance.
3. From each, it traces about 800 rays and picks the direction whose view sees
   the most. That counts unexplored space (up to 1 m into it per ray) and nearby
   surfaces seen from a direction they haven't been seen from yet. The
   weakest surfaces go first: a new direction counts double while a surface has
   less than half of *Directions a surface needs* (5), then 0.6, and 0.35 once it
   has them all.
4. It picks *Shots planned per round* (12) greedily, scoring each against what
   the earlier picks will already see, so the shots spread over positions and
   heights.
5. It shoots the round and updates the space map.

It stops after *Parallax: shots per run* (240), or when no shot reaches *stop
below gain per shot* (20). With no stations yet, it starts with one 360. Each
round is one station: the viewer shows no height rings for it, and its shots
are the dots. A view whose frame had no HUD isn't planned again. Zones and
*Max distance from start* still apply.

`parallax.sim.test.ts` runs it in a ray-cast furnished room floating in a void,
with a window onto it (160 shots). No shot leaves the room. It sees 57% more
surface cells up close than 360 stations do, and 5× as many from 3 or more
directions.

### Shoot this better

Photographs one spot from directions it hasn't been seen from.

1. Press **B** and click a surface, or just click one in the *Coverage* view.
   The sphere shows which surfaces count (*Size of the spot*, 1 m radius).
2. Press *Shoot 10 shots* (*Shots per spot*).

It plans like Parallax Explore, but every shot points at the spot, from 0.8 m
up to *Track viewing angles within* (5 m) away. It takes fewer shots when the
spot has no new directions left, and plans again for shots that failed. The log
says how many directions the spot was seen from before and after.

The camera only goes where Parallax Explore would: free space connected to a 360
or single photo you placed, over a seen floor or inside an *Only explore here*
box. If it can't reach the spot, take one of those nearby first, or draw a box
around something high up. *Keep out* boxes apply too.

## Coverage

3DGS trains badly on surfaces seen from only one or two directions. *Coverage*
(**V**) colours the cloud by how many of the 26 directions each surface was seen
from, within *Track viewing angles within* (5 m):

- red: none or one;
- yellow: about half of what it needs;
- green: at least *Directions a surface needs* (5);
- grey: not counted, because it is outside the *Only explore here* boxes, inside
  a *Keep out* box, or because it was seen from one direction at most and
  Parallax Explore has nowhere to see it from (too far, or something is in the
  way). A box around it, or a 360 nearby, can change that.

The legend and the project's stats give the share of surfaces seen from 3 or
more directions. The view updates while a job runs; the stats do so only while
the view is on. Surfaces no shot has seen have no points, so they don't show.

## Explore zones

Optional boxes:

- **Only explore here**: Explore's stations, and what counts as unexplored, stay
  inside these. Parallax Explore needs no floor in them, so the camera can fly.
- **Keep out**: these act as walls. No stations, paths or gain rays go through
  them.

Boxes rotate about all three axes. *Rot °* is in Euler degrees, the same as
Unity's Transform rotation, so you can copy values across. Zones saved with
only a turn about Y load as that Y rotation.

Edit them in the sidebar or in the viewer. Click a box, or its card, to select
it. Where boxes overlap, a click picks the smallest; click again to cycle.

- Each face has a square handle: drag it to move just that face. Shift moves
  both sides at once; Ctrl snaps to 10 cm.
- **W** shows the move arrows and **E** the rotation rings (Ctrl snaps to 15°).
  **R** hides both, leaving only the handles.
- **X** switches the arrows and rings between the box's own axes (Local, the
  default) and the world's.
- **Del** or ✕ deletes the box. *Undo* in the pop-up puts it back.
- **Esc** deselects, or cancels a handle drag. In a field it leaves the field
  first.

Zones are saved per project when you let go, and re-read before every station,
so you can change them during a run.

### Region of interest for Spirula

*Only explore here* boxes are also written to `roi/world-scan.json`, which Spirula
Studio reads as a region of interest: it spends its splats inside the region and
masks what the images show outside it. Several boxes make one region. *Keep out*
boxes are not cut from it, since they only limit where the camera goes.

The file follows the boxes as you edit them and is rewritten with the COLMAP
files. For a scan made before this, run `bun src/cli.ts roi <slug>`.

Spirula trains with the first file in `roi/` by name, so a region you draw there
as `region.json` is used instead of this one. Choose another in its training
options, or pass `--roi-region world-scan`, or `--roi-region off` for the whole
scene. If you edit `world-scan.json` in Spirula, world-scan leaves it alone from
then on; delete it to get the boxes back.

### People who have left

For adding the empty world to a scan of people, such as one from the capture rig.
Every shot taken after they left sees straight through where they were, which
would train them away.

1. Put a **Keep out** box around them, and tick *People were here up to shot*.
   The number is the last shot they are in (it starts at the project's last one).
2. Scan the world into the same project. A rig scan has no station to explore
   from, so start with a *360° here* outside the box.

Every capture job masks its new shots when it ends. *Update masks* redoes all of
them: use it after you move the box, and once before training, since later shots
show more of what was there anyway and so make the older masks tighter. *Stop*
during masking leaves the rest for the next time. The shots up to that number
show where the people were, and the later ones what was there anyway (the
floor), so a later shot loses only what it sees through them, not the whole box.

**Someone moved** while the shots were taken, such as a passer-by: they would
train as a ghost. Put a second box around where they went, with the same shot
number, and pick *They moved: leave them out*. Now it is the shots they are in
that ignore them, so this needs later shots of the box without them. Keep it
clear of people who stayed: whatever of them is in it is left out too.

| Value | Meaning |
|---|---|
| 0 | Ignored: looks through the people, or shows someone who moved |
| 128 | No surface (sky), with *Sky masks* on |
| 255 | Trained |

Train with mask mode `segment_and_ignore`, in LichtFeld Studio or Spirula
Studio. Plain `ignore` works too while *Sky masks* is off. Plain `segment`
doesn't: it would train the people to be empty. Unticking the box puts
`masks/` back to the sky masks, or removes it when those are off.

## HDR

Off by default. It shoots every pose at each exposure in *Brackets* (default
−2, 0 and +2 EV, relative to the camera's Exposure when the job starts) and
merges them into `images_hdr/frame_NNNNNN.exr`.

EV 0 is shot first. It is still the source of pose, depth, normals and
`images/*.png`; the other brackets only add their RGB.

`/usercamera/Exposure` scales linear light by exactly 2^EV before the 8-bit
sRGB encode. So each bracket is decoded to linear, divided by 2^EV and blended,
leaving out clipped and near-black pixels.

The EXR is half-float, **scene-linear Rec.709 / sRGB primaries, D65** (tagged
with chromaticities), in EV 0 units. With a normal sRGB view transform it
matches the EV 0 PNG, and highlights that clipped at EV 0 go above 1.0.

If a bracket's brightness doesn't match its EV (the change didn't apply, or the
camera clamped it), the shot fails and is retried. The Exposure is put back
when the job ends.

## Viewer

The viewer shows the scene relative to the *COLMAP origin*. The axes mark
(0, 0, 0), and so does the grid with *First shot* or a picked floor. Zone and
station values stay in Unity coordinates.

- Drag to orbit, right-drag to pan, scroll to zoom.
- Double-click a point to centre the view on it. **F** frames everything.
- **C**, *Go to camera* or the camera's tag orbits the view around the VRChat
  camera. The camera is drawn as a green frustum over everything. When it's out
  of view, its tag sits at the edge pointing at it.
- Click a station to delete it (**Del**).
- **V** shows the coverage, and **B** picks a spot to shoot better. In the
  coverage view a click picks a spot, so select boxes from their cards.
- **I** or *See inside* (on by default) hides surfaces that face away from you,
  so from above you look into a room instead of onto its ceiling. Clicks go
  through what it hides. In the coverage view too, so look from the other side
  to see how a ceiling is covered.
- Shots ticked in the *Shots* list show as red dots.
- **?** lists all the controls.

When the origin or floor moves, the view moves with the grid, so a grid you
were looking at stays in view.

**Set floor** (bottom right), then click a point on the floor (walls and
ceilings are ignored): its height becomes Y 0 of the COLMAP output in every
*COLMAP origin* mode. The mode still sets X and Z. The height is the median of the up-facing points within 30 cm
sideways and 15 cm up or down of the picked one, or the point's own height when
there are fewer than 5. The COLMAP files are rewritten straight away, or when
the running job ends. *Clear floor* goes back to the mode's own Y 0.

## Settings

Settings save as soon as a field changes, and the result shows under it. Most apply to a running job from its
next shot or station. Point-cloud and space-grid settings wait for the job to
end. New defaults only apply to new projects; *Reset to defaults* updates an
existing one.

## How frames are read

Frames are fetched uncompressed (`/usercamera/capture?format=pam`) and passed to
the decode worker in memory. No PNG is encoded by the API or decoded by ffmpeg
per shot. PNGs are only written for *Keep raw* (`raw/`) and for rejected frames
(`raw/rejected/`).

Each frame is decoded with `../extract-frames-to-colmap.ts` (`decodeLidarFrame`,
`decodeFrameMetadataStrip`), so the pose and intrinsics come from the frame's
own metadata strip. A frame that wasn't taken at the requested pose is retried,
and if it still fails the job stops. A frame without the HUD (see below) is
skipped.

## Output (`<scans folder>\<slug>`)

| Path | Contents |
|---|---|
| `images/frame_NNNNNN.png` | RGB quadrant. *Image format* can make new shots `.jpg` (q≈95, 4:4:4, lossy, about 20× smaller). There is no WebP option, because Spirula Studio can't train on it. |
| `images_hdr/frame_NNNNNN.exr` | HDR mode: merged brackets, linear Rec.709, EV 0 = 1.0 white. |
| `depths/` | 16-bit PNG, 0 = no surface or unreadable. *depths/ format* is **LichtFeld** (default: inverse depth, as `extract-frames-to-colmap.ts --lidar`) or **Spirula** (linear z-depth, `v / 65535 * png16_linear_scale` m, where the scale is the frame's 99.9th-percentile depth; set `input_depth_is_ray_depth = false`), with surfaces beyond *Ignore depth beyond* left out; see *Training with depth in Spirula*. Changing it rewrites every shot's `depths/` from `depth_m/` as a job (or run `bun src/cli.ts rewrite-depths <slug>`). Per-frame scales are in `depth_m/scales.json`. |
| `depth_m/frame_NNNNNN.npy.zst` | float32 metres (inf = no surface, NaN = unreadable): a standard `.npy` compressed with zstd, about 40× smaller and lossless. In Python: `np.load(io.BytesIO(zstandard.ZstdDecompressor().decompress(path.read_bytes())))`. Older shots' plain `.npy` files still load; `bun src/cli.ts compress-depths <slug>` converts them, deleting each original only after its copy reads back identical. |
| `normals/` | Same format as `extract-frames-to-colmap.ts --lidar`. |
| `masks/frame_NNNNNN.png` | *Sky masks*: 8-bit, black where depth is infinite (no surface), white elsewhere. With a people box the levels differ; see *People who have left*. Unreadable pixels take the nearest readable one, as in `make-depth-masks.py`. |
| `cameras.txt`, `images.txt` | COLMAP, same conventions as the extractor. *COLMAP origin* sets (0, 0, 0); see below. Changing it rewrites the COLMAP files, and the log says where the origin ended up. |
| `points3D.txt`, `points3D.ply` | Voxel-averaged cloud from all depth maps. The PLY has normals. |
| `roi/world-scan.json` | Spirula's region of interest, from the *Only explore here* boxes; see *Explore zones*. Only with such a box. |
| `<slug>.decoded.json` | Per-frame poses. |
| `skybox-equirectangular.png`, `skybox/` | *Skybox*: the stitched panorama (8-bit sRGB PNG) and the 14 faces it was made from. |
| `world-scan.json`, `.world-scan/` | Project state, and cloud and space-map snapshots. |

### Training with depth in Spirula

Plain, untextured walls look the same in photos wherever they are, so more shots
don't stop 3DGS from fogging or bending them. Spirula's depth and normal
supervision does. In one 602-shot scan (15,000 steps, one run per setting),
`depth_supervision_weight` 0.3 and `normal_supervision_weight` 0.1 cut the share of
pixels with depth more than 10% off from 39% to 8% on held-out shots. Higher depth
weights bent the walls less but softened fine detail.

Its depth loss compares the pattern of depths in each photo (a correlation over plain
metres), so water or hills hundreds of metres away drown out the walls nearby. *Ignore
depth beyond* (30 m, 0 = no limit) writes those surfaces as 0, which Spirula skips. It
applies to **Spirula** `depths/` only: `depth_m/`, `masks/` and the point cloud keep
everything. Changing it rewrites the existing shots' `depths/`. A Spirula project whose
`depths/` were written without it, or with another value, gets them rewritten when you
open it.

*COLMAP origin* modes:

- **First shot** (default): its X and Z. Y 0 is the floor under it: the highest
  up-facing surface in the point cloud within 0.5 m sideways and 3 m below, so a
  table right under it counts. If none is found, it is the first shot's camera
  height.
- **Camera centroid**: as the extractor does it, the centroid in X and Z, with
  the lowest camera at Y 0.
- **Unity world**.

A picked floor replaces Y 0 in all three.

After changing point-cloud settings, `bun src/cli.ts rebuild <slug>` rebuilds
the cloud and COLMAP files from the saved captures.

## Limitation: HUD culling

The HUD is a mesh on the avatar. When the avatar's bounds are outside the
camera's view, Unity doesn't draw it, and the frame has no strip, depth or
normals. Those shots are skipped. So 360s away from the avatar, and most of
Explore, need the HUD renderer's bounds made large enough that it is never
culled.
