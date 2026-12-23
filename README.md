# VRChat 3D Capture

[![Support me on Ko-fi](https://img.shields.io/badge/support_me-on_kofi-red?style=for-the-badge&logo=kofi)](https://ko-fi.com/nickacpt)

This is an assortment of random bits and pieces that I use on my gaussian splatting workflow for VRChat.

My workflow embeds the camera pose and intrinsics directly onto the source images - these then get processed by a bun script to generate colmap data.

Some of my examples:
- [VRChat Meetup - 遠郷の冬めく処 -Nostalgic Winter Riverside-](https://superspl.at/scene/4cbfaed1)
- [VRChat Meetup - Furry Karaoke](https://superspl.at/scene/6510534e)


This work is licensed under the GPL 3.0 license, share the knowledge if you end up adapting it! Also, please credit me if you end up using this technique in your own work, I would love to see it.

----

## Technical details

The `CameraShader.shader` outputs the camera pose and intrinsics into a metadata strip on the bottom-left corner of the images.
The `extract-frames-to-colmap.ts` script then extracts the frames, decodes that metadata, and writes a COLMAP text model next to the input video file.


This repo includes:

- `CameraHUD.unitypackage`: Unity package for the capture HUD - This includes the quad that has the shader applied, and a prefab that can be dropped into the scene.
- `CameraShader.shader`: a copy of the shader that embeds camera metadata into captured images.
- `extract-frames-to-colmap.ts`: video-to-COLMAP conversion script.
- `capture-path-with-usercamera-pose.ts`: capture an automatically generated user-camera path and write its images and COLMAP project.
- `capture-rig-listener.ts`: capture 360 from the avatar's expressions menu.
- `ThreeDPics.unitypackage`: Unity package for the toggles for capturing a 360 moment

### Caveats

In no particular order:
- The script does not automate the creation of a sparse point cloud, unless you're using the Lidar Mode from the updated shader file - I have been using the [LichtFeld densification plugin](https://github.com/shadygm/Lichtfeld-Densification-Plugin) for that, although i've had success with loading the COLMAP model into Reality Scan (although you will have to clear the points3D.txt file because the import breaks otherwise)
- If the quad gets culled, the camera metadata will not be included in the images and you'll have to manually delete the ones that don't have it. Included is the `sync-colmap-images.ts` script that will update the images.txt file and remove whatever images don't exist from there.
- I have been using the Dolly system with my own circular paths, if your usecase is different, you'll have to bring your own.
- You should make sure that the quad is only visible locally, and not to other players, otherwise their cameras will also have the metadata strip shown (and they will be confused)

### Requirements

- [Bun](https://bun.sh/)
- [FFmpeg](https://ffmpeg.org/) and `ffprobe`, both available on `PATH`
- [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) for training the actual gaussian splats


### Commands

Extract the frames and generate a COLMAP model from a video:
```powershell
bun run .\extract-frames-to-colmap.ts "C:\path\to\capture.mp4"
```

Extract the frames and generate a COLMAP model + extract depth maps from the video:

```powershell
bun run .\extract-frames-to-colmap.ts "C:\path\to\capture.mp4" --extract-depth
```

Capture an automatically generated user-camera path through the local VRChat API:
```powershell
bun run .\capture-path-with-usercamera-pose.ts
```

Capture a 360 still from the expressions menu:
```powershell
bun run .\capture-rig-listener.ts
```

Requires the `ThreeDPics` prefab on the avatar (needs [VRCFury](https://vrcfury.com/)). You also need the [world-scan](world-scan/README.md) setup and the `CameraShader.shader`, with captures showing up in world-scan as `rig-...` projects.

Each project has a `rig-debug/` folder with the measuring photos, camera poses and log of the capture, to find out why someone was missed. When a capture fails, it is in `rig-debug/` next to the projects instead. The photos can show people nearby too, so check them before sharing a project.

If SteamVR starts the listener for you, pass `--exit-with-parent` (Windows only) so it stops with SteamVR. Otherwise Steam keeps counting SteamVR as running and will not start it again.
