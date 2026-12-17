// UNITY_SHADER_NO_UPGRADE
//
// Camera capture encoder, decoded by extract-frames-to-colmap.ts. Only renders
// inside the VRChat camera (_VRChatCameraMode != 0).
//
// HUD mode (_LidarMode = 0): the camera image stays intact apart from the
// metadata strip in the bottom-left corner and the optional packed depth /
// normal panels on the right edge.
//
// Lidar mode (_LidarMode = 1, decoded with --lidar): the whole image becomes a
// 2x2 split, every quadrant at half the render resolution (as seen in the
// saved image):
//
//   +--------------------------+--------------------------+
//   | RGB (grab, 2x box)       | depth (15-bit code)       |
//   +--------------------------+--------------------------+
//   | metadata strip + codebook| normals (15-bit code)     |
//   +--------------------------+--------------------------+
//
// Depth and normals both come from _CameraDepthTexture (the real depth
// buffer), point-sampled at full-res texel (2x, 2y) for quadrant pixel (x, y).
// Each is a 15-bit code shown as 32 levels per channel (reflected base-32
// Gray code, R = high digit), level k written as byte round(16 + k * 239 / 31).
//   depth:   eye (z) depth d, code = 1 + round(t * 32766) with
//            t = log(d / 0.01) / log(1000 / 0.01); code 0 = no surface (sky,
//            far plane, beyond 1000 m). Steps of 0.035% of the distance.
//   normals: camera-space OpenCV axes (x right, y down, z forward), facing the
//            camera, octahedral on a 181 x 181 grid, code = u * 181 + v;
//            code 32767 = none.
//   strip:   the HUD metadata strip, unchanged (fx, fy, cx, cy are for the
//            full render size; the RGB quadrant uses half of each).
//   codebook: all 32^3 level combinations, 2x2 px each, at x = 128..639,
//            y = 0..255 from the bottom-left corner (see LidarCodebookLevels).
//            It goes through the same post-processing as the data, so the
//            extractor decodes each pixel by its nearest codebook colour.
//            This undoes any per-pixel colour mapping (tonemapping, grading,
//            tint, dithering), as long as it keeps the colours apart.
//            With _LidarSoftColours the levels are shown in duller, darker colours
//            (codebook and data alike), which strong grading merges fewer of.
//            The extractor needs no telling: it reads them from the codebook.
//   avatar root: world position of the avatar's root (the player's feet), in
//            8x8 px cells from x = 136, y = 272 (bottom-left corner, y up).
//            One float per row, 32 bits, highest first: x, y, z, then the
//            marker 1234.5 (older versions leave this area black).
// Needs a lossless (PNG) capture of at least 1280 x 720. Spatial effects
// (bloom, blur, lossy video) can still corrupt pixels; the extractor drops
// the ones that match no codebook colour.
Shader "NickAc/CameraDataHUD"
{
    Properties
    {
        [Toggle] _LidarMode ("Lidar Mode (RGB / depth / normal quadrants)", Float) = 0
        [Toggle] _LidarSoftColours ("Lidar Mode: soft colours (for worlds with strong colour grading)", Float) = 0
        _OffsetX    ("Offset X",        Float)  = 0.3
        _OffsetY    ("Offset Y",        Float)  = -0.2
        _OffsetZ    ("Depth (forward)", Float)  = 0.44
        _Scale      ("Scale",           Float)  = 0.1
        [Toggle] _ShowDepthMap ("Show Depth Map", Float) = 0
        [Toggle] _ShowNormalMap ("Show Normal Map", Float) = 0
        // Where the avatar's root is in this object's own space: -(local Y position) / (local Y scale),
        // with the object placed straight above the root. The default fits the CameraHUD prefab (1 / 2.44).
        _AvatarRootY ("Avatar root Y (object space)", Float) = -0.4098361
    }

    SubShader
    {
        // Queue 5000 (Unity's maximum): world UI (menus, overlays) often renders
        // in late Overlay queues with ZTest Always. Anything drawn after this pass
        // lands on top of the encoded image at its full-screen position, e.g.
        // across the depth / normal quadrants in lidar mode, and is missing from
        // the RGB grab. At the maximum queue the grab also includes that UI.
        Tags { "Queue"="Overlay+1000" "RenderType"="Transparent" "IgnoreProjector"="True" "DisableBatching"="True" }
        ZTest  Always
        ZWrite Off
        Blend  SrcAlpha OneMinusSrcAlpha
        Cull   Off

        // Lidar mode's RGB quadrant. A GrabPass cannot be switched by a
        // material float, so it also runs in HUD mode.
        GrabPass { }

        Pass
        {
            Tags { "LightMode" = "ForwardBase" }

            CGPROGRAM
            #pragma vertex   vert
            #pragma fragment frag
            #pragma target   3.0

            #pragma multi_compile_instancing

            // Catch float/half mismatches early
            #pragma warning (default : 3206)

            #include "UnityCG.cginc"

            // Camera: 0 = normal, 1 = VR handheld, 2 = desktop handheld, 3 = screenshot
            uniform float  _VRChatCameraMode;
            // Mirror: 0 = not a mirror pass, 1 = mirror in VR, 2 = mirror in desktop.
            // Mirrors seen by the photo camera render with the camera mode still
            // set, so without this check the encoder draws into the reflection.
            uniform float  _VRChatMirrorMode;
            uniform float3 _VRChatPhotoCameraPos;
            uniform float4 _VRChatPhotoCameraRot;

            UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);
            sampler2D _GrabTexture;

            // Linearize a raw depth-buffer value. Unlike LinearEyeDepth this
            // works with mirror cameras, which use oblique projection matrices.
            float GetLinearZFromZDepth_WorksWithMirrors(float zDepthFromMap, float2 screenUV)
            {
                #if defined(UNITY_REVERSED_Z)
                    zDepthFromMap = 1 - zDepthFromMap;

                    // When using a mirror, the far plane is whack. Detect and abort.
                    if (zDepthFromMap >= 1.0) return _ProjectionParams.z;
                #endif

                float4 clipPos = float4(screenUV.xy, zDepthFromMap, 1.0);
                clipPos.xyz = 2.0f * clipPos.xyz - 1.0f;
                float4 camPos = mul(unity_CameraInvProjection, clipPos);
                return -camPos.z / camPos.w;
            }

            float3 ReconstructViewPositionFromDepth(float zDepthFromMap, float2 screenUV)
            {
                #if defined(UNITY_REVERSED_Z)
                    zDepthFromMap = 1 - zDepthFromMap;
                    zDepthFromMap = min(zDepthFromMap, 0.999999);
                #endif

                float4 clipPos = float4(screenUV.xy, zDepthFromMap, 1.0);
                clipPos.xyz = 2.0f * clipPos.xyz - 1.0f;
                float4 camPos = mul(unity_CameraInvProjection, clipPos);
                return camPos.xyz / camPos.w;
            }

            float3 SampleViewPositionFromDepth(float2 screenUV)
            {
                screenUV = saturate(screenUV);
                // Explicit LOD: called from branches; the depth texture has no mips.
                float rawDepth = SAMPLE_DEPTH_TEXTURE_LOD(_CameraDepthTexture, float4(screenUV, 0.0, 0.0));
                return ReconstructViewPositionFromDepth(rawDepth, screenUV);
            }

            float3 ReconstructViewNormalFromDepth(float2 screenUV)
            {
                float2 texel = 1.0 / _ScreenParams.xy;
                float3 center = SampleViewPositionFromDepth(screenUV);
                float3 left = SampleViewPositionFromDepth(screenUV - float2(texel.x, 0.0));
                float3 right = SampleViewPositionFromDepth(screenUV + float2(texel.x, 0.0));
                float3 down = SampleViewPositionFromDepth(screenUV - float2(0.0, texel.y));
                float3 up = SampleViewPositionFromDepth(screenUV + float2(0.0, texel.y));

                float3 dx = abs(left.z - center.z) < abs(right.z - center.z) ? center - left : right - center;
                float3 dy = abs(down.z - center.z) < abs(up.z - center.z) ? center - down : up - center;
                float3 viewNormal = normalize(cross(dx, dy));

                // Face the camera (at the view-space origin). Testing z alone
                // flips grazing surfaces, e.g. the floor when looking up.
                if (dot(viewNormal, center) > 0.0)
                {
                    viewNormal = -viewNormal;
                }

                return viewNormal.z == viewNormal.z ? viewNormal : float3(0.0, 0.0, 1.0);
            }

            float4 EncodeFloatRGBA_VRChatHUD(float v)
            {
                uint bits = asuint(v);
                float ex = (float)((bits >> 24) & 0xFFu) / 255.0;
                float ey = (float)((bits >> 16) & 0xFFu) / 255.0;
                float ez = (float)((bits >>  8) & 0xFFu) / 255.0;
                float ew = (float)(bits & 0xFFu) / 255.0;
                return float4(ex, ey, ez, ew);
            }

            uint GetFloatByte(float4 encoded, uint byteIndex)
            {
                if (byteIndex == 0u) return (uint)floor(encoded.x * 255.0 + 0.5);
                if (byteIndex == 1u) return (uint)floor(encoded.y * 255.0 + 0.5);
                if (byteIndex == 2u) return (uint)floor(encoded.z * 255.0 + 0.5);
                return (uint)floor(encoded.w * 255.0 + 0.5);
            }

            uint GetPayloadByte(uint byteIndex,
                                float3 photoPos,
                                float4 photoRot)
            {
                uint floatIndex = byteIndex / 4u;
                uint subByte = byteIndex % 4u;

                float f = 0.0;
                if      (floatIndex == 0u) f = photoPos.x; // Camera Position X
                else if (floatIndex == 1u) f = photoPos.y; // Camera Position Y
                else if (floatIndex == 2u) f = photoPos.z; // Camera Position Z
                
                else if (floatIndex == 3u) f = photoRot.x; // Camera Rotation X
                else if (floatIndex == 4u) f = photoRot.y; // Camera Rotation Y
                else if (floatIndex == 5u) f = photoRot.z; // Camera Rotation Z
                else if (floatIndex == 6u) f = photoRot.w; // Camera Rotation W

                else if (floatIndex == 7u) f = UNITY_MATRIX_P[0][0] * _ScreenParams.x * 0.5; // Horizontal focal length fx
                else if (floatIndex == 8u) f = UNITY_MATRIX_P[1][1] * _ScreenParams.y * 0.5; // Vertical focal length fy

                else if (floatIndex == 9u) f = _ScreenParams.x * 0.5; // Principal point cx
                else if (floatIndex == 10u) f = _ScreenParams.y * 0.5; // Principal point cy

                return GetFloatByte(EncodeFloatRGBA_VRChatHUD(f), subByte);
            }

            uint GetPayloadBit(uint bitIndex,
                               float3 photoPos,
                               float4 photoRot)
            {
                uint byteIndex = bitIndex / 8u;
                uint bitInByte = 7u - (bitIndex % 8u);
                uint payloadByte = GetPayloadByte(byteIndex, photoPos, photoRot);
                return (payloadByte >> bitInByte) & 1u;
            }
            
            
            
            float _OffsetX, _OffsetY, _OffsetZ, _Scale, _ShowDepthMap, _ShowNormalMap, _LidarMode, _LidarSoftColours, _AvatarRootY;

            static const float kMetadataCellSizePx = 8.0;
            static const float kPayloadFloatCount = 11.0; // 3 floats for position + 4 for quaternion + 4 for fx/fy/cx/cy
            static const float kPayloadByteCount = kPayloadFloatCount * 4.0;
            static const float kPayloadBitCount = kPayloadByteCount * 8.0;
            static const float kEncodeCellCountX = 8.0;
            static const float kEncodeRowCountY = kPayloadByteCount;

            // Metadata strip bit at `localPx` (pixels from the strip origin).
            // Returns false outside the strip.
            //
            // Strip layout: each row encodes one payload byte, each cell is a
            // single bit (white = 1, black = 0).
            // bytes 0..11: photo xyz as raw IEEE754 float bytes
            // bytes 12..27: photo quaternion x/y/z/w as raw IEEE754 float bytes
            // bytes 28..31: horizontal focal length fx
            // bytes 32..35: vertical focal length fy
            // bytes 36..39: principal point cx
            // bytes 40..43: principal point cy
            bool MetadataStripBit(float2 localPx, out float bit01)
            {
                bit01 = 0.0;
                if (localPx.x < 0.0 || localPx.y < 0.0) return false;

                float2 pixel = floor(localPx / kMetadataCellSizePx);
                if (pixel.y > (kEncodeRowCountY - 1.0) || pixel.x > (kEncodeCellCountX - 1.0)) return false;

                uint bitIndex = (uint)(pixel.y * kEncodeCellCountX + pixel.x);
                if (bitIndex >= (uint)kPayloadBitCount) return false;

                // TESTING: toggle to force a known fixed payload for encode/decode validation.
                static const bool kForceTestPattern = false; // TESTING
                float3 photoPos = kForceTestPattern ? float3(700.0, 800.0, 900.0) : _VRChatPhotoCameraPos;
                float4 photoRot = kForceTestPattern ? float4(0.5, 0.5, 0.5, 0.5) : _VRChatPhotoCameraRot;
                bit01 = GetPayloadBit(bitIndex, photoPos, photoRot) != 0u ? 1.0 : 0.0;
                return true;
            }

            // =================================================================
            // Lidar mode
            // =================================================================

            static const float2 kAvatarRootOriginPx = float2(136.0, 272.0);
            static const float kAvatarRootMarker = 1234.5;

            // Avatar root bit at `cornerPx` (pixels from the bottom-left corner, y up).
            // Returns false outside its area.
            bool AvatarRootBit(float2 cornerPx, float3 avatarRoot, out float bit01)
            {
                bit01 = 0.0;
                float2 cell = floor((cornerPx - kAvatarRootOriginPx) / kMetadataCellSizePx);
                if (any(cell < 0.0) || cell.x > 31.0 || cell.y > 3.0) return false;

                float f = cell.y == 0.0 ? avatarRoot.x
                        : cell.y == 1.0 ? avatarRoot.y
                        : cell.y == 2.0 ? avatarRoot.z
                        : kAvatarRootMarker;
                bit01 = ((asuint(f) >> (31u - (uint)cell.x)) & 1u) != 0u ? 1.0 : 0.0;
                return true;
            }

            static const float kLidarDepthMin = 0.01;
            static const float kLidarDepthMax = 1000.0;
            static const float kLidarDepthCodeSpan = 32766.0; // codes 1..32767
            static const uint  kLidarNormalNone = 32767u;
            static const float kLidarOctSteps = 180.0;        // 181 x 181 octahedral grid
            static const float2 kLidarCodebookOriginPx = float2(128.0, 0.0);
            static const float kLidarCodebookCellPx = 2.0;
            static const float2 kLidarCodebookCells = float2(256.0, 128.0);

            // Output value whose 8-bit sRGB encoding in the saved image is `byteValue`.
            float3 LidarBytesToOutput(uint3 byteValue)
            {
                float3 v = (float3)byteValue / 255.0;
                return float3(GammaToLinearSpaceExact(v.r), GammaToLinearSpaceExact(v.g), GammaToLinearSpaceExact(v.b));
            }

            // Level 0..31 per channel as bytes 16..255. Grading that boosts
            // saturation or shifts hue crushes channels near black (e.g. blue
            // under strong green), so the lowest level keeps clear of 0; a
            // higher floor squeezes the levels that tonemapping compresses at
            // the top. 16 measured best on a real graded world.
            static const float kLidarLevelFloor = 16.0;
            // Soft colours: grading that brightens clips the top of the range, and
            // more saturation clips strong colours at both ends. So these stop at
            // 220 and have 60% of the saturation. In a world that merged 59% of the
            // normal colours, 5% of these merged (simulated). Without grading the
            // normal ones are better: they are further apart.
            static const float kLidarSoftCeiling = 220.0;
            static const float kLidarSoftSaturation = 0.6;
            float3 LidarLevelsToOutput(uint3 levels)
            {
                if (_LidarSoftColours >= 0.5)
                {
                    float3 v = kLidarLevelFloor + (float3)levels * ((kLidarSoftCeiling - kLidarLevelFloor) / 31.0);
                    float grey = (v.r + v.g + v.b) / 3.0;
                    return LidarBytesToOutput((uint3)round(grey + (v - grey) * kLidarSoftSaturation));
                }
                return LidarBytesToOutput((uint3)round(kLidarLevelFloor + (float3)levels * ((255.0 - kLidarLevelFloor) / 31.0)));
            }

            // 15-bit code -> 3 base-32 digits (R high, B low) as a reflected Gray
            // code: consecutive codes differ by one level in one channel, so
            // smooth surfaces give smooth colours (no wrap-around jumps).
            uint3 LidarCodeToLevels(uint code)
            {
                uint d2 = code >> 10;
                uint d1 = (code >> 5) & 31u;
                uint d0 = code & 31u;
                if (d2 & 1u) d1 = 31u - d1;
                if ((code >> 5) & 1u) d0 = 31u - d0;
                return uint3(d2, d1, d0);
            }

            // Codebook cell (x right, y up from the codebook origin) -> levels.
            // 32x32 tiles: x = blue, y = green, tile = red; alternate tiles are
            // mirrored and snake-ordered so neighbouring cells differ by one level.
            uint3 LidarCodebookLevels(uint2 cell)
            {
                uint tileCol = cell.x >> 5;
                uint tileRow = cell.y >> 5;
                uint b = cell.x & 31u;
                uint g = cell.y & 31u;
                if (tileCol & 1u) b = 31u - b;
                if (tileRow & 1u) g = 31u - g;
                uint r = tileRow * 8u + ((tileRow & 1u) ? 7u - tileCol : tileCol);
                return uint3(r, g, b);
            }

            float2 SignNotZero(float2 v)
            {
                return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
            }

            // Unit normal -> octahedral 181 x 181 grid -> code u * 181 + v.
            uint LidarNormalCode(float3 n)
            {
                n /= abs(n.x) + abs(n.y) + abs(n.z);
                float2 o = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * SignNotZero(n.xy);
                uint2 uv = (uint2)round(saturate(o * 0.5 + 0.5) * kLidarOctSteps);
                return uv.x * 181u + uv.y;
            }

            // Render textures on D3D are drawn with a flipped projection
            // (_ProjectionParams.x < 0) and stored bottom-up, like OpenGL.
            bool IsRenderTargetTopDown()
            {
                #if UNITY_UV_STARTS_AT_TOP
                    return _ProjectionParams.x > 0.0;
                #else
                    return false;
                #endif
            }

            float4 LidarFrag(float4 svPos, float3 avatarRoot)
            {
                float2 screenSize = _ScreenParams.xy;
                bool topDown = IsRenderTargetTopDown();
                // Pixel centre in the upright saved image, origin top-left.
                float2 imagePx = float2(svPos.x, topDown ? svPos.y : screenSize.y - svPos.y);
                float2 halfSize = floor(screenSize * 0.5);
                bool right = imagePx.x >= halfSize.x;
                bool bottom = imagePx.y >= halfSize.y;

                if (!right && bottom)
                {
                    // Pixels from the image's bottom-left corner, y up: the
                    // same strip position as HUD mode.
                    float2 cornerPx = float2(imagePx.x, screenSize.y - imagePx.y);
                    float bit01 = 0.0;
                    if (MetadataStripBit(cornerPx, bit01)) return float4(bit01, bit01, bit01, 1.0);
                    if (AvatarRootBit(cornerPx, avatarRoot, bit01)) return float4(bit01, bit01, bit01, 1.0);

                    float2 bookCell = floor((cornerPx - kLidarCodebookOriginPx) / kLidarCodebookCellPx);
                    if (all(bookCell >= 0.0) && all(bookCell < kLidarCodebookCells))
                    {
                        return float4(LidarLevelsToOutput(LidarCodebookLevels((uint2)bookCell)), 1.0);
                    }
                    return float4(0.0, 0.0, 0.0, 1.0);
                }

                float2 localPx = imagePx - float2(right ? halfSize.x : 0.0, bottom ? halfSize.y : 0.0);
                if (any(localPx >= halfSize)) return float4(0.0, 0.0, 0.0, 1.0); // odd render size

                if (!right)
                {
                    // Pixel centre k+0.5 maps to source 2k+1: the shared corner
                    // of a 2x2 texel block, so bilinear filtering box-averages it.
                    float2 sourceUV = localPx / halfSize;
                    // The grab is a straight copy of the target, so it shares
                    // the target's memory row order.
                    float2 grabUV = float2(sourceUV.x, topDown ? sourceUV.y : 1.0 - sourceUV.y);
                    return float4(tex2Dlod(_GrabTexture, float4(grabUV, 0.0, 0.0)).rgb, 1.0);
                }

                // Full-res texel (2x, 2y), in Unity's bottom-left depth UVs.
                float2 texelCentre = floor(localPx) * 2.0 + 0.5;
                float2 depthUV = float2(texelCentre.x / screenSize.x, 1.0 - texelCentre.y / screenSize.y);
                float rawDepth = SAMPLE_DEPTH_TEXTURE_LOD(_CameraDepthTexture, float4(depthUV, 0.0, 0.0));
                float eyeDepth = GetLinearZFromZDepth_WorksWithMirrors(rawDepth, depthUV);
                bool hasSurface = eyeDepth > 0.0 && eyeDepth == eyeDepth
                    && eyeDepth < _ProjectionParams.z * 0.999 && eyeDepth <= kLidarDepthMax;

                if (!bottom)
                {
                    uint code = 0u;
                    if (hasSurface)
                    {
                        float t = log(max(eyeDepth, kLidarDepthMin) / kLidarDepthMin) / log(kLidarDepthMax / kLidarDepthMin);
                        code = 1u + (uint)round(saturate(t) * kLidarDepthCodeSpan);
                    }
                    return float4(LidarLevelsToOutput(LidarCodeToLevels(code)), 1.0);
                }

                uint normalCode = kLidarNormalNone;
                if (hasSurface)
                {
                    // Unity view space (x right, y up, z towards the camera) to OpenCV.
                    float3 n = ReconstructViewNormalFromDepth(depthUV);
                    normalCode = LidarNormalCode(float3(n.x, -n.y, -n.z));
                }
                return float4(LidarLevelsToOutput(LidarCodeToLevels(normalCode)), 1.0);
            }

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv     : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos    : SV_POSITION;
                float2 uv     : TEXCOORD0;
                float4 vertex : TEXCOORD1; // clip-space position (with w)
                nointerpolation float3 avatarRoot : TEXCOORD2; // world space
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.uv = v.uv;
                o.avatarRoot = mul(unity_ObjectToWorld, float4(0.0, _AvatarRootY, 0.0, 1.0)).xyz;

                if (_LidarMode >= 0.5)
                {
                    // Full-screen quad from the mesh UVs (Unity Quad), independent
                    // of camera FOV. Collapsed outside the VRChat camera so normal
                    // views rasterize nothing.
                    o.pos = _VRChatCameraMode == 0.0 || _VRChatMirrorMode != 0.0
                        ? float4(0.0, 0.0, 0.0, 1.0)
                        : float4(v.uv * 2.0 - 1.0, UNITY_NEAR_CLIP_VALUE, 1.0);
                    o.vertex = o.pos;
                    return o;
                }

                // Place the mesh in view space anchored to the eye center,
                // not each individual eye, so the HUD is stereo-fusable.
                float3 viewPos = float3(
                    v.vertex.x * _Scale + _OffsetX,
                    v.vertex.y * _Scale + _OffsetY,
                    -_OffsetZ           // negative = in front of camera
                );

                // Project view-space position directly to clip space.
                // This locks the HUD to the camera regardless of world rotation.
                o.pos = mul(UNITY_MATRIX_P, float4(viewPos, 1.0));
                o.vertex = UnityObjectToClipPos(v.vertex);
                o.uv  = v.uv;
                
                return o;
            }
            
            

            fixed4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);

                // Hide outside the VRChat camera and inside mirror reflections
                if (_VRChatCameraMode == 0.0 || _VRChatMirrorMode != 0.0) discard;

                if (_LidarMode >= 0.5) return LidarFrag(i.pos, i.avatarRoot);

                static const float kMapSegmentCount = 3.0;
                float2 screenPx = i.pos.xy;

                // Match the extractor exactly: each packed panel is ceil(width/25)
                // pixels wide, and each vertical slice is floor(height/5) pixels tall.
                float mapSegmentWidthPx = ceil(_ScreenParams.x / (kMapSegmentCount * kMapSegmentCount));
                float mapSegmentHeightPx = floor(_ScreenParams.y / kMapSegmentCount);
                float packedPanelHeightPx = mapSegmentHeightPx * kMapSegmentCount;
                bool showNormalMap = _ShowNormalMap >= 0.5;
                bool showDepthMap = _ShowDepthMap >= 0.5;
                bool isNormalPanel = false;
                bool isDepthPanel = false;
                float panelOffsetFromRight = 0.0;

                if (showNormalMap && showDepthMap)
                {
                    float normalPanelMinXPx = _ScreenParams.x - 2.0 * mapSegmentWidthPx;
                    float depthPanelMinXPx = _ScreenParams.x - mapSegmentWidthPx;
                    if (screenPx.x >= normalPanelMinXPx && screenPx.x < depthPanelMinXPx)
                    {
                        isNormalPanel = true;
                        panelOffsetFromRight = 1.0;
                    }
                    else if (screenPx.x >= depthPanelMinXPx)
                    {
                        isDepthPanel = true;
                    }
                }
                else if (showNormalMap && screenPx.x >= _ScreenParams.x - mapSegmentWidthPx)
                {
                    isNormalPanel = true;
                }
                else if (showDepthMap && screenPx.x >= _ScreenParams.x - mapSegmentWidthPx)
                {
                    isDepthPanel = true;
                }

                if ((isNormalPanel || isDepthPanel) && screenPx.y < packedPanelHeightPx)
                {
                    float panelMinXPx = _ScreenParams.x - (panelOffsetFromRight + 1.0) * mapSegmentWidthPx;
                    float segmentIndex = min(floor(screenPx.y / mapSegmentHeightPx), kMapSegmentCount - 1.0);
                    float localSegmentY = screenPx.y - segmentIndex * mapSegmentHeightPx;
                    float localSegmentX = screenPx.x - panelMinXPx;

                    float2 mapUV;
                    mapUV.x = ((localSegmentX / mapSegmentWidthPx) + segmentIndex) / kMapSegmentCount;
                    mapUV.y = localSegmentY / mapSegmentHeightPx;

                    if (isNormalPanel)
                    {
                        float3 viewNormal = ReconstructViewNormalFromDepth(mapUV);
                        return float4(viewNormal * 0.5 + 0.5, 1.0);
                    }

                    float rawDepth = SAMPLE_DEPTH_TEXTURE(
                        _CameraDepthTexture,
                        mapUV
                    );

                    float eyeDepth = GetLinearZFromZDepth_WorksWithMirrors(rawDepth, mapUV);
                    float clipNear = max(_ProjectionParams.y, 0.00006103515625);
                    float clipFar = max(_ProjectionParams.z, clipNear * 1.001);

                    // Encode inverse depth: near geometry is white and far geometry is black.
                    // This range is intentionally independent of the camera's near clip plane.
                    float depthNear = 0.1;
                    float depthFar = min(1000.0, clipFar);
                    depthNear = min(depthNear, depthFar * 0.999);

                    float depthMap = 0.0;
                    if (eyeDepth > 0.0 && eyeDepth == eyeDepth)
                    {
                        eyeDepth = min(eyeDepth, depthFar);
                        depthMap = saturate(
                            (rcp(eyeDepth) - rcp(depthFar)) /
                            (rcp(depthNear) - rcp(depthFar))
                        );
                    }

                    return float4(depthMap, depthMap, depthMap, 1.0);
                }


                float xFromLeft = i.pos.x;
                float yFromTop;
                #if UNITY_UV_STARTS_AT_TOP
                    yFromTop = i.pos.y;
                #else
                    yFromTop = (_ScreenParams.y - 1.0) - i.pos.y;
                #endif

                float bit01;
                if (!MetadataStripBit(float2(xFromLeft, yFromTop), bit01)) discard;
                return float4(bit01, bit01, bit01, 1.0);
            }
            ENDCG
        }

        // ShadowCaster - courtesy of https://github.com/cnlohr/shadertrixx
        Pass
        {
            Tags { "LightMode" = "ShadowCaster" }

            CGPROGRAM
            #pragma multi_compile_instancing
            #pragma multi_compile_shadowcaster
            #pragma vertex   vert
            #pragma fragment frag

            #include "UnityCG.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o = (v2f)0;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                TRANSFER_SHADOW_CASTER_NORMALOFFSET(o)
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                return 0;
            }
            ENDCG
        }
    }
}