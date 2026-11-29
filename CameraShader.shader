// UNITY_SHADER_NO_UPGRADE
//
// Camera capture encoder. Only renders inside the VRChat camera
// (_VRChatCameraMode != 0). Two modes, picked by _LidarMode (animatable):
//
// ---------------------------------------------------------------------------
// HUD mode (_LidarMode = 0) - decoded by extract-frames-to-colmap.ts (default)
// ---------------------------------------------------------------------------
// The camera image is left intact apart from:
//   - a metadata strip in the top-left corner: 44 rows x 8 cells of 8x8 px,
//     one payload byte per row, one bit per cell (white = 1, black = 0).
//       bytes  0..11  photo position xyz (IEEE754 float bytes)
//       bytes 12..27  photo quaternion xyzw
//       bytes 28..43  fx, fy, cx, cy
//   - optional packed depth / normal panels on the right edge
//     (_ShowDepthMap / _ShowNormalMap).
//
// ---------------------------------------------------------------------------
// Lidar mode (_LidarMode = 1) - decoded by extract-frames-to-colmap.ts --lidar
// ---------------------------------------------------------------------------
// Replaces the whole camera image with a 2x2 split (as seen in the saved image):
//
//   +-----------+-----------+
//   | RGB       | data (Q0) |
//   +-----------+-----------+
//   | data (Q1) | data (Q2) |
//   +-----------+-----------+
//
// RGB: the full grabbed camera view, box-downsampled 2x. Its intrinsics are the
// camera intrinsics scaled by 0.5, so no FOV is lost.
//
// Data: the three data quadrants carry an identical copy of one bitstream at
// different screen positions. The decoder soft-combines the copies, so damage
// confined to one region (bloom, vignette, flares, compression) is outvoted.
//
// Bit coding survives arbitrary (non-linear, hue-shifting) world post
// processing: every bit is a horizontal Manchester pair of cells,
// (bright, dark) = 1 and (dark, bright) = 0. The decoder only compares the two
// cells of a pair against each other, so it needs nothing but "a bright cell
// still looks brighter than a dark cell next to it".
//
// Layout (resolution independent; all values are per quadrant and must match
// extract-frames-to-colmap.ts):
//   - 240 x 136 cells; 8-cell margin on every side; 28 x 15 tiles of 8x8 cells.
//   - A tile is 32 Manchester bits: 8 rows x 4 pairs, MSB first, row-major.
//   - Tile row 0: header words 0..14, remaining tiles zero.
//   - Tile rows 1..14: one point record per tile (point index = tile index - 28).
//
// Header words (uint32):
//   0      magic 0x56504301 ("VPC", version 1)
//   1..3   _VRChatPhotoCameraPos xyz (float bits)
//   4..7   _VRChatPhotoCameraRot xyzw (float bits)
//   8..11  P00, P11, P02, P12 of the projection, un-flipped (float bits)
//   12     render width << 16 | render height
//   13     scan seed (varies per frame; jitters the sample positions)
//   14     CRC-32 (IEEE) of words 0..13 as big-endian bytes
//
// Point record: depth code (24 bits) << 8 | CRC-8 (poly 0x1D, init 0xFF) over
// the big-endian bytes of (uint16 point index, uint24 depth code).
// Depth code 0 = no point (sky, far plane, or a depth discontinuity), otherwise
// eye depth = DEPTH_MIN * (DEPTH_MAX / DEPTH_MIN) ^ ((code - 1) / 0xFFFFFE).
//
// Point p samples one depth texel, like a single lidar ray: a 28 x 14 grid over
// the full image, jittered inside each grid cell by Hash(seed, p).
Shader "NickAc/CameraDataHUD"
{
    Properties
    {
        [Header(Mode)]
        [Toggle] _LidarMode ("Lidar Mode", Float) = 0

        [Header(HUD Mode)]
        _OffsetX    ("Offset X",        Float)  = 0.3
        _OffsetY    ("Offset Y",        Float)  = -0.2
        _OffsetZ    ("Depth (forward)", Float)  = 0.44
        _Scale      ("Scale",           Float)  = 0.1
        [Toggle] _ShowDepthMap ("Show Depth Map", Float) = 0
        [Toggle] _ShowNormalMap ("Show Normal Map", Float) = 0
    }

    SubShader
    {
        // DisableBatching: HUD mode positions the mesh from object-space
        // vertices, which static/dynamic batching would pre-transform.
        Tags { "Queue"="Overlay+1" "RenderType"="Transparent" "IgnoreProjector"="True" "DisableBatching"="True" }
        ZTest  Always
        ZWrite Off
        // Both modes only ever write opaque pixels (alpha = 1) or discard.
        Blend  Off
        Cull   Off

        // Used by lidar mode only (the RGB quadrant). A GrabPass cannot be
        // switched by a material float, so it also runs in HUD mode.
        // Unnamed: re-grabs for every camera that draws this, so the VRChat
        // camera never sees a grab made by another camera in the same frame.
        GrabPass { }

        Pass
        {
            Tags { "LightMode" = "ForwardBase" }

            CGPROGRAM
            #pragma vertex   vert
            #pragma fragment frag
            #pragma target   3.5

            #pragma multi_compile_instancing

            // Catch float/half mismatches early
            #pragma warning (default : 3206)

            #include "UnityCG.cginc"

            // =================================================================
            // Shared
            // =================================================================

            // Camera: 0 = normal, 1 = VR handheld, 2 = desktop handheld, 3 = screenshot
            uniform float  _VRChatCameraMode;
            uniform float3 _VRChatPhotoCameraPos;
            uniform float4 _VRChatPhotoCameraRot;

            UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);
            sampler2D _GrabTexture;

            float _LidarMode;
            float _OffsetX, _OffsetY, _OffsetZ, _Scale, _ShowDepthMap, _ShowNormalMap;

            bool IsLidarMode() { return _LidarMode >= 0.5; }

            // Bit `bitIndex` (0..31, MSB first) of a 32-bit word. Both modes
            // serialise their payload words in this order.
            uint WordBit(uint word, uint bitIndex) { return (word >> (31u - bitIndex)) & 1u; }

            float4 Gray(float level) { return float4(level, level, level, 1.0); }

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv     : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                // Lidar mode header words; zero in HUD mode.
                nointerpolation uint4 header0 : TEXCOORD0; // words 0..3
                nointerpolation uint4 header1 : TEXCOORD1; // words 4..7
                nointerpolation uint4 header2 : TEXCOORD2; // words 8..11
                nointerpolation uint4 header3 : TEXCOORD3; // words 12..14, 0
                UNITY_VERTEX_OUTPUT_STEREO
            };

            // =================================================================
            // HUD mode
            // =================================================================

            static const float kHudMapSegmentCount = 3.0;
            static const float kHudMetadataCellSizePx = 8.0;
            static const float2 kHudEncodeOriginTopLeftPx = float2(0.0, 0.0);
            static const float kHudPayloadFloatCount = 11.0; // 3 floats for position + 4 for quaternion + 4 for fx/fy/cx/cy
            static const float kHudPayloadByteCount = kHudPayloadFloatCount * 4.0;
            static const float kHudPayloadBitCount = kHudPayloadByteCount * 8.0;
            static const float kHudEncodeCellCountX = 8.0;
            static const float kHudEncodeRowCountY = kHudPayloadByteCount;

            // TESTING: toggle to force a known fixed payload for encode/decode validation.
            static const bool kHudForceTestPattern = false; // TESTING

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
                float rawDepth = SAMPLE_DEPTH_TEXTURE(_CameraDepthTexture, screenUV);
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

                if (viewNormal.z < 0.0)
                {
                    viewNormal = -viewNormal;
                }

                return viewNormal.z == viewNormal.z ? viewNormal : float3(0.0, 0.0, 1.0);
            }

            float GetPayloadFloat(uint floatIndex,
                                  float3 photoPos,
                                  float4 photoRot)
            {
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

                return f;
            }

            // Payload floats are sent as big-endian IEEE754 bytes, each byte
            // MSB first, i.e. the float's bits from 31 down to 0.
            uint GetPayloadBit(uint bitIndex,
                               float3 photoPos,
                               float4 photoRot)
            {
                return WordBit(asuint(GetPayloadFloat(bitIndex / 32u, photoPos, photoRot)), bitIndex % 32u);
            }

            float4 HudVertexPosition(appdata v)
            {
                // Place the mesh in view space anchored to the eye center,
                // not each individual eye, so the HUD is stereo-fusable.
                float3 viewPos = float3(
                    v.vertex.x * _Scale + _OffsetX,
                    v.vertex.y * _Scale + _OffsetY,
                    -_OffsetZ           // negative = in front of camera
                );

                // Project view-space position directly to clip space.
                // This locks the HUD to the camera regardless of world rotation.
                return mul(UNITY_MATRIX_P, float4(viewPos, 1.0));
            }

            float4 HudFrag(v2f i)
            {
                float2 screenPx = i.pos.xy;

                // Match the extractor exactly: each packed panel is ceil(width/9)
                // pixels wide, and each vertical slice is floor(height/3) pixels tall.
                float mapSegmentWidthPx = ceil(_ScreenParams.x / (kHudMapSegmentCount * kHudMapSegmentCount));
                float mapSegmentHeightPx = floor(_ScreenParams.y / kHudMapSegmentCount);
                float packedPanelHeightPx = mapSegmentHeightPx * kHudMapSegmentCount;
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
                    float segmentIndex = min(floor(screenPx.y / mapSegmentHeightPx), kHudMapSegmentCount - 1.0);
                    float localSegmentY = screenPx.y - segmentIndex * mapSegmentHeightPx;
                    float localSegmentX = screenPx.x - panelMinXPx;

                    float2 mapUV;
                    mapUV.x = ((localSegmentX / mapSegmentWidthPx) + segmentIndex) / kHudMapSegmentCount;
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

                    return Gray(depthMap);
                }

                // Metadata strip (x from left, y from top): each row encodes
                // one payload byte, each cell a single bit (white = 1, black = 0).
                float xFromLeft = i.pos.x;
                float yFromTop;
                #if UNITY_UV_STARTS_AT_TOP
                    yFromTop = i.pos.y;
                #else
                    yFromTop = (_ScreenParams.y - 1.0) - i.pos.y;
                #endif

                float2 localPx = float2(xFromLeft, yFromTop) - kHudEncodeOriginTopLeftPx;
                if (localPx.x < 0.0 || localPx.y < 0.0)
                {
                    discard;
                }

                float2 pixel = floor(localPx / kHudMetadataCellSizePx);
                if (pixel.y > (kHudEncodeRowCountY - 1.0) || pixel.x > (kHudEncodeCellCountX - 1.0))
                {
                    discard;
                }

                uint bitIndex = (uint)(pixel.y * kHudEncodeCellCountX + pixel.x);
                if (bitIndex >= (uint)kHudPayloadBitCount)
                {
                    discard;
                }

                float3 photoPos = _VRChatPhotoCameraPos;
                float4 photoRot = _VRChatPhotoCameraRot;
                if (kHudForceTestPattern) // TESTING
                {
                    photoPos = float3(700.0, 800.0, 900.0); // TESTING
                    photoRot = float4(0.5, 0.5, 0.5, 0.5); // TESTING
                }

                uint bit = GetPayloadBit(bitIndex, photoPos, photoRot);
                return Gray(bit != 0u ? 1.0 : 0.0);
            }

            // =================================================================
            // Lidar mode
            // =================================================================

            // ---- Layout: keep in sync with extract-frames-to-colmap.ts ----
            #define LIDAR_QUADRANT_CELLS_X   240.0
            #define LIDAR_QUADRANT_CELLS_Y   136.0
            #define LIDAR_DATA_MARGIN_CELLS  8
            #define LIDAR_TILE_CELLS         8
            #define LIDAR_DATA_TILES_X       28
            #define LIDAR_DATA_TILES_Y       15
            #define LIDAR_POINT_GRID_X       28u
            #define LIDAR_POINT_GRID_Y       14u
            #define LIDAR_HEADER_WORD_COUNT  15u
            #define LIDAR_HEADER_MAGIC       0x56504301u
            #define LIDAR_DEPTH_MIN          0.01
            #define LIDAR_DEPTH_MAX          100000.0
            #define LIDAR_DEPTH_CODE_SPAN    16777214.0 // codes 1..0xFFFFFF

            // Output levels. "Bright" stays well below typical bloom thresholds
            // so the data does not halo into the RGB quadrant; margins use the
            // mean data level so pair edges see symmetric neighbours.
            #define LIDAR_CELL_BRIGHT 0.5
            #define LIDAR_CELL_MARGIN 0.25

            // Reject a ray whose inverse depth is not locally planar over
            // +-LIDAR_EDGE_PROBE_TEXELS (mixed pixels at silhouettes, thin geometry).
            #define LIDAR_EDGE_PROBE_TEXELS 2
            #define LIDAR_EDGE_TOLERANCE    0.01

            // lowbias32 (Chris Wellons). Mirrored by hash32() in the extractor.
            uint Hash(uint x)
            {
                x ^= x >> 16;
                x *= 0x7feb352du;
                x ^= x >> 15;
                x *= 0x846ca68bu;
                x ^= x >> 16;
                return x;
            }

            uint Crc32Word(uint crc, uint word)
            {
                [unroll] for (int byteShift = 24; byteShift >= 0; byteShift -= 8)
                {
                    crc ^= (word >> byteShift) & 0xffu;
                    [unroll] for (int bit = 0; bit < 8; bit++)
                        crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
                }
                return crc;
            }

            uint Crc8Byte(uint crc, uint value)
            {
                crc ^= value & 0xffu;
                [unroll] for (int bit = 0; bit < 8; bit++)
                    crc = ((crc & 0x80u) != 0u ? ((crc << 1) ^ 0x1du) : (crc << 1)) & 0xffu;
                return crc;
            }

            // Memory row 0 is the top of the saved image only when rendering
            // straight to a top-origin backbuffer. Render textures on D3D are
            // drawn with a flipped projection (_ProjectionParams.x < 0) and are
            // stored bottom-up, like OpenGL.
            bool IsRenderTargetTopDown()
            {
                #if UNITY_UV_STARTS_AT_TOP
                    return _ProjectionParams.x > 0.0;
                #else
                    return false;
                #endif
            }

            float4 LidarVertexPosition(appdata v)
            {
                // Full-screen quad from the mesh UVs (Unity Quad), independent
                // of camera FOV. Collapsed outside the VRChat camera so normal
                // views rasterize nothing.
                return _VRChatCameraMode == 0.0
                    ? float4(0.0, 0.0, 0.0, 1.0)
                    : float4(v.uv * 2.0 - 1.0, UNITY_NEAR_CLIP_VALUE, 1.0);
            }

            void LidarWriteHeader(inout v2f o)
            {
                uint words[14];
                words[0] = LIDAR_HEADER_MAGIC;
                words[1] = asuint(_VRChatPhotoCameraPos.x);
                words[2] = asuint(_VRChatPhotoCameraPos.y);
                words[3] = asuint(_VRChatPhotoCameraPos.z);
                words[4] = asuint(_VRChatPhotoCameraRot.x);
                words[5] = asuint(_VRChatPhotoCameraRot.y);
                words[6] = asuint(_VRChatPhotoCameraRot.z);
                words[7] = asuint(_VRChatPhotoCameraRot.w);
                // A render-texture flip negates projection row 1; undo it so
                // the header always describes the upright image.
                words[8]  = asuint(UNITY_MATRIX_P[0][0]);
                words[9]  = asuint(UNITY_MATRIX_P[1][1] * _ProjectionParams.x);
                words[10] = asuint(UNITY_MATRIX_P[0][2]);
                words[11] = asuint(UNITY_MATRIX_P[1][2] * _ProjectionParams.x);
                uint2 renderSize = (uint2)_ScreenParams.xy;
                words[12] = (renderSize.x << 16) | (renderSize.y & 0xffffu);

                uint seed = Hash(asuint(_Time.y));
                [unroll] for (uint poseWord = 1u; poseWord < 8u; poseWord++)
                    seed = Hash(seed ^ words[poseWord]);
                words[13] = seed;

                uint crc = 0xffffffffu;
                [unroll] for (uint crcWord = 0u; crcWord < 14u; crcWord++)
                    crc = Crc32Word(crc, words[crcWord]);

                o.header0 = uint4(words[0], words[1], words[2], words[3]);
                o.header1 = uint4(words[4], words[5], words[6], words[7]);
                o.header2 = uint4(words[8], words[9], words[10], words[11]);
                o.header3 = uint4(words[12], words[13], ~crc, 0u);
            }

            uint LidarHeaderWord(v2f i, uint index)
            {
                if (index >= LIDAR_HEADER_WORD_COUNT) return 0u;
                uint4 group = index < 4u ? i.header0 : index < 8u ? i.header1 : index < 12u ? i.header2 : i.header3;
                return group[index & 3u];
            }

            // texel: top-origin texel coordinates of the upright image.
            float LidarSampleEyeDepth(int2 texel, int2 renderSize)
            {
                texel = clamp(texel, int2(0, 0), renderSize - 1);
                // Depth texture UVs use Unity's bottom-left screen convention.
                float2 uv = float2(
                    (texel.x + 0.5) / renderSize.x,
                    1.0 - (texel.y + 0.5) / renderSize.y);
                float rawDepth = SAMPLE_DEPTH_TEXTURE_LOD(_CameraDepthTexture, float4(uv, 0.0, 0.0));
                return LinearEyeDepth(rawDepth);
            }

            bool LidarIsSurfaceDepth(float depth)
            {
                return depth > 0.0 && depth == depth && depth < _ProjectionParams.z * 0.999;
            }

            uint LidarPointRecord(uint pointIndex, uint seed, int2 renderSize)
            {
                // Stratified jitter: integer math so the extractor reproduces
                // the exact texel.
                uint2 gridCell = uint2(pointIndex % LIDAR_POINT_GRID_X, pointIndex / LIDAR_POINT_GRID_X);
                uint hashX = Hash(seed ^ (pointIndex * 0x9e3779b9u));
                uint hashY = Hash(hashX ^ 0x68e31da4u);
                uint2 size = (uint2)renderSize;
                int2 texel = int2(
                    (gridCell.x * size.x + hashX % size.x) / LIDAR_POINT_GRID_X,
                    (gridCell.y * size.y + hashY % size.y) / LIDAR_POINT_GRID_Y);

                uint code = 0u;
                float depth = LidarSampleEyeDepth(texel, renderSize);
                float left  = LidarSampleEyeDepth(texel - int2(LIDAR_EDGE_PROBE_TEXELS, 0), renderSize);
                float right = LidarSampleEyeDepth(texel + int2(LIDAR_EDGE_PROBE_TEXELS, 0), renderSize);
                float up    = LidarSampleEyeDepth(texel - int2(0, LIDAR_EDGE_PROBE_TEXELS), renderSize);
                float down  = LidarSampleEyeDepth(texel + int2(0, LIDAR_EDGE_PROBE_TEXELS), renderSize);
                if (LidarIsSurfaceDepth(depth) && LidarIsSurfaceDepth(left) && LidarIsSurfaceDepth(right)
                    && LidarIsSurfaceDepth(up) && LidarIsSurfaceDepth(down))
                {
                    // Inverse depth is affine in screen space on any plane, so
                    // its second difference is ~0 on surfaces and large across
                    // silhouettes.
                    float inverseDepth = rcp(depth);
                    float curvatureX = abs(rcp(left) + rcp(right) - 2.0 * inverseDepth);
                    float curvatureY = abs(rcp(up) + rcp(down) - 2.0 * inverseDepth);
                    if (max(curvatureX, curvatureY) <= LIDAR_EDGE_TOLERANCE * inverseDepth)
                    {
                        float t = (log2(depth) - log2(LIDAR_DEPTH_MIN)) / (log2(LIDAR_DEPTH_MAX) - log2(LIDAR_DEPTH_MIN));
                        code = 1u + (uint)round(saturate(t) * LIDAR_DEPTH_CODE_SPAN);
                    }
                }

                uint crc = 0xffu;
                crc = Crc8Byte(crc, pointIndex >> 8);
                crc = Crc8Byte(crc, pointIndex);
                crc = Crc8Byte(crc, code >> 16);
                crc = Crc8Byte(crc, code >> 8);
                crc = Crc8Byte(crc, code);
                return (code << 8) | crc;
            }

            float4 LidarFrag(v2f i)
            {
                float2 screenSize = _ScreenParams.xy;
                bool topDown = IsRenderTargetTopDown();
                // Pixel position in the upright saved image, origin top-left.
                float2 imagePx = float2(i.pos.x, topDown ? i.pos.y : screenSize.y - i.pos.y);
                float2 halfSize = floor(screenSize * 0.5);
                bool right = imagePx.x >= halfSize.x;
                bool bottom = imagePx.y >= halfSize.y;

                if (!right && !bottom)
                {
                    // Pixel centre k+0.5 maps to source 2k+1: the shared corner
                    // of a 2x2 texel block, so bilinear filtering box-averages it.
                    float2 sourceUV = imagePx / halfSize;
                    // The grab is a straight copy of the target, so it shares
                    // the target's memory row order.
                    float2 grabUV = float2(sourceUV.x, topDown ? sourceUV.y : 1.0 - sourceUV.y);
                    return float4(tex2Dlod(_GrabTexture, float4(grabUV, 0.0, 0.0)).rgb, 1.0);
                }

                float2 quadrantOrigin = float2(right ? halfSize.x : 0.0, bottom ? halfSize.y : 0.0);
                float2 quadrantSize = float2(
                    right ? screenSize.x - halfSize.x : halfSize.x,
                    bottom ? screenSize.y - halfSize.y : halfSize.y);
                int2 cell = (int2)floor((imagePx - quadrantOrigin) * float2(LIDAR_QUADRANT_CELLS_X, LIDAR_QUADRANT_CELLS_Y) / quadrantSize);
                int2 dataCell = cell - LIDAR_DATA_MARGIN_CELLS;
                if (any(dataCell < 0) || dataCell.x >= LIDAR_DATA_TILES_X * LIDAR_TILE_CELLS || dataCell.y >= LIDAR_DATA_TILES_Y * LIDAR_TILE_CELLS)
                {
                    return Gray(LIDAR_CELL_MARGIN);
                }

                uint2 tile = (uint2)dataCell / LIDAR_TILE_CELLS;
                uint2 inTile = (uint2)dataCell % LIDAR_TILE_CELLS;
                uint bitIndex = inTile.y * 4u + inTile.x / 2u;

                uint word;
                if (tile.y == 0u)
                {
                    word = LidarHeaderWord(i, tile.x);
                }
                else
                {
                    uint pointIndex = (tile.y - 1u) * LIDAR_DATA_TILES_X + tile.x;
                    word = LidarPointRecord(pointIndex, i.header3.y, (int2)screenSize);
                }

                bool bit = WordBit(word, bitIndex) != 0u;
                bool firstCell = (inTile.x & 1u) == 0u;
                return Gray(bit == firstCell ? LIDAR_CELL_BRIGHT : 0.0);
            }

            // =================================================================
            // Entry points
            // =================================================================

            v2f vert(appdata v)
            {
                v2f o = (v2f)0; // header words stay zero in HUD mode
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

                if (IsLidarMode())
                {
                    o.pos = LidarVertexPosition(v);
                    LidarWriteHeader(o);
                }
                else
                {
                    o.pos = HudVertexPosition(v);
                }
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);

                // Hide if not in VRChat camera mode
                if (_VRChatCameraMode == 0.0) discard;

                if (IsLidarMode())
                {
                    return LidarFrag(i);
                }
                return HudFrag(i);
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
