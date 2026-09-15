// UNITY_SHADER_NO_UPGRADE
Shader "NickAc/CameraDataHUD"
{
    Properties
    {
        _OffsetX    ("Offset X",        Float)  = 0.3
        _OffsetY    ("Offset Y",        Float)  = -0.2
        _OffsetZ    ("Depth (forward)", Float)  = 0.44
        _Scale      ("Scale",           Float)  = 0.1
        [Toggle] _ShowDepthMap ("Show Depth Map", Float) = 0
        [Toggle] _ShowNormalMap ("Show Normal Map", Float) = 0
    }

    SubShader
    {
        Tags { "Queue"="Overlay+1" "RenderType"="Transparent" "IgnoreProjector"="True" }
        ZTest  Always
        ZWrite Off
        Blend  SrcAlpha OneMinusSrcAlpha
        Cull   Off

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
            uniform float3 _VRChatPhotoCameraPos;
            uniform float4 _VRChatPhotoCameraRot;

            UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);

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
                                float4 photoRot,
                                float clipNear,
                                float clipFar)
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

                else if (floatIndex == 11u) f = clipNear; // Near clipping plane
                else if (floatIndex == 12u) f = clipFar; // Far clipping plane

                return GetFloatByte(EncodeFloatRGBA_VRChatHUD(f), subByte);
            }

            uint GetPayloadBit(uint bitIndex,
                               float3 photoPos,
                               float4 photoRot,
                               float clipNear,
                               float clipFar)
            {
                uint byteIndex = bitIndex / 8u;
                uint bitInByte = 7u - (bitIndex % 8u);
                uint payloadByte = GetPayloadByte(byteIndex, photoPos, photoRot, clipNear, clipFar);
                return (payloadByte >> bitInByte) & 1u;
            }
            
            
            
            float _OffsetX, _OffsetY, _OffsetZ, _Scale, _ShowDepthMap, _ShowNormalMap;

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
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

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

                // Hide if not in VRChat camera mode
                if (_VRChatCameraMode == 0.0) discard;
                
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


                static const float kMetadataCellSizePx = 8.0;
                static const float2 kEncodeOriginTopLeftPx = float2(0.0, 0.0);
                static const float kPayloadFloatCount = 13.0; // 3 floats for position + 4 for quaternion + 4 for fx/fy/cx/cy + 2 for clip planes
                static const float kPayloadByteCount = kPayloadFloatCount * 4.0;
                static const float kPayloadBitCount = kPayloadByteCount * 8.0;
                static const float kEncodeCellCountX = 8.0;
                static const float kEncodeRowCountY = kPayloadByteCount;

                // Strip layout (x from left, y from top):
                // Each row encodes one payload byte.
                // Each cell is a single bit: white=1, black=0.
                //
                // Payload layout (rows 0..51):
                // bytes 0..11: photo xyz as raw IEEE754 float bytes
                // bytes 12..27: photo quaternion x/y/z/w as raw IEEE754 float bytes
                // bytes 28..31: horizontal focal length fx
                // bytes 32..35: vertical focal length fy
                // bytes 36..39: principal point cx
                // bytes 40..43: principal point cy
                // bytes 44..47: near clipping plane
                // bytes 48..51: far clipping plane

                float clipNear = max(_ProjectionParams.y, 0.00006103515625);
                float clipFar = max(_ProjectionParams.z, clipNear * 1.001);

                float xFromLeft = i.pos.x;
                float yFromTop;
                #if UNITY_UV_STARTS_AT_TOP
                    yFromTop = i.pos.y;
                #else
                    yFromTop = (_ScreenParams.y - 1.0) - i.pos.y;
                #endif

                float2 localPx = float2(xFromLeft, yFromTop) - kEncodeOriginTopLeftPx;
                if (localPx.x < 0.0 || localPx.y < 0.0)
                {
                    discard;
                }

                float2 pixel = floor(localPx / kMetadataCellSizePx);
                if (pixel.y > (kEncodeRowCountY - 1.0) || pixel.x > (kEncodeCellCountX - 1.0))
                {
                    discard;
                }

                // TESTING: toggle to force a known fixed payload for encode/decode validation.
                static const bool kForceTestPattern = false; // TESTING
                uint bitIndex = (uint)(pixel.y * kEncodeCellCountX + pixel.x);
                if (bitIndex >= (uint)kPayloadBitCount)
                {
                    discard;
                }

                if (kForceTestPattern) // TESTING
                {
                    static const float3 tPhotoPos = float3(700.0, 800.0, 900.0); // TESTING
                    static const float4 tPhotoRot = float4(0.5, 0.5, 0.5, 0.5); // TESTING
                    uint bit = GetPayloadBit(bitIndex, tPhotoPos, tPhotoRot, clipNear, clipFar);
                    float bit01 = bit != 0u ? 1.0 : 0.0;
                    return float4(bit01, bit01, bit01, 1.0);
                }
                uint bit = GetPayloadBit(bitIndex, _VRChatPhotoCameraPos, _VRChatPhotoCameraRot, clipNear, clipFar);
                float bit01 = bit != 0u ? 1.0 : 0.0;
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