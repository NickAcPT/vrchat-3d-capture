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
            
            
            
            float _OffsetX, _OffsetY, _OffsetZ, _Scale, _ShowDepthMap;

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
                
                static const float kDepthSegmentCount = 5.0;
                float2 screenUV = i.pos.xy / _ScreenParams.xy;

                // Pack left-to-right depth slices into a single top-right column.
                float depthOutputWidthFraction = 1.0 / kDepthSegmentCount;
                float segmentWidth = depthOutputWidthFraction / kDepthSegmentCount;
                float segmentHeight = 1.0 / kDepthSegmentCount;
                float2 miniMin = float2(1.0 - segmentWidth, 0.0);
                float maxY = 1.0;
                
                if (screenUV.x >= miniMin.x && screenUV.y <= maxY)
                {
                    if (_ShowDepthMap < 0.5)
                    {
                        discard;
                    }

                    float2 miniUV;

                    float segmentIndex = min(floor(screenUV.y / segmentHeight), kDepthSegmentCount - 1.0);
                    float localSegmentY = screenUV.y - segmentIndex * segmentHeight;
                    float localSegmentX = (screenUV.x - miniMin.x) / segmentWidth;

                    miniUV.x = (localSegmentX + segmentIndex) / kDepthSegmentCount;
                    miniUV.y = localSegmentY / segmentHeight;

                    float rawDepth = SAMPLE_DEPTH_TEXTURE(
                        _CameraDepthTexture,
                        miniUV
                    );

                    float eyeDepth = LinearEyeDepth(rawDepth);

                    float depthMap = log2(1.0 + eyeDepth) / log2(1.0 + _ProjectionParams.z);
                    depthMap = 1.0 - depthMap;
                    depthMap = pow(depthMap, 10);

                    return float4(depthMap, depthMap, depthMap, 1.0);
                }


                static const float kMetadataCellSizePx = 8.0;
                static const float2 kEncodeOriginTopLeftPx = float2(0.0, 0.0);
                static const float kPayloadFloatCount = 11.0; // 3 floats for position + 4 for quaternion + 4 for fx/fy/cx/cy
                static const float kPayloadByteCount = kPayloadFloatCount * 4.0;
                static const float kPayloadBitCount = kPayloadByteCount * 8.0;
                static const float kEncodeCellCountX = 8.0;
                static const float kEncodeRowCountY = kPayloadByteCount;

                // Strip layout (x from left, y from top):
                // Each row encodes one payload byte.
                // Each cell is a single bit: white=1, black=0.
                //
                // Payload layout (rows 0..43):
                // bytes 0..11: photo xyz as raw IEEE754 float bytes
                // bytes 12..27: photo quaternion x/y/z/w as raw IEEE754 float bytes
                // bytes 28..31: horizontal focal length fx
                // bytes 32..35: vertical focal length fy
                // bytes 36..39: principal point cx
                // bytes 40..43: principal point cy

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
                    uint bit = GetPayloadBit(bitIndex, tPhotoPos, tPhotoRot);
                    float bit01 = bit != 0u ? 1.0 : 0.0;
                    return float4(bit01, bit01, bit01, 1.0);
                }

                uint bit = GetPayloadBit(bitIndex, _VRChatPhotoCameraPos, _VRChatPhotoCameraRot);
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