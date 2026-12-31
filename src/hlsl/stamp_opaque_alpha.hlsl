// Stamps alpha = 1.0 onto opaque foreground pixels in the RGBA16F HDR RT
// when transparent_bg == true using SRV inputs and a separate write-only UAV
// (ZERO typed RGBA16_FLOAT UAV loads for full D3D11 FL11.0 compatibility).
//
// mode == 0 (initial opaque prefix before any blended draw):
//   RT0 was cleared to (0, 0, 0, -1024.0) (exact FP16 sentinel).
//   Any pixel written by an opaque color draw (`color_write=true, blend=None`),
//   including pure black `depth_write=false`, has `after.a != -1024.0` ->
//   stamped to `(clean_rgb, 1.0)`. Untouched pixels and `color_write=false`
//   depth/stencil prepass pixels keep `-1024.0` -> normalized to `(0, 0, 0, 0)`.
//
// mode != 0 (interleaved opaque run after one or more blended draws):
//   `hdrBeforeTex` snapshots RT0 before the run, and RT0 was cleared to exact
//   FP16 sentinel (0, 0, 0, -1024.0) (leaving the depth/stencil buffer untouched
//   so depth/stencil testing against prior draws is preserved). Any pixel
//   written by the interleaved opaque run (including pure black `(0, 0, 0, 0)`
//   with `depth_write=false` over untouched transparent `(0, 0, 0, 0)`) has
//   `after.a != -1024.0` -> stamped to `(clean_rgb, 1.0)`; untouched or
//   depth/stencil-rejected pixels keep `-1024.0` -> restore `before` verbatim.
cbuffer StampCb : register(b0) {
    uint width;
    uint height;
    uint mode;
    uint _pad;
};
Texture2D<float4> hdrAfterTex  : register(t0);
Texture2D<float4> hdrBeforeTex : register(t1);
RWTexture2D<float4> outTex     : register(u0);

float clean_nonneg(float x) {
    uint u = asuint(x);
    if ((u & 0x80000000u) != 0u || u > 0x7F800000u) return 0.0f;
    return min(x, 65504.0f);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    float4 after = hdrAfterTex.Load(int3(tid.xy, 0));
    if (after.a != -1024.0f) {
        float3 rgb = float3(clean_nonneg(after.r), clean_nonneg(after.g), clean_nonneg(after.b));
        outTex[tid.xy] = float4(rgb, 1.0f);
    } else if (mode == 0u) {
        outTex[tid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        outTex[tid.xy] = hdrBeforeTex.Load(int3(tid.xy, 0));
    }
}
