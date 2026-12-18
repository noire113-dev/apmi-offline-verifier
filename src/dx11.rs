use crate::dds::{apply_srgb_override, has_srgb_filename_hint, is_typeless_format, load_dds};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use windows::core::{Interface, PCSTR, PCWSTR};
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Graphics::Direct3D::Fxc::{
    D3DCompile, D3DCompileFromFile, D3DCOMPILE_IEEE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3,
};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};

#[allow(dead_code)]
const HDR_SANITIZE_CS_HLSL: &[u8] = br#"
RWTexture2D<float4> hdrTex : register(u0);

float sanitize_chan(float x, float hi, float nan_val) {
    uint u = asuint(x);
    bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    bool is_neg = (u & 0x80000000u) != 0u;
    bool is_pos_inf = (u == 0x7F800000u);
    if (is_nan) return nan_val;
    if (is_neg) return 0.0f;
    if (is_pos_inf) return hi;
    return min(x, hi);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h;
    hdrTex.GetDimensions(w, h);
    if (tid.x >= w || tid.y >= h) return;
    float4 v = hdrTex[tid.xy];
    v.x = sanitize_chan(v.x, 65504.0f, 0.0f);
    v.y = sanitize_chan(v.y, 65504.0f, 0.0f);
    v.z = sanitize_chan(v.z, 65504.0f, 0.0f);
    v.w = sanitize_chan(v.w, 1.0f, 1.0f);
    hdrTex[tid.xy] = v;
}
"#;

const INGAME_POST_HLSL: &[u8] = br#"
float sanitize_pos(float x, float hi) {
    uint u = asuint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0.0f;
    if ((u & 0x80000000u) != 0u) return 0.0f;
    if (u == 0x7F800000u) return hi;
    return min(x, hi);
}

float3 sanitize3(float3 v, float hi) {
    return float3(
        sanitize_pos(v.x, hi),
        sanitize_pos(v.y, hi),
        sanitize_pos(v.z, hi)
    );
}

float safe_pow(float x, float p) {
    float ax = abs(x);
    return (ax <= 1e-12f) ? 0.0f : exp2(p * log2(ax));
}

float3 safe_pow3(float3 v, float3 p) {
    return float3(safe_pow(v.x, p.x), safe_pow(v.y, p.y), safe_pow(v.z, p.z));
}

float softlight1(float b, float t) {
    float lt = 2.0f * b * t + b * b * (1.0f - 2.0f * t);
    float ge = 2.0f * b * (1.0f - t) + sqrt(max(b, 0.0f)) * (2.0f * t - 1.0f);
    return (t >= 0.5f) ? ge : lt;
}

float3 softlight3(float3 b, float3 t) {
    return float3(softlight1(b.x, t.x), softlight1(b.y, t.y), softlight1(b.z, t.z));
}

// ============================================================================
// 1. LutBuilder CS (exact match to Azur Promilia ps=7f19853fb5bc57e6, 1024x32)
// ============================================================================
cbuffer LutBuilderCb : register(b0) {
    float4 g_lutCb[16]; // cb0[118..=133]
};
Texture2D<float4> g_curvesRgba : register(t0); // 128x1: (t0_master, t1_r, t2_g, t3_b)
Texture2D<float4> g_curvesHsv  : register(t1); // 128x1: (t4_hvh, t5_hvs, t6_svs, t7_lvs)
SamplerState g_sampClamp       : register(s0);
SamplerState g_sampWrap        : register(s1);
RWTexture2D<float4> g_outLut   : register(u0);

[numthreads(8, 8, 1)]
void cs_lut_builder(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 1024u || tid.y >= 32u) return;

    float vx = ((float)tid.x + 0.5f) / 1024.0f;
    float vy = ((float)tid.y + 0.5f) / 32.0f;

    float r0_y = vx - g_lutCb[0].y;
    float r0_z = vy - g_lutCb[0].z;
    float r1_x = r0_y * g_lutCb[0].x;
    float r0_x = r1_x - floor(r1_x);
    float r0_w = r0_y - (r0_x / max(g_lutCb[0].x, 1e-6f));
    float3 c = float3(r0_x, r0_z, r0_w) * g_lutCb[0].w;

    // LMS White Balance (cb0[119])
    float3 lms = float3(
        dot(c, float3(0.390405f, 0.549941f, 0.008926f)),
        dot(c, float3(0.070842f, 0.963172f, 0.001358f)),
        dot(c, float3(0.023108f, 0.128021f, 0.936245f))
    );
    lms *= g_lutCb[1].xyz;
    c = float3(
        dot(lms, float3( 2.858470f, -1.628790f, -0.024891f)),
        dot(lms, float3(-0.210182f,  1.158200f,  0.000324f)),
        dot(lms, float3(-0.041812f, -0.118169f,  1.068670f))
    );

    // LogC Contrast around mid-gray (cb0[124].z) + Color Filter (cb0[120].xyz)
    c = max(c * 5.555556f + 0.047996f, 1e-12f);
    float3 logc = (log2(c) * 0.073500f - 0.027552f) * g_lutCb[6].z + 0.027552f;
    c = (exp2(logc * 13.605482f) - 0.047996f) * 0.180000f;
    c = max(c * g_lutCb[2].xyz, 0.0f);

    // Split Toning in gamma 1/2.2 space (cb0[132] shadows + balance, cb0[133] highlights)
    c = safe_pow3(c, float3(0.454545f, 0.454545f, 0.454545f));
    float luma_st = dot(min(c, 1.0f), float3(0.212673f, 0.715152f, 0.072175f));
    float t_hi = saturate(luma_st + g_lutCb[14].w);
    float t_sh = 1.0f - t_hi;
    c = softlight3(c, t_sh * (g_lutCb[14].xyz - 0.5f) + 0.5f);
    c = softlight3(c, t_hi * (g_lutCb[15].xyz - 0.5f) + 0.5f);
    c = safe_pow3(c, float3(2.2f, 2.2f, 2.2f));

    // Channel Mixer (cb0[121..123])
    float3 cm = float3(
        dot(c, g_lutCb[3].xyz),
        dot(c, g_lutCb[4].xyz),
        dot(c, g_lutCb[5].xyz)
    );

    // Shadows / Midtones / Highlights (cb0[128..131])
    float luma_smh = dot(cm, float3(0.212673f, 0.715152f, 0.072175f));
    float u0 = saturate((luma_smh - g_lutCb[13].x) / max(g_lutCb[13].y - g_lutCb[13].x, 1e-6f));
    float u1 = saturate((luma_smh - g_lutCb[13].z) / max(g_lutCb[13].w - g_lutCb[13].z, 1e-6f));
    float w_sh = 1.0f - u0 * u0 * (3.0f - 2.0f * u0);
    float w_hi = u1 * u1 * (3.0f - 2.0f * u1);
    float w_mid = 1.0f - w_sh - w_hi;
    c = cm * g_lutCb[11].xyz * w_mid + cm * g_lutCb[10].xyz * w_sh + cm * g_lutCb[12].xyz * w_hi;

    // Lift / Gamma / Gain (cb0[125..127])
    c = c * g_lutCb[9].xyz + g_lutCb[7].xyz;
    float3 sgn = float3(
        (c.x > 0.0f) ? 1.0f : ((c.x < 0.0f) ? -1.0f : 0.0f),
        (c.y > 0.0f) ? 1.0f : ((c.y < 0.0f) ? -1.0f : 0.0f),
        (c.z > 0.0f) ? 1.0f : ((c.z < 0.0f) ? -1.0f : 0.0f)
    );
    c = sgn * safe_pow3(abs(c), g_lutCb[8].xyz);

    // HSV Hue Shift + Secondary Curves t4..t7 + Global Saturation (cb0[124].xy)
    float orig_luma = dot(c, float3(0.212673f, 0.715152f, 0.072175f));
    float4 K = float4(0.0f, -1.0f / 3.0f, 2.0f / 3.0f, -1.0f);
    float4 p = (c.g >= c.b) ? float4(c.gb, K.xy) : float4(c.bg, K.wz);
    float4 q = (c.r >= p.x) ? float4(c.r, p.yzx) : float4(p.xyw, c.r);
    float d = q.x - min(q.w, q.y);
    float h = abs(q.z + (q.w - q.y) / (6.0f * d + 1e-4f));
    float s = d / (q.x + 1e-4f);
    float v = q.x;

    float h_shift = h + g_lutCb[6].x;
    float c_t4 = saturate(g_curvesHsv.SampleLevel(g_sampWrap, float2(h_shift, 0.5f), 0.0f).x);
    float c_t7 = saturate(g_curvesHsv.SampleLevel(g_sampClamp, float2(orig_luma, 0.5f), 0.0f).w);
    float h_final = frac(h_shift + c_t4 - 0.5f);
    float3 rgb_h = v * (1.0f + s * (saturate(abs(frac(h_final + float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f)) * 6.0f - 3.0f) - 1.0f) - 1.0f));
    float luma_h = dot(rgb_h, float3(0.212673f, 0.715152f, 0.072175f));
    float c_t5 = saturate(g_curvesHsv.SampleLevel(g_sampWrap, float2(h, 0.5f), 0.0f).y);
    float c_t6 = saturate(g_curvesHsv.SampleLevel(g_sampClamp, float2(s, 0.5f), 0.0f).z);
    float sat_mult = (2.0f * c_t7) * (2.0f * c_t5) * (2.0f * c_t6) * g_lutCb[6].y;
    c = luma_h + (rgb_h - luma_h) * sat_mult;

    // Master (t0) & RGB (t1..t3) 1D curves with +0.5/128 half-texel offset
    float3 cu0 = c + 0.00390625f;
    float3 cm0 = float3(
        saturate(g_curvesRgba.SampleLevel(g_sampClamp, float2(cu0.r, 0.5f), 0.0f).x),
        saturate(g_curvesRgba.SampleLevel(g_sampClamp, float2(cu0.g, 0.5f), 0.0f).x),
        saturate(g_curvesRgba.SampleLevel(g_sampClamp, float2(cu0.b, 0.5f), 0.0f).x)
    );
    float3 cu1 = cm0 + 0.00390625f;
    float3 out_c = float3(
        saturate(g_curvesRgba.SampleLevel(g_sampClamp, float2(cu1.r, 0.5f), 0.0f).y),
        saturate(g_curvesRgba.SampleLevel(g_sampClamp, float2(cu1.g, 0.5f), 0.0f).z),
        saturate(g_curvesRgba.SampleLevel(g_sampClamp, float2(cu1.b, 0.5f), 0.0f).w)
    );
    g_outLut[tid.xy] = float4(out_c, 1.0f);
}

// ============================================================================
// 2. Bloom Pyramid CS (Prefilter 3561ff0f + BlurH d96e289f + BlurV 025016bf + Upsample cff43f66)
// ============================================================================
cbuffer BloomStepCb : register(b0) {
    float4 g_bloomDims;   // (dst_w, dst_h, 1/src_w, 1/src_h)
    float4 g_bloomParams; // (scatter, clamp_max, threshold, 0)
};
Texture2D<float4> g_bloomSrc0 : register(t0);
Texture2D<float4> g_bloomSrc1 : register(t1);
RWTexture2D<float4> g_bloomDst : register(u0);

[numthreads(8, 8, 1)]
void cs_bloom_prefilter(uint3 tid : SV_DispatchThreadID) {
    uint dw = (uint)g_bloomDims.x;
    uint dh = (uint)g_bloomDims.y;
    if (tid.x >= dw || tid.y >= dh) return;

    float2 uv = (float2(tid.xy) + 0.5f) / float2((float)dw, (float)dh);
    float4 s = g_bloomSrc0.SampleLevel(g_sampClamp, uv, 0.0f);
    // Multiply by foreground coverage in alpha so background clear_color never emits fake bloom!
    float3 c = sanitize3(s.rgb, 65504.0f) * saturate(s.a);
    c = min(c, g_bloomParams.y);

    float thresh = max(g_bloomParams.z, 0.0f);
    float br = max(c.r, max(c.g, c.b));
    float rq = clamp(br - thresh + thresh * 0.5f, 0.0f, thresh);
    rq = (rq * rq) / (2.0f * thresh + 1e-4f);
    float w = max(rq, br - thresh) / max(br, 1e-4f);
    g_bloomDst[tid.xy] = float4(c * max(w, 0.0f), 1.0f);
}

[numthreads(8, 8, 1)]
void cs_bloom_blur_h(uint3 tid : SV_DispatchThreadID) {
    uint dw = (uint)g_bloomDims.x;
    uint dh = (uint)g_bloomDims.y;
    if (tid.x >= dw || tid.y >= dh) return;

    float2 uv = (float2(tid.xy) + 0.5f) / float2((float)dw, (float)dh);
    float tx = g_bloomDims.z; // 1.0 / src_w
    float3 acc =
        g_bloomSrc0.SampleLevel(g_sampClamp, uv - float2(8.0f * tx, 0.0f), 0.0f).rgb * 0.01621622f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv - float2(6.0f * tx, 0.0f), 0.0f).rgb * 0.05405405f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv - float2(4.0f * tx, 0.0f), 0.0f).rgb * 0.12162162f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv - float2(2.0f * tx, 0.0f), 0.0f).rgb * 0.19459459f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv,                           0.0f).rgb * 0.22702703f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv + float2(2.0f * tx, 0.0f), 0.0f).rgb * 0.19459459f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv + float2(4.0f * tx, 0.0f), 0.0f).rgb * 0.12162162f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv + float2(6.0f * tx, 0.0f), 0.0f).rgb * 0.05405405f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv + float2(8.0f * tx, 0.0f), 0.0f).rgb * 0.01621622f;
    g_bloomDst[tid.xy] = float4(acc, 1.0f);
}

[numthreads(8, 8, 1)]
void cs_bloom_blur_v(uint3 tid : SV_DispatchThreadID) {
    uint dw = (uint)g_bloomDims.x;
    uint dh = (uint)g_bloomDims.y;
    if (tid.x >= dw || tid.y >= dh) return;

    float2 uv = (float2(tid.xy) + 0.5f) / float2((float)dw, (float)dh);
    float ty = g_bloomDims.w; // 1.0 / src_h
    float3 acc =
        g_bloomSrc0.SampleLevel(g_sampClamp, uv - float2(0.0f, 3.23076923f * ty), 0.0f).rgb * 0.07027027f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv - float2(0.0f, 1.38461538f * ty), 0.0f).rgb * 0.31621622f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv,                                  0.0f).rgb * 0.22702703f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv + float2(0.0f, 1.38461538f * ty), 0.0f).rgb * 0.31621622f +
        g_bloomSrc0.SampleLevel(g_sampClamp, uv + float2(0.0f, 3.23076923f * ty), 0.0f).rgb * 0.07027027f;
    g_bloomDst[tid.xy] = float4(acc, 1.0f);
}

[numthreads(8, 8, 1)]
void cs_bloom_upsample(uint3 tid : SV_DispatchThreadID) {
    uint dw = (uint)g_bloomDims.x;
    uint dh = (uint)g_bloomDims.y;
    if (tid.x >= dw || tid.y >= dh) return;

    float2 uv = (float2(tid.xy) + 0.5f) / float2((float)dw, (float)dh);
    float3 hi = g_bloomSrc0.SampleLevel(g_sampClamp, uv, 0.0f).rgb;
    float3 lo = g_bloomSrc1.SampleLevel(g_sampClamp, uv, 0.0f).rgb;
    g_bloomDst[tid.xy] = float4(lerp(hi, lo, g_bloomParams.x), 1.0f);
}

// ============================================================================
// 3. UberPost + FinalBlit sRGB CS (exact match to ps=e421195205c41396 + b1a9819f)
// ============================================================================
cbuffer UberPostCb : register(b0) {
    float4 g_uberDims;      // (out_w, out_h, flip_y, effective_exposure)
    float4 g_uberLutParams; // cb0[127]: (1/1024, 1/32, 31.0, post_exposure)
    float4 g_uberBloom;     // (effective_bloom_intensity, tint_r, tint_g, tint_b)
    float4 g_uberVigColor;  // cb0[136]: (r, g, b, aspect)
    float4 g_uberVigParams; // cb0[137]: (cx, cy, intensity, smoothness)
    float4 g_uberFinal;     // cb0[142]: (brightness, sat_offset, contrast_offset, 0)
};
Texture2D<float4> g_uberHdr   : register(t0);
Texture2D<float4> g_uberBlmTex: register(t1);
Texture2D<float4> g_uberLutTex: register(t2);
RWTexture2D<unorm float4> g_uberOut : register(u0);

float3 aces_rrt_odt(float3 ap0) {
    float mn = max(min(ap0.x, min(ap0.y, ap0.z)), 1e-4f);
    float mx = max(ap0.x, max(ap0.y, ap0.z));
    float sat = (max(mx, 1e-4f) - mn) / max(mx, 0.01f);

    float y = ap0.x, z = ap0.y, w = ap0.z;
    float chroma_sq = max(w * (w - z) + z * (z - y) + y * (w - y), 0.0f);
    float r2_x = y + z + w + 1.75f * sqrt(chroma_sq);
    float r2_y = r2_x * (1.0f / 3.0f);
    float r2_z = sat - 0.4f;
    float r2_w = max(1.0f - abs(r2_z * 2.5f), 0.0f);
    float sgn = (r2_z >= 0.0f) ? 1.0f : -1.0f;
    float glow_sub = 0.025f * (1.0f + sgn * (1.0f - r2_w * r2_w));
    float mid_glow = (0.08f / max(r2_y, 1e-12f) - 0.5f) * glow_sub;
    float glow = (r2_x >= 0.48f) ? 0.0f : mid_glow;
    glow = (r2_x <= 0.16f) ? glow_sub : glow;

    float3 ap0_g = ap0 * (1.0f + glow);
    float r3_y = ap0_g.x, r3_z = ap0_g.y, r3_w = ap0_g.z;

    bool achrom = (r3_z == r3_y) && (r3_w == r3_z);
    float hy = (r3_z - r3_w) * 1.7320508f;
    float hx = 2.0f * r3_y - r3_z - r3_w;
    float hue = achrom ? 0.0f : degrees(atan2(hy, hx));
    if (hue < -180.0f) hue += 360.0f;
    if (hue > 180.0f) hue -= 360.0f;
    float fh = max(1.0f - abs(hue * (1.0f / 67.5f)), 0.0f);
    fh = fh * fh * (3.0f - 2.0f * fh);
    fh = fh * fh;
    float r3_x = r3_y + 0.18f * (0.03f - r3_y) * sat * fh;
    float3 ap0_mod = float3(r3_x, r3_z, r3_w);

    float3 ap1 = max(float3(
        dot(ap0_mod, float3( 1.451439f, -0.236511f, -0.214929f)),
        dot(ap0_mod, float3(-0.076554f,  1.176230f, -0.099676f)),
        dot(ap0_mod, float3( 0.008316f, -0.006032f,  0.997716f))
    ), 0.0f);
    float lum1 = dot(ap1, float3(0.272229f, 0.674082f, 0.053689f));
    ap1 = lum1 + 0.96f * (ap1 - lum1);

    float3 num = ap1 * (2.785085f * ap1 + 0.107772f);
    float3 den = ap1 * (2.936045f * ap1 + 0.887122f) + 0.806889f;
    float3 ts = num / den;

    float3 xyz = float3(
        dot(ts, float3( 0.662454f, 0.134004f, 0.156188f)),
        dot(ts, float3( 0.272229f, 0.674082f, 0.053690f)),
        dot(ts, float3(-0.005575f, 0.004061f, 1.010339f))
    );
    float s_xyz = max(xyz.x + xyz.y + xyz.z, 1e-4f);
    float2 xy_c = xyz.xy / s_xyz;
    float Y_new = safe_pow(clamp(xyz.y, 0.0f, 65504.0f), 0.981100f);
    float Y_div_y = Y_new / max(xy_c.y, 1e-4f);
    float3 xyz2 = float3(xy_c.x * Y_div_y, Y_new, (1.0f - xy_c.x - xy_c.y) * Y_div_y);

    float3 ap1_2 = float3(
        dot(xyz2, float3( 1.641023f, -0.324803f, -0.236425f)),
        dot(xyz2, float3(-0.663663f,  1.615332f,  0.016756f)),
        dot(xyz2, float3( 0.011722f, -0.008284f,  0.988395f))
    );
    float lum2 = dot(ap1_2, float3(0.272229f, 0.674082f, 0.053689f));
    ap1_2 = lum2 + 0.93f * (ap1_2 - lum2);

    float3 xyz3 = float3(
        dot(ap1_2, float3( 0.662454f, 0.134004f, 0.156188f)),
        dot(ap1_2, float3( 0.272229f, 0.674082f, 0.053690f)),
        dot(ap1_2, float3(-0.005575f, 0.004061f, 1.010339f))
    );
    float3 xyz_d65 = float3(
        dot(xyz3, float3( 0.987224f, -0.006113f, 0.015953f)),
        dot(xyz3, float3(-0.007598f,  1.001860f, 0.005330f)),
        dot(xyz3, float3( 0.003073f, -0.005096f, 1.081680f))
    );
    return float3(
        dot(xyz_d65, float3( 3.240970f, -1.537383f, -0.498611f)),
        dot(xyz_d65, float3(-0.969244f,  1.875968f,  0.041555f)),
        dot(xyz_d65, float3( 0.055630f, -0.203977f,  1.056972f))
    );
}

float linear_to_srgb1(float x) {
    float c = saturate(x);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * safe_pow(c, 1.0f / 2.4f) - 0.055f);
}

[numthreads(8, 8, 1)]
void cs_uber_post(uint3 tid : SV_DispatchThreadID) {
    uint ow = (uint)g_uberDims.x;
    uint oh = (uint)g_uberDims.y;
    if (tid.x >= ow || tid.y >= oh) return;

    uint src_y = (g_uberDims.z > 0.5f) ? (oh - 1u - tid.y) : tid.y;
    float2 uv = float2((float)tid.x + 0.5f, (float)src_y + 0.5f) / float2((float)ow, (float)oh);

    float3 hdr = sanitize3(g_uberHdr.Load(int3((int)tid.x, (int)src_y, 0)).rgb, 65504.0f);
    float3 blm = sanitize3(g_uberBlmTex.SampleLevel(g_sampClamp, uv, 0.0f).rgb, 65504.0f);
    float3 c = hdr + blm * g_uberBloom.x * g_uberBloom.yzw;

    if (g_uberVigParams.z > 0.0f) {
        float2 d = abs(uv - g_uberVigParams.xy) * g_uberVigParams.z;
        d.x *= g_uberVigColor.w;
        float v = safe_pow(saturate(1.0f - dot(d, d)), g_uberVigParams.w);
        c *= lerp(g_uberVigColor.xyz, float3(1.0f, 1.0f, 1.0f), v);
    }

    c *= g_uberDims.w; // post_exposure * scene.exposure

    // Custom Luminance-Ratio ACES RRT+ODT
    float3 ap0_rgb = float3(
        dot(c, float3(0.439701f, 0.382978f, 0.177335f)),
        dot(c, float3(0.089792f, 0.813423f, 0.096762f)),
        dot(c, float3(0.017544f, 0.111544f, 0.870704f))
    );
    float3 aces_full = aces_rrt_odt(ap0_rgb);
    float Y = dot(c, float3(0.212673f, 0.715152f, 0.072175f));
    float3 ap0_gray = Y * float3(1.000014f, 0.999977f, 0.999792f);
    float3 aces_gray = aces_rrt_odt(ap0_gray);
    float3 ratio_rgb = (Y > 1e-7f) ? (c * (aces_gray / Y)) : float3(0.0f, 0.0f, 0.0f);
    float t = saturate((Y - 2.0f) * (1.0f / 3.0f));
    t = t * t * (3.0f - 2.0f * t);
    float3 tm = saturate(lerp(ratio_rgb, aces_full, t));

    // Trilinear sample 1024x32 color grading strip LUT
    float b_scaled = tm.b * g_uberLutParams.z;
    float b0 = floor(b_scaled);
    float bf = b_scaled - b0;
    float u_base = (tm.r * g_uberLutParams.z + 0.5f) * g_uberLutParams.x;
    float v_coord = (tm.g * g_uberLutParams.z + 0.5f) * g_uberLutParams.y;
    float u0 = b0 * g_uberLutParams.y + u_base;
    float u1 = u0 + g_uberLutParams.y;
    float3 s0 = g_uberLutTex.SampleLevel(g_sampClamp, float2(u0, v_coord), 0.0f).rgb;
    float3 s1 = g_uberLutTex.SampleLevel(g_sampClamp, float2(u1, v_coord), 0.0f).rgb;
    float3 graded = lerp(s0, s1, bf);

    // Final contrast / brightness / saturation (cb0[142])
    float con = (g_uberFinal.z + 10.0f) * 0.1f;
    float sat = (g_uberFinal.y + 10.0f) * 0.1f;
    graded = (graded * g_uberFinal.x - 0.5f) * con + 0.5f;
    float lum_f = dot(graded, float3(0.2126f, 0.7152f, 0.0722f));
    graded = lum_f + sat * (graded - lum_f);

    float3 srgb = float3(
        linear_to_srgb1(graded.r),
        linear_to_srgb1(graded.g),
        linear_to_srgb1(graded.b)
    );
    g_uberOut[tid.xy] = float4(srgb, 1.0f);
}
"#;

#[derive(Debug, Clone)]
pub struct IngamePostParams {
    pub lut_cb: [[f32; 4]; 16],
    pub curves_rgba: [[f32; 4]; 128],
    pub curves_hsv: [[f32; 4]; 128],
    pub bloom_params: [f32; 4],
    pub uber_lut_params: [f32; 4],
    pub uber_bloom_tint: [f32; 4],
    pub uber_vignette_color: [f32; 4],
    pub uber_vignette_params: [f32; 4],
    pub uber_final_grade: [f32; 4],
    pub scene_exposure: f32,
    pub bloom_scale: f32,
    pub flip_y: bool,
}

struct IngamePostPipelines {
    cs_lut: ID3D11ComputeShader,
    cs_bloom_prefilter: ID3D11ComputeShader,
    cs_bloom_blur_h: ID3D11ComputeShader,
    cs_bloom_blur_v: ID3D11ComputeShader,
    cs_bloom_upsample: ID3D11ComputeShader,
    cs_uber: ID3D11ComputeShader,
}

pub struct Dx11Renderer {
    pub device: ID3D11Device,
    pub ctx: ID3D11DeviceContext,
    pub wic: IWICImagingFactory,
    pub tex_cache: HashMap<(PathBuf, Option<bool>), (ID3D11ShaderResourceView, u32, u32)>,
    pub vs_cache: HashMap<PathBuf, (ID3D11VertexShader, Vec<u8>)>,
    pub ps_cache: HashMap<PathBuf, (ID3D11PixelShader, Vec<u8>)>,
    pub cs_cache: HashMap<PathBuf, ID3D11ComputeShader>,
    pub samp_wrap: ID3D11SamplerState,
    pub samp_clamp: ID3D11SamplerState,
    pub samp_cmp_le: ID3D11SamplerState,
    pub samp_cmp_ge: ID3D11SamplerState,
    pub white_srv: ID3D11ShaderResourceView,
    pub black_srv: ID3D11ShaderResourceView,
    pub flat_nrm_srv: ID3D11ShaderResourceView,
    #[allow(dead_code)]
    hdr_sanitize_cs: Option<ID3D11ComputeShader>,
    ingame_post: Option<IngamePostPipelines>,
}

impl Dx11Renderer {
    pub fn new() -> Result<Self> {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let wic: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                    .context("CoCreateInstance IWICImagingFactory")?;

            let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
            let mut device: Option<ID3D11Device> = None;
            let mut ctx: Option<ID3D11DeviceContext> = None;
            let mut out_fl = D3D_FEATURE_LEVEL_11_0;
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                windows::Win32::Foundation::HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                Some(&mut out_fl),
                Some(&mut ctx),
            )
            .context("D3D11CreateDevice HARDWARE")?;
            let device = device.ok_or_else(|| anyhow!("null D3D11Device"))?;
            let ctx = ctx.ok_or_else(|| anyhow!("null D3D11DeviceContext"))?;

            let samp_wrap = Self::create_sampler(
                &device,
                D3D11_FILTER_ANISOTROPIC,
                D3D11_TEXTURE_ADDRESS_WRAP,
                D3D11_COMPARISON_NEVER,
            )?;
            let samp_clamp = Self::create_sampler(
                &device,
                D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_COMPARISON_NEVER,
            )?;
            let samp_cmp_le = Self::create_sampler(
                &device,
                D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_COMPARISON_LESS_EQUAL,
            )?;
            let samp_cmp_ge = Self::create_sampler(
                &device,
                D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_COMPARISON_GREATER_EQUAL,
            )?;

            let white_srv =
                Self::create_1x1_srv(&device, [255, 255, 255, 255], DXGI_FORMAT_R8G8B8A8_UNORM)?;
            let black_srv =
                Self::create_1x1_srv(&device, [0, 0, 0, 255], DXGI_FORMAT_R8G8B8A8_UNORM)?;
            let flat_nrm_srv =
                Self::create_1x1_srv(&device, [128, 127, 0, 0], DXGI_FORMAT_R8G8B8A8_UNORM)?;

            Ok(Self {
                device,
                ctx,
                wic,
                tex_cache: HashMap::new(),
                vs_cache: HashMap::new(),
                ps_cache: HashMap::new(),
                cs_cache: HashMap::new(),
                samp_wrap,
                samp_clamp,
                samp_cmp_le,
                samp_cmp_ge,
                white_srv,
                black_srv,
                flat_nrm_srv,
                hdr_sanitize_cs: None,
                ingame_post: None,
            })
        }
    }

    unsafe fn create_sampler(
        device: &ID3D11Device,
        filter: D3D11_FILTER,
        addr: D3D11_TEXTURE_ADDRESS_MODE,
        cmp: D3D11_COMPARISON_FUNC,
    ) -> Result<ID3D11SamplerState> {
        let desc = D3D11_SAMPLER_DESC {
            Filter: filter,
            AddressU: addr,
            AddressV: addr,
            AddressW: addr,
            MipLODBias: 0.0,
            MaxAnisotropy: 16,
            ComparisonFunc: cmp,
            BorderColor: [0.0, 0.0, 0.0, 0.0],
            MinLOD: 0.0,
            MaxLOD: D3D11_FLOAT32_MAX,
        };
        let mut s = None;
        device.CreateSamplerState(&desc, Some(&mut s))?;
        Ok(s.unwrap())
    }

    pub fn create_wrap_sampler_biased(&self, mip_lod_bias: f32) -> Result<ID3D11SamplerState> {
        unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_ANISOTROPIC,
                AddressU: D3D11_TEXTURE_ADDRESS_WRAP,
                AddressV: D3D11_TEXTURE_ADDRESS_WRAP,
                AddressW: D3D11_TEXTURE_ADDRESS_WRAP,
                MipLODBias: mip_lod_bias,
                MaxAnisotropy: 16,
                ComparisonFunc: D3D11_COMPARISON_NEVER,
                BorderColor: [0.0, 0.0, 0.0, 0.0],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut s = None;
            self.device.CreateSamplerState(&desc, Some(&mut s))?;
            Ok(s.unwrap())
        }
    }

    #[allow(dead_code)]
    pub fn create_clamp_sampler_biased(&self, mip_lod_bias: f32) -> Result<ID3D11SamplerState> {
        unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MipLODBias: mip_lod_bias,
                MaxAnisotropy: 16,
                ComparisonFunc: D3D11_COMPARISON_NEVER,
                BorderColor: [0.0, 0.0, 0.0, 0.0],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut s = None;
            self.device.CreateSamplerState(&desc, Some(&mut s))?;
            Ok(s.unwrap())
        }
    }

    unsafe fn create_1x1_srv(
        device: &ID3D11Device,
        rgba: [u8; 4],
        fmt: DXGI_FORMAT,
    ) -> Result<ID3D11ShaderResourceView> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: 1,
            Height: 1,
            MipLevels: 1,
            ArraySize: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: rgba.as_ptr() as *const _,
            SysMemPitch: 4,
            SysMemSlicePitch: 4,
        };
        let mut tex = None;
        device.CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
        let tex = tex.unwrap();
        let mut srv = None;
        device.CreateShaderResourceView(&tex, None, Some(&mut srv))?;
        Ok(srv.unwrap())
    }

    pub fn create_1x1_r16_srv(&self, val: u16) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1,
                Height: 1,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R16_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: &val as *const u16 as *const _,
                SysMemPitch: 2,
                SysMemSlicePitch: 2,
            };
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
            let tex = tex.unwrap();
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&tex, None, Some(&mut srv))?;
            Ok(srv.unwrap())
        }
    }

    #[allow(dead_code)]
    pub fn create_1x1_cube_srv(&self, rgba: [u8; 4]) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1,
                Height: 1,
                MipLevels: 1,
                ArraySize: 6,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_TEXTURECUBE.0 as u32,
                ..Default::default()
            };
            let subs = [D3D11_SUBRESOURCE_DATA {
                pSysMem: rgba.as_ptr() as *const _,
                SysMemPitch: 4,
                SysMemSlicePitch: 4,
            }; 6];
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(subs.as_ptr()), Some(&mut tex))?;
            let tex = tex.unwrap();
            let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D_SRV_DIMENSION_TEXTURECUBE,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D11_TEXCUBE_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                    },
                },
            };
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
            Ok(srv.unwrap())
        }
    }

    #[allow(dead_code)]
    pub fn create_1x1_array_srv(&self, rgba: [u8; 4]) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1,
                Height: 1,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: rgba.as_ptr() as *const _,
                SysMemPitch: 4,
                SysMemSlicePitch: 4,
            };
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
            let tex = tex.unwrap();
            let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                    },
                },
            };
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
            Ok(srv.unwrap())
        }
    }

    /// Ensures an SRV bound to a `Texture2DArray` slot has `D3D_SRV_DIMENSION_TEXTURE2DARRAY`.
    /// If `srv` is a `TEXTURE2D` view, creates a 1-slice `TEXTURE2DARRAY` SRV over the same
    /// underlying GPU resource (zero memory copy, eliminates `DEVICE_DRAW_VIEW_DIMENSION_MISMATCH`).
    #[allow(dead_code)]
    pub fn ensure_array_srv(
        &self,
        srv: &ID3D11ShaderResourceView,
    ) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            srv.GetDesc(&mut desc);
            if desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURE2DARRAY {
                return Ok(srv.clone());
            }
            if desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURE2D {
                let res = srv.GetResource().context("SRV GetResource")?;
                let t2d = desc.Anonymous.Texture2D;
                let arr_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: desc.Format,
                    ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                            MostDetailedMip: t2d.MostDetailedMip,
                            MipLevels: t2d.MipLevels,
                            FirstArraySlice: 0,
                            ArraySize: 1,
                        },
                    },
                };
                let mut out = None;
                self.device
                    .CreateShaderResourceView(&res, Some(&arr_desc), Some(&mut out))
                    .context("CreateShaderResourceView TEXTURE2DARRAY")?;
                return Ok(out.unwrap());
            }
            Ok(srv.clone())
        }
    }

    /// Ensures an SRV bound to a `TextureCube` slot has `TEXTURECUBE` / `TEXTURECUBEARRAY`
    /// dimension, falling back to a 1x1 solid cubemap if a non-cube resource was loaded.
    #[allow(dead_code)]
    pub fn ensure_cube_srv(
        &self,
        srv: &ID3D11ShaderResourceView,
        fallback_rgba: [u8; 4],
    ) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            srv.GetDesc(&mut desc);
            if desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURECUBE
                || desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURECUBEARRAY
            {
                return Ok(srv.clone());
            }
        }
        self.create_1x1_cube_srv(fallback_rgba)
    }

    #[allow(dead_code)]
    pub fn load_texture_srv(
        &mut self,
        path: &Path,
        force_srgb: Option<bool>,
    ) -> Result<ID3D11ShaderResourceView> {
        Ok(self.load_texture_srv_with_dims(path, force_srgb)?.0)
    }

    pub fn load_texture_srv_with_dims(
        &mut self,
        path: &Path,
        force_srgb: Option<bool>,
    ) -> Result<(ID3D11ShaderResourceView, u32, u32)> {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let key = (canon.clone(), force_srgb);
        if let Some(cached) = self.tex_cache.get(&key) {
            return Ok(cached.clone());
        }

        let ext = canon
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let (srv, width, height) = if ext == "dds" {
            let img = load_dds(&canon)?;
            let (res_fmt, srv_fmt) = if let Some(srgb) = force_srgb {
                let sf = apply_srgb_override(img.srv_format, srgb);
                let rf = if is_typeless_format(img.format) {
                    img.format
                } else {
                    apply_srgb_override(img.format, srgb)
                };
                (rf, sf)
            } else {
                (img.format, img.srv_format)
            };

            let slice_count = img
                .array_size
                .checked_mul(if img.is_cube { 6 } else { 1 })
                .context("DDS slice count overflow")?;
            let misc_flags = if img.is_cube {
                D3D11_RESOURCE_MISC_TEXTURECUBE.0 as u32
            } else {
                0
            };

            unsafe {
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: img.width,
                    Height: img.height,
                    MipLevels: img.mip_count,
                    ArraySize: slice_count,
                    Format: res_fmt,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_IMMUTABLE,
                    BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                    MiscFlags: misc_flags,
                    ..Default::default()
                };
                let subs: Vec<D3D11_SUBRESOURCE_DATA> = img
                    .mips
                    .iter()
                    .map(|m| D3D11_SUBRESOURCE_DATA {
                        pSysMem: m.data.as_ptr() as *const _,
                        SysMemPitch: m.row_pitch,
                        SysMemSlicePitch: m.data.len() as u32,
                    })
                    .collect();
                let mut tex = None;
                self.device
                    .CreateTexture2D(&desc, Some(subs.as_ptr()), Some(&mut tex))
                    .with_context(|| {
                        format!(
                            "CreateTexture2D DDS fmt={:?} ({}x{}, mips={}, slices={}, cube={}) {}",
                            res_fmt,
                            img.width,
                            img.height,
                            img.mip_count,
                            slice_count,
                            img.is_cube,
                            canon.display()
                        )
                    })?;
                let tex = tex.unwrap();

                let srv_desc = if img.is_cube && img.array_size > 1 {
                    D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: srv_fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURECUBEARRAY,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            TextureCubeArray: D3D11_TEXCUBE_ARRAY_SRV {
                                MostDetailedMip: 0,
                                MipLevels: img.mip_count,
                                First2DArrayFace: 0,
                                NumCubes: img.array_size,
                            },
                        },
                    }
                } else if img.is_cube {
                    D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: srv_fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURECUBE,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            TextureCube: D3D11_TEXCUBE_SRV {
                                MostDetailedMip: 0,
                                MipLevels: img.mip_count,
                            },
                        },
                    }
                } else if img.array_size > 1 {
                    D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: srv_fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                                MostDetailedMip: 0,
                                MipLevels: img.mip_count,
                                FirstArraySlice: 0,
                                ArraySize: img.array_size,
                            },
                        },
                    }
                } else {
                    D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: srv_fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: img.mip_count,
                            },
                        },
                    }
                };

                let mut srv = None;
                self.device
                    .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))
                    .with_context(|| {
                        format!(
                            "CreateShaderResourceView DDS srv_fmt={:?} {}",
                            srv_fmt,
                            canon.display()
                        )
                    })?;
                (srv.unwrap(), img.width, img.height)
            }
        } else {
            // Decode PNG/JPG via WIC and auto-generate full mipmaps on GPU.
            let use_srgb = force_srgb.unwrap_or_else(|| has_srgb_filename_hint(&canon));
            unsafe {
                let wide: Vec<u16> = canon.as_os_str().encode_wide().chain(Some(0)).collect();
                let decoder = self
                    .wic
                    .CreateDecoderFromFilename(
                        PCWSTR(wide.as_ptr()),
                        None,
                        GENERIC_READ,
                        WICDecodeMetadataCacheOnDemand,
                    )
                    .with_context(|| format!("WIC decode {}", canon.display()))?;
                let frame = decoder.GetFrame(0)?;
                let mut w = 0u32;
                let mut h = 0u32;
                frame.GetSize(&mut w, &mut h)?;
                if w == 0 || h == 0 {
                    bail!("WIC decoded zero-sized image {}x{}: {}", w, h, canon.display());
                }
                let conv = self.wic.CreateFormatConverter()?;
                conv.Initialize(
                    &frame,
                    &GUID_WICPixelFormat32bppRGBA,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeCustom,
                )?;
                let stride = w.checked_mul(4).context("WIC row stride overflow")?;
                let total_bytes = (stride as usize)
                    .checked_mul(h as usize)
                    .context("WIC image byte size overflow")?;
                let mut buf = vec![0u8; total_bytes];
                conv.CopyPixels(std::ptr::null(), stride, &mut buf)?;
                let fmt = if use_srgb {
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                } else {
                    DXGI_FORMAT_R8G8B8A8_UNORM
                };
                // Skip GPU mip generation for 1D/multi-row LUT strips (e.g. 256x10 Toon Ramp
                // `!S!=aabbfc25.jpg`) and tiny placeholder textures (<= 32px on either axis):
                // `GenerateMips` averages unrelated adjacent rows at Mip 1+, causing contour
                // banding whenever steep N·L derivatives select Mip 1+.
                let srv = if w.min(h) <= 32 {
                    let desc = D3D11_TEXTURE2D_DESC {
                        Width: w,
                        Height: h,
                        MipLevels: 1,
                        ArraySize: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_IMMUTABLE,
                        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                        ..Default::default()
                    };
                    let init = D3D11_SUBRESOURCE_DATA {
                        pSysMem: buf.as_ptr() as *const _,
                        SysMemPitch: stride,
                        SysMemSlicePitch: total_bytes as u32,
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture2D(&desc, Some(&init), Some(&mut tex))
                        .with_context(|| {
                            format!(
                                "CreateTexture2D WIC 1-mip ({}x{}, {:?}) {}",
                                w,
                                h,
                                fmt,
                                canon.display()
                            )
                        })?;
                    let tex = tex.unwrap();
                    let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: 1,
                            },
                        },
                    };
                    let mut srv = None;
                    self.device
                        .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
                    srv.unwrap()
                } else {
                    let desc = D3D11_TEXTURE2D_DESC {
                        Width: w,
                        Height: h,
                        MipLevels: 0,
                        ArraySize: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_DEFAULT,
                        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0)
                            as u32,
                        MiscFlags: D3D11_RESOURCE_MISC_GENERATE_MIPS.0 as u32,
                        ..Default::default()
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture2D(&desc, None, Some(&mut tex))
                        .with_context(|| {
                            format!(
                                "CreateTexture2D WIC ({}x{}, {:?}) {}",
                                w,
                                h,
                                fmt,
                                canon.display()
                            )
                        })?;
                    let tex = tex.unwrap();
                    self.ctx.UpdateSubresource(
                        &tex,
                        0,
                        None,
                        buf.as_ptr() as *const _,
                        stride,
                        0,
                    );
                    let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                            },
                        },
                    };
                    let mut srv = None;
                    self.device
                        .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
                    let srv = srv.unwrap();
                    self.ctx.GenerateMips(&srv);
                    srv
                };
                (srv, w, h)
            }
        };

        let entry = (srv, width, height);
        self.tex_cache.insert(key, entry.clone());
        Ok(entry)
    }

    pub fn load_vs(&mut self, bin_path: &Path) -> Result<(ID3D11VertexShader, Vec<u8>)> {
        let key = fs::canonicalize(bin_path).unwrap_or_else(|_| bin_path.to_path_buf());
        if let Some(v) = self.vs_cache.get(&key) {
            return Ok(v.clone());
        }
        let code = fs::read(bin_path).with_context(|| format!("read VS {}", bin_path.display()))?;
        unsafe {
            let mut vs = None;
            self.device
                .CreateVertexShader(&code, None, Some(&mut vs))
                .with_context(|| format!("CreateVertexShader {}", bin_path.display()))?;
            let pair = (vs.unwrap(), code);
            self.vs_cache.insert(key, pair.clone());
            Ok(pair)
        }
    }

    #[allow(dead_code)]
    pub fn load_ps(&mut self, bin_path: &Path) -> Result<ID3D11PixelShader> {
        Ok(self.load_ps_with_code(bin_path)?.0)
    }

    pub fn load_ps_with_code(&mut self, bin_path: &Path) -> Result<(ID3D11PixelShader, Vec<u8>)> {
        let key = fs::canonicalize(bin_path).unwrap_or_else(|_| bin_path.to_path_buf());
        if let Some(p) = self.ps_cache.get(&key) {
            return Ok(p.clone());
        }
        let code = fs::read(bin_path).with_context(|| format!("read PS {}", bin_path.display()))?;
        unsafe {
            let mut ps = None;
            self.device
                .CreatePixelShader(&code, None, Some(&mut ps))
                .with_context(|| format!("CreatePixelShader {}", bin_path.display()))?;
            let pair = (ps.unwrap(), code);
            self.ps_cache.insert(key, pair.clone());
            Ok(pair)
        }
    }

    pub fn load_cs_hlsl(&mut self, hlsl_path: &Path) -> Result<ID3D11ComputeShader> {
        let canon = fs::canonicalize(hlsl_path).unwrap_or_else(|_| hlsl_path.to_path_buf());
        if let Some(c) = self.cs_cache.get(&canon) {
            return Ok(c.clone());
        }
        if !canon.exists() {
            bail!("HLSL file not found: {}", hlsl_path.display());
        }
        unsafe {
            let wide: Vec<u16> = canon.as_os_str().encode_wide().chain(Some(0)).collect();
            // D3D_COMPILE_STANDARD_FILE_INCLUDE == ((ID3DInclude*)(UINT_PTR)1)
            // ID3DInclude is a non-IUnknown interface (no Drop/Release in windows-core).
            let std_include = ID3DInclude::from_raw(1usize as *mut std::ffi::c_void);
            let mut blob: Option<ID3DBlob> = None;
            let mut errs: Option<ID3DBlob> = None;
            let hr = D3DCompileFromFile(
                PCWSTR(wide.as_ptr()),
                None,
                &std_include,
                PCSTR(b"main\0".as_ptr()),
                PCSTR(b"cs_5_0\0".as_ptr()),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut blob,
                Some(&mut errs),
            );
            if let Err(err) = hr {
                let msg = errs
                    .map(|e| {
                        std::slice::from_raw_parts(
                            e.GetBufferPointer() as *const u8,
                            e.GetBufferSize(),
                        )
                    })
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                bail!(
                    "D3DCompileFromFile failed for {} ({}): {}",
                    hlsl_path.display(),
                    err,
                    msg.trim()
                );
            }
            let blob = blob.ok_or_else(|| anyhow!("D3DCompileFromFile returned null blob"))?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer() as *const u8,
                blob.GetBufferSize(),
            );
            let mut cs = None;
            self.device
                .CreateComputeShader(bytes, None, Some(&mut cs))
                .with_context(|| format!("CreateComputeShader {}", hlsl_path.display()))?;
            let cs = cs.unwrap();
            self.cs_cache.insert(canon, cs.clone());
            Ok(cs)
        }
    }

    /// Execute a 3DMigoto CB-patching Compute Shader directly on the GPU!
    /// Binds: `cs-cb0 = orig_cb_bytes`, `cs-t120 = IniParams(128x1 float4 with ini_idx = ini_val)`,
    /// `cs-u0 = RWBuffer<uint4>` (pre-initialized with `orig_cb_bytes`).
    /// Returns the patched constant buffer bytes (identical length to `orig_cb_bytes`).
    pub fn run_cb_patch_cs(
        &mut self,
        hlsl_path: &Path,
        orig_cb_bytes: &[u8],
        ini_idx: usize,
        ini_val: [f32; 4],
    ) -> Result<Vec<u8>> {
        if ini_idx >= 128 {
            bail!(
                "CB patch ini_idx {} out of range (must be < 128) for {}",
                ini_idx,
                hlsl_path.display()
            );
        }
        let cs = self.load_cs_hlsl(hlsl_path)?;
        let padded_len = ((orig_cb_bytes.len() + 15) / 16).max(1) * 16;
        let n_vec4 = padded_len / 16;
        let mut cb_in_bytes = orig_cb_bytes.to_vec();
        cb_in_bytes.resize(padded_len, 0);

        unsafe {
            // b0 input constant buffer
            let cb_in = self.create_buffer(&cb_in_bytes, D3D11_BIND_CONSTANT_BUFFER, 0)?;

            // t120 IniParams Texture1D<float4> (128 elements)
            let mut ini_data = vec![0.0f32; 128 * 4];
            ini_data[ini_idx * 4..ini_idx * 4 + 4].copy_from_slice(&ini_val);
            let t1d_desc = D3D11_TEXTURE1D_DESC {
                Width: 128,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let t1d_init = D3D11_SUBRESOURCE_DATA {
                pSysMem: ini_data.as_ptr() as *const _,
                SysMemPitch: (128 * 16) as u32,
                SysMemSlicePitch: (128 * 16) as u32,
            };
            let mut t1d = None;
            self.device
                .CreateTexture1D(&t1d_desc, Some(&t1d_init), Some(&mut t1d))?;
            let t1d = t1d.unwrap();
            let mut ini_srv = None;
            self.device
                .CreateShaderResourceView(&t1d, None, Some(&mut ini_srv))?;
            let ini_srv = ini_srv.unwrap();

            // u0 RWBuffer<uint4>, pre-initialized with cb_in_bytes so untouched elements never read VRAM garbage
            let uav_buf_desc = D3D11_BUFFER_DESC {
                ByteWidth: padded_len as u32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                ..Default::default()
            };
            let uav_init = D3D11_SUBRESOURCE_DATA {
                pSysMem: cb_in_bytes.as_ptr() as *const _,
                SysMemPitch: 0,
                SysMemSlicePitch: 0,
            };
            let mut uav_buf = None;
            self.device
                .CreateBuffer(&uav_buf_desc, Some(&uav_init), Some(&mut uav_buf))?;
            let uav_buf = uav_buf.unwrap();

            let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32A32_UINT,
                ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D11_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: n_vec4 as u32,
                        Flags: 0,
                    },
                },
            };
            let mut uav = None;
            self.device
                .CreateUnorderedAccessView(&uav_buf, Some(&uav_desc), Some(&mut uav))?;
            let uav = uav.unwrap();

            // Staging readback buffer
            let stg_desc = D3D11_BUFFER_DESC {
                ByteWidth: padded_len as u32,
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            };
            let mut stg = None;
            self.device
                .CreateBuffer(&stg_desc, None, Some(&mut stg))?;
            let stg = stg.unwrap();

            self.ctx.CSSetShader(&cs, None);
            self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb_in)]));
            self.ctx
                .CSSetShaderResources(120, Some(&[Some(ini_srv)]));
            self.ctx
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(uav)), None);
            self.ctx.Dispatch(((n_vec4 as u32) + 63) / 64, 1, 1);

            // Unbind all CS resources (UAV, SRV, CB, shader) before copy & return
            let empty_cb: [Option<ID3D11Buffer>; 1] = [None];
            let empty_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShaderResources(120, Some(&empty_srv));
            self.ctx.CSSetConstantBuffers(0, Some(&empty_cb));
            self.ctx.CSSetShader(None, None);
            self.ctx.CopyResource(&stg, &uav_buf);

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.ctx
                .Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let out =
                std::slice::from_raw_parts(mapped.pData as *const u8, orig_cb_bytes.len()).to_vec();
            self.ctx.Unmap(&stg, 0);
            Ok(out)
        }
    }

    /// Sanitize an `R16G16B16A16_FLOAT` HDR texture on the GPU before DLSS evaluation:
    /// replaces NaN RGB with `0.0` (NaN alpha with `1.0`), clamps negatives to `0.0`,
    /// and clamps `+Inf` / `> 65504.0` to `65504.0` (`[0, 1]` for alpha).
    /// Runs in-place when `tex` has `D3D11_BIND_UNORDERED_ACCESS`, or via a temporary UAV texture otherwise.
    #[allow(dead_code)]
    pub fn sanitize_hdr_uav(
        &mut self,
        tex: &ID3D11Texture2D,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let cs = if let Some(ref cached) = self.hdr_sanitize_cs {
            cached.clone()
        } else {
            unsafe {
                let mut blob: Option<ID3DBlob> = None;
                let mut errs: Option<ID3DBlob> = None;
                let hr = D3DCompile(
                    HDR_SANITIZE_CS_HLSL.as_ptr() as *const _,
                    HDR_SANITIZE_CS_HLSL.len(),
                    PCSTR(b"sanitize_hdr_uav.hlsl\0".as_ptr()),
                    None,
                    None,
                    PCSTR(b"main\0".as_ptr()),
                    PCSTR(b"cs_5_0\0".as_ptr()),
                    D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS,
                    0,
                    &mut blob,
                    Some(&mut errs),
                );
                if let Err(err) = hr {
                    let msg = errs
                        .map(|e| {
                            std::slice::from_raw_parts(
                                e.GetBufferPointer() as *const u8,
                                e.GetBufferSize(),
                            )
                        })
                        .map(|b| String::from_utf8_lossy(b).into_owned())
                        .unwrap_or_default();
                    bail!("HDR sanitize CS compile failed ({}): {}", err, msg.trim());
                }
                let blob = blob.unwrap();
                let bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer() as *const u8,
                    blob.GetBufferSize(),
                );
                let mut compiled = None;
                self.device
                    .CreateComputeShader(bytes, None, Some(&mut compiled))?;
                let compiled = compiled.unwrap();
                self.hdr_sanitize_cs = Some(compiled.clone());
                compiled
            }
        };

        unsafe {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            tex.GetDesc(&mut desc);
            let has_uav = (desc.BindFlags & (D3D11_BIND_UNORDERED_ACCESS.0 as u32)) != 0;

            let (target_tex, temp_tex): (ID3D11Texture2D, Option<ID3D11Texture2D>) = if has_uav {
                (tex.clone(), None)
            } else {
                let tmp_desc = D3D11_TEXTURE2D_DESC {
                    Width: desc.Width,
                    Height: desc.Height,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: desc.Format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                    ..Default::default()
                };
                let mut tmp = None;
                self.device
                    .CreateTexture2D(&tmp_desc, None, Some(&mut tmp))?;
                let tmp = tmp.unwrap();
                self.ctx.CopyResource(&tmp, tex);
                (tmp.clone(), Some(tmp))
            };

            let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: desc.Format,
                ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 },
                },
            };
            let mut uav = None;
            self.device
                .CreateUnorderedAccessView(&target_tex, Some(&uav_desc), Some(&mut uav))?;
            let uav = uav.unwrap();

            self.ctx.CSSetShader(&cs, None);
            self.ctx
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(uav)), None);
            self.ctx.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShader(None, None);

            if let Some(tmp) = temp_tex {
                self.ctx.CopyResource(tex, &tmp);
            }
        }
        Ok(())
    }

    fn compile_embedded_cs(&self, src: &[u8], name: &[u8], entry: &[u8]) -> Result<ID3D11ComputeShader> {
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            let mut errs: Option<ID3DBlob> = None;
            let hr = D3DCompile(
                src.as_ptr() as *const _,
                src.len(),
                PCSTR(name.as_ptr()),
                None,
                None,
                PCSTR(entry.as_ptr()),
                PCSTR(b"cs_5_0\0".as_ptr()),
                D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS,
                0,
                &mut blob,
                Some(&mut errs),
            );
            if let Err(err) = hr {
                let msg = errs
                    .map(|e| {
                        std::slice::from_raw_parts(
                            e.GetBufferPointer() as *const u8,
                            e.GetBufferSize(),
                        )
                    })
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                bail!(
                    "Embedded CS compile failed ({}): {}",
                    err,
                    msg.trim()
                );
            }
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer() as *const u8,
                blob.GetBufferSize(),
            );
            let mut compiled = None;
            self.device
                .CreateComputeShader(bytes, None, Some(&mut compiled))?;
            Ok(compiled.unwrap())
        }
    }

    fn ensure_ingame_post_pipelines(&mut self) -> Result<()> {
        if self.ingame_post.is_some() {
            return Ok(());
        }
        let name = b"ingame_post.hlsl\0";
        let p = IngamePostPipelines {
            cs_lut: self.compile_embedded_cs(INGAME_POST_HLSL, name, b"cs_lut_builder\0")?,
            cs_bloom_prefilter: self.compile_embedded_cs(INGAME_POST_HLSL, name, b"cs_bloom_prefilter\0")?,
            cs_bloom_blur_h: self.compile_embedded_cs(INGAME_POST_HLSL, name, b"cs_bloom_blur_h\0")?,
            cs_bloom_blur_v: self.compile_embedded_cs(INGAME_POST_HLSL, name, b"cs_bloom_blur_v\0")?,
            cs_bloom_upsample: self.compile_embedded_cs(INGAME_POST_HLSL, name, b"cs_bloom_upsample\0")?,
            cs_uber: self.compile_embedded_cs(INGAME_POST_HLSL, name, b"cs_uber_post\0")?,
        };
        self.ingame_post = Some(p);
        Ok(())
    }

    /// Run Azur Promilia's actual GPU `LutBuilder` (1024x32 FP16) + 6-Mip `Bloom` +
    /// Custom Luminance-Ratio ACES `UberPost` + IEC `linear_to_srgb` pipeline.
    /// `hdr_rgba` is row-major `[r, g, b, fg_mask]` of length `width * height`.
    pub fn run_ingame_post(
        &mut self,
        hdr_rgba: &[[f32; 4]],
        width: u32,
        height: u32,
        params: &IngamePostParams,
    ) -> Result<Vec<u8>> {
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }
        if hdr_rgba.len() != (width as usize) * (height as usize) {
            bail!(
                "run_ingame_post: hdr_rgba len {} != {}x{}",
                hdr_rgba.len(),
                width,
                height
            );
        }
        self.ensure_ingame_post_pipelines()?;
        let pipes = self.ingame_post.as_ref().unwrap();
        let cs_lut = pipes.cs_lut.clone();
        let cs_pref = pipes.cs_bloom_prefilter.clone();
        let cs_bh = pipes.cs_bloom_blur_h.clone();
        let cs_bv = pipes.cs_bloom_blur_v.clone();
        let cs_up = pipes.cs_bloom_upsample.clone();
        let cs_uber = pipes.cs_uber.clone();

        unsafe {
            let create_rw_tex = |w: u32, h: u32, fmt: DXGI_FORMAT| -> Result<(ID3D11Texture2D, ID3D11ShaderResourceView, ID3D11UnorderedAccessView)> {
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: w,
                    Height: h,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32,
                    ..Default::default()
                };
                let mut tex = None;
                self.device.CreateTexture2D(&desc, None, Some(&mut tex))?;
                let tex = tex.unwrap();
                let mut srv = None;
                self.device.CreateShaderResourceView(&tex, None, Some(&mut srv))?;
                let mut uav = None;
                self.device.CreateUnorderedAccessView(&tex, None, Some(&mut uav))?;
                Ok((tex, srv.unwrap(), uav.unwrap()))
            };

            let create_curve_srv = |curve: &[[f32; 4]; 128]| -> Result<ID3D11ShaderResourceView> {
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: 128,
                    Height: 1,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Usage: D3D11_USAGE_IMMUTABLE,
                    BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                    ..Default::default()
                };
                let init = D3D11_SUBRESOURCE_DATA {
                    pSysMem: curve.as_ptr() as *const _,
                    SysMemPitch: 128 * 16,
                    SysMemSlicePitch: 128 * 16,
                };
                let mut tex = None;
                self.device.CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
                let mut srv = None;
                self.device.CreateShaderResourceView(&tex.unwrap(), None, Some(&mut srv))?;
                Ok(srv.unwrap())
            };

            let f32_bytes = |floats: &[f32]| -> &[u8] {
                std::slice::from_raw_parts(floats.as_ptr() as *const u8, floats.len() * 4)
            };

            let samps = [Some(self.samp_clamp.clone()), Some(self.samp_wrap.clone())];
            self.ctx.CSSetSamplers(0, Some(&samps));

            // 1. Build 1024x32 R16G16B16A16_FLOAT LUT on GPU
            let (_lut_tex, lut_srv, lut_uav) = create_rw_tex(1024, 32, DXGI_FORMAT_R16G16B16A16_FLOAT)?;
            let curves_rgba_srv = create_curve_srv(&params.curves_rgba)?;
            let curves_hsv_srv = create_curve_srv(&params.curves_hsv)?;
            let lut_cb_flat: &[f32] = std::slice::from_raw_parts(params.lut_cb.as_ptr() as *const f32, 64);
            let lut_cb_buf = self.create_buffer(f32_bytes(lut_cb_flat), D3D11_BIND_CONSTANT_BUFFER, 0)?;

            self.ctx.CSSetShader(&cs_lut, None);
            self.ctx.CSSetConstantBuffers(0, Some(&[Some(lut_cb_buf)]));
            self.ctx.CSSetShaderResources(0, Some(&[Some(curves_rgba_srv), Some(curves_hsv_srv)]));
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(lut_uav)), None);
            self.ctx.Dispatch(1024 / 8, 32 / 8, 1);
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);

            // 2. Upload linear HDR + foreground mask (R32G32B32A32_FLOAT)
            let hdr_desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let hdr_init = D3D11_SUBRESOURCE_DATA {
                pSysMem: hdr_rgba.as_ptr() as *const _,
                SysMemPitch: width * 16,
                SysMemSlicePitch: width * height * 16,
            };
            let mut hdr_tex = None;
            self.device.CreateTexture2D(&hdr_desc, Some(&hdr_init), Some(&mut hdr_tex))?;
            let mut hdr_srv = None;
            self.device.CreateShaderResourceView(&hdr_tex.unwrap(), None, Some(&mut hdr_srv))?;
            let hdr_srv = hdr_srv.unwrap();

            // 3. Optional 6-Mip Bloom Pyramid
            let eff_bloom_intensity = (params.uber_bloom_tint[0] * params.bloom_scale).max(0.0);
            let bloom_srv = if eff_bloom_intensity > 1e-6 {
                let mut mips: Vec<(u32, u32, ID3D11ShaderResourceView, ID3D11UnorderedAccessView)> = Vec::new();
                let mut mw = (width / 2).max(1);
                let mut mh = (height / 2).max(1);
                for level in 0..6 {
                    let (_t, s, u) = create_rw_tex(mw, mh, DXGI_FORMAT_R16G16B16A16_FLOAT)?;
                    mips.push((mw, mh, s, u));
                    if level == 5 || (mw <= 4 && mh <= 4) {
                        break;
                    }
                    mw = (mw / 2).max(1);
                    mh = (mh / 2).max(1);
                }

                // Prefilter -> mip[0]
                {
                    let (w0, h0, _, ref u0) = mips[0];
                    let cb_data = [
                        w0 as f32,
                        h0 as f32,
                        1.0 / (width as f32),
                        1.0 / (height as f32),
                        params.bloom_params[0],
                        params.bloom_params[1],
                        params.bloom_params[2],
                        params.bloom_params[3],
                    ];
                    let cb = self.create_buffer(f32_bytes(&cb_data), D3D11_BIND_CONSTANT_BUFFER, 0)?;
                    self.ctx.CSSetShader(&cs_pref, None);
                    self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb)]));
                    self.ctx.CSSetShaderResources(0, Some(&[Some(hdr_srv.clone()), None]));
                    self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(u0.clone())), None);
                    self.ctx.Dispatch((w0 + 7) / 8, (h0 + 7) / 8, 1);
                    self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
                }

                // Downsample BlurH -> tempH -> BlurV -> mip[i]
                for i in 1..mips.len() {
                    let (pw, ph, prev_srv, _) = (mips[i - 1].0, mips[i - 1].1, mips[i - 1].2.clone(), ());
                    let (cw, ch, _, cur_uav) = (mips[i].0, mips[i].1, (), mips[i].3.clone());
                    let (_th_tex, th_srv, th_uav) = create_rw_tex(cw, ch, DXGI_FORMAT_R16G16B16A16_FLOAT)?;

                    let cb_h_data = [
                        cw as f32,
                        ch as f32,
                        1.0 / (pw as f32),
                        1.0 / (ph as f32),
                        params.bloom_params[0],
                        params.bloom_params[1],
                        params.bloom_params[2],
                        0.0,
                    ];
                    let cb_h = self.create_buffer(f32_bytes(&cb_h_data), D3D11_BIND_CONSTANT_BUFFER, 0)?;
                    self.ctx.CSSetShader(&cs_bh, None);
                    self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb_h)]));
                    self.ctx.CSSetShaderResources(0, Some(&[Some(prev_srv), None]));
                    self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(th_uav)), None);
                    self.ctx.Dispatch((cw + 7) / 8, (ch + 7) / 8, 1);
                    self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);

                    let cb_v_data = [
                        cw as f32,
                        ch as f32,
                        1.0 / (cw as f32),
                        1.0 / (ch as f32),
                        params.bloom_params[0],
                        params.bloom_params[1],
                        params.bloom_params[2],
                        0.0,
                    ];
                    let cb_v = self.create_buffer(f32_bytes(&cb_v_data), D3D11_BIND_CONSTANT_BUFFER, 0)?;
                    self.ctx.CSSetShader(&cs_bv, None);
                    self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb_v)]));
                    self.ctx.CSSetShaderResources(0, Some(&[Some(th_srv), None]));
                    self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(cur_uav)), None);
                    self.ctx.Dispatch((cw + 7) / 8, (ch + 7) / 8, 1);
                    self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
                }

                // Upsample cascade from coarsest mip back to mip[0] resolution
                let mut low_srv = mips.last().unwrap().2.clone();
                if mips.len() >= 2 {
                    self.ctx.CSSetShader(&cs_up, None);
                    for i in (0..mips.len() - 1).rev() {
                        let (hw, hh, hi_srv) = (mips[i].0, mips[i].1, mips[i].2.clone());
                        let (_up_tex, up_srv, up_uav) = create_rw_tex(hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT)?;
                        let cb_u_data = [
                            hw as f32,
                            hh as f32,
                            0.0,
                            0.0,
                            params.bloom_params[0],
                            params.bloom_params[1],
                            params.bloom_params[2],
                            0.0,
                        ];
                        let cb_u = self.create_buffer(f32_bytes(&cb_u_data), D3D11_BIND_CONSTANT_BUFFER, 0)?;
                        self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb_u)]));
                        self.ctx.CSSetShaderResources(0, Some(&[Some(hi_srv), Some(low_srv)]));
                        self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(up_uav)), None);
                        self.ctx.Dispatch((hw + 7) / 8, (hh + 7) / 8, 1);
                        self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
                        low_srv = up_srv;
                    }
                }
                low_srv
            } else {
                self.black_srv.clone()
            };

            // 4. UberPost + FinalBlit sRGB -> R8G8B8A8_UNORM
            let (out_tex, _out_srv, out_uav) = create_rw_tex(width, height, DXGI_FORMAT_R8G8B8A8_UNORM)?;
            let eff_exp = params.uber_lut_params[3] * params.scene_exposure;
            let uber_cb_data = [
                width as f32,
                height as f32,
                if params.flip_y { 1.0 } else { 0.0 },
                eff_exp,
                params.uber_lut_params[0],
                params.uber_lut_params[1],
                params.uber_lut_params[2],
                params.uber_lut_params[3],
                eff_bloom_intensity,
                params.uber_bloom_tint[1],
                params.uber_bloom_tint[2],
                params.uber_bloom_tint[3],
                params.uber_vignette_color[0],
                params.uber_vignette_color[1],
                params.uber_vignette_color[2],
                params.uber_vignette_color[3],
                params.uber_vignette_params[0],
                params.uber_vignette_params[1],
                params.uber_vignette_params[2],
                params.uber_vignette_params[3],
                params.uber_final_grade[0],
                params.uber_final_grade[1],
                params.uber_final_grade[2],
                params.uber_final_grade[3],
            ];
            let uber_cb = self.create_buffer(f32_bytes(&uber_cb_data), D3D11_BIND_CONSTANT_BUFFER, 0)?;
            self.ctx.CSSetShader(&cs_uber, None);
            self.ctx.CSSetConstantBuffers(0, Some(&[Some(uber_cb)]));
            self.ctx.CSSetShaderResources(0, Some(&[Some(hdr_srv), Some(bloom_srv), Some(lut_srv)]));
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(out_uav)), None);
            self.ctx.Dispatch((width + 7) / 8, (height + 7) / 8, 1);

            // Cleanly unbind all CS resources before staging readback
            let empty_srvs: [Option<ID3D11ShaderResourceView>; 3] = [None, None, None];
            let empty_cbs: [Option<ID3D11Buffer>; 1] = [None];
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShaderResources(0, Some(&empty_srvs));
            self.ctx.CSSetConstantBuffers(0, Some(&empty_cbs));
            self.ctx.CSSetShader(None, None);

            // Readback R8G8B8A8_UNORM
            let stg_desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            };
            let mut stg = None;
            self.device.CreateTexture2D(&stg_desc, None, Some(&mut stg))?;
            let stg = stg.unwrap();
            self.ctx.CopyResource(&stg, &out_tex);

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.ctx.Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let row_pitch = mapped.RowPitch as usize;
            let src_ptr = mapped.pData as *const u8;
            let row_len = (width as usize) * 4;
            let mut rgba = vec![0u8; row_len * (height as usize)];
            for y in 0..height as usize {
                let src_row = std::slice::from_raw_parts(src_ptr.add(y * row_pitch), row_len);
                rgba[y * row_len..(y + 1) * row_len].copy_from_slice(src_row);
            }
            self.ctx.Unmap(&stg, 0);
            Ok(rgba)
        }
    }

    /// Decode a `128x1` `LutBuilder` curve texture (`ps-t0..t7`, either WIC `.jpg`/`.png` where
    /// 3DMigoto applied an extra sRGB curve, or linear `.dds`). Resamples to 128 entries if needed.
    pub fn load_lut_curve_128(&self, path: &Path) -> Result<[f32; 128]> {
        fn srgb_u8_to_linear(u: u8) -> f32 {
            let x = (u as f32) / 255.0;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        }
        fn f16_bits_to_f32(h: u16) -> f32 {
            let sign = ((h >> 15) & 1) as u32;
            let exp = ((h >> 10) & 0x1F) as u32;
            let frac = (h & 0x3FF) as u32;
            let bits = if exp == 0 {
                if frac == 0 {
                    sign << 31
                } else {
                    let mut f = frac;
                    let mut e = 127 - 14;
                    while (f & 0x400) == 0 {
                        f <<= 1;
                        e -= 1;
                    }
                    f &= 0x3FF;
                    (sign << 31) | (e << 23) | (f << 13)
                }
            } else if exp == 31 {
                (sign << 31) | (0xFF << 23) | (frac << 13)
            } else {
                (sign << 31) | ((exp + 112) << 23) | (frac << 13)
            };
            f32::from_bits(bits)
        }

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let samples: Vec<f32> = if ext == "dds" {
            let img = load_dds(path)?;
            let w = img.width.max(1) as usize;
            let raw = &img.mips[0].data;
            match img.format {
                DXGI_FORMAT_R16_FLOAT
                | DXGI_FORMAT_R16G16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_FLOAT => {
                    let step = (raw.len() / w).max(2);
                    (0..w)
                        .map(|i| {
                            let off = i * step;
                            f16_bits_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])).clamp(0.0, 1.0)
                        })
                        .collect()
                }
                DXGI_FORMAT_R32_FLOAT
                | DXGI_FORMAT_R32G32_FLOAT
                | DXGI_FORMAT_R32G32B32A32_FLOAT => {
                    let step = (raw.len() / w).max(4);
                    (0..w)
                        .map(|i| {
                            let off = i * step;
                            f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
                                .clamp(0.0, 1.0)
                        })
                        .collect()
                }
                _ => {
                    let step = (raw.len() / w).max(1);
                    (0..w).map(|i| (raw[i * step] as f32) / 255.0).collect()
                }
            }
        } else {
            unsafe {
                let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
                let decoder = self.wic.CreateDecoderFromFilename(
                    PCWSTR(wide.as_ptr()),
                    None,
                    GENERIC_READ,
                    WICDecodeMetadataCacheOnDemand,
                )?;
                let frame = decoder.GetFrame(0)?;
                let mut w = 0u32;
                let mut h = 0u32;
                frame.GetSize(&mut w, &mut h)?;
                if w == 0 || h == 0 {
                    bail!("zero-sized LutBuilder curve image {}", path.display());
                }
                let conv = self.wic.CreateFormatConverter()?;
                conv.Initialize(
                    &frame,
                    &GUID_WICPixelFormat32bppRGBA,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeCustom,
                )?;
                let stride = w * 4;
                let mut buf = vec![0u8; (stride * h) as usize];
                conv.CopyPixels(std::ptr::null(), stride, &mut buf)?;
                // 3DMigoto WIC dumper adds `!S!=` when saving UNORM curve SRVs as JPG/PNG,
                // encoding linear [0..1] values through an extra sRGB curve (`0.5 -> 188`).
                let undo_wic_srgb = has_srgb_filename_hint(path) || ext == "jpg" || ext == "jpeg";
                (0..w as usize)
                    .map(|i| {
                        let r = buf[i * 4];
                        if undo_wic_srgb {
                            srgb_u8_to_linear(r)
                        } else {
                            (r as f32) / 255.0
                        }
                    })
                    .collect()
            }
        };

        let mut out = [0.0f32; 128];
        if samples.len() == 128 {
            out.copy_from_slice(&samples);
        } else if !samples.is_empty() {
            let last = (samples.len() - 1) as f32;
            for i in 0..128 {
                let p = ((i as f32) / 127.0) * last;
                let i0 = (p.floor() as usize).min(samples.len() - 1);
                let i1 = (i0 + 1).min(samples.len() - 1);
                let f = p - (i0 as f32);
                out[i] = (samples[i0] * (1.0 - f) + samples[i1] * f).clamp(0.0, 1.0);
            }
        }
        Ok(out)
    }

    pub fn create_buffer(
        &self,
        bytes: &[u8],
        bind: D3D11_BIND_FLAG,
        misc: u32,
    ) -> Result<ID3D11Buffer> {
        let mut padded = bytes.to_vec();
        if bind == D3D11_BIND_CONSTANT_BUFFER {
            let align = ((padded.len() + 15) / 16) * 16;
            padded.resize(align.max(16), 0);
        } else if padded.is_empty() {
            padded.resize(16, 0);
        }
        unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: padded.len() as u32,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: bind.0 as u32,
                MiscFlags: misc,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: padded.as_ptr() as *const _,
                SysMemPitch: 0,
                SysMemSlicePitch: 0,
            };
            let mut buf = None;
            self.device
                .CreateBuffer(&desc, Some(&init), Some(&mut buf))?;
            Ok(buf.unwrap())
        }
    }

    /// Creates a reusable `D3D11_USAGE_DYNAMIC` constant buffer (`MAP_WRITE_DISCARD` updatable).
    #[allow(dead_code)]
    pub fn create_dynamic_cb(&self, byte_width: usize) -> Result<ID3D11Buffer> {
        let aligned = ((byte_width + 15) / 16).max(1) * 16;
        unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: aligned as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let mut buf = None;
            self.device.CreateBuffer(&desc, None, Some(&mut buf))?;
            Ok(buf.unwrap())
        }
    }

    /// Updates a `D3D11_USAGE_DYNAMIC` constant buffer with `MAP_WRITE_DISCARD`.
    #[allow(dead_code)]
    pub fn update_dynamic_cb(&self, buf: &ID3D11Buffer, bytes: &[u8]) -> Result<()> {
        unsafe {
            let mut desc = D3D11_BUFFER_DESC::default();
            buf.GetDesc(&mut desc);
            let cap = desc.ByteWidth as usize;
            if bytes.len() > cap {
                bail!(
                    "update_dynamic_cb overflow: {} bytes > buffer ByteWidth {}",
                    bytes.len(),
                    cap
                );
            }
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.ctx
                .Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.pData as *mut u8, bytes.len());
            if bytes.len() < cap {
                std::ptr::write_bytes((mapped.pData as *mut u8).add(bytes.len()), 0, cap - bytes.len());
            }
            self.ctx.Unmap(buf, 0);
            Ok(())
        }
    }

    /// Creates an input layout directly from parsed `D3D11_INPUT_ELEMENT_DESC` entries
    /// (e.g., extracted from FrameAnalysis `*-vb0=*.txt` / `*-vb1=*.txt` headers).
    #[allow(dead_code)]
    pub fn create_input_layout_from_descs(
        &self,
        vs_bytecode: &[u8],
        descs: &[D3D11_INPUT_ELEMENT_DESC],
    ) -> Result<ID3D11InputLayout> {
        unsafe {
            let mut il = None;
            self.device
                .CreateInputLayout(descs, vs_bytecode, Some(&mut il))
                .context("CreateInputLayout (from descs)")?;
            Ok(il.unwrap())
        }
    }

    /// Fallback character input layout when FrameAnalysis `.txt` element descriptors are unavailable.
    /// Handles `vb1_stride` 12 (`TEXCOORD0 @0`), 16 (`COLOR@0, UV0 R16G16@4, UV1/2@8`),
    /// 20 (`COLOR@0, UV0 R32G32@4, UV1/2@12`), and 36 (`COLOR@0, UV0@4, UV1@12, UV2@20`).
    pub fn create_character_input_layout(
        &self,
        vs_bytecode: &[u8],
        vb1_stride: u32,
    ) -> Result<ID3D11InputLayout> {
        let (uv0_fmt, uv0_off, uv1_off, uv2_off) = if vb1_stride >= 28 {
            (DXGI_FORMAT_R32G32_FLOAT, 4u32, 12u32, 20u32)
        } else if vb1_stride >= 20 {
            (DXGI_FORMAT_R32G32_FLOAT, 4u32, 12u32, 12u32)
        } else if vb1_stride == 12 {
            (DXGI_FORMAT_R16G16_FLOAT, 0u32, 4u32, 4u32)
        } else {
            (DXGI_FORMAT_R16G16_FLOAT, 4u32, 8u32, 8u32)
        };
        let elems = [
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"POSITION\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"NORMAL\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 12,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TANGENT\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 24,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"COLOR\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                InputSlot: 1,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: uv0_fmt,
                InputSlot: 1,
                AlignedByteOffset: uv0_off,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: uv1_off,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: uv2_off,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 5,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 3,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
        ];
        self.create_input_layout_from_descs(vs_bytecode, &elems)
    }
}
