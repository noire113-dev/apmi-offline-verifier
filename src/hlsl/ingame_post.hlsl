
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
    float4 g_bloomParams; // (scatter, clamp_max, threshold, knee)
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
    // When transparent_bg == true (g_bloomDims.z > 0.5), s.rgb is already premultiplied linear
    // HDR over (0,0,0,0) background; do not multiply by alpha a second time.
    // When transparent_bg == false, multiply by foreground coverage so clear_color never blooms.
    float3 c = sanitize3(s.rgb, 65504.0f);
    if (g_bloomDims.z <= 0.5f) {
        c *= saturate(s.a);
    }
    c = min(c, g_bloomParams.y);

    float thresh = max(g_bloomParams.z, 0.0f);
    float knee = (g_bloomParams.w > 0.0f) ? g_bloomParams.w : (thresh * 0.5f);
    float br = max(c.r, max(c.g, c.b));
    float rq = clamp(br - thresh + knee, 0.0f, 2.0f * knee);
    rq = (rq * rq) / (4.0f * knee + 1e-4f);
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
    float4 g_uberFinal;     // cb0[142]: (brightness, sat_offset, contrast_offset, transparent_bg)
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
    float chroma_sq = max(w * (w - z) + z * (z - y) + y * (y - w), 0.0f);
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

    float4 hdrSample = g_uberHdr.Load(int3((int)tid.x, (int)src_y, 0));
    float3 hdr = sanitize3(hdrSample.rgb, 65504.0f);
    float fg_alpha = saturate(sanitize_pos(hdrSample.a, 1.0f));
    bool is_transparent_bg = (g_uberFinal.w > 0.5f);
    if (is_transparent_bg && fg_alpha <= 1e-5f) {
        g_uberOut[tid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float3 blm = sanitize3(g_uberBlmTex.SampleLevel(g_sampClamp, uv, 0.0f).rgb, 65504.0f);
    float3 bloom_term = blm * g_uberBloom.x * g_uberBloom.yzw;
    float3 c = is_transparent_bg
        ? sanitize3((hdr + bloom_term) / fg_alpha, 65504.0f)
        : (hdr + bloom_term);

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
    float out_a = (g_uberFinal.w > 0.5f) ? fg_alpha : 1.0f;
    g_uberOut[tid.xy] = float4(srgb, out_a);
}
