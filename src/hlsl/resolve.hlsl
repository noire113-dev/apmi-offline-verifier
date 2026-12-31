// Input is RGBA16F from the scene (or DLSS). The output is the original
// CPU path's linear RGBA32F, with foreground coverage (opaque mode) or
// premultiplied linear alpha (transparent_bg mode) in alpha, before bloom.
cbuffer Resolve : register(b0) {
    float3 clearRgb;
    float exposure;
    uint2 size;
    uint frame;
    uint samples;
    uint transparentBg;
    uint3 _pad;
};
Texture2D<float4> inputTex : register(t0);
RWTexture2D<float4> result : register(u0);

float clean(float v) {
    uint u = asuint(v);
    if ((u & 0x80000000u) != 0 || u > 0x7f800000u) return 0.0f;
    return min(65504.0f, v);
}

float4 readPixel(uint2 pos) {
    float4 raw = inputTex.Load(int3(pos, 0));
    float3 rgb = float3(clean(raw.r), clean(raw.g), clean(raw.b));
    if (transparentBg != 0u) {
        // Premultiplied linear RGBA: preserve continuous [0,1] alpha directly without
        // binary 0/1 collapse or clearRgb tolerance heuristics (M28/HIGH-04).
        return float4(rgb, min(1.0f, clean(raw.a)));
    }
    bool fg = clean(raw.a) > 1e-3f || any(abs(rgb - clearRgb) >= 2e-3f);
    return float4(rgb, fg ? 1.0f : 0.0f);
}

void spatial(uint2 p, uint scale) {
    if (any(p >= size)) return;
    // Match the Rust box filter, including summation order and fp32 rounding.
    precise float4 color = 0;
    [unroll] for (uint y = 0; y < scale; ++y)
        [unroll] for (uint x = 0; x < scale; ++x)
            color += readPixel(p * scale + uint2(x, y));
    result[p] = color * (1.0f / (scale * scale));
}

[numthreads(8,8,1)] void resolve1(uint3 id : SV_DispatchThreadID) { spatial(id.xy, 1); }
[numthreads(8,8,1)] void resolve2(uint3 id : SV_DispatchThreadID) { spatial(id.xy, 2); }
[numthreads(8,8,1)] void resolve4(uint3 id : SV_DispatchThreadID) { spatial(id.xy, 4); }

// One thread per interleaved 8x8 sample set. Keep HDR sums in double precision,
// exactly count foreground pixels, and copy only these small totals back.
RWTexture2D<uint4> totals : register(u1);

[numthreads(8,8,1)]
void statistics(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID) {
    uint2 base = group.xy * 64 + lane.xy;
    precise double3 sum = 0;
    uint count = 0;
    [loop] for (uint y = 0; y < 64 && base.y + y < size.y; y += 8) {
        [loop] for (uint x = 0; x < 64 && base.x + x < size.x; x += 8) {
            float4 c = inputTex.Load(int3(base + uint2(x,y), 0));
            if (c.a > 1e-3f) {
                ++count;
                float3 rgb = (transparentBg != 0u) ? (c.rgb / c.a) : c.rgb;
                precise float3 lit = rgb * exposure;
                sum += (double3)float3(clean(lit.x), clean(lit.y), clean(lit.z));
            }
        }
    }
    uint3 lo, hi;
    // FXC 47 can abort on vector asuint(doubleN,...). Use scalar intrinsics.
    asuint(sum.x, lo.x, hi.x);
    asuint(sum.y, lo.y, hi.y);
    asuint(sum.z, lo.z, hi.z);
    totals[uint2(id.x * 2, id.y)] = uint4(lo, count);
    totals[uint2(id.x * 2 + 1, id.y)] = uint4(hi, 0);
}

// D3D11.1 extended doubles only. The host falls back to CPU Karis on other GPUs.
struct Accum { uint4 lo; uint4 hi; uint coverage; };
RWStructuredBuffer<Accum> history : register(u2);
[numthreads(8,8,1)]
void temporal(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    uint index = id.y * size.x + id.x;
    precise double4 weighted = 0;
    uint coverage = 0;
    if (frame != 0) {
        Accum prev = history[index];
        weighted = double4(asdouble(prev.lo.x, prev.hi.x), asdouble(prev.lo.y, prev.hi.y),
                           asdouble(prev.lo.z, prev.hi.z), asdouble(prev.lo.w, prev.hi.w));
        coverage = prev.coverage;
    }
    float4 c = readPixel(id.xy);
    if (transparentBg != 0u) {
        precise double a = (double)c.a;
        precise double3 premul = (double3)c.rgb;
        precise double3 straight = (a > 1e-5L) ? (premul / a) : (double3)0.0L;
        precise double luma = asdouble(0x0f9096bcu,0x3fcb367au)*straight.r
                            + asdouble(0x1c432ca5u,0x3fe6e2ebu)*straight.g
                            + asdouble(0xfec56d5du,0x3fb27bb2u)*straight.b;
        precise double weight = 1.0L / (1.0L + luma);
        weighted += double4(premul * weight, a * weight);
        float cov_f = (frame != 0) ? asfloat(coverage) : 0.0f;
        cov_f += c.a;
        coverage = asuint(cov_f);
        if (frame + 1 == samples) {
            precise double invN = 1.0L / (double)samples;
            precise double final_a = min(1.0L, (double)cov_f * invN);
            precise double3 out_premul = (weighted.a > 1e-12L)
                ? ((weighted.rgb / weighted.a) * final_a)
                : (double3)0.0L;
            result[id.xy] = float4((float3)out_premul, (float)final_a);
        } else {
            Accum next;
            asuint(weighted.x, next.lo.x, next.hi.x);
            asuint(weighted.y, next.lo.y, next.hi.y);
            asuint(weighted.z, next.lo.z, next.hi.z);
            asuint(weighted.w, next.lo.w, next.hi.w);
            next.coverage = coverage;
            history[index] = next;
        }
        return;
    }
    precise double3 rgb = (double3)c.rgb;
    // Exact IEEE 754 binary64 encodings of the three CPU luminance weights.
    precise double luma = asdouble(0x0f9096bcu,0x3fcb367au)*rgb.r
                        + asdouble(0x1c432ca5u,0x3fe6e2ebu)*rgb.g
                        + asdouble(0xfec56d5du,0x3fb27bb2u)*rgb.b;
    precise double weight = 1.0L / (1.0L + luma);
    weighted += double4(rgb * weight, weight);
    coverage += (uint)c.a;
    if (frame + 1 == samples) {
        precise double inv = 1.0L / weighted.a;
        precise double invN = 1.0L / (double)samples;
        result[id.xy] = float4((float3)(weighted.rgb * inv), (float)((double)coverage * invN));
    } else {
        Accum next;
        asuint(weighted.x, next.lo.x, next.hi.x);
        asuint(weighted.y, next.lo.y, next.hi.y);
        asuint(weighted.z, next.lo.z, next.hi.z);
        asuint(weighted.w, next.lo.w, next.hi.w);
        next.coverage = coverage;
        history[index] = next;
    }
}
