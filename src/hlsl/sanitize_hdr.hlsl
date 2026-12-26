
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
