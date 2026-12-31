
ByteAddressBuffer Vertices : register(t100);
ByteAddressBuffer Weights  : register(t101);
ByteAddressBuffer Matrices : register(t102);
RWByteAddressBuffer Output : register(u7);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint vb, wb, mb, ob;
    Vertices.GetDimensions(vb);
    Weights.GetDimensions(wb);
    Matrices.GetDimensions(mb);
    Output.GetDimensions(ob);

    uint i = tid.x;
    if (i >= vb / 40u || i >= wb / 64u || i >= ob / 40u) return;
    uint boneCount = mb / 64u;

    uint vo = i * 40u;
    float3 p = asfloat(Vertices.Load3(vo));
    float3 n = asfloat(Vertices.Load3(vo + 12u));
    float4 t = asfloat(Vertices.Load4(vo + 24u));

    uint wo = i * 64u;
    float4 w03 = asfloat(Weights.Load4(wo));
    float4 w47 = asfloat(Weights.Load4(wo + 16u));
    uint4  b03 = Weights.Load4(wo + 32u);
    uint4  b47 = Weights.Load4(wo + 48u);

    float wArr[8] = { w03.x, w03.y, w03.z, w03.w, w47.x, w47.y, w47.z, w47.w };
    uint  bArr[8] = { b03.x, b03.y, b03.z, b03.w, b47.x, b47.y, b47.z, b47.w };

    float3 pp = 0.0f;
    float3 nn = 0.0f;
    float3 tt = 0.0f;
    float  wSum = 0.0f;

    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        float w = wArr[k];
        if (!((asuint(w) & 0x7F800000u) != 0x7F800000u && w > 0.0f)) continue;
        uint bone = bArr[k];
        if (bone >= boneCount) continue;
        uint mo = bone * 64u;
        float3 r0 = asfloat(Matrices.Load3(mo));
        float3 r1 = asfloat(Matrices.Load3(mo + 16u));
        float3 r2 = asfloat(Matrices.Load3(mo + 32u));
        float3 r3 = asfloat(Matrices.Load3(mo + 48u));
        pp += (p.x * r0 + p.y * r1 + p.z * r2 + r3) * w;
        nn += (n.x * r0 + n.y * r1 + n.z * r2) * w;
        tt += (t.x * r0 + t.y * r1 + t.z * r2) * w;
        wSum += w;
    }

    if (wSum <= 1e-6f) {
        pp = p;
        nn = n;
        tt = t.xyz;
    } else {
        pp /= wSum;
        float nnLen = length(nn);
        if (nnLen > 1e-6f) {
            nn /= nnLen;
        } else {
            nn = n;
        }
        float ttLen = length(tt);
        if (ttLen > 1e-6f) {
            tt /= ttLen;
        } else {
            tt = t.xyz;
        }
    }

    Output.Store3(vo,       asuint(pp));
    Output.Store3(vo + 12u, asuint(nn));
    Output.Store4(vo + 24u, asuint(float4(tt, t.w)));
}
