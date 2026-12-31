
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
    if (i >= vb / 40u || i >= wb / 32u || i >= ob / 40u) return;
    uint boneCount = mb / 64u;

    uint vo = i * 40u;
    float3 p = asfloat(Vertices.Load3(vo));
    float3 n = asfloat(Vertices.Load3(vo + 12u));
    float4 t = asfloat(Vertices.Load4(vo + 24u));

    uint wo = i * 32u;
    float4 w4 = asfloat(Weights.Load4(wo));
    uint4  b4 = Weights.Load4(wo + 16u);

    float3 pp = 0.0f;
    float3 nn = 0.0f;
    float3 tt = 0.0f;
    float  wSum = 0.0f;

    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        float w = (k == 0u) ? w4.x : ((k == 1u) ? w4.y : ((k == 2u) ? w4.z : w4.w));
        if (!((asuint(w) & 0x7F800000u) != 0x7F800000u && w > 0.0f)) continue;
        uint bone = (k == 0u) ? b4.x : ((k == 1u) ? b4.y : ((k == 2u) ? b4.z : b4.w));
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
