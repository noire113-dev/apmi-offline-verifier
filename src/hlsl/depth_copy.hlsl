// Extracts the 32-bit float depth plane from DXGI_FORMAT_R32G8X24_TYPELESS
// (via DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS SRV) into an R32_FLOAT texture
// so NGX DLSS never rejects stencil-bearing depth targets with 0xBAD00008.
Texture2D<float2> srcDepth : register(t0);
RWTexture2D<float> dstDepth : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h;
    dstDepth.GetDimensions(w, h);
    if (tid.x >= w || tid.y >= h) return;
    dstDepth[tid.xy] = srcDepth.Load(int3(tid.xy, 0)).x;
}
