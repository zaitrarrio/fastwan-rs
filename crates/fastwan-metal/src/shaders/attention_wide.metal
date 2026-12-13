// Backend::attention_wide: single-head softmax attention, any d <= 384
// (the stock Wan VAE mid block), one query per thread, online softmax.
struct P { uint sq; uint sk; uint d; float scale; };

kernel void FN(constant P& p [[buffer(0)]],
               device const float* q [[buffer(1)]],
               device const float* k [[buffer(2)]],
               device const float* v [[buffer(3)]],
               device float* out [[buffer(4)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 64u + lid.x;
    if (i >= p.sq) { return; }
    float qr[384];
    float acc[384];
    for (uint c = 0u; c < p.d; c++) { qr[c] = q[i * p.d + c] * p.scale; acc[c] = 0.0f; }
    float m = -3.0e38f;
    float l = 0.0f;
    for (uint j = 0u; j < p.sk; j++) {
        float dot = 0.0f;
        for (uint c = 0u; c < p.d; c++) { dot += qr[c] * k[j * p.d + c]; }
        float mt = max(m, dot);
        float corr = exp(m - mt);
        l *= corr;
        for (uint c = 0u; c < p.d; c++) { acc[c] *= corr; }
        float pr = exp(dot - mt);
        l += pr;
        for (uint c = 0u; c < p.d; c++) { acc[c] += pr * v[j * p.d + c]; }
        m = mt;
    }
    float invl = 1.0f / l;
    for (uint c = 0u; c < p.d; c++) { out[i * p.d + c] = acc[c] * invl; }
}
