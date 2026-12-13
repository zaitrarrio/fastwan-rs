// Backend::attention_wide: single-head softmax attention, any d <= 384
// (the stock Wan VAE mid block), one query per thread, online softmax.
struct P { sq: u32, sk: u32, d: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 64u + lid.x;
    if (i >= p.sq) { return; }
    var qr: array<f32, 384>;
    var acc: array<f32, 384>;
    for (var c = 0u; c < p.d; c = c + 1u) { qr[c] = q[i * p.d + c] * p.scale; acc[c] = 0.0; }
    var m = -3.0e38;
    var l = 0.0;
    for (var j = 0u; j < p.sk; j = j + 1u) {
        var dot = 0.0;
        for (var c = 0u; c < p.d; c = c + 1u) { dot = dot + qr[c] * k[j * p.d + c]; }
        let mt = max(m, dot);
        let corr = exp(m - mt);
        l = l * corr;
        for (var c = 0u; c < p.d; c = c + 1u) { acc[c] = acc[c] * corr; }
        let pr = exp(dot - mt);
        l = l + pr;
        for (var c = 0u; c < p.d; c = c + 1u) { acc[c] = acc[c] + pr * v[j * p.d + c]; }
        m = mt;
    }
    let invl = 1.0 / l;
    for (var c = 0u; c < p.d; c = c + 1u) { out[i * p.d + c] = acc[c] * invl; }
}
