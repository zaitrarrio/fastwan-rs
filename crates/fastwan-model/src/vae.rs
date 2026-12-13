//! Stock Wan 2.1 VAE decoder (diffusers `AutoencoderKLWan`, decoder half):
//! the `--decoder vae` alternative to TAEHV. Loads the `vae/` folder of a
//! Wan2.1 diffusers checkpoint (`diffusion_pytorch_model.safetensors`).
//!
//! ```text
//! denormalise z·std+mean → post_quant_conv (1×1) → conv_in (causal 3³)
//! mid: resnet → single-head spatial attention (d=384) → resnet
//! 4 up stages × 3 resnets (RMSNorm+SiLU, causal 3³ convs);
//!   stages 0-1 upsample time (causal (3,1,1) conv, ×2 frames) and space ×2,
//!   stage 2 space ×2 only, stage 3 neither
//! norm_out → SiLU → conv_out → (x+1)/2
//! ```
//!
//! Exact rewrites, no approximation:
//! * **Denormalisation folds into `post_quant_conv`** (`W[o,i]·std[i]`,
//!   `b[o] + Σᵢ W[o,i]·mean[i]`), and the final `(x+1)/2` folds into
//!   `conv_out`, so the output is in `[0, 1]` like TAEHV's.
//! * **Causal Conv3d = three temporal slices of `conv2d`**: slice `dt`
//!   reads input frames shifted by `dt - 2` (zero before frame 0), weights
//!   rearranged on the host at load. The `time_conv` (3,1,1) is the same
//!   with 1×1 slices.
//! * **Temporal upsample** follows diffusers' cached decode: output frame 0
//!   is the spatial resample of input frame 0 (no `time_conv`); input frame
//!   `f ≥ 1` runs `time_conv`, whose `2c` channels split into two frames,
//!   each spatially resampled. `t` latent frames → `2t - 1` per stage.
//!
//! The whole clip decodes in one pass (no chunking): at 480×272×33 the
//! widest activation is 33×384×68×120 ≈ 104 M elements.

use fastwan_core::{
    Result,
    backend::{Act, Backend, ConvEpilogue, ConvShape},
    config::{VaeConfig, WAN21_LATENT_MEAN, WAN21_LATENT_STD},
    weights::WeightSource,
};

struct ConvW<B: Backend> {
    w: B::Weight,
    b: B::Buf,
}

/// A causal Conv3d as its three temporal slices, each a spatial conv weight
/// `[cout, cin·k²]`; the bias rides on slice 0.
struct Conv3W<B: Backend> {
    slices: [ConvW<B>; 3],
    cin: usize,
    cout: usize,
    k: usize,
}

struct ResBlock<B: Backend> {
    shortcut: Option<ConvW<B>>,
    norm1: B::Buf,
    conv1: Conv3W<B>,
    norm2: B::Buf,
    conv2: Conv3W<B>,
    cin: usize,
    cout: usize,
}

struct Attn<B: Backend> {
    norm: B::Buf,
    qkv: ConvW<B>,
    proj: ConvW<B>,
    d: usize,
}

struct Up<B: Backend> {
    /// `(3,1,1)` causal conv `c → 2c`; `None` for the spatial-only stage.
    time: Option<Conv3W<B>>,
    resample: ConvW<B>,
    cout: usize,
}

struct Stage<B: Backend> {
    resnets: Vec<ResBlock<B>>,
    up: Option<Up<B>>,
}

pub struct WanVae<B: Backend> {
    pub cfg: VaeConfig,
    post_quant: ConvW<B>,
    conv_in: Conv3W<B>,
    mid0: ResBlock<B>,
    attn: Attn<B>,
    mid1: ResBlock<B>,
    stages: Vec<Stage<B>>,
    norm_out: B::Buf,
    conv_out: Conv3W<B>,
}

fn conv_w<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cout: usize,
    cin: usize,
    k: usize,
) -> Result<ConvW<B>> {
    let shape: &[usize] = if k == 1 {
        &[cout, cin, 1, 1]
    } else {
        &[cout, cin, k, k]
    };
    // Conv2d weights in the checkpoint are [cout, cin, k, k]; the 1×1
    // post_quant/shortcut convs are Conv3d [cout, cin, 1, 1, 1], which the
    // size-1-dim-insensitive shape check also accepts as [cout, cin, 1, 1].
    Ok(ConvW {
        w: be.weight(
            &src.get(&format!("{key}.weight"), shape)?,
            cout,
            cin * k * k,
        ),
        b: be.upload(&src.get(&format!("{key}.bias"), &[cout])?),
    })
}

/// Load a causal Conv3d `[cout, cin, 3, k, k]` as three `[cout, cin·k²]`
/// slice weights. `fold` optionally rewrites (weight, bias) first (the
/// denormalisation / output-range folds).
fn conv3_w<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cout: usize,
    cin: usize,
    k: usize,
    fold: Option<&dyn Fn(&mut Vec<f32>, &mut Vec<f32>)>,
) -> Result<Conv3W<B>> {
    let mut w = src.get(&format!("{key}.weight"), &[cout, cin, 3, k, k])?;
    let mut b = src.get(&format!("{key}.bias"), &[cout])?;
    if let Some(f) = fold {
        f(&mut w, &mut b);
    }
    let zeros = vec![0f32; cout];
    let slices = std::array::from_fn(|dt| {
        // Slice dt: w[o, i, dt, :, :] gathered out of the [o, i, 3, k, k] layout.
        let mut s = vec![0f32; cout * cin * k * k];
        for o in 0..cout {
            for i in 0..cin {
                let from = ((o * cin + i) * 3 + dt) * k * k;
                let to = (o * cin + i) * k * k;
                s[to..to + k * k].copy_from_slice(&w[from..from + k * k]);
            }
        }
        ConvW {
            w: be.weight(&s, cout, cin * k * k),
            b: be.upload(if dt == 0 { &b } else { &zeros }),
        }
    });
    Ok(Conv3W {
        slices,
        cin,
        cout,
        k,
    })
}

fn res_block<B: Backend>(
    be: &B,
    src: &dyn WeightSource,
    key: &str,
    cin: usize,
    cout: usize,
) -> Result<ResBlock<B>> {
    Ok(ResBlock {
        shortcut: if cin != cout {
            Some(conv_w(
                be,
                src,
                &format!("{key}.conv_shortcut"),
                cout,
                cin,
                1,
            )?)
        } else {
            None
        },
        norm1: be.upload(&src.get(&format!("{key}.norm1.gamma"), &[cin])?),
        conv1: conv3_w(be, src, &format!("{key}.conv1"), cout, cin, 3, None)?,
        norm2: be.upload(&src.get(&format!("{key}.norm2.gamma"), &[cout])?),
        conv2: conv3_w(be, src, &format!("{key}.conv2"), cout, cout, 3, None)?,
        cin,
        cout,
    })
}

impl<B: Backend> WanVae<B> {
    /// Load the stock Wan 2.1 decoder weights.
    pub fn load(be: &B, src: &dyn WeightSource) -> Result<Self> {
        Self::load_cfg(be, VaeConfig::wan21(), src)
    }

    pub fn load_cfg(be: &B, cfg: VaeConfig, src: &dyn WeightSource) -> Result<Self> {
        let dims = cfg.dims();
        let z = cfg.latent_channels;
        // post_quant_conv with the latent denormalisation folded in.
        let mut pq_w = src.get("post_quant_conv.weight", &[z, z, 1, 1, 1])?;
        let mut pq_b = src.get("post_quant_conv.bias", &[z])?;
        for o in 0..z {
            let mut acc = pq_b[o];
            for i in 0..z {
                acc += pq_w[o * z + i] * WAN21_LATENT_MEAN[i];
                pq_w[o * z + i] *= WAN21_LATENT_STD[i];
            }
            pq_b[o] = acc;
        }
        let post_quant = ConvW {
            w: be.weight(&pq_w, z, z),
            b: be.upload(&pq_b),
        };
        let d = dims[0];
        let attn = Attn {
            norm: be.upload(&src.get("decoder.mid_block.attentions.0.norm.gamma", &[d])?),
            qkv: conv_w(
                be,
                src,
                "decoder.mid_block.attentions.0.to_qkv",
                3 * d,
                d,
                1,
            )?,
            proj: conv_w(be, src, "decoder.mid_block.attentions.0.proj", d, d, 1)?,
            d,
        };
        let mut stages = Vec::new();
        for stage in 0..4 {
            let cout = dims[stage];
            let first_in = match stage {
                0 => dims[0],
                1 | 2 => dims[2],
                _ => dims[3],
            };
            let mut resnets = Vec::new();
            for r in 0..=cfg.num_res_blocks {
                let rin = if r == 0 { first_in } else { cout };
                resnets.push(res_block(
                    be,
                    src,
                    &format!("decoder.up_blocks.{stage}.resnets.{r}"),
                    rin,
                    cout,
                )?);
            }
            let up = if stage < 3 {
                let key = format!("decoder.up_blocks.{stage}.upsamplers.0");
                let up_out = if stage < 2 { dims[2] } else { dims[3] };
                Some(Up {
                    time: if stage < 2 {
                        Some(conv3_w(
                            be,
                            src,
                            &format!("{key}.time_conv"),
                            2 * cout,
                            cout,
                            1,
                            None,
                        )?)
                    } else {
                        None
                    },
                    resample: conv_w(be, src, &format!("{key}.resample.1"), up_out, cout, 3)?,
                    cout: up_out,
                })
            } else {
                None
            };
            stages.push(Stage { resnets, up });
        }
        // conv_out with (x + 1) / 2 folded in.
        let fold_out = |w: &mut Vec<f32>, b: &mut Vec<f32>| {
            for v in w.iter_mut() {
                *v *= 0.5;
            }
            for v in b.iter_mut() {
                *v = (*v + 1.0) * 0.5;
            }
        };
        Ok(Self {
            conv_in: conv3_w(be, src, "decoder.conv_in", dims[0], z, 3, None)?,
            mid0: res_block(be, src, "decoder.mid_block.resnets.0", d, d)?,
            attn,
            mid1: res_block(be, src, "decoder.mid_block.resnets.1", d, d)?,
            stages,
            norm_out: be.upload(&src.get("decoder.norm_out.gamma", &[dims[3]])?),
            conv_out: conv3_w(be, src, "decoder.conv_out", 3, dims[3], 3, Some(&fold_out))?,
            post_quant,
            cfg,
        })
    }

    /// Decode normalised latents `[t, z, h, w]` to `[frames, 3, 8h, 8w]`
    /// in `[0, 1]`, where `frames = 4t - 3`. Returns `(buffer, frames)`.
    pub fn decode(&self, be: &B, latent: &B::Buf, t: usize, h: usize, w: usize) -> (B::Buf, usize) {
        let z = self.cfg.latent_channels;
        let mut x = conv2d(be, latent, t, z, h, w, &self.post_quant, 1, false);
        x = conv3(be, &x, t, h, w, &self.conv_in);
        let (mut t, mut h, mut w) = (t, h, w);
        let mut c = self.cfg.dims()[0];
        x = self.res(be, &x, t, h, w, &self.mid0);
        x = self.attention(be, &x, t, h, w);
        x = self.res(be, &x, t, h, w, &self.mid1);
        for stage in &self.stages {
            for r in &stage.resnets {
                x = self.res(be, &x, t, h, w, r);
                c = r.cout;
            }
            if let Some(up) = &stage.up {
                let (nx, nt, nh, nw) = self.upsample(be, &x, t, c, h, w, up);
                x = nx;
                t = nt;
                h = nh;
                w = nw;
                c = up.cout;
            }
        }
        be.channel_rms(&x, t, c, h * w, &self.norm_out, true);
        let out = conv3(be, &x, t, h, w, &self.conv_out);
        (out, t)
    }

    fn res(&self, be: &B, x: &B::Buf, t: usize, h: usize, w: usize, r: &ResBlock<B>) -> B::Buf {
        let plane = h * w;
        let shortcut = match &r.shortcut {
            Some(s) => conv2d(be, x, t, r.cin, h, w, s, 1, false),
            None => {
                let b = be.alloc(t * r.cin * plane);
                be.copy(x, 0, &b, 0, t * r.cin * plane);
                b
            }
        };
        let mut y = be.alloc(t * r.cin * plane);
        be.copy(x, 0, &y, 0, t * r.cin * plane);
        be.channel_rms(&y, t, r.cin, plane, &r.norm1, true);
        y = conv3(be, &y, t, h, w, &r.conv1);
        be.channel_rms(&y, t, r.cout, plane, &r.norm2, true);
        y = conv3(be, &y, t, h, w, &r.conv2);
        be.add_act(&y, 0, &shortcut, 0, t * r.cout * plane, Act::None);
        y
    }

    fn attention(&self, be: &B, x: &B::Buf, t: usize, h: usize, w: usize) -> B::Buf {
        let (d, plane) = (self.attn.d, h * w);
        let y = be.alloc(t * d * plane);
        be.copy(x, 0, &y, 0, t * d * plane);
        be.channel_rms(&y, t, d, plane, &self.attn.norm, false);
        let qkv = conv2d(be, &y, t, d, h, w, &self.attn.qkv, 1, false);
        let att = be.alloc(t * d * plane);
        for f in 0..t {
            // qkv frame f: [3d, plane]; each third transposes to [plane, d].
            let mut parts = Vec::new();
            for third in 0..3 {
                let chunk = be.alloc(d * plane);
                be.copy(&qkv, (f * 3 * d + third * d) * plane, &chunk, 0, d * plane);
                let tr = be.alloc(d * plane);
                be.transpose(&chunk, d, plane, &tr);
                parts.push(tr);
            }
            let o = be.alloc(plane * d);
            be.attention_wide(&parts[0], &parts[1], &parts[2], plane, plane, d, &o);
            let back = be.alloc(d * plane);
            be.transpose(&o, plane, d, &back);
            be.copy(&back, 0, &att, f * d * plane, d * plane);
        }
        let out = conv2d(be, &att, t, d, h, w, &self.attn.proj, 1, false);
        be.add_act(&out, 0, x, 0, t * d * plane, Act::None);
        out
    }

    fn upsample(
        &self,
        be: &B,
        x: &B::Buf,
        t: usize,
        c: usize,
        h: usize,
        w: usize,
        up: &Up<B>,
    ) -> (B::Buf, usize, usize, usize) {
        let plane = h * w;
        let (frames_in, nt) = match &up.time {
            Some(time) => {
                let tc = conv3(be, x, t, h, w, time); // [t, 2c, h, w]
                let nt = 2 * t - 1;
                let y = be.alloc(nt * c * plane);
                // Frame 0: input frame 0, no time_conv (diffusers' first chunk).
                be.copy(x, 0, &y, 0, c * plane);
                for f in 1..t {
                    be.copy(
                        &tc,
                        f * 2 * c * plane,
                        &y,
                        (2 * f - 1) * c * plane,
                        c * plane,
                    );
                    be.copy(
                        &tc,
                        (f * 2 * c + c) * plane,
                        &y,
                        2 * f * c * plane,
                        c * plane,
                    );
                }
                (y, nt)
            }
            None => {
                let y = be.alloc(t * c * plane);
                be.copy(x, 0, &y, 0, t * c * plane);
                (y, t)
            }
        };
        let out = conv2d(be, &frames_in, nt, c, h, w, &up.resample, 3, true);
        (out, nt, 2 * h, 2 * w)
    }
}

fn conv2d<B: Backend>(
    be: &B,
    x: &B::Buf,
    frames: usize,
    cin: usize,
    h: usize,
    w: usize,
    conv: &ConvW<B>,
    k: usize,
    upsample: bool,
) -> B::Buf {
    let cout = be.buf_len(&conv.b);
    let s = ConvShape {
        frames,
        cin_a: cin,
        cin_b: 0,
        cout,
        h,
        w,
        upsample,
        k,
    };
    let out = be.alloc(s.out_len());
    be.conv2d(
        x,
        None,
        &s,
        &conv.w,
        Some(&conv.b),
        ConvEpilogue::None,
        &out,
    );
    out
}

/// Causal Conv3d: slice `dt` reads frames shifted by `dt - 2`.
fn conv3<B: Backend>(be: &B, x: &B::Buf, t: usize, h: usize, w: usize, conv: &Conv3W<B>) -> B::Buf {
    let plane = h * w;
    let n = t * conv.cout * plane;
    let mut out: Option<B::Buf> = None;
    for (dt, slice) in conv.slices.iter().enumerate() {
        let shifted;
        let input = if dt == 2 {
            x
        } else {
            // out frame f reads input frame f - 2 + dt; zero before frame 0.
            let skip = 2 - dt;
            shifted = be.alloc(t * conv.cin * plane);
            if t > skip {
                be.copy(
                    x,
                    0,
                    &shifted,
                    skip * conv.cin * plane,
                    (t - skip) * conv.cin * plane,
                );
            }
            // alloc is zero-filled: the skipped head frames stay zero.
            &shifted
        };
        let part = conv2d(be, input, t, conv.cin, h, w, slice, conv.k, false);
        match &out {
            None => out = Some(part),
            Some(o) => be.add_act(o, 0, &part, 0, n, Act::None),
        }
    }
    out.expect("three slices")
}
