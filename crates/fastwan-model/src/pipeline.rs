//! Prompt embeddings → DMD denoise → TAEHV decode → RGB frames.

use crate::{clock::StepClock, dit::WanDit, taehv::TaeHv, vae::WanVae};
use fastwan_core::{Result, backend::Backend, geometry::Geometry, rng::Rng, schedule::DmdSchedule};
use std::time::Instant;

/// Which latent decoder a run uses: TAEHV (tiny, the default everywhere)
/// or the stock Wan VAE (`--decoder vae`, slower, marginally crisper).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderKind {
    Taehv,
    Vae,
}

impl DecoderKind {
    pub fn name(&self) -> &'static str {
        match self {
            DecoderKind::Taehv => "taehv",
            DecoderKind::Vae => "vae",
        }
    }

    /// `taehv`/`tiny` or `vae`/`stock`.
    pub fn parse(s: &str) -> Option<DecoderKind> {
        match s {
            "taehv" | "tiny" => Some(DecoderKind::Taehv),
            "vae" | "stock" => Some(DecoderKind::Vae),
            _ => None,
        }
    }
}

/// A loaded latent decoder, either kind.
pub enum Decoder<B: Backend> {
    Tae(TaeHv<B>),
    Vae(WanVae<B>),
}

impl<B: Backend> Decoder<B> {
    pub fn kind(&self) -> DecoderKind {
        match self {
            Decoder::Tae(_) => DecoderKind::Taehv,
            Decoder::Vae(_) => DecoderKind::Vae,
        }
    }

    pub fn latent_channels(&self) -> usize {
        match self {
            Decoder::Tae(t) => t.cfg.latent_channels,
            Decoder::Vae(v) => v.cfg.latent_channels,
        }
    }
}

pub struct Pipeline<B: Backend> {
    pub dit: WanDit<B>,
    /// Primary decoder (the `--decoder` choice; TAEHV by default).
    pub decoder: Decoder<B>,
    /// The other decoder when both are loaded (serve per-request choice).
    pub alt_decoder: Option<Decoder<B>>,
    pub schedule: DmdSchedule,
}

impl<B: Backend> Pipeline<B> {
    pub fn decoder_kind(&self) -> DecoderKind {
        self.decoder.kind()
    }

    /// Every decoder this pipeline can run, primary first.
    pub fn decoders(&self) -> Vec<DecoderKind> {
        let mut v = vec![self.decoder.kind()];
        if let Some(alt) = &self.alt_decoder {
            v.push(alt.kind());
        }
        v
    }

    /// The loaded decoder of `kind` (primary when `None`).
    pub fn pick(&self, kind: Option<DecoderKind>) -> Result<&Decoder<B>> {
        match kind {
            None => Ok(&self.decoder),
            Some(k) if k == self.decoder.kind() => Ok(&self.decoder),
            Some(k) => match &self.alt_decoder {
                Some(alt) if alt.kind() == k => Ok(alt),
                _ => Err(fastwan_core::Error::Msg(format!(
                    "decoder {} is not loaded (available: {})",
                    k.name(),
                    self.decoders()
                        .iter()
                        .map(|d| d.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))),
            },
        }
    }

    /// TAEHV when loaded (the causal/streaming path is TAEHV-only).
    pub fn tae(&self) -> Option<&TaeHv<B>> {
        match (&self.decoder, &self.alt_decoder) {
            (Decoder::Tae(t), _) => Some(t),
            (_, Some(Decoder::Tae(t))) => Some(t),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub geometry: Geometry,
    pub seed: u64,
    /// Tokens per FFN chunk (from `fastwan_core::plan`); `usize::MAX` = all.
    pub ffn_chunk: usize,
    /// Latent frames per TAEHV chunk.
    pub tae_chunk: usize,
    /// `None`: VSA on a VSA checkpoint, dense otherwise.
    pub attention: Option<crate::dit::Attention>,
    /// `None`: the pipeline's primary decoder.
    pub decoder: Option<DecoderKind>,
}

#[derive(Debug, Clone, Default)]
pub struct Timings {
    pub prompt_s: f64,
    pub steps_s: Vec<f64>,
    pub decode_s: f64,
}

impl Timings {
    pub fn denoise_s(&self) -> f64 {
        self.steps_s.iter().sum()
    }
}

/// Progress of a generation, in order: `Prepared`, one `Step` per DMD step,
/// then `Frames` once per decoded chunk (8-bit RGB, `count` frames starting
/// at frame `first`).
pub enum Event<'a> {
    Prepared {
        secs: f64,
    },
    Step {
        index: usize,
        total: usize,
        secs: f64,
    },
    Frames {
        first: usize,
        count: usize,
        width: usize,
        height: usize,
        rgb: &'a [u8],
    },
}

/// `frames × height × width × RGB`, 8-bit.
pub struct Video {
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl<B: Backend> Pipeline<B> {
    /// Denoised latent `[C, T, H, W]` on the host.
    pub fn denoise(
        &self,
        be: &B,
        embeds: &[f32],
        opt: &Options,
        t: &mut Timings,
    ) -> Result<Vec<f32>> {
        self.denoise_with(be, embeds, opt, t, &mut |_| {})
    }

    pub fn denoise_with(
        &self,
        be: &B,
        embeds: &[f32],
        opt: &Options,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<Vec<f32>> {
        let cfg = &self.dit.cfg;
        opt.geometry.validate(cfg)?;
        let n = opt.geometry.latent_len(cfg);
        let mut rng = Rng::new(opt.seed);

        let t0 = Instant::now();
        let prompt = self.dit.prepare_prompt(be, embeds);
        let mods: Vec<_> = self
            .schedule
            .timesteps
            .iter()
            .map(|&ts| self.dit.step_mods(be, ts))
            .collect();
        let ws = self
            .dit
            .workspace(be, opt.geometry.latent(), opt.ffn_chunk, opt.attention);
        be.sync();
        t.prompt_s = t0.elapsed().as_secs_f64();
        on(Event::Prepared { secs: t.prompt_s });

        let x = be.upload(&rng.normal(n));
        let v = be.alloc(n);
        let noise = be.alloc(n);
        // No sync per step: the host draws the next step's noise while the
        // device runs this one (`clock::StepClock`).
        let mut clock = StepClock::start(be);
        let mut report = |done: Vec<(usize, f64)>, t: &mut Timings| {
            for (index, secs) in done {
                t.steps_s.push(secs);
                on(Event::Step {
                    index,
                    total: mods.len(),
                    secs,
                });
            }
        };
        for (i, m) in mods.iter().enumerate() {
            self.dit.forward(be, &ws, &x, m, &prompt, &v);
            let (st, sn, renoise) = self.schedule.step_args(i);
            if renoise {
                be.write(&noise, &rng.normal(n));
            }
            be.dmd_step(&x, &v, renoise.then_some(&noise), st, sn, n);
            report(clock.step(be), t);
        }
        report(clock.finish(), t);
        Ok(be.download(&x))
    }

    /// TAEHV decode of a `[C, T, H, W]` latent.
    pub fn decode(
        &self,
        be: &B,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
    ) -> Video {
        self.decode_with(be, latent, g, chunk, t, &mut |_| {})
    }

    /// Decode-only: the same TAEHV decode with no DiT at all. This is what
    /// the browser does after the server returns latents, and what
    /// `fastwan decode-latents` does: load only the TAEHV weights, feed it
    /// a latent file (`fastwan_core::latent`), get RGB frames. `chunk` is
    /// latent frames per decode chunk — 1 at 480p keeps the decoder peak
    /// at ~271 MiB f32 (see `fastwan_core::tiny::budget`); chunking does
    /// not change the frames (each MemBlock carries its last input frame
    /// across a chunk boundary).
    pub fn decode_only(
        be: &B,
        tae: &TaeHv<B>,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
    ) -> Video {
        Self::decode_only_with(be, tae, latent, g, chunk, t, &mut |_| {})
    }

    pub fn decode_only_with(
        be: &B,
        tae: &TaeHv<B>,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Video {
        let t0 = Instant::now();
        let (lt, lh, lw) = g.latent();
        let c = tae.cfg.latent_channels;
        let mut st = tae.state();
        let mut out = Vec::new();
        let (mut width, mut height, mut frames) = (0, 0, 0);
        let chunk = chunk.max(1);
        let plane = lh * lw;
        let gather = |f0: usize, nfr: usize| {
            let mut z = Vec::with_capacity(nfr * c * plane);
            for f in f0..f0 + nfr {
                for ch in 0..c {
                    z.extend_from_slice(&latent[(ch * lt + f) * plane..][..plane]);
                }
            }
            z
        };
        let starts: Vec<usize> = (0..lt).step_by(chunk).collect();
        let launch = |st: &mut crate::taehv::DecodeState<B>, f0: usize| {
            let nfr = chunk.min(lt - f0);
            let c = tae.launch_chunk(be, st, &gather(f0, nfr), nfr, lh, lw);
            let packed = c.pack(be);
            (c, packed)
        };
        let (mut cur, packed) = launch(&mut st, starts[0]);
        let mut raw = be.download_rgba8(&packed);
        for i in 0..starts.len() {
            let next = (i + 1 < starts.len()).then(|| launch(&mut st, starts[i + 1]));
            let (count, h, w) = cur.dims();
            let rgba = &raw[..count * h * w * 4];
            let rgb = fastwan_core::backend::rgba_to_rgb(rgba);
            (width, height) = (w, h);
            frames += count;
            let start = out.len();
            out.extend_from_slice(&rgb);
            on(Event::Frames {
                first: frames - count,
                count,
                width,
                height,
                rgb: &out[start..],
            });
            if let Some((n, packed)) = next {
                raw = be.download_rgba8(&packed);
                cur = n;
            }
        }
        t.decode_s = t0.elapsed().as_secs_f64();
        Video {
            frames,
            width,
            height,
            rgb: out,
        }
    }

    pub fn decode_with(
        &self,
        be: &B,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Video {
        self.decode_kind_with(be, None, latent, g, chunk, t, on)
            .expect("primary decoder is loaded")
    }

    /// Decode with the requested decoder (`None` = primary).
    pub fn decode_kind_with(
        &self,
        be: &B,
        kind: Option<DecoderKind>,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<Video> {
        // One decode path for both: full generation and decode-only share
        // it, so a chunking change cannot make them disagree.
        Ok(Self::decode_only_decoder_with(
            be,
            self.pick(kind)?,
            latent,
            g,
            chunk,
            t,
            on,
        ))
    }

    /// Decode-only with either decoder kind. `chunk` applies to TAEHV;
    /// the stock VAE decodes the whole clip in one pass.
    pub fn decode_only_decoder(
        be: &B,
        decoder: &Decoder<B>,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
    ) -> Video {
        Self::decode_only_decoder_with(be, decoder, latent, g, chunk, t, &mut |_| {})
    }

    pub fn decode_only_decoder_with(
        be: &B,
        decoder: &Decoder<B>,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Video {
        match decoder {
            Decoder::Tae(tae) => Self::decode_only_with(be, tae, latent, g, chunk, t, on),
            Decoder::Vae(vae) => {
                let t0 = Instant::now();
                let (lt, lh, lw) = g.latent();
                let c = vae.cfg.latent_channels;
                let plane = lh * lw;
                // [C, T, H, W] -> [T, C, H, W]
                let mut z = Vec::with_capacity(lt * c * plane);
                for f in 0..lt {
                    for ch in 0..c {
                        z.extend_from_slice(&latent[(ch * lt + f) * plane..][..plane]);
                    }
                }
                let z = be.upload(&z);
                let (rgb, frames) = vae.decode(be, &z, lt, lh, lw);
                let (height, width) = (8 * lh, 8 * lw);
                let s = fastwan_core::backend::PackShape {
                    frames,
                    skip: 0,
                    h: height,
                    w: width,
                    p: 1,
                    down: 1,
                };
                let packed = be.alloc_words(s.pixels());
                be.pack_rgba8(&rgb, None, &s, &packed);
                let raw = be.download_rgba8(&packed);
                let rgb = fastwan_core::backend::rgba_to_rgb(&raw[..frames * height * width * 4]);
                on(Event::Frames {
                    first: 0,
                    count: frames,
                    width,
                    height,
                    rgb: &rgb,
                });
                t.decode_s = t0.elapsed().as_secs_f64();
                Video {
                    frames,
                    width,
                    height,
                    rgb,
                }
            }
        }
    }

    pub fn generate(&self, be: &B, embeds: &[f32], opt: &Options) -> Result<(Video, Timings)> {
        self.generate_with(be, embeds, opt, &mut |_| {})
    }

    /// [`Pipeline::generate`], reporting progress to `on` as it goes.
    pub fn generate_with(
        &self,
        be: &B,
        embeds: &[f32],
        opt: &Options,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<(Video, Timings)> {
        let mut t = Timings::default();
        let latent = self.denoise_with(be, embeds, opt, &mut t, on)?;
        let video = self.decode_kind_with(
            be,
            opt.decoder,
            &latent,
            &opt.geometry,
            opt.tae_chunk,
            &mut t,
            on,
        )?;
        Ok((video, t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastwan_core::{config::TaeConfig, config::WanConfig, rng::Rng, weights::Synthetic};

    /// Decode-only (TAEHV alone, no DiT) gives exactly the full pipeline's
    /// decode of the same latent, at any chunk size — the split server /
    /// browser path cannot drift from the monolithic one.
    #[test]
    fn decode_only_matches_pipeline_decode() {
        let be = fastwan_cpu::Cpu;
        let cfg = WanConfig::tiny();
        let tae_cfg = TaeConfig::tiny();
        let src = Synthetic { seed: 3 };
        let tae = TaeHv::load(&be, tae_cfg, &src).unwrap();
        let pipe = Pipeline {
            dit: WanDit::load_with(
                &be,
                cfg.clone(),
                &src,
                fastwan_core::quant::WeightQuant::Native,
            )
            .unwrap(),
            decoder: Decoder::Tae(TaeHv::load(&be, TaeConfig::tiny(), &src).unwrap()),
            alt_decoder: None,
            schedule: DmdSchedule::fastwan_1_3b(),
        };
        let g = Geometry {
            width: 32,
            height: 32,
            frames: 9,
        };
        let (lt, lh, lw) = g.latent();
        let latent: Vec<f32> = Rng::new(9).normal(cfg.in_channels * lt * lh * lw);
        for chunk in [1, 2] {
            let mut t1 = Timings::default();
            let a = pipe.decode(&be, &latent, &g, chunk, &mut t1);
            let mut t2 = Timings::default();
            let b =
                Pipeline::<fastwan_cpu::Cpu>::decode_only(&be, &tae, &latent, &g, chunk, &mut t2);
            assert_eq!((a.frames, a.width, a.height), (b.frames, b.width, b.height));
            assert_eq!(a.rgb, b.rgb, "chunk {chunk}");
        }
    }
}
