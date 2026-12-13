# FastWan 3-bit / 2-bit vs Q4 — with and without TAEHV (2026-12-13)

> In-repo copy of the run report. The three contact sheets are under
> [`frames/`](frames/) (`contact-p1.png` fox, `contact-p2.png`
> lighthouse, `contact-p3.png` night market; rows
> native/Q4-packed/Q4-sim/3-bit/2-bit, cols TAEHV f0/f16/f32, stock-VAE
> f0/f16/f32). The clips, latents, `psnr.json`, raw logs and driver
> scripts named under "Files" were not committed; they live in the
> original run directory (`~/workspace/fastwan-q23-2026-12-13/` on the
> author's machine). Paths below are as written for that directory.
>
> Follow-up: the stock-VAE decoder this report measured through
> diffusers is now in-tree — `--decoder vae --vae <model-dir>/vae` on
> `generate` / `serve` / `decode-latents`, TAEHV still the default
> (README "Decoder"). 2-bit remains not a variant; 3-bit remains an
> experiment (`sim3`), not a Q4 replacement.

## Verdict

- **2-bit: not acceptable. Total collapse** — pure woven-noise texture, no scene,
  in all 3 prompts under both decoders. Latent cosine vs native ≈ 0.05 / 0.01 / 0.18.
- **3-bit: scene survives, quality clearly degraded — not a drop-in Q4 replacement.**
  Fox, lighthouse, and night market are all recognizable and prompt-faithful, but
  flatter, blurrier, more saturated/washed, faces/eyes wrong, composition drifts
  from the Q4/native scene. Usable only where a ~183 MB saving (0.694 vs 0.877 GB
  packed) matters more than fidelity.
- **Q4 (shipped tiny): visually native-grade** on all 3 prompts.
- **Decoder: TAEHV costs very little.** Same-latents TAEHV vs stock Wan VAE is
  29.3 / 26.7 / 20.9 dB PSNR (native latents; complex night-market scene lowest),
  frames near-indistinguishable at 480×272, stock VAE marginally crisper.
  TAEHV decode 0.06 s vs stock VAE 0.64 s per 33-frame clip on the 4090 (~10×).
  TAEHV neither rescues 2-bit nor hides 3-bit degradation; if anything its
  smoothing slightly masks it (decoder PSNR is *higher* on q3 latents:
  30.5 / 31.8 / 27.4 dB).

This confirms, with the fox-meadow headline prompt and both decoders, the
in-tree Dec 10 WebGPU result (`../2026-12-10-runpod-4090-sim2-webgpu/`):
3-bit keeps the scene but degrades every clip; 2-bit is noise.

## Setup

- Base: remote tip `e3354d99` (2026-12-11, main), shipped container image
  `ghcr.io/zaitrarrio/fastwan-rs:sha-e3354d9`. No source build, no clone, no push.
  (An execution-risk check tripped on the old Dec 6 pod script; that script was
  not reused. All scripts here were written fresh for this test.)
- The Dec 11 `simB-hqq-g64` path (PR #20) is the in-engine sub-4-bit simulation:
  block linears quantized with the generalized HQQ affine quantizer (max code
  7 / 3, group 64, same roles as Q4), expanded to native precision. Quality-exact
  for weight-only quantization; does not measure kernel speed or live VRAM.
- Variants: native (bf16), Q4 packed (`int4-hqq-g64`, real kernel), Q4 sim
  (validation arm), 3-bit sim, 2-bit sim. Prompts, seed 7, 480×272×33, 3 DMD
  steps, no CFG, dense:
  p1 "a red fox in a meadow" (Dec 6 headline),
  p2 "a lone lighthouse on a stormy cliff at dusk, waves crashing below",
  p3 gallery night-market prompt.
- Decoders, same latents both ways: (a) TAEHV `taew2_1.safetensors`
  (22,642,926 B, sha256 a870ebc6…cf9b2, from the weights volume),
  (b) stock Wan 2.1 VAE via diffusers `AutoencoderKLWan`
  (Wan-AI/Wan2.1-T2V-1.3B-Diffusers, subfolder vae, bf16). fastwan latents are
  normalised; stock decode denormalises `z·std + mean` with the VAE config's
  latents_mean/std (verified identical to fastwan-core's constants).
  Latents exported per variant/prompt via serve `POST /api/generate-latents`.
- GPU: RTX 4090, EU-RO-1 SECURE, $0.89/hr (RTX 2000 Ada $0.24 and RTX PRO 4000
  $0.57 had no instances at the requested spec). Pod `ciz4t96x5zfk2d`,
  12:42–13:38 UTC (56 min), **spend ≈ $0.83** of the $10 cap.
  Pod deleted (204); `GET /v2/pods` afterwards lists only the 5 pre-existing
  EXITED fv-build pods. Nothing else running or billing.

## Sanity checks

- Engine Q4 quantize reproduced Dec 6 exactly: 1545 tensors, 0.877 GB,
  sha256 `39d21328…a0f1f` (identical to Dec 6/7 baseline).
- Analytic packed size for Q4 from the Python stats script: 876,920,960 B —
  matches the engine file. 330 quantized block linears, 1,462,763,520 params.
- Q4 sim vs Q4 packed frames: 34.6 / 28.5 / 24.1 dB PSNR (TAEHV) — sim arm
  tracks the real kernel; small residual is bf16 expansion vs f32 dequant in-kernel.
- Stock-VAE validation: native latents + stock VAE produce clean, prompt-faithful
  frames on all 3 prompts (see contact sheets), so scaling/channel conversion is right.
- All 30 variant×decoder clips decode as 33 frames 480×272 (ffprobe + frame extraction).
- Caveat: serve-exported latents are not bit-identical to CLI generate latents
  (native fox TAEHV-from-latents vs CLI clip = 34.6 dB; serve re-encodes the prompt
  vs gallery embeds). Decoder comparison uses the same exported latents both ways,
  so it is isolated; TAEHV headline clips are CLI generate.

## Numbers

Weight error (block linears vs native, Python HQQ replication):

| Variant | Packed DiT (est.) | Weight rel-RMSE | Weight cosine |
|---|---|---|---|
| Native bf16 | ~2.98 GB | — | — |
| Q4 HQQ g64 | 0.877 GB | 0.087 | 0.9962 |
| 3-bit HQQ g64 | 0.694 GB | 0.188 | 0.9829 |
| 2-bit HQQ g64 | 0.511 GB | 0.438 | 0.9174 |

Latent cosine vs native (p1/p2/p3): Q4 0.89/0.81/0.73, 3-bit 0.71/0.66/0.52,
2-bit 0.05/0.01/0.18. Note even Q4 latents diverge from native (different valid
scene trajectory), so frame PSNR vs native (Q4 ≈ 17/15/13 dB) measures scene
drift, not quality — the visual verdict above is the quality call.

Frame PSNR vs native+stock-VAE / vs Q4-packed+TAEHV (dB), p1 fox:
native-TAEHV 29.3/17.0, Q4-TAEHV 16.9/∞, Q4-VAE 17.0/29.0,
3-bit-TAEHV 14.0/14.0, 3-bit-VAE 14.1/14.0, 2-bit-TAEHV 10.0/10.3, 2-bit-VAE 10.8/11.0.
Full matrix in `psnr.json`.

Timing (4090, per 33-frame clip): denoise 0.34–0.36 s all variants;
TAEHV decode 0.06 s; stock VAE decode 0.64 s. Load: Q4 packed 3.7 s,
native 16.2 s, sim variants ~24 s (quantize-at-load, simulation artifact —
a native int3 kernel would load like Q4).

## What the frames show

- p1 fox: native/Q4 photoreal fox in meadow, both decoders. 3-bit: fox lying
  flatter, oversaturated orange, soft/wrong eyes. 2-bit: grey woven noise.
- p2 lighthouse: native/Q4 detailed cliff, waves, lit windows. 3-bit: island
  scene kept, washed-out, detail gone, lighthouse simplified. 2-bit: noise.
- p3 night market: native/Q4 crowded neon market, readable signage shapes.
  3-bit: market impression only — smeared people, fence-like artifacts, haze.
  2-bit: noise.
- Motion: frames 0/16/32 stay coherent within each non-2-bit clip; no temporal
  collapse at 3-bit, just per-frame degradation.

## Files

In this repo:

- [`frames/contact-p1.png`](frames/contact-p1.png) (fox),
  [`frames/contact-p2.png`](frames/contact-p2.png) (lighthouse),
  [`frames/contact-p3.png`](frames/contact-p3.png) (night market) —
  rows native/Q4-packed/Q4-sim/3-bit/2-bit, cols TAEHV f0/f16/f32, stock-VAE f0/f16/f32.
- This report.

In the original run directory only (not committed):

- `clips/p{1,2,3}-{native,q4packed,q4sim,q3,q2}-{taehv,vae}.mp4` (+ .y4m).
- `latents/` exported latents per variant/prompt. `psnr.json`, `results/quant-stats.json`,
  `results/` raw pod logs. `scripts/` driver, pod jobs, quantizer stats, analysis.
