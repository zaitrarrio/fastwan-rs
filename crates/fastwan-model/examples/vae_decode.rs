//! Decode a latent file with the stock Wan VAE on CPU, writing raw f32
//! frames `[frames, 3, H, W]` in `[0, 1]` (parity checks vs diffusers).
//!
//! `cargo run --release -p fastwan-model --example vae_decode -- VAE_DIR LATENTS.safetensors OUT.f32`

use fastwan_core::{backend::Backend, latent, weights::SafetensorsDir};
use fastwan_cpu::Cpu;
use fastwan_model::WanVae;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (vae_dir, latent_path, out_path) = (&args[0], &args[1], &args[2]);
    let src = SafetensorsDir::open(std::path::Path::new(vae_dir)).unwrap();
    let be = Cpu;
    let vae = WanVae::load(&be, &src).unwrap();
    let lf = latent::read_file(std::path::Path::new(latent_path)).unwrap();
    let (lt, lh, lw) = lf.geometry.latent();
    let c = lf.channels();
    let plane = lh * lw;
    let mut z = Vec::with_capacity(lt * c * plane);
    for f in 0..lt {
        for ch in 0..c {
            z.extend_from_slice(&lf.latent[(ch * lt + f) * plane..][..plane]);
        }
    }
    let t0 = std::time::Instant::now();
    let (out, frames) = vae.decode(&be, &be.upload(&z), lt, lh, lw);
    let data = be.download(&out);
    eprintln!(
        "decoded {frames} frames {}x{} in {:.2}s",
        8 * lw,
        8 * lh,
        t0.elapsed().as_secs_f64()
    );
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out_path, bytes).unwrap();
    println!("{frames} {} {}", 8 * lh, 8 * lw);
}
