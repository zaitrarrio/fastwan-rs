//! Private FastWan LB. Nothing in a request supplies a path, executable or download URL.
#[path="gia-assets.rs"]
mod assets;
use tiny_http::{Request as HttpRequest,Response,Method,Header};
use std::{io::Read,sync::{Arc,atomic::{AtomicBool,Ordering}}};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_RAW: usize = 14 + 512 * 4096 * 2;
const VIDEO_LIMIT: u64 = 30_000_000;


const UMT5_DIR: &str = "/runpod-volume/weights/gia-text/umt5-xxl_wan_v1";

fn prompt(input: &Value) -> Result<&str> {
    ensure!(input.as_object().is_some_and(|m| m.len() == 1), "invalid request");
    let text = input["prompt"].as_str().context("missing prompt")?.trim();
    ensure!(!text.is_empty() && text.len() <= 16_384, "invalid prompt");
    Ok(text)
}

// PromptEncoder pads the final activations to 512 rows. Export only the real
// token rows, including EOS, rounded to nearest BF16 with ties to even.
fn emb1(tokens: usize, padded: &[f32]) -> Result<Vec<u8>> {
    ensure!((1..=512).contains(&tokens) && padded.len() == 512 * 4096, "invalid shape");
    let mut bytes = Vec::with_capacity(14 + tokens * 8192);
    bytes.extend_from_slice(b"EMB1\x01\x01");
    bytes.extend_from_slice(&(tokens as u32).to_be_bytes());
    bytes.extend_from_slice(&4096u32.to_be_bytes());
    for &v in &padded[..tokens * 4096] {
        ensure!(v.is_finite(), "nonfinite activation");
        let bits = v.to_bits();
        let bf = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        ensure!(bf & 0x7f80 != 0x7f80, "BF16 overflow");
        bytes.extend_from_slice(&bf.to_le_bytes());
    }
    Ok(bytes)
}

fn embeddings(text: &str) -> Result<Option<Vec<u8>>> {
    use fastwan_text::{PromptEncoder, Umt5Config};
    use std::sync::OnceLock;
    // The shared busy guard serializes initialization and inference. Allow a
    // failed mount to recover on the next request without restarting FastWan.
    static ENCODER: OnceLock<PromptEncoder> = OnceLock::new();
    if ENCODER.get().is_none() {
        let root = std::env::var_os("FASTWAN_UMT5_DIR").map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(UMT5_DIR));
        ensure!(root.is_absolute() && root.is_dir(), "missing encoder mount");
        let enc = PromptEncoder::open(&root.join("tokenizer.json"), &root, Umt5Config::xxl())?;
        let _ = ENCODER.set(enc);
    }
    let enc = ENCODER.get().context("encoder unavailable")?;
    let n = enc.token_count(text)?;
    if !(1..=512).contains(&n) { return Ok(None); }
    Ok(Some(emb1(n, &enc.encode(text)?)?))
}

struct Request {
    width: u32,
    height: u32,
    frames: u32,
    seed: u32,
    embeds: Vec<u8>,
    model: &'static assets::Asset,
}

// Construct the minimal safetensors container expected by gallery::load_embeds.
// This preserves the little-endian BF16 payload and lets the model pad the rows.
fn convert(wire: &[u8]) -> Result<Vec<u8>> {
    ensure!(wire.len() >= 14 && wire.starts_with(b"EMB1\x01\x01"), "expected EMB1 v1 BF16");
    let tokens = u32::from_be_bytes(wire[6..10].try_into()?) as usize;
    let dim = u32::from_be_bytes(wire[10..14].try_into()?);
    ensure!((1..=512).contains(&tokens) && dim == 4096, "bad Wan shape");
    let raw = &wire[14..];
    ensure!(raw.len() == tokens * 8192, "incorrect embedding length");
    ensure!(raw.chunks_exact(2).all(|x| u16::from_le_bytes([x[0], x[1]]) & 0x7f80 != 0x7f80),
            "nonfinite embedding");
    let mut header = serde_json::to_vec(&json!({
        "prompt_embeds":{"shape":[tokens,4096],"dtype":"BF16","data_offsets":[0,raw.len()]}
    }))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut buf = Vec::with_capacity(8 + header.len() + raw.len());
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header);
    buf.extend_from_slice(raw);
    Ok(buf)
}

impl Request {
    fn parse(input: &Value) -> Result<Self> {
        let obj = input.as_object().context("input must be a JSON object")?;
        ensure!(obj.keys().all(|s| matches!(s.as_str(), "emb1_b64" | "seed" | "model" | "frames")),
            "unknown field");
        let number = |k: &str, default| -> Result<u32> {
            Ok(match obj.get(k) {
                Some(n) => u32::try_from(n.as_u64().context("expected unsigned integer")?)?,
                None => default,
            })
        };
        let model_id=match obj.get("model"){None=>"self-forcing", Some(v)=>v.as_str().context("invalid model")?};
        let model=assets::MODELS.iter().find(|a|a.id==model_id).context("unknown model")?;
        let (width,height)=(480,272);
        let frames=number("frames",81)?;
        ensure!((1..=if model.causal{960}else{81}).contains(&frames),"invalid frame count");
        let seed = number("seed", 1)?;
        let text = input["emb1_b64"].as_str().context("missing embedding")?;
        ensure!(text.len() <= MAX_RAW.div_ceil(3) * 4, "embedding too large");
        let embeds = convert(&B64.decode(text)?)?;
        Ok(Self {width, height, frames, seed, embeds, model})
    }

    fn render_args(&self, models: &Path) -> Result<Vec<String>> {
        let model = |file: &str| -> Result<String> {
            let path = models.join(file);
            ensure!(path.is_absolute() && path.is_file(), "model is unavailable");
            Ok(path.to_str().context("bad path")?.to_string())
        };
        let roll=if self.model.causal {(self.frames+3).div_ceil(12)*12-3}
            else {(self.frames-1).div_ceil(4)*4+1};
        let mut args=vec![
            "generate".into(),"--backend".into(),"wgpu".into(),
            "--transformer".into(),model(self.model.file)?,
            "--tae".into(),model(assets::DECODER.file)?,
            "--weights".into(),self.model.quant.into(),
            "--seed".into(),self.seed.to_string(),"--width".into(),self.width.to_string(),
            "--height".into(),self.height.to_string(),"--frames".into(),roll.to_string(),
            "--embeds".into(),"prompt.safetensors".into(),"--out".into(),"clip.y4m".into(),
        ];
        if self.model.causal {args.extend(["--causal".into(),"--memory".into(),"window".into()]);}
        Ok(args)
    }

    fn encode(&self, dir: &Path, ffmpeg: &Path) -> Result<Vec<u8>> {
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-nostdin", "-v", "error", "-xerror", "-i", "clip.y4m", "-frames:v"])
            .arg(self.frames.to_string())
            .args(["-vf", "scale=in_range=full:out_range=limited:in_color_matrix=bt601:out_color_matrix=bt709",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-maxrate", "3400k",
                "-bufsize", "3400k", "-threads", "4", "-movflags", "+faststart", "clip.mp4"]);
        execute(&mut cmd, dir, 45)?;
        let video = dir.join("clip.mp4");
        ensure!((64..=VIDEO_LIMIT).contains(&video.metadata()?.len()), "invalid file size");
        let bytes = fs::read(video)?;
        ensure!(bytes.get(4..8) == Some(b"ftyp"), "invalid MP4");
        Ok(bytes)
    }
}

// The child renderer and codec don't inherit the service credentials.
fn execute(cmd: &mut Command, dir: &Path, seconds: u64) -> Result<()> {
    cmd.env_clear().env("HOME", dir).env("TMPDIR", dir)
        .current_dir(dir).stdin(Stdio::null()).stdout(Stdio::null());
    for name in ["LD_LIBRARY_PATH", "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "NVIDIA_VISIBLE_DEVICES",
                 "NVIDIA_DRIVER_CAPABILITIES", "WGPU_BACKEND", "XDG_RUNTIME_DIR"] {
        if let Some(v) = std::env::var_os(name) { cmd.env(name, v); }
    }
    let mut child = cmd.spawn()?;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(seconds) {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "child failed with {status}");
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
    anyhow::bail!("execution timeout")
}

struct Scratch(PathBuf);
impl Scratch {
    fn create(root: &Path) -> Result<Self> {
        fs::create_dir_all(root)?;
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = root.canonicalize()?.join(format!("gia-{}-{nanos}", std::process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&path)?;
        }
        #[cfg(not(unix))]
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn render(req: Request) -> Result<Vec<u8>> {
    let work = Scratch::create(Path::new("/tmp/fastwan-jobs"))?;
    let args = req.render_args(&assets::prepare(req.model)?)?;
    fs::write(work.0.join("prompt.safetensors"), &req.embeds)?;
    execute(Command::new(std::env::current_exe()?).args(args), &work.0, 440)?;
    let min_len = u64::from(req.frames) * (6 + 3 * u64::from(req.width) * u64::from(req.height));
    ensure!(work.0.join("clip.y4m").metadata()?.len() >= min_len, "truncated render");
    req.encode(&work.0, Path::new("/usr/local/bin/ffmpeg"))
}

fn reply(req:HttpRequest,status:u16,body:&str) {
    let _=req.respond(Response::from_string(body).with_status_code(status)
        .with_header(Header::from_bytes("Cache-Control","no-store").unwrap()));
}
fn handle(mut req:HttpRequest,token:&str,busy:&AtomicBool) {
    use subtle::ConstantTimeEq;
    if req.method()==&Method::Get && matches!(req.url(),"/ping"|"/health"|"/healthz") {
        reply(req,200,"ok");return
    }
    let encode = req.url() == "/embeddings";
    if req.method()!=&Method::Post || (!encode && req.url()!="/generate") {reply(req,404,"unknown route");return}
    let provided=req.headers().iter().find(|h|h.field.equiv("X-Gia-Token")).map(|h|h.value.as_str()).unwrap_or("");
    if !bool::from(token.as_bytes().ct_eq(provided.as_bytes())){reply(req,401,"unauthorized");return}
    if !req.headers().iter().any(|h|h.field.equiv("Content-Type") &&
        h.value.as_str().split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json"))
            {reply(req,415,"expected JSON");return}
    if busy.swap(true,Ordering::AcqRel) {reply(req,429,"busy");return}
    struct Guard<'a>(&'a AtomicBool);
    impl Drop for Guard<'_> {fn drop(&mut self){self.0.store(false,Ordering::Release);}}
    let _guard=Guard(busy);
    let mut buf=Vec::new();
    let limit: u64 = if encode { 65_536 } else { 5_600_000 };
    if req.body_length().is_some_and(|n|n>limit as usize) ||
        req.as_reader().take(limit+1).read_to_end(&mut buf).is_err() || buf.len()>limit as usize {
        reply(req,413,"too large");return
    }
    let Ok(input)=serde_json::from_slice::<Value>(&buf) else {reply(req,400,"invalid JSON");return};
    if encode {
        let Ok(text) = prompt(&input) else {reply(req,400,"invalid prompt");return};
        match embeddings(text) {
            Ok(Some(bytes)) => {
                let _ = req.respond(Response::from_data(bytes)
                    .with_header(Header::from_bytes("Content-Type","application/octet-stream").unwrap())
                    .with_header(Header::from_bytes("Cache-Control","no-store").unwrap()));
            }
            Ok(None) => reply(req,400,"expected 1 to 512 tokens"),
            Err(_) => reply(req,503,"embedding unavailable"),
        }
        return
    }
    let Ok(job)=Request::parse(&input) else {reply(req,400,"invalid input");return};
    match render(job) {
        Ok(bytes)=>{
            let _=req.respond(Response::from_data(bytes)
                .with_header(Header::from_bytes("Content-Type","video/mp4").unwrap())
                .with_header(Header::from_bytes("Cache-Control","no-store").unwrap()));
        }
        Err(e)=>{eprintln!("FastWan render failed: {e:#}");reply(req,502,"render failed");}
    }
}
pub fn serve()->Result<()> {
    let token=Arc::new(std::env::var("GIA_WORKER_TOKEN").context("missing worker credential")?);
    ensure!(token.len()>=16,"short worker credential");
    let port=std::env::var("PORT").unwrap_or_else(|_|"8080".into()).parse::<u16>()?;
    let srv=Arc::new(tiny_http::Server::http(("0.0.0.0",port)).map_err(|e|anyhow::anyhow!("{e}"))?);
    let busy=Arc::new(AtomicBool::new(false));
    for _ in 0..3 {
        let (server,t,b)=(srv.clone(),token.clone(),busy.clone());
        std::thread::spawn(move||for req in server.incoming_requests(){handle(req,&t,&b)});
    }
    for req in srv.incoming_requests(){handle(req,&token,&busy)}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: u32) -> Vec<u8> {
        let mut w = b"EMB1\x01\x01".to_vec();
        w.extend(n.to_be_bytes());
        w.extend(4096u32.to_be_bytes());
        w.resize(14 + n as usize * 8192, 0);
        w[14..16].copy_from_slice(&0x3f80u16.to_le_bytes());
        w
    }
    fn request() -> Value { json!({"emb1_b64": B64.encode(sample(1))}) }

    #[test]
    fn native_embeddings_are_unpadded_and_finite() {
        let mut activations = vec![0.0; 512 * 4096];
        activations[0] = 1.0;
        for n in [1, 9, 512] {
            let wire = emb1(n, &activations).unwrap();
            assert_eq!(wire, sample(n as u32));
            convert(&wire).unwrap();
        }
        for n in [0, 513] { assert!(emb1(n, &activations).is_err()); }
        assert!(emb1(1, &activations[..4096]).is_err());
        for v in [f32::INFINITY, f32::NAN, f32::MAX, -f32::MAX] {
            activations[0] = v;
            assert!(emb1(1, &activations).is_err());
        }
        for (bits, expected) in [(0x3f808000, 0x3f80u16), (0xbf818000, 0xbf82)] {
            activations[0] = f32::from_bits(bits);
            assert_eq!(emb1(1, &activations).unwrap()[14..16], expected.to_le_bytes());
        }
    }

    #[test]
    fn only_plain_prompts() {
        for input in [json!({}), json!({"prompt":null}), json!({"prompt":" "}),
            json!({"prompt":"ok", "path":"/tmp"}), json!({"prompt":"x".repeat(16385)})] {
            assert!(prompt(&input).is_err());
        }
        assert_eq!(prompt(&json!({"prompt":" café ☀  "})).unwrap(), "café ☀");
    }

    #[test]
    fn strict_bf16_wire() {
        for n in [1u32, 29, 512] {
            let mut w = sample(n);
            let result = convert(&w).unwrap();
            let end = 8 + u64::from_le_bytes(result[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&result[8..end]).unwrap();
            assert_eq!(header["prompt_embeds"]["shape"], json!([n,4096]));
            assert_eq!(&result[end..], &w[14..]);
            assert!(convert(&w[1..]).is_err());
            assert!(convert(&w[..w.len()-1]).is_err());
            w[14..16].copy_from_slice(&0x7fc0u16.to_le_bytes());
            assert!(convert(&w).is_err());
        }
        let mut w = sample(1);
        for idx in [0usize,4,5,9,12] {
            w[idx] ^= 1;
            assert!(convert(&w).is_err());
            w[idx] ^= 1;
        }
    }

    #[test]
    fn rejects_untrusted_work() {
        for (k,v) in [("args",json!([])), ("uploads",json!({})), ("stage",json!([])),
            ("frames",json!(961)), ("frames",json!(0)), ("width",json!(1280)), ("seed",json!(-1)),
            ("height",json!(1.5)), ("seed",json!(4294967296u64)), ("emb1_b64",json!("bad"))] {
            let mut input = request();
            input[k] = v;
            assert!(Request::parse(&input).is_err());
        }
    }

    #[test]
    fn fixed_args_and_cleanup() {
        let dir;
        {
            let base = Scratch::create(&std::env::temp_dir()).unwrap();
            dir = base.0.clone();
            fs::write(dir.join(assets::DECODER.file),[]).unwrap();
            for m in &assets::MODELS {
                fs::write(dir.join(m.file),[]).unwrap();
                for frames in [1,9,10,80,81,82,237,480,960,961] {
                    let mut input=request();input["model"]=json!(m.id);input["frames"]=json!(frames);
                    let parsed=Request::parse(&input);
                    if frames>if m.causal{960}else{81} {assert!(parsed.is_err());continue}
                    let args=parsed.unwrap().render_args(&dir).unwrap();
                    let output=args[args.iter().position(|arg|arg=="--frames").unwrap()+1].parse::<u32>().unwrap();
                    assert!(output>=frames && output-frames<if m.causal{12}else{4});
                    assert_eq!(args.iter().any(|arg|arg=="--causal"),m.causal);
                    assert_eq!(args[2],"wgpu");
                    use clap::Parser;
                    crate::Cli::try_parse_from(std::iter::once("fastwan".into()).chain(args)).unwrap();
                }
            }
        }
        assert!(!dir.exists());
    }

    #[test]
    fn browser_embedding_roundtrip(){
        for n in [1,29,512] {
            let dir=Scratch::create(&std::env::temp_dir()).unwrap();
            let path=dir.0.join("prompt.safetensors");
            fs::write(&path,convert(&sample(n)).unwrap()).unwrap();
            let rows=crate::gallery::load_embeds(&path,&fastwan_core::config::WanConfig::fastwan_1_3b()).unwrap();
            assert_eq!(rows.len(),512*4096);
            assert_eq!(rows[0],1.0);
            assert!(rows[1..].iter().all(|&x|x==0.));
        }
    }

    #[test]
    fn y4m_to_browser_mp4() {
        let Some(path) = std::env::var_os("GIA_TEST_FFMPEG") else { return };
        let dir = Scratch::create(&std::env::temp_dir()).unwrap();
        let mut input = request();
        input["frames"] = json!(3);
        let req = Request::parse(&input).unwrap();
        let mut frames = b"YUV4MPEG2 W480 H272 F16:1 Ip A1:1 C444 XCOLORRANGE=FULL\n".to_vec();
        for i in 0..4 {
            frames.extend_from_slice(b"FRAME\n");
            frames.extend(vec![i*48; 480*272]);
            frames.extend(vec![128; 480*272*2]);
        }
        fs::write(dir.0.join("clip.y4m"), frames).unwrap();
        let out = req.encode(&dir.0, Path::new(&path)).unwrap();
        assert!(out.windows(4).any(|w|w==b"avc1"));
        let stsz = out.windows(4).position(|w|w==b"stsz").unwrap();
        assert_eq!(out[stsz+12..stsz+16],3u32.to_be_bytes());
    }
}
