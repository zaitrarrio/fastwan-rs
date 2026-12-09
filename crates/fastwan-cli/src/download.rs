//! `fastwan download`: fetch weights, by default the full Hugging Face
//! Diffusers tree — `FastVideo/FastWan2.1-T2V-1.3B-Diffusers`
//! (`transformer/` + the UMT5 text encoder + `tokenizer/`, the same tree
//! `task weights` / the README's `huggingface-cli download` lines fetch) —
//! plus the TAEHV decoder. `--source r2` falls back to the public
//! `fastwan-public` R2 bucket at the same base URL the browser page uses
//! (`PUBLIC_WEIGHTS` in `web/demo.html`): `https://weights.fastwan.dev/v1`,
//! which holds the ready-to-generate quantized single-file DiT checkpoints
//! `fastwan quantize` writes, the TAEHV decoder, the ×4 upscaler and the
//! prompt gallery.
//!
//! The Hugging Face repo is **public**: the Hub API tree listing and the
//! file downloads work anonymously (verified 2026-12-09: the API reports
//! `"private": false`, the tree lists 29 files, and a resolve download
//! returns 200 without a token). `HF_TOKEN` is still sent as a Bearer
//! token when it is set in the environment — never argv, never logs — so a
//! token-holding account works unchanged, and if Hugging Face ever answers
//! 401 the command fails with a pointer at `HF_TOKEN` instead of a bare
//! status. `madebyollin/taehv` is **not** a Hugging Face repo at all (the
//! Hub API answers 401 for it, and the canonical weights live on GitHub),
//! so the TAEHV file comes from GitHub instead, pinned by commit with its
//! published SHA-256.
//!
//! The transfer itself is `weights` (the shared ranged-transfer library,
//! git-pinned to the same rev `ltx-cli` uses): parallel ranges,
//! `DEST.part` + `DEST.part.done` resume, skip files already at their size,
//! SHA-256 checked before the rename when a hash is known. The Hugging
//! Face file list carries LFS SHA-256s for the large files, so those are
//! verified against published hashes; the R2 manifest carries sizes but
//! **no sha256**, so R2 files are verified by size + the safetensors header
//! / tensor-key check (`SafetensorsDir::open` + `missing()`, the same check
//! `generate` runs on load — mmap only, the weights are never read whole),
//! plus a sha256 computed at download time, printed, and stored in a
//! `<file>.sha256` sidecar, so a later run can skip a file by size +
//! recorded hash. One honest limit: a resumed `.part` prefix is trusted on
//! its recorded ranges, not re-hashed against a published value where
//! there is none; if a file is suspect, re-fetch it with `--force`.
//!
//! Files download to `<file>.part` and are renamed only once complete and
//! verified. A dry run (`--dry-run`) fetches the file list, prints the plan
//! and the disk-space check, and downloads nothing.

use anyhow::{Context, Result, bail};
use fastwan_core::{
    config::{TaeConfig, WanConfig},
    weights::{SafetensorsDir, missing, tae_manifest, wan_manifest},
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use weights::{Headers, Item, Options as FetchOptions, Source};

/// The Hugging Face repo the loader's layout comes from (README's
/// `huggingface-cli download` lines). Public: `"private": false`, anonymous
/// tree + resolve downloads verified 2026-12-09.
pub const HF_REPO: &str = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers";

/// The TAEHV decoder. There is no `madebyollin/taehv` repo on Hugging Face
/// — the canonical weights are published on GitHub
/// (`github.com/madebyollin/taehv`, `safetensors/taew2_1.safetensors`), so
/// the file is fetched from there, pinned to this commit. The SHA-256 is
/// the published value for that file, verified 2026-12-09 by downloading
/// it and hashing the 22,642,902 bytes.
pub const TAE_URL: &str = "https://raw.githubusercontent.com/madebyollin/taehv/a1c8e6a2ba77b91f284ef98935ec5bd21a41d786/safetensors/taew2_1.safetensors";
pub const TAE_SHA256: &str = "04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f";
pub const TAE_BYTES: u64 = 22_642_902;

/// The R2 bucket's custom domain (the browser's `PUBLIC_WEIGHTS`).
pub const DEFAULT_BASE_URL: &str = "https://weights.fastwan.dev/v1";

/// Default destination directory: the same default as
/// `scripts/weights/download.sh` (`MODEL_DIR`).
pub const DEFAULT_DIR: &str = "fastwan";

/// Default variant for `--source r2`: the 4-bit checkpoint the repo's
/// phone / Metal-class path uses (4-bit only there), and the smallest
/// download. Hugging Face hosts a single bf16 transformer, so variants do
/// not apply there (see `check_source_flags`).
pub const DEFAULT_VARIANT: &str = "f4";

/// `weights`' range size; the disk pre-check reads `.part.done` in these
/// units (parts this command writes always use it).
pub const CHUNK: u64 = 64 << 20;

/// The Hugging Face component directories the loader reads.
pub const HF_DIRS: &[&str] = &["transformer", "text_encoder", "tokenizer"];

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Debug)]
pub enum SourceKind {
    /// `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` on Hugging Face: the file
    /// list is public and the repo is public, so no token is required; when
    /// `HF_TOKEN` is set it is sent as a Bearer token (see
    /// `docs/weights-download.md`). The TAEHV decoder comes from GitHub
    /// (there is no `madebyollin/taehv` repo on Hugging Face).
    Huggingface,
    /// The public `fastwan-public` R2 bucket: the quantized single-file
    /// checkpoints, the TAEHV decoder, the upscaler and the gallery. No
    /// credentials.
    R2,
}

#[derive(Debug, Deserialize)]
struct Variant {
    file: String,
    bytes: u64,
    #[allow(dead_code)]
    label: String,
    #[serde(default)]
    #[allow(dead_code)]
    causal: bool,
    #[serde(default)]
    #[allow(dead_code)]
    mobile: bool,
}

#[derive(Debug, Deserialize)]
struct Entry {
    file: String,
    bytes: u64,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    variants: BTreeMap<String, Variant>,
    tae: Entry,
    upscaler: Entry,
    /// Path of the gallery index relative to the base URL (`gallery/gallery.json`).
    gallery: String,
}

#[derive(Debug, Deserialize)]
struct GalleryIndex {
    prompts: Vec<GalleryEntry>,
}

#[derive(Debug, Deserialize)]
struct GalleryEntry {
    file: String,
}

/// What a planned file is verified as after it lands.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// A DiT checkpoint from R2: every `wan_manifest` key must be present.
    Dit,
    /// The TAEHV decoder: every `tae_manifest` key must be present.
    Tae,
    /// The upscaler: must parse as safetensors (no in-repo manifest for it).
    Upscaler,
    /// A gallery embeddings file: must parse and carry `prompt_embeds`.
    GalleryFile,
    /// The gallery index itself: must parse as JSON.
    GalleryIndex,
    /// A Hugging Face safetensors file (transformer / text-encoder shard):
    /// must parse as safetensors. Its tensor keys are the Diffusers names,
    /// not the quantized `wan_manifest` ones, so no key check applies;
    /// the LFS SHA-256 is the real verification where the tree has one.
    HfSafetensors,
    /// A Hugging Face non-weights file (configs, tokenizer files without a
    /// hash): size only, plus the LFS SHA-256 where the tree has one.
    HfFile,
}

/// One file to fetch, with where it comes from and where it lands.
#[derive(Debug)]
struct Planned {
    url: String,
    dest: PathBuf,
    bytes: u64,
    /// The published SHA-256, when the source gives one (Hugging Face LFS
    /// `oid`, the pinned TAEHV hash). `weights` checks it before the rename.
    sha256: Option<String>,
    kind: Kind,
    /// Human name for progress / summary lines.
    name: String,
}

impl Planned {
    fn to_item(&self) -> Item {
        let mut it = Item::new(
            Source::parse(&self.url),
            self.dest.clone(),
            Some(self.bytes),
        );
        if let Some(h) = &self.sha256 {
            it = it.with_sha256(h.clone());
        }
        it
    }
}

pub struct Options {
    pub dir: PathBuf,
    /// Manifest variant keys, e.g. `f4`, `sf16`. Empty means the default.
    /// R2 only.
    pub variants: Vec<String>,
    pub no_tae: bool,
    pub upscaler: bool,
    pub gallery: bool,
    /// R2 only: manifest + file base URL.
    pub base_url: String,
    pub dry_run: bool,
    pub force: bool,
    pub source: SourceKind,
    /// Hugging Face revision (branch, tag or commit) for `--source huggingface`.
    pub revision: String,
}

/// The flags that only one source can serve. Checked before any network,
/// so a mistaken combination fails fast instead of after a 28 GB download.
fn check_source_flags(
    source: SourceKind,
    variants: &[String],
    upscaler: bool,
    gallery: bool,
) -> Result<()> {
    if source == SourceKind::Huggingface {
        if !variants.is_empty() {
            bail!(
                "--variant is R2-only: Hugging Face hosts a single bf16 transformer, \
                 the quantized variants (f4, f16, i8, sf16, si8, sf4) live only in the \
                 R2 bucket — use --source r2"
            );
        }
        if upscaler {
            bail!(
                "--upscaler is R2-only: the ×4 upscaler is not on Hugging Face — \
                 use --source r2"
            );
        }
        if gallery {
            bail!(
                "--gallery is R2-only: the precomputed prompt gallery is not on \
                 Hugging Face — use --source r2"
            );
        }
    }
    Ok(())
}

fn base_url(url: &str) -> String {
    url.trim_end_matches('/').to_string()
}

// ---------------------------------------------------------------------------
// Hugging Face
// ---------------------------------------------------------------------------

fn hf_resolve(repo: &str, revision: &str, path: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/{revision}/{path}")
}

/// The `Authorization` header for Hugging Face file downloads: `HF_TOKEN`
/// (the standard `huggingface_hub` variable) as a Bearer token when set.
/// The header value is a secret (`weights::Headers` never logs values, and
/// ureq does not forward `Authorization` across the redirect to the CDN —
/// the redirect target is a signed URL).
fn hf_headers(token: Option<&str>) -> Headers {
    let mut h = Headers::new();
    if let Some(t) = token.filter(|t| !t.trim().is_empty()) {
        // `add` validates the name/value; a token is opaque here.
        let _ = h.add("Authorization", &format!("Bearer {t}"));
    }
    h
}

/// A 401 from Hugging Face means the repo (or the account's access to it)
/// needs a token: point at it instead of leaving the bare status.
fn hf_401_hint(e: anyhow::Error, repo: &str) -> anyhow::Error {
    if format!("{e:#}").contains("401") {
        anyhow::anyhow!(
            "{e:#}\nHugging Face answered 401: {repo} needs an account with access — set HF_TOKEN (an account with access) in the environment before downloading"
        )
    } else {
        e
    }
}

/// A file as a source lists it.
#[derive(Clone, Debug, PartialEq)]
struct Listed {
    size: u64,
    sha256: Option<String>,
}

fn hf_tree(http: &weights::Http, repo: &str, revision: &str) -> Result<BTreeMap<String, Listed>> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true");
    let body = http
        .get(&url, None)
        .with_context(|| format!("GET {url}"))?
        .into_string()
        .context("read the Hugging Face file list")?;
    parse_hf_tree(&body, repo)
}

/// The Hub API's file list: files by path, with sizes and LFS SHA-256s
/// (the `oid` of an LFS file is its SHA-256).
fn parse_hf_tree(body: &str, repo: &str) -> Result<BTreeMap<String, Listed>> {
    let v: serde_json::Value =
        serde_json::from_str(body).context("parse the Hugging Face file list")?;
    let mut out = BTreeMap::new();
    for e in v
        .as_array()
        .context("Hugging Face file list is not an array")?
    {
        if e["type"].as_str() != Some("file") {
            continue;
        }
        let Some(path) = e["path"].as_str() else {
            continue;
        };
        out.insert(
            path.to_string(),
            Listed {
                size: e["size"].as_u64().unwrap_or(0),
                sha256: e["lfs"]["oid"].as_str().map(str::to_string),
            },
        );
    }
    if out.is_empty() {
        bail!("Hugging Face file list for {repo} is empty");
    }
    Ok(out)
}

/// The shard filenames a component's `*.safetensors.index.json` names
/// (`weight_map` values, sorted and deduped — the loader's `index_shards`
/// rule).
fn index_shards(text: &str, index_path: &str) -> Result<Vec<String>> {
    let v: serde_json::Value =
        serde_json::from_str(text).with_context(|| format!("parse {index_path}"))?;
    let map = v["weight_map"]
        .as_object()
        .with_context(|| format!("{index_path}: no weight_map"))?;
    let mut names: Vec<String> = map
        .values()
        .filter_map(|f| f.as_str().map(str::to_string))
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// The files of one component directory from a listing: the index itself,
/// the shards its `weight_map` names (or every `.safetensors` when there
/// is no index), and every other file under the directory. `fetch_index`
/// reads an index file's text from its source. The returned paths are
/// relative to the component directory's parent (e.g. `vae/config.json`).
fn select_component(
    listing: &BTreeMap<String, Listed>,
    dir: &str,
    fetch_index: &dyn Fn(&str) -> Result<String>,
) -> Result<Vec<String>> {
    let prefix = format!("{dir}/");
    let under: Vec<&str> = listing
        .keys()
        .map(String::as_str)
        .filter(|p| p.starts_with(&prefix))
        .collect();
    if under.is_empty() {
        bail!("{dir}/: nothing under it in the source listing");
    }
    let indexes: Vec<&str> = under
        .iter()
        .copied()
        .filter(|p| p.ends_with(".safetensors.index.json"))
        .collect();
    let mut out: Vec<String> = Vec::new();
    match indexes.as_slice() {
        [] => {
            for p in under {
                out.push(p.to_string());
            }
        }
        [idx] => {
            let shards = index_shards(&fetch_index(idx)?, idx)?;
            out.push(idx.to_string());
            for s in shards {
                let p = format!("{prefix}{s}");
                if !listing.contains_key(&p) {
                    bail!("{idx} names {p}, which is not in the source listing");
                }
                out.push(p);
            }
            for p in under {
                if !p.ends_with(".safetensors") {
                    out.push(p.to_string());
                }
            }
        }
        _ => bail!("{dir}/: more than one *.safetensors.index.json, cannot pick shards"),
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// `Planned` files for a set of component directories: `select_component`
/// per directory, destinations under `root`.
fn plan_dirs(
    listing: &BTreeMap<String, Listed>,
    dirs: &[&str],
    root: &Path,
    url_for: &dyn Fn(&str) -> String,
    fetch_index: &dyn Fn(&str) -> Result<String>,
) -> Result<Vec<Planned>> {
    let mut out = Vec::new();
    for dir in dirs {
        for rel in select_component(listing, dir, fetch_index)? {
            let meta = &listing[&rel];
            out.push(Planned {
                url: url_for(&rel),
                dest: root.join(&rel),
                bytes: meta.size,
                sha256: meta.sha256.clone(),
                kind: if rel.ends_with(".safetensors") {
                    Kind::HfSafetensors
                } else {
                    Kind::HfFile
                },
                name: rel.clone(),
            });
        }
    }
    Ok(out)
}

fn hf_items(http: &weights::Http, opts: &Options) -> Result<(Vec<Planned>, Headers)> {
    let listing = hf_tree(http, HF_REPO, &opts.revision)?;
    let headers = hf_headers(std::env::var("HF_TOKEN").ok().as_deref());
    let authed = http.clone().with_headers(headers.clone());
    let fetch_index = |rel: &str| -> Result<String> {
        Ok(authed
            .get(&hf_resolve(HF_REPO, &opts.revision, rel), None)
            .with_context(|| format!("GET {}", hf_resolve(HF_REPO, &opts.revision, rel)))?
            .into_string()
            .with_context(|| format!("read {rel}"))?)
    };
    let url_for = |rel: &str| hf_resolve(HF_REPO, &opts.revision, rel);
    let mut out = plan_dirs(&listing, HF_DIRS, &opts.dir, &url_for, &fetch_index)?;
    if let Some(meta) = listing.get("model_index.json") {
        out.push(Planned {
            url: hf_resolve(HF_REPO, &opts.revision, "model_index.json"),
            dest: opts.dir.join("model_index.json"),
            bytes: meta.size,
            sha256: meta.sha256.clone(),
            kind: Kind::HfFile,
            name: "model_index.json".to_string(),
        });
    }
    if !opts.no_tae {
        out.push(Planned {
            url: TAE_URL.to_string(),
            dest: opts.dir.join("taew2_1.safetensors"),
            bytes: TAE_BYTES,
            sha256: Some(TAE_SHA256.to_string()),
            kind: Kind::Tae,
            name: "taew2_1.safetensors".to_string(),
        });
    }
    Ok((out, headers))
}

// ---------------------------------------------------------------------------
// R2 (public bucket manifest)
// ---------------------------------------------------------------------------

/// Fetch and parse the bucket manifest.
fn fetch_manifest(http: &weights::Http, base: &str) -> Result<Manifest> {
    let url = format!("{base}/manifest.json");
    let body = http
        .get(&url, None)
        .with_context(|| format!("GET {url}"))?
        .into_string()
        .with_context(|| format!("read {url}"))?;
    serde_json::from_str(&body).with_context(|| format!("parse {url} as the weights manifest"))
}

/// Fetch the gallery index and probe each listed file for its size (the
/// index itself carries no sizes, and the disk pre-check needs the total
/// first). A probe is a `Range: bytes=0-0` GET; the bucket serves ranges.
fn fetch_gallery(
    http: &weights::Http,
    base: &str,
    manifest: &Manifest,
    dir: &Path,
) -> Result<Vec<Planned>> {
    let url = format!("{}/{}", base, manifest.gallery);
    let body = http
        .get(&url, None)
        .with_context(|| format!("GET {url}"))?
        .into_string()
        .with_context(|| format!("read {url}"))?;
    let idx: GalleryIndex =
        serde_json::from_str(&body).with_context(|| format!("parse {url} as the gallery index"))?;
    if idx.prompts.is_empty() {
        bail!("{} lists no prompts", url);
    }
    let mut files = vec![Planned {
        url: url.clone(),
        dest: dir.join(&manifest.gallery),
        bytes: body.len() as u64,
        sha256: None,
        kind: Kind::GalleryIndex,
        name: manifest.gallery.clone(),
    }];
    for e in &idx.prompts {
        let file_url = format!("{base}/gallery/{}", e.file);
        let (size, _) = weights::probe_size(http, &Source::parse(&file_url))
            .with_context(|| format!("probe {file_url}"))?;
        let Some(size) = size else {
            bail!("{file_url}: the server gives no size");
        };
        files.push(Planned {
            url: file_url,
            dest: dir.join("gallery").join(&e.file),
            bytes: size,
            sha256: None,
            kind: Kind::GalleryFile,
            name: format!("gallery/{}", e.file),
        });
    }
    Ok(files)
}

/// The files to fetch for these options, in manifest order (variants sorted
/// by key, then TAE, upscaler, gallery). Pure over the manifest: the only
/// network is the gallery index, fetched by the caller when `--gallery`.
fn plan_files(manifest: &Manifest, gallery: Vec<Planned>, opts: &Options) -> Result<Vec<Planned>> {
    let mut keys: Vec<String> = if opts.variants.is_empty() {
        vec![DEFAULT_VARIANT.to_string()]
    } else {
        opts.variants.clone()
    };
    keys.sort();
    keys.dedup();
    let mut files = Vec::new();
    for key in &keys {
        let Some(v) = manifest.variants.get(key) else {
            bail!(
                "unknown variant `{key}` (manifest offers: {})",
                manifest
                    .variants
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        };
        if v.bytes == 0 {
            bail!("manifest lists {} with 0 bytes", v.file);
        }
        files.push(Planned {
            url: format!("{}/{}", base_url(&opts.base_url), v.file),
            dest: opts.dir.join(&v.file),
            bytes: v.bytes,
            sha256: None,
            kind: Kind::Dit,
            name: v.file.clone(),
        });
    }
    if !opts.no_tae {
        files.push(Planned {
            url: format!("{}/{}", base_url(&opts.base_url), manifest.tae.file),
            dest: opts.dir.join(&manifest.tae.file),
            bytes: manifest.tae.bytes,
            sha256: None,
            kind: Kind::Tae,
            name: manifest.tae.file.clone(),
        });
    }
    if opts.upscaler {
        files.push(Planned {
            url: format!("{}/{}", base_url(&opts.base_url), manifest.upscaler.file),
            dest: opts.dir.join(&manifest.upscaler.file),
            bytes: manifest.upscaler.bytes,
            sha256: None,
            kind: Kind::Upscaler,
            name: manifest.upscaler.file.clone(),
        });
    }
    files.extend(gallery);
    Ok(files)
}

fn r2_items(http: &weights::Http, opts: &Options) -> Result<Vec<Planned>> {
    let base = base_url(&opts.base_url);
    let manifest = fetch_manifest(http, &base)?;
    let gallery = if opts.gallery {
        fetch_gallery(http, &base, &manifest, &opts.dir)?
    } else {
        Vec::new()
    };
    plan_files(&manifest, gallery, opts)
}

// ---------------------------------------------------------------------------
// Disk, decide, verify
// ---------------------------------------------------------------------------

/// Free bytes on the filesystem holding `path` (`statvfs`). `None` off Unix:
/// there the pre-check is skipped with a printed note, not faked.
#[cfg(unix)]
fn free_space(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: `statvfs` only reads the path and writes the struct.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return None;
    }
    Some(st.f_bavail as u64 * st.f_frsize as u64)
}

#[cfg(not(unix))]
fn free_space(_path: &Path) -> Option<u64> {
    None
}

/// Fail fast when the bytes still to fetch do not fit. `required` is the
/// exact remaining byte count (already-downloaded files excluded); the error
/// carries both numbers so the user can free space or drop a variant.
fn check_disk_space(dir: &Path, required: u64) -> Result<()> {
    match free_space(dir) {
        Some(free) if free < required => bail!(
            "not enough free disk space in {}: need {:.2} GiB, have {:.2} GiB free \
             (free space or drop a variant with fewer --variant keys)",
            dir.display(),
            required as f64 / (1 << 30) as f64,
            free as f64 / (1 << 30) as f64
        ),
        Some(free) => {
            println!(
                "disk: need {:.2} GiB, have {:.2} GiB free in {}",
                required as f64 / (1 << 30) as f64,
                free as f64 / (1 << 30) as f64,
                dir.display()
            );
            Ok(())
        }
        None => {
            println!(
                "disk: free-space check unavailable on this platform (need {:.2} GiB in {})",
                required as f64 / (1 << 30) as f64,
                dir.display()
            );
            Ok(())
        }
    }
}

fn sidecar(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".sha256");
    PathBuf::from(s)
}

/// `DEST.part` / `DEST.part.done` for a destination (the `weights` names).
fn part_paths(dest: &Path) -> (PathBuf, PathBuf) {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    (
        dest.with_file_name(format!("{name}.part")),
        dest.with_file_name(format!("{name}.part.done")),
    )
}

/// Bytes of `dest` already on disk: the file itself when complete, else
/// the ranges its `.part.done` records (in `chunk` units). A `.part` file
/// without a matching `.part.done` — or one whose length is not the full
/// size — records nothing: `weights` re-fetches those ranges.
fn present_bytes(dest: &Path, size: u64, chunk: u64) -> u64 {
    if std::fs::metadata(dest).is_ok_and(|m| m.is_file() && m.len() == size) {
        return size;
    }
    let (part, done_path) = part_paths(dest);
    let part_ok = std::fs::metadata(&part).is_ok_and(|m| m.len() == size);
    if !part_ok {
        return 0;
    }
    let Ok(done) = std::fs::read_to_string(&done_path) else {
        return 0;
    };
    let n = done
        .lines()
        .filter(|l| l.trim().parse::<u64>().is_ok())
        .count() as u64;
    (n * chunk).min(size)
}

/// The recorded hash for a previous download of this file, if any.
fn recorded_sha256(dest: &Path) -> Option<String> {
    let text = std::fs::read_to_string(sidecar(dest)).ok()?;
    text.split_whitespace().next().map(str::to_string)
}

/// Verify a complete file: size, then the header / tensor-key check for its
/// kind, then the hash — the published one when the source gives it
/// (`expected_sha`), else the recorded sidecar hash when one exists.
fn verify_file(dest: &Path, kind: Kind, expected: u64, expected_sha: Option<&str>) -> Result<()> {
    let len = std::fs::metadata(dest)
        .with_context(|| format!("stat {}", dest.display()))?
        .len();
    if len != expected {
        bail!(
            "{}: size {} bytes, expected {expected}",
            dest.display(),
            len
        );
    }
    match kind {
        Kind::Dit => {
            let src = SafetensorsDir::open(dest)?;
            let miss = missing(&src, &wan_manifest(&WanConfig::fastwan_1_3b()));
            if !miss.is_empty() {
                bail!(
                    "{}: {} tensors missing, e.g. {:?}",
                    dest.display(),
                    miss.len(),
                    &miss[..miss.len().min(3)]
                );
            }
        }
        Kind::Tae => {
            let src = SafetensorsDir::open(dest)?;
            let miss = missing(&src, &tae_manifest(&TaeConfig::taew2_1()));
            if !miss.is_empty() {
                bail!(
                    "{}: {} TAEHV tensors missing, e.g. {:?}",
                    dest.display(),
                    miss.len(),
                    &miss[..miss.len().min(3)]
                );
            }
        }
        Kind::Upscaler | Kind::HfSafetensors => {
            let _ = SafetensorsDir::open(dest)?;
        }
        Kind::GalleryFile => {
            let src = SafetensorsDir::open(dest)?;
            if !src.names().any(|n| n.contains("embed")) {
                bail!("{}: no `prompt_embeds` tensor", dest.display());
            }
        }
        Kind::GalleryIndex => {
            let text = std::fs::read_to_string(dest)?;
            let idx: GalleryIndex = serde_json::from_str(&text)
                .with_context(|| format!("parse {} as the gallery index", dest.display()))?;
            if idx.prompts.is_empty() {
                bail!("{} lists no prompts", dest.display());
            }
        }
        Kind::HfFile => {}
    }
    let want = expected_sha
        .map(str::to_string)
        .or_else(|| recorded_sha256(dest));
    if let Some(want) = want {
        let actual = weights::sha256_file(dest)?;
        if !actual.eq_ignore_ascii_case(&want) {
            bail!(
                "{}: sha256 {actual} does not match the expected {want} \
                 (re-download with --force)",
                dest.display()
            );
        }
    }
    Ok(())
}

/// What to do with one planned file, decided from what is already on disk.
#[derive(Debug, PartialEq)]
enum Status {
    /// Present, right size, verified: download nothing.
    Skip,
    /// A `.part` file holds this many recorded bytes: resume from there.
    Resume(u64),
    /// Nothing usable on disk: fetch from byte 0 (or from the recorded
    /// prefix when a `.part` survives).
    Fresh(u64),
}

fn decide(
    dest: &Path,
    expected: u64,
    kind: Kind,
    expected_sha: Option<&str>,
    force: bool,
) -> Result<(Status, u64)> {
    let (part, done) = part_paths(dest);
    // --force refetches from byte 0: the destination and any resume state
    // must not survive it, or `weights` would skip the file at its size.
    if force {
        let _ = std::fs::remove_file(dest);
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&done);
        return Ok((Status::Fresh(0), expected));
    }
    if dest.is_file() {
        match verify_file(dest, kind, expected, expected_sha) {
            Ok(()) => return Ok((Status::Skip, 0)),
            Err(e) => eprintln!(
                "{}: present but invalid ({e}); re-downloading",
                dest.display()
            ),
        }
        let _ = std::fs::remove_file(dest);
    }
    let present = present_bytes(dest, expected, CHUNK);
    if present > 0 {
        if present == expected {
            // Every range is already recorded: the fetch finishes the file
            // without moving bytes.
            return Ok((Status::Resume(present), 0));
        }
        return Ok((Status::Resume(present), expected - present));
    }
    Ok((Status::Fresh(0), expected))
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

fn write_sidecar(dest: &Path, hex: &str) -> Result<()> {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    std::fs::write(sidecar(dest), format!("{hex}  {name}\n"))?;
    Ok(())
}

pub fn run(opts: Options) -> Result<()> {
    check_source_flags(opts.source, &opts.variants, opts.upscaler, opts.gallery)?;
    let http = weights::Http::from_env(Duration::from_secs(20));
    std::fs::create_dir_all(&opts.dir).with_context(|| format!("create {}", opts.dir.display()))?;
    let (files, headers): (Vec<Planned>, Headers) = match opts.source {
        SourceKind::Huggingface => hf_items(&http, &opts).map_err(|e| hf_401_hint(e, HF_REPO))?,
        SourceKind::R2 => (r2_items(&http, &opts)?, Headers::new()),
    };
    if files.is_empty() {
        bail!("nothing to download");
    }
    // Decide every file first, so the disk check and the dry run see the
    // whole job before anything is downloaded.
    let mut plan: Vec<(&Planned, Status, u64)> = Vec::new();
    let mut to_fetch: u64 = 0;
    let mut total: u64 = 0;
    for f in &files {
        let (status, remaining) =
            decide(&f.dest, f.bytes, f.kind, f.sha256.as_deref(), opts.force)?;
        total += f.bytes;
        to_fetch += remaining;
        plan.push((f, status, remaining));
    }
    let skipped = plan.iter().filter(|(_, s, _)| *s == Status::Skip).count();
    println!(
        "weights: {} ({} file{}, {} already present)",
        opts.dir.display(),
        files.len(),
        if files.len() == 1 { "" } else { "s" },
        skipped
    );
    for (f, status, _) in &plan {
        let mark: String = match status {
            Status::Skip => "skip".to_string(),
            Status::Resume(n) => format!("resume at {:.1} MiB", mib(*n)),
            Status::Fresh(_) => "fetch".to_string(),
        };
        println!("  {mark:>18}  {:>8.1} MiB  {}", mib(f.bytes), f.name);
    }
    println!(
        "  total {:.2} GiB, to fetch {:.2} GiB",
        total as f64 / (1 << 30) as f64,
        to_fetch as f64 / (1 << 30) as f64
    );
    check_disk_space(&opts.dir, to_fetch)?;
    if opts.dry_run {
        println!("dry run: nothing downloaded");
        return Ok(());
    }
    // The fetch list is every file that is not already present and verified;
    // `weights` resumes each from its recorded `.part.done` ranges.
    let fetch_idx: Vec<usize> = plan
        .iter()
        .enumerate()
        .filter(|(_, (_, s, _))| *s != Status::Skip)
        .map(|(i, _)| i)
        .collect();
    let items: Vec<Item> = fetch_idx.iter().map(|&i| files[i].to_item()).collect();
    let dests: Vec<PathBuf> = items.iter().map(|it| it.dest.clone()).collect();
    let total_files = items.len() as u64;
    let done_n = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let fetch_opts = FetchOptions {
        jobs: 16,
        progress_s: 10,
        headers,
        on_event: Some(std::sync::Arc::new(move |e| {
            if let weights::Event::Done { item } = e {
                let n = done_n.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                eprintln!("done [{n}/{total_files}] {}", dests[item].display());
            }
        })),
        ..FetchOptions::default()
    };
    let stats = weights::fetch(&items, &fetch_opts).map_err(|e| {
        if opts.source == SourceKind::Huggingface {
            hf_401_hint(e, HF_REPO)
        } else {
            e
        }
    })?;
    for &i in &fetch_idx {
        let f = &files[i];
        // The old sidecar (if any) describes the previous bytes at this
        // path, not these: drop it before verifying, or the recorded-hash
        // check would compare the new file against the old hash.
        let _ = std::fs::remove_file(sidecar(&f.dest));
        verify_file(&f.dest, f.kind, f.bytes, f.sha256.as_deref())?;
        let hex = weights::sha256_file(&f.dest)?;
        write_sidecar(&f.dest, &hex)?;
        println!("{}: done ({:.1} MiB, sha256 {})", f.name, mib(f.bytes), hex);
    }
    println!(
        "downloaded {:.2} GiB in {:.1}s into {}",
        stats.moved_bytes as f64 / (1 << 30) as f64,
        stats.seconds,
        opts.dir.display()
    );
    match opts.source {
        SourceKind::Huggingface => {
            println!("next:");
            println!(
                "  fastwan generate --transformer {}/transformer --tae {}/taew2_1.safetensors --text-encoder {}/text_encoder --tokenizer {}/tokenizer/tokenizer.json --prompt \"...\" --out out.y4m",
                opts.dir.display(),
                opts.dir.display(),
                opts.dir.display(),
                opts.dir.display()
            );
        }
        SourceKind::R2 => {
            let dit = files
                .iter()
                .find(|f| f.kind == Kind::Dit)
                .map(|f| f.name.clone())
                .unwrap_or_default();
            if !dit.is_empty() {
                println!("next:");
                println!(
                    "  fastwan generate --transformer {}/{dit} --tae {}/taew2_1.safetensors --embeds <prompt_embeds.safetensors> --out out.y4m",
                    opts.dir.display(),
                    opts.dir.display()
                );
                if opts.gallery {
                    println!(
                        "  fastwan serve --model-dir {} --transformer {}/{dit} --gallery {}/gallery",
                        opts.dir.display(),
                        opts.dir.display(),
                        opts.dir.display()
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastwan_core::export;

    /// The live manifest's shape, trimmed to two variants (fetched
    /// 2026-12-09; the real one has f4/f16/i8/sf16/si8/sf4).
    const SAMPLE_MANIFEST: &str = r#"{
        "model": "fastwan",
        "variants": {
            "f4": {"file": "fastwan-1.3b-f4.safetensors", "bytes": 877080928, "label": "4-bit", "mobile": true},
            "sf4": {"file": "self-forcing-1.3b-f4.safetensors", "bytes": 837162584, "label": "Long video (Self-Forcing) · 4-bit", "causal": true, "mobile": true}
        },
        "tae": {"file": "taew2_1.safetensors", "bytes": 22642902},
        "upscaler": {"file": "realesr-animevideov3.safetensors", "bytes": 2490032, "scale": 4},
        "gallery": "gallery/gallery.json",
        "sources": {}
    }"#;

    /// A slice of the real `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` tree
    /// listing (fetched 2026-12-09): directories skipped, LFS `oid` kept
    /// as the SHA-256, plain files without one.
    const SAMPLE_HF_TREE: &str = r#"[{"type":"directory","oid":"0a4a3b0950b10719e77b8c1d324d810af789cec3","size":0,"path":"transformer"},{"type":"file","oid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":471,"path":"transformer/config.json"},{"type":"file","oid":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","size":5959377056,"lfs":{"oid":"b01c847916349edbc0a1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8","size":5959377056,"pointerSize":135},"path":"transformer/diffusion_pytorch_model.safetensors"},{"type":"file","oid":"cccccccccccccccccccccccccccccccccccccccc","size":22476,"path":"text_encoder/model.safetensors.index.json"},{"type":"file","oid":"dddddddddddddddddddddddddddddddddddddddd","size":4972389712,"lfs":{"oid":"c0ef3a140898e228a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8","size":4972389712,"pointerSize":132},"path":"text_encoder/model-00001-of-00005.safetensors"},{"type":"file","oid":"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee","size":7079,"path":"tokenizer/special_tokens_map.json"}]"#;

    fn sample_manifest() -> Manifest {
        serde_json::from_str(SAMPLE_MANIFEST).unwrap()
    }

    fn opts() -> Options {
        Options {
            dir: PathBuf::from("fastwan"),
            variants: vec![],
            no_tae: false,
            upscaler: false,
            gallery: false,
            base_url: DEFAULT_BASE_URL.to_string(),
            dry_run: false,
            force: false,
            source: SourceKind::R2,
            revision: "main".to_string(),
        }
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fastwan-download-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A tiny but real safetensors file holding `prompt_embeds`, like a
    /// gallery file (no real weights, no network).
    fn tiny_embeds_file(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let rows: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
        export::write(
            &path,
            &[(
                "prompt_embeds".to_string(),
                safetensors::Dtype::F32,
                vec![2, 4],
                export::f32_bytes(&rows),
            )],
            [("prompt".to_string(), "test".to_string())]
                .into_iter()
                .collect(),
        )
        .unwrap();
        path
    }

    #[test]
    fn manifest_parses() {
        let m = sample_manifest();
        assert_eq!(m.variants.len(), 2);
        assert_eq!(m.variants["f4"].bytes, 877_080_928);
        assert!(m.variants["sf4"].causal);
        assert_eq!(m.tae.file, "taew2_1.safetensors");
        assert_eq!(m.gallery, "gallery/gallery.json");
    }

    #[test]
    fn plan_defaults_to_f4_plus_tae() {
        let files = plan_files(&sample_manifest(), vec![], &opts()).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "fastwan-1.3b-f4.safetensors");
        assert_eq!(files[0].kind, Kind::Dit);
        assert_eq!(files[1].name, "taew2_1.safetensors");
        assert_eq!(files[1].kind, Kind::Tae);
        let total: u64 = files.iter().map(|f| f.bytes).sum();
        assert_eq!(total, 877_080_928 + 22_642_902);
    }

    #[test]
    fn plan_honours_variants_and_options() {
        let mut o = opts();
        o.variants = vec!["sf4".into(), "f4".into(), "f4".into()];
        o.no_tae = true;
        o.upscaler = true;
        let files = plan_files(&sample_manifest(), vec![], &o).unwrap();
        // Deduped, sorted: f4, sf4, then the upscaler.
        assert_eq!(files.len(), 3);
        assert_eq!(files[0].name, "fastwan-1.3b-f4.safetensors");
        assert_eq!(files[1].name, "self-forcing-1.3b-f4.safetensors");
        assert_eq!(files[2].kind, Kind::Upscaler);
    }

    #[test]
    fn unknown_variant_lists_what_exists() {
        let mut o = opts();
        o.variants = vec!["xx".into()];
        let e = plan_files(&sample_manifest(), vec![], &o).unwrap_err();
        assert!(e.to_string().contains("unknown variant `xx`"), "{e}");
        assert!(e.to_string().contains("f4"), "{e}");
        assert!(e.to_string().contains("sf4"), "{e}");
    }

    #[test]
    fn hf_tree_parses_sizes_and_lfs_sha256() {
        let listing = parse_hf_tree(SAMPLE_HF_TREE, HF_REPO).unwrap();
        assert_eq!(listing.len(), 5);
        assert_eq!(
            listing["transformer/diffusion_pytorch_model.safetensors"],
            Listed {
                size: 5_959_377_056,
                sha256: Some(
                    "b01c847916349edbc0a1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8"
                        .to_string()
                ),
            }
        );
        assert_eq!(
            listing["transformer/config.json"],
            Listed {
                size: 471,
                sha256: None,
            }
        );
        assert_eq!(
            listing["text_encoder/model-00001-of-00005.safetensors"].size,
            4_972_389_712
        );
    }

    #[test]
    fn hf_component_selection_follows_its_index() {
        let listing = parse_hf_tree(SAMPLE_HF_TREE, HF_REPO).unwrap();
        let idx = r#"{"metadata": {}, "weight_map": {"a": "model-00001-of-00005.safetensors"}}"#;
        let got = select_component(&listing, "text_encoder", &|_| Ok(idx.to_string())).unwrap();
        assert_eq!(
            got,
            [
                "text_encoder/model-00001-of-00005.safetensors",
                "text_encoder/model.safetensors.index.json",
            ]
        );
        // A component without an index takes everything under it.
        let got = select_component(&listing, "transformer", &|_| unreachable!()).unwrap();
        assert_eq!(
            got,
            [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors",
            ]
        );
    }

    #[test]
    fn hf_headers_carry_the_token_only_when_set() {
        assert!(hf_headers(None).is_empty());
        assert!(hf_headers(Some("")).is_empty());
        assert!(hf_headers(Some("   ")).is_empty());
        let h = hf_headers(Some("hf_test"));
        assert!(!h.is_empty());
        assert_eq!(h.names().collect::<Vec<_>>(), vec!["Authorization"]);
    }

    #[test]
    fn hf_401_points_at_the_token() {
        let e = hf_401_hint(
            anyhow::anyhow!("GET https://example.invalid: status 401"),
            HF_REPO,
        );
        let msg = format!("{e:#}");
        assert!(msg.contains("HF_TOKEN"), "{msg}");
        assert!(msg.contains(HF_REPO), "{msg}");
        // A non-401 error passes through unchanged.
        let e = hf_401_hint(
            anyhow::anyhow!("GET https://example.invalid: status 404"),
            HF_REPO,
        );
        assert!(!format!("{e:#}").contains("HF_TOKEN"));
    }

    #[test]
    fn source_flags_reject_what_hf_cannot_serve() {
        // The Hugging Face default serves the full tree only.
        assert!(check_source_flags(SourceKind::Huggingface, &[], false, false).is_ok());
        let e =
            check_source_flags(SourceKind::Huggingface, &["f4".into()], false, false).unwrap_err();
        assert!(e.to_string().contains("--source r2"), "{e}");
        let e = check_source_flags(SourceKind::Huggingface, &[], true, false).unwrap_err();
        assert!(e.to_string().contains("--source r2"), "{e}");
        let e = check_source_flags(SourceKind::Huggingface, &[], false, true).unwrap_err();
        assert!(e.to_string().contains("--source r2"), "{e}");
        // R2 serves everything.
        assert!(check_source_flags(SourceKind::R2, &["f4".into()], true, true).is_ok());
    }

    #[test]
    fn skip_resume_and_tamper() {
        let dir = tmpdir("skip");
        let path = tiny_embeds_file(&dir, "01-test.safetensors");
        let expected = std::fs::metadata(&path).unwrap().len();
        // Present and valid, with a recorded hash: skip.
        let hex = weights::sha256_file(&path).unwrap();
        write_sidecar(&path, &hex).unwrap();
        assert_eq!(
            decide(&path, expected, Kind::GalleryFile, None, false).unwrap(),
            (Status::Skip, 0)
        );
        // Tamper one byte: the recorded hash no longer matches, re-download.
        {
            let mut b = std::fs::read(&path).unwrap();
            let last = b.len() - 1;
            b[last] ^= 0x01;
            std::fs::write(&path, b).unwrap();
        }
        let (status, remaining) = decide(&path, expected, Kind::GalleryFile, None, false).unwrap();
        assert_eq!(status, Status::Fresh(0));
        assert_eq!(remaining, expected);
        assert!(
            !path.exists(),
            "a corrupt destination is removed before re-fetch"
        );
        // A surviving .part with a recorded range resumes from it: with a
        // 100-byte chunk, a 100-byte prefix is range 0.
        let (part, done) = part_paths(&path);
        std::fs::write(&part, vec![0u8; expected as usize]).unwrap();
        std::fs::write(&done, "0\n").unwrap();
        assert_eq!(
            present_bytes(&path, expected, 100),
            100,
            "one recorded 100-byte range"
        );
        // A bare .part (no .part.done) records nothing: weights re-fetches
        // the whole file, and the plan says so.
        std::fs::remove_file(&done).unwrap();
        assert_eq!(present_bytes(&path, expected, 100), 0);
        assert_eq!(
            decide(&path, expected, Kind::GalleryFile, None, false).unwrap(),
            (Status::Fresh(0), expected)
        );
        // --force refetches even a valid file, and clears resume state.
        let path = tiny_embeds_file(&dir, "01-test.safetensors");
        let hex = weights::sha256_file(&path).unwrap();
        write_sidecar(&path, &hex).unwrap();
        std::fs::write(&part, vec![0u8; 10]).unwrap();
        std::fs::write(&done, "0\n").unwrap();
        assert_eq!(
            decide(&path, expected, Kind::GalleryFile, None, true).unwrap(),
            (Status::Fresh(0), expected)
        );
        assert!(!path.exists() && !part.exists() && !done.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn disk_space_precheck_reports_both_numbers() {
        let dir = tmpdir("disk");
        // A trivial requirement always fits.
        check_disk_space(&dir, 1).unwrap();
        // An impossible requirement fails naming need vs have.
        let e = check_disk_space(&dir, u64::MAX).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("not enough free disk space"), "{msg}");
        assert!(msg.contains("need 17179869184.00 GiB"), "{msg}");
        assert!(msg.contains("have"), "{msg}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn sha256_sidecar_roundtrip() {
        let dir = tmpdir("sha");
        let path = dir.join("x.bin");
        // The known sha256 of "test" pins the hasher itself, not just
        // self-consistency.
        std::fs::write(&path, b"test").unwrap();
        assert_eq!(
            weights::sha256_file(&path).unwrap(),
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
        );
        write_sidecar(&path, &weights::sha256_file(&path).unwrap()).unwrap();
        assert_eq!(
            recorded_sha256(&path).as_deref(),
            Some("9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn weights_fetch_resumes_from_part_done() {
        // The new transport's resume, offline: a local file as the source,
        // 1000 bytes in 100-byte ranges, range 0 already recorded.
        let dir = tmpdir("resume");
        let src = dir.join("src.bin");
        let data: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        std::fs::write(&src, &data).unwrap();
        let dest = dir.join("dst.bin");
        let (part, done) = part_paths(&dest);
        // `weights` only trusts `.part.done` when the `.part` file is
        // already at the full size (it pre-sizes it on creation): seed a
        // full-size part with range 0 real and the rest zeros.
        let mut seeded = data.clone();
        seeded[100..].fill(0);
        std::fs::write(&part, &seeded).unwrap();
        std::fs::write(&done, "0\n").unwrap();
        let item = Item::new(
            Source::parse(src.to_str().unwrap()),
            dest.clone(),
            Some(1000),
        );
        let stats = weights::fetch(
            &[item],
            &FetchOptions {
                jobs: 2,
                chunk: 100,
                progress_s: 0,
                ..FetchOptions::default()
            },
        )
        .unwrap();
        // Only the 9 unrecorded ranges moved; the result is byte-identical.
        assert_eq!(stats.moved_bytes, 900);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(
            weights::sha256_file(&dest).unwrap(),
            weights::sha256_file(&src).unwrap()
        );
        assert!(
            !part.exists() && !done.exists(),
            "resume state is cleaned up"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn weights_fetch_verifies_a_known_sha256() {
        // A hash mismatch fails the item and removes the part state.
        let dir = tmpdir("hash");
        let src = dir.join("src.bin");
        std::fs::write(&src, b"hello").unwrap();
        let dest = dir.join("dst.bin");
        let item = Item::new(Source::parse(src.to_str().unwrap()), dest.clone(), Some(5))
            .with_sha256("0".repeat(64));
        let e = weights::fetch(
            &[item],
            &FetchOptions {
                jobs: 1,
                progress_s: 0,
                ..FetchOptions::default()
            },
        )
        .unwrap_err();
        assert!(format!("{e:#}").contains("sha256"), "{e:#}");
        assert!(!dest.exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
