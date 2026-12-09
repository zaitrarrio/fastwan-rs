# `fastwan download`: weights from Hugging Face (default) or the public bucket

```bash
fastwan download                          # full HF tree + TAEHV into ./fastwan
fastwan download --dry-run                # plan, sizes, disk check; downloads nothing
fastwan download --source r2              # f4 DiT + TAEHV from the public bucket
fastwan download --source r2 --variant f16 --upscaler --gallery
fastwan download --variant sf4 --dir ~/weights/fastwan   # --source r2
```

By default the command fetches the full Hugging Face Diffusers tree —
`FastVideo/FastWan2.1-T2V-1.3B-Diffusers` (`transformer/` + the UMT5 text
encoder + `tokenizer/`, the same tree `task weights` and the README's
`huggingface-cli download` lines fetch) — plus the TAEHV decoder. That is
what `generate --transformer <dir>/transformer` loads.

**The Hugging Face repo is public.** The Hub API reports `"private":
false`, and the tree listing and file downloads work anonymously (verified
2026-12-09). No token is required. When `HF_TOKEN` is set in the
environment it is sent as a Bearer token on Hugging Face requests — env
var only, never argv, never logs — so a token-holding account works
unchanged. If Hugging Face ever answers 401, the command fails with a
pointer at `HF_TOKEN` instead of a bare status.

**The TAEHV decoder does not come from Hugging Face.** There is no
`madebyollin/taehv` repo on Hugging Face (the Hub API answers 401 for it);
the canonical weights are published on GitHub
(`github.com/madebyollin/taehv`, `safetensors/taew2_1.safetensors`), so the
command fetches that file from GitHub, pinned to commit
`a1c8e6a2ba77b91f284ef98935ec5bd21a41d786` and verified against its
published SHA-256.

**Transport is `weights`** (the shared ranged-transfer library, git-pinned
to the same rev `ltx-cli` uses): parallel ranges, `DEST.part` +
`DEST.part.done` resume, skip files already at their size, SHA-256
checked before the rename when a hash is known. There is no hand-rolled
downloader left in this command and `ureq` is not its transport (it
remains a dependency only because `worker.rs` uses it).

## What it fetches

### Default source: Hugging Face

The file list (sizes and LFS SHA-256s) comes from the Hub API at run time.
Sizes below are from the live tree, 2026-12-09 (revision `main`):

| path | bytes | what |
|---|---|---|
| `transformer/diffusion_pytorch_model.safetensors` | 5,959,377,056 | the DiT, bf16 (single file) |
| `transformer/config.json` | 471 | DiT config |
| `text_encoder/model-0000{1..5}-of-00005.safetensors` | 22,723,671,744 total | UMT5-XXL, bf16, 5 shards (picked via `model.safetensors.index.json`) |
| `text_encoder/config.json`, `model.safetensors.index.json` | 23,330 | text-encoder config + shard index |
| `tokenizer/tokenizer.json`, `spiece.model`, `tokenizer_config.json`, `special_tokens_map.json` | 21,454,609 | tokenizer |
| `model_index.json` | 403 | Diffusers index |
| `taew2_1.safetensors` | 22,642,902 | TAEHV decoder, from GitHub (see above) |

Total ≈ **28.7 GB**. (The "11 GB UMT5" figure in older notes is the
parameter count — 11 B parameters in bf16 is 22.7 GB on disk.)

Layout after a default run (same default directory as
`scripts/weights/download.sh`, `MODEL_DIR=fastwan`):

```text
fastwan/
  transformer/diffusion_pytorch_model.safetensors
  transformer/config.json
  text_encoder/model-00001-of-00005.safetensors …
  tokenizer/tokenizer.json
  model_index.json
  taew2_1.safetensors
  taew2_1.safetensors.sha256   # recorded hash, see below
```

Then:

```bash
fastwan generate --transformer fastwan/transformer --tae fastwan/taew2_1.safetensors \
  --text-encoder fastwan/text_encoder --tokenizer fastwan/tokenizer/tokenizer.json \
  --prompt "..." --out out.y4m
```

### Fallback source: R2 (`--source r2`)

The public R2 bucket `fastwan-public`, at the same base URL the browser
page uses (`PUBLIC_WEIGHTS` in `web/demo.html`):
`https://weights.fastwan.dev/v1`. No credentials. It holds the
ready-to-generate quantized single-file DiT checkpoints `fastwan quantize`
writes (block-ordered, so the browser can Range-fetch one block at a time),
the TAEHV decoder, the ×4 upscaler, and the prompt gallery. The manifest
(`<base>/manifest.json`, fetched live on every run) lists the files and
their sizes. Sizes below are from the live manifest, 2026-12-09:

| variant | file | bytes | what |
|---|---|---|---|
| `f4` (default) | `fastwan-1.3b-f4.safetensors` | 877,080,928 | `quantize --weights int4-hqq-g64`: block linears 4-bit, rest f16 |
| `f16` | `fastwan-1.3b-f16.safetensors` | 2,979,733,280 | `quantize --weights native`: everything f16 |
| `i8` | `fastwan-1.3b-i8.safetensors` | 1,562,717,184 | `quantize --weights int8`: block linears int8, rest f16 |
| `sf16` | `self-forcing-1.3b-f16.safetensors` | 2,838,076,944 | Self-Forcing (long video, `--causal`), f16 |
| `si8` | `self-forcing-1.3b-i8.safetensors` | 1,489,624,408 | Self-Forcing, int8 |
| `sf4` | `self-forcing-1.3b-f4.safetensors` | 837,162,584 | Self-Forcing, 4-bit |
| — | `taew2_1.safetensors` | 22,642,902 | TAEHV decoder (fetched by default; `--no-tae` to skip) |
| — | `realesr-animevideov3.safetensors` | 2,490,032 | ×4 upscaler (`--upscaler`) |
| — | `gallery/` | ~3.9 MB | 16 prompts, f16 UMT5 embeddings (`--gallery`) |

The default variant is `f4`: the 4-bit checkpoint the repo's phone /
Metal-class path uses (4-bit only there), and the smallest download. Repeat
`--variant` for several. The `sf*` variants need `generate --causal`; the
others take a normal `generate`. `--variant`, `--upscaler` and `--gallery`
are R2-only: Hugging Face hosts a single bf16 transformer and neither the
upscaler nor the gallery, so those flags with the default source fail fast
with a pointer at `--source r2` instead of downloading the wrong thing.

Layout after `fastwan download --source r2` (flat, so `generate
--transformer` takes the file directly):

```text
fastwan/
  fastwan-1.3b-f4.safetensors
  fastwan-1.3b-f4.safetensors.sha256   # recorded hash, see below
  taew2_1.safetensors
  taew2_1.safetensors.sha256
  gallery/gallery.json                # only with --gallery
  gallery/01-….safetensors …
```

Then:

```bash
fastwan generate --transformer fastwan/fastwan-1.3b-f4.safetensors \
  --tae fastwan/taew2_1.safetensors --embeds <prompt_embeds.safetensors> --out out.y4m
fastwan serve --model-dir fastwan --transformer fastwan/fastwan-1.3b-f4.safetensors \
  --gallery fastwan/gallery
```

## Safety properties

- **Disk pre-check.** Before downloading anything, the command stats the
  destination filesystem (`statvfs`) and fails fast when the bytes still to
  fetch do not fit, printing need vs have in GiB. Already-present files are
  excluded from the requirement. Off Unix the check is unavailable and the
  command says so instead of faking it.
- **Resume / skip.** Files download to `<file>.part` with finished ranges
  recorded in `<file>.part.done`, and are renamed only once complete and
  verified. A later run skips a file that is present, the right size, and
  verified; a surviving `.part` resumes with only its unrecorded ranges
  (a `.part` without a matching `.part.done` records nothing and is
  re-fetched whole). `--force` re-downloads everything.
- **Verification.** Hugging Face files carry LFS SHA-256s, and the TAEHV
  file a published SHA-256 — `weights` checks those before the rename, and
  a file already at its size is hashed against them before it is skipped,
  so a corrupted complete file is re-downloaded instead of silently
  skipped. The R2 manifest carries sizes but **no sha256 hashes**, so
  there is no published hash to check R2 files against. An R2 download is
  verified by (1) size against the manifest and (2) the safetensors header
  parsing with every expected tensor key present — the same
  `SafetensorsDir::open` + `missing()` check `generate` runs on load, mmap
  only, the weights are never read whole. A sha256 is also computed at
  download time, printed, and stored in a `<file>.sha256` sidecar, so a
  later run skips by size + recorded hash. One honest limit: a resumed
  `.part` prefix is trusted on its recorded ranges, not re-hashed against
  a published value (there is none for R2); if a file is suspect, re-fetch
  it with `--force`.
- **Progress.** `weights` prints aggregate progress on stderr (GB moved /
  total, GB/s); the plan and the per-file `done … sha256 …` lines go to
  stdout.

## Options

```text
--dir <path>        destination directory (default: fastwan)
--source <kind>     huggingface (default) or r2
--revision <rev>    Hugging Face revision: branch, tag or commit (default: main)
--variant <key>     repeatable; f4 (default), f16, i8, sf16, si8, sf4 (R2 only)
--no-tae            skip taew2_1.safetensors
--upscaler          also fetch realesr-animevideov3.safetensors (R2 only)
--gallery           also fetch gallery/ (gallery.json + 16 embeddings files) (R2 only)
--base-url <url>    manifest + file base (R2 only; default: https://weights.fastwan.dev/v1)
--dry-run           print the plan and the disk check; download nothing
--force             re-download files that are already present and valid
```
