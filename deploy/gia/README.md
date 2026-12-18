# FastWan load-balancing endpoint

Built for zaitrarrio/fastwan-rs at 0d6d077dc81c59522437eff47589144d40569502. Build from the repository root. The deployment patch applies inside the Docker build tree. It includes the WGSL workgroup barrier fix.

```sh
docker build --platform linux/amd64 -f deploy/gia/Dockerfile -t gia-fastwan .
docker run --rm --gpus all gia-fastwan check --backend wgpu
```

Use a RunPod load-balancing endpoint. The image starts the native FastWan Rust service through `fastwan gia`. Use PORT=PORT_HEALTH=8080, GET /ping, and mount the writable FastWan network volume at /runpod-volume. Run as UID 10001. The host must inject a Vulkan-capable GPU driver and graphics ICD. Use one request per worker and scale to zero when idle. The worker accepts a minimum 16-byte internal credential from GIA_WORKER_TOKEN. The gateway supplies it in X-Gia-Token. Browser users authenticate at the gateway. Keep the service credential off the client.

## Native FastWan embeddings

Use the same gateway credential and JSON content type for both POST routes. They share a single busy guard and return HTTP 429 when another job is active. GET /ping remains available.

Send `POST /embeddings` with a JSON body such as `{"prompt":"A gull crosses a moonlit harbor."}`. FastWan runs its own CPU `fastwan_text::PromptEncoder` in the Rust process. It uses no external text service. The request body limit is 65,536 bytes, with at most 16,384 UTF-8 bytes after trimming whitespace. The service rejects empty prompts, extra fields and token counts outside 1 to 512. A successful response is a raw `application/octet-stream` EMB1 v1 BF16 payload with no padding. The 14-byte header contains ASCII EMB1, the bytes 1 and 1, then the token count and 4096 as big-endian u32. The remaining bytes are finite, little-endian BF16 values in row-major order. Responses are marked no-store.

Mount the staged Wan UMT5-XXL directory at `/runpod-volume/weights/gia-text/umt5-xxl_wan_v1` or configure an absolute `FASTWAN_UMT5_DIR`. The directory should contain `tokenizer.json` and all five `model-0000N-of-00005.safetensors` shards. The native loader scans the directory and does not need an index file. It memory-maps the files on first use. Keep the mounted files immutable for the lifetime of the worker. Stage a new directory and restart to update the model. Allow host memory for the roughly 22.7 GB FP32 checkpoint and working memory. A cold network volume can make the first call slow. A missing or invalid model returns HTTP 503. The encoder does not download files or log prompt text.

## Video generation

POST /generate with JSON. Base64-encode the entire UMT5-XXL Wan EMB1 v1 BF16 wire response. One to 512 real token rows with 4096 columns are accepted. Use this service only from the gateway.

```json
{"model":"self-forcing","seed":1,"frames":81,"emb1_b64":"<standard-base64>"}
```

The model, seed and frame defaults are shown above. The worker rejects URLs, user-specified paths and arbitrary CLI options. It rounds frames up to a legal generation boundary and trims to the exact requested count. Success returns an H.264 MP4, 480×272 at 16 fps, limited to 30,000,000 bytes. The busy response is HTTP 429. HTTP 502 indicates a worker failure, including a failed weight check or unavailable GPU.

| Model | File | Size in bytes | Frame range |
|---|---|---:|---:|
| self-forcing | self-forcing-1.3b-f16.safetensors | 2,838,076,944 | 1–960 |
| self-forcing-int8 | self-forcing-1.3b-i8.safetensors | 1,489,624,408 | 1–960 |
| self-forcing-int4 | self-forcing-1.3b-f4.safetensors | 837,162,584 | 1–960 |
| fastwan | fastwan-1.3b-f16.safetensors | 2,979,733,280 | 1–81 |
| fastwan-int8 | fastwan-1.3b-i8.safetensors | 1,562,717,184 | 1–81 |
| fastwan-int4 | fastwan-1.3b-f4.safetensors | 877,080,928 | 1–81 |

This gives two model families with three precision choices each. Self-Forcing uses a 12-frame latent cache with three pinned latent frames and streams 3-latent-frame blocks through TAEHV. The endpoint allows up to 60 seconds for one continuous prompt. Actual capacity depends on hardware, cold transfers and the upstream request deadline. FastWan uses dense attention. Its weights must never enter the causal path.

## Storage and checks

For rendering the worker reads the six named files and taew2_1.safetensors (22,642,902 bytes) from /runpod-volume/weights/fastwan-rs. It requests missing files from the fixed public [FastWan manifest origin](https://weights.fastwan.dev/v1/manifest.json) over HTTPS in ranges of at most 64 MiB. Each object must match its pinned size, ETag and 512 KiB header SHA-256. The decoder also has a full SHA-256. The DiT transfer check recomputes the R2 multipart MD5 ETag from the expected 8 or 64 MiB part sizes. This detects damaged transfers, with weaker adversarial guarantees than a separately published full SHA-256.

The worker validates a temporary file first, then creates the final name by same-directory hard link. Existing files are never replaced. A mismatched existing asset or a volume without hard-link support fails closed. Preloading matching files bypasses first-download publication. The worker reads the volume and reloads the renderer for each request. The image contains no model checkpoints or server credentials.

## Verification

The build runs eight adapter tests covering all model and duration choices against the upstream CLI parser, embedding conversion and exact padding through the real gallery loader, invalid requests, collision-safe publication, native prompt validation, unpadded finite BF16 serialization, and Y4M-to-MP4 trimming. For a manual run in a disposable copy, apply `sh deploy/gia/install-worker.sh` once and run

```sh
GIA_TEST_FFMPEG="$(command -v ffmpeg)" cargo test --locked -p fastwan-cli --bin fastwan
```

Set GIA_TEST_TAE to an absolute decoder path to include the full digest check. Run `python3 deploy/gia/check-http.py target/release/fastwan` to check authorization, input validation and the missing-model response using an empty temporary directory. A physical GPU render, encoding from actual mounted weights and a full-duration HTTP request remain separate deployment tests.
