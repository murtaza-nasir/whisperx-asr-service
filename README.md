# WhisperX ASR API Service

[![Version](https://img.shields.io/github/v/release/murtaza-nasir/whisperx-asr-service?label=version&color=blue)](https://github.com/murtaza-nasir/whisperx-asr-service/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Docker Build](https://github.com/murtaza-nasir/whisperx-asr-service/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/murtaza-nasir/whisperx-asr-service/actions/workflows/docker-publish.yml)
[![Docker Pulls](https://img.shields.io/docker/pulls/learnedmachine/whisperx-asr-service)](https://hub.docker.com/r/learnedmachine/whisperx-asr-service)
[![GPU Recommended](https://img.shields.io/badge/GPU%20Recommended-NVIDIA%20CUDA-76B900.svg)](https://developer.nvidia.com/cuda-zone)

**For self-hosted, single-operator use**

A simple ASR API service powered by WhisperX for transcription with speaker diarization. Built for self-hosters running [Speakr](https://github.com/murtaza-nasir/speakr) or similar applications. See [Limitations](#limitations) and [Security Notes](#security-notes).

> **Two Docker image variants are published per release.**
>
> | Device | Pull this tag |
> |----------|---------------|
> | **RTX 50xx GPU (Blackwell)** | `learnedmachine/whisperx-asr-service:blackwell` (PyTorch 2.8.0 / cu128) |
> | CPU or any other NVIDIA GPU (10xx, 20xx, 30xx, 40xx, A-series, H-series) | `learnedmachine/whisperx-asr-service:latest` (PyTorch 2.7.1 / cu126) |
>
> See [Image Variants](#image-variants) for details.

## What This Does

- Transcribes audio files using OpenAI Whisper models
- Identifies speakers ("Who spoke when") using Pyannote.audio (default) or NVIDIA Nemotron-3-Diarization (`DIARIZE_BACKEND=nemotron`; no Hugging Face token, no speaker embeddings)
- Returns word-level timestamps
- Supports 90+ languages
- Outputs JSON, SRT, VTT, TSV formats
- Runs on your own GPU hardware via Docker

## Limitations

- **Single-operator service**: There are no user accounts, roles or quotas per client. An [API key](#api-key) is optional.
- **No access control by default**: No API key is required, and port 9000 is published on all host interfaces. See [Security Notes](#security-notes) before use outside a trusted network.
- **Global limits**: The queue and admission limits apply to the service as a whole and not to each client.
- **GPU recommended, not required**: ~5GB VRAM is sufficient for the large models. For use without a GPU, remove the GPU reservation from the Compose file and leave `DEVICE`, `COMPUTE_TYPE` and `BATCH_SIZE` unset. The CPU is then used, with `int8` and a batch size of 2. Transcription on a CPU is slow, and only the tiny, base and small models are practical.
- **File size limits**: Large audio files (>1GB) can cause out-of-memory errors
- **VRAM usage**: Memory consumption increases with file size and diarization
- **Diarization backends**: the default pyannote backend supports 256-dimensional speaker embeddings, speaker-count hints and diarization tuning. The optional, opt-in Nemotron backend needs no Hugging Face token or model agreements, detects up to 8 speakers automatically, ignores speaker-count hints and does not return speaker embeddings. Speakr v0.12.4 and later can compute local speaker embeddings on the Speakr server when the service returns none. Nemotron also used about 360-400 MB more PyTorch-allocated VRAM in project tests and has no out-of-memory batch retry. See [Choosing a Diarization Backend](#choosing-a-diarization-backend).
- **Breaking changes**: These are possible in 0.x releases. Pin the version you run and read the release notes before upgrading.

## How It Works

```
Audio --> Whisper (transcription) --> Wav2Vec2 (alignment) --> Speaker diarization (Pyannote default or Nemotron) --> Output
```

The service supports two serving modes:

- **Simple mode** (default): Single-process uvicorn with an async GPU queue. Requests are serialized through a semaphore so only one pipeline runs on the GPU at a time. Good for single-GPU, low-traffic, or development use.
- **Ray Serve mode**: Runs on Ray Serve with cross-request batching (`@serve.batch`). Scales from 1 GPU to multi-GPU. Two pipeline strategies are available:
  - **Replicate** (default): Each GPU runs the complete pipeline (Whisper + Align + Diarize). 4 GPUs = 4 independent pipeline replicas, no cross-GPU data transfer.
  - **Split**: Each stage runs as a separate deployment with fractional GPU allocation. Useful when you want independent scaling per stage.

## Prerequisites

### Hardware Requirements

GPU memory requirements vary by model size:

| Whisper Model | VRAM Required (with diarization) | Suitable GPUs |
|---------------|----------------------------------|---------------|
| tiny, base | ~1GB | Any CUDA GPU with 2GB+ |
| small | ~1.5GB | GTX 1660, RTX 2060, or better |
| medium, distil-large-v3.5, large-v3-turbo | ~3GB | RTX 2070, RTX 3060, or better |
| large-v2, large-v3 | ~5GB | RTX 3060 8GB, RTX 2080, **RTX 3090**, or better |

*Note: Measured on an RTX 3090 (float16, batch 16) running transcription +
alignment + pyannote community-1 diarization. Leave headroom above these
figures for concurrent requests and larger batches. In project tests, the
Nemotron backend allocated about 360-400 MB more VRAM than pyannote on the
same ASR model and workload; add headroom if you set `DIARIZE_BACKEND=nemotron`.*

For the other accepted models, see [Model Selection](docs/configuration.md#model-selection).

**Minimum Configuration (small/medium models):**
- GPU: NVIDIA GPU with 6GB VRAM (e.g. RTX 2060) or better
- CPU: 8+ cores
- RAM: 16GB
- Storage: 50GB SSD

**Recommended (large-v3 with diarization):**
- GPU: NVIDIA RTX 3090 (24GB VRAM) or RTX 4090
- CPU: 12+ cores
- RAM: 32GB
- Storage: 100GB SSD

### Software Requirements

- **Docker** and **Docker Compose** 2.24 or later
- **NVIDIA Docker Runtime** (for GPU support)
- **Hugging Face Account** (for the default pyannote diarization models; not needed with `DIARIZE_BACKEND=nemotron`)

## Image Variants

Three prebuilt Docker images are published per release. They differ in the
PyTorch wheel and platform they ship; the application code is identical.

| Tag | PyTorch | CUDA wheels | Platform | Supported GPUs |
|-----|---------|-------------|----------|----------------|
| `:latest`, `:X.Y.Z` | 2.7.1 | cu126 | amd64 | Pascal (10xx) through Hopper. Compatible with the broadest GPU range. |
| `:blackwell`, `:X.Y.Z-blackwell` | 2.8.0 | cu128 | amd64 | Blackwell (RTX 50xx). Drops Pascal/Maxwell support per the PyTorch 2.8 cuDNN/CUDA 12.8 build. |
| `:spark`, `:X.Y.Z-spark` | 2.12.0 | cu130 | arm64 | NVIDIA DGX Spark (GB10, sm_121). CTranslate2 compiled from source. |

If you have an RTX 50xx, use the `-blackwell` tag. On a DGX Spark, use the
`-spark` tag. Everyone else: use `:latest`.

**Tested hardware disclaimer.** I develop and test on RTX 3090 (Ampere)
hardware only. The default `:latest` images are validated end to end on that
hardware before release. The `-blackwell` and `-spark` variants are built
from the same source in CI but I cannot run them; they rely on community
validation. The Spark recipe was contributed and hardware-tested by the
community (PR #23). Please report regressions on these variants in the
issues.

To build a custom variant locally, override the build args:

```bash
docker build \
  --build-arg TORCH_VERSION=2.7.1 \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 \
  -t whisperx-asr-service:custom .
```

## Quick Start (Prebuilt Image)

Get up and running in 3 steps using the prebuilt Docker image:

### 1. Get Hugging Face Token and Model Access (default pyannote backend)

Speaker diarization with the default pyannote backend requires a Hugging Face token and model access. The optional Nemotron backend (`DIARIZE_BACKEND=nemotron`, see [Choosing a Diarization Backend](#choosing-a-diarization-backend)) needs no token and no model agreements.

> **Using Nemotron instead?** You can skip steps 1a to 1c. An existing `HF_TOKEN` can stay in `.env`; the Nemotron backend does not use it because no token is needed. Nemotron detects up to 8 speakers automatically and **does not return speaker embeddings**: `return_speaker_embeddings=true` returns HTTP 200 without the `speaker_embeddings` field. See [Choosing a Diarization Backend](#choosing-a-diarization-backend).

**a) Create Hugging Face Account:**
- Visit: [https://huggingface.co/join](https://huggingface.co/join) and sign up

**b) Accept Model User Agreements (ALL REQUIRED):**

You need to accept agreements for all three models:
1. [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) - Click "Agree and access repository"
2. [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) - Click "Agree and access repository"
3. [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) - Click "Agree and access repository"

**c) Generate Access Token:**
- Visit: [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- Click "New token", name it (e.g., "whisperx-diarization")
- Select "Read" permission and generate
- Copy the token (starts with `hf_...`)

⚠️ **Important:** Without accepting all model agreements, you'll get "403 Access Denied" errors.

### 2. Create Configuration File

Create a `.env` file with your Hugging Face token:

```bash
# Create .env file
cat > .env << 'EOF'
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
DEVICE=cuda
COMPUTE_TYPE=float16
BATCH_SIZE=16
PRELOAD_MODEL=large-v3
MAX_FILE_SIZE_MB=1000
# Optional: use Nemotron diarization (no token needed, no speaker embeddings)
# DIARIZE_BACKEND=nemotron
# Serve mode: simple (default) or ray (Ray Serve with batching)
SERVE_MODE=simple
EOF
```

Replace `hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx` with your actual token.

### 3. Run with Docker Compose (Recommended)

Download the docker-compose.yml file and start the service:

```bash
# Download docker-compose.yml
curl -O https://raw.githubusercontent.com/murtaza-nasir/whisperx-asr-service/main/docker-compose.yml

# RTX 50xx (Blackwell) only: switch to the blackwell image
# sed -i 's|whisperx-asr-service:latest|whisperx-asr-service:blackwell|' docker-compose.yml

# Start the service (pulls prebuilt image automatically)
docker compose up -d

# Check logs
docker compose logs -f
```

The bundled `docker-compose.yml` uses `:latest` (PyTorch 2.7.1 / cu126),
which works on every NVIDIA card from Pascal through Hopper. RTX 50xx
users should swap to `:blackwell` (PyTorch 2.8.0 / cu128). See
[Image Variants](#image-variants) for the full matrix.

**Or run with Docker command:**

```bash
# Pick the right tag for your GPU:
# 10xx-40xx, A/H-series
IMAGE=learnedmachine/whisperx-asr-service:latest
# RTX 50xx only
# IMAGE=learnedmachine/whisperx-asr-service:blackwell

docker run -d \
  --name whisperx-asr-api \
  --gpus all \
  -p 9000:9000 \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE=float16 \
  -e BATCH_SIZE=16 \
  -e HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx \
  -e PRELOAD_MODEL=large-v3 \
  -v whisperx-cache:/.cache \
  --restart unless-stopped \
  "$IMAGE"
```

The service will be available at `http://localhost:9000`

### 4. Test the Service

```bash
# Health check
curl http://localhost:9000/health

# Test transcription
curl -X POST "http://localhost:9000/asr?language=en" \
  -F "audio_file=@your_audio.mp3"
```

---

## Choosing a Diarization Backend

`DIARIZE_BACKEND` selects the backend when the container starts (default `pyannote`; restart after changing it; an unknown value fails startup). Only one backend is active per service. Nemotron is fully opt-in: unless `DIARIZE_BACKEND=nemotron` is set, the service always uses the traditional pyannote backend with unchanged behaviour.

| | `pyannote` (default) | `nemotron` (`DIARIZE_BACKEND=nemotron`) |
|---|---|---|
| Model | `pyannote/speaker-diarization-community-1` | `nvidia/Nemotron-3-Diarization` (OpenMDW 1.1) |
| `HF_TOKEN` and model agreements | Required | Not required; an existing `HF_TOKEN` stays in `.env` and is not used |
| Speaker count | Automatic, or `num_speakers`/`min_speakers`/`max_speakers` | Automatic, up to 8 speakers; speaker-count hints are ignored with a warning |
| `speaker_embeddings` | 256-dimensional vectors when requested | **Not available**; `return_speaker_embeddings=true` returns HTTP 200 without the `speaker_embeddings` field |
| Tuning (`DIARIZE_CLUSTERING_THRESHOLD`, `DIARIZE_MIN_DURATION_OFF`, `DIARIZE_PARAM_OVERRIDES`) | Supported | Not applicable |
| Out-of-memory retry | Retries with smaller batches | Single attempt |
| Memory (project tests, ASR model `small`) | Baseline | About 360-400 MB more PyTorch-allocated VRAM than pyannote; model download about 397 MB |
| `/health` | Reports `diarization_backend: "pyannote"` | Reports `diarization_backend: "nemotron"` |
| Typical choice | Speaker identification, existing voice profiles, known speaker count, pyannote tuning | Token-free setup, lower diarization overhead, automatic speaker count up to 8, no embeddings needed (Speakr v0.12.4+ can compute local embeddings) |

`DIARIZE_ON_ERROR`, `DIARIZE_FILL_NEAREST`, `RESEGMENT_BY_SPEAKER`, output formats, `X-Diarization-Status` and the rest of the response shape apply to both backends.

**Practical cases:**

- **No Hugging Face account or token:** use `DIARIZE_BACKEND=nemotron`. No model agreements are needed, and `HF_TOKEN` can remain set in `.env` because Nemotron does not use it.
- **Speaker-labelled transcripts only (no embeddings):** in project tests with ASR model `small`, Nemotron had 2.2x to 5.3x lower diarization overhead and 10% to 32% lower direct `/asr` request time with `diarize=true` than pyannote, with lower diarization error on 10 of 11 labelled clips and exact speaker counts on 11 of 11 (including 3 to 6 speakers and two real meetings). These measurements are from one GPU host and are indicative; both backends still have high error on overlapping speech, and pyannote had lower DER on one of the two meetings (30.0% vs 31.0%). Through Speakr, `/jobs` polling every 15 s, summary generation and local embedding extraction can mask these direct ASR savings; see [Using Nemotron with Speakr](#using-nemotron-with-speakr).
- **Speaker embeddings in the ASR response, existing WhisperX voice profiles or matching speakers across requests:** keep `pyannote` (the default). Nemotron does not produce embeddings, so any client that depends on `speaker_embeddings` must use pyannote. Speakr v0.12.4 and later can compute local speaker embeddings on the Speakr server (CAM++, CPU) when the service returns none; see [Using Nemotron with Speakr](#using-nemotron-with-speakr).
- **Known speaker count or clustering tuning:** keep `pyannote`; Nemotron ignores `num_speakers`/`min_speakers`/`max_speakers` (accepted with HTTP 200, with a one-time warning) and the pyannote tuning variables have no effect.
- **Tight GPU memory:** pyannote used about 360-400 MB less PyTorch-allocated VRAM in project tests. Check headroom before using Nemotron on a tight GPU. The Nemotron model also downloads about 397 MB on first use.

**Enable Nemotron:** add this to `.env` and restart the container. Leave `HF_TOKEN` in place if it is already set; it is not used by Nemotron.

```ini
DIARIZE_BACKEND=nemotron
```

Or with `docker run`:

```bash
docker run -d \
  --name whisperx-asr-api \
  --gpus all \
  -p 9000:9000 \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE=float16 \
  -e BATCH_SIZE=16 \
  -e DIARIZE_BACKEND=nemotron \
  -e PRELOAD_MODEL=large-v3 \
  -v whisperx-cache:/.cache \
  --restart unless-stopped \
  learnedmachine/whisperx-asr-service:latest
```

Check the active backend and run a diarized request:

```bash
curl -s http://localhost:9000/health | jq -c '{status, diarization_backend}'
# {"status":"healthy","diarization_backend":"nemotron"}

curl -X POST "http://localhost:9000/asr?model=small&diarize=true&output_format=json" \
  -F "audio_file=@meeting.mp3"
```

Nemotron chooses the number of speakers automatically, up to 8. Passing `num_speakers`, `min_speakers` or `max_speakers` returns HTTP 200 but the hints are ignored and a warning is logged once per process. Requesting `return_speaker_embeddings=true` also returns HTTP 200, with `"diarization": {"status": "ok"}` and no `speaker_embeddings` field, and logs a notice once per process. Segment and word shapes, speaker labels, SRT/VTT prefixes and `X-Diarization-Status` are unchanged.

For details and examples, see [docs/configuration.md](docs/configuration.md#diarization-backend) and [docs/api-documentation.md](docs/api-documentation.md#diarization-backends).

---

## Build from Source (Advanced)

For development or if you want to build from source:

### 1. Clone Repository

```bash
git clone https://github.com/murtaza-nasir/whisperx-asr-service.git
cd whisperx-asr-service
```

### 2. Set Up Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env (add a Hugging Face token for the default pyannote backend;
# Nemotron needs no token)
nano .env
```

All variables in `.env` are loaded into the container. The entries under
`environment:` in the Compose file take precedence and supply the defaults.
Without a `.env` file, only the defaults apply. With `--env-file`, the variables
of `.env` are still loaded as well.

### 3. Build and Run

**Using docker-compose.dev.yml (with live code mounting):**

```bash
# Build and start
docker compose -f docker-compose.dev.yml up -d --build

# Check logs
docker compose -f docker-compose.dev.yml logs -f
```

**Or build manually:**

```bash
# Build image
docker build -t whisperx-asr-service .

# Run container
docker run -d \
  --name whisperx-asr-api \
  --gpus all \
  -p 9000:9000 \
  --env-file .env \
  -v whisperx-cache:/.cache \
  whisperx-asr-service
```

**Note:** The `docker-compose.dev.yml` file mounts `./app` directory for live code changes without rebuilding.

---

## API Documentation

See [docs/api-documentation.md](docs/api-documentation.md) for the full API reference.

## Integration with Speakr

To use this service with [Speakr](https://github.com/murtaza-nasir/speakr) instead of the default ASR endpoint:

### If Running on the Same Machine

Update Speakr's `.env` file:

```bash
# Enable ASR endpoint
USE_ASR_ENDPOINT=true

# Point to WhisperX service
ASR_BASE_URL=http://whisperx-asr-api:9000
```

If Speakr and WhisperX are in the same Docker Compose stack, use the container name. Otherwise, use `http://localhost:9000`.

### If Running on a Different GPU Machine

1. **On GPU Machine:** Deploy this service

```bash
# Make service accessible from network
# Edit docker compose.yml ports:
ports:
  - "0.0.0.0:9000:9000"  # Expose to network
```

2. **On Speakr Machine:** Update configuration

```bash
# In Speakr's .env file
USE_ASR_ENDPOINT=true
ASR_BASE_URL=http://<GPU_MACHINE_IP>:9000
```

**Note:** Replace `<GPU_MACHINE_IP>` with your GPU server's IP address. Use firewall rules to restrict access to trusted machines only.

### Using Nemotron with Speakr

The Speakr configuration above is the same for both diarization backends. To use Nemotron, change the WhisperX service and, for voice profiles, enable local speaker embeddings in Speakr v0.12.4 or later.

On the WhisperX service, add this to `.env` and restart the container:

```bash
DIARIZE_BACKEND=nemotron
# HF_TOKEN can stay in .env; Nemotron does not use it
```

Or add `-e DIARIZE_BACKEND=nemotron` to the `docker run` command. Verify the active backend:

```bash
curl -s http://localhost:9000/health | jq -c '{status, diarization_backend}'
# {"status":"healthy","diarization_backend":"nemotron"}
```

Speakr's `.env` for Nemotron:

```bash
USE_ASR_ENDPOINT=true
ASR_BASE_URL=http://whisperx-asr-api:9000
# Nemotron returns no embeddings regardless of this setting
ASR_RETURN_SPEAKER_EMBEDDINGS=false
# Optional, Speakr v0.12.4+: compute speaker embeddings on the Speakr server
# LOCAL_SPEAKER_EMBEDDINGS=true
```

With the default pyannote backend, Speakr uses `ASR_RETURN_SPEAKER_EMBEDDINGS=true` to receive WhisperX's 256-dimensional embeddings.

`ASR_RETURN_SPEAKER_EMBEDDINGS` is a Speakr setting, not a WhisperX variable. Nemotron ignores it either way: whether Speakr requests embeddings (`true`) or not (`false`), the response has no `speaker_embeddings` field. Setting it to `false` (or leaving it unset) avoids Speakr's startup voice-embedding canary warning (`Voice embedding check could not run: expected exactly one speaker in the canary, got 0`, where `0` is the number of returned embeddings) and removes `SPEAKER_EMBEDDINGS` from Speakr's advertised capabilities. With `true`, transcription, speaker labels and local embeddings still work.

What to expect with Speakr and Nemotron:

- Speakr's startup voice-embedding check sends `diarize=true`, `return_speaker_embeddings=true`, `min_speakers=1` and `max_speakers=1`. With Nemotron this request returns HTTP 200 with `"diarization": {"status": "ok"}` and no `speaker_embeddings` field. Transcripts and speaker labels still work.
- Nemotron detects up to 8 speakers automatically. The `min_speakers`/`max_speakers` hints from Speakr are accepted but ignored, with a warning logged once per process.
- **Voice profiles with Speakr v0.12.4 and later:** Speakr can compute local speaker embeddings on the Speakr server with the included CAM++ model on the CPU when the transcription service returns no embeddings. Enable `local_speaker_embeddings` in **Admin -> System settings** or set `LOCAL_SPEAKER_EMBEDDINGS=true` in Speakr's `.env`. The option is off by default and applies to all users. A speaker needs at least 15 seconds of solo (non-overlapping) speech in the recording to get a local embedding (`VOICE_PROFILE_MIN_SPEECH_SECONDS`, 15 s by default); shorter speakers get no embedding for that recording. Local embeddings use their own voice space, so profiles built with WhisperX embeddings do not match them, and Speakr's documentation reports weaker cross-recording recognition than WhisperX embeddings (17 of 20 known speakers suggested vs 20 of 20 in its test). Voice embeddings are biometric data; review Speakr's privacy notes before enabling. For existing WhisperX voice profiles or stronger recognition, keep the default pyannote backend with `HF_TOKEN`.
- End-to-end Speakr wait times were comparable between backends in live tests: `/jobs` polling every 15 s, summary generation and the CPU cost of local embeddings (about 0.4-1.4 s vs 0.01-0.03 s to store pyannote's native embeddings in the tested clips) can hide the direct ASR savings.
- Nemotron used about 360-400 MB more PyTorch-allocated VRAM than pyannote in project tests; check GPU headroom before switching.

See [Choosing a Diarization Backend](#choosing-a-diarization-backend) for the full comparison.

## Configuration

See [docs/configuration.md](docs/configuration.md) for the full configuration reference.

## Running the Service

```bash
# Start in simple mode (default)
docker compose up -d

# Or start in Ray Serve mode
# Set SERVE_MODE=ray in your .env file, then:
docker compose up -d

# View logs
docker compose logs -f
```

**Note:** When using Ray Serve mode, Docker Compose is configured with `shm_size: 8g` for Ray's shared memory object store. The Ray Dashboard is off by default and, when enabled, published on `127.0.0.1:8265` only (see [Ray Dashboard Access](docs/configuration.md#ray-dashboard-access)).

## Monitoring and Logs

### View Logs

```bash
# Real-time logs
docker compose logs -f

# Last 100 lines
docker compose logs --tail=100

# Specific container logs
docker logs whisperx-asr-api
```

### Health Check

```bash
# Check service health
curl http://localhost:9000/health

# Response (shortened):
{
  "status": "healthy",
  "device": "cuda",
  "loaded_models": ["large-v3"],
  "serve_mode": "ray",
  "reasons": [],
  "stages": {"whisper": {"ok": true, "busy": false}, "align": {"ok": true}, "diarize": {"ok": true}},
  "resources": {"/dev/shm": {"free_pct": 99.9}, "/tmp/whisperx-jobs": {"free_mb": 51200.0}},
  "admission": {"inflight_requests": 0, "queued_requests": 0, "saturated": false}
}
```

The status code is 503 (`"status": "degraded"`) when shared memory or disk is low or a stage does not answer; `reasons` lists why. See [Health and Restarts](docs/configuration.md#health-and-restarts) for the thresholds and the watchdog that restarts an unhealthy container.

### Prometheus Metrics

`GET /metrics` returns OpenMetrics text format suitable for a Prometheus
scrape config:

```bash
curl http://localhost:9000/metrics
# # HELP whisperx_requests_total Total HTTP requests by endpoint and status
# # TYPE whisperx_requests_total counter
# whisperx_requests_total{endpoint="/asr",status="ok"} 12.0
# whisperx_request_duration_seconds_bucket{endpoint="/asr",le="60.0"} 11.0
# ...
```

| Metric | Type | Notes |
|--------|------|-------|
| `whisperx_requests_total{endpoint,status}` | Counter | `status` is `ok`, `http_<code>`, or `error` |
| `whisperx_request_duration_seconds{endpoint}` | Histogram | End-to-end handler time |
| `whisperx_active_transcriptions` | Gauge | In-flight `/asr` requests |
| `whisperx_loaded_models` | Gauge | Whisper models currently in cache |
| `whisperx_model_evictions_total{model}` | Counter | Models unloaded by the idle-eviction sweep |
| `whisperx_audio_duration_seconds` | Histogram | Submitted audio duration |
| `whisperx_audio_size_megabytes` | Histogram | Submitted file size |
| `whisperx_vram_allocated_bytes` | Gauge | CUDA `memory_allocated()` (0 on CPU) |
| `whisperx_service_info` | Info | Static labels: version, device, compute_type, serve_mode |

**Ray Serve caveat:** `/metrics` is served by the ingress process. Whisper
models load inside replica processes, so `whisperx_loaded_models`,
`whisperx_vram_allocated_bytes`, and `whisperx_model_evictions_total` will
read 0 (or be missing) in Ray Serve mode. These counters and gauges are
per-process; without `prometheus_client` multi-process mode the ingress'
registry never sees the replica's events. HTTP-level metrics (request
counts, durations, audio sizes) are accurate in both modes because they
are recorded inside the ingress handler. Use the Ray Dashboard (`http://localhost:8265`
on the Docker host) for per-replica state, and tail `serve/replica_*` log files for
eviction events. Multi-process metrics support is a planned follow-up.

In simple mode (`SERVE_MODE=simple`) all metrics including the eviction
counter and loaded-model gauge work as expected, since the model cache
and the `/metrics` handler share a process. Each Whisper model load
pre-registers a `whisperx_model_evictions_total{model="<name>"} 0` row
so dashboards can graph the metric from the first load onward, not only
after the first eviction.

The legacy JSON shape (queue/loaded model state) is still available at
`GET /queue-metrics` for callers that depended on it.

### Performance Monitoring

Monitor GPU usage:

```bash
# NVIDIA GPU stats
nvidia-smi -l 1

# Docker container stats
docker stats whisperx-asr-api

# Ray Dashboard (Ray mode only, localhost on the Docker host)
# Open http://localhost:8265 in a browser on the Docker host,
# or through an SSH tunnel: ssh -L 8265:localhost:8265 user@docker-host
```

## Offline Use

This service can run completely offline after an initial setup with internet access. This is useful for air-gapped environments or when you want to avoid network latency.

### Initial Setup (requires internet)

1. Start the container with internet access
2. Run at least one transcription request with diarization enabled to cache all models for the configured `DIARIZE_BACKEND`:
   ```bash
   curl -X POST "http://localhost:9000/asr?diarize=true" \
     -F "audio_file=@test.mp3"
   ```
3. This downloads and caches:
   - Whisper model (e.g., large-v3)
   - Alignment model (wav2vec2)
   - Speaker diarization models for the active backend: Pyannote models with the default backend, or the Nemotron model (about 397 MB) with `DIARIZE_BACKEND=nemotron`

### Enable Offline Mode

Set `HF_HUB_OFFLINE=1` in your `.env` file (see `.env.example`):

```ini
HF_HUB_OFFLINE=1
```

It can also be set under `environment:` in `docker-compose.yml`, which takes precedence.

Then restart the container:
```bash
docker compose down && docker compose up -d
```

The service will now operate without any network requests to Hugging Face.

### Air-Gapped Transfer (no internet on the target machine)

If the machine that runs the service has no internet at all, populate the cache on an internet-connected machine and move it across as data. Do not rely on `docker commit`: the cache lives in a named Docker volume (`whisperx-cache:/.cache`), and `docker commit` captures only the container filesystem, not volume contents, so a committed-and-exported image arrives with an empty cache and fails to find the models at startup (the Swagger UI will also fail to load).

1. On the online machine, run one transcription with diarization (see above) so every model is cached.
2. Export the cache volume to a tarball:
   ```bash
   docker run --rm -v whisperx-cache:/cache -v "$PWD":/out alpine \
     tar czf /out/whisperx-cache.tgz -C /cache .
   ```
3. Transfer `whisperx-cache.tgz` and the image (`docker save IMAGE | gzip > image.tgz`) to the target machine.
4. On the target machine, load the image, extract the cache, and bind-mount it instead of a named volume:
   ```bash
   mkdir -p /srv/whisperx-cache
   tar xzf whisperx-cache.tgz -C /srv/whisperx-cache
   docker run -d --gpus all -p 9000:9000 \
     -e HF_HUB_OFFLINE=1 \
     -v /srv/whisperx-cache:/.cache \
     learnedmachine/whisperx-asr-service:latest
   ```
   On RTX 50xx / Blackwell cards use the `:0.3.2-blackwell` image and keep `COMPUTE_TYPE=float16` (the CTranslate2 INT8 path is not supported on Blackwell).

### What Gets Cached

| Component | Cache Location | Notes |
|-----------|---------------|-------|
| Whisper models | `/.cache/models--Systran--faster-whisper-*` | Downloaded on first use |
| Alignment model | `/.cache/wav2vec2_*.pth` | Downloaded on first alignment |
| Pyannote models | `/.cache/hub/models--pyannote--*` | Downloaded on first pyannote diarization |
| Nemotron model | `/.cache/hub/models--nvidia--Nemotron-3-Diarization` | Downloaded on first nemotron diarization |
| NLTK tokenizers | `/.cache/nltk_data/` | Pre-downloaded in Docker image |

### Troubleshooting Offline Mode

If you see errors like `Failed to resolve 'huggingface.co'`:
1. Ensure you ran a full transcription with diarization while online
2. Verify `HF_HUB_OFFLINE=1` is set in `.env` (or directly in the container environment in `docker-compose.yml`) and passed to the container
3. Check the cache volume contains the models: `docker exec whisperx-asr-api ls -la /.cache/` (faster-whisper models) and `docker exec whisperx-asr-api ls -la /.cache/hub/` (pyannote or `nvidia--Nemotron-3-Diarization` and other Hugging Face models)

## Troubleshooting

### GPU Not Detected

**Symptom:** Service runs on CPU despite having GPU

**Solution:**
```bash
# Verify NVIDIA Docker runtime
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi

# If fails, install nvidia-container-toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### Out of Memory Errors

**Symptom:** `CUDA out of memory` errors or VRAM exhaustion with large files

**Solutions:**
1. **Reduce file size limit** in `.env`: `MAX_FILE_SIZE_MB=500` (default is 1000MB)
2. **Use smaller model**: `small` or `medium` instead of `large-v3`
3. **Reduce batch size** in `.env`: `BATCH_SIZE=8` or `BATCH_SIZE=4`
4. **Use int8 precision**: `COMPUTE_TYPE=int8` (lower quality but less memory)
5. **Split large files**: Process audio in smaller chunks before uploading
6. **Disable diarization**: For very large files, skip speaker diarization

**Note:** The service automatically clears GPU cache between operations to minimize VRAM buildup, but very large files (>500MB) can still cause issues.

### Speaker Diarization Not Working

**Symptom:** No speaker labels in output

**Solutions:**
1. Verify HF_TOKEN is set correctly (required for the default pyannote backend; `DIARIZE_BACKEND=nemotron` needs no token and does not use `HF_TOKEN`)
2. Accept model user agreements on Hugging Face (pyannote only)
3. Check logs for diarization errors: `docker compose logs`
4. Ensure `diarize=true` in request
5. Check the active backend with `curl -s http://localhost:9000/health | jq .diarization_backend`. If it is `nemotron`, remember that it detects up to 8 speakers automatically; `num_speakers`, `min_speakers` and `max_speakers` are ignored with a warning in the log
6. If `speaker_embeddings` is missing, check `/health`: the `nemotron` backend does not produce speaker embeddings. `return_speaker_embeddings=true` still returns HTTP 200, omits the `speaker_embeddings` field and logs a notice. Keep the default `pyannote` backend if your application needs embeddings
7. If the first Nemotron request fails while downloading, check that the container can reach Hugging Face or pre-populate the cache with `nvidia--Nemotron-3-Diarization`; the weights are about 397 MB

### Slow Processing

**Symptom:** Transcription takes too long

**Solutions:**
1. Use GPU instead of CPU (`DEVICE=cuda`)
2. Use smaller model for faster processing
3. Increase `BATCH_SIZE` (if you have VRAM)
4. Disable diarization if not needed: `diarize=false`

### PyTorch 2.6 Weights Loading Error

**Symptom:** Error message containing `Weights only load failed` or `GLOBAL omegaconf.listconfig.ListConfig was not an allowed global`

This occurs due to a security change in PyTorch 2.6 where `weights_only=True` became the default for `torch.load()`.

**Solution:**

Add this environment variable to your `docker-compose.yml`:

```yaml
environment:
  - TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true
```

**Important:** Setting this in `.env` file alone may not work - it must be set directly in `docker-compose.yml` under the `environment` section.

See [WhisperX Issue #1304](https://github.com/m-bain/whisperX/issues/1304) for more details.

### API Returns 503 Errors

A 503 with a `Retry-After` header and `"error": "busy"` means the admission queue is full ([Admission Control](docs/configuration.md#admission-control)); retry after the given number of seconds. A 503 with `"error": "unavailable"` means the Ray object store, the disk or a stage replica failed for that request; the request can be retried, and `GET /health` shows whether the service is degraded. A container that stays degraded is restarted (see [Health and Restarts](docs/configuration.md#health-and-restarts)).

### API Returns 500 Errors

**Check logs:**
```bash
docker compose logs whisperx-asr
```

Common causes:
- Invalid audio format (use ffmpeg to convert)
- Model not loaded (check VRAM, logs)
- Incorrect parameters (check API docs)

## Supported Audio Formats

The service supports formats that WhisperX can process (via FFmpeg):

- **Audio:** MP3, WAV, M4A, FLAC, AAC, OGG, WMA
- **Video:** MP4, AVI, MOV, MKV, WebM (audio track extracted)
- **Other:** AMR, 3GP, 3GPP

**Note:** Large files (>1GB) may cause out-of-memory errors as files are loaded entirely into memory.

## Security Notes

### API Key

By default, requests are accepted without a key. To require a key, create one and add it to `.env`:

```bash
echo "API_KEY=$(openssl rand -hex 32)" >> .env
docker compose up -d
```

The key is sent in one of two headers, `Authorization: Bearer <key>` or `X-API-Key: <key>`:

```bash
curl -X POST "http://localhost:9000/asr?language=en" \
  -H "Authorization: Bearer your-key" \
  -F "audio_file=@meeting.mp3"
```

In an OpenAI client, enter the key as the API key of the client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9000/v1", api_key="your-key")
```

- The key is required for every endpoint except `/`, `/health` and the documentation at `/docs`, `/redoc` and `/openapi.json`. In `/docs`, enter the key with the Authorize button.
- The field `capabilities.api_key_required` in the `/health` response is `true` when a key is required.
- Requests without a valid key are refused with 401 before the upload is read. They are written to the log with the client address.
- Several keys can be configured, separated by commas (`API_KEY=key-one,key-two`), for example one key per client. To replace a key, add the new key, change the clients, then remove the old key. Run `docker compose up -d` after each change to `.env`.
- For Prometheus, add `authorization: {credentials: your-key}` to the scrape configuration of `/metrics`.
- Over HTTP, the key is sent in clear text. Outside a trusted network, put the service behind a reverse proxy with HTTPS.

### Reverse proxy with HTTPS

Outside a trusted network, put the service behind a reverse proxy with HTTPS on the same host, and publish port 9000 on the loopback interface only. In the Compose file, change the port entry to:

```yaml
    ports:
      - "127.0.0.1:9000:9000"
```

For the examples below:

- Set `API_KEY`. The `Authorization` and `X-API-Key` headers must be forwarded unchanged and kept out of the proxy logs.
- Replace `asr.lan` and the certificate paths with your own. With a public DNS name, the `tls` line of the Caddy example can be removed, and a certificate is obtained automatically.
- If you change `MAX_FILE_SIZE_MB`, change the body limit of the proxy to match. The proxy defaults, such as 1 MB and 60 seconds in nginx, are too low for uploads and long transcriptions.
- Set the [admission limits](docs/configuration.md#admission-control), which are off by default. They apply to the service as a whole and not to each client.

`X-Forwarded-For` is not used by the service. The client address is therefore found in the proxy log only.

#### Caddy

```caddyfile
asr.lan {
	tls /etc/caddy/tls/asr.lan.crt /etc/caddy/tls/asr.lan.key

	request_body {
		max_size 1000MiB
	}

	# Optional CORS for one browser origin. Uncomment this block and
	# replace the origin with your own. An API key is not required for
	# the preflight requests.
	# @cors_preflight {
	# 	method OPTIONS
	# 	header Origin https://app.example.com
	# }
	# handle @cors_preflight {
	# 	header Access-Control-Allow-Origin "https://app.example.com"
	# 	header Access-Control-Allow-Methods "GET, POST, OPTIONS"
	# 	header Access-Control-Allow-Headers "Authorization, X-API-Key, Content-Type"
	# 	header Access-Control-Max-Age "86400"
	# 	header Vary "Origin"
	# 	respond "" 204
	# }
	# @cors_origin {
	# 	header Origin https://app.example.com
	# }
	# header @cors_origin Access-Control-Allow-Origin "https://app.example.com"
	# header @cors_origin Vary "Origin"

	reverse_proxy 127.0.0.1:9000 {
		header_up X-Real-IP {http.request.remote.host}

		transport http {
			dial_timeout 10s
			response_header_timeout 3600s
			read_timeout 3600s
			write_timeout 3600s
		}
	}

	log {
		output file /var/log/caddy/asr-access.log
		# X-API-Key is not redacted by default.
		format filter {
			wrap json
			fields {
				request>headers>X-Api-Key delete
			}
		}
	}
}
```

#### nginx

```nginx
# nginx.conf
events {}

http {
    # Optional rate limit per client IP. Uncomment this line and the
    # limit_req lines below, and adjust the rate and burst values.
    # limit_req_zone $binary_remote_addr zone=asr:10m rate=10r/m;

    # Optional CORS for one browser origin. Uncomment this map and the
    # CORS block below, and replace the origin with your own.
    # map $http_origin $cors_allow_origin {
    #     default "";
    #     "https://app.example.com" "https://app.example.com";
    # }

    server {
        listen 443 ssl;
        server_name asr.lan;

        ssl_certificate /etc/nginx/tls/asr.lan.crt;
        ssl_certificate_key /etc/nginx/tls/asr.lan.key;

        # Match MAX_FILE_SIZE_MB (1000 MB by default).
        client_max_body_size 1000m;

        access_log /var/log/nginx/asr-access.log;

        location / {
            # Optional rate limit; see limit_req_zone above.
            # limit_req zone=asr burst=5 nodelay;
            # limit_req_status 429;

            # Optional CORS. An API key is not required for the preflight
            # requests.
            # if ($request_method = 'OPTIONS') {
            #     add_header 'Access-Control-Allow-Origin' $cors_allow_origin always;
            #     add_header 'Access-Control-Allow-Methods' 'GET, POST, OPTIONS' always;
            #     add_header 'Access-Control-Allow-Headers' 'Authorization, X-API-Key, Content-Type' always;
            #     add_header 'Access-Control-Max-Age' '86400' always;
            #     add_header 'Content-Length' '0' always;
            #     return 204;
            # }
            # add_header 'Access-Control-Allow-Origin' $cors_allow_origin always;
            # add_header 'Vary' 'Origin' always;

            # Without buffering, a request with an invalid key is refused
            # before the whole upload is received.
            proxy_request_buffering off;
            proxy_http_version 1.1;

            proxy_pass http://127.0.0.1:9000;
            proxy_set_header Host $host;
            proxy_set_header Authorization $http_authorization;
            proxy_set_header X-API-Key $http_x_api_key;
            proxy_set_header X-Forwarded-For $remote_addr;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-Proto $scheme;

            proxy_connect_timeout 10s;
            proxy_send_timeout 3600s;
            proxy_read_timeout 3600s;
        }
    }
}
```

An optional rate limit can be set with the `limit_req` lines of the nginx example. In Caddy, a third-party module is required for rate limits.

The commented CORS blocks are needed only when the API is called from a web page on another origin. No CORS headers are sent by the service. Replace `https://app.example.com` with your origin, and do not use `*`.

With `API_KEY` set, `/`, `/health`, `/docs`, `/redoc` and `/openapi.json` are still available without a key. If they should not be public, block these paths at the proxy.

Restrict access to the published ports with firewall rules, and store `HF_TOKEN` in the `.env` file.

The transcript of an asynchronous job can be read with its job id, and with a valid API key when `API_KEY` is set. Job ids are 128 random bits. All of them would be visible in the listing at `GET /jobs`, which is therefore off unless `JOBS_LIST_ENABLED` is set. The job counts in `/health` do not include ids. Set `ASYNC_JOBS_ENABLED=false` to turn the job API off.

## Maintenance

### Updating WhisperX

If you run the prebuilt image, pull the new tag:

```bash
docker compose pull
docker compose up -d
```

If you build from source, the default build now installs PyTorch 2.7.1
from the cu126 wheel index (Pascal-Hopper). To target a different combo:

```bash
git pull
docker compose build --no-cache \
  --build-arg TORCH_VERSION=2.8.0 \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
docker compose up -d
```

Build args also work via Compose's `build.args` if you check that into
your overlay file.

### Clearing Cache

```bash
# Remove model cache
docker compose down -v
docker volume rm whisperx-asr-service_whisperx-cache

# Rebuild
docker compose up -d
```

### Backup

Backup the cache volume to preserve downloaded models:

```bash
docker run --rm -v whisperx-asr-service_whisperx-cache:/cache \
  -v $(pwd):/backup ubuntu tar czf /backup/whisperx-cache-backup.tar.gz /cache
```

## Stress Testing

A stress test script is included to measure throughput and latency under concurrent load:

```bash
# Default: 4 concurrent workers, all files in testfiles/
python tests/stress_test.py

# 8 concurrent workers, 3 rounds
python tests/stress_test.py --workers 8 --rounds 3

# Test OpenAI-compat endpoint
python tests/stress_test.py --endpoint openai

# Without diarization
python tests/stress_test.py --no-diarize

# Custom audio directory (default: testfiles/)
python tests/stress_test.py --files-dir /path/to/audio
```

Place `.mp3` files in the `testfiles/` directory (gitignored), or give another directory with `--files-dir`. The report shows per-request latency, throughput in requests/minute, and the speedup from concurrent execution. See `tests/README.md` for full details.

## License

This project is MIT licensed. See [LICENSE](LICENSE) for details.

WhisperX is licensed under BSD-4-Clause. See [WhisperX repository](https://github.com/m-bain/whisperX) for details.

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Support

For issues and questions:

- **GitHub Issues:** [Create an issue](https://github.com/murtaza-nasir/whisperx-asr-service/issues)
- **WhisperX Issues:** [WhisperX repository](https://github.com/m-bain/whisperX/issues)

## Credits

- **WhisperX:** [m-bain/whisperX](https://github.com/m-bain/whisperX)
- **WhisperX Pyannote.audio 4 Support:** [sealambda/whisperX@feat/pyannote-audio-4](https://github.com/sealambda/whisperX/tree/feat/pyannote-audio-4) - This service uses sealambda's fork for pyannote.audio 4.0 compatibility
- **OpenAI Whisper:** [openai/whisper](https://github.com/openai/whisper)
- **Pyannote.audio:** [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio)
- **Docker WhisperX:** [jim60105/docker-whisperX](https://github.com/jim60105/docker-whisperX)

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the history of changes by version.

