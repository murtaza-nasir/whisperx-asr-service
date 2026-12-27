# Configuration

### Environment Variables

Edit `.env` to customize:

```bash
# GPU or CPU processing
# cuda for GPU, cpu for CPU-only
DEVICE=cuda

# Computation precision
# float16 (GPU), float32 (CPU), int8 (faster, lower quality)
COMPUTE_TYPE=float16

# Alignment stage device (defaults to DEVICE). cpu keeps the Wav2Vec2
# alignment model off the GPU to reduce VRAM on small cards, at the cost
# of slower word timestamps.
# ALIGN_DEVICE=cpu

# Batch size (higher = faster but more memory). Default is device-aware:
# 16 on cuda, 2 on cpu. Long audio on CPU benefits from BATCH_SIZE=1.
# 16 for 8GB VRAM, 32+ for high-end GPUs, 1-2 on CPU
BATCH_SIZE=16

# Hugging Face token for diarization
HF_TOKEN=hf_xxx...

# Model preloading (optional, reduces first-request latency). Leave empty
# to load models on first use; requests that name no model then use
# DEFAULT_MODEL, or large-v3. See "Model Defaults and Preloading" below.
PRELOAD_MODEL=large-v3
# Model for requests that name none (default: PRELOAD_MODEL, else large-v3)
# DEFAULT_MODEL=large-v3
# Optional limits: models clients may request, and models kept in memory
# ALLOWED_MODELS=large-v3,turbo,distil-large-v3.5
# MAX_LOADED_MODELS=2

# Maximum file size in MB (prevents out-of-memory errors)
# Default 1GB, adjust lower for GPUs with <16GB VRAM
MAX_FILE_SIZE_MB=1000

# Long files and overload (all 0 = off). See "Long Files, Overload and
# Self-Healing" below.
# MAX_AUDIO_SECONDS=0
# MAX_INFLIGHT_AUDIO_SECONDS=0
# MAX_QUEUED_AUDIO_SECONDS=0
# MAX_QUEUED_REQUESTS=0
# QUEUE_WAIT_TIMEOUT_SECONDS=0

# Asynchronous jobs (POST /jobs). See "Asynchronous Jobs" in
# api-documentation.md.
# ASYNC_JOBS_ENABLED=true
# MAX_ASYNC_JOBS=16
# JOB_RESULT_TTL_SECONDS=86400

# Idle model eviction (default disabled). When > 0, Whisper models that have
# not served a request in this many seconds are unloaded from memory by a
# background sweep. The next request that needs the model will reload it.
# 0 disables eviction; e.g. 3600 = 1 hour
MODEL_KEEP_ALIVE_SECONDS=0
# Sweep frequency (floor of 30 seconds)
MODEL_EVICTION_INTERVAL_SECONDS=60

# GPU cache cleanup after each transcription (default true). With false, a
# short request takes about 130 ms less, and idle VRAM use is a few hundred MB
# higher. See "Lower Latency for Short Requests" below.
# CLEAR_GPU_AFTER_TRANSCRIBE=true

# Diarization hyperparameter tuning (optional, unset = model defaults).
# See "Tuning Diarization Hyperparameters" in api-documentation.md.
# default 0.6; lower = split merged voices
# DIARIZE_CLUSTERING_THRESHOLD=0.5
# default 0.0; raise = reduce over-segmentation
# DIARIZE_MIN_DURATION_OFF=0.2
# DIARIZE_PARAM_OVERRIDES={"clustering": {"Fb": 1.0}}  # JSON escape hatch (Fa/Fb)
# true = tag orphan segments with nearest speaker
# DIARIZE_FILL_NEAREST=false

# Voice activity detection (optional, unset = WhisperX defaults).
# See "Reducing Text Invented in Silence and Noise" in api-documentation.md.
# default 0.5; 0.8 keeps a noisy floor away from Whisper
# VAD_ONSET=0.8
# default pyannote; silero is the alternative
# VAD_METHOD=silero
# VAD_OFFSET=0.363

# Rebuild segments at speaker-change boundaries after diarization, so rapid
# turns are not merged into one speaker's segment. Always on for the qwen3
# backend; opt-in here for the whisper backend (changes segment shape
# compared to previous releases).
# RESEGMENT_BY_SPEAKER=true

# Experimental Qwen3-ASR backend (see "Qwen3-ASR Backend" below).
# ASR_BACKEND=qwen3
# QWEN3_ASR_MODEL=Qwen/Qwen3-ASR-1.7B-hf
# QWEN3_ALIGNER_MODEL=Qwen/Qwen3-ForcedAligner-0.6B-hf
# QWEN3_CHUNK_SECONDS=90
# standing vocabulary/context biasing text
# QWEN3_DEFAULT_CONTEXT=
```

### Diarization Backend

The diarization model is selected with `DIARIZE_BACKEND`. The container must be recreated after a change. The model in use is shown as `diarization_backend` in `/health`.

| | `pyannote` (default) | `nemotron` |
|---|---|---|
| Model | `pyannote/speaker-diarization-community-1` | `nvidia/Nemotron-3-Diarization` |
| Hugging Face token | Required | Not required |
| Number of speakers | Detected, or given with `num_speakers`, `min_speakers` and `max_speakers` | Detected, at most 8; the three parameters are ignored |
| Speaker embeddings | Returned with `return_speaker_embeddings=true` | Not available; `speaker_embeddings` is not in the response |
| `DIARIZE_CLUSTERING_THRESHOLD`, `DIARIZE_MIN_DURATION_OFF`, `DIARIZE_PARAM_OVERRIDES` | Used | Not used |

### Model Defaults and Preloading

Three settings decide which Whisper model handles a request:

- `PRELOAD_MODEL` loads a model at startup, so the first request does not wait for it. Leave it empty to load models only when a request needs them, for example on a GPU shared with other services. It is skipped on the `qwen3` and `external` backends, which do not transcribe with a Whisper model.
- `DEFAULT_MODEL` is the model used when a request does not name one. If it is unset, `PRELOAD_MODEL` is used, and if that is also empty, `large-v3`. An empty `PRELOAD_MODEL` therefore disables preloading without leaving such requests without a model. An unusable value falls back to `large-v3` with a warning in the log.
- `OPENAI_WHISPER1_MODEL` sets the model behind the OpenAI alias `whisper-1` (default: the default model).

A request may name any model that `/v1/models` lists, an OpenAI-style alias (`whisper-1`, `whisper-large-v3`, ...), a Hugging Face id (`org/repo`) or a local model directory. Any other name is rejected with HTTP 400 and the list of accepted names.

Two optional limits protect the GPU on shared servers:

- `ALLOWED_MODELS` (comma-separated) restricts the models clients may request. The default model is always allowed, and `/v1/models` lists only the allowed models.
- `MAX_LOADED_MODELS` caps the number of Whisper models kept in memory. Loading another model first unloads the least recently used model that no request is using. It combines with `MODEL_KEEP_ALIVE_SECONDS`, which unloads models after a period without use.

The startup log shows the effective settings, for example `Models: default model: large-v3, preload: none`.

### Lower Latency for Short Requests

The GPU cache is cleared after each transcription (`gc.collect()` and `torch.cuda.empty_cache()`). For short clips, the cleanup takes about as long as the transcription. For uses where latency is important, such as dictation through `/v1/audio/transcriptions`, the cleanup can be turned off:

```bash
CLEAR_GPU_AFTER_TRANSCRIBE=false
```

The following times were measured with `large-v3-turbo` and `float16` on an RTX 5060 Ti (median of 5 requests, `language` set):

| Clip | Default | `CLEAR_GPU_AFTER_TRANSCRIBE=false` |
|------|---------|------------------------------------|
| 2.5 s | 320 ms | 190 ms |
| 9.2 s | 367 ms | 237 ms |

The transcripts are identical. The PyTorch cache is kept between requests, which raises idle VRAM use by a few hundred MB (about 2.7 GB instead of 2.3 GB in the test above). The cache is still cleared after alignment, after diarization and when an idle model is unloaded. For a 63-minute meeting with diarization, the output and the peak VRAM use were unchanged. The setting applies to the Whisper backend only.

### Serve Mode

Controlled by the `SERVE_MODE` environment variable in your `.env` file.

#### Simple Mode (default)

```bash
SERVE_MODE=simple
```

Runs uvicorn directly. Requests are serialized through an async GPU semaphore so the event loop stays responsive while GPU work runs in a thread pool. This is backward-compatible with previous versions.

You can tune `GPU_CONCURRENCY=1` (default) to control how many pipeline runs execute concurrently. Leave at 1 for single-GPU setups. `MAX_QUEUE_SIZE` (default 32) is the largest number of requests that can wait for the GPU. Further requests are refused with 503, the reason `queue_full` and `Retry-After: 30`, and are counted as `requests_rejected` in `/queue-metrics`. Running requests and asynchronous jobs are not counted; the number of jobs is limited by `MAX_ASYNC_JOBS`. With `MAX_QUEUE_SIZE=0`, there is no limit. The settings in "Admission Control" can be used in addition.

#### Ray Serve Mode

```bash
SERVE_MODE=ray
```

Runs on Ray Serve. Two pipeline strategies are available, controlled by `PIPELINE_STRATEGY`:

##### Replicate Strategy (default, recommended)

```bash
PIPELINE_STRATEGY=replicate
# one full pipeline per GPU
NUM_GPU_REPLICAS=4
```

Each GPU runs the complete 3-stage pipeline. Ray Serve routes incoming requests across replicas.

```
                    +-- GPU 0: [Whisper + Align + Diarize] --+
HTTP --> Proxy -->  +-- GPU 1: [Whisper + Align + Diarize] --+--> Response
                    +-- GPU 2: [Whisper + Align + Diarize] --+
                    +-- GPU 3: [Whisper + Align + Diarize] --+
```

##### Split Strategy

```bash
PIPELINE_STRATEGY=split
```

Each pipeline stage runs as a separate deployment with fractional GPU allocation. Stage-level pipelining means request B can start transcription while request A is still in diarization.

```
HTTP --> Proxy --> ASR Ingress
                       |
              +--------+--------+
              |        |        |
          Whisper   Align    Diarize
         (GPU 0.5) (GPU 0.3) (GPU 0.2)
```

##### Strategy Comparison

Both strategies achieve similar throughput (~6.3-6.5x speedup on 4x RTX 3090 with 8 concurrent workers).

| | Replicate | Split |
|---|-----------|-------|
| **Configuration** | Simple (just set `NUM_GPU_REPLICAS`) | Complex (GPU fractions, per-stage replicas, bin-packing tuning) |
| **Cross-GPU transfer** | None (audio stays on one GPU) | Yes (results move between stages) |
| **Tail latency** | Higher variance | Lower and more consistent |
| **Scaling** | Add a GPU, add a replica | Scale the slowest stage independently, with its extra replicas on other GPUs |
| **Files at once** | One per replica | One per stage replica, pipelined across the three stages |
| **VRAM per GPU** | Must fit all 3 models | Each stage uses a fraction |
| **Best for** | Most setups, multi-GPU throughput | Advanced tuning, heterogeneous stage scaling |

##### How Many Files Are Transcribed at Once

In Ray Serve mode, three limits apply in turn, and the narrowest of them sets the concurrency.

1. **Ingress:** up to 100 requests are accepted at once. Each one is read, decoded and then held until a stage is free, so this limit applies to requests in progress, not to work on the GPU.
2. **Admission control:** when it is configured, the audio duration in flight is limited by `MAX_INFLIGHT_AUDIO_SECONDS`. The limit is in seconds of audio, not in requests, so the number of files admitted depends on their length. It is off by default. See "Admission Control".
3. **Stages:** the work itself is done here. Each stage replica has a single worker thread, so its calls are run one at a time.

In the split strategy, the real concurrency is therefore the depth of the pipeline: one file can be in diarization while a second is in alignment and a third is in transcription. Up to three files are in progress on the GPU at once, and no two of them are transcribed at the same time.

**To transcribe more than one file at a time, add replicas of that stage.** Neither a larger batch size nor a higher `STAGE_MAX_ONGOING_REQUESTS` has that effect. The batch size is capped and does not control parallelism, and `STAGE_MAX_ONGOING_REQUESTS` only sets how many requests may wait at a replica whose calls are still run one at a time. Each extra replica loads its own copy of the stage's model, so the number of replicas is limited by VRAM.

Replicas on the same GPU share its compute. Two whisper replicas on one GPU transcribe two files at once, each at about half the speed, and the total time is not reduced. Throughput is raised by an extra replica on another GPU, and only for the stage that takes longest, which is not always transcription. The time of each call is logged in the replica logs as `CALL <method> OK <ms>`.

```bash
# Two files transcribed at once, on two GPUs. A fraction above 0.5 keeps
# the two whisper replicas on different GPUs.
PIPELINE_STRATEGY=split
WHISPER_NUM_REPLICAS=2
WHISPER_GPU_FRACTION=0.6
ALIGN_NUM_REPLICAS=1
ALIGN_GPU_FRACTION=0.3
DIARIZE_NUM_REPLICAS=1
DIARIZE_GPU_FRACTION=0.2
```

In the replicate strategy, a whole pipeline is run in each replica, so the number of files in progress is the number of replicas, which is normally the number of GPUs.

In simple mode, the number of pipeline runs at once is set by `GPU_CONCURRENCY` (default 1).

In Ray Serve mode, waiting requests are limited only by admission control: with `MAX_INFLIGHT_AUDIO_SECONDS` set, the queue is bounded by `MAX_QUEUED_REQUESTS` and `MAX_QUEUED_AUDIO_SECONDS` and the wait by `QUEUE_WAIT_TIMEOUT_SECONDS`. Without it, nothing is queued at admission and those three settings have no effect. In simple mode, the number of waiting requests is also limited by `MAX_QUEUE_SIZE` (see "Simple Mode").

##### Ray Serve Configuration

All optional, shown with defaults:

```bash
# Pipeline strategy: replicate (full pipeline per GPU) or split (stage per GPU)
PIPELINE_STRATEGY=replicate

# Number of pipeline replicas (set to number of GPUs)
NUM_GPU_REPLICAS=1

# Split strategy only: largest group of requests taken off a stage's queue
# at once.  Each value is capped by STAGE_MAX_ONGOING_REQUESTS, and the group
# is run one request at a time, so these set neither parallelism nor VRAM
# use.  For VRAM, set BATCH_SIZE, which is whisper's own batch size within
# one file.
WHISPER_BATCH_SIZE=4
ALIGN_BATCH_SIZE=8
DIARIZE_BATCH_SIZE=2

# Split strategy only: seconds a request is held at a stage in case a second
# one arrives.  With 0, the request is run at once.  With a nonzero value,
# every request is delayed by that value at every stage it passes through,
# and the requests are still run one at a time.
BATCH_WAIT_TIMEOUT=0
# Diarization override; falls back to BATCH_WAIT_TIMEOUT when unset.
# DIARIZE_BATCH_WAIT_TIMEOUT=0

# Split strategy only: fractional GPU allocation per stage
WHISPER_GPU_FRACTION=0.5
ALIGN_GPU_FRACTION=0.3
DIARIZE_GPU_FRACTION=0.2

# Split strategy only: per-stage replica overrides (fall back to NUM_GPU_REPLICAS)
# WHISPER_NUM_REPLICAS=2
# ALIGN_NUM_REPLICAS=1
# DIARIZE_NUM_REPLICAS=1
```

##### Multi-GPU Examples

```bash
# 4 GPUs, full pipeline on each (recommended)
SERVE_MODE=ray
PIPELINE_STRATEGY=replicate
NUM_GPU_REPLICAS=4

# 3 GPUs, one stage per GPU
SERVE_MODE=ray
PIPELINE_STRATEGY=split
WHISPER_GPU_FRACTION=1.0
ALIGN_GPU_FRACTION=1.0
DIARIZE_GPU_FRACTION=1.0

# 4 GPUs, hybrid: 2 Whisper + 1 Align + 1 Diarize
SERVE_MODE=ray
PIPELINE_STRATEGY=split
WHISPER_NUM_REPLICAS=2
WHISPER_GPU_FRACTION=1.0
ALIGN_NUM_REPLICAS=1
ALIGN_GPU_FRACTION=1.0
DIARIZE_NUM_REPLICAS=1
DIARIZE_GPU_FRACTION=1.0
```

When running in Ray mode, the Ray Dashboard is available at `http://localhost:8265` on the Docker host for monitoring deployments, replicas, and request metrics.

##### Ray Dashboard Access

Jobs submitted through the Ray Dashboard are executed as code inside the container. For this reason, the dashboard is not reachable by default: it listens only inside the container. To use it, set `RAY_DASHBOARD_HOST=0.0.0.0` in `.env` and recreate the container. Port 8265 is published on `127.0.0.1` only in the Compose files, so the dashboard can then be opened at `http://localhost:8265` on the Docker host. To open it from another machine, use an SSH tunnel to the Docker host:

```bash
ssh -L 8265:localhost:8265 user@docker-host
# then open http://localhost:8265 in a local browser
```

Ray token authentication is enabled by default, and the token is requested when the dashboard is opened. A new token is generated each time the container starts; it can be read with:

```bash
docker exec whisperx-asr-api cat /root/.ray/auth_token
```

`RAY_DASHBOARD_PORT` changes the host port. Publishing the dashboard on all interfaces (for example `"8265:8265"` in an override file) is not recommended unless access is also restricted by a firewall or an authenticating reverse proxy.

##### GPU Pinning

To restrict which GPUs the service uses, create a `docker-compose.dev.local.yml` override (gitignored):

```yaml
services:
  whisperx-asr:
    environment:
      - CUDA_VISIBLE_DEVICES=0,1,2,3
      - NUM_GPU_REPLICAS=4
```

Use `CUDA_VISIBLE_DEVICES` (not `NVIDIA_VISIBLE_DEVICES`) since the Docker Compose `deploy` section exposes all GPUs to the container.

Then start with:

```bash
docker compose -f docker-compose.dev.yml -f docker-compose.dev.local.yml up -d
```

### Long Files, Overload and Self-Healing

Each request gets a working directory under `JOB_DIR`. The upload is copied there in 1 MB chunks, and `MAX_FILE_SIZE_MB` is checked during the copy (and from the `Content-Length` header, before the body is read). The file is then decoded once, in a background ffmpeg process, to 16 kHz mono 16-bit PCM. Each pipeline stage reads that file; the samples are identical to `whisperx.load_audio()` on the original upload. In Ray Serve mode, the audio therefore never enters the Ray object store, and the size of `/dev/shm` no longer limits how much audio can be in progress. The directory is removed when the request ends, also after errors and client disconnects. Directories and temp uploads left over from a crash are removed at container start, except the directories of asynchronous jobs, which are kept until their TTL (see "Asynchronous Jobs").

#### Admission Control

The audio in progress can be limited by duration. All limits are off by default, so existing setups behave as before.

| Variable | Default | Meaning |
|---|---|---|
| `MAX_AUDIO_SECONDS` | `0` (off) | Longest file accepted. A longer file gets **413** with `"audio too long"` (OpenAI endpoints: code `audio_too_long`). |
| `MAX_INFLIGHT_AUDIO_SECONDS` | `0` (off) | Total audio seconds in the pipeline at once. Further requests are held in a first-in, first-out queue. A single file longer than this limit is still admitted when nothing else is in progress. |
| `MAX_QUEUED_REQUESTS` | `0` (no limit) | Requests allowed to wait. Applies only with `MAX_INFLIGHT_AUDIO_SECONDS` set. |
| `MAX_QUEUED_AUDIO_SECONDS` | `0` (no limit) | Audio seconds allowed to wait. Applies only with `MAX_INFLIGHT_AUDIO_SECONDS` set. |
| `QUEUE_WAIT_TIMEOUT_SECONDS` | `0` (no limit) | Longest wait for admission. Applies only with `MAX_INFLIGHT_AUDIO_SECONDS` set. |

When the queue is full or the wait times out, the response is **503** with a `Retry-After` header (an estimate from the measured throughput, 30 to 3600 seconds) and a JSON body:

```json
{"error": "busy", "reason": "queue_full", "retry_after": 240,
 "queue": {"inflight_requests": 2, "inflight_audio_seconds": 21600.0,
           "queued_requests": 4, "queued_audio_seconds": 30000.0,
           "estimated_wait_seconds": 240, "admission_rejections_total": 7}}
```

Wait for `Retry-After` before sending the file again. After giving up on a long request, do not resend it at once: work already started on the GPU is not interrupted.

The duration used for admission is read with `ffprobe` before decoding, so a rejected file is never decoded. The limits apply per server process (simple mode) or per ingress replica (Ray Serve mode, one replica).

#### Health and Restarts

`GET /health` is **200** (`"status": "healthy"`) when the service can take work and **503** (`"status": "degraded"`, with a `reasons` list) when:

- free space on `/dev/shm` or on `RAY_TMPDIR` is below `HEALTH_MIN_SHM_FREE_PCT` percent (Ray Serve mode),
- free disk space at `JOB_DIR` is below `HEALTH_MIN_DISK_FREE_MB`,
- a pipeline stage gives no answer to a ping within `HEALTH_STAGE_TIMEOUT_SECONDS` (Ray Serve mode). A stage whose request slots are all busy is not pinged and counts as working.

A full admission queue is reported under `admission` (`"saturated": true`), but it is not a reason for 503. `GET /` stays a plain liveness check.

The Docker healthcheck fails on any status other than 200. An `unhealthy` container is never restarted by Docker, so the service is run under a small watchdog (`app/watchdog.py`). `/health` is polled every `WATCHDOG_INTERVAL_SECONDS`. After `WATCHDOG_FAILURES` consecutive failed checks, or when `/dev/shm` stays above `WATCHDOG_SHM_MAX_USED_PCT` for `WATCHDOG_SHM_FAILURES` checks, the service is stopped and the container exits with status 1. With `restart: unless-stopped` (as in the Compose files) or `--restart unless-stopped`, a fresh container is then started, with an empty `/dev/shm`. Failed checks count only after the first healthy answer, so a long first start (model downloads) cannot cause a restart. `docker stop` works as before.

| Variable | Default | Meaning |
|---|---|---|
| `JOB_DIR` | `/tmp/whisperx-jobs` | Per-request working files. Point it at a volume with free space for long files (about 115 MB per hour of audio, plus the upload). |
| `JOB_TTL_SECONDS` | `86400` | Age after which a leftover job directory is removed at startup. |
| `HEALTH_MIN_SHM_FREE_PCT` | `5` | 0 turns the check off. |
| `HEALTH_MIN_DISK_FREE_MB` | `500` | 0 turns the check off. |
| `HEALTH_STAGE_TIMEOUT_SECONDS` | `5` | Ping timeout per stage. |
| `WATCHDOG_ENABLED` | `true` | `false` keeps only signal forwarding. |
| `WATCHDOG_INTERVAL_SECONDS` | `30` | Time between checks. |
| `WATCHDOG_FAILURES` | `6` | Consecutive failed checks before exit (about 3 minutes). |
| `WATCHDOG_TIMEOUT_SECONDS` | `10` | Timeout of one check. |
| `WATCHDOG_STOP_TIMEOUT_SECONDS` | `30` | How long the service is given to stop before it is killed. |
| `WATCHDOG_SHM_MAX_USED_PCT` | `98` | `/dev/shm` use that counts as full. |
| `WATCHDOG_SHM_FAILURES` | `4` | Consecutive checks with full `/dev/shm` before exit. |
| `DIARIZE_ON_ERROR` | `flag` | `flag`: after a failed diarization, the transcript is still returned, without speakers, with `"diarization": {"status": "failed", "error": ...}` in the JSON and an `X-Diarization-Status: failed` header. `fail`: the request ends with a 500 error. |

When diarization is requested, the JSON response of `/asr` has a `diarization` field (`"status"` is `ok`, `failed` or `unavailable` when `HF_TOKEN` is not set for pyannote), and every output format has the `X-Diarization-Status` header. A CUDA out-of-memory error during diarization is retried once after the GPU cache is freed.

#### Ray Serve Memory Layout

In Ray Serve mode, only the Ray object store is in `/dev/shm`. Ray's session files and logs are in `RAY_TMPDIR` (a 2 GB tmpfs at `/ray-tmp` in the Compose files), with log rotation at `RAY_ROTATION_MAX_BYTES` (10 MB) and `RAY_ROTATION_BACKUP_COUNT` (1). Objects spill to `RAY_SPILL_DIR` on disk (`/.cache/ray-spill`, in the cache volume). A full log directory therefore cannot fill shared memory, and spilling frees shared memory.

| Variable | Default | Meaning |
|---|---|---|
| `RAY_OBJECT_STORE_MEMORY` | `4000000000` | Object store size in bytes; keep it well below `shm_size`. |
| `RAY_TMPDIR` | `/ray-tmp` | Ray session files and logs. Without the tmpfs mount, the directory is on the container's disk. |
| `RAY_SPILL_DIR` | `/.cache/ray-spill` | Object spilling target. |
| `RAY_ROTATION_MAX_BYTES` | `10485760` | Size of one Ray log file before rotation. |
| `RAY_ROTATION_BACKUP_COUNT` | `1` | Rotated copies kept per log file. |
| `STAGE_MAX_ONGOING_REQUESTS` | `2` | Requests accepted at once by a split-strategy stage replica. One of them is run and the others are held at the replica, so this is a queue depth and not a parallelism setting. |
| `PIPELINE_MAX_ONGOING_REQUESTS` | `5` | The same for replicate-strategy replicas. |
| `BATCH_WAIT_TIMEOUT` | `0` | Split strategy only: seconds a request is held at a stage in case a second one arrives. See the note below. |
| `DIARIZE_BATCH_WAIT_TIMEOUT` | `BATCH_WAIT_TIMEOUT` | Split strategy only: the same for diarization only. |

In each stage replica, one item at a time is processed in a single worker thread. Replica health checks and pings are therefore answered during long calls, and a long alignment or diarization is not cut short by a replica restart. Concurrency across requests comes from running more replicas of a stage; see "How Many Files Are Transcribed at Once".

A group of requests taken off a stage's queue is also run one request at a time. Collecting a second request does not make the two run together, so with `BATCH_WAIT_TIMEOUT` above 0, that value is added to the latency of a request at every stage it passes through, with no gain in throughput. It defaults to 0 for that reason, and is kept for the case where stage execution is made parallel.

If you run `docker run` without Compose, add `--shm-size=8g --tmpfs /ray-tmp:size=2g,exec --restart unless-stopped` for Ray Serve mode.

### Model Selection

Recommended Whisper models (speed vs accuracy tradeoff):

| Model | Parameters | VRAM (loaded) | VRAM (full pipeline*) | Speed | Quality |
|-------|------------|---------------|----------------------|-------|---------|
| `tiny` | 39M | 0.5GB | 1.0GB | Fastest | Lowest |
| `base` | 74M | 0.6GB | 1.1GB | Very Fast | Low |
| `small` | 244M | 0.9GB | 1.5GB | Fast | Medium |
| `medium` | 769M | 2.2GB | 2.8GB | Moderate | Good |
| `distil-large-v3.5` | 756M | 2.2GB | 2.8GB | Fast | Near-best |
| `large-v3-turbo` | 809M | 2.3GB | 2.9GB | Fast | Near-best |
| `large-v2` | 1550M | 3.9GB | 4.6GB | Slow | Excellent |
| `large-v3` | 1550M | 3.9GB | 4.6GB | Slow | Best |

*Measured on an RTX 3090 (float16, `BATCH_SIZE=16`, 12-minute file), running
transcription, alignment, and pyannote diarization. Peak VRAM occurs during
transcription; alignment and diarization add little on top. Actual peaks vary
somewhat with audio content and batch size.

The other accepted models were not measured: `tiny.en`, `base.en`, `small.en` and `medium.en` (English-only variants of `tiny`, `base`, `small` and `medium`), `large` (the same weights as `large-v3`), `large-v1`, `distil-large-v2`, `distil-large-v3`, `distil-medium.en`, `distil-small.en`, and `turbo` (the same weights as `large-v3-turbo`).

**Recommendation:**
- Use `large-v3` for best quality (fits comfortably in 6GB+ VRAM)
- Use `distil-large-v3.5` or `large-v3-turbo` for near-large quality at
  about half the VRAM and higher speed
- Use `small` or `medium` for tight VRAM budgets (2-3GB)

### Qwen3-ASR Backend (Experimental)

Setting `ASR_BACKEND=qwen3` replaces the transcription and alignment stages
with Qwen3-ASR (`Qwen/Qwen3-ASR-1.7B-hf`) and the Qwen3 forced aligner
(`Qwen/Qwen3-ForcedAligner-0.6B-hf`), loaded through stock transformers.
Diarization is unchanged.

Why use it:

- The forced aligner is a single model covering zh, en, yue, fr, de, it,
  ja, ko, pt, ru, and es. Code-switched audio (for example Chinese and
  English in one recording) is transcribed and word-aligned in one pass,
  which the per-language Wav2Vec2 alignment stage cannot do.
- `hotwords` and `initial_prompt` become free-text context biasing, which
  corrects domain terms more reliably than token-level hotwords.

Why not:

- Roughly 10x slower than faster-whisper (about 12x realtime vs 116x on an
  RTX 3090). The full pipeline uses about 6 GB VRAM with the default 1.7B
  model (vs 4.6 GB for whisper large-v3), or about 3.6 GB with
  `QWEN3_ASR_MODEL=Qwen/Qwen3-ASR-0.6B-hf`.
- The requested Whisper model name is ignored and `task=translate` falls
  back to the whisper backend.
- Audio is processed in 90-second chunks (`QWEN3_CHUNK_SECONDS`); words
  spanning a chunk boundary may be split.

Weights (about 4.6 GB total) download to the cache volume on first use, the
same as every other model. Nothing downloads unless the backend is enabled.

```bash
ASR_BACKEND=qwen3
# Optional overrides (defaults shown):
# QWEN3_ASR_MODEL=Qwen/Qwen3-ASR-1.7B-hf
# QWEN3_ALIGNER_MODEL=Qwen/Qwen3-ForcedAligner-0.6B-hf
# QWEN3_CHUNK_SECONDS=90
# standing vocabulary/context biasing text
# QWEN3_DEFAULT_CONTEXT=
```

**Code-switched audio requires a per-request `language`.** Passing any one
of the mixed languages makes the backend force verbatim transcription (the
other languages are still transcribed in their own script). Without a
language, the model picks the dominant language per chunk and translates
the rest into it; context hints do not prevent this. Speaker segments are
always rebuilt at speaker-change boundaries on this backend (see
`RESEGMENT_BY_SPEAKER` below for the whisper backend).

### External ASR Backend (Experimental)

Setting `ASR_BACKEND=external` outsources only the transcription stage to
an OpenAI-compatible API; diarization, speaker embeddings, and voice
profiles keep running locally, and so does alignment unless
`EXTERNAL_ASR_ALIGNER=provider` is set (see below). Be aware that your
audio is uploaded to the configured provider, which is why this is
strictly opt-in.

```bash
ASR_BACKEND=external
EXTERNAL_ASR_BASE_URL=https://api.openai.com/v1
EXTERNAL_ASR_API_KEY=sk-...
EXTERNAL_ASR_MODEL=whisper-1
# default; or "chat" for audio-input
# EXTERNAL_ASR_MODE=transcriptions
# auto (default), qwen, or provider: see "How word timestamps are produced"
# EXTERNAL_ASR_ALIGNER=provider
                                     # chat models (OpenRouter, vLLM)
# Chat mode only (EXTERNAL_ASR_MODE=chat): audio is sent to the provider in
# pieces of this many seconds. In transcriptions mode, one request is sent
# EXTERNAL_ASR_CHUNK_SECONDS=300
# Timeout of one request to the provider, in seconds (one chunk in chat mode)
# EXTERNAL_ASR_TIMEOUT_SECONDS=600
```

How word timestamps are produced depends on the provider response.
Providers that return timestamped segments (whisper-1 `verbose_json`,
Groq, self-hosted Whisper servers) feed the existing Wav2Vec2 alignment
stage directly. Text-only providers (gpt-4o-transcribe, Voxtral or other
audio models through OpenRouter's chat API, VibeVoice via vLLM) are
word-timestamped by the Qwen forced aligner instead, which downloads on
first use (~1.2 GB) and adds about 1 GB of VRAM. `task=translate` falls
back to the whisper backend, and the requested Whisper model name is
ignored.

The contrast in the provider response (excerpts; the exact shape varies by
provider, with words top-level or nested in segments):

```text
EXTERNAL_ASR_ALIGNER=auto (default)
{"segments": [{"start": 0.0, "end": 4.2, "text": "Goedemorgen, dit is een test"}]}

EXTERNAL_ASR_ALIGNER=provider
{"segments": [...], "words": [{"word": "Goedemorgen,", "start": 0.1, "end": 0.6}, {"word": "dit", "start": 0.7, "end": 0.9}]}
```

With `auto`, word timestamps are produced afterwards by local alignment. With
`provider`, the returned words are used as they arrive and local alignment is
skipped.

Set `EXTERNAL_ASR_ALIGNER=qwen` to force the Qwen forced aligner even for
timestamped responses; it is language-agnostic across its supported set
and handles code-switched audio, unlike the per-language Wav2Vec2 models.
The reverse is not configurable: Wav2Vec2 requires segment timestamps, so
text-only responses always use the Qwen aligner.

Set `EXTERNAL_ASR_ALIGNER=provider` to use the word timestamps returned by
the configured provider itself ("provider" means the endpoint in
`EXTERNAL_ASR_BASE_URL`) and skip local alignment entirely. This is
opt-in, applies to transcriptions mode only, and only requests word
timestamps when the caller needs them: word timestamps or diarization on
`/asr`, or `timestamp_granularities[]=word` on `/v1`. The request asks for
both segment and word granularities, retrying with word only when a
provider refuses the segment granularity. Returned words are validated
strictly (finite, ordered, within the audio); when they are missing or
unusable, a warning is logged and the `auto` behaviour above applies, so
the transcript is never lost. Provider segments are preserved as
returned; when a provider returns only words, segments are built from
them by grouping on silence gaps and sentence boundaries, and are rebuilt
at speaker changes after diarization. With
`RESEGMENT_BY_SPEAKER=true`, provider segments are likewise rebuilt at
speaker changes instead of being preserved. Their precision and time
resolution are the provider's, not the local aligners'. Responses that
used provider words report `"alignment": {"status": "ok", "source":
"provider"}` on `/asr`. With any other `EXTERNAL_ASR_ALIGNER` value, or
unset, behavior is exactly as before.
