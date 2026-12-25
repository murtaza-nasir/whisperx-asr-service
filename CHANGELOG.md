# Changelog

### Unreleased

**Upgrade notes**

- Docker Compose 2.24 or later is required for the new Compose files. With an earlier version, an error about `env_file` is shown and the container is not started.
- All variables in `.env` are now loaded into the container. Before, a variable was ignored if it was not listed in the Compose file.
- The log lines of uvicorn, `whisperx` and the watchdog now have the format of the other lines. Log filters that match the old format must be updated.

**New**

- **Log level:** the level of the log is set with `LOG_LEVEL`. The default is `INFO`. In Ray Serve mode, only the watchdog messages are affected.
- **Reverse proxy examples:** the README has examples for HTTPS with Caddy and nginx. See [Reverse proxy with HTTPS](README.md#reverse-proxy-with-https).
- The configuration reference, the API documentation and the changelog are now in separate files.

**Fixes**

- **Requested language on the `qwen3` backend:** the `language` of a request was ignored with the transformers version of the 0.5.2 and 0.5.3 images, and the language was detected instead. Recordings with more than one language could therefore be translated into the dominant one.

### v0.5.3 (2026-12-23)

**Upgrade notes**

- Requests to `/v1` with a missing or invalid parameter are now refused with 400 in the OpenAI error format. The status was 422 before.
- An unknown `task` or `language` is now refused with 400. The status was 500 before.
- Values of `timestamp_granularities[]` other than `word` and `segment` are now refused with 400. They were ignored before.

**New**

- **API key:** with `API_KEY` set, a key is required for every endpoint except `/`, `/health` and the documentation. Several keys can be configured. By default, no key is required. See [API Key](README.md#api-key).
- **Lower latency for short clips:** with `CLEAR_GPU_AFTER_TRANSCRIBE=false`, the GPU cache is not cleared after each transcription. The default is unchanged.

**Fixes**

- **Word timestamps in quiet recordings:** for languages with a Wav2Vec2 alignment model from Hugging Face, such as Dutch, Russian and Chinese, the audio was not normalized for the model. The word timestamps were therefore inaccurate at low volume.
- An unsupported `output_format`, `task` or `language` is refused before the upload is processed.
- The size limit is applied to `POST /jobs` before the upload is read.
- A cancelled request is no longer counted as waiting in `/queue-metrics`.
- In the `/asr` examples of the documentation, the parameters were sent as form fields, which are ignored. The parameters are now in the URL.

### v0.5.2 (2026-12-22)

**Upgrade notes**

- In Compose files from earlier releases, `RAY_ROTATION_MAX_BYTES` is set to 52428800. The new default is 10485760. No changes to existing Compose files are required.
- Where two people talk at once, each word is now assigned to one speaker by the exclusive speaker turns of pyannote. Speaker labels in such passages can differ from those of earlier releases.

**Fixes**

- **Restart after about 80 hours in Ray Serve mode on machines with many CPUs:** one idle Ray worker was started for each CPU, and event statistics were written to the log of every worker once a minute. The 2 GB `/ray-tmp` was filled by the logs, the status of `/health` was 503, and the container was restarted. The event statistics are now written once an hour, only the workers that are needed are started, log files are rotated at 10 MB, and the logs are trimmed when `/ray-tmp` is more than 70% full.
- **Transcripts without speakers after an out-of-memory error:** the error raised by pyannote for a full GPU was not recognized, so the diarization was not retried. It is now retried with smaller batches, and so is the transcription.
- **Missing word timestamps were not reported:** when the alignment fails, the transcript is returned without word timestamps. The JSON response now has an `alignment` field with the status `ok`, `failed` or `unavailable` (no alignment model for the language). The alignment is retried once after an out-of-memory error.
- **Detected language reported as `en`:** the detected language was lost in the alignment. When no language was given, English was named in the response for every file.
- **Language of a failed file used for the next file:** after an error during transcription, the language of that file could be applied to the next one.
- **Work of a cancelled job:** a cancelled job is now reported as cancelled at once, no further stage is started for it, and its diarization is stopped. The next job is admitted when the GPU is free.
- The reasons in the `/health` response are written to the log when a health check fails.

**Performance**

- The speaker embeddings of an audio chunk are computed in one pass, where one pass for each of three speakers was used before. The embeddings are the same, so stored voice profiles remain valid.
- The search for the word times in the alignment is about five times faster, with the same word times.
- Speakers are assigned to words by bisection. For long recordings, this step previously took up to 20 seconds.
- The duration of each stage is written to the log.

### v0.5.1 (2026-12-10)

**Upgrade notes**

- `BATCH_WAIT_TIMEOUT` now defaults to 0 instead of 0.1, and `DIARIZE_BATCH_WAIT_TIMEOUT` to the value of `BATCH_WAIT_TIMEOUT` instead of 0.2. In Ray Serve mode, a request that arrived at a stage on its own was held for that long in case a second one arrived: 0.1 s at transcription, 0.1 s at alignment when word timestamps are requested (the default), and 0.2 s at diarization, so up to 0.4 s per request. A group of requests is run one request at a time, so the wait brought no gain in throughput. To restore the previous behaviour, set `BATCH_WAIT_TIMEOUT=0.1` and `DIARIZE_BATCH_WAIT_TIMEOUT=0.2`.
- Asynchronous jobs are now kept across a container restart, as the 0.5.0 notes described; see "Fixes". No configuration changes are required.

**Fixes**

- **Requests delayed by about 3 seconds in Ray Serve mode:** ffprobe and ffmpeg were started through the event loop, which uses `fork()` under uvloop. On some requests the fork was held for about 3 seconds by the fork handlers of the gRPC library in Ray, and no other request was handled in that time. The processes are now started without `fork()`.
- **Asynchronous jobs with `return_speaker_embeddings=true`:** the job failed when its result was stored. The embeddings are now stored as lists, and the job result matches the `/asr` response.
- **Asynchronous jobs are kept across a restart:** at container start, every directory under `JOB_DIR` was removed, including those of asynchronous jobs, so after a restart a finished job and its transcript answered 404 and a job that was in flight was not reported as `interrupted`. Job directories are now left to the job store, which keeps a finished job until `JOB_RESULT_TTL_SECONDS` passes and reports a job that was in flight as `interrupted`. The decoded audio of an interrupted job is deleted at start. With the default `JOB_DIR` inside the container, jobs are kept across a restart but not across a recreate; see "Asynchronous Jobs".
- **Settings missing from the Compose files:** the Compose files pass each setting through by name, and `QWEN3_DEFAULT_CONTEXT`, `QWEN3_CHUNK_SECONDS`, `EXTERNAL_ASR_CHUNK_SECONDS`, `EXTERNAL_ASR_TIMEOUT_SECONDS`, `WATCHDOG_STOP_TIMEOUT_SECONDS`, `DIARIZE_BATCH_WAIT_TIMEOUT` and `MAX_QUEUE_SIZE` were not listed, so a value for them in `.env` had no effect. They are now passed through, and a test fails when a setting read by the code or by `entrypoint.sh` is missing from either Compose file.
- **Multi-GPU examples that failed when copied into `.env`:** the hybrid examples in the README and `.env.example` put two settings on one line. In `.env`, the second assignment became part of the first value, so `WHISPER_NUM_REPLICAS` was not a number and Ray Serve mode did not start. Each setting now has its own line.
- **`DIARIZE_BATCH_WAIT_TIMEOUT` follows `BATCH_WAIT_TIMEOUT`:** it had its own default of 0.2, so with a lower `BATCH_WAIT_TIMEOUT`, requests were still held at diarization.

**Documentation**

- **What limits concurrency is described:** a new section, "How Many Files Are Transcribed at Once", gives the three limits that apply in turn and states that the calls of a stage replica are run one at a time, so that two files are transcribed at once only with more replicas of the stage, not with a larger batch size or a higher `STAGE_MAX_ONGOING_REQUESTS`. Replicas on the same GPU share its compute, so a faster pipeline needs the extra replica on another GPU.
- **The per-stage batch settings are described correctly:** `WHISPER_BATCH_SIZE`, `ALIGN_BATCH_SIZE` and `DIARIZE_BATCH_SIZE` were documented as batch sizes to tune for VRAM. With them, requests are grouped on a stage's queue; they are capped by `STAGE_MAX_ONGOING_REQUESTS`, and VRAM use is not affected. A larger `BATCH_SIZE`, whisper's batch size within one file, uses more VRAM and is faster, and the tuning guidance now refers to it.
- `STAGE_MAX_ONGOING_REQUESTS` is described as a queue depth per replica.
- The job status `running` and `progress.stage` are described as what they report: a job admitted to the pipeline, and the stage it was last sent to, where it may wait while the stage works on another file. The 0.5.0 text described the stage as the one now running.
- `BATCH_WAIT_TIMEOUT`, `DIARIZE_BATCH_WAIT_TIMEOUT`, `WATCHDOG_STOP_TIMEOUT_SECONDS`, `EXTERNAL_ASR_CHUNK_SECONDS` and `EXTERNAL_ASR_TIMEOUT_SECONDS` are listed with the other settings, and the admission queue settings are marked as applying only with `MAX_INFLIGHT_AUDIO_SECONDS` set. `MAX_QUEUE_SIZE` is described as a value reported in `/queue-metrics`, and the admission settings as the way to limit the queue.
- The claim that Ray Serve mode performs cross-request batching is removed from the README and the Docker Hub description, since a group of requests is run one at a time.

### v0.5.0 (2026-11-13)

**Upgrade notes**

- No configuration changes are required. The new limits are off by default, and responses for admitted requests are unchanged except for the new `diarization` field and `X-Diarization-Status` header when diarization is requested.
- The asynchronous job API is new and is on by default. The existing endpoints are unchanged, so a client that does not use `/jobs` is unaffected. Set `ASYNC_JOBS_ENABLED=false` to leave the paths answering 404.
- `/health` and `/` gained a `capabilities` object, and `/health` gained `jobs` counts. Both are additions; every field earlier versions answered with is still present.
- Because the service has no authentication, a job id is the only gate on the transcript it belongs to. `GET /jobs` would make the ids enumerable, so it answers 404 unless `JOBS_LIST_ENABLED=true`. See "Security Notes".
- Compose files from earlier releases: to use the new Ray Serve memory layout, add the `tmpfs` entry for `/ray-tmp` from the current `docker-compose.yml`. Without it, Ray's session files and logs are on the container's disk.
- The container now exits after sustained failed health checks so that the restart policy can start a fresh one. Set `WATCHDOG_ENABLED=false` to keep the previous behaviour.
- `/health` is 503 when the service is degraded. Monitors that only check for a response should accept that 503 means a problem.

**New features**

- **Asynchronous jobs:** `POST /jobs` returns a job id at once and the transcription continues on the server, so a client timeout or a dropped connection no longer loses the work. `GET /jobs/{id}` reports status and progress, `GET /jobs/{id}/result` returns the transcription in any of the output formats, and `DELETE /jobs/{id}` cancels a job or drops a finished transcript. Job state is kept beside the decoded audio, so jobs that were in flight when the service restarted are reported as `interrupted` instead of disappearing. See "Asynchronous Jobs".
- **Identical submits are not run twice:** a submit matching a job that is queued, running or finished returns that job id with `deduplicated` set. Matching is on the uploaded bytes and the transcription parameters, or on an `Idempotency-Key` header and those parameters.
- **A failed job reports a code:** `error` carries `code`, `message` and `retryable`, so a client can tell `audio_too_long` from `out_of_memory`.
- **Capability advertisement:** `/health` and `/` report a `capabilities` object, so a client can use the job API where it exists and the synchronous endpoints elsewhere.

**Fixes**

- **Long files no longer fill `/dev/shm` in Ray Serve mode:** the decoded audio was passed to each stage through the Ray object store (three copies per request with the split strategy). With a few concurrent multi-hour files, `/dev/shm` filled up, requests failed with "object store is full" or "local disk is full", and the service could stay unusable until a manual restart. The decoded audio is now read from a per-request file in each stage.
- **Uploads are streamed to disk:** the whole upload was read into memory before `MAX_FILE_SIZE_MB` was checked. The limit is now applied while the file is copied, and from `Content-Length` before the body is read.
- **Decoding no longer blocks the server:** ffmpeg was run synchronously in the request handler, so `/health` and every other request stalled for the duration of each decode (about 25 seconds for a 6-hour file). Decoding is now done in a background process.
- **Long stage calls no longer block replica health checks:** stage work is done in a worker thread, so a single alignment or diarization call longer than the 300-second health-check timeout is not cut short by a replica restart.
- **Ray logs and spilled objects are kept out of `/dev/shm`:** session files and logs are in `RAY_TMPDIR` with log rotation, and objects spill to disk.
- **Leftover temp files are removed:** uploads left in the temp directory by a crash are removed at container start.
- **The Docker healthcheck fails on non-200 answers:** any HTTP response, including 500 and 503, counted as healthy.
- **Failed diarization is reported:** after a diarization error (for example CUDA out of memory), the transcript was returned without speakers and without any sign of the failure. The failure is now marked in the response, and an out-of-memory error is retried once.
- **Ray errors map to 503:** object store full, out of disk and replica failures are answered with 503 and `Retry-After` instead of 500.
- **Replicate strategy on CPU:** a GPU was requested for the full-pipeline replica even with `DEVICE=cpu`, so the replica could not start on a machine without one.

**New settings**

- Asynchronous jobs: `ASYNC_JOBS_ENABLED` (default `true`), `MAX_ASYNC_JOBS` (default 16), `JOB_RESULT_TTL_SECONDS` (default `JOB_TTL_SECONDS`).
- Admission control: `MAX_AUDIO_SECONDS`, `MAX_INFLIGHT_AUDIO_SECONDS`, `MAX_QUEUED_AUDIO_SECONDS`, `MAX_QUEUED_REQUESTS`, `QUEUE_WAIT_TIMEOUT_SECONDS` (all off by default).
- Job files: `JOB_DIR`, `JOB_TTL_SECONDS`.
- Health and watchdog: `HEALTH_MIN_SHM_FREE_PCT`, `HEALTH_MIN_DISK_FREE_MB`, `HEALTH_STAGE_TIMEOUT_SECONDS`, `WATCHDOG_ENABLED`, `WATCHDOG_INTERVAL_SECONDS`, `WATCHDOG_FAILURES`, `WATCHDOG_TIMEOUT_SECONDS`, `WATCHDOG_SHM_MAX_USED_PCT`, `WATCHDOG_SHM_FAILURES`.
- Ray Serve: `RAY_TMPDIR`, `RAY_SPILL_DIR`, `RAY_ROTATION_MAX_BYTES`, `RAY_ROTATION_BACKUP_COUNT`, `STAGE_MAX_ONGOING_REQUESTS` (default 2; it was Ray's default of 5), `PIPELINE_MAX_ONGOING_REQUESTS`.
- Diarization: `DIARIZE_ON_ERROR`.
- Metrics: `whisperx_inflight_audio_seconds`, `whisperx_queued_requests`, `whisperx_queued_audio_seconds`, `whisperx_admission_rejections_total`.

### v0.4.4 (2026-10-23)

**Upgrade notes**

- No configuration changes are required. Existing model cache volumes are reused without a new download, and transcripts, speaker labels and word timestamps on the test recordings are identical to v0.4.3.
- Ray Serve mode: the Ray Dashboard stays unreachable by default, as in earlier releases. Compose files from earlier releases publish port 8265 on all interfaces; before enabling the dashboard with `RAY_DASHBOARD_HOST=0.0.0.0`, change that line to the `127.0.0.1` mapping in the current `docker-compose.yml`.
- Multipart limits of the updated web stack: a request with a form field larger than 1 MB, or with more than 1000 fields or files, receives a 400 response. Uploaded audio files are not affected by the 1 MB limit; `MAX_FILE_SIZE_MB` still applies to them.
- Newer releases of transformers (5.20), huggingface_hub (2.3) and CTranslate2 (4.8.3) are included in the image. The PyTorch version is unchanged.

**Security**

- **Web stack updated for known vulnerabilities:** FastAPI 0.104.1 is replaced by 0.162.0, Starlette 0.27.0 by 1.7.0 (minimum 1.3.1), python-multipart 0.0.6 by 0.0.32, Uvicorn 0.24.0 by 0.54.0 and Pydantic 2.5.0 by 2.14.1. Fixes for the Starlette and python-multipart advisories on multipart parsing (denial of service and arbitrary file write, including CVE-2024-47874 and CVE-2026-24486) are included. Malformed multipart requests receive a 400 response, as do requests with a form field larger than 1 MB or with more than 1000 fields or files. No changes to the request or response format were needed.
- **Minimum versions for dependencies with advisories:** Ray `>=2.56.0`, anyio `>=4.14.2`, urllib3 `>=2.8.0`, aiohttp `>=3.14.4`, nltk `>=3.10.3`, msgpack `>=1.2.1`, fsspec `>=2026.6.0`, lightning `>=2.6.6`, certifi `>=2026.10.19` and virtualenv `>=21.14.9`. Ubuntu security updates (including openssl 3.0.2-0ubuntu1.30) are applied during the build. The PyTorch versions are unchanged.
- **Ray Dashboard bound to localhost:** port 8265 is published on `127.0.0.1` only in the Compose files, since jobs submitted through the dashboard are executed as code inside the container. The dashboard remains unreachable by default, as in earlier releases, and is enabled with `RAY_DASHBOARD_HOST=0.0.0.0`. Ray token authentication, enabled by default in current Ray releases, also applies to the dashboard. See [Ray Dashboard Access](docs/configuration.md#ray-dashboard-access) for SSH tunnel access and the token.

**Fixes**

- **Ray Serve HTTP port set explicitly:** `RAY_SERVE_DEFAULT_HTTP_PORT` is ignored by Ray 2.59, and with the Ray update the API would have started on port 8000 instead of 9000 in Ray Serve mode. The HTTP address is now passed to `serve.start()`.
- **Ray Dashboard can be opened through the published port:** in earlier images, the dashboard was bound to the container's loopback interface and could not be opened from the host, although port 8265 was published. It can now be enabled with `RAY_DASHBOARD_HOST=0.0.0.0`.

**Known remaining findings**

- Pillow 12.3.0 has advisories fixed in Pillow 13.0.0, which requires Python 3.11. The image uses the Python 3.10 of Ubuntu 22.04, so this update requires a change of base image and is left for a later release.
- Ray 2.59.0, the latest release, bundles aiohttp 3.14.3 for its runtime environment agent and Jackson 2.18.8 in its Java JAR; these copies are updated only with a Ray release. pip 26.2.2, the latest release, vendors msgpack 1.1.2, urllib3 2.7.0 and setuptools 70.3.0; these are used only when packages are installed.

### v0.4.3 (2026-10-11)

**Improvements**

- **Optional VAD settings for text invented in silence and noise (Speakr #418):** `VAD_METHOD` (`pyannote` or `silero`), `VAD_ONSET` and `VAD_OFFSET` are passed to WhisperX when set. Text such as "Thank you." is invented by Whisper from background noise that is passed to the model as speech. In tests, it was removed with `VAD_ONSET=0.8` or `VAD_METHOD=silero`, each with the costs described in "Reducing Text Invented in Silence and Noise". Without these settings, the model is loaded as before, and the output was identical to v0.4.2 on all test files.

### v0.4.2 (2026-09-30)

**Reported issues fixed**

- **Requests without a model failed when `PRELOAD_MODEL` was empty (Speakr #409):** the request default was taken from `PRELOAD_MODEL`, and an unset variable is forwarded by the shipped compose files as an empty string, so every request that named no model failed with "Invalid model size ''". An empty `PRELOAD_MODEL` now only disables preloading; for such requests, the new `DEFAULT_MODEL` is used, then `PRELOAD_MODEL`, then `large-v3`.
- **Malformed number settings stopped the service at startup:** a value such as `BATCH_SIZE=16  # comment`, which `docker run --env-file` keeps whole, made the import fail. `BATCH_SIZE`, `MAX_FILE_SIZE_MB`, `MAX_QUEUE_SIZE` and `GPU_CONCURRENCY` now fall back to their defaults when the value is not a number.

**Improvements**

- Unknown model names receive HTTP 400 with the accepted list, where a 500 from the engine was returned before.
- On `/v1/audio/transcriptions` and `/translations`, every model listed by `/v1/models` is accepted (previously six), and `whisper-1` maps to `OPENAI_WHISPER1_MODEL` or the default model in all modes. The same name resolution now applies to `/asr`, the OpenAI endpoints and Ray Serve mode.
- The preloaded model is resolved in the same way as requested models, so aliases work and no second copy is loaded under another name. On the `qwen3` and `external` backends, no Whisper model is preloaded, and in Ray Serve mode an invalid preload name is logged without stopping the replica.
- New optional settings `ALLOWED_MODELS` and `MAX_LOADED_MODELS`. A model in use is never unloaded by the cap or by the idle sweep, and a request for a loaded model is served without waiting for another model to load.
- Tests for the documented setup: unit tests, a check of the settings produced by `docker-compose.yml` with the setup guide's `.env`, and a service check on stand-in ML packages, run in GitHub Actions on every push without a GPU.
- Documentation: model defaults explained, `PRELOAD_MODEL` added to the setup guide's `.env`, and inline comments moved off value lines, since `docker run --env-file` keeps them as part of the value.

### v0.4.1 (2026-08-08)

**Upgrade notes**

- **Bare major-version image tags are no longer published for the default and Blackwell images:** they now publish `X.Y.Z`, `X.Y` and the rolling `latest`/`blackwell` tags only. Deployments pinned to `:0` or `:0-blackwell` need to move to a rolling tag or a versioned one.

**New**

- **External ASR backend (#22):** with `ASR_BACKEND=external`, only transcription is outsourced to an OpenAI-compatible API; alignment, diarization, speaker embeddings and voice profiles keep running locally. It requires `EXTERNAL_ASR_BASE_URL` and `EXTERNAL_ASR_MODEL`, with optional `EXTERNAL_ASR_API_KEY` and `EXTERNAL_ASR_MODE` (default `transcriptions`). Timestamped `audio/transcriptions` responses feed the Wav2Vec2 alignment stage directly, while text-only responses, including `EXTERNAL_ASR_MODE=chat`, are word-timestamped by the Qwen forced aligner, with speaker-turn resegmentation when diarization runs. `EXTERNAL_ASR_ALIGNER=qwen` forces the Qwen aligner for timestamped responses too. Audio leaves the machine only when this backend is explicitly enabled.
- **DGX Spark image variant:** `:spark`, `:X.Y-spark` and `:X.Y.Z-spark` publish an arm64, CUDA 13, torch 2.12 image built by a dedicated workflow. The tested-hardware note now states that only the default images are validated by the maintainer (RTX 3090); the blackwell and spark variants rely on community validation.
- **`ALIGN_DEVICE`:** setting `ALIGN_DEVICE=cpu` runs Wav2Vec2 alignment on the CPU and keeps the alignment model out of VRAM. It defaults to `DEVICE`, so behaviour is unchanged unless set.
- **Idle model eviction extended:** the keep-alive sweep now also unloads the per-language alignment models and the diarization pipeline once they exceed `MODEL_KEEP_ALIVE_SECONDS`, reusing the existing keep-alive controls.

**Improvements**

- **Smaller image:** the image is restructured on an ubuntu base with a single pip layer, shrinking the default variant from 27.3 GB to 7.2 GB on disk and the Blackwell variant from 17+ GB to 8.6 GB.
- **`HF_HOME` defaults to `/.cache` in the image:** deployments that do not forward `HF_HOME` no longer cache pyannote models in the container filesystem, where they disappeared when the container was recreated. The cache volume is now authoritative regardless of deployment configuration.
- **Keep-alive settings forwarded in Compose:** `MODEL_KEEP_ALIVE_SECONDS` and `MODEL_EVICTION_INTERVAL_SECONDS` were missing from the compose forwarding lists, so setting them in `.env` had no effect. The README also notes that `:latest` serves CPU deployments.
- **Ray Serve protobuf pin:** the image pins protobuf below 7, which removed `FieldDescriptor.label` that Ray Serve still uses. A cache-cold build otherwise resolved protobuf 7.x and Ray mode crashed at startup.

### v0.4.0 (2026-08-07)

**New**

- **Experimental Qwen3-ASR backend:** `ASR_BACKEND=qwen3` transcribes with Qwen3-ASR and produces word timestamps with the Qwen3 forced aligner, both loaded through stock transformers (>= 5.13, now included in the image). `QWEN3_ASR_MODEL` and `QWEN3_ALIGNER_MODEL` select the models, and `QWEN3_CHUNK_SECONDS` and `QWEN3_DEFAULT_CONTEXT` tune chunking and context. When a language is provided with the request, code-switched audio is transcribed verbatim, and hotwords and `initial_prompt` act as free-text context. A requested Whisper model name is ignored with this backend, and `task=translate` falls back to the whisper backend. The default whisper backend is unaffected.
- **Resegmentation at speaker turns:** segments are rebuilt at speaker-change boundaries after diarization, so rapid turns are no longer merged into one speaker's segment. This is always on for the qwen3 backend and opt-in with `RESEGMENT_BY_SPEAKER` for the whisper backend.
- **Diarization tuning:** the pyannote diarization pipeline can be tuned through `DIARIZE_CLUSTERING_THRESHOLD`, `DIARIZE_MIN_DURATION_OFF` and `DIARIZE_FILL_NEAREST`, with `DIARIZE_PARAM_OVERRIDES` as a JSON escape hatch. All default to no change, so output is unchanged unless a value is provided. `tests/diarize_sweep.py` compares speaker and turn counts across parameter sets on a single audio file.

**Fixes**

- **Blackwell moving tag published:** the `:blackwell` tag had never been published because the CI tagging expression was false on the release tag push that triggers the workflow. It is now built on each release alongside the version-suffixed tags.
- **Offline cache paths corrected:** pyannote and Hugging Face models live under `/.cache/hub`, not `/.cache/huggingface/hub`. The air-gapped transfer documentation also states that the model cache is a named Docker volume that `docker commit` does not capture, with the steps to export it and bind-mount it on the target machine.
- **VRAM figures corrected:** the README VRAM table is replaced with measured values (the previous figures were roughly 2x inflated), with rows added for distil-large-v3.5 and large-v3-turbo.

### v0.3.2 (2026-05-03)

**Reported issues fixed**

- **Pascal/Blackwell image variants (#15):** `:latest` ships PyTorch 2.7.1 (cu126, supports Pascal through Hopper). New `:blackwell` tag ships PyTorch 2.8.0 (cu128) for RTX 50xx. The `Dockerfile` now exposes `TORCH_VERSION` and `TORCH_INDEX_URL` build args and re-pins torch *after* the WhisperX install so the requested version sticks (the upstream fork was silently upgrading torch to 2.8 and breaking Pascal). CI publishes both variants per release with separate buildx cache scopes; either job can fail independently.
- **Device-aware `BATCH_SIZE` default (#12):** the default is now 16 on cuda and 2 on cpu. The hardcoded 16 was OOM-killing CPU runs (exit 137) on audio longer than ~30 minutes.
- **Idle model eviction (#16):** new `MODEL_KEEP_ALIVE_SECONDS` env var (default 0/disabled) unloads Whisper models that have been idle longer than the configured window. `MODEL_EVICTION_INTERVAL_SECONDS` controls sweep frequency (floor 30s). The next request that needs an evicted model reloads it transparently.
- **Real Prometheus `/metrics` (#13):** `/metrics` now returns OpenMetrics text instead of JSON. New histograms and counters cover request duration, status, audio duration/size, in-flight requests, loaded model count, model evictions, and VRAM. The previous JSON shape is preserved at `/queue-metrics` for callers that depended on it. See [Prometheus Metrics](README.md#prometheus-metrics) for the full table and the Ray Serve caveat.

**Other fixes shipped in v0.3.2**

- `/asr` accepts the OpenAI-style aliases advertised by `/v1/models` (`whisper-1`, `whisper-tiny`, `whisper-large-v3`, ...). Previously these returned a 500 because the raw value was passed straight through to `faster_whisper.WhisperModel`.
- `/v1/models` is sourced from `faster_whisper.available_models()` instead of a hardcoded list, so the advertised set stays in sync with whatever engine version is installed (about 20 canonical names plus the `whisper-1` alias).
- `app.*` log records from Ray Serve replicas now flow into the per-replica log file. Previously `Loading WhisperX model: X`, `Starting transcription...`, etc. were silently dropped because Ray Serve disables propagation on its own logger.
- `whisperx_model_evictions_total{model="<name>"}` is pre-registered with value 0 each time a model loads, so dashboards can graph the metric from the first load onward instead of only after the first eviction. Simple mode only; see the Ray Serve caveat.

**New env vars**

| Variable | Default | Description |
|---|---|---|
| `MODEL_KEEP_ALIVE_SECONDS` | `0` (disabled) | Idle window after which a Whisper model is unloaded |
| `MODEL_EVICTION_INTERVAL_SECONDS` | `60` (floor 30) | Sweep cadence for the eviction daemon |

**New build args**

| Build arg | Default | Description |
|---|---|---|
| `TORCH_VERSION` | `2.7.1` | PyTorch version to install |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cu126` | PyTorch wheel index URL |

**Tests**

`tests/test_v0_3_2.sh` and `tests/test_keep_alive.sh` cover the new endpoints and eviction logic; both verified end-to-end against a Ray Serve container.

### v0.3.1 (2026-03-01)

**New**

- **Per-request hotwords and `initial_prompt`:** hotwords bias the beam search decoder toward specific words, and combined with `initial_prompt` on `/asr` they fix common Whisper misspellings of brand names, acronyms and domain-specific terms. Hotwords are wired through `/asr`, `/v1/audio/transcriptions` and `/v1/audio/translations` in both serve modes; on the OpenAI endpoints, `prompt` is used as hotwords when `hotwords` is absent (it was previously ignored there).

**Fixes**

- **`initial_prompt` is passed correctly:** it was incorrectly passed as a keyword argument to WhisperX's `transcribe()`, which does not accept it. Both `initial_prompt` and hotwords are now set on the model options before transcription and reset afterwards.
- **GPU pinning documentation:** the variable is now documented as `CUDA_VISIBLE_DEVICES`, not `NVIDIA_VISIBLE_DEVICES`.

### v0.3.0 (2026-02-28)
- Thread-safe model loading with double-checked locking for concurrent request safety
- Add Ray Serve mode for high-throughput ASR with cross-request batching
- Two pipeline strategies: `replicate` (full pipeline per GPU) and `split` (stage per GPU)
- Multi-GPU support via `NUM_GPU_REPLICAS` and per-stage replica/fraction config
- Refactor pipeline into shared stage functions (`app/pipeline.py`)
- Add async GPU queue with semaphore for simple mode (non-blocking event loop)
- Add `/metrics` endpoint for pipeline monitoring
- Add `SERVE_MODE`, `PIPELINE_STRATEGY`, `NUM_GPU_REPLICAS` env vars
- Add `entrypoint.sh` for automatic mode switching in Docker
- GPU pinning via `NVIDIA_VISIBLE_DEVICES` in local compose overrides
- Add stress test suite (`tests/stress_test.py`)

### v0.2.0 (2025-01-21)
- Add /v1/models and /v1/audio/transcriptions endpoints for OpenAI API compatibility
- Add diarize parameter for broader API compatibility
- Add offline mode support and fix model caching
- Use Query() parameters to work as a drop-in replacement for other Whisper ASR services

### v0.1.1alpha (2025-11-23)
- Initial release
- WhisperX integration with API wrapper
- Speaker diarization support
- Docker deployment
