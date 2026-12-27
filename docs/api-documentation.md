# API Documentation

Once running, visit http://localhost:9000/docs for interactive API documentation.

### Main Endpoint: POST /asr

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `audio_file` | File | Required | Audio file to transcribe |
| `task` | String | `transcribe` | Task type: `transcribe`, `translate` or `diarize` (see [Speaker Turns Without a Transcription](#speaker-turns-without-a-transcription)) |
| `language` | String | Auto-detect | Language code (e.g., `en`, `es`, `fr`) |
| `model` | String | `large-v3` | Whisper model: `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large`, `large-v1`, `large-v2`, `large-v3`, `distil-small.en`, `distil-medium.en`, `distil-large-v2`, `distil-large-v3`, `distil-large-v3.5`, `large-v3-turbo`, `turbo` (aliases, Hugging Face ids and local directories are also accepted; see [Model Defaults and Preloading](configuration.md#model-defaults-and-preloading)) |
| `initial_prompt` | String | None | Context or spelling guide to steer the model |
| `hotwords` | String | None | Comma-separated words to bias transcription toward |
| `output_format` | String | `json` | Output format: `json`, `text`, `srt`, `vtt`, `tsv` |
| `word_timestamps` | Boolean | `true`, or `false` for `text` output | Return word-level timestamps. Without them, no word alignment is run, and the response is faster |
| `diarize` | Boolean | `true` | Enable speaker diarization |
| `num_speakers` | Integer | Auto | Exact number of speakers (if known, overrides min/max) |
| `min_speakers` | Integer | Auto | Minimum number of speakers |
| `max_speakers` | Integer | Auto | Maximum number of speakers |

`audio_file` is sent as a form field. All other parameters are sent in the URL, and form fields with their names are ignored.

**Example Request (JSON output):**

```bash
curl -X POST "http://localhost:9000/asr?language=en&model=large-v3&output_format=json&diarize=true&min_speakers=2&max_speakers=5" \
  -F "audio_file=@meeting.mp3"
```

**Example Request (SRT subtitles):**

```bash
curl -X POST "http://localhost:9000/asr?language=en&output_format=srt&diarize=false" \
  -F "audio_file=@video.mp4"
```

**Example Request (plain text output):**

```bash
curl -X POST "http://localhost:9000/asr?language=en&output_format=text&diarize=false" \
  -F "audio_file=@meeting.mp3"
```

**Example Response (JSON):**

```json
{
  "text": [
    {
      "start": 0.5,
      "end": 2.3,
      "text": " Hello, welcome to the meeting.",
      "speaker": "SPEAKER_00",
      "words": [
        {"word": "Hello", "start": 0.5, "end": 0.8, "score": 0.95},
        {"word": "welcome", "start": 0.9, "end": 1.2, "score": 0.93}
      ]
    }
  ],
  "language": "en",
  "segments": [...],
  "word_segments": [...]
}
```

When alignment runs, the JSON response may also include an `alignment` object. Local alignment reports `{"status": "ok"}`; when the word timestamps returned by the configured external provider were used instead (`EXTERNAL_ASR_ALIGNER=provider` on the external backend), it reports `{"status": "ok", "source": "provider"}`. A failed alignment reports `{"status": "failed", ...}` or `{"status": "unavailable", ...}` with an `error` message, and the transcript is still returned without word timestamps. The field is absent when no alignment ran.

### Speaker Turns Without a Transcription

With `task=diarize` on `/asr` or `/jobs`, only the speaker diarization is run, with the same model as for a transcription:

```bash
curl -X POST "http://localhost:9000/asr?task=diarize&return_speaker_embeddings=true" \
  -F "audio_file=@meeting.mp3"
```

```json
{
  "task": "diarize",
  "duration": 1834.2,
  "turns": [
    {"start": 0.52, "end": 6.31, "speaker": "SPEAKER_00"},
    {"start": 5.9, "end": 9.44, "speaker": "SPEAKER_01"}
  ],
  "exclusive_turns": [
    {"start": 0.52, "end": 5.9, "speaker": "SPEAKER_00"},
    {"start": 5.9, "end": 9.44, "speaker": "SPEAKER_01"}
  ],
  "speaker_embeddings": {"SPEAKER_00": [...], "SPEAKER_01": [...]},
  "diarization": {"status": "ok"}
}
```

- `turns` can overlap when several people speak at the same time.
- `exclusive_turns` contains one speaker at a time. In a transcription, the speakers of the words are taken from these turns. The field is not available with `DIARIZE_BACKEND=nemotron`.
- `speaker_embeddings` is included with `return_speaker_embeddings=true`, for the speakers with enough speech. The embeddings can be compared with those of a transcription.

`num_speakers`, `min_speakers` and `max_speakers` can be used. The parameters of the transcription, such as `model` and `language`, are ignored. The only output format is `json`. After a failed diarization, the request ends with a 500 error, or the job with the status `error`, also with `DIARIZE_ON_ERROR=flag`.

`capabilities.speakers_only` in `/health` is `true` when this task is available. In versions without this task, the field is missing and `task=diarize` is refused with 400.

### Asynchronous Jobs

A submit returns a job id at once and the transcription continues on the server, so a client timeout or a dropped connection does not lose the work. The synchronous endpoints are unchanged; this surface is an addition, and `ASYNC_JOBS_ENABLED=false` removes it.

| Endpoint | Purpose |
|---|---|
| `POST /jobs` | Accept an upload and return a job id. |
| `GET /jobs/{job_id}` | Status and progress. |
| `GET /jobs/{job_id}/result` | The finished transcription, in the requested format. |
| `DELETE /jobs/{job_id}` | Cancel a job, or drop a finished transcript. |
| `GET /jobs` | The jobs this process knows about, newest first. Off unless `JOBS_LIST_ENABLED` is set. |

`POST /jobs` takes the same file field and the same parameters as `/asr`, apart from `output_format`. The raw result is stored and formatted when it is fetched, so one job serves every format.

The upload is received and decoded before the submit answers. A file longer than `MAX_AUDIO_SECONDS` is therefore refused at submit with **413**, audio that cannot be decoded with **400**, and no job is created in either case. Only the wait for the pipeline happens in the background.

**Submit**

```bash
curl -X POST "http://localhost:9000/jobs?diarize=true&language=en" \
  -F "audio_file=@meeting.mp3"
```

```json
{
  "job_id": "9f8c1d0e4b7a42f38e5c6d7a8b9c0d1e",
  "status": "queued",
  "audio_seconds": 7412.4,
  "filename": "meeting.mp3",
  "progress": {"stage": null, "fraction": 0.0, "fraction_estimated": true,
               "elapsed_seconds": 0.0, "eta_seconds": null},
  "error": null,
  "deduplicated": false,
  "submissions": 1,
  "poll_after_seconds": 10,
  "status_url": "/jobs/9f8c1d0e4b7a42f38e5c6d7a8b9c0d1e",
  "result_url": "/jobs/9f8c1d0e4b7a42f38e5c6d7a8b9c0d1e/result"
}
```

The answer is **202** for a new job and **200** for one that already exists (see Deduplication). A `Location` header carries the status URL. When more than `MAX_ASYNC_JOBS` jobs are queued or running, the answer is **503** with `Retry-After`.

**Poll**

```bash
curl "http://localhost:9000/jobs/9f8c1d0e4b7a42f38e5c6d7a8b9c0d1e"
```

Status is one of:

| Status | Meaning |
|---|---|
| `queued` | Accepted, waiting for room in the pipeline. |
| `running` | Admitted to the pipeline: in a stage, or waiting for a stage that is working on another file. |
| `done` | The result is ready. |
| `error` | The run failed; `error` says why. |
| `cancelled` | Cancelled through `DELETE`. |
| `interrupted` | The service restarted while the job was in flight. Submit it again. |

`progress.stage` is the stage the job was last sent to (`whisper`, `align`, `diarize`, or `pipeline` with the replicate strategy). A stage replica works on one file at a time, so while it is busy with another file, the job waits there and still reports that stage; with several jobs at once, more than one of them can report the same stage. For a job that is alone in the pipeline, it is the stage now working on it. `progress.fraction` is an estimate from the stage weights and the measured throughput, which is why `fraction_estimated` is reported beside it. It reads `1.0` with `fraction_estimated` false once the job is done.

`poll_after_seconds` is a suggested wait, and the same number is sent as `Retry-After` while a job is unfinished.

**Fetch the result**

```bash
curl "http://localhost:9000/jobs/9f8c1d0e4b7a42f38e5c6d7a8b9c0d1e/result?output_format=srt"
```

The body and the `X-Diarization-Status` header are those of the synchronous endpoints. While the job is unfinished the answer is **202** with the status body and `Retry-After`; for a job that ended without a result it is **409**; for a job that is unknown or has expired it is **404**.

A finished result stays fetchable for `JOB_RESULT_TTL_SECONDS` and is then removed with its directory.

**Errors**

A failed job carries an object, so a client can decide whether to try again:

```json
{"code": "out_of_memory", "message": "CUDA out of memory", "retryable": true}
```

| Code | Retryable |
|---|---|
| `audio_too_long`, `file_too_large`, `decode_failed`, `invalid_request` | No |
| `out_of_memory`, `unavailable`, `stage_failed`, `interrupted`, `internal` | Yes |

**Deduplication**

A submit that matches a job which is queued, running or finished returns that job id with `"deduplicated": true` instead of starting a second run. Two submits match when the transcription parameters are equal and either the uploaded bytes hash to the same value or the same `Idempotency-Key` header was sent:

```bash
curl -X POST "http://localhost:9000/jobs" \
  -H "Idempotency-Key: recording-5182" \
  -F "audio_file=@meeting.mp3"
```

With a key, the key stands in for the content hash, so re-encoding the same recording still attaches to the first job. A key that stays the same while the audio changes also attaches to the first job, so the key has to change when the audio does. Changed parameters always start a new job, so reprocessing with other settings never returns the earlier result. A job that failed, was cancelled or was interrupted is not reused.

**Cancel**

```bash
curl -X DELETE "http://localhost:9000/jobs/9f8c1d0e4b7a42f38e5c6d7a8b9c0d1e"
```

A queued job is dropped, and for a running job the stage call is cancelled, which releases the GPU once the stage returns. A job that finished between the poll and the cancel has its stored transcript removed. The answer carries the job's final state.

**Settings**

| Variable | Default | Meaning |
|---|---|---|
| `ASYNC_JOBS_ENABLED` | `true` | When false, every `/jobs` path answers 404 and the capability is advertised as absent. |
| `MAX_ASYNC_JOBS` | `16` | Jobs queued or running at once (`0` for no limit). Further submits are refused with 503. |
| `JOB_RESULT_TTL_SECONDS` | `JOB_TTL_SECONDS` (86400) | How long a finished result stays fetchable. |
| `JOBS_LIST_ENABLED` | `false` | Whether `GET /jobs` lists job ids. A listing makes the ids enumerable, and an id is the only gate on its transcript. The counts in `/health` carry no ids and are unaffected. |

Admission control still governs the pipeline: a job waits for `MAX_INFLIGHT_AUDIO_SECONDS` without a deadline, because `MAX_ASYNC_JOBS` bounds the backlog instead. Synchronous requests keep the queue bounds and `QUEUE_WAIT_TIMEOUT_SECONDS`.

`MAX_ASYNC_JOBS` also sets the disk the backlog can hold. Decoding happens at submit, so a queued job keeps its decoded audio, about 115 MB per hour of it, until the job ends. At the default of 16 jobs of 8 hours each, that is about 15 GB under `JOB_DIR`. A finished job keeps only its transcript and its state, which are small, until `JOB_RESULT_TTL_SECONDS` passes. `HEALTH_MIN_DISK_FREE_MB` makes `/health` report 503 before the directory fills.

Jobs are kept across a restart of the container. A finished job stays fetchable until its TTL, and a job that was queued or running is reported as `interrupted`, with its decoded audio deleted. With the default `JOB_DIR` inside the container, jobs do not survive a recreate, such as `docker compose up` after pulling a new image. To keep them across a recreate, point `JOB_DIR` at a volume. With `ASYNC_JOBS_ENABLED=false`, job directories are removed at start.

**Detecting the surface**

`/health` and `/` report what this build offers:

```json
{"capabilities": {"speakers_only": true, "async_jobs": true, "jobs_api_version": 1, "dedupe": true,
                  "idempotency_key": true, "progress": true, "cancel": true,
                  "list_jobs": false, "job_result_ttl_seconds": 86400,
                  "max_async_jobs": 16}}
```

`/health` also reports `jobs` with the counts of jobs known, active, queued and running, and `diarization_backend` with the diarization model in use. Queue state for deciding whether to submit is in the existing `admission` block.

### Advanced Speaker Diarization Features

#### Exact Speaker Count

When you know the exact number of speakers, use `num_speakers` for more accurate diarization:

```bash
curl -X POST "http://localhost:9000/asr?num_speakers=2&diarize=true" \
  -F "audio_file=@interview.mp3"
```

This overrides `min_speakers` and `max_speakers` and typically provides better accuracy than range-based detection. With `DIARIZE_BACKEND=nemotron`, the three parameters are ignored.

#### Exclusive Speaker Diarization

This service automatically uses **exclusive speaker diarization** when available from the pyannote community-1 model. This feature simplifies reconciliation between fine-grained speaker diarization timestamps and transcription timestamps, making it ideal for applications like [Speakr](https://github.com/murtaza-nasir/speakr) where you need to align transcripts with speaker segments.

**Benefits:**
- More accurate timestamp alignment between speakers and words
- Better handling of speaker transitions
- Simplified post-processing for multi-speaker transcripts

#### Tuning Diarization Hyperparameters

When speakers are merged into a single label, or short back-and-forth turns are missed, the pyannote community-1 pipeline can be tuned through environment variables. These are unset by default, so the service runs with the model's published defaults unless you opt in. The pipeline's full default parameter schema is logged at startup; for community-1 it is `{'segmentation': {'min_duration_off': 0.0}, 'clustering': {'threshold': 0.6, 'Fa': 0.07, 'Fb': 0.8}}`.

| Variable | Effect | Typical values |
|----------|--------|----------------|
| `DIARIZE_CLUSTERING_THRESHOLD` | The main lever for merged speakers. Lower it to split similar or merged voices more aggressively; raise it for fewer speakers. | `0.4`-`0.8` (default `0.6`; lower = more speakers) |
| `DIARIZE_MIN_DURATION_OFF` | Non-speech gaps shorter than this (seconds) are filled, merging the turns on either side. Raise it to suppress over-segmentation. It does not recover rapid turns, since the default is already `0.0`. | `0.0`-`0.5` (default `0.0`) |
| `DIARIZE_PARAM_OVERRIDES` | Escape hatch: a JSON object deep-merged into the pipeline's instantiated parameters, for any key the variables above do not cover (for example `clustering.Fa`, `clustering.Fb`). | `{"clustering": {"Fb": 1.0}}` |
| `DIARIZE_FILL_NEAREST` | Assign the nearest speaker to words/segments that fall outside every diarization turn, instead of leaving them untagged. Fixes "orphan" segments such as a closing line with no speaker label. | `false` (default), `true` |

```bash
# Split merged speakers (the most common fix); tag any orphan segments
DIARIZE_CLUSTERING_THRESHOLD=0.5
DIARIZE_FILL_NEAREST=true
```

These are global settings applied when the pipeline loads. Invalid or unrecognised keys are logged and ignored rather than failing diarization, so the pipeline always falls back to defaults if an override cannot be applied. To find the best value for your audio without restarting the service, use the sweep script described below.

#### Reducing Text Invented in Silence and Noise

Text such as "Thank you." sometimes appears in quiet stretches of a transcript. It is invented by Whisper from background noise that is passed to the model as speech. Which parts of the audio are passed to Whisper is decided by voice activity detection (VAD), which can be adjusted with the settings below. They are unset by default, so WhisperX's own defaults apply unless you set them. Whisper's `no_speech_threshold`, `log_prob_threshold` and `compression_ratio_threshold` are not applied in the batched WhisperX pipeline, so they cannot be used for this.

| Variable | Effect | Typical values |
|----------|--------|----------------|
| `VAD_METHOD` | The VAD model. | `pyannote` (default), `silero` |
| `VAD_ONSET` | Speech probability above which a stretch is treated as speech. With a higher value, more noise is kept away from Whisper; with too high a value, quiet or distant speech is also lost. | `0.5` (default) to `0.8` |
| `VAD_OFFSET` | Probability below which speech is treated as ended. | `0.363` (default) |

```bash
# Keep a noisy floor in quiet stretches away from Whisper
VAD_ONSET=0.8
# or
VAD_METHOD=silero
```

I tested these settings on speech with 45-second gaps of silence, low room tone, hum, clicks, distant voices, and a noise floor raised by a recorder's automatic gain control. With the defaults, "Thank you." appeared only in the gaps with the raised noise floor. That text was removed with `VAD_ONSET=0.8` and with `VAD_METHOD=silero`, but not with `0.6` or `0.7`. With either setting, about a tenth of the wording elsewhere differs from the default, because the speech is divided into chunks at different points. At `0.8`, a few percent of quiet real speech was also lost, and with `silero` more of the distant voices were transcribed. In silence, low room tone, hum and clicks, no text appeared with any setting.

The settings are read when the model is loaded, so the service must be restarted after a change. Invalid values are logged and ignored. They apply to the Whisper backend only.

#### Sweeping Parameters on Your Own Audio

`tests/diarize_sweep.py` runs diarization on one file across several settings and reports, per config, the number of speakers, turns, and a turn timeline, so you can see which value recovers your missing turns. It isolates the diarizer (no transcription), so it is fast. Run it as a one-off container so it does not disturb a running service:

```bash
docker run --rm --gpus '"device=0"' \
  -v whisperx-cache:/.cache \
  -v "$PWD/tests:/work/tests:ro" -v "$PWD/testfiles:/work/testfiles:ro" \
  -e HF_TOKEN="$HF_TOKEN" -e HF_HOME=/.cache -e DEVICE=cuda \
  learnedmachine/whisperx-asr-service:latest \
  python3 /work/tests/diarize_sweep.py /work/testfiles/your_audio.mp3 --min-speakers 2
```

Pass `--grid "none:none,0.5:0.0,0.45:0.0"` for a custom set of `threshold:min_duration_off` pairs, and `--num-speakers` / `--min-speakers` / `--max-speakers` when the count is known.

For audio that mixes languages within a single file (for example English and Mandarin in one meeting), also consider passing an explicit `language` per request: WhisperX loads one alignment model for the detected language, and poor word-level timestamps from a mismatched alignment model are a common cause of merged or missing speaker turns. Diarization quality is also inherently limited when voices are very similar (for example synthetic or dubbed dialogue).

### Custom Vocabulary (Hotwords)

Whisper often misspells brand names, acronyms, and domain-specific terms. You can improve accuracy using `hotwords` and `initial_prompt`:

- `hotwords` biases the model's beam search to favor specific words during decoding
- `initial_prompt` provides a sentence of context that primes the model to expect certain spellings

**Example:** transcribing audio that says *"We deployed Speakr on a Kubernetes cluster using CTranslate2 for inference. PyAnnote handles the diarization."*

```bash
# Baseline (no hints)
curl -X POST "http://localhost:9000/asr?language=en" \
  -F "audio_file=@meeting.mp3"
# Result: "We deployed Speaker...using ctranslate2...PnNote handles the diarization."

# With hotwords
curl -X POST "http://localhost:9000/asr?language=en&hotwords=Speakr,CTranslate2,PyAnnote" \
  -F "audio_file=@meeting.mp3"
# Result: "We deployed Speaker...using CTranslate2...PyAnnote handles the diarization."

# With hotwords + initial_prompt (best results)
curl -X POST "http://localhost:9000/asr?language=en&hotwords=Speakr,CTranslate2,PyAnnote&initial_prompt=Speakr is a transcription app." \
  -F "audio_file=@meeting.mp3"
# Result: "We deployed Speakr...using CTranslate2...PyAnnote handles the diarization."
```

| Word | No hints | Hotwords | Hotwords + initial_prompt |
|---|---|---|---|
| CTranslate2 | ctranslate2 | CTranslate2 | CTranslate2 |
| PyAnnote | PnNote | PyAnnote | PyAnnote |
| Speakr | Speaker | Speaker | Speakr |
`hotwords` alone fixes most spelling issues. Words that sound identical to common English words (like "Speakr" vs "Speaker") may need `initial_prompt` as well to provide enough context for the model to override its default.

The OpenAI-compatible endpoints (`/v1/audio/transcriptions`) also support a `hotwords` form field. If only `prompt` is provided, it is used as hotwords.

With `response_format=verbose_json`, the accepted values of `timestamp_granularities[]` are `word` and `segment`, one value per field. Segments are returned by default. When `word` is the only value, words are returned without segments. Any other value is refused with HTTP 400. A field named without the `[]` is ignored.

A test script is included to verify hotwords with your own audio:

```bash
./tests/test_hotwords.sh testfiles/your_audio.flac

# Custom hotwords
HOTWORDS="MyBrand,TechTerm" INITIAL_PROMPT="MyBrand is a product." \
  ./tests/test_hotwords.sh testfiles/your_audio.flac
```
