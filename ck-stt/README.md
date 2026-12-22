# CK-STT: speech-to-text bench

A streaming speech-to-text benchmark that measures transcription accuracy, how
quickly text becomes available, and whether each request completes reliably.
Audio is sent at real-time speed. Timestamped responses are saved so results can
be scored again without another provider request.

For the private conversational-turn workflow, including local listening review,
immutable audio/transcript pairs, and TTFT/TTFS measurement, see
[Private turn benchmark](docs/TURN_BENCHMARK.md).

## Quick start

Use Python 3.12 or 3.13 and `uv`. In this repository, first run `cd ck-stt`
from the checkout root. Run all commands below from that STT project directory.
Its `.env`, `.venv`, configuration, datasets, and outputs belong in this directory.
See the [repository overview](../README.md) for the separate voice-agent runner.

```sh
uv sync --locked
uv run --locked stt-bench prepare-dataset --dataset pipecat-stt-benchmark
```

Preparation downloads and freezes the public dataset without transcription requests.
Add `DEEPGRAM_API_KEY` to your environment or a local `.env` file, then run:

```sh
uv run --locked stt-bench benchmark \
  --dataset pipecat-stt-benchmark --model deepgram-nova-3
```

This command sends audio to the provider and incurs usage charges. It checks the
host's streaming timing, runs ten smoke-test clips, and starts the full dataset
only if every smoke clip produces a valid, usable result. The full pass streams
about 168 minutes of prepared audio; allow additional time for setup, smoke tests,
connections, finalization, and retries.

To continue an interrupted workflow, use its original run ID:

```sh
uv run --locked stt-bench benchmark \
  --dataset pipecat-stt-benchmark --model deepgram-nova-3 \
  --run-id YOUR_RUN_ID --resume
```

Resume preserves successful attempts and requires matching data, configuration,
source code, and timing environment. A completed failed smoke stage remains blocked
for inspection.

## Models and credentials

Model selectors and settings live in [config/models](config/models). Inspect the
registered models and check local preparation without transcribing audio:

```sh
uv run --locked stt-bench models
uv run --locked stt-bench prepare-audio --dataset pipecat-stt-benchmark
uv run --locked stt-bench prepare-check
```

`prepare-audio` creates the 24 kHz derivatives required by OpenAI and Gradium.
The model listing shows configured models and whether their credentials are set.
A provider may require additional account access for a particular model.

| Provider | Configured models | Credential variable |
| --- | --- | --- |
| Deepgram | Nova-2, Nova-3, Flux English, Flux Multilingual | `DEEPGRAM_API_KEY` |
| OpenAI | GPT Realtime Whisper, GPT-4o Transcribe, GPT-4o Mini Transcribe | `OPENAI_API_KEY` |
| Google Gemini | Gemini 3.5 Transcribe Live, Gemini Transcribe Live 1 (private recordings run as pause-aligned sessions) | `GEMINI_API_KEY` |
| ElevenLabs | Scribe v2 Realtime | `ELEVENLABS_API_KEY` |
| Speechmatics | Standard, Enhanced | `SPEECHMATICS_API_KEY` |
| Cartesia | Ink-2 | `CARTESIA_API_KEY` |
| Google Cloud Speech | Chirp 2, Chirp 3 | `GOOGLE_APPLICATION_CREDENTIALS` |
| AssemblyAI | Universal 3.5 Pro, Universal 3.6 Pro, STT 3.7 Realtime Agent | `ASSEMBLYAI_API_KEY` |
| Soniox | STT RT v5 | `SONIOX_API_KEY` |
| Smallest AI | Pulse | `SMALLEST_API_KEY` |
| Sarvam | Saaras v3 Realtime | `SARVAM_API_KEY` |
| Inworld | STT-1 | `INWORLD_API_KEY` |
| Gradium | Default | `GRADIUM_API_KEY` |
| Reson8 | rumble-2 (US/global endpoint) | `RESON_API_KEY` |
| Zoom | Scribe (live mode) | `ZOOM_API_KEY` |
| Murf | Finch Global (beta) | `MURF_API_KEY` |
| Mistral | Voxtral Mini Transcribe Realtime 3 | `MISTRAL_API_KEY` |
| Amazon | Transcribe Turbo (preview, us-east-2) | `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` (optional `AWS_SESSION_TOKEN`) |
| AirCaps | Live 1 | `AIRCAPS_API_KEY` |
| Rime | STT (one utterance per session; private recordings run as pause-aligned sessions) | `RIME_API_KEY` |
| Fish Audio | transcribe-stream-2 (manual turns; MessagePack frames) | `FISH_API_KEY` |
| Microsoft | Azure LLM Speech (universal v2, East US), and MAI-Transcribe-2.5 and LLM Speech batch (`python -m stt_bench.mai_batch [--config ...]`) | `AZURE_SPEECH_EASTUS_KEY` |

Environment variables take precedence over `.env`. Accepted aliases are defined in
[credentials.py](src/stt_bench/credentials.py). Keep credentials in the environment
or the local `.env` file, which is ignored by Git. Google Cloud Speech requires
service-account credentials, separate from a Gemini API key; configure the intended
project and region in its model JSON. Inworld expects an already-encoded Basic
credential. Files under `.secrets/` are also ignored.

## Datasets

The default dataset contains all 1,000 clips from Pipecat's STT benchmark, pinned
in [config/datasets](config/datasets) to revision
`3fe50170d520c951957b86996ef082a6ab87b394`. Its upstream `train` split is used for
evaluation here. Source IDs and transcripts are preserved. Ten clips, selected
with seed 42, form a separate smoke run. They are transcribed again in the full
run, and their smoke costs are counted separately.

Preparation validates every clip and records file hashes. Incomplete preparation
fails instead of silently publishing a smaller dataset. Repeating preparation
verifies existing files.

FLEURS preparation is also available. With source audio in `test/` and metadata
in `test.tsv`, create a public anchor and a separate entity-focused supplement:

```sh
uv run --locked stt-bench prepare-expanded \
  --annotations annotations/fleurs-en-us-entities-v1.json \
  --out datasets/fleurs-local
```

The supplement is selected for entity coverage, so its accuracy is reported
separately from the anchor. Private recordings and short trial cohorts also remain
separate from the full public benchmark. Audio and run outputs are local artifacts.

## Configuration

- [config/models](config/models) contains the provider settings used by each model,
  including the endpoint, audio format, completion behavior, and pricing.
- [config/datasets](config/datasets) pins the dataset revision and sample selection.
- [config/vercel-models.json](config/vercel-models.json) records the Vercel account,
  compute settings, and model jobs. Set these for your own environment before
  launching remote jobs.

## Measurement

The common clock starts when the client finishes sending the last retained speech
frame. It excludes connection setup. Responses contribute to a deadline only if
they were received by that time.

| Metric | Meaning |
| --- | --- |
| Deadline word error rate (WER) | Accuracy of the first attempt's available text at speech end and 250, 500, and 1,000 ms afterward. |
| Eventual WER | Accuracy of the first valid completed attempt, which may be a retry. Total substitutions, insertions, and deletions are divided by total reference words. |
| Acknowledgment latency | Time until a provider acknowledges finalization, where supported. It does not establish that the complete transcript is available. |
| Completion latency | Time until the adapter's terminal completion condition, including the observation window and applicable silence or cleanup time. |
| Coverage and reliability | Planned, attempted, usable, failed, and retried clips, with reasons for exclusions. |
| Entity accuracy | Separate scoring of annotated values and exact formatting. Unsupported types or missing annotations remain unavailable. |
| Estimated cost | Configured rates applied to submitted audio, including failures and retries. Unknown rates remain unavailable. |

WER uses the pinned `jiwer` and `whisper-normalizer` dependencies, followed by
removal of punctuation-only tokens on both sides. Before normalizing, every spelling of a
backchannel ("uh-huh", "mm-hmm", "mhm", "mm-hm", "hm") is dropped on both sides, so no spelling
counts as a word; "uh-uh" (no) stays one word. After normalizing, "ok" reads as "okay", and "mi" as "miles"
right after a number. See [offline scoring corrections](docs/OFFLINE_RESCORING.md). Deadline accuracy
always uses attempt one; a retry cannot improve an earlier observation. The standard
runner permits one retry per failed or invalid clip and retains every attempt.

Most adapters send 20 ms frames followed by one second of silence. AssemblyAI sends
60 ms wire packets, with 80 or 100 ms remainder packets where needed, and uses
packet-duration-aware timing checks. OpenAI and Gradium receive 24 kHz audio;
the original frozen input remains unchanged.

New Inworld runs omit the prepared artificial silence tail: they send all speech,
then `endTurn`, then `closeStream`, and retain every final result through the
provider's terminal usage response. `transmitted_silence_frames: 0` records this
contract. Historical configurations without the field retain the original
50-frame tail when replayed. See [Inworld stream-ending fix](docs/INWORLD_STREAM_END_FIX.md)
for the live comparison and remaining repetition limitation.

Completion is provider-specific: an acknowledgment, final segment, closed socket,
and completed stream are different events. Exact contracts are recorded in the
model configurations and implemented in [providers.py](src/stt_bench/providers.py)
and its adapters. Soniox is finalized at the common speech boundary without extra
pre-finalization silence. AssemblyAI retains native turn detection. These differences
must accompany comparisons. Specialized private-recording runners may also use a
different retry policy.

Sending audio too early or too late can change deadline accuracy. Reports flag
clips that fail the timing checks and deadlines with no available transcript;
inspect those flags when comparing providers. To check reference transcripts,
speech boundaries, or entity labels by listening to the audio, use `export-review`
and `validate-review`.

## Results and offline scoring

Each benchmark run saves its inputs and results under:

```text
datasets/<dataset>/<revision>/{smoke,full}/manifest.json
runs/<dataset>/<model>/<run-id>/
reports/<dataset>/<model>/<run-id>/
```

Stage reports include `results.json`, metric tables, per-clip results, and deadline
observations. They record the dataset, model configuration, measurement version,
and any model-version information returned by the provider.

Score saved raw events into a new directory without provider requests:

```sh
uv run --locked stt-bench score \
  --run runs/YOUR_DATASET/YOUR_MODEL/YOUR_RUN_ID/full \
  --out reports/rescored
```

Use `export-review` and `validate-review` to prepare and check listening reviews.
`compare` checks compatibility between paired reports; `compare-models` compares
saved model-batch summaries. Run `uv run --locked stt-bench --help` for all commands.

Build the offline dashboard from the saved comparison cohorts:

```sh
.venv/bin/python scripts/build_benchmark_html.py
```

The output is `reports/benchmark-dashboard-combined-v1/index.html`. It ranks
13 eligible models on the same 864 public clips and eight private speaker
recordings by pooling errors over 33,420 reference words. The page also shows
three incomplete models without a combined rank. Public/private component scores,
coverage, deadline accuracy, and historical timing remain separately visible.
FLEURS does not contribute to rank.

This is a provisional accuracy ranking for the frozen dataset mix. The private
recordings come from four conversations. See the
[benchmark assessment](docs/BENCHMARK_ASSESSMENT.md) for limitations and next steps,
and [future finalization profiles](config/profiles/finalization-v1/README.md) for
opt-in settings that have offline validation only.

Corrected totals and the audit are saved in `reports/offline-rescore-combined-v1/`.
The original public-only reports remain unchanged. The generator requires locally
saved reports; a fresh clone does not include them. Use `--out` to refresh another
local `index.html`, including the previous `reports/benchmark-dashboard/index.html`.

To include public audio, reference transcripts, and scored word differences:

```sh
uv run --locked python scripts/build_benchmark_html.py --with-clip-review --share-zip
```

Use `--include-private-review` instead of `--with-clip-review` to also include the
locally supplied private recordings and transcripts. Extract the generated
`reports/benchmark-dashboard-combined-v1/benchmark-review.zip` and open `index.html`, keeping
the audio folder beside it. See the [dashboard guide](scripts/BENCHMARK_DASHBOARD.md)
for source selection, metric definitions, and export options.

## Timing checks and remote execution

Run a local timing probe without provider requests:

```sh
uv run --locked stt-bench probe-pacing \
  --seconds 10 --repeats 3 --out reports/pacing-check
```

For the standard 20 ms protocol, send-start gaps must stay within 18–40 ms and total
span drift within 2%. Qualification is bound to the host, runtime, and source code
and expires after one hour. Every live attempt is checked again. A failed probe
means the host did not meet timing requirements; it is not a provider failure.
`audit-pacing` inspects saved events, while
[validate_harness.py](scripts/validate_harness.py) adds longer trials and injected stalls.

For Linux compute, [bundle_remote.py](scripts/bundle_remote.py) packages the current
working tree and verified inputs while excluding credentials and old run outputs.
[remote_job.py](scripts/remote_job.py) runs regression and timing checks by default;
`--live` adds provider transcription. Use each script's `--help` for arguments.

Vercel launchers use [config/vercel-models.json](config/vercel-models.json) and an
installed Sandbox SDK selected through `VERCEL_SANDBOX_SDK_DIR`. Review the target
team, project, snapshot, and selected jobs before using the launchers; the checked-in
configuration contains the original run settings. Keep the local checkpoint files
to resume or collect remote jobs, and download results before deleting a sandbox.
The [script guide](scripts/README.md) explains the preparation and launch sequence.

### Concurrent public and private runs

The dedicated [parallel controller](scripts/run_vercel_full_parallel.mjs) runs
Smallest, Gradium, Reson8, and Inworld against the full public dataset and eight
intact private recordings. It requires the local private manifests and prepared
audio referenced by [full_benchmark.py](src/stt_bench/full_benchmark.py); those
inputs are excluded from Git.

```sh
uv run --locked python -m stt_bench.full_benchmark prepare --root reports/full-parallel-new
node scripts/run_vercel_full_parallel.mjs prepare reports/full-parallel-new
node scripts/run_vercel_full_parallel.mjs run reports/full-parallel-new
node scripts/run_vercel_full_parallel.mjs status reports/full-parallel-new
```

Preparation creates the frozen inputs and compute snapshot without transcription.
`run` makes provider requests; `status` reads the local checkpoint. The controller
ramps up to ten streams per model after successful pilot results, permits at most
one recovery attempt per item, and reduces concurrency after rate-limit errors.
Authentication, credit, and model-identity errors stop new submissions for that provider.

Restart with the same plan and command to reattach saved jobs. Uncertain dispatches
require reconciliation before another request. Collected archives are checksum-checked
and replayed before entering `results.json`, `RESULTS.md`, and `index.html`. Public
deadline accuracy and private word-finalization timing use original attempts and
remain separate; recovery accuracy is reported independently.

Gradium can process long private recordings as consecutive sessions of at most
270 seconds. Every original audio frame is sent once in order, and the complete
recording is scored as one item. Recognition context resets between sessions;
reconnect gaps and extra silence tails are recorded. Timing checks apply within
each session, so these results are labeled separately from uninterrupted streams.
Rime always runs the private recordings this way, because a Rime stream ends at 120
seconds: sessions of 30 to 60 seconds, each cut in the middle of a pause taken from
the recording's word timings (`private_variant` in its model config).
Gemini Transcribe Live 1 runs them the same way with sessions of 100 to 200 seconds,
because it ends a manual activity on its own at 220 seconds of audio.

Runtime amendments bind code corrections and provider limits to saved hashes.
Previously dispatched commands retain their original identities. Credit or
credential recovery preserves completed work and checks capacity again before
increasing concurrency.

After capture and result merging, generate a detailed report and audit the saved
evidence. The stop check reads remote sandbox state using the configured Vercel
account; it does not stop or launch jobs.

```sh
uv run --locked python scripts/render_full_benchmark_report.py reports/full-parallel-new
uv run --locked python scripts/audit_full_benchmark.py reports/full-parallel-new
node scripts/verify_full_benchmark_stops.mjs reports/full-parallel-new
```

The report includes first-pass and recovered coverage, deadline accuracy, private
word delays, completion timing, failures, measured overlap, and compute-stop status.
A blocked provider leaves the overall result partial.

### AssemblyAI low-latency concurrent profile

The isolated AssemblyAI runner uses `universal-3-5-pro`, `mode=min_latency`, and
`language_codes=["en"]` on the same 1,000 public clips and eight private recordings.
It uses 60 ms packet-aware timing checks and can stage up to 20 workers. A shared
start-rate gate persists reservations across restarts. The original account policy
was five new streams per minute; configure and confirm your account's limit in the
frozen runtime amendment before dispatch. The provider must confirm the model and
mode, and connection parameters record the language list.

```sh
uv run --locked python -m stt_bench.assemblyai_full_benchmark prepare --root reports/assemblyai-new
node scripts/run_vercel_assemblyai_parallel.mjs run reports/assemblyai-new
node scripts/run_vercel_assemblyai_parallel.mjs status reports/assemblyai-new
uv run --locked python scripts/audit_assemblyai_full_benchmark.py reports/assemblyai-new
uv run --locked python scripts/summarize_stream_concurrency.py reports/assemblyai-new
node scripts/verify_full_benchmark_stops.mjs reports/assemblyai-new
uv run --locked python scripts/render_full_benchmark_report.py reports/assemblyai-new
```

The Vercel commands require the Sandbox SDK and preparation records described in
the [script guide](scripts/README.md#vercel). Prepare each run root once and retain
its checkpoint files when resuming. Audit, concurrency, and report commands read
saved evidence without submitting audio.

## Archiving runs

A run folder is the only copy of each item's transcript and timing, and Vercel
deletes a run's sandboxes 30 days after they are created. Keep every finished run
in the team archive, `s3://cet-sbx-aps1-workspaces-shared-s3-bucket/stt-bench-runs/`
(ap-south-1):

- `README.md` there is the index, with one row per benchmark folder.
- One folder per benchmark, `<model>-<date>/`, with its own `README.md`: model, code
  commit, where it was measured, inputs, which runs the website uses, and results.
  Upload run folders whole, `input.tar.gz` included, and keep superseded runs with a
  `-not-used` suffix. `murf-finch-20261104/` and `rime-stt-20261105/` are examples.
- The frozen inputs a new run needs are there too. Restore them to these paths under
  `ck-stt/`:

  | Bench path | Archive path (under `stt-bench-runs/`) |
  | --- | --- |
  | `datasets/pipecat-stt-benchmark/` | `datasets/pipecat-stt-benchmark/` |
  | `datasets/private-turns-v1/` | `datasets/private-turns-v1/` |
  | `reports/assemblyai-private-20260914/dataset/` | `assemblyai-private-20260914/dataset/` |
  | `workspaces/private-longform-recovery-v2/` | `datasets/private-longform-recovery-v2/` |
  | `reports/vercel-models/preparation.json` | `vercel-models/preparation.json` |

  The archive has no FLEURS audio, only its manifests, so the offline tests that
  read FLEURS clips fail without them.
- Every Claude workspace can read and write it through its EC2 instance role or AWS
  SSO (vocera.backend `deployment/claude_workspaces/README.md`, "Shared workspace S3
  buckets"). Provider keys in a dotenv file are not enough: leave `AWS_ACCESS_KEY_ID`
  and `AWS_SECRET_ACCESS_KEY` unset so the instance role is used. Workspaces have no
  AWS CLI; `uv run --no-project --with boto3 python` works.
- Private audio and transcripts are internal-only: never publish them or commit them.

## Development

```sh
uv run --locked pytest -q
```

Some integration tests need the locally supplied FLEURS audio. Protocol tests use
fixtures and local WebSocket servers, so they can run without provider credentials.

The main code lives in [src/stt_bench](src/stt_bench): preparation freezes inputs,
adapters capture timestamped responses, scoring replays those responses, and
reporting assembles metrics and coverage. The [script guide](scripts/README.md) describes the additional launch and reporting
tools. Regression tests live in [tests](tests).
