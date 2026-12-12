# TTS component bench

A text-to-speech service measured at its own interface: text in, timestamped
audio chunks out. Transport, trunk, codec and telephony platform are out of the
benchmark. The unit measured is **"provider model under configuration X"**, and
every number is recomputable from the audio and the per-chunk arrival times each
cell writes to disk.

Methodology version: `tts/0.1`. Corpus version: `0.1.0`.

## What it measures

A voice agent feeds the service text as an LLM produces it, plays the audio the
instant it arrives, cuts it off when the caller interrupts, and has to say
phone numbers, confirmation codes and dollar amounts correctly. One latency
figure for a whole sentence answers none of that. This bench measures the
things an agent depends on:

| # | metric | what it answers |
|---|---|---|
| 1 | **TTFA** | how long a listener waits for the first *audible* sample: round-trip to the first chunk plus the silence inside the stream before speech |
| 2 | **streamed-input TTFA** | with words arriving at an LLM's cadence, how long from the first word, and how long from the last one; whether speech began before the text ended |
| 3 | **playout margin / underruns / stall** | once speech starts, does the stream keep up with a player consuming at exactly realtime |
| 4 | **cancel latency** | after a stop request, when the last chunk lands and how much audio arrived after the request; on each long item, five times |
| 5 | **continuation consistency** | one utterance sent whole versus as sentence frames with pauses: duration and onset deltas, both recordings kept for transcript comparison |
| 6 | **determinism** | the same text twice: byte-identical or not, duration and TTFA deltas |
| 7 | **tail under load** | N concurrent one-shots on N connections under one key |
| 8 | **round-trip WER, digit and span accuracy**, per cohort | did the words, the digits, and each labelled hard part survive; scored offline |
| 9 | **telephony-native output** | capability metadata: does the service emit 8 kHz mu-law itself |

## Conventions, stated once

**t0 is the first text frame.** Connecting, authenticating and any per-context
setup frame happen before it. What each protocol excludes is recorded on the
adapter (`setup_excluded`) and printed in every report header. A cold
connection is not a service property and is not measured.

**Arrival is the anchor.** A chunk that arrives at `t` is playable from `t`;
sample `k` within it is heard at `t + k/rate`. A provider that batches a
sentence into one frame is later for the listener and is scored later.

**Leading silence is measured by a fixed rule**: the first 10 ms window whose
DC-removed RMS exceeds 1% of full scale, at 1 ms hops. A fixed threshold is
comparable across providers in a way an adaptive one is not. An adaptive
detector is run on the same audio and published beside it as a second opinion
(`leading_silence_adaptive_ms`), so a disagreement is visible in the row.

**The playout clock starts at the first audible sample**, not at the request.
Starting it at the request would count generation latency as underrun, which
TTFA already reports.

**Every run names where it ran from.** Each first-audio number contains one
network round trip, so rows compare only when measured from the same place. A
real provider needs `--site` (or `TTS_BENCH_SITE`), a label such as
`aws-us-east-1`; each session also records the provider endpoint's resolved
addresses and the TCP connect time to it.

**An account refusal measures nothing.** An error that names a key, a
balance, a quota or a rate limit voids the cell rather than failing it, so a
resume runs it again once the account is fixed. Any other error on a request
the account was allowed to make is a failure of the service.

**A new connection per cell, opened before t0.** The handshake is never in a
timing, and no cell's number depends on what the previous cell did to the socket. The `repeat` probe measures the warm
second synthesis explicitly.

**Exclusions are declared, not discovered.** A probe names the features it
needs (`streamed_input`, `cancel`, `continuation`); an adapter that lacks one
publishes the cell as an exclusion with the reason and never connects.

**The transcription instrument is not the subject.** Scoring is a separate
offline pass (`bin/score-tts.py`) so the instrument can change without
re-running the provider. Two instruments run where two credentials exist; a row
on which they disagree by more than 10 points of WER is flagged, never averaged.
The instrument's own error on human speech with verified transcripts (the
*instrument floor*, `--floor`) is measured with the same normaliser and quoted
beside any WER.

**Either rendering is correct.** Every corpus item carries a `spoken_reference`
(the text written as it should sound). A transcript is scored against both the
text and the spoken form after one pinned normaliser, and the better match is
kept. Identifiers compare by their letters and digits however they were split;
digit sequences are checked separately because a task depends on them.

## Corpus

104 items in 21 cohorts (`tts_bench/corpus.py`, version 0.3.0): prose,
currency, datetime, phone, alnum, spelled, contact, names, repair, units,
questions, long, paragraph, heteronym, abbrev, symbols, terms, numbers, tech,
worded, dense. Production-shaped, invented values, published. A later corpus
version re-measures only the items it changed or added: the new run amends the
earlier one at export (`bin/export-website.py summarize --amend`). The summaries behind the
published page are in `results/published/`, with the runs each came from and
the command that rebuilds the website's data from them.

- **paragraph**: four agent turns of 470–510 characters, the prompt length
  throughput is usually timed on, and a test of stability over a long utterance.
  Waits scale with text length (0.15 s per character, never under 30 s).
- **Spans.** Items in the normalization cohorts label each hard part with one
  of four categories (term, context, sequence, shorthand) and the readings that
  count as right. A span is scored from the transcript after the WER
  normaliser; a code or phone number is checked digit by digit, because the
  normaliser folds numbers. A span whose right reading a transcript cannot show
  (a heteronym, an acronym said as a word) is labelled for a listener and never
  scored from text; the report counts those separately.
 Reported per cohort, never
pooled into one number; the prose cohort is the baseline the others are read
against. Any corpus in the same JSON shape runs through the identical probes
(`--corpus path/to/corpus.json`), which is how the hidden holdout and the
external grounding set are run.

## Naturalness

Transcribers say whether the words came through, not how the voice sounds.
`bin/score-naturalness.py <run>...` scores every one-shot recording with a
listener model, UTMOS (`utmos22_strong`, the VoiceMOS 2022 model, MIT code
and weights, fetched through torch.hub at a pinned tag), which predicts the
1–5 mean opinion score listeners give synthetic speech. Each score is
journalled to `naturalness.jsonl` in the run, so the export reads it without
the model, and an amendment run joins cell by cell. It needs torch, which the
harness and the sandbox do not: `requirements-naturalness.txt` builds the
separate environment. The site shows it as a model's estimate of a listening
test, never as a measurement.

## Grounding

`bin/fetch-tts-grounding.py` fetches two public sets at run time (nothing is
vendored):

- **Instrument floor**: human read speech with verified transcripts
  (LibriSpeech test-clean, CC BY 4.0). Scored with `bin/score-tts.py --floor`,
  it gives each transcription instrument's own error rate under the same
  normaliser. A TTS WER is read relative to this.
- **External hard cases**: English seed prompts from an independently authored,
  openly licensed TTS evaluation set (`--external-dataset`), its "Complex
  Pronunciation" and "Questions" categories, written in this bench's corpus
  shape. Running
  the identical probes on an independently authored set is how the in-house
  cohorts are checked for authoring bias.

## Providers

| key | models (lineup) | protocol | streamed input | cancel | continuation | native 8 kHz mu-law | notes |
|---|---|---|---|---|---|---|---|
| `cartesia` | `sonic-3.6`, `sonic-3.5` | websocket, `context_id` | yes | `cancel` | yes | yes | |
| `elevenlabs` | `eleven_flash_v2_5` | websocket, multi-context | yes | `close_context` | yes | yes | option `auto_mode=true\|false` (default false: generate on flush) |
| `elevenlabs-dialogue` | `eleven_v3_conversational` | websocket, text-to-dialogue | no | no | no | no | whole text in one flushed frame; the endpoint rejects partial text once it starts generating on its own |
| `elevenlabs-dialogue-multi` | `eleven_v4_turbo`, `eleven_v4` | websocket, multi-context text-to-dialogue | yes | `close_context` | yes | no | v4 is served only on the text-to-dialogue endpoints; `close_context` flushes before closing, so the cancel probe measures the audio that still arrives; run with `apply_text_normalization=on` (ElevenLabs' number and abbreviation normalizer), as ElevenLabs recommends for v4 |
| `deepgram` | `aura-2-thalia-en` | websocket `/v1/speak`, one utterance at a time | yes | `Clear` | yes | yes | the voice is the model string |
| `deepgram-flux` | `flux-haley-en` | websocket `/v2/speak`, one utterance at a time | yes | `Interrupt` | yes | yes | `SpeechMetadata` ends a turn; the early `Flushed` does not |
| `openai` | `gpt-4o-mini-tts` | HTTP streaming | no | no | no | no | whole text per request |
| `gemini` | `gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`, `gemini-3.1-flash-tts-preview` | HTTP server-sent events | no | no | no | no | whole text per request; audio arrives in parts |
| `inworld` | `inworld-tts-2-flash` | websocket, `contextId` | yes | no | yes | yes | `close_context` speaks what was already sent before closing, so it is not a cancel |
| `gradium` | `default` | websocket, `client_req_id` | yes | no | yes | yes | setup/ready before t0; text frames share one utterance, split on whitespace with punctuation attached; `<flush>` forces generation; no cancel message |
| `rime` | `coda`, `mistv3` | websocket `/ws3`, JSON, sequential contexts | yes | no | yes | yes | `segment=never`: concatenated text waits for finish/flush; `done` ends that batch; `clear` only drops unsubmitted text; Coda replaces retired Arcana |
| `murf` | `falcon-2.1` | websocket `/v1/speech/stream-input`, named contexts | yes | `clear` | yes | no | 24 kHz PCM; per-context `voice_config` is sent before t0, with the style name the voice's catalog entry lists (`Conversational` for Judith; option `style`); clear drops queued audio but cannot retract audio already received by the player; Falcon's documented predictive-chunking default is `strict` |
| `fish-audio` | `s2.1-pro`, `drama-3-preview` | websocket, MessagePack, one utterance per socket | yes | no | yes | no | start before t0; `latency=balanced` (option); `language` and `normalize` sent only when the run names them; previous audio conditions later chunks; `flush` forces generation; `stop` drains input, `finish` ends output and closes; repeat reconnects before t0 |
| `fish-audio-http` | none: a run names its model and voice | HTTP streaming, `POST /v1/tts` | no | no | no | no | whole text per request; model header, voice as `reference_id`, raw PCM at the run's rate; `latency=balanced` unless the run names it; `language` and `normalize` sent only when the run names them; pre-warm `GET /model/<voice>` |
| `hume` | `octave-2` | websocket, input streaming | yes | no | yes | no | Octave 2 (preview); voice from the library by id; one utterance per socket, `close` ends it and the server closes the socket; 48 kHz PCM only, so the lineup names the rate |
| `xai` | `grok-tts` | websocket, one utterance at a time | yes | `text.clear` | yes | yes | voice fixed per socket; the API has no model parameter |
| `smallest` | `lightning_v3.1_pro` | websocket, `context_id` continuation | yes | no | yes | no | no end-of-utterance message: a context ends when its stream goes quiet; `cancel_request` drops only unreleased text |
| `soniox` | `tts-rt-v2` | websocket, one stream per context | yes | `cancel` | yes | yes | |
| `deepinfra` | `Qwen/Qwen3-TTS` | HTTP streaming (OpenAI-compatible) | no | no | no | no | whole text per request; any model DeepInfra hosts on this endpoint is a lineup entry |
| `azure-speech` | `MAI-Voice-2.1-Flash`, `MAI-Voice-2.1` | HTTP streaming, SSML | no | no | no | yes | whole text per request; the model is the voice name's suffix (`en-US-Harper:MAI-Voice-2.1-Flash`); the region is the host, option `region` (default `eastus2`) |
| `assemblyai` | `assemblyai-tts-1-1`, `assemblyai-tts-1` | HTTP streaming (OpenAI-compatible) | no | no | no | no | whole text per request; the voice is `voice_id` (Audrey), and OpenAI's `voice` is left out |
| `assemblyai-streaming` | `assemblyai-tts-1-1`, `assemblyai-tts-1` | websocket, one utterance at a time | yes | `Cancel` | yes | yes | session configured in the URL, `Begin` before t0; `Flush` ends the utterance; new sessions per minute are limited per account |
| `heygen` | `heygen-voice-1-turbo`, `heygen-voice-1` | HTTP streaming, raw PCM | no | no | no | yes | whole text per request; `language` always sent (`en`, option `language`); the voice is read and must be `ACTIVE` before t0; cells wait to stay under 30 requests a minute (option `requests_per_minute`); the same text gives byte-identical audio; Turbo Free is left out (shared capacity, no latency guarantee) |
| `heygen-streaming` | `heygen-voice-1-turbo`, `heygen-voice-1` | websocket, multi-context | yes | `close_context` | yes | no | the frames of ElevenLabs' multi-context socket; `close_context` lets audio already flushed finish, so the cancel probe measures what still arrives; `language` always sent (`en`, option `language`); option `auto_mode=true\|false` (default false, HeyGen's: generate on flush or at 120 buffered characters); handshakes and contexts count toward the same 30 requests a minute as the HTTP endpoint, so cells wait before t0 (option `requests_per_minute`); Turbo Free is left out |
| `speechify` | `simba-3.5`, `simba-3.2`, `simba-3.0` | websocket, text input, one utterance per session | yes | no | yes | yes | settings ride the upgrade URL; a sentence is spoken once its closing punctuation and a space arrive; `input.close` speaks the rest and ends the session with `speech.done`; repeat reconnects before t0 |
| `speechify-http` | `simba-3.5`, `simba-3.2`, `simba-3.0` | HTTP streaming | no | no | no | yes | `POST /v1/audio/stream`, the endpoint Speechify asked us to time; whole text per request, raw PCM back; a chunk that ends inside a sample is held for the next |
| `mistral-realtime` | `voxtral-mini-tts-3-0` | websocket, one generation at a time | yes | no | yes | no | `session.update` before t0, its echo checked; `input_text.flush` ends the utterance (`speech.audio.done`); `pcm` arrives as 32-bit float and is converted to 16-bit; option `streaming_mode` (default `responsive`); the US host `api.us.mistral.ai`, option `region` (default `us`, `global` for `api.mistral.ai`) |
| `boson-live` | `higgs-tts-3`, `higgs-tts-3.1` | websocket `/v1/audio/speech/live`, one turn at a time | yes | `cancel` | yes | no | `start` (model, voice, `normalize`, `language`) and its `started` reply before t0; an unknown voice is not refused there but fails at the first turn (`internal_error`, close 1011); `flush` ends a turn (`flushed`), `cancel` is answered by `cancelled`; 24 kHz PCM, an odd byte carried between events; the server paces audio at playback speed once the client holds 1 s of it; options `normalize` (default `true`) and `language` (ISO 639-3, default `eng`), as Boson asked |
| `spero` | `spero-v1` | HTTP streaming (OpenAI-compatible, `stream: true`) | no | no | no | yes | whole text per request, raw 24 kHz PCM as it is synthesised; `normalize: true` as Spero suggested (option `normalize`, sent only when set; a stream over 600 characters once normalized is void with Spero's reason); voice `spero-f1`, the one that streams (`spero-m1` is files only: option `stream=false`, whose first audio is the whole render, not a streaming latency); the voice is checked against `/v1/voices` before t0; a chunk that ends inside a sample is held for the next |

Each model runs with one fixed voice, set in the registry: a female US English
stock voice from that provider. `--all-models` runs the whole lineup of a
provider, one run per model. Adapters are keyed by wire protocol, so adding a
model on a known protocol is a registry entry. Pending protocols are listed in
`tts_bench/registry.PENDING`.

## Running

Run every command from `tts-bench/`, with Python 3.12 or 3.13 and `uv`. Keys are
read from the environment or from a dotenv file passed with `--env`; see
`.env.example` for the names.

```bash
uv sync --locked
export TTS_BENCH_SITE=aws-us-east-1                                                  # where this client runs
uv run --locked bin/run-tts.py --provider elevenlabs --suite latency --repeats 3     # ELEVENLABS_API_KEY
uv run --locked bin/run-tts.py --provider cartesia --suite streaming --cohort phone   # CARTESIA_API_KEY
uv run --locked bin/run-tts.py --provider deepgram --probe cancel --probe concurrency
uv run --locked bin/run-tts.py --provider gemini --all-models --suite latency         # one run per lineup model
uv run --locked bin/run-tts.py --provider elevenlabs --probe streamed_input --option auto_mode=true
uv run --locked bin/score-tts.py <run> --instrument deepgram --instrument openai-whisper
uv run --locked python -m tts_bench.report <run>
uv run --locked bin/run-tts.py --resume <run> --env .env                               # finish an interrupted run
uv run --locked pytest                                                                # no provider requests
```

Suites: `smoke`, `latency` (one_shot, repeat), `streaming` (streamed_input at
30 and 10 words/s, continuation), `interaction` (cancel at 300 and 1000 ms),
`load` (concurrency 8), `full` (every probe except `load`: concurrency measured the
account's limits more than the model, and was 65% of a run's requests). Every run starts with the **sentinel**: three
one-shots of one fixed prose item, published beside the results and never
folded in. Its spread across runs is the noise a ranking gap has to exceed. Before
the first cell of every session, fresh or resumed, one **warm-up** request synthesises a
sentence outside the corpus and is never scored: a provider's first request after an idle
period can pay one-off setup (a key check, loading) that no later request pays. Its time to
first chunk is logged as `warm_up` in `progress.jsonl`.

## Running a campaign on Vercel Sandbox

A campaign is measured from one place: every provider's sandbox runs in the
configured region (`config/sandbox.json`, iad1), and each run records it as
its site. The launcher needs an installed `@vercel/sandbox` package
(`VERCEL_SANDBOX_SDK_DIR`) and a Vercel CLI login.

```bash
node scripts/sandbox.mjs plan --label campaign-a                              # groups, models, hosts; no remote calls
node scripts/sandbox.mjs prepare --live                                       # snapshot this pushed commit after its tests pass there
node scripts/sandbox.mjs launch --live --label campaign-a --env <dotenv>      # every group in parallel
node scripts/sandbox.mjs status --label campaign-a
node scripts/sandbox.mjs launch --live --label <label> --env <dotenv> \
  --providers fish-audio-http --model <model> --voice <id> --option latency=low  # a model outside the lineup
```

A model outside the lineup (one not yet released, say) is named at launch with
`--model`, for one provider, so its name is never committed; `--option` sets
the run's adapter options, which the run records. Give each voice its own label.

- **One sandbox per account.** Protocols that share a key (a provider's second
  endpoint) share its rate limits, so their models run in sequence in one
  sandbox; different accounts run in parallel.
- **Nothing but the provider.** A sandbox reaches only its provider's hosts and
  the two transcribers. Keys travel in the per-command environment, never in a
  file or an argument. The allow-list proxy answers the TCP connection itself,
  so a run's recorded connect time there is the proxy's; the first-chunk round
  trip was unchanged with and without it.
- **Repeatable.** Each model runs through `bin/campaign-model.py`, which
  resumes the model's run if it exists, retries account refusals once, scores,
  archives to FLAC, verifies and packs. Re-running `launch` re-attaches to a
  command still running or dispatches it again. A run is marked collected only
  after its archive checksum and its manifest verify locally.

## Where runs live

Runs are written to one store: the directory in `TTS_BENCH_STORE`, or
`data/runs/` in this subproject when it is unset. Point the variable outside
any checkout, so deleting a working copy never deletes a measurement.

Finished runs are archived in `s3://cet-sbx-aps1-workspaces-shared-s3-bucket/tts-bench-runs/`,
one folder per run as in the store; the speech-to-text README ("Archiving runs") covers
access from a Claude workspace.

- **Resume.** Each cell is written under `.partial/` and moved into place only
  when complete, then appended to `cells.jsonl`. A killed run keeps every
  finished cell. `--resume <run>` rebuilds the run's own plan, corpus and
  configuration and runs only what has no usable record: missing cells, and
  voids other than declared exclusions (a provider refusal, a harness error). A fail verdict is a measurement and is
  kept. A re-run cell's earlier attempt moves to `superseded/`. A resume on
  different code is refused unless `--allow-harness-change` is given, and each
  session's code is recorded in `sessions.jsonl`.
- **Moving a run.** Every recorded path is relative to the run directory, so a
  run can be copied anywhere and still reported and rescored.
- **Integrity.** `MANIFEST.sha256` (in `sha256sum -c` format) covers every file
  and is rewritten by each tool that changes the run on purpose.

```bash
uv run --locked bin/tts-store.py list                # every run in the store, finished or not
uv run --locked bin/tts-store.py verify <run>        # recheck the manifest; non-zero exit on any problem
uv run --locked bin/tts-store.py archive <run>       # WAV to FLAC, kept only if the samples are identical
uv run --locked bin/tts-store.py index <run>         # a markdown row for a run index kept elsewhere
```

## What a run writes

```
<store>/<run>/
  provenance.json         provider, model, voice, options, capabilities, corpus and methodology versions, harness commit
  plan.json               every planned cell, sentinel first, and the fingerprint a resume must match
  corpus.json             the items this run was planned from
  sessions.jsonl          one line per session: code, patch hash, site and endpoint distance, cells kept and to run
  cells.jsonl             one line per finished cell attempt (appended as it happens; the last attempt wins)
  summary.json            counts, rewritten after every cell
  run.log                 one line per cell start and end with its headline number, plus a heartbeat every minute
  progress.jsonl          the same as data: status, error class, the provider frames before a failure, counts, ETA
  MANIFEST.sha256         a checksum of every file
  archive.json            after archiving: each FLAC's original WAV hash and sample hash
  superseded/             earlier attempts of re-run cells
  transcripts.jsonl       every transcript as it returned, per instrument; a scoring pass asks only for what is missing
  scores.jsonl            offline transcription scores, one per cell (after bin/score-tts.py)
  report.md / report.json
  <probe>/<item>/rN/
    audio-<context>.wav   every synthesised utterance, at the provider's native rate (.flac once archived)
    syntheses.json        per context: t0, every text frame, first/last chunk, cancel, done, and the per-chunk arrival timeline
    events.jsonl          the normalised event log
    raw.jsonl             every provider frame, audio payloads elided to their size
    cell.json             the self-contained record: identity, text and spoken reference, capabilities, result, error, environment
```

## Statistics

Per probe variant × cohort: P50 with a clustered bootstrap interval (2000
draws, seed 7) and P90; P95/P99 withheld under n=30; pass rates with intervals;
voids tallied by class with exclusions listed first. Word error is pooled per
cohort (sum of errors over sum of reference words) per instrument, with the
digit-match rate beside it. No composite score, no cross-cohort mean.

## Not in this bench

A naturalness rating: at a small sample, a preference score would be noise,
and if naturalness is wanted later the honest form is an expert-rated
pass on this corpus reported as a cohort pass rate with the rater count. A
single "best TTS" score. Anything below the service interface.
