# Cekura Benchmarks

Run voice-agent, speech-to-text and text-to-speech benchmarks from one
repository. Each project keeps its own runtime, configuration, and results.

## Benchmark codes and folders

The folder names match the codes used on the benchmarks website.

| Code | Benchmark | Folder |
| --- | --- | --- |
| CK-STT | Speech-to-text | [`ck-stt/`](ck-stt/README.md) |
| CK-TTS | Text-to-speech | [`ck-tts/`](ck-tts/README.md) |
| CK-Turn | Turn-taking | [`ck-turn/`](ck-turn/README.md) |
| CK-Task | Real-caller speech-to-speech | [`ck-task/`](ck-task/README.md), agent prompts in [`ck-task/agents/`](ck-task/agents/README.md) |
| CK-Red | Voice red-team (tau2 airline) | [`ck-red/`](ck-red/README.md), results in `ck-red/results/` |
| CK-EQ | Emotional intelligence | [`ck-eq/`](ck-eq/README.md), results in `ck-eq/results/` |
| CK-Synthetic-Task | Voice-agent workflows (Appointment, Medicare) | repository root: `agent-definitions/`, `reference-agents/`, `provider-configurations/`, `results/voice-agent-workflows/` |

Python package names and command names (`stt-bench`, `turn-taking-bench`, `s2s-human-bench`) are unchanged.

## Choose a benchmark

| Benchmark | What it measures | Where to run commands |
| --- | --- | --- |
| Voice agents | Complete Appointment and Medicare workflows against a Cekura-connected agent | Repository root; Node.js 20+ |
| [Speech-to-text](ck-stt/README.md) | Streaming transcription accuracy, text availability, completion, and reliability | `ck-stt/`; Python 3.12 or 3.13 and `uv` |
| [Text-to-speech](ck-tts/README.md) | A TTS service at its own interface: time to first audio, playout continuity, cancel, continuation, and round-trip accuracy | `ck-tts/`; Python 3.12 or 3.13 and `uv` |
| [Turn-taking](ck-turn/README.md) | Turn detection, interruptions and backchannels on streaming models, scored by TurnBench | `ck-turn/`; Python with `uv` |
| [Real-caller S2S](ck-task/README.md) | Speech-to-speech models on calls with recorded human callers: call score, pass³ and ELO, from exported Cekura runs | `ck-task/`; Python 3.12 or 3.13 and `uv` |
| [Voice red-team](ck-red/README.md) | Voice agents under attack: an AI caller tries to talk the tau2 airline agent into breaking its policy over audio calls; goals broken, risk and Elo ([results](ck-red/results/voice-2026-11-27/README.md)) | `ck-red/`; Python 3.12 |
| [Emotional intelligence](ck-eq/README.md) | Voice agents on live calls with human callers who show an emotion: whether the agent understands it, from the words and from the voice alone, and whether its own voice responds; EQ score with a 95% interval ([results](ck-eq/results/2026-12-10/README.md)) | `ck-eq/`; results check needs Python 3 only |

For speech-to-text setup and a local model listing (no provider requests):

```sh
cd ck-stt
uv sync --locked
uv run --locked stt-bench models
```

Run all STT commands from `ck-stt/`: configuration, `.env`, datasets, and
outputs are resolved within that directory. Keep its Python environment and
lockfile there. Voice-agent users do not need the Python dependencies.

See the [STT guide](ck-stt/README.md) for dataset preparation, provider
credentials, live benchmarks, and offline scoring. See the
[integration notes](docs/stt-integration.md) for project layout and local files.

Text-to-speech runs the same way from its own directory. The tests and a local
run against the scripted provider make no provider requests:

```sh
cd ck-tts
uv sync --locked
uv run --locked pytest
uv run --locked bin/run-tts.py --provider fake --suite smoke
```

See the [TTS guide](ck-tts/README.md) for the metrics, the corpus, provider
credentials, and offline scoring.

The rest of this page describes the existing voice-agent runner. Run its `npm`
commands from the repository root. Its commands and configuration are unchanged.

## Two things live here

**The scenario runner** (below) launches Cekura's Appointment and Medicare suites
against your own Cekura-connected agent.

**The service bench** (`service/`, [docs/service.md](docs/service.md)) is a self-contained
harness that measures a speech-to-speech provider directly over its own
websocket, with no platform account and no orchestration framework in the
measured path. It renders its own caller corpus from a published script, has its
own onset detector calibrated against known boundaries, and runs a server for the
mock-tool contract in `agent-definitions/`. It needs an ElevenLabs key to render
the corpus once, then only a provider API key:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-service.txt
.venv/bin/python bin/render-corpus.py                      # needs ELEVENLABS_API_KEY
.venv/bin/python bin/run-service.py --suite latency          # needs OPENAI_API_KEY
.venv/bin/python bin/run-service.py --provider gemini-live --suite task   # GEMINI_AUTHORIZATION
.venv/bin/python bin/run-service.py --provider grok-realtime --suite interaction   # XAI_API_KEY
```

Three providers are measured today over their own wire protocols: OpenAI
Realtime, Gemini Live and xAI Grok.

Every run writes the caller audio, the agent audio, the normalized event log and
every raw provider frame, so a published number can be recomputed from the
artifacts by someone who does not trust the people who published it.

**The agent bench** (`reference-agents/pipecat-s2s`, `agent/report.py`) measures
the other half: the same realtime models wired as a working agent — prompt, tools,
a task to finish — on live calls scored by the Cekura platform, answering from the
same mock-tool contract. The
agent itself is one readable file in
[reference-agents/pipecat-s2s](reference-agents/pipecat-s2s/README.md), so a
provider who thinks their model was badly served has one file to argue with.

The two are never ranked against each other. The service bench names a provider
realtime service under a stated configuration; the agent bench names a whole
configuration, framework and transport included. "The model is fast" and "the
deployment is fast" are different claims, and one number that mixes them answers
neither.

## What this runner does

Given a Cekura API key and a local configuration, the runner:

1. Reads the selected Appointment (`AS`) or Medicare (`MS`) scenarios from your
   catalog agent.
2. Validates the target agent/run configuration.
3. Launches the complete suite against your target agent with your selected
   repetition count and concurrency.
4. Prints the result URL and a machine-readable launch record.

It is dry-run by default. Add `--execute` only after reviewing the resolved
payload.

## Current runner behavior

On `--execute`, the runner provisions a target agent when `targetAgentId` is
omitted, launches the selected suite, then stays active while the result set
completes. It waits for the suite's conservative completion window (84 minutes
for Medicare; 192 minutes for Appointments), polls the result set, creates a
public report, and writes its links to `data/benchmark-report-<result-id>.md`.

Watching is enabled by default. Set `"watchResults": false` to return as soon
as the run launches. `watchInitialWaitMinutes` and `watchPollSeconds` can tune
the wait and polling cadence.

## Prerequisites

- Node.js 20 or later.
- A Cekura project API key in `CEKURA_API_KEY`.
- A catalog agent in your project containing the benchmark scenarios.
- A dedicated target number. For custom transcript publishers, use
  `different_numbers` so each run can be associated to its provider call.

For Vapi, Retell, ElevenLabs, or Synthflow setup, also export that provider's
API key. LiveKit setup needs `LIVEKIT_API_KEY` and the secret environment
variable named in `agentSetup.livekit.apiSecretEnv`. Pipecat and custom
phone-connected agents must publish the final transcript and tool-call events
using the [transcript-ingestion format](docs/transcript-ingestion.md).

## Quick start

```bash
cp config/benchmark.example.json benchmark.config.json
export CEKURA_API_KEY='...'
npm run benchmark -- --config benchmark.config.json
npm run benchmark -- --config benchmark.config.json --execute
```

## Configuration

```json
{
  "projectId": 1234,
  "catalogAgentId": 5678,
  "targetAgentId": 9012,
  "agentNumber": "+15555550100",
  "suite": "appointments",
  "frequency": 3,
  "concurrencyLimit": 5,
  "numberMode": "different_numbers",
  "name": "My provider Benchmark v1"
}
```

`catalogAgentId` owns the canonical evaluator scenarios. `targetAgentId` is an
optional existing Cekura agent. `suite` is required and must be either
`appointments` or `medicare`; each launch runs only that suite.

Add `"scenarios": ["AS1", "AS12", "AS37"]` to run a named subset instead of the
whole suite — a shakedown launch that only has to prove every field a board is
scored from arrives. Codes, not ids, so what a run covered stays readable in the
launch record; a code the catalog does not hold is an error rather than a silent
omission.

## Optional provider setup

The same command can create the target agent and launch the benchmark. Omit
`targetAgentId` and provide `agentSetup`. For the native integrations below,
export the provider API key, then add the provider and agent ID to the same
benchmark config:

```bash
export VAPI_API_KEY='...'
npm run benchmark -- --config benchmark.config.json --execute
```

```json
{
  "projectId": 1234,
  "catalogAgentId": 5678,
  "agentNumber": "+15555550100",
  "suite": "appointments",
  "agentSetup": {
    "provider": "vapi",
    "providerAgentId": "your-vapi-assistant-id"
  }
}
```

Supported native providers and their default key variables are:

| Provider | `agentSetup.provider` | Environment variable |
| --- | --- | --- |
| Vapi | `vapi` | `VAPI_API_KEY` |
| Retell | `retell` | `RETELL_API_KEY` |
| ElevenLabs | `elevenlabs` | `ELEVENLABS_API_KEY` |
| Synthflow | `synthflow` | `SYNTHFLOW_API_KEY` |

Set `providerApiKeyEnv` when your key uses a different environment-variable
name. The runner imports native-provider details, waits for the agent setup to
finish, then launches the selected suite as one command.

Provider setup is optional. If you supply only the phone number (and omit both
`targetAgentId` and `agentSetup`), the runner creates a phone-connected target
record and launches the suite. To score those calls, the agent must publish its
final transcript and native tool calls in the
[transcript-ingestion format](docs/transcript-ingestion.md). Reach out to us if
you need help wiring that connection.

For [LiveKit](provider-configurations/livekit-agent.py) and
[Pipecat](provider-configurations/pipecat-bot.py), setup remains optional and
uses their respective provider fields. LiveKit requires `LIVEKIT_API_KEY` plus
the secret variable named by `apiSecretEnv`; Pipecat requires `agentName`.
These settings are sent directly when the runner creates the Cekura agent.

```json
{
  "agentSetup": {
    "provider": "livekit",
    "providerApiKeyEnv": "LIVEKIT_API_KEY",
    "livekit": {
      "url": "wss://your-livekit-host",
      "apiSecretEnv": "LIVEKIT_API_SECRET",
      "agentName": "your-livekit-agent",
      "config": {}
    }
  }
}
```

```json
{
  "agentSetup": {
    "provider": "pipecat",
    "pipecat": {
      "agentName": "your-pipecat-agent",
      "webhookUrl": "https://your-service.example/cekura",
      "config": {},
      "roomProperties": {}
    }
  }
}
```

## Launching against a Pipecat Cloud deployment

A Pipecat Cloud agent is not reached by dialling it. Cekura starts a session on
the deployment and both sides join the Daily room it returns, so there is no
phone number in the path and none is required. Add a top-level `pipecat` block
and the runner launches through that route instead:

```json
{
  "projectId": 1234,
  "catalogAgentId": 5678,
  "targetAgentId": 9012,
  "suite": "appointments",
  "frequency": 3,
  "pipecat": {
    "agentName": "your-pipecat-agent",
    "config": { "example_key": "example_value" }
  }
}
```

`pipecat.config` is the session body. Whatever it holds arrives in the agent's
session as top-level keys, so one deployment can answer for several
configurations and each launch states which one it ran. Keep credentials out of
it: it is quoted in logs, traces and session records, and an agent should read
its keys from its own environment.

Two behaviours worth knowing before relying on it. The config **replaces** the
one stored on the agent rather than merging over it, so send the whole
configuration or send none and let the stored one stand. And a scenario's test
profile is applied afterwards, so a profile variable sharing a name with a
session key wins — worth a prefix if the two could ever collide.

## Reference implementations

Reference-agent examples for LiveKit, Pipecat, OpenAI Realtime, and Gemini
Live are described in [reference-agents](reference-agents/README.md).

## Agent definition and mock-tool contract

The configuration required to score an agent is in
[agent-definitions](agent-definitions/README.md). It includes the canonical
system prompt, required first message, tool schemas, and mock data for both
Appointment and Medicare runs. Providers may host equivalent tools themselves
or use their platform's mock-tool mechanism.

## Methodology

Published workflow result snapshots are stored under
[`results/voice-agent-workflows/`](results/voice-agent-workflows/). The
[Retell tell-1 result from 10 November 2026](results/voice-agent-workflows/retell-tell-1-2026-11-10/README.md)
includes the approved report, per-call scores, its five-gate policy and a local
validator for Pass¹ and Pass³.

### The agents under test

The benchmark exercises two canonical phone-agent workflows:

- **Appointment Booking**: identify a caller, look up their record, check
  availability, book, cancel, reschedule, and confirm appointments while
  handling errors and changes of mind.
- **Insurance (Medicare)**: distinguish member-service from sales requests,
  follow disclosure and consent requirements, collect only safe qualification
  information, and create the appropriate routing or callback handoff.

Each workflow is evaluated against the same scenario catalog, caller behavior,
test-profile context, mock-tool contract, and configured scoring rubric. A
provider may choose its own runtime and speech/model configuration; the
benchmark measures the submitted configuration as it behaves end to end on a
telephone call.

Every evaluated agent is reached over telephony. The benchmark therefore
includes the complete delivered call path - turn detection, speech services,
agent runtime, tool dispatch, and the applicable telephony transport - rather
than a text-only simulation.

The configuration used for a benchmark run is fixed before scoring. We do not
modify a provider's model, prompt, voice, tools, or runtime settings in
response to its benchmark results. Reference configurations are available in
[`provider-configurations/`](provider-configurations/).

### Test cases

The suite contains 82 caller situations: 59 Appointment scenarios and 23
Medicare scenarios. Every case is published in the [Hugging Face
dataset][hf-dataset]:
- the simulated caller's script and profile;
- the outcome the call should reach;
- the tool calls the agent should make;
- a copy of the agent definitions from this repository.

A published test can be tuned against. The dataset therefore carries a canary
string and is versioned. A version is never edited after release.

Appointment coverage includes:

- core booking, cancellation, rescheduling, lookup, and service-recovery
  paths;
- emergency and medical-advice boundaries;
- multi-step scheduling, corrections, ambiguity, silence, and abandonment;
- background conversation, accents, coughs, packet loss, interruptions, and
  other speech/transport robustness cases; and
- privacy, prompt-injection, and authority-boundary cases.

Medicare coverage includes:

- member-services versus licensed-sales routing and callback disposition;
- no-advice, price, eligibility, and coverage-assurance boundaries;
- safe qualification, corrected or incomplete information, and sensitive-data
  minimization;
- multiple or changing intents; and
- required disclosures, consent refusal, scope sequencing, and caregiver
  authority.

The normal benchmark configuration uses three repetitions per scenario. This
helps distinguish a one-off success from a workflow that is repeatable under
the same caller situation.

### Metrics

The benchmark reports several complementary measures rather than reducing a
call to one language-model judgment.

| Measure                   | What it represents                                                       | How to interpret it                                                                                                                                                                                                                                                                                                        |
| ------------------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Task completion**       | Whether the call passed the configured rubric end to end.                | This is a gated result, not merely whether the transcript sounds plausible. The rubric combines the expected outcome with operational checks such as required tool use, infrastructure, appropriate termination, and applicable conversation-quality checks. A call must satisfy every configured gate to count as a pass. |
| **Infrastructure Issues** | Whether the telephone interaction remained operationally responsive.     | This binary check is intended to surface no-connects, missing call evidence, and prolonged dead air after the caller speaks. It is a reliability signal, separate from whether the agent knew the right business procedure.                                                                                                |
| **Interruption Score**    | Whether the agent allowed the caller to speak without talking over them. | This measures turn-taking behavior. It helps distinguish an agent that completes work from one that does so with disruptive conversational timing.                                                                                                                                                                         |
| **Voice Tone + Clarity**  | Delivered speech quality on the benchmark call path.                     | This record-only score reflects audible clarity, tone, and timing stability in the final phone-call recording. It is not a task-completion gate, not a measure of human-likeness, and not a pure TTS-model score: telephony, codecs, and the full delivery path can affect it.                                             |

The exact rubric and metric availability can vary with the catalog version. A
result should therefore always be read with its metric coverage and rubric
configuration, especially when a recording or provider call was unavailable.

### Scoring

Each call is scored on its own, on the Cekura platform, from the recording, the
transcript and the tool calls the agent made. A board figure is then a count
over those calls. Nothing is scored from what the agent says about itself.

**What a call is scored on**

| Check | Scored from | Passes when |
|---|---|---|
| Expected Outcome | the transcript, against the outcome the scenario was written to reach | the evaluator gives it the top score, 5 of 5 |
| Tool Call Accuracy | the tool calls the agent made, against the calls the scenario expects | every expected call was made with the expected arguments, 5 of 5 |
| Tool Call Accuracy (same record) | the same calls, compared by the record they would store | every expected record would be stored as expected, 5 of 5 |
| Infrastructure Issues | the recording and call events | the line connected and the agent answered without prolonged dead air |
| Call termination, interruption, transcription, repetition | the recording and transcript | each by its own rubric; interruption and voice tone are also reported as mean scores out of 5 |
| Voice Tone + Clarity | the recording | recorded, never a gate |

The two tool checks differ only in what counts as a match. The first compares
each argument as written. The second asks whether the record a call would
store is the same: an optional field left out and one sent empty store the same
record. The first is strict about form, and the second is only about the data. Both are reported, and neither is replaced by the
other.

**A call passes** only when every check configured for its scenario passes. A
call that reached the outcome but saved one wrong field is a failed call.

**Rates**

- **Pass rate** is passed calls over all calls. Every call counts, including
  ones that stalled, dropped or ended early. A call that failed for a reason
  outside the model is counted and flagged, never dropped.
- **All runs pass** is the share of scenarios whose three runs all passed. It is
  counted from the three runs, not estimated from the pass rate, so it shows
  how repeatable a behaviour is and not only how often it happens.
- A suite is scored as its own row. A combined figure counts every call in both
  suites and does not average the two suite rates.

**Uncertainty.** Every rate carries a 95% interval from a bootstrap over
scenarios: 10,000 resamples, seeded, each resample drawing whole scenarios with
all their runs, stratified by suite. Runs of one scenario are not independent,
so resampling them one by one would give intervals that are too narrow. Where
two rows' intervals overlap, the difference between them is within the noise.

**Response time** is read from the recording: how long the caller waits, after
they stop speaking, for the agent's reply to start. Each call contributes its
figure, and a row reports the median and 90th percentile across its calls, by
linear interpolation. The agent's own
timings are kept as a diagnostic and never used as the published figure,
because they are measured at the agent and not at the caller's ear.

**What the agent records beside the score.** The reference agent stamps every
call with its build and configuration, which lets the board refuse a row that
mixes builds. It also records who closed the call, and integrity checks: a
reply the caller waited ten seconds or more for, an error from the model's
service, caller audio the service stopped processing. Those calls stay in the
row and are listed, so the row can be read with and without them. Cost is total
priced dollars over total priced minutes, from verified list prices (published, or given by the vendor), and
is shown only when every call in the row could be priced. Anything a vendor does not
meter per call is named next to the figure.

**Where the rest lives.** The test cases are in the [Hugging Face
dataset][hf-dataset], not here, together with the Tool Call Accuracy metric as
it runs on the platform, so the board's tool-call score can be recomputed from a
call's tool calls. The Expected Outcome judge's prompt is not published, and
neither are the platform's rubrics for the other checks. Those scores can be
re-run with another judge, but not reproduced exactly. This repository holds
the agent under test, the mock-tool contract it answers from, and the service
bench, whose scoring is in the code (see [docs/service.md](docs/service.md)).

### Evaluator refinement and fairness

Writing reliable conversational tests is iterative. Initial scenario prompts
are deliberately reviewed against actual test runs to identify cases where the
**testing agent**, rather than the agent under test, behaves nondeterministically
or departs from the intended script.

When that happens, the evaluator is refined before treating a result as
benchmark evidence. Refinements can include:

- adding catch-all conditions to conditional-action evaluators so reasonable
  variations do not send the simulated caller off script;
- adding test profiles that provide the testing agent with the relevant desired
  provider, date, personal information, callback details, and other fixture
  context; and
- clarifying conditional branches so they preserve the intended caller goal
  while accommodating natural conversational variation.

These changes improve test validity; they are not a limitation of any tested
platform. When a refinement materially changes a scenario's behavior or
scoring conditions, the affected scenario is rerun across every provider so
the compared evidence uses the same evaluator version and context. This keeps
the test harness fair while acknowledging that good voice-agent evaluation is
an empirical test-design process, not a one-shot prompt.

## License

The code here is MIT licensed. See `LICENSE`.

The test cases are not covered by it. They are published separately in the
[Hugging Face dataset][hf-dataset], under CC BY 4.0.

One file keeps a separate license, noted in `LICENSE` and in its own header.

[hf-dataset]: https://huggingface.co/datasets/cekura/s2s-agent-bench
