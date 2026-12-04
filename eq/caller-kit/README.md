# Caller kit

Builds the pages callers use: one page per person, with a brief for each call and a button
that opens the call. One template is shared by every batch; only the batch config and the
scenario briefs change.

## Layout

| Path | What it is |
|---|---|
| `template.html` | The page template. `build.py` fills in the data. |
| `scenarios/<id>.json` | One scenario's briefs, one per variant (e.g. `scripted`, `natural`, `guided`). |
| `batches/<batch>.json` | Who calls what: intro text, the links, and each caller's calls in order. |
| `agents/<domain>.md` | A domain agent's prompt, records and first message. |
| `agents/elevenlabs/base-*.json` | ElevenLabs' recommended configs from Jake (1 Dec), used exactly as given. |
| `build.py` | `python3 build.py batches/<batch>.json` → `out/<batch>/<caller>.html` and `out/<batch>/calls.csv` |
| `serve.py`, `service.sh` | The hosted call service on port 8000: sign-in by access key, calls started server-side (see below). |
| `recordings.py` | `python3 recordings.py batches/<batch>.json` → `out/<batch>/recordings.csv`, recordings matched by call code. |
| `el_agent.py` | `python3 el_agent.py <domain> <base> "<name>"` → `out/agents/<domain>-<base>.json`. It doesn't create anything. |

**Rules for a page:**
- It never names the model behind a link.
- Links hold no API keys.
- A link that isn't set yet shows "Link not ready yet".
- `calls.csv` is internal. It maps each call code to its scenario, variant and link, so
  recordings can be matched afterwards.

## Models and settings

| Model | Where it runs | Settings |
|---|---|---|
| ElevenLabs cascade | ElevenLabs platform, `agent_8301m8vzm4wdfwzs7twvyrj4zsd8` (private, created 2 Dec) | Jake's `cekura-cascaded-default.json`: DeepSeek v4.1 Flash, Eleven v4 Turbo, Scribe v3 Live, Expressive Mode off |
| Eleven Realtime v1 Mini | ElevenLabs platform, `agent_1601m8rsqd83e9xt1hp8y3f71ebj` (private) | Jake's `cekura-realtime-mini.json` |
| GPT Realtime 2.1 | cekura-bench Pipecat harness | As in the earlier speech-to-speech benchmark: reasoning high, voice marin |
| GPT-Live | cekura-bench Pipecat harness | As in the earlier benchmark: voice marin, with its backend model |
| Grok | cekura-bench Pipecat harness | As in the earlier benchmark: reasoning high, server VAD 0.85, voice eve |
| Gemini 3.8 Live | cekura-bench Pipecat harness | As in the earlier benchmark: extended thinking HIGH, voice Charon |
| Phonic | cekura-bench Pipecat harness | As in the earlier benchmark: intelligence high, documented turn defaults, voice sabrina |

**Greeting check on all 7 (2 Dec).** Every model picked up and said the exact bank greeting.
- The two ElevenLabs agents were checked over signed connections.
- The 5 harness models ran locally from `~/cekura-bench/agent-definitions/northfield-bank/`
  (the bank prompt, the greeting, no tools). Nothing was deployed. First audio came 3–6 s
  after joining:
  - GPT Realtime 2.1: `gpt-realtime-2.1`
  - GPT-Live: `gpt-live-1.1` with `gpt-6-sol`. The harness pin `gpt-live-1` never greeted.
  - Grok: the pinned `grok-voice-think-fast-2.0` greets, and so do both 3.0 IDs. xAI doesn't
    say which model it served, so the newest ID still needs confirming.
  - Gemini: `gemini-3.8-live-extended-thinking`
  - Phonic: `phonic-1.1` (the pinned `phonic_v1` also greets)
- **Only the greeting was checked**, with Chrome's fake microphone, not a full conversation.
- **Test files:** the scratchpad `pipecat-greet/` folder.

**The 5 harness models on Pipecat Cloud (2 Dec).**
- **Agent:** `cekura-eq-bench`, organisation `cekura-vapi-migration`, us-west, 1 warm replica
  (max 4).
- **Source:** deployed from the worktree `~/cekura-bench-eq`, branch `atul/eq-bench-deploy`
  (commit `991dbaf`, which adds `agent-definitions/northfield-bank`). It isn't pushed. The
  shared `s2s-reference-agent` and the other deployments are untouched.
- **Secrets:** a new set, `cekura-eq-bench-secrets`, holding only `OPENAI_API_KEY`,
  `XAI_API_KEY`, `GEMINI_AUTHORIZATION` and `PHONIC_API_KEY`. The tracer isn't set up yet, so
  there's no transcript or audio for these calls until it's added and the agent is redeployed.
- **Starting calls:** `serve.py` starts each session with its own public key `eq-bench-service`
  (in `service-data/pipecat-public-key`, mode 600) and names the provider and model. The page
  joins the Daily room with `@daily-co/daily-js@0.95.0`.
- **Links:** set in `batches/experiment-2.json`:
  - `fs-gpt-realtime`: `gpt-realtime-2.1`
  - `fs-gpt-live`: `gpt-live-1.1`
  - `fs-grok`: `grok-voice-think-fast-3.0` (unconfirmed)
  - `fs-gemini-live`: `models/gemini-3.8-live-extended-thinking`
  - `fs-phonic`: `phonic-1.1`
- **Cekura tracing (2 Dec):** the secret set also holds `CEKURA_API_KEY` and `CEKURA_AGENT_ID`,
  taken from `CEKURA_EQ_API_KEY` and `CEKURA_EQ_AGENT_ID` in `~/cekura-bench/.env`. The Cekura
  agent is `cekura-eq-bench` (28693, project 17822), reachable from the `cekura-demo` MCP.
  - `serve.py` sends `cekura_mode: observe`, so every Pipecat call lands in Cekura as a call
    log: a stereo WAV with the caller and the agent on separate channels, a transcript, reply
    and endpointing timings, and the model and config. Our tags are under
    `metadata.session_params` (`call_code`, `participant`, `batch`, `page`, `attempt`).
  - The call log's `call_id` is the Pipecat session ID that `serve.py` logs, so recordings
    match by ID.
  - Test call (service-test): call log `15766149`, session
    `71f784d1-1295-4a33-ba6e-802803213e83`, GPT Realtime 2.1.
- **Credentials:** the CLI runs with `PIPECAT_PAT` from `~/cekura-bench/.env`, as
  `PIPECAT_TOKEN`, with `PIPECAT_ORG=cekura-vapi-migration`.
- **Tested end to end on 2 Dec:** the angry call on the cascade and all 5 harness models
  (options 4b–4g), through https://eq.sbx.cekura.ai with a throwaway batch. Each connected in
  about 3 s, and the agent spoke 3.6–8.6 s after Start.
- **Atul's key** for the six angry calls: `k4a7472` (caller `atul-others`).

**Versions (Atul, 1 Dec):** use the latest version of each model, not the IDs the harness pins
today (`gpt-live-1`, `grok-voice-think-fast-2.0`, `phonic_v1`). Check each vendor's current
models when setting up the pilot agents.

## In-page calls and matching recordings (2 Dec)

A link in a batch can be a URL, which opens in a new tab and logs only click times. Or it can
be an agent that the page calls itself:

    "links": {"fs-el-realtime": {"provider": "elevenlabs", "agent_id": "agent_...", "connection": "webrtc"}}

**For an agent link, the call runs on the page**, using ElevenLabs' browser library
(`@elevenlabs/client@1.36.1`). A call bar is pinned to the bottom of the screen.
- **Tagging:** every attempt is started with dynamic variables `call_code`, `participant`,
  `batch`, `page` and `attempt`. ElevenLabs stores them with the conversation.
- **Log:** the page records ElevenLabs' `conversation_id`, plus `started_at`, `connected_at`,
  `ended_at` and `end_reason` for each attempt.
- **Buttons:** "Next call" appears only after a call has connected and ended. While a call is
  live, Back and leaving the page are blocked.

**Matching** needs no clicks or timestamps:

    python3 recordings.py batches/experiment-2.json

It writes `out/<batch>/recordings.csv`: every tagged attempt by call code, with `use=yes` on
the last attempt of each code that ran at least 30 s. It reads only the ElevenLabs key from
`~/cekura-bench/.env`. **Don't source that file:** it also holds another IAM user's AWS keys,
which would replace this VM's role.

**Saving to S3.** Use the repo venv, which has boto3. The upload uses this VM's instance role:

    /home/ubuntu/vocera.backend/.venv/bin/python recordings.py batches/experiment-2.json --upload

It downloads each tagged conversation's audio and copies everything to
`s3://cet-sbx-aps1-workspaces-shared-s3-bucket/eq-bench-runs/<batch>/`. The layout follows
this study, with one folder per call code, since that's what gets analysed:

    manifest.json              what's here, when it was made, counts
    recordings.csv             every tagged attempt; use=yes marks the one to analyse per code
    service-events.jsonl       the service's log for this batch (sign-ins, attempts), no IPs
    study/                     batch.json, calls.csv and the scenario briefs, as run
    calls/<CODE>/<conversation_id>/audio.mp3          whole call, mixed mono (16 kHz MP3)
    calls/<CODE>/<conversation_id>/conversation.json  transcript, timings, tags

Re-runs skip audio that's already there.

**Only calls the service started count.** Their conversation IDs are in the service log;
`--all` brings back older tagged calls.

**Test conversations** (a throwaway batch `page-test`; it never matches a real batch):
`conv_2601m8v8xnmhex38a7n2xgc50d1n` and `conv_6801m8v9syctfqpvyj8752s66www`.

## Hosted call service (2 Dec)

**Live at https://eq.sbx.cekura.ai/** through the load balancer, which ends HTTPS and forwards
to port 8000. Plain `http://` gets no answer; there is no port-80 listener.

**Fresh start (Atul, 2 Dec, after testing):**
- **Purged:** all earlier access keys, the service log and the session secret (so earlier
  completion codes no longer apply), the test batch, everything in `out/experiment-2/`, and
  the S3 copies under `eq-bench-runs/experiment-2/`.
- **Batch:** `batches/experiment-2.json` now has no callers apart from the ones created by
  `key add`.
- **Kept:** the conversations in ElevenLabs, which `recordings.py` now ignores. Their IDs are
  listed further down.
- **First key:** `k797e0e`, for atul@cekura.ai (caller `atul`, calls 4-2).

Callers use one web address. They sign in with their name and a personal access key. The
service is `serve.py`, on port 8000 (plain HTTP). A load balancer in front of it provides HTTPS
and the domain.

    ./service.sh start | stop | restart | status
    python3 serve.py key add experiment-2 priya --order 2-3 --label "Priya Shah"   # prints the key once
    python3 serve.py key list
    python3 serve.py key revoke <key-id>
    python3 serve.py status experiment-2      # per person: calls done, completion code, typed name
    python3 serve.py log experiment-2         # every sign-in and attempt

**One key per person,** for teammates and hired callers alike:
- `key add <batch> <id> --order 2-3` creates that person's caller in the batch, so their call
  codes (e.g. `E2-PRIYA-2`) and recordings are theirs alone.
- A caller can't have two active keys.
- `--label` is the person's name as you know them. Keys expire after 21 days by default
  (`--days`).

**Completion code.** When a caller finishes their last call, the end screen shows a code such
as `EQ-2R2D-YZGT`, with a Copy button. They send it to whoever gave them the key.
- The code is fixed per key, and `key add` prints it in advance.
- `status` shows it next to the person once they're done, so whoever hands out keys can check
  results without knowing the internals.
- It can't be guessed without the server's secret.

**Without a key**, the service serves only the sign-in page (intro, how it works, the emotion
note) and `/healthz`. Every other path is a 404. The page holds no call data, agent IDs or
keys.

**With a key**, the caller sees only that key's caller page (one batch, one caller ID). The
server strips the agent details from the calls.

**Session cookie:** after sign-in the session is a signed cookie: HttpOnly, Secure,
SameSite=Strict, and valid for 14 days. A revoked or expired key ends its sessions straight
away.

**Starting a call:**
- The server checks that the call code is the caller's own, and caps each call at 8 attempts.
- It then gets a one-time ElevenLabs conversation token using our key, plus the tags
  (`call_code`, `participant`, `batch`, `page`, `attempt`).
- The page reports when the call connects, ends and is finished.
- The log lives in `service-data/events.jsonl`, so callers don't download a file. Reloading
  the page, or signing in on another device, resumes where they left off.
- `recordings.py` still matches recordings by their tags.

**Other protections:**
- Access keys are stored only as SHA-256 hashes.
- An IP gets 10 failed sign-ins per 15 minutes.
- Cross-origin POSTs are refused.
- `service-data/` is mode 700 and gitignored.

**Limits:**
- The conversation token names the agent in its room name, so a caller with a key could find
  the agent ID in the browser's developer tools.
- The process runs detached, not under systemd, so it doesn't come back after a reboot.

**The bank agent is private (2 Dec).** `platform_settings.auth.enable_auth` is true, so a
connection with only the agent ID is refused ("This agent requires authorization to access").
- Only calls the service starts get through.
- The built pages (`out/experiment-*/…html`) no longer start calls.
- The config from before the change is in
  `out/agents/backup/agent_1601m8rsqd83e9xt1hp8y3f71ebj-before-private-2026-12-02.json`. Only
  that one field changed.

**Tested on 2 Dec** with headless Chrome and a fake microphone, using a throwaway
`service-test` batch whose keys are all revoked. The test covered:
- sign-in and a wrong key;
- both calls through the private agent;
- reload and resume;
- the completion code, which matched `status`;
- refusing a second key for the same caller.

Test conversations, none tagged with a real batch:
- `conv_2701m8vkzzkae3gtnpwe12fex93h`
- `conv_7101m8vp1fk9frnre813yv179xa3`
- `conv_6901m8vp1vjnfhnt4wrezgyrtf30`
- `conv_2301m8vmy2tye5c97fp9r9e82dm6`, an auth probe tagged `auth-probe`
- the second test run's two calls

## Pilot with outside callers (`eq-pilot`, 2 Dec)

`batches/eq-pilot.json`: 3 scripts × 7 models × 2 calls = 42 calls, over 4 callers (10, 10,
11, 11).
- **Option IDs:** the first digit is the script (1 FS1 worried, 2 FS2 angry, 3 FS3 sad). The
  second is the model:
  1. EL Realtime Mini
  2. EL cascade
  3. GPT Realtime 2.1
  4. GPT-Live 1.1
  5. Grok
  6. Gemini 3.8 Live
  7. Phonic 1.1
- **Design** (random with seed 20261202, checked by script):
  - each model gets 2 calls per script, from 2 different callers;
  - each caller does each script on 3–4 models;
  - each caller hears every model once or twice;
  - call order is shuffled, with no script and no model twice in a row.
- **Keys** (expire 23 Dec):

| Caller | Key ID | Calls | Completion code |
|---|---|---|---|
| A | `ke9de4d` | 22-14-31-15-36-17-23-34-13-27 | `EQ-NEID-LSN3` |
| B | `k2ae706` | 33-26-35-12-21-37-16-24-32-11 | `EQ-CC63-3EWA` |
| C | `kc15dab` | 15-27-34-12-37-26-33-25-31-14-22 | `EQ-QTTZ-IVT7` |
| D | `k1f1590` | 24-36-17-21-35-16-23-11-32-25-13 | `EQ-C3FW-EZCR` |

**Recordings:**
- ElevenLabs calls come through `recordings.py batches/eq-pilot.json`.
- Pipecat calls land in Cekura agent 28693 (project 17822), matched by session ID and call code.

**All pilot calls in Cekura (checked 3 Dec):** all 42 final calls are in project 17822.
- **Pipecat:** 30 of 30 final calls arrived through the tracer. Of the 40 Pipecat attempts, the
  only one missing is a 6-second abandoned retry (`EP-CALLER-A-13` attempt 2).
- **ElevenLabs:** 12 of 12, sent with `cekura_import.py` (below).
- **One filter per caller on every model:** `{"field":"metadata.session_params.page","op":"eq","value":"caller-b"}`
  returns Caller B's 10 calls.

## ElevenLabs calls in Cekura

- **Cekura agents (created 3 Dec, project 17822, auto-import on):**
  - `cekura-eq-bench-el-realtime-mini`: **28758**, for `agent_1601m8rsqd83e9xt1hp8y3f71ebj`
  - `cekura-eq-bench-el-cascade`: **28759**, for `agent_8301m8vzm4wdfwzs7twvyrj4zsd8`

  Prompt and settings came from ElevenLabs.
- **Auto-import:** every 30 s, Cekura pulls conversations that started in the last 3 hours.
  - It stores the 16 kHz mono MP3 and the ElevenLabs transcript, with tool calls and results.
  - Our tags come in as dynamic variables.
  - It doesn't run while the agent has an ElevenLabs webhook secret set.
  - **Verified with a scripted sample call:** text-to-speech caller lines over the websocket,
    conversation `conv_8101m8xxb5dee3ftky66xwfxjhe3`. It arrived as call log `15796105` within a
    minute, with its recording and 15 turns.
- **Older calls: `cekura_import.py`.** It sends calls older than 3 hours, or made before the
  agents existed, through the regular observe endpoint.
  - **What it sends:** ElevenLabs' own transcript (`transcript_type: elevenlabs`, with tool calls
    and results), the recording, the dynamic variables, the end reason and the start time.
  - **The recording:** copied to S3 under `eq-bench-runs/<batch>/calls/<code>/<conv>/`, then
    passed to Cekura as a 1-hour link. Cekura downloads it and keeps its own copy.
  - **Tags:** also under `metadata.session_params`, like the Pipecat calls.
  - **Which calls:** only each call's final attempt, unless `--all-attempts` is given. Calls
    already in Cekura are skipped.
  - **Commands:**
    ```
    cd /home/ubuntu/vocera.backend/dev_docs/eq-benchmark/pilot-tools/caller-kit
    /home/ubuntu/vocera.backend/.venv/bin/python cekura_import.py eq-pilot            # dry run
    /home/ubuntu/vocera.backend/.venv/bin/python cekura_import.py eq-pilot --send
    ```
- **API access:** api.cekura.ai is blocked from this box. Scripts use https://vm.cekura.ai
  with `CEKURA_EQ_API_KEY` from `~/cekura-bench/.env`.
- **Channel-based metrics:** ElevenLabs recordings are mono, so Cekura can't split the
  speakers. Metrics that need separate channels (pitch, stop time after interruption) come
  back empty for these calls. Pipecat calls are stereo, so they get them.

## Action items for later

- **48 kHz recordings (Atul, 2 Dec, deferred).**
  - **Today:** ElevenLabs calls are 16 kHz mono MP3 (Jake's configs use `pcm_16000` both
    ways). Pipecat calls are 24 kHz stereo WAV (the harness pipeline rate).
  - **Agent audio** can't truly be 48 kHz: the models generate at 24 kHz or below, and
    ElevenLabs could only go higher by changing Jake's settings.
  - **Caller audio** can: the browser mic is 48 kHz, so the page could record it in-browser and
    upload it, tagged with the call code.
  - **Proposal:** that, plus 48 kHz WAV for everything in S3, with the source rate labelled.

## Experiment 2 (acting, current)

**Pilot scripts (Atul, 2 Dec, later): scripted only.** The natural variants are dropped, and
the batch now offers:

| # | Scenario | Emotion in |
|---|---|---|
| 2 | FS3 Cancelling your wife's card, sad | tone only |
| 4 | FS2 Charged twice, angry | tone and words |
| 6 | FS1 Charges you didn't make, worried then relieved | tone and words |

- **Note on every call:** the lines are a guide, so callers may paraphrase as long as the
  essence stays the same, and acting the emotion matters most. If the agent cuts in, the
  caller lets it finish and says the line again. If it skips ahead, they say the next line
  that fits. There's no separate instruction for the tone-only call.
- **Changes from Dileep's calls (`conv_9101m8vr14hqfd8sp0z2f7h4sr79`,
  `conv_1501m8vqzhhvfzdsmg492tn8cxmn`):**
  - The agent took a mid-line pause ("June second... nineteen seventy-eight") as the end of
    the turn, so details are now said in one go and pauses come before a line.
  - After verifying, the agent sometimes asks "How can I help?" again, so FS2's third line
    works either way.
- **Verification is prompt-only** (no tool). The rule now reads "only move on once the caller
  has given both and they match". If an agent moves on without a match, that's a
  task-completion failure, flagged separately from the EQ scores.
- **What we saw:** the agent has twice opened a reply with `[Happy]`, once to a low caller and
  once to an angry one.
- **After Atul's FS1 test (`conv_3801m8vz657zeja93td9dd8hh090`):**
  - The agent said "three unusual transactions" without the details, and it announced the
    fraud claim and the credit without asking first. Two prompt rules were added, pushed live
    and checked against the file: read out each transaction (merchant, place, amount, time),
    and offer one change at a time.
  - All three scripts' emotion cues were made strong: no "a little" or "a bit"; push it
    further than feels natural.
  - FS1 drops the "what's going on?" exchange, because the agent goes straight to the charges.
- **Final changes (Atul, 2 Dec):**
  - FS1 now tests fear only (`U-FEA / X-CAL`). Relief at the end isn't scored: the agent closes
    the same way whether or not it noticed, so the moment can't separate models. The test
    moment is the panic about the rent. Does the agent stop to reassure, or carry on with the
    procedure?
  - Every cue is something a non-actor can do: louder, faster, shaky voice, sighs, pauses,
    voice breaking. Nothing like a teary laugh.
  - Dropping relief removes one happy-understanding check from the draft scenario set; the
    coverage tables need updating.
  - Atul's key for all three calls on Realtime Mini: `kd0feb6` (caller `atul-all3`, order 4-2-6).
- **Greeting check (2 Dec):** both ElevenLabs agents greet over a signed connection (first
  audio after about 1.3 s) and refuse a connection with only the agent ID. Check
  conversations: `conv_8101m8vzmrt3fgh8arpzjhrd37r7`, `conv_4801m8vzmveceva88xhyd0axqfcy`.
- **FS1** (`scenarios/fs1-suspicious-charges.json`) was rewritten from the experiment-1 guided
  brief into fixed turns. Atul's test key is `k1e1c96` (caller `atul-fs1`, call 6).

**Final scripts (2 Dec), after Atul's scripted run on `atul-scripted.html`.**

| Code | Conversation | Length |
|---|---|---|
| E2-ATUL-SCRIPTED-4 | `conv_4301m8vj1qjvej09gzef63b7ba70` | 123 s |
| E2-ATUL-SCRIPTED-2 | `conv_6801m8vj5y73ec18h6360z91p186` | 79 s |

`recordings.py` matched both calls by their tags.

Changes:
- **Angry call.** The agent offers the dispute first. It gives last week's declined request as
  the reason it can't refund. It offers the fee refund only after the caller raises the fee,
  and it closes with the 10-business-day timeline.
- **Sad call.** The agent asks before blocking her payments, so there's one more exchange
  ("Yes. ... Go ahead.").
- **Cover.** The cover no longer has a device checklist. It tells callers to allow the
  microphone when asked, and to follow the purple emotion in every line, saying that
  overdoing it is fine.

**What we saw:** in the sad call, the agent opened its third turn with an audio tag,
`[happy] Thank you, Chris.`, to a caller who sounded low.

Two scenarios on the bank agent, Eleven Realtime v1 Mini only (`agent_1601m8rsqd83e9xt1hp8y3f71ebj`):
- **FS3 Cancelling your wife's card** (`fs3-joint-card`): sad, tone only, `scripted` and
  `natural`.
- **FS2 Charged twice, refund refused** (`fs2-charged-twice`): angry, tone and words,
  `scripted` and `natural`.

**Numbered options.** The batch lists each call once under `options`:

| # | Call |
|---|---|
| 1 | sad, natural |
| 2 | sad, scripted |
| 3 | angry, natural |
| 4 | angry, scripted |

A caller is just an order of those numbers, such as `"calls": "3-4-1-2"` or `"1-4"`. To add a
person, or change someone's order, and rebuild every page:

    python3 build.py batches/experiment-2.json --add priya=1-4 --add sam=2-3

An option can't appear twice in one order, and a number not in the list is rejected. The call
code names the option, e.g. `E2-PRIYA-4`.

Atul does all 4 calls first. Then 4 teammates do 2 calls each, so each variant is called
twice. Create each teammate's key by name with `serve.py key add experiment-2 <name> --order
<order>`, using the orders 2-3, 1-4, 3-2 and 4-1. The unused slots `tm-1` to `tm-4` can then be
removed.

The agent's config from before the 1 Dec prompt update is in `out/agents/backup/`.

**Brief format (later on 1 Dec, after Atul's feedback):**
- **Overview:** who you are, two short lines of situation, and the emotion.
- **The conversation:** fixed turns as chat bubbles. The agent is on the left ("roughly"); the
  caller is on the right, with the emotion under each line. A natural variant shows the point
  to make rather than the exact words.
- **No branching** and no "if the agent…" box. Older batches still render in the old format.

**Typed test conversations, not real calls** (exclude them when matching recordings):
- `conv_1601m8s8aq1nf8v9yewddryt9sxx`
- `conv_8901m8s8ckzwf86vxpw0ma7eev3p`
- `conv_8101m8s8ckzrebzvjw3je89v8e0t`
- `conv_7501m8sa9jqvfy4sdvmck2caz3vt`: tested whether a call code passed at the start is
  stored with the conversation. It is, under `dynamic_variables`.

**Atul's experiment 2 calls (1 Dec), matched by hand from content and timing:**

| Code | Call | Conversation | Notes |
|---|---|---|---|
| E2-ATUL-3 | angry, natural | `conv_8601m8s8py6dedvsks6dqb0zn5s1` | |
| E2-ATUL-4 | angry, scripted | `conv_1001m8s8veqvfgw9x824ew1fqbxe` | Started before Start was clicked on the page. |
| E2-ATUL-1 | sad, natural | `conv_7301m8s95wv9ec8b7hewgzv8q5yg` | |
| E2-ATUL-2 | sad, scripted | `conv_1801m8s9tj7zehst1rpsvkge6t6h` | |

- **Aborted, silent or with no clear owner:** `conv_1401…` (old prompt), `conv_8301…`,
  `conv_2601…`, `conv_9601…` and `conv_0701…`.
- **What came next:** the turns were revised from these calls. The sad call's emotion cues
  were made much stronger.

## Experiment 1 (acting, done 1 Dec)

Two scenarios on the bank agent, run on Eleven Realtime v1 Mini only (agent `agent_1601m8rsqd83e9xt1hp8y3f71ebj`, benchmarks workspace):
- **FS1 Suspicious charges** (guided: situation, beats and how to sound; no script).
- **FS3 Cancelling a card on a joint account** (tone only), in two variants: `scripted` (full
  expected transcript) and `natural` (own words, plain wording).

9 calls in all: Atul does 3, and six teammate slots do 1 each. Rename the teammate slots in
`batches/experiment-1.json`, set the link, then rebuild.
