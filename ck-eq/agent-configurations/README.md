# Agent configurations

The exact setup each agent ran on in CK-EQ, one file per agent, so anyone reading the results knows what was
tested. Every agent got the same four agent definitions (`agent-definitions/ck-eq/northfield-bank`,
`riverside-medical`, `brightline-sales`, `ava-assistant-inbound`): the same system prompt, greeting, records and
mock tools, word for word. Only the model or platform behind them changes.

| File | Agent |
|---|---|
| `gpt-realtime-2.1.json` | GPT Realtime 2.1 (high reasoning) |
| `gpt-live-1.1.json` | GPT-Live 1.1 + GPT-6 Sol (low reasoning) |
| `grok-voice-3.0.json` | Grok Voice 3.0 (high reasoning) |
| `gemini-3.8-live.json` | Gemini 3.8 Live Extended Thinking (high) |
| `phonic-1.1.json` | Phonic 1.1 (high intelligence) |
| `eleven-realtime-v1-mini.json` | Eleven Realtime v1 Mini, on ElevenLabs Agents |
| `elevenlabs-agents-cascade.json` | ElevenLabs Agents: Scribe v3 Live → DeepSeek v4.1 Flash → Eleven v4 Turbo |
| `gpt-live-1.2.json` | GPT-Live 1.2 + GPT-6.3 Astra (medium reasoning), added 24 Dec 2026 |
| `gemini-live-1.json` | Gemini Live 1 (thinking high), added 24 Dec 2026 |
| `gemini-live-duplex-1.json` | Gemini Live Duplex 1 (thinking medium), added 24 Dec 2026 |
| `muse-realtime-voice-1.0.json` | Muse Realtime Voice 1.0 + Muse Ember 1.0 (max reasoning), added 24 Dec 2026 |
| `nova-2.5-sonic.json` | Nova 2.5 Sonic, added 24 Dec 2026 |

The two ElevenLabs agents ran natively on ElevenLabs Agents with the configurations ElevenLabs recommended for
this benchmark, used as given. Those platform configs sit beside the files above:
`elevenlabs-realtime-mini-config.json` and `elevenlabs-cascade-config.json`.

The ten speech-to-speech models ran on the Pipecat reference agent (`reference-agents/pipecat-s2s`) with the
model IDs, voices and reasoning settings Cekura uses in its other speech-to-speech benchmarks. Each model keeps
its own turn detection. One difference from those benchmarks: a call ends only when the agent calls `end_call`
or the caller hangs up; the harness never hangs up after a goodbye, because the ElevenLabs agents have no such
step and live callers hang up themselves.
