# Cisco audio: recording-aligned response boundaries

This snapshot rescored the same 45 Cisco calls from November 27 using the recording's
VAD speech boundaries. The initial AI greeting, entry recordings and terminal
closing remain excluded. Transcript timestamps identify the interaction window;
they no longer define cuts inside the speech waveform.

| Measure | Previous preparation | Recording VAD boundaries |
|---|---:|---:|
| NISQA continuity /5 |4.44798|4.47950|
| Composite /100 |93.07788|93.17245|

The call selection, the other 12 metric values, timing events, aggregation, weights
and model checkpoint are unchanged. The other 16 provider entries—including the
three ElevenLabs auto-shop lines—are unchanged. Previous snapshots are retained.
The rescoring date is November 30; the call date remains November 27.

## Preparation

`response_audio.py` selects cached recording VAD segments whose speech onset is
after the validated first substantive caller request and before caller goodbye.
It merges eligible segments using the existing 1.2 second message-gap rule and keeps
their actual endpoints. It excludes the initial message rather than restoring the
whole-call platform scope. No fades or synthetic repair are applied.

All 45 calls have more than five seconds of active attributable AI speech. Short
samples are repeated to exactly 30 seconds, and the existing 60 second cap remains.
The checkpoint is unchanged:
`7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c`.

`cisco-nisqa-validation.json` contains per-call scores, native VAD segments, selected
response spans, source/model durations, channel attribution and recording/input
hashes. `cisco-calls.json` contains all thirteen exported metric values and timing
events. Recordings and signed URLs are not committed. The displayed Cisco phone
number remains omitted.

```sh
python3 results/production-voice-quality/2026-11-30/build_results.py
python3 results/production-voice-quality/2026-11-30/validate.py
python3 -m pytest tests/test_cisco_vad_audio.py -q
```

The full comparison retains 17 providers, 34 phone lines and 1,530 selected calls.
Website export contains aggregates and coverage only.
