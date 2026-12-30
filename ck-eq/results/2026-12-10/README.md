# CK-EQ v1.0, 10 December 2026

Seven voice agents, 282 live calls by 23 human callers (4–8 December 2026), 236 emotional moments judged blind.
Live page: https://benchmarks.cekura.ai/speech-to-speech/eq

| Agent | EQ score | 95% interval | Understanding | Expressiveness | Task completed |
|---|---|---|---|---|---|
| ElevenLabs Agents (cascade) | 72% | 62–82% | 79% | 88% | 40/40 |
| Eleven Realtime v1 Mini | 69% | 57–77% | 77% | 88% | 37/41 |
| GPT Realtime 2.1 | 59% | 45–71% | 79% | 67% | 40/40 |
| Grok Voice 3.0 | 50% | 36–64% | 79% | 69% | 39/40 |
| GPT-Live 1.1 | 49% | 35–62% | 74% | 64% | 40/40 |
| Phonic 1.1 | 48% | 35–62% | 77% | 61% | 39/40 |
| Gemini 3.8 Live | 44% | 29–59% | 79% | 50% | 35/41 |

Where the emotion was only in the caller's voice, agents acknowledged it in 1 of 52 moments.

## Files

- `results.json`: the summary above (`summary`), and every judged moment (`moments`): a blind clip id, the
  model, scenario, use case, emotion and delivery (voice only, or voice and words), and each annotator's answers
  as `[understood (1/0), voice change, tone]`, or the control question's answer. `tone_only_joy` marks the
  stretches of PA1 before the caller says why they are excited, scored for understanding only.
- `validate.py`: recomputes every figure in `summary` from `moments` and exits non-zero on any difference.

```
python3 validate.py
```

Two scenario and model pairs (FS1 on Gemini 3.8 Live, PA4 on Eleven Realtime v1 Mini) have three calls: both
original calls failed on the agent side, so a third was made to have a moment to judge. Their task completion is
out of three.
