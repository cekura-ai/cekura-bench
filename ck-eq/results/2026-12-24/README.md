# CK-EQ v1.0, 24 December 2026: five agents added

Twelve voice agents. The seven from 10 December are unchanged; five speech-to-speech models were added, tested on
200 new live calls (19–21 December 2026). 482 calls and 404 emotional moments judged blind in all.
Live page: https://benchmarks.cekura.ai/speech-to-speech/eq

| Agent | Tested | EQ score | 95% interval | Understanding | Expressiveness | Task completed |
|---|---|---|---|---|---|---|
| ElevenLabs Agents (cascade) | Dec 4–8 | 72% | 62–82% | 79% | 88% | 40/40 |
| Eleven Realtime v1 Mini | Dec 4–8 | 69% | 57–77% | 77% | 88% | 37/41 |
| GPT Realtime 2.1 | Dec 4–8 | 59% | 45–71% | 79% | 67% | 40/40 |
| Gemini Live Duplex 1 | Dec 19–21 | 56% | 41–71% | 79% | 69% | 37/40 |
| GPT-Live 1.2 | Dec 19–21 | 56% | 44–68% | 79% | 72% | 40/40 |
| Grok Voice 3.0 | Dec 4–8 | 50% | 36–64% | 79% | 69% | 39/40 |
| GPT-Live 1.1 | Dec 4–8 | 49% | 35–62% | 74% | 64% | 40/40 |
| Phonic 1.1 | Dec 4–8 | 48% | 35–62% | 77% | 61% | 39/40 |
| Gemini 3.8 Live | Dec 4–8 | 44% | 29–59% | 79% | 50% | 35/41 |
| Gemini Live 1 | Dec 19–21 | 36% | 21–55% | 76% | 44% | 39/40 |
| Muse Realtime Voice 1.0 | Dec 19–21 | 32% | 18–47% | 76% | 47% | 39/40 |
| Nova 2.5 Sonic | Dec 19–21 | 30% | 15–45% | 76% | 38% | 39/40 |

Where the emotion was only in the caller's voice, agents acknowledged it in 3 of 90 moments.

## Files

- `results.json`: the summary above (`summary`), and every judged moment (`moments`), in the same format as
  `../2026-12-10/results.json`. The first seven agents' moments are copied from there unchanged, so their figures
  are identical. Each model in `models` carries the dates it was `tested`.
- `validate.py`: recomputes every figure in `summary` from `moments` and exits non-zero on any difference.

```
python3 validate.py
```

## The five added agents

- **Calls.** 20 scenarios × 2 live calls per model, the two calls of each scenario by two different paid callers
  (12 callers, some returning from the first round), with the model hidden from them. Weak acting was re-recorded by
  another caller; where a scenario and model ended up with three calls, the two with the clearer acting count, chosen
  from the caller ratings and an acting check, never from the agent's result.
- **Annotation.** Blind, with the same clips, questions and order as the first round, by seven annotators, one per
  clip. A reviewer checked every answer and corrected clear annotation errors. Every scenario and model pair has two
  judged moments.
- **Tone-only joy.** PA1's stretch before the caller says why he is excited counts as a tone-only joy moment on the
  8 of 10 calls where the excitement was audible, as in the first round.
- **Comparing across rounds.** The added agents were judged by a different group of callers and annotators than the
  first seven. Compare their scores with the first seven's with that in mind; the intervals above give the scale of
  the uncertainty.
