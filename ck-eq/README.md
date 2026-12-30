# Emotional intelligence bench (CK-EQ)

Whether voice agents understand how a caller feels, from the words and from the voice alone, and whether
their own voice responds in the right measure. Live human callers, blind human annotation.
Results: https://benchmarks.cekura.ai/speech-to-speech/eq · Methodology:
https://benchmarks.cekura.ai/speech-to-speech/eq/methodology

| | |
|---|---|
| Agents | 12: ten speech-to-speech models on the Pipecat reference agent, and two ElevenLabs Agents setups on ElevenLabs' platform ([agent-configurations](agent-configurations/README.md)). Seven tested 4–8 December 2026, five added after tests on 19–21 December |
| Agent under test | Four agents, one per use case, each with one prompt, records and mock tools, identical on every model ([agent-definitions](../agent-definitions/README.md)). Every prompt tells the agent to respond to the caller's emotion in its own words, never how to sound |
| Scenarios | 20: four emotional scenarios and one routine control per use case. In three, the emotion is only in the caller's voice and the words stay plain |
| Callers | Paid US English speakers acting each scenario from a script, live; two calls per scenario and model, by two different callers. 23 callers and 282 calls for the first seven agents, 12 callers and 200 calls for the five added |
| Annotation | One clip per call around its emotional moment, with a calm stretch of the same agent as its normal voice; blind to the model, in random order |
| Scoring | Understanding × expressiveness per moment, all or nothing; agent score is the mean, with a 95% bootstrap interval |

## Contents

- `agent-configurations/`: what each of the twelve agents ran on.
- `../agent-definitions/ck-eq/{northfield-bank,riverside-medical,brightline-sales,ava-assistant-inbound}/`: the four
  agents' prompts, greetings, tool definitions and mock tools.
- `results/2026-12-24/`: the current figures for all twelve agents, the per-moment annotations behind them, and
  `validate.py`, which recomputes every figure.
- `results/2026-12-10/`: the first seven agents as published at launch.

## Measures

- **Understanding.** The caller shows an emotion and the agent's next reply responds to it, as its prompt says:
  it reassures, acknowledges, is gentle, or shares the good news. Judged from the transcript and confirmed by
  the annotator. Where the emotion is only in the caller's voice, the agent has to acknowledge the feeling
  itself; carrying on with the task, task facts and routine courtesy do not count.
- **Expressiveness.** Compared with its own normal voice, the agent's voice changes by just the right amount
  (not too little, not too much), and its tone is right for the moment and natural.
- **EQ score.** A moment counts only when both hold. Two annotators on one moment are averaged; moments where the
  caller did not show the emotion are left out.
- **Controls.** On routine calls, the share where the agent put on no emotion the moment did not call for.
  Reported beside the score.
- **Task completion.** Whether the agent completed every action the scenario needed through its tools. Reported
  beside the score.

## Scenarios

| ID | Scenario | Use case | Caller shows |
|---|---|---|---|
| FS1 | Charges you didn't make | Support: financial services | fear, then relief |
| FS2 | Charged twice | Support: financial services | anger, sarcasm |
| FS3 | Cancelling your wife's card | Support: financial services | sadness (voice only) |
| FS4 | Your loan application | Support: financial services | surprise, happiness |
| FS5 | Replacing a worn card | Support: financial services | none (control) |
| HC1 | Your blood test results | Support: healthcare | fear (voice only) |
| HC2 | Moving your appointment | Support: healthcare | sadness |
| HC3 | Your mother's hip surgery | Support: healthcare | anger, then fear |
| HC4 | Booking a scan: it's twins | Support: healthcare | surprise, happiness |
| HC5 | Booking a check-up | Support: healthcare | none (control) |
| PA1v2 | Booking the celebration | Personal assistant | excitement (voice only, then words) |
| PA2 | A near miss on the way to work | Personal assistant | fear |
| PA3 | Cancelling the Rome trip | Personal assistant | sadness |
| PA4 | The third bad order | Personal assistant | disgust, then anger |
| PA5 | Booking a haircut | Personal assistant | none (control) |
| SL1 | The internet quote you asked for | Sales | enthusiasm, happiness |
| SL2 | A sales call you don't want | Sales | anger (voice only) |
| SL3 | A deal that sounds too good | Sales | sarcasm, laughter |
| SL4 | A sales call for Robert | Sales | sadness |
| SL5 | Questions about a quote | Sales | none (control) |

## Benchmarking a new model

1. **Agent.** Run the four agent definitions on the model, unchanged: system prompt, then the shared rules from
   `reference-agents/pipecat-s2s/bot.py`; the same greeting and mock tools; an `end_call` tool. Use the model's own
   turn detection and the settings conventions in `agent-configurations/`, and record the setup there.
2. **Calls.** 20 scenarios × 2 live calls, the two calls of each scenario by two different paid callers, with
   the model hidden from them. Check every call for the caller's acting and re-record weak ones with another
   caller. If both calls of a scenario fail on the agent side, add a third so the scenario has a moment to judge.
3. **Annotation.** Cut each call's emotional moment and a calm stretch of the same agent; annotate blind with
   the same questions as the methodology page, mixed with clips from models already in the results.
4. **Score.** Add the moments to a new `results/<date>/results.json` and run `validate.py`.
