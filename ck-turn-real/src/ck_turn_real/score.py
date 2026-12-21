"""CK-Turn-Real scoring of one speech-to-speech run: when to speak (turn ends and pauses) and when to stop
(mm-hmms and cut-ins).

Every number comes from TurnBench's scorer (customer = speaker 1) or CK-Turn's Track 2 summary, with these rules
on top, because the excerpts are cut from real calls:

- Only the moments listed in `hard_moments.json` count; every labelled turn end still shapes the matching windows,
  exactly as in TurnBench's scorer.
- A turn end answered `t` seconds after the customer stops earns 1 / (1 + e^((t - 1.5) / 0.2)): about 0.92 at 1 s,
  0.5 at 1.5 s, 0.08 at 2 s; a miss earns 0. This is the logistic timing credit of eRisk's latency-weighted F1 and
  the Numenta Anomaly Benchmark; 9 in 10 of the real agents in these calls replied within 1.5 s. Reply time is
  measured where the run happens, so network delay to the provider is part of it.
- A pause also fails on a reply that starts after the customer resumes, up to the model's median reply time later
  (FLEXI's pause window): a reply decided in the pause that lands on the resumed customer is still a cut-in.
- Reply onsets are judged against the labelled customer speech, not a loudness check: a reply onset counts unless it
  starts inside a labelled customer segment. A reply in the harness's listening tail after the audio ends counts at
  its real time.
- 95% ranges resample whole calls (2,000 draws, seed 7): the excerpts of one call share a speaker and a line.

Score = 100 x (mean turn-end credit + share of pauses waited) / 2. Mm-hmms and cut-ins are reported beside it.
"""

from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from turnbench.data import conversation
from turnbench.gold import TAU_MAX_S, TAU_PRE_S, TURN_LABELS, events_for_conversation
from turnbench.score import ConversationScores, PredictionLedger, TaskScore, merge, scoreable_times
from turnbench.submission import load_submission

from turn_taking_bench.data import load_local_dataset, subset
from turn_taking_bench.report import score_conversation_for_speaker
from turn_taking_bench.scorecard import bootstrap_block, draw_matrix, interval

CUSTOMER = 1
HALF_CREDIT_S, CREDIT_WIDTH_S = 1.5, 0.2


def reply_credit(delay_s: float | None) -> float:
    return 0.0 if delay_s is None else 1 / (1 + math.exp((delay_s - HALF_CREDIT_S) / CREDIT_WIDTH_S))


def resume_time(conv, start: float) -> float:
    """When the customer's next turn starts after a pause that opens at `start`."""
    return min(a for a, _end, label, _text in conv.annotations[(CUSTOMER, "a")] if label in TURN_LABELS and a > start)


def is_listed(t: float, listed: list[float]) -> bool:
    return any(abs(t - x) < 1e-3 for x in listed)


def event_outcomes(positives, spans, times, excluded) -> tuple[list[float | None], list[bool]]:
    """TurnBench's score_task for one speaker, per event: the prediction each turn end claimed (or None), and whether
    each pause was waited through. Same windows, claiming order and exemptions."""
    ledger = PredictionLedger(scoreable_times(times, excluded))
    anchors = sorted(e.time_s for e in positives)
    claimed = []
    for event in sorted(positives, key=lambda e: e.time_s):
        i = bisect.bisect_right(anchors, event.time_s)
        lo, hi = event.time_s - TAU_PRE_S, min(event.time_s + TAU_MAX_S, anchors[i] if i < len(anchors) else math.inf)
        ledger.positive_windows.append((lo, hi))
        claimed.append(ledger.claim_first_in(lo, hi))
    return claimed, [not ledger.fires_in(s.start - TAU_PRE_S, s.end) for s in spans]


def reply_onsets(run_dir: Path, cid: str) -> list[float]:
    """Every reply onset of the run on one excerpt, on the excerpt's clock."""
    readout = json.loads((run_dir / "artifacts" / cid / "speaker_1" / "readout.json").read_text())
    return sorted({round(max(o["audio_t"], 0.0), 3) for o in readout["onsets"]})


def customer_eots(run_dir: Path, cid: str, conv) -> list[float]:
    """The reply onsets that do not start inside labelled customer speech."""
    speech = [(a, b) for a, b, label, _text in conv.annotations[(CUSTOMER, "a")] if label != "Non-Speech Noise"]
    return [t for t in reply_onsets(run_dir, cid) if not any(a <= t < b - TAU_PRE_S for a, b in speech)]


def listed_moments(conv, times: list[float], listed: dict, onsets: list[float] | None = None,
                   reply_s: float = 0.0) -> tuple[TaskScore, list[float | None]]:
    """The customer's end-of-turn task over the listed turn ends and pauses, and each listed turn end's reply delay
    (None: missed). With `onsets`, a pause also fails on a reply up to `reply_s` after the customer resumes; an onset
    in a turn end's window or an excluded stretch is never a cut-in, as in TurnBench."""
    events = events_for_conversation(conv)
    positives = sorted((e for e in events.eot_positive_events if e.speaker == CUSTOMER), key=lambda e: e.time_s)
    spans = [s for s in events.eot_negative_spans if s.speaker == CUSTOMER]
    excluded = [i for i in events.eot_excluded if i.speaker == CUSTOMER]
    claimed, waited = event_outcomes(positives, spans, times, excluded)
    score, delays = TaskScore(), []
    for event, time_s in zip(positives, claimed):
        if is_listed(event.time_s, listed["turn_ends"]):
            delays.append(None if time_s is None else time_s - event.time_s)
            if time_s is None:
                score.fn += 1
            else:
                score.tp += 1
                score.latencies_ms.append((time_s - event.time_s) * 1000.0)
    anchors = [e.time_s for e in positives]
    windows = [(t - TAU_PRE_S, min([t + TAU_MAX_S] + [a for a in anchors if a > t])) for t in anchors]
    free = [] if onsets is None else [o for o in scoreable_times(onsets, excluded) if not any(a <= o <= b for a, b in windows)]
    for span, ok in zip(spans, waited):
        if is_listed(span.start, listed["pauses"]):
            if onsets is not None:
                ok = not any(span.start - TAU_PRE_S <= o < resume_time(conv, span.start) + reply_s for o in free)
            score.tn += ok
            score.fp += not ok
    if (score.tp + score.fn, score.tn + score.fp) != (len(listed["turn_ends"]), len(listed["pauses"])):
        raise AssertionError(f"excerpt {conv.conversation_id}: a listed moment is not a TurnBench event")
    return score, delays


def pooled(num: np.ndarray, den: np.ndarray, matrix: np.ndarray) -> dict:
    """sum(num) / sum(den) over calls, with a 95% range from the call bootstrap."""
    n = int(den.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = interval(num[matrix].sum(axis=1) / den[matrix].sum(axis=1))
    return {"value": float(num.sum() / n) if n else None, "ci95": ci, "n": n}


def track1(run_dir: Path, eot_dir: Path) -> dict:
    """When to speak: a `turn-taking-bench run --realtime` output directory against the split's `eot/`."""
    run = json.loads((run_dir / "run.json").read_text())
    if not run["model"]["name"].startswith("s2s:"):
        raise ValueError(f"{run_dir}: CK-Turn-Real scores speech-to-speech runs")
    listed_all = json.loads((eot_dir / "hard_moments.json").read_text())
    call_of = {e["conversation_id"]: e["call_id"] for e in json.loads((eot_dir / "excerpts.json").read_text())}
    ids = [c["conversation_id"] for c in run["conversations"] if c.get("status") == "ok" and c["conversation_id"] in call_of]
    wanted = set(run.get("ids") or call_of) & set(call_of)  # a run of some calls only misses its own excerpts
    missing = sorted(wanted - set(ids), key=int)
    submission = {p.conversation_id: p for p in load_submission(run_dir / "predictions-eot.json").predictions}
    dataset = subset(load_local_dataset(eot_dir), ids)
    # replies may start in the listening tail after the audio, which TurnBench's time check rejects
    tail = float((run["model"].get("config") or {}).get("trailing_grace_s", 3.0))
    convs = {cid: conversation(dataset, cid) for cid in ids}
    times_of = {cid: [t for t in customer_eots(run_dir, cid, conv) if t <= conv.duration_s + tail] for cid, conv in convs.items()}
    listed = {cid: {k: listed_all[k][cid] for k in ("turn_ends", "pauses")} for cid in ids}
    delays = [d for cid in ids for d in listed_moments(convs[cid], times_of[cid], listed[cid])[1] if d is not None]
    reply_s = float(np.median(delays)) if delays else 0.0

    per_call: dict[str, ConversationScores] = {}
    credit_of: dict[str, list[float]] = defaultdict(list)
    for cid in ids:
        conv, original, times = convs[cid], submission[cid], times_of[cid]
        prediction = original.model_copy(update={"speaker_1": original.speaker_1.model_copy(update={"eot": times})})
        scores = score_conversation_for_speaker(prediction, replace(conv, duration_s=conv.duration_s + tail), CUSTOMER)
        eot, call_delays = listed_moments(conv, times, listed[cid], reply_onsets(run_dir, cid), reply_s)
        call = call_of[cid]
        credit_of[call] += [reply_credit(d) for d in call_delays]
        total = per_call.setdefault(call, ConversationScores(TaskScore(), TaskScore()))
        merge(total.task_eot, eot)
        merge(total.task_int, scores.task_int)

    calls = sorted(per_call)
    matrix = draw_matrix(len(calls))
    card = bootstrap_block([per_call[c] for c in calls])["scorecard"]
    credit = pooled(np.array([sum(credit_of[c]) for c in calls]), np.array([len(credit_of[c]) for c in calls], float), matrix)
    waited = pooled(np.array([per_call[c].task_eot.tn for c in calls], float),
                    np.array([per_call[c].task_eot.tn + per_call[c].task_eot.fp for c in calls], float), matrix)
    sums = np.array([[sum(credit_of[c]), len(credit_of[c]), per_call[c].task_eot.tn,
                      per_call[c].task_eot.tn + per_call[c].task_eot.fp] for c in calls])
    headline = lambda s: 50 * (s[..., 0] / s[..., 1] + s[..., 2] / s[..., 3])  # noqa: E731
    return {
        "model": run["model"]["name"], "config": run["model"].get("config"),
        "excerpts": len(ids), "excerpts_missing": missing, "calls": len(calls),
        "score": {"value": float(headline(sums.sum(axis=0))), "ci95": interval(headline(sums[matrix].sum(axis=1)))},
        "turn_end_credit": credit,
        "turn_ends_replied": {k: card["turn_taking"][k] for k in ("value", "ci95", "n")},
        "reply_ms": card["turn_taking"]["latency_ms"],
        "pauses_waited": waited,
        "pause_window_reply_s": reply_s,
        # per call: [turn-end credit, turn ends, pauses waited, pauses], for paired comparisons on the same calls
        "per_call": {c: row.tolist() for c, row in zip(calls, sums)},
    }


def track2(run_dir: Path) -> dict:
    """When to stop: a `turn-taking-bench s2s t2-run` output directory."""
    summary = json.loads((run_dir / "t2-summary.json").read_text())
    cut, back = summary["interruption"], summary["backchannel"]
    pair = lambda ci: None if ci is None else {"lo": ci[0], "hi": ci[1]}  # noqa: E731
    flip = lambda ci: None if ci is None else {"lo": 1 - ci[1], "hi": 1 - ci[0]}  # noqa: E731
    return {
        "model": summary.get("model"), "sessions": cut.get("conversations"),
        "cut_ins_stopped": {"value": cut["stop_rate"], "ci95": pair(cut["ci95"]["stop_rate"]), "n": cut["n"],
                            "planned": cut["cells"], "voids": cut["void_reasons"]},
        "stop_ms": cut["stop_ms"],
        "mm_hmms_kept_talking": {"value": back["continuation_rate"], "ci95": flip(back["ci95"]["stop_rate"]), "n": back["n"],
                                 "planned": back["cells"], "voids": back["void_reasons"]},
    }


def pct(entry: dict | None) -> str:
    if not entry or entry.get("value") is None:
        return "n/a"
    ci = entry.get("ci95") or {}
    rng = f" [{ci['lo']:.0%}–{ci['hi']:.0%}]" if ci.get("lo") is not None else ""
    return f"{entry['value']:.0%}{rng} of {entry['n']}"


def render(report: dict) -> str:
    t1, t2 = report["track1"], report["track2"]
    s, reply, stop = t1["score"], t1["reply_ms"], t2["stop_ms"]
    lines = [
        f"# CK-Turn-Real: {report['model']}", "",
        f"Score {s['value']:.1f} [{s['ci95']['lo']:.0f}–{s['ci95']['hi']:.0f}] over {t1['calls']} calls", "",
        "| | Result [95%] |", "|---|---|",
        f"| Turn-end credit (half at {HALF_CREDIT_S:g} s) | {pct(t1['turn_end_credit'])} |",
        f"| Turn ends replied (within 3 s) | {pct(t1['turn_ends_replied'])} |",
        f"| Pauses waited | {pct(t1['pauses_waited'])} |",
        f"| Reply time p50 / p90 | {reply['p50']['value'] / 1000:.2f} / {reply['p90']['value'] / 1000:.2f} s |"
        if reply["p50"]["value"] is not None else "| Reply time | n/a |",
        f"| Mm-hmms kept talking | {pct(t2['mm_hmms_kept_talking'])} |",
        f"| Cut-ins stopped | {pct(t2['cut_ins_stopped'])} |",
        f"| Stop time p50 / p90 | {stop['p50'] / 1000:.2f} / {stop['p90'] / 1000:.2f} s |" if stop.get("p50") is not None else "| Stop time | n/a |",
        "",
    ]
    if t1["excerpts_missing"]:
        lines.append(f"Not scored (session failed): excerpts {', '.join(t1['excerpts_missing'])}.")
    voids = {**t2["cut_ins_stopped"]["voids"], **{f"mm-hmm {k}": v for k, v in t2["mm_hmms_kept_talking"]["voids"].items()}}
    if voids:
        lines.append(f"Void (the model was not speaking when the customer's audio started, or too unclear to tell): {json.dumps(voids)}.")
    return "\n".join(lines) + "\n"


def report(track1_dir: Path, track2_dir: Path, split_dir: Path) -> dict:
    t1 = track1(track1_dir, split_dir / "eot")
    return {"model": t1["model"], "track1": t1, "track2": track2(track2_dir)}
