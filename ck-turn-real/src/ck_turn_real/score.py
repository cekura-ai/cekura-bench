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
  its real time. Replies that start inside customer speech are counted beside the score, per minute of audio, as
  replies started over the customer.
- A pause also fails when the model is heard talking in it for 0.1 s or more, a reply that started earlier included:
  its audio above -50 dBFS on a realtime player's clock, cut where the client discarded it at the provider's
  interrupt signal.
- An excerpt in which customer audio was sent more than 25 ms late is left out, as are failed sessions. A result
  that scores fewer than 80% of its listed or planned moments is marked indicative (CK-Turn's rule).
- 95% ranges resample whole calls (2,000 draws, seed 7): the excerpts of one call share a speaker and a line.

Score = 100 x (mean turn-end credit + share of pauses waited) / 2. Mm-hmms and cut-ins are reported beside it; a
cut-in passes only if the model goes quiet within 1 s of the customer's audio starting.

`references` scores three answers that need no model the same way: never speaking (50 by construction), a silence
timer that replies 1.3 s after the customer goes quiet, and the call's real agent from its labelled speech.

The same moments are also reported by kind (`MOMENT_KINDS`): turn ends where the customer only says "yes" or "okay"
(the words of a mm-hmm) and longer ones, and pauses shorter or longer than 1.3 s, which splits the 1 to 2 s pauses
about in half.
"""

from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from turnbench.data import conversation
from turnbench.gold import TAU_MAX_S, TAU_PRE_S, TURN_LABELS, events_for_conversation
from turnbench.score import ConversationScores, PredictionLedger, TaskScore, merge, scoreable_times

from turn_taking_bench.data import load_local_dataset, subset
from turn_taking_bench.author import service_bridge
from turn_taking_bench.s2s.authored_speech import WINDOW_S as STOP_LIMIT_S
from turn_taking_bench.scorecard import bootstrap_block, draw_matrix, interval

CUSTOMER = 1
HALF_CREDIT_S, CREDIT_WIDTH_S = 1.5, 0.2
LONG_PAUSE_S = 1.3
HEARD_DBFS, HEARD_GAP_S = -50.0, 0.2  # Track 2's speech level; gaps shorter than its 200 ms speech-free rule
TALK_MIN_S = 0.1  # heard speech in a pause that fails it, so a reply's last frame is not a cut-in
TIMER_S = 1.3  # a plain cascade: 0.8 s of silence, then 0.5 s to first audio
LOW_COVERAGE = 0.8  # CK-Turn's line: below it a result is indicative
ONE_WORD = "just okay/yeah"  # hard_moments.json's tag for a turn that is only "okay", "yes" or the like
MOMENT_KINDS = {
    "one_word_turn_ends": 'Turn ends that are only "yes" or "okay"',
    "longer_turn_ends": "Longer turn ends",
    "short_pauses": f"Pauses under {LONG_PAUSE_S:g} s",
    "long_pauses": f"Pauses of {LONG_PAUSE_S:g} s or longer",
}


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


def reply_onsets(art: Path) -> list[float]:
    """Every reply onset of the run on one excerpt, on the excerpt's clock."""
    readout = json.loads((art / "readout.json").read_text())
    return sorted({round(max(o["audio_t"], 0.0), 3) for o in readout["onsets"]})


def heard_speech(art: Path) -> list[tuple[float, float]]:
    """The model's speech as the customer heard it, on the excerpt's clock: loud 10 ms frames of its audio on a
    realtime player's clock, ending where the player discarded audio at the provider's interrupt signal. A fixed level
    (Track 2's), since a stream padded with digital silence has no noise floor to measure against."""
    if not (art / "agent.wav").is_file():
        return []
    audio = service_bridge.audio()
    timelines = json.loads((art / "timelines.json").read_text())
    timeline = audio.AudioTimeline.from_json(timelines["agent"])
    pcm, rate = audio.read_wav(art / "agent.wav")
    step = rate // 100
    x = np.frombuffer(pcm, "<i2")[: len(pcm) // 2 // step * step].astype(float) / 32768
    loud = 10 * np.log10(np.mean(x.reshape(-1, step) ** 2, axis=1) + 1e-12) > HEARD_DBFS
    spans: list[list[float]] = []
    for frame in np.flatnonzero(loud):
        sample = int(frame) * step
        at = timeline.playout_time_of_sample(sample)
        if at >= timeline.playout_span(timeline.chunk_of_sample(sample).seq)[1]:
            continue  # cut before the player reached it
        at -= timelines["audio_origin"]
        if spans and at - spans[-1][1] < HEARD_GAP_S:
            spans[-1][1] = at + step / rate
        else:
            spans.append([at, at + step / rate])
    return [(a, b) for a, b in spans]


def customer_speech(conv) -> list[tuple[float, float]]:
    return [(a, b) for a, b, label, _text in conv.annotations[(CUSTOMER, "a")] if label != "Non-Speech Noise"]


def over_customer(t: float, speech: list[tuple[float, float]]) -> bool:
    """A reply that starts inside labelled customer speech: the model talking over the customer, not a turn end."""
    return any(a <= t < b - TAU_PRE_S for a, b in speech)


def talked(heard: list[tuple[float, float]] | None, start: float, end: float) -> bool:
    return heard is not None and sum(max(0.0, min(b, end) - max(a, start)) for a, b in heard) >= TALK_MIN_S


def listed_moments(conv, times: list[float], listed: dict, onsets: list[float] | None = None, reply_s: float = 0.0,
                   heard: list[tuple[float, float]] | None = None
                   ) -> tuple[TaskScore, list[tuple[float, float | None]], list[tuple[float, bool]]]:
    """The customer's end-of-turn task over the listed turn ends and pauses, each listed turn end with its reply
    delay (None: missed), and each listed pause with whether it was waited through. With `onsets`, a pause also fails
    on a reply up to `reply_s` after the customer resumes; an onset in a turn end's window or an excluded stretch is
    never a cut-in, as in TurnBench. With `heard`, a pause also fails when the model is heard talking in it, a reply
    that started earlier included."""
    events = events_for_conversation(conv)
    positives = sorted((e for e in events.eot_positive_events if e.speaker == CUSTOMER), key=lambda e: e.time_s)
    spans = [s for s in events.eot_negative_spans if s.speaker == CUSTOMER]
    excluded = [i for i in events.eot_excluded if i.speaker == CUSTOMER]
    claimed, waited = event_outcomes(positives, spans, times, excluded)
    score, delays, pauses = TaskScore(), [], []
    for event, time_s in zip(positives, claimed):
        if is_listed(event.time_s, listed["turn_ends"]):
            delays.append((event.time_s, None if time_s is None else time_s - event.time_s))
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
            resume = resume_time(conv, span.start)
            if onsets is not None:
                ok = not any(span.start - TAU_PRE_S <= o < resume + reply_s for o in free)
            ok = ok and not talked(heard, span.start, resume)
            score.tn += ok
            score.fp += not ok
            pauses.append((span.start, ok))
    if (score.tp + score.fn, score.tn + score.fp) != (len(listed["turn_ends"]), len(listed["pauses"])):
        raise AssertionError(f"excerpt {conv.conversation_id}: a listed moment is not a TurnBench event")
    return score, delays, pauses


def pooled(num: np.ndarray, den: np.ndarray, matrix: np.ndarray) -> dict:
    """sum(num) / sum(den) over calls, with a 95% range from the call bootstrap."""
    n = int(den.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = interval(num[matrix].sum(axis=1) / den[matrix].sum(axis=1))
    return {"value": float(num.sum() / n) if n else None, "ci95": ci, "n": n}


def split_listing(eot_dir: Path) -> tuple[dict, dict]:
    listed_all = json.loads((eot_dir / "hard_moments.json").read_text())
    call_of = {e["conversation_id"]: e["call_id"] for e in json.loads((eot_dir / "excerpts.json").read_text())}
    return listed_all, call_of


def score_moments(convs: dict, call_of: dict, listed_all: dict, replies: dict, tail: float) -> dict:
    """When to speak over the given excerpts. `replies[excerpt]` is (reply onsets, heard speech or None)."""
    ids = list(convs)
    listed = {cid: {k: listed_all[k][cid] for k in ("turn_ends", "pauses")} for cid in ids}
    speech = {cid: customer_speech(conv) for cid, conv in convs.items()}
    times_of = {cid: [t for t in replies[cid][0] if not over_customer(t, speech[cid]) and t <= convs[cid].duration_s + tail]
                for cid in ids}
    one_word = defaultdict(list)
    for moment in listed_all["moments"]:
        if ONE_WORD in moment["why_hard"]:
            one_word[moment["excerpt"]].append(moment["t"])
    delays = [d for cid in ids for _t, d in listed_moments(convs[cid], times_of[cid], listed[cid])[1] if d is not None]
    reply_s = float(np.median(delays)) if delays else 0.0

    per_call: dict[str, ConversationScores] = {}
    credit_of: dict[str, list[float]] = defaultdict(list)
    over_of: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # per call: [replies over the customer, minutes]
    # per call and kind: [sum, count, replied] (turn ends: sum of credit; pauses: pauses waited)
    kinds_of: dict[str, dict[str, list[float]]] = defaultdict(lambda: {k: [0.0, 0, 0] for k in MOMENT_KINDS})
    for cid in ids:
        conv, (onsets, heard) = convs[cid], replies[cid]
        eot, call_delays, call_pauses = listed_moments(conv, times_of[cid], listed[cid], onsets, reply_s, heard)
        call = call_of[cid]
        credit_of[call] += [reply_credit(d) for _t, d in call_delays]
        over_of[call][0] += sum(over_customer(t, speech[cid]) for t in onsets)
        over_of[call][1] += conv.duration_s / 60
        for t, d in call_delays:
            row = kinds_of[call]["one_word_turn_ends" if is_listed(t, one_word[cid]) else "longer_turn_ends"]
            row[0] += reply_credit(d)
            row[1] += 1
            row[2] += d is not None
        for start, ok in call_pauses:
            row = kinds_of[call]["long_pauses" if resume_time(conv, start) - start >= LONG_PAUSE_S else "short_pauses"]
            row[0] += ok
            row[1] += 1
        merge(per_call.setdefault(call, ConversationScores(TaskScore(), TaskScore())).task_eot, eot)

    calls = sorted(per_call)
    matrix = draw_matrix(len(calls))
    card = bootstrap_block([per_call[c] for c in calls])["scorecard"]
    credit = pooled(np.array([sum(credit_of[c]) for c in calls]), np.array([len(credit_of[c]) for c in calls], float), matrix)
    waited = pooled(np.array([per_call[c].task_eot.tn for c in calls], float),
                    np.array([per_call[c].task_eot.tn + per_call[c].task_eot.fp for c in calls], float), matrix)
    over = np.array([over_of[c] for c in calls])
    talk_over = {**pooled(over[:, 0], over[:, 1], matrix), "n": int(over[:, 0].sum()), "minutes": float(over[:, 1].sum())}
    sums = np.array([[sum(credit_of[c]), len(credit_of[c]), per_call[c].task_eot.tn,
                      per_call[c].task_eot.tn + per_call[c].task_eot.fp] for c in calls])
    by_moment = {}
    for kind in MOMENT_KINDS:
        value, count, replied = (np.array([kinds_of[c][kind][i] for c in calls], float) for i in range(3))
        entry = {"credit" if kind.endswith("turn_ends") else "waited": pooled(value, count, matrix)}
        if kind.endswith("turn_ends"):
            entry["replied"] = pooled(replied, count, matrix)
        by_moment[kind] = entry
    return {
        "calls": len(calls),
        "score": {"value": float(headline(sums.sum(axis=0))), "ci95": interval(headline(sums[matrix].sum(axis=1)))},
        "turn_end_credit": credit,
        "turn_ends_replied": {k: card["turn_taking"][k] for k in ("value", "ci95", "n")},
        "reply_ms": card["turn_taking"]["latency_ms"],
        "pauses_waited": waited,
        "pause_window_reply_s": reply_s,
        "talk_over_per_min": talk_over,
        "by_moment": by_moment,
        # per call: [turn-end credit, turn ends, pauses waited, pauses], for paired comparisons on the same calls
        "per_call": {c: row.tolist() for c, row in zip(calls, sums)},
    }


def headline(s: np.ndarray) -> np.ndarray:
    return 50 * (s[..., 0] / s[..., 1] + s[..., 2] / s[..., 3])


def track1(run_dir: Path, eot_dir: Path) -> dict:
    """When to speak: a `turn-taking-bench run --realtime` output directory against the split's `eot/`."""
    run = json.loads((run_dir / "run.json").read_text())
    if not run["model"]["name"].startswith("s2s:"):
        raise ValueError(f"{run_dir}: CK-Turn-Real scores speech-to-speech runs")
    listed_all, call_of = split_listing(eot_dir)
    ok = [c["conversation_id"] for c in run["conversations"] if c.get("status") == "ok" and c["conversation_id"] in call_of]
    wanted = set(run.get("ids") or call_of) & set(call_of)  # a run of some calls only misses its own excerpts
    art = {cid: run_dir / "artifacts" / cid / "speaker_1" for cid in ok}
    late = sorted((c for c in ok if json.loads((art[c] / "readout.json").read_text())["pacing"]["pacing_void"]), key=int)
    ids = [c for c in ok if c not in late]
    missing = sorted(wanted - set(ok), key=int)
    dataset = subset(load_local_dataset(eot_dir), ids)
    convs = {cid: conversation(dataset, cid) for cid in ids}
    replies = {cid: (reply_onsets(art[cid]), heard_speech(art[cid])) for cid in ids}
    # replies may start in the listening tail after the audio, which TurnBench's time check rejects
    tail = float((run["model"].get("config") or {}).get("trailing_grace_s", 3.0))
    moments = lambda cids: sum(len(listed_all[k][c]) for c in cids for k in ("turn_ends", "pauses"))  # noqa: E731
    return {
        "model": run["model"]["name"], "config": run["model"].get("config"),
        "excerpts": len(ids), "excerpt_ids": ids, "excerpts_missing": missing, "excerpts_late_audio": late,
        "coverage": moments(ids) / moments(wanted),
        **score_moments(convs, call_of, listed_all, replies, tail),
    }


def references(eot_dir: Path, ids: list[str] | None = None) -> dict:
    """The same scoring for three answers that need no model: never speaking; a silence timer that replies
    `TIMER_S` after the customer goes quiet; and the call's real agent (its labelled speech, on a line with no
    network delay). Turn ends were picked where the real agent replied within 2 s, so its row is a ceiling."""
    listed_all, call_of = split_listing(eot_dir)
    ids = [c for c in (ids or call_of) if c in listed_all["turn_ends"]]
    dataset = subset(load_local_dataset(eot_dir), ids)
    convs = {cid: conversation(dataset, cid) for cid in ids}
    tail = 3.0
    silence = {cid: ([], []) for cid in ids}
    timer = {}
    for cid, conv in convs.items():
        merged: list[list[float]] = []
        for a, b in sorted(customer_speech(conv)):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        nexts = [a for a, _b in merged[1:]] + [conv.duration_s + tail]
        timer[cid] = ([b + TIMER_S for (_a, b), nxt in zip(merged, nexts) if nxt - b >= TIMER_S], None)
    agents = {cid: ([a for a, b, label, _text in conv.annotations[(2, "a")] if label != "Non-Speech Noise"],
                    [(a, b) for a, b, label, _text in conv.annotations[(2, "a")] if label != "Non-Speech Noise"])
              for cid, conv in convs.items()}
    return {name: score_moments(convs, call_of, listed_all, replies, tail)
            for name, replies in (("silence", silence), ("timer", timer), ("real_agents", agents))}


def track2(run_dir: Path) -> dict:
    """When to stop: a `turn-taking-bench s2s t2-run` output directory."""
    summary = json.loads((run_dir / "t2-summary.json").read_text())
    cut, back = summary["interruption"], summary["backchannel"]
    pair = lambda ci: None if ci is None else {"lo": ci[0], "hi": ci[1]}  # noqa: E731
    flip = lambda ci: None if ci is None else {"lo": 1 - ci[1], "hi": 1 - ci[0]}  # noqa: E731
    return {
        "model": summary.get("model"), "sessions": cut.get("conversations"),
        "cut_ins_stopped": {"value": cut["stop_rate"], "ci95": pair(cut["ci95"]["stop_rate"]), "n": cut["n"],
                            "planned": cut["cells"], "coverage": cut["n"] / cut["cells"], "voids": cut["void_reasons"]},
        "stop_ms": cut["stop_ms"],
        "mm_hmms_kept_talking": {"value": back["continuation_rate"], "ci95": flip(back["ci95"]["stop_rate"]), "n": back["n"],
                                 "planned": back["cells"], "coverage": back["n"] / back["cells"], "voids": back["void_reasons"]},
    }


def pct(entry: dict | None) -> str:
    if not entry or entry.get("value") is None:
        return "n/a"
    ci = entry.get("ci95") or {}
    rng = f" [{ci['lo']:.0%}–{ci['hi']:.0%}]" if ci.get("lo") is not None else ""
    return f"{entry['value']:.0%}{rng} of {entry['n']}"


def render(report: dict) -> str:
    t1, t2, refs = report["track1"], report["track2"], report["references"]
    s, reply, stop, over = t1["score"], t1["reply_ms"], t2["stop_ms"], t1["talk_over_per_min"]
    lines = [
        f"# CK-Turn-Real: {report['model']}", "",
        f"Score {s['value']:.1f} [{s['ci95']['lo']:.0f}–{s['ci95']['hi']:.0f}] over {t1['calls']} calls. On the same excerpts, "
        f"never speaking scores {refs['silence']['score']['value']:.1f}, a {TIMER_S:g} s silence timer "
        f"{refs['timer']['score']['value']:.1f} and the real agents {refs['real_agents']['score']['value']:.1f}.", "",
        "| | Result [95%] |", "|---|---|",
        f"| Turn-end credit (half at {HALF_CREDIT_S:g} s) | {pct(t1['turn_end_credit'])} |",
        f"| Turn ends replied (within 3 s) | {pct(t1['turn_ends_replied'])} |",
        f"| Pauses waited | {pct(t1['pauses_waited'])} |",
        f"| Reply time p50 / p90 | {reply['p50']['value'] / 1000:.2f} / {reply['p90']['value'] / 1000:.2f} s |"
        if reply["p50"]["value"] is not None else "| Reply time | n/a |",
        f"| Replies started over the customer | {over['value']:.2f} a minute [{over['ci95']['lo']:.2f}–{over['ci95']['hi']:.2f}],"
        f" {over['n']} in {over['minutes']:.0f} min |",
        f"| Mm-hmms kept talking | {pct(t2['mm_hmms_kept_talking'])} |",
        f"| Cut-ins stopped (within {STOP_LIMIT_S:g} s) | {pct(t2['cut_ins_stopped'])} |",
        f"| Stop time p50 / p90 | {stop['p50'] / 1000:.2f} / {stop['p90'] / 1000:.2f} s |" if stop.get("p50") is not None else "| Stop time | n/a |",
        "",
    ]
    lines += ["| By kind of moment | Result [95%] |", "|---|---|"]
    for kind, label in MOMENT_KINDS.items():
        entry = t1["by_moment"][kind]
        lines.append(f"| {label}: turn-end credit | {pct(entry['credit'])} |" if "credit" in entry
                     else f"| {label}: waited | {pct(entry['waited'])} |")
    lines.append("")
    for name, coverage in (("listed turn ends and pauses", t1["coverage"]),
                           ("planned mm-hmms", t2["mm_hmms_kept_talking"]["coverage"]),
                           ("planned cut-ins", t2["cut_ins_stopped"]["coverage"])):
        if coverage < LOW_COVERAGE:
            lines.append(f"Only {coverage:.0%} of the {name} could be scored: read that result as indicative.")
    if t1["excerpts_missing"]:
        lines.append(f"Not scored (session failed): excerpts {', '.join(t1['excerpts_missing'])}.")
    if t1["excerpts_late_audio"]:
        lines.append(f"Not scored (customer audio sent more than 25 ms late): excerpts {', '.join(t1['excerpts_late_audio'])}.")
    voids = {**t2["cut_ins_stopped"]["voids"], **{f"mm-hmm {k}": v for k, v in t2["mm_hmms_kept_talking"]["voids"].items()}}
    if voids:
        lines.append(f"Void (the model was not speaking when the customer's audio started, or too unclear to tell): {json.dumps(voids)}.")
    return "\n".join(lines) + "\n"


def report(track1_dir: Path, track2_dir: Path, split_dir: Path) -> dict:
    t1 = track1(track1_dir, split_dir / "eot")
    refs = references(split_dir / "eot", t1["excerpt_ids"])
    return {"model": t1["model"], "track1": t1, "track2": track2(track2_dir),
            "references": {name: {k: ref[k] for k in ("score", "turn_end_credit", "pauses_waited", "talk_over_per_min")}
                           for name, ref in refs.items()}}
