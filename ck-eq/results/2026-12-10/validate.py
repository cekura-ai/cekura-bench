"""Recompute every CK-EQ figure in results.json from its per-moment annotations, and check they match.

    python3 validate.py              # exits 1 if any published figure differs

Scoring (the same as https://benchmarks.cekura.ai/speech-to-speech/eq):
- Each emotional moment has one or two annotators' answers: [understood (1/0), voice change, tone].
- Understanding = understood. Expressiveness = voice change "Just right" and tone "Yes".
  A moment's EQ = understanding x expressiveness (all or nothing). Two annotators are averaged.
- An agent's score is the mean over its moments. Tone-only joy moments (`tone_only_joy`) carry understanding
  only: they count in understanding and the EQ score, not in expressiveness or the voice-change shares.
- 95% interval: bootstrap, 1,000 resamples with a fixed seed, resampling within voice-only and
  voice-and-words moments separately. The random number generator matches the website's, so the bounds
  reproduce exactly.
- Controls: share of routine calls where every annotator heard no unneeded emotion.
"""
import json
import math
import sys
from functools import reduce
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mean(values):
    # Left-to-right sum, like the website (Python's sum() compensates and can differ in the last digit).
    return reduce(lambda a, b: a + b, values, 0.0) / len(values) if values else None


def emotional(moments):
    return [m for m in moments if m.get("answers")]


def share(moments, f, with_tone_only=False):
    pool = [m for m in emotional(moments) if with_tone_only or not m.get("tone_only_joy")]
    return mean([mean([f(a) for a in m["answers"]]) for m in pool]) if pool else None


def fully_right(a):
    return 1 if a[0] == 1 and a[1] == "Just right" and a[2] == "Yes" else 0


def eq_score(moments):
    return share(moments, fully_right, True)


def understanding(moments):
    return share(moments, lambda a: a[0], True)


def expressiveness(moments):
    return share(moments, lambda a: 1 if a[1] == "Just right" and a[2] == "Yes" else 0)


def calm_on_controls(moments):
    controls = [m for m in moments if m["control"]]
    return mean([1 if all(x == "No" for x in m["neutral"]) else 0 for m in controls]) if controls else None


def _i32(x):
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _imul(a, b):
    return _i32((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF))


def rng(seed):
    """The website's generator (mulberry32), bit for bit."""
    state = [seed]

    def nxt():
        state[0] = _i32(state[0] + 0x6D2B79F5)
        s = state[0]
        t = _imul(_i32((s & 0xFFFFFFFF) ^ ((s & 0xFFFFFFFF) >> 15)), _i32(1 | (s & 0xFFFFFFFF)))
        t = _i32((t + _imul(_i32((t & 0xFFFFFFFF) ^ ((t & 0xFFFFFFFF) >> 7)), _i32(61 | (t & 0xFFFFFFFF))))
                 ^ (t & 0xFFFFFFFF))
        u = t & 0xFFFFFFFF
        return ((u ^ (u >> 14)) & 0xFFFFFFFF) / 4294967296

    return nxt


def interval(moments, rounds=1000):
    r = rng(7)
    groups = {}
    for m in emotional(moments):
        groups.setdefault(m["delivery"], []).append(m)
    values = []
    for _ in range(rounds):
        sample = []
        for g in groups.values():
            sample.extend(g[math.floor(r() * len(g))] for _ in g)
        values.append(eq_score(sample) or 0)
    values.sort()
    return [values[math.floor(0.025 * rounds)], values[math.ceil(0.975 * rounds) - 1]]


def summarize(data):
    out = {}
    for key, info in data["models"].items():
        mine = [m for m in data["moments"] if m["model"] == key]
        task = data["task_completion"][key]
        out[key] = {
            "agent": info["name"],
            "eq": eq_score(mine),
            "eq_ci95": interval(mine),
            "understanding": understanding(mine),
            "expressiveness": expressiveness(mine),
            "voice_change_too_little": share(mine, lambda a: 1 if a[1] == "Too little" else 0),
            "voice_change_too_much": share(mine, lambda a: 1 if a[1] == "Too much" else 0),
            "calm_on_controls": calm_on_controls(mine),
            "task_completed": f"{task['complete']}/{task['complete'] + task['failed']}",
            "emotional_moments": len(emotional(mine)),
        }
    return out


def main():
    data = json.loads((HERE / "results.json").read_text())
    got = summarize(data)
    bad = 0
    for key, published in data["summary"].items():
        for field, value in published.items():
            mine = got[key][field]
            same = (mine == value) if not isinstance(value, (float, list)) else (
                all(abs(a - b) < 1e-12 for a, b in zip(mine, value)) if isinstance(value, list) else abs(mine - value) < 1e-12)
            if not same:
                bad += 1
                print(f"MISMATCH {key} {field}: published {value}, recomputed {mine}")
    print(f"{'Agent':28} {'EQ':>5} {'95% CI':>13} {'Underst.':>9} {'Express.':>9} {'Task':>7}")
    for key in sorted(got, key=lambda k: -got[k]["eq"]):
        s = got[key]
        lo, hi = s["eq_ci95"]
        print(f"{s['agent']:28} {s['eq']:5.0%} {lo:6.0%}–{hi:<6.0%} {s['understanding']:9.0%} {s['expressiveness']:9.0%} {s['task_completed']:>7}")
    print("OK: every published figure recomputes." if not bad else f"{bad} mismatches.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
