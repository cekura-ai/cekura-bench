"""Compare a Kuroko run on TurnBench's dev split with Spero's own dev predictions.

Spero publishes Kuroko's events for the 38 dev conversations
(``predictions-dev.json``, pinned in ``adapters/kuroko.py`` and installed by
``turn-taking-bench setup kuroko``), made with the two-person rules
(``partner=channel``, ``end_rule=policy``), whose code is not published.
This checks the adapter's reading of those rules: for every conversation,
speaker and event kind, how many of Spero's events the run reproduces within
``--tolerance`` seconds (one-to-one, in time order), and how many it adds.

    turn-taking-bench run --model kuroko --config partner=channel --split dev --out runs/kuroko-dev   # gated dev split
    python scripts/kuroko_parity.py runs/kuroko-dev/predictions-dev.json

Spero's events come from the offline model (40-second stretches, GPU) and
ours from the 20 s streaming step on CPU, so an exact match is not expected
(the model card puts the streaming answers within 0.006 and one threshold
crossing at 40 ms); a rule read differently shows as a systematic gap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from turn_taking_bench import assets
from turn_taking_bench.adapters import kuroko

KINDS = ("eot", "interruption")


def load(path: Path) -> dict[tuple[str, int, str], list[float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, int, str], list[float]] = {}
    for pred in data["predictions"]:
        for speaker in (1, 2):
            events = pred[f"speaker_{speaker}"]
            for kind in KINDS:
                out[(str(pred["conversation_id"]), speaker, kind)] = sorted(float(t) for t in events.get(kind, []))
    return out


def matched(ours: list[float], theirs: list[float], tolerance: float) -> int:
    """Greedy one-to-one matching of two sorted time lists within ``tolerance``."""
    i = j = hits = 0
    while i < len(ours) and j < len(theirs):
        if abs(ours[i] - theirs[j]) <= tolerance:
            hits, i, j = hits + 1, i + 1, j + 1
        elif ours[i] < theirs[j]:
            i += 1
        else:
            j += 1
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("predictions", type=Path, help="the run's predictions-dev.json")
    parser.add_argument("--reference", type=Path,
                        default=assets.assets_dir(kuroko.MODEL_NAME) / kuroko.KUROKO_DEV_PREDICTIONS.name)
    parser.add_argument("--tolerance", type=float, default=0.045, help="seconds (default: one answer plus a frame)")
    args = parser.parse_args()
    ours, theirs = load(args.predictions), load(args.reference)
    shared = sorted({key[0] for key in ours} & {key[0] for key in theirs}, key=int)
    report: dict[str, dict[str, int | float]] = {}
    for kind in KINDS:
        hits = n_ours = n_theirs = 0
        for cid in shared:
            for speaker in (1, 2):
                a, b = ours.get((cid, speaker, kind), []), theirs.get((cid, speaker, kind), [])
                hits += matched(a, b, args.tolerance)
                n_ours, n_theirs = n_ours + len(a), n_theirs + len(b)
        report[kind] = {
            "spero_events": n_theirs, "our_events": n_ours, "matched": hits,
            "reproduced": round(hits / n_theirs, 4) if n_theirs else None,
            "extra": n_ours - hits,
        }
    print(json.dumps({"conversations": len(shared), "tolerance_s": args.tolerance, "kinds": report}, indent=2))


if __name__ == "__main__":
    main()
