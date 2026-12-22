"""Check this frozen CK-Turn-Real result for internal consistency; no API calls. The public split's figures can also be
recomputed from saved runs with `ck-turn-real score`; the private split's runs are held out with its audio."""

import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def credit(t):
    return 1 / (1 + math.exp((t - 1.5) / 0.2))


def main():
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    require(abs(credit(1.5) - 0.5) < 1e-9 and round(credit(1.0), 2) == 0.92 and round(credit(2.0), 2) == 0.08, "credit curve")
    ids = [m["id"] for m in data["models"]]
    require(len(ids) == len(set(ids)), "model ids must be unique")
    for split, facts in data["splits"].items():
        require(facts["scoredCalls"] <= facts["calls"], f"{split}: scored calls above calls")
        rows = sorted(data["models"], key=lambda m: m[split]["rank"])
        require([m[split]["rank"] for m in rows] == list(range(1, len(rows) + 1)), f"{split}: ranks must be 1..n")
        scores = [m[split]["score"]["value"] for m in rows]
        require(scores == sorted(scores, reverse=True), f"{split}: ranks must follow the score")
        for m in rows:
            r, name = m[split], f"{split} {m['name']}"
            require(r["score"]["lo"] <= round(r["score"]["value"]) <= r["score"]["hi"], f"{name}: score outside its range")
            # the score is the mean of turn-end credit and pauses waited, both on every listed moment
            require(abs(r["score"]["value"] - 50 * (r["turnEndCredit"]["value"] + r["pausesWaited"]["value"])) < 0.06, f"{name}: score formula")
            # excerpts with late customer audio are left out; coverage is the share of listed moments scored
            te, ps = r["turnEndCredit"]["n"], r["pausesWaited"]["n"]
            require(te <= facts["turnEnds"] and ps <= facts["pauses"], f"{name}: moments counted")
            require(abs(r["coverage"]["whenToSpeak"] - (te + ps) / (facts["turnEnds"] + facts["pauses"])) < 1e-3, f"{name}: coverage")
            for key, kind in (("mmHmmsKeptTalking", "mmHmms"), ("cutInsStopped", "cutIns")):
                require(abs(r["coverage"][kind] - r[key]["n"] / r[key]["planned"]) < 1e-3, f"{name}: {kind} coverage")
            over = r["talkOverPerMin"]
            require(over["lo"] <= over["value"] <= over["hi"], f"{name}: talk-over outside its range")
            require(r["turnEndCredit"]["value"] <= r["turnEndsReplied"]["value"], f"{name}: credit above replies")
            for key, planned in (("mmHmmsKeptTalking", "mmHmms"), ("cutInsStopped", "cutIns")):
                require(r[key]["planned"] == facts[planned] and r[key]["n"] <= r[key]["planned"], f"{name}: {key} counts")
            for key in ("turnEndCredit", "turnEndsReplied", "pausesWaited", "mmHmmsKeptTalking", "cutInsStopped"):
                require(0 <= r[key]["value"] <= 1, f"{name}: {key} not a share")
            for key in ("replyS", "stopS"):
                require(r[key]["p50"] <= r[key]["p90"], f"{name}: {key} p50 above p90")
            # the kinds of moment split the same turn ends and pauses, so their weighted means are the totals
            kinds = r["byMoment"]
            for part, total in (("credit", "turnEndCredit"), ("waited", "pausesWaited")):
                parts = [v for v in kinds.values() if part in v]
                require(sum(v["n"] for v in parts) == r[total]["n"], f"{name}: {part} kinds add up")
                mean = sum(v[part]["value"] * v["n"] for v in parts) / r[total]["n"]
                require(abs(mean - r[total]["value"]) < 1e-3, f"{name}: {part} kinds average to the total")
                for v in parts:
                    require(v[part]["lo"] <= v[part]["value"] <= v[part]["hi"], f"{name}: a kind outside its range")
        refs = facts["references"]
        require(refs["silence"]["score"]["value"] == 50.0, f"{split}: never speaking scores 50")
        for ref in refs.values():
            require(ref["turnEndCredit"]["n"] == facts["turnEnds"] and ref["pausesWaited"]["n"] == facts["pauses"], f"{split} {ref['name']}: moments")
            require(abs(ref["score"]["value"] - 50 * (ref["turnEndCredit"]["value"] + ref["pausesWaited"]["value"])) < 0.06, f"{split} {ref['name']}: score formula")
        require(abs(refs["timer"]["turnEndCredit"]["value"] - credit(data["scoring"]["timerS"])) < 1e-4, f"{split}: timer credit")
        score = {m["id"]: m[split]["score"]["value"] for m in rows}
        pairs = data["pairedDifferences"][split]
        require(len(pairs) == len(rows) * (len(rows) - 1) // 2, f"{split}: one paired difference per pair")
        for p in pairs:
            require(abs(p["diff"] - (score[p["a"]] - score[p["b"]])) < 0.11, f"{split}: {p['a']} - {p['b']}")
            require(p["lo"] <= round(p["diff"]) <= p["hi"], f"{split}: {p['a']} - {p['b']} outside its range")
        print(f"{split}: {len(rows)} models, {facts['excerpts']} excerpts from {facts['calls']} calls, "
              f"top {rows[0]['name']} {scores[0]}")
    print("ok")


if __name__ == "__main__":
    main()
