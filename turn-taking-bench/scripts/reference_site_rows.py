"""Add an end-of-turn reference row (like Deepgram Flux or Reson8 Rumble-2) to the
website's turn-taking data, from the ``report.json`` files of its runs.

``turn-taking-bench site-export`` refreshes the ranked rows from a full merged
run root and cannot add a reference. This script adds one reference from its
own runs, with the same helpers, so its numbers are computed exactly as
site-export computes everyone else's:

* one private result row per condition and one public-set row, from the
  report's caller scorecard (score, 95% interval, pause handling, turn taking,
  P50 reply time, scored calls);
* the model block (insights and setup from ``--meta``; reference status, no
  rank, no cut-in results, stability = the largest drop from the quiet room,
  gaps from ``--meta`` or the standard reference note);
* the breakdowns by family, call kind and caller voice, from the report's
  per-call caller counts and the dataset's ``ground_truth.json``.

Rows are appended and the model block and breakdowns go right after
``--after``; nothing already published changes. ``--check NAME`` instead
rebuilds an existing reference from its reports and compares it with the site,
writing nothing (Reson8 Rumble-2 reproduces exactly).

Layout: ``--runs DIR/<condition>/report.json``,
``--datasets DIR/<condition>/t1-<condition>/ground_truth.json``,
``--public-run DIR/report.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from turn_taking_bench.report import authored_groups
from turn_taking_bench.site_export import _compact, breakdown

GAPS = ['Reference systems have no cut-in or "mm-hmm" results: only the end-of-turn test applies to them']


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def row(report: dict[str, Any], name: str, slug: str, condition: str, private: bool) -> dict[str, Any]:
    card = report["blocks"]["caller"]["scorecard"]
    if report["partial"] or card["overall"]["value"] is None:
        raise SystemExit(f"{condition}: partial report or no end-of-turn score")
    out = {
        "model": name, "slug": slug, "condition": condition,
        "overall": card["overall"]["value"], "overallLo": card["overall"]["ci95"]["lo"], "overallHi": card["overall"]["ci95"]["hi"],
        "pauseHandling": card["pause_handling"]["value"], "turnTaking": card["turn_taking"]["value"],
        "latencyP50Ms": card["turn_taking"]["latency_ms"]["p50"]["value"],
        "scored": report["conversations_scored"], "total": report["conversations_in_split"],
        "status": "reference", "rank": None,
    }
    if private:
        out["note"] = ""
    return out


def calls(report: dict[str, Any]) -> dict[str, np.ndarray]:
    per = report["blocks"]["caller"]["per_conversation"]
    counts = {cid: np.array([v["eot"][k] for k in ("tp", "fn", "fp", "tn")], dtype=float) for cid, v in per.items()}
    if len(counts) != report["conversations_scored"]:
        raise SystemExit(f"{len(counts)} calls in per_conversation, report says {report['conversations_scored']} scored")
    return counts


def build(site: dict[str, Any], runs: Path, datasets: Path, public_run: Path | None, name: str, slug: str,
          meta: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    conditions = [c["id"] for c in site["benchmark"]["conditions"]]
    reports = {c: _read(runs / c / "report.json") for c in conditions}
    rows = [row(reports[c], name, slug, c, True) for c in conditions]
    public = row(_read(public_run / "report.json"), name, slug, "clean", False) if public_run else None
    eot = {r["condition"]: r for r in rows}
    drops = {c: round((eot["clean"]["overall"] - eot[c]["overall"]) * 100) for c in conditions if c != "clean"}
    worst = max(drops, key=drops.get)
    block = {
        "vendor": meta["vendor"], "status": "reference", "insights": meta["insights"], "setup": meta["setup"],
        "endOfTurn": {c: {"score": eot[c]["overall"], "ci": [eot[c]["overallLo"], eot[c]["overallHi"]],
                          "pauseHandling": eot[c]["pauseHandling"], "turnTaking": eot[c]["turnTaking"],
                          "replyP50Ms": eot[c]["latencyP50Ms"],
                          "replyP90Ms": reports[c]["blocks"]["caller"]["scorecard"]["turn_taking"]["latency_ms"]["p90"]["value"],
                          "scored": eot[c]["scored"], "total": eot[c]["total"], "rank": None} for c in conditions},
        "interruptions": None,
        "stability": {"maxDropPts": max(drops[worst], 0), "worstCondition": worst if drops[worst] > 0 else None},
        "gaps": meta.get("gaps", GAPS),
    }
    split = {c: breakdown(calls(reports[c]), authored_groups(datasets / c / f"t1-{c}")) for c in conditions}
    return rows, public, block, split


def _same(a: Any, b: Any, where: str, problems: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a.keys() | b.keys():
            _same(a.get(key), b.get(key), f"{where}.{key}", problems)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]", problems)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or not math.isclose(a, b, rel_tol=0, abs_tol=1e-9):
            problems.append(f"{where}: site {a}, runs {b}")
    elif a != b:
        problems.append(f"{where}: site {a!r}, runs {b!r}")


def _insert_after(mapping: dict[str, Any], after: str, key: str, value: Any) -> dict[str, Any]:
    if after not in mapping:
        raise SystemExit(f"--after {after!r} is not in the file")
    out = {}
    for k, v in mapping.items():
        out[k] = v
        if k == after:
            out[key] = value
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--site", type=Path, required=True, help="the website's data/turn-taking-benchmark.json")
    p.add_argument("--breakdowns", type=Path, required=True, help="the website's data/turn-bench-breakdowns.json")
    p.add_argument("--runs", type=Path, required=True, help="DIR/<condition>/report.json for the six conditions")
    p.add_argument("--datasets", type=Path, required=True, help="DIR/<condition>/t1-<condition>/ (ground_truth.json)")
    p.add_argument("--public-run", type=Path, help="DIR/report.json of the public-set run")
    p.add_argument("--name"), p.add_argument("--slug"), p.add_argument("--meta", type=Path, help="JSON {vendor, insights, setup[, gaps]}")
    p.add_argument("--after", help="model whose block and breakdowns the new ones follow")
    p.add_argument("--check", metavar="NAME", help="rebuild this existing reference and compare; write nothing")
    args = p.parse_args(argv)

    site, splits = _read(args.site), _read(args.breakdowns)
    if json.dumps(site, indent=2, ensure_ascii=False) + "\n" != args.site.read_text(encoding="utf-8") or _compact(splits) != args.breakdowns.read_text(encoding="utf-8"):
        raise SystemExit("the site files are not in the committed format; refusing to rewrite them")
    private = site["results"]["private"]["endOfTurn"]

    if args.check:
        name = args.check
        slug = next(r["slug"] for r in private if r["model"] == name)
        old = site["models"][name]
        meta = {"vendor": old["vendor"], "insights": old["insights"], "setup": old["setup"], "gaps": old["gaps"]}
        rows, public, block, split = build(site, args.runs, args.datasets, args.public_run, name, slug, meta)
        problems: list[str] = []
        published = {r["condition"]: r for r in private if r["model"] == name}
        for r in rows:
            _same(published[r["condition"]], r, f"private {r['condition']}", problems)
        if public:
            _same(next(r for r in site["results"]["public"]["endOfTurn"] if r["model"] == name), public, "public", problems)
        _same(old, block, "model", problems)
        _same(splits["models"][name], split, "breakdowns", problems)
        print("\n".join(problems) if problems else f"{name}: every published value reproduced ({len(rows)} rows, model block, breakdowns{', public row' if public else ''})")
        return 1 if problems else 0

    if not (args.name and args.slug and args.meta and args.after):
        p.error("--name, --slug, --meta and --after are needed to add a reference")
    if args.name in site["models"] or any(r["slug"] == args.slug for r in private):
        raise SystemExit(f"{args.name} / {args.slug} is already on the site")
    rows, public, block, split = build(site, args.runs, args.datasets, args.public_run, args.name, args.slug, _read(args.meta))
    private.extend(rows)
    if public:
        site["results"]["public"]["endOfTurn"].append(public)
    site["models"] = _insert_after(site["models"], args.after, args.name, block)
    splits["models"] = _insert_after(splits["models"], args.after, args.name, split)
    args.site.write_text(json.dumps(site, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.breakdowns.write_text(_compact(splits), encoding="utf-8")
    for r in rows + ([public] if public else []):
        print(f"{'public ' if r is public else 'private'} {r['condition']:<10} {r['overall']:.3f} [{r['overallLo']:.3f}, {r['overallHi']:.3f}]  "
              f"pause {r['pauseHandling']:.3f}  turn {r['turnTaking']:.3f}  p50 {r['latencyP50Ms']:.0f} ms  {r['scored']}/{r['total']}")
    print(f"wrote {args.site} and {args.breakdowns}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
