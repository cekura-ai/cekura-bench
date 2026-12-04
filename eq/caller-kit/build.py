"""Build one caller page per person from a batch config.

    python3 build.py batches/experiment-2.json
    python3 build.py batches/experiment-2.json --add priya=1-4 --add sam=2-3

A batch lists its calls once, numbered, under "options". Each caller then gets an order of
those numbers, e.g. "3-4-1-2" or "1-4", so any mix of scenarios and variants, in any order,
is one line. --add saves a new caller (or replaces that caller's order) in the batch file,
then builds every page.

Writes out/<batch>/<caller-id>.html (one self-contained page per caller) and
out/<batch>/calls.csv (the internal call log: which code is which scenario, variant and agent
link). The pages never name the model behind a link, and links hold no API keys: a link is
whatever URL the batch config gives it.

Older batches (experiment-1) list each caller's calls in full instead of by number; both work.
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_order(order) -> list[str]:
    """"3-4-1-2", "3,4,1,2", "3 4 1 2" or [3, 4, 1, 2] -> ["3", "4", "1", "2"]."""
    if isinstance(order, list):
        return [str(x) for x in order]
    return [x for x in re.split(r"[\s,-]+", str(order).strip()) if x]


def resolve_calls(batch: dict, caller: dict) -> list[tuple[str | None, dict]]:
    """Return (option number or None, call spec) for each of a caller's calls, in order."""
    calls = caller["calls"]
    if isinstance(calls, list) and calls and isinstance(calls[0], dict):
        return [(None, c) for c in calls]  # older batch format: calls written out in full
    options = batch.get("options", {})
    order = parse_order(calls)
    unknown = [o for o in order if o not in options]
    if unknown:
        raise SystemExit(f"{caller['id']}: no option {', '.join(unknown)} in this batch "
                         f"(options are {', '.join(options)})")
    if len(set(order)) != len(order):
        raise SystemExit(f"{caller['id']}: an option appears twice in {'-'.join(order)}")
    return [(o, options[o]) for o in order]


def add_callers(batch_path: Path, batch: dict, adds: list[str]) -> None:
    for spec in adds:
        if "=" not in spec:
            raise SystemExit(f"--add takes id=order, e.g. priya=1-4 (got {spec!r})")
        cid, order = spec.split("=", 1)
        cid = re.sub(r"[^a-z0-9-]+", "-", cid.strip().lower()).strip("-")
        entry = {"id": cid, "name": cid, "calls": "-".join(parse_order(order))}
        existing = next((c for c in batch["callers"] if c["id"] == cid), None)
        if existing:
            existing["calls"] = entry["calls"]
        else:
            batch["callers"].append(entry)
        resolve_calls(batch, existing or entry)  # fail early on a bad order
    batch_path.write_text(json.dumps(batch, indent=2, ensure_ascii=False) + "\n")


def load_scenarios() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in (ROOT / "scenarios").glob("*.json")}


def build_kit(batch: dict, caller: dict, scenarios: dict) -> tuple[dict, list[dict]]:
    """One caller's page data, and their rows for calls.csv. Shared with serve.py."""
    short = "".join(w[0] for w in batch["batch"].split("-") if w).upper()
    calls, rows = [], []
    for n, (option, call) in enumerate(resolve_calls(batch, caller), 1):
        scen = scenarios[call["scenario"]]
        brief = scen["variants"][call["variant"]]
        link = batch["links"].get(call["link"], "")
        # A link is either a URL (opened in a new tab) or an agent the page calls itself,
        # e.g. {"provider": "elevenlabs", "agent_id": "agent_..."}.
        agent = link if isinstance(link, dict) else None
        url = link if isinstance(link, str) else ""
        if agent and agent.get("s2s_provider"):  # a Pipecat-harness model: provider and model, no agent id
            target = f"{agent['provider']}:{agent['s2s_provider']}/{agent.get('model', '')}"
        else:
            target = f"{agent['provider']}:{agent.get('agent_id', '')}" if agent else url
        # Option-based codes name the option, so a caller's codes don't change when only
        # their order does.
        code = f"{short}-{caller['id']}-{option or n}".upper()
        calls.append({"code": code, "option": option, "title": scen["title"], "brief": brief, "url": url, "agent": agent,
                      "scenario": call["scenario"], "scenario_ref": scen.get("scenario_ref", ""), "variant": call["variant"]})
        rows.append({
            "batch": batch["batch"], "caller": caller["id"], "code": code, "order": n, "option": option or "",
            "scenario": call["scenario"], "scenario_ref": scen.get("scenario_ref", ""),
            "variant": call["variant"], "link_key": call["link"], "target": target,
        })
    kit = {
        "batch": {k: batch[k] for k in ("batch", "title", "intro", "before", "how", "after") if k in batch},
        "caller": {"id": caller["id"], "name": caller["name"], "note": caller.get("note", ""), "calls": calls},
    }
    return kit, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--add", action="append", default=[], metavar="ID=ORDER",
                    help="add or update a caller, e.g. --add priya=1-4")
    args = ap.parse_args()

    batch_path = Path(args.batch)
    batch = json.loads(batch_path.read_text())
    if args.add:
        add_callers(batch_path, batch, args.add)
    template = (ROOT / "template.html").read_text()
    assert "/*KIT_DATA*/null" in template, "template is missing the data placeholder"
    scenarios = load_scenarios()
    out_dir = ROOT / "out" / batch["batch"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for caller in batch["callers"]:
        kit, caller_rows = build_kit(batch, caller, scenarios)
        rows += caller_rows
        calls = kit["caller"]["calls"]
        # Keep the JSON from closing the script tag early.
        data = json.dumps(kit, ensure_ascii=False).replace("</", "<\\/")
        page = template.replace("/*KIT_DATA*/null", data)
        (out_dir / f"{caller['id']}.html").write_text(page)
        order = "-".join(o for o, _ in resolve_calls(batch, caller) if o)
        print(f"  {caller['id']:<10} {order or len(calls)}")

    with open(out_dir / "calls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    def is_set(target: str) -> bool:
        provider, _, agent_id = target.partition(":")
        return target.startswith("https://") or (provider != "https" and bool(agent_id))
    missing = sorted({r["link_key"] for r in rows if not is_set(r["target"])})
    print(f"{len(batch['callers'])} pages, {len(rows)} calls -> {out_dir}")
    if missing:
        print("links not set yet (pages show 'Link not ready yet'):", ", ".join(missing))


if __name__ == "__main__":
    main()
