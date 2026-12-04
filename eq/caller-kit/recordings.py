"""List a batch's recordings by call code, straight from ElevenLabs.

    python3 recordings.py batches/experiment-2.json

Pages that run calls in-page tag every conversation with its call code, caller and batch
(ElevenLabs keeps these as the conversation's dynamic variables). This reads them back for
each ElevenLabs agent in the batch, and writes out/<batch>/recordings.csv: one row per
attempt, with `use` = yes on the last attempt of each call code that lasted at least 30 s.
No timestamps or clicks are needed to match a recording to its call.

Only conversations the call service started count: their ids are in the service log
(service-data/events.jsonl). Older tagged calls from built pages, from before the 2 Dec purge,
stay in ElevenLabs but are ignored. --all includes them again.

Conversation details are cached in out/<batch>/conversations/, so reruns only fetch new ones.
Uses ELEVENLABS_BENCH_API_KEY (benchmarks workspace) from the environment, or else reads just
that one line from ~/cekura-bench/.env; the key is never printed. Don't source that file:
it also holds AWS keys for another IAM user, which would replace this VM's role.

With --upload (run it with the repo venv, which has boto3; uses the instance role):

    /home/ubuntu/vocera.backend/.venv/bin/python recordings.py batches/experiment-2.json --upload

it also downloads each tagged conversation's audio (cached in out/<batch>/audio/) and copies
everything to the shared bucket, under eq-bench-runs/<batch>/:

    manifest.json              what's here, when it was made, counts
    recordings.csv             every tagged attempt; use=yes marks the one to analyse per call code
    service-events.jsonl       the call service's log for this batch (sign-ins, attempts), no IPs
    study/batch.json           the batch as run: options and each caller's order
    study/calls.csv            call code -> scenario, variant, agent
    study/scenarios/<id>.json  the briefs callers saw
    calls/<CODE>/<conversation_id>/audio.mp3          the whole call, mixed mono, as ElevenLabs stores it
    calls/<CODE>/<conversation_id>/conversation.json  ElevenLabs' record: transcript, timings, tags

Audio already in the bucket at the same size is skipped; the small files are rewritten.
"""
import argparse
import csv
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API = "https://api.elevenlabs.io/v1/convai"
MIN_SECS = 30
BUCKET = "cet-sbx-aps1-workspaces-shared-s3-bucket"
REGION = "ap-south-1"
PREFIX = "eq-bench-runs"


def elevenlabs_key() -> str:
    key = os.environ.get("ELEVENLABS_BENCH_API_KEY")
    env_file = Path.home() / "cekura-bench" / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("ELEVENLABS_BENCH_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("ELEVENLABS_BENCH_API_KEY is not set")
    return key


def get(path: str, raw: bool = False):
    req = urllib.request.Request(f"{API}{path}", headers={"xi-api-key": elevenlabs_key()})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read() if raw else json.load(r)


def conversation_ids(agent_id: str):
    cursor = ""
    while True:
        page = get(f"/conversations?agent_id={agent_id}&page_size=100" + (f"&cursor={cursor}" if cursor else ""))
        for c in page.get("conversations", []):
            yield c["conversation_id"]
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not cursor:
            return


def service_conversations(batch: str) -> set[str]:
    events = ROOT / "service-data" / "events.jsonl"
    if not events.exists():
        return set()
    out = set()
    for line in events.read_text().splitlines():
        if line.strip():
            ev = json.loads(line)
            if ev.get("batch") == batch and ev.get("event") == "connected" and ev.get("conversation_id"):
                out.add(ev["conversation_id"])
    return out


def main(batch_path: str, upload: bool = False, include_all: bool = False) -> None:
    batch = json.loads(Path(batch_path).read_text())
    name = batch["batch"]
    known = service_conversations(name)
    agents = {l["agent_id"] for l in batch["links"].values() if isinstance(l, dict) and l.get("provider") == "elevenlabs"}
    cache = ROOT / "out" / name / "conversations"
    cache.mkdir(parents=True, exist_ok=True)

    rows = []
    for agent_id in sorted(agents):
        for cid in conversation_ids(agent_id):
            if not include_all and cid not in known:
                continue
            f = cache / f"{cid}.json"
            if f.exists():
                d = json.loads(f.read_text())
            else:
                d = get(f"/conversations/{cid}")
                if d.get("status") in ("done", "failed"):  # don't cache calls still in progress
                    f.write_text(json.dumps(d))
            dv = (d.get("conversation_initiation_client_data") or {}).get("dynamic_variables") or {}
            if dv.get("batch") != name:
                continue
            md = d.get("metadata") or {}
            start = md.get("start_time_unix_secs")
            rows.append({
                "code": dv.get("call_code", ""), "participant": dv.get("participant", ""), "page": dv.get("page", ""),
                "attempt": dv.get("attempt", ""), "conversation_id": cid,
                "started_utc": datetime.fromtimestamp(start, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if start else "",
                "secs": md.get("call_duration_secs") or 0,
                "turns": sum(1 for m in d.get("transcript", []) if m.get("message")),
                "status": d.get("status", ""), "end": md.get("termination_reason", ""), "use": "",
            })

    rows.sort(key=lambda r: (r["code"], r["started_utc"]))
    last = {}
    for r in rows:
        if r["secs"] >= MIN_SECS and r["status"] == "done":
            last[r["code"]] = r
    for r in last.values():
        r["use"] = "yes"

    out = ROOT / "out" / name / "recordings.csv"
    fields = ["code", "participant", "page", "attempt", "conversation_id", "started_utc", "secs", "turns", "status", "end", "use"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} tagged attempts, {len(last)} call codes with a usable recording -> {out}")
    if upload:
        upload_batch(batch_path, batch, rows, cache, out)
    for r in rows:
        print(f"  {r['code']:<16} {r['participant']:<14} #{r['attempt']!s:<2} {r['conversation_id']}  {r['started_utc']}  {r['secs']:>4}s  {'USE' if r['use'] else ''}")


def upload_batch(batch_path: str, batch: dict, rows: list[dict], cache: Path, recordings_csv: Path) -> None:
    import boto3  # only needed here; lives in the repo venv
    # The bucket is written with this VM's instance role. Ignore AWS keys in the environment
    # (e.g. from a sourced ~/cekura-bench/.env), which belong to another IAM user.
    for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        os.environ.pop(v, None)
    s3 = boto3.client("s3", region_name=REGION)
    name = batch["batch"]
    base = f"{PREFIX}/{name}"
    audio_dir = ROOT / "out" / name / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    def put(key: str, body: bytes, ctype: str) -> None:
        s3.put_object(Bucket=BUCKET, Key=f"{base}/{key}", Body=body, ContentType=ctype)

    def size_in_bucket(key: str):
        try:
            return s3.head_object(Bucket=BUCKET, Key=f"{base}/{key}")["ContentLength"]
        except s3.exceptions.ClientError:
            return None

    n_audio = n_skipped = 0
    for r in rows:
        cid, code = r["conversation_id"], r["code"] or "UNTAGGED"
        d = json.loads((cache / f"{cid}.json").read_text()) if (cache / f"{cid}.json").exists() else None
        if not d:
            continue  # still in progress; picked up on the next run
        put(f"calls/{code}/{cid}/conversation.json", json.dumps(d, indent=1).encode(), "application/json")
        if not d.get("has_audio"):
            continue
        f = audio_dir / f"{cid}.mp3"
        if not f.exists():
            f.write_bytes(get(f"/conversations/{cid}/audio", raw=True))
        key = f"calls/{code}/{cid}/audio.mp3"
        if size_in_bucket(key) == f.stat().st_size:
            n_skipped += 1
            continue
        s3.upload_file(str(f), BUCKET, f"{base}/{key}", ExtraArgs={"ContentType": "audio/mpeg"})
        n_audio += 1

    put("recordings.csv", recordings_csv.read_bytes(), "text/csv")
    put("study/batch.json", Path(batch_path).read_bytes(), "application/json")
    calls_csv = ROOT / "out" / name / "calls.csv"
    if calls_csv.exists():
        put("study/calls.csv", calls_csv.read_bytes(), "text/csv")
    used = {o["scenario"] for o in batch.get("options", {}).values()}
    used |= {c["scenario"] for caller in batch["callers"] if isinstance(caller["calls"], list) for c in caller["calls"] if isinstance(c, dict)}
    for sid in sorted(used):
        put(f"study/scenarios/{sid}.json", (ROOT / "scenarios" / f"{sid}.json").read_bytes(), "application/json")
    events = ROOT / "service-data" / "events.jsonl"
    if events.exists():
        lines = []
        for line in events.read_text().splitlines():
            if line.strip():
                ev = json.loads(line)
                if ev.get("batch") == name:
                    ev.pop("ip", None)
                    lines.append(json.dumps(ev))
        put("service-events.jsonl", ("\n".join(lines) + "\n").encode(), "application/x-ndjson")
    manifest = {
        "batch": name, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attempts": len(rows), "usable_call_codes": sum(1 for r in rows if r["use"]),
        "layout": {
            "recordings.csv": "every tagged attempt; use=yes marks the one to analyse per call code",
            "service-events.jsonl": "call service log for this batch (sign-ins, attempts, completions), no IPs",
            "study/": "batch config, call-code map and scenario briefs as run",
            "calls/<CODE>/<conversation_id>/audio.mp3": "whole call, mixed mono, as ElevenLabs stores it",
            "calls/<CODE>/<conversation_id>/conversation.json": "ElevenLabs record: transcript, timings, tags",
        },
    }
    put("manifest.json", json.dumps(manifest, indent=2).encode(), "application/json")
    print(f"uploaded to s3://{BUCKET}/{base}/: {n_audio} new audio files, {n_skipped} already there, "
          f"{len(rows)} conversation records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--upload", action="store_true", help="download audio and copy everything to the shared bucket")
    ap.add_argument("--all", action="store_true", help="also include tagged calls the service didn't start")
    a = ap.parse_args()
    main(a.batch, a.upload, a.all)
