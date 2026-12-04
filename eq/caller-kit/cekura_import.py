"""Send a batch's ElevenLabs calls to Cekura through the regular observe endpoint.

    /home/ubuntu/vocera.backend/.venv/bin/python cekura_import.py eq-pilot            # dry run: list what would go
    /home/ubuntu/vocera.backend/.venv/bin/python cekura_import.py eq-pilot --send     # send them
    /home/ubuntu/vocera.backend/.venv/bin/python cekura_import.py eq-pilot --send --only conv_...

Pipecat calls reach Cekura through the tracer. ElevenLabs calls reach it through the Cekura
ElevenLabs agents' auto-import, but that only looks back 3 hours, so calls made before those
agents existed (or older than 3 hours) are sent here instead.

Each call goes in the same shape auto-import produces: ElevenLabs' own transcript (with tool
calls and results), the recording, the dynamic variables, the end reason and the start time.
The recording is copied to the shared bucket and handed to Cekura as a short-lived link, which
Cekura downloads and keeps. Our call tags go in metadata.session_params, the same place the
Pipecat tracer puts them, so one filter finds a caller's calls on every model:
    {"field": "metadata.session_params.page", "op": "eq", "value": "caller-b"}

Only the final attempt of each call is sent unless --all-attempts is given. A call already in
Cekura (same conversation id on the same agent) is skipped.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVENTS = ROOT / "service-data" / "events.jsonl"
ENV_FILE = Path.home() / "cekura-bench" / ".env"
CEKURA = "https://vm.cekura.ai"  # api.cekura.ai is blocked from this box
BUCKET = "cet-sbx-aps1-workspaces-shared-s3-bucket"
PREFIX = "eq-bench-runs"
# ElevenLabs agent -> Cekura agent (project 17822)
CEKURA_AGENTS = {
    "agent_1601m8rsqd83e9xt1hp8y3f71ebj": 28758,  # ElevenLabs Realtime Mini
    "agent_8301m8vzm4wdfwzs7twvyrj4zsd8": 28759,  # ElevenLabs cascade
}


def env_value(name: str) -> str:
    """One line from the bench .env. Never source that file: its AWS keys break S3 access."""
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"{name} is not set in {ENV_FILE}")


def el_get(path: str, raw: bool = False):
    req = urllib.request.Request("https://api.elevenlabs.io" + path, headers={"xi-api-key": env_value("ELEVENLABS_BENCH_API_KEY")})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read() if raw else json.load(r)


def cekura(method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(CEKURA + path, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"X-CEKURA-API-KEY": env_value("CEKURA_EQ_API_KEY"), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def batch_calls(batch: str, all_attempts: bool) -> list[dict]:
    """ElevenLabs attempts from the service log: conversation id plus our tags."""
    attempts = {}
    for line in EVENTS.read_text().splitlines():
        e = json.loads(line)
        if e.get("batch") != batch or e.get("event") != "connected":
            continue
        conv = e.get("conversation_id") or ""
        if not conv.startswith("conv_"):
            continue  # a Pipecat session: the tracer already sent it
        attempts[(e["caller"], e["code"], e["attempt"])] = {
            "conversation_id": conv,
            "tags": {"call_code": e["code"], "participant": e.get("participant", ""), "batch": batch,
                     "page": e["caller"], "attempt": e["attempt"], "key_id": e.get("key_id", "")},
        }
    if all_attempts:
        return list(attempts.values())
    final = {}
    for (caller, code, attempt), a in sorted(attempts.items(), key=lambda kv: kv[0][2]):
        final[(caller, code)] = a
    return list(final.values())


def already_in_cekura(agent: int, conv: str) -> bool:
    flt = json.dumps({"field": "call_id", "op": "eq", "value": conv})
    q = urllib.parse.urlencode({"agent_id": agent, "filters_v2": flt, "page_size": 1,
                                "timestamp_from": "2026-11-01T00:00:00Z"})
    return bool(cekura("GET", f"/observability/v1/call-logs/?{q}").get("results"))


def recording_link(batch: str, code: str, conv: str, audio: bytes) -> str:
    # The instance role has access to the bucket; AWS keys in the environment would override it.
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        os.environ.pop(k, None)
    import boto3
    s3 = boto3.client("s3", region_name="ap-south-1")
    key = f"{PREFIX}/{batch}/calls/{code}/{conv}/audio.mp3"
    s3.put_object(Bucket=BUCKET, Key=key, Body=audio, ContentType="audio/mpeg")
    return s3.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=3600)


def payload(conv: dict, tags: dict, agent: int, recording_url: str) -> dict:
    meta = conv.get("metadata") or {}
    # The observe endpoint rejects a turn with no text, tool call or tool result.
    turns = [{k: t[k] for k in ("role", "message", "time_in_call_secs", "tool_calls", "tool_results") if t.get(k) is not None}
             for t in conv.get("transcript") or []
             if t.get("message") or t.get("tool_calls") or t.get("tool_results")]
    start = meta.get("start_time_unix_secs")
    dyn = (conv.get("conversation_initiation_client_data") or {}).get("dynamic_variables") or {}
    return {
        "agent": agent,
        "call_id": conv["conversation_id"],
        "timestamp": datetime.fromtimestamp(start, timezone.utc).isoformat() if start else None,
        "transcript_type": "elevenlabs",
        "transcript_json": turns,
        "voice_recording_url": recording_url,
        "call_ended_reason": meta.get("termination_reason") or "",
        "dynamic_variables": {k: v for k, v in dyn.items() if not k.startswith("system__")},
        "metadata": {"session_params": tags, "source": "elevenlabs", "elevenlabs_agent_id": conv.get("agent_id"),
                     "call_duration_secs": meta.get("call_duration_secs")},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--send", action="store_true", help="send; without this, only list")
    ap.add_argument("--only", action="append", default=[], metavar="CONV_ID")
    ap.add_argument("--all-attempts", action="store_true")
    args = ap.parse_args()

    calls = batch_calls(args.batch, args.all_attempts)
    if args.only:
        calls = [c for c in calls if c["conversation_id"] in args.only]
    sent = skipped = failed = 0
    for c in calls:
        conv_id, tags = c["conversation_id"], c["tags"]
        conv = el_get(f"/v1/convai/conversations/{conv_id}")
        agent = CEKURA_AGENTS.get(conv.get("agent_id"))
        label = f"{tags['call_code']:<18} {conv_id}"
        if not agent:
            print(f"{label}  no Cekura agent for {conv.get('agent_id')}")
            failed += 1
            continue
        if already_in_cekura(agent, conv_id):
            print(f"{label}  already in Cekura (agent {agent})")
            skipped += 1
            continue
        if not args.send:
            print(f"{label}  would send to agent {agent} ({len(conv.get('transcript') or [])} turns)")
            continue
        try:
            audio = el_get(f"/v1/convai/conversations/{conv_id}/audio", raw=True)
            out = cekura("POST", "/observability/v1/observe/", payload(conv, tags, agent, recording_link(args.batch, tags["call_code"], conv_id, audio)))
            print(f"{label}  sent -> call log {out.get('id')}")
            sent += 1
        except urllib.error.HTTPError as e:
            print(f"{label}  FAILED {e.code}: {e.read()[:300]!r}")
            failed += 1
    print(f"{len(calls)} calls: {sent} sent, {skipped} already there, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
