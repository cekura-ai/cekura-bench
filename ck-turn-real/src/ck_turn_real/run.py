"""One command: run a speech-to-speech model on CK-Turn-Real's public split, then score it.

    ck-turn-real run --model gpt-live-1.1

1. Takes the public split from Hugging Face, or from --data.
2. Resolves the model: a published row's id, or <provider>:<model id> for a model with a CK-Turn adapter.
3. Checks the provider key and times the network round trip to the provider: reply and stop times include it.
4. Streams the 49 excerpts (when to speak) and the 41 mm-hmm and cut-in sessions (when to stop) through CK-Turn's
   harness in --workers processes. Each process holds one live session at a time, in real time; processes start
   2 s apart. A session that fails gets one retry.
5. Joins the parts, scores them and compares the score with the published public result.
"""

from __future__ import annotations

import json
import os
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from ck_turn_real.score import render, report

DATASET = "cekura/ck-turn-real"
RESULTS = Path(__file__).resolve().parents[2] / "results" / "2026-12-22" / "results.json"
STAGGER_S = 2.0
SLOW_MS = 50  # a TCP connect slower than this is far from the provider; expect lower scores than ours

# The host each provider's session connects to; None when it comes from a setting.
HOSTS = {
    "openai-realtime": "api.openai.com", "gpt-live": "api.openai.com", "grok-realtime": "api.x.ai",
    "gemini-live": "generativelanguage.googleapis.com", "gemini-live-thinking": "generativelanguage.googleapis.com",
    "gemini-duplex": "generativelanguage.googleapis.com", "higgs-realtime": "api.boson.ai",
    "muse-realtime": "api.meta.ai", "phonic": "api.phonic.ai", "deepslate": "app.deepslate.eu",
    "smallest-hydra": "api.smallest.ai", "rime-prism": "prism.api.rime.ai", "deepgram-voice-agent": "agent.deepgram.com",
}
HOST_SETTINGS = {"azure-realtime": "AZURE_VOICE_ENDPOINT", "nemotron-baseten": "NEMOTRON_BASETEN_URL", "raon": "RAON_URL"}


def published() -> dict:
    return json.loads(RESULTS.read_text())


def dataset(data: Path | None) -> Path:
    if data:
        return data.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=DATASET, repo_type="dataset"))


def resolve_model(name: str) -> tuple[str, str, dict | None]:
    """(harness provider, model id, published row or None)."""
    from turn_taking_bench.s2s import S2S_PROVIDERS

    for row in published()["models"]:
        if name == row["id"]:
            return row["run"]["provider"], row["run"]["model"], row
    provider, _, model = name.partition(":")
    if provider in S2S_PROVIDERS and model:
        return provider, model, None
    ids = ", ".join(r["id"] for r in published()["models"])
    raise SystemExit(f"unknown model {name!r}: use a published id ({ids}) or <provider>:<model id>, "
                     f"provider one of {', '.join(S2S_PROVIDERS)}")


def check_keys(provider: str, env: str | None) -> None:
    from turn_taking_bench.s2s.credentials import describe
    from turn_taking_bench.s2s.model import provider_entry

    entry = provider_entry(provider)
    missing = [n for n in (entry.credential_env, *entry.extra_credentials, *([HOST_SETTINGS[provider]] if provider in HOST_SETTINGS else []))
               if describe(n, env) is None]
    if missing:
        raise SystemExit(f"{provider} needs {', '.join(missing)}: set it in the environment or the --env file")


def provider_host(provider: str, env: str | None) -> str | None:
    from turn_taking_bench.s2s.credentials import MissingCredential, credential

    try:
        if provider in HOST_SETTINGS:
            value = credential(HOST_SETTINGS[provider], env)
            return urlparse(value if "://" in value else f"https://{value}").hostname
        if provider == "nova-sonic":
            return f"bedrock-runtime.{credential('AWS_REGION', env)}.amazonaws.com"
    except MissingCredential:
        return None
    return HOSTS.get(provider)


def connect_ms(host: str, tries: int = 5) -> float | None:
    """Median TCP connect time to the host's port 443: about one network round trip."""
    try:
        address = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)[0][4][:2]
    except OSError:
        return None
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        try:
            with socket.create_connection(address, timeout=5):
                times.append((time.perf_counter() - start) * 1000)
        except OSError:
            pass
    return statistics.median(times) if times else None


def shards(weights: dict[str, float], n: int) -> list[list[str]]:
    """Ids split into at most n parts of about equal total weight (longest first, into the lightest part)."""
    parts: list[tuple[float, list[str]]] = [(0.0, []) for _ in range(min(n, len(weights)))]
    for cid in sorted(weights, key=lambda c: -weights[c]):
        i = min(range(len(parts)), key=lambda k: parts[k][0])
        parts[i] = (parts[i][0] + weights[cid], parts[i][1] + [cid])
    return [ids for _, ids in parts if ids]


def harness(*args: str) -> list[str]:
    return [sys.executable, "-m", "turn_taking_bench.cli", *args]


# Keys reach the harness through each process's environment (run_jobs), so no --env flag is passed on.
def t1_job(data: Path, provider: str, model: str, ids: list[str], out: Path) -> list[str]:
    eot = data / "eot"
    return harness("run", "--dataset", str(eot), "--model", f"s2s:{provider}", "--config", f"instructions_file={eot / 'prompts.json'}",
                   "--config", f"model={model}", "--ids", ",".join(ids), "--realtime", "--out", str(out))


def t2_job(data: Path, provider: str, model: str, ids: list[str], out: Path) -> list[str]:
    return harness("s2s", "t2-run", "--plan", str(data / "t2_plan.json"), "--ids", ",".join(ids), "--provider", provider,
                   "--model", model, "--out", str(out))


def run_jobs(jobs: list[tuple[str, list[str], Path]], workers: int, logs: Path, env: str | None) -> None:
    """Run (name, command, out) jobs, at most `workers` at once, starting STAGGER_S apart. The --env file's values
    reach each process's environment (the environment wins), so clients that read an endpoint from it see it too."""
    from turn_taking_bench.s2s.credentials import dotenv_values

    child_env = {**(dotenv_values(Path(env)) if env else {}), **os.environ}
    logs.mkdir(parents=True, exist_ok=True)
    queue, running, done = list(jobs), [], 0
    try:
        while queue or running:
            if queue and len(running) < workers:
                name, command, _out = queue.pop(0)
                log = open(logs / f"{name}.log", "w")
                running.append((name, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=child_env), log))
                time.sleep(STAGGER_S)
                continue
            for item in [r for r in running if r[1].poll() is not None]:
                running.remove(item)
                item[2].close()
                done += 1
                status = "done" if item[1].returncode == 0 else f"exited {item[1].returncode}, see {logs / item[0]}.log"
                print(f"  {item[0]} {status} ({done}/{len(jobs)})", flush=True)
            time.sleep(1)
    finally:
        for _name, process, log in running:
            process.terminate()
            log.close()


def t1_failed(part: Path, ids: list[str]) -> list[str]:
    path = part / "run.json"
    ok = {c["conversation_id"] for c in json.loads(path.read_text())["conversations"] if c.get("status") == "ok"} if path.is_file() else set()
    return [cid for cid in ids if cid not in ok]


def t2_failed(part: Path, ids: list[str]) -> list[str]:
    def failed(cid: str) -> bool:
        result = part / f"{cid}-r1" / "result.json"
        return not result.is_file() or bool(json.loads(result.read_text()).get("error"))
    return [cid for cid in ids if failed(cid)]


def link(src: Path, dst: Path) -> None:
    dst.symlink_to(os.path.relpath(src, dst.parent))


def merge_t1(out: Path, sources: list[Path], ids: list[str]) -> None:
    """One Track 1 run of `ids` from its parts; a conversation in a later part (a retry) replaces it in earlier ones."""
    runs = {s: json.loads((s / "run.json").read_text()) for s in sources}
    preds = {s: {p["conversation_id"]: p for p in json.loads((s / "predictions-eot.json").read_text())["predictions"]} for s in sources}
    chosen = {c["conversation_id"]: s for s in sources for c in runs[s]["conversations"]}
    base = runs[sources[0]]
    merged = {**base, "conversations": [c for s in sources for c in runs[s]["conversations"] if chosen[c["conversation_id"]] == s],
              "failures": [f for s in sources for f in runs[s].get("failures") or [] if chosen.get(f.get("conversation_id")) == s],
              "ids": ids, "wall_s": max(r.get("wall_s") or 0 for r in runs.values()), "parts": [s.name for s in sources]}
    merged.pop("scores", None)  # each part's scores cover only its own excerpts
    (out / "artifacts").mkdir(parents=True)
    (out / "run.json").write_text(json.dumps(merged, indent=1))
    schema = json.loads((sources[0] / "predictions-eot.json").read_text())["schema_version"]
    (out / "predictions-eot.json").write_text(json.dumps({"schema_version": schema,
                                                          "predictions": [preds[s][c] for c, s in chosen.items() if c in preds[s]]}))
    for cid, s in chosen.items():
        if (s / "artifacts" / cid).exists():
            link(s / "artifacts" / cid, out / "artifacts" / cid)


def merge_t2(out: Path, sources: list[Path]) -> None:
    """One Track 2 run from its parts, re-summarized; a later part (a retry) replaces a conversation."""
    from turn_taking_bench.s2s.track2 import render as render_t2
    from turn_taking_bench.s2s.track2 import summarize

    runs = {s: json.loads((s / "run.json").read_text()) for s in sources}
    data = {s: json.loads((s / "t2-events.json").read_text()) if (s / "t2-events.json").is_file() else {"events": [], "controls": []}
            for s in sources}
    chosen = {c["conversation_id"]: s for s in sources for c in runs[s]["conversations"]}
    events = [e for s in sources for e in data[s]["events"] if chosen.get(e["conversation_id"]) == s]
    controls = [e for s in sources for e in data[s]["controls"] if chosen.get(e["conversation_id"]) == s]
    base = runs[sources[-1]]
    info = {**base, "conversations": [c for s in sources for c in runs[s]["conversations"] if chosen[c["conversation_id"]] == s],
            "parts": [s.name for s in sources]}
    out.mkdir(parents=True)
    summary = summarize(events, controls)
    summary.update(provider=base["provider"], model=base["model"], run_id=out.name, ranking_permitted=False,
                   condition_provenance=base.get("condition"), prompt=base.get("prompt"))
    for name, payload in (("run.json", info), ("t2-events.json", {"events": events, "controls": controls}), ("t2-summary.json", summary)):
        (out / name).write_text(json.dumps(payload, indent=1))
    (out / "t2-summary.md").write_text(render_t2(summary, summary))
    for cid, s in chosen.items():
        if (s / f"{cid}-r1").exists():
            link(s / f"{cid}-r1", out / f"{cid}-r1")


def ensure_vad() -> None:
    """Track 2 judges when the model stops speaking with Smart Turn v3's pinned Silero VAD."""
    from turn_taking_bench.assets import assets_dir

    if not (assets_dir("smart_turn_v3") / "silero_vad.onnx").is_file():
        subprocess.run(harness("setup", "smart_turn_v3"), check=True)


def run(model_name: str, data: Path | None, out: Path | None, workers: int, env: str | None, calls: list[str] | None = None) -> int:
    provider, model, row = resolve_model(model_name)
    check_keys(provider, env)
    results = published()
    where = results["runLocation"]["where"]
    host = provider_host(provider, env)
    rtt = connect_ms(host) if host else None
    print(f"Model: {provider} / {model}")
    print(f"Network: TCP connect to {host or 'the provider'} takes {f'{rtt:.0f} ms' if rtt is not None else 'an unknown time'} from here. "
          f"Reply and stop times include this round trip, so it is part of the score. Published results were run from {where}.")
    if rtt is not None and rtt > SLOW_MS:
        print(f"Warning: this machine is far from {host}; expect lower scores than the published ones. "
              "Run from a machine near the provider to compare.")

    data = dataset(data)
    out = (out or Path("runs") / f"{model_name.replace('/', '_').replace(':', '_')}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}").resolve()
    if out.exists():
        raise SystemExit(f"{out} exists")
    ensure_vad()
    durations = json.loads((data / "eot" / "durations.json").read_text())["durations"]
    excerpts = json.loads((data / "eot" / "excerpts.json").read_text())
    plan = json.loads((data / "t2_plan.json").read_text())
    if calls and set(calls) - {e["call_id"] for e in excerpts} - {c["source"]["call_id"] for c in plan["conversations"]}:
        raise SystemExit(f"unknown calls {sorted(set(calls) - {e['call_id'] for e in excerpts})}: the public split has call-01 to call-22")
    t1_ids = {e["conversation_id"]: durations[e["conversation_id"]] for e in excerpts if not calls or e["call_id"] in calls}
    t2_ids = {c["conversation_id"]: len(c["items"]) for c in plan["conversations"] if not calls or c["source"]["call_id"] in calls}
    if not t1_ids or not t2_ids:
        raise SystemExit("pick calls that have both excerpts and Track 2 sessions (see eot/excerpts.json and t2_plan.json)")

    def jobs(tag: str, t1: dict, t2: dict) -> list[tuple[str, list[str], Path]]:
        made = []
        for i, ids in enumerate(shards(t1, workers)):
            part = out / "t1-parts" / f"{tag}{i}"
            made.append((f"t1-{tag}{i}", t1_job(data, provider, model, ids, part), part))
        for i, ids in enumerate(shards(t2, workers)):
            part = out / "t2-parts" / f"{tag}{i}"
            made.append((f"t2-{tag}{i}", t2_job(data, provider, model, ids, part), part))
        return made

    first = jobs("s", t1_ids, t2_ids)
    print(f"Streaming {len(t1_ids)} excerpts and {len(t2_ids)} Track 2 sessions in real time, {workers} at once, into {out}")
    run_jobs(first, workers, out / "logs", env)
    failed_t1 = [c for name, cmd, part in first if name.startswith("t1") for c in t1_failed(part, cmd[cmd.index("--ids") + 1].split(","))]
    failed_t2 = [c for name, cmd, part in first if name.startswith("t2") for c in t2_failed(part, cmd[cmd.index("--ids") + 1].split(","))]
    if failed_t1 or failed_t2:
        print(f"Retrying {len(failed_t1)} excerpts and {len(failed_t2)} Track 2 sessions once")
        run_jobs(jobs("retry", {c: t1_ids[c] for c in failed_t1}, {c: t2_ids[c] for c in failed_t2}), workers, out / "logs", env)

    def finished(pattern: str) -> list[Path]:  # first-pass parts, then retries, so a retry replaces a failed session
        return sorted((f.parent for f in out.glob(pattern)), key=lambda p: (p.name.startswith("retry"), p.name))

    t1_parts, t2_parts = finished("t1-parts/*/predictions-eot.json"), finished("t2-parts/*/run.json")
    if not t1_parts or not t2_parts:
        raise SystemExit(f"no part finished; see {out / 'logs'}")
    merge_t1(out / "t1", t1_parts, list(t1_ids))
    merge_t2(out / "t2", t2_parts)
    if calls:
        print(f"A run of {len(calls)} of 22 calls checks the setup; its score is not comparable with the published range.")
    return score(out / "t1", out / "t2", data, None if calls else row, rtt, host, out)


def score(t1: Path, t2: Path, data: Path, row: dict | None, rtt: float | None = None, host: str | None = None,
          out: Path | None = None) -> int:
    result = report(t1, t2, data)
    text = render(result)
    if row:
        pub, s = row["public"]["score"], result["track1"]["score"]["value"]
        inside = "inside" if pub["lo"] <= s <= pub["hi"] else "outside"
        text += (f"\nPublished public-split score for {row['name']}: {pub['value']:.1f} [{pub['lo']}–{pub['hi']}], run from "
                 f"{published()['runLocation']['where']}. This run: {s:.1f}, {inside} the published range.\n")
    if host:
        text += f"TCP connect to {host} from this machine: {f'{rtt:.0f} ms' if rtt is not None else 'unknown'}.\n"
    print(text)
    if out:
        (out / "report.json").write_text(json.dumps(result, indent=1, default=str))
        (out / "report.md").write_text(text)
    return 0
