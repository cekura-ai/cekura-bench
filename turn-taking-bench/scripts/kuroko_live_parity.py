"""Compare a Kuroko run with Spero's streaming reference, ``kuroko_live.py``.

``kuroko_live.py`` (pinned in ``adapters/kuroko.py``, installed by
``turn-taking-bench setup kuroko``) is Spero's NumPy + ONNX Runtime listener:
its ``Decimator``, ``Units``, ``Takes`` (interruptions) and ``Ends`` (the agent
seat's end of turn). This script replays every channel of a run's conversations
through it, with the run's checkpoint, partner channel, room tone and seed and the
settings from Spero's files, and matches its events against the run's
(``events.jsonl``): per kind, how many each side has, how many pair up one to one
within ``--tolerance`` and how far apart the pairs are.

    turn-taking-bench run --model kuroko --dataset <dir> --out runs/k
    python -I scripts/kuroko_live_parity.py runs/k --dataset <dir> --out runs/k/parity-live.json

The reference is third-party code: it is loaded from the hash-checked asset only,
and before it is loaded an audit hook refuses every socket, subprocess and
``os.system`` call for the rest of the process. Run it with ``python -I`` in a
resource-capped process without credentials in the environment.

``--input decimator`` (default) feeds the reference the 48 kHz audio through its
own ``Decimator``, end to end. ``--input shared`` feeds it the adapter's 16 kHz
samples instead, which isolates the detector, the model step and the rules. The
reference has no end of the audio: the run's ``end_of_audio`` end of turn is left
out. With ``end_rule=policy`` (two people) only interruptions are compared: the
reference has no two-person end-of-turn rules.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

from turn_taking_bench import assets
from turn_taking_bench.adapters import kuroko
from turn_taking_bench.data import load_audio_conversation, local_split, locate_rows
from turn_taking_bench.model import FRAME_S

KINDS = {"interruption": "take", "eot": "end"}


def _refuse(event: str, args: tuple) -> None:
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system", "os.exec", "os.spawn",
                                                "os.posix_spawn", "urllib.Request"):
        raise PermissionError(f"kuroko_live parity: {event} refused")


def load_reference(directory: Path):
    """kuroko_live.py from the verified asset, with the network and subprocesses refused."""
    problems = assets.verify(directory, [kuroko.KUROKO_LIVE])
    if problems:
        raise SystemExit(f"kuroko_live.py not ready: {problems}; run `turn-taking-bench setup kuroko`")
    path = directory / kuroko.KUROKO_LIVE.name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != kuroko.KUROKO_LIVE.sha256:
        raise SystemExit("kuroko_live.py changed after verification")
    sys.addaudithook(_refuse)
    spec = importlib.util.spec_from_loader("kuroko_live_pinned", loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    exec(compile(data, str(path), "exec"), module.__dict__)  # noqa: S102 - the pinned, hash-checked reference
    return module


def resolved_config(run_dir: Path) -> dict[str, Any]:
    config = {**kuroko.DEFAULT_CONFIG, **json.loads((run_dir / "run.json").read_text())["model"]["config"]}
    config["end_rule"] = config["end_rule"] or ("seat" if config["partner"] == "silence" else "policy")
    config["tone"] = (config["partner"] == "silence") if config["tone"] is None else bool(config["tone"])
    config["seat"] = config["seat"] or kuroko.DEFAULT_SEAT[config["checkpoint"]]
    return config


def quantise(x: np.ndarray) -> np.ndarray:
    return (np.clip(np.round(x.astype(np.float64) * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)


_SESSIONS: dict[str, Any] = {}


def _session(live, path: str):
    """One ONNX Runtime session per file for the whole replay (``kuroko_live.session``)."""
    if path not in _SESSIONS:
        _SESSIONS[path] = live.session(path)
    return _SESSIONS[path]


def reference_events(live, config: dict[str, Any], settings: dict[str, Any], directory: Path, own: np.ndarray,
                     other: np.ndarray | None, rate: int, shared: bool,
                     ) -> tuple[dict[str, list[float]], list[np.ndarray]]:
    onnx = directory / kuroko.CHECKPOINTS[config["checkpoint"]].name
    stream = live.Stream.of(_session(live, str(onnx)), int(config["context"]))
    answers: list[np.ndarray] = []
    step = stream.step

    def recorded(feeds):
        out = step(feeds)
        answers.append(np.asarray(out[0], np.float32))
        return out

    stream.step = recorded
    take = live.Take(**{k: settings["policy"]["int"][k] for k in kuroko.TAKE_KEYS})
    seat = live.Seat(**{k: settings["seat"][config["seat"]][k] for k in kuroko.SEAT_KEYS})
    listener = live.Listener(stream, live.Detector(_session(live, str(directory / kuroko.KUROKO_SILERO.name))),
                             take=take, seat=seat, tone=settings["tone"] if config["tone"] else None,
                             seed=int(config["tone_seed"]))
    prepare = quantise if config["int16"] else (lambda x: x.astype(np.float32))
    spf = int(FRAME_S * rate)
    frames = len(own) // spf
    if shared:
        down = {side: kuroko.PolyphaseResampler(rate, kuroko.SR) for side in ("own", "other")}
        push = lambda side, x: down[side].push(x)  # noqa: E731
    else:
        down = {side: live.Decimator(rate) for side in ("own", "other")}
        push = lambda side, x: down[side].push(x)  # noqa: E731
    found = []
    for i in range(frames):
        mine = push("own", prepare(own[i * spf:(i + 1) * spf]))
        if other is None:
            theirs = np.zeros(len(mine), np.float32)
        else:
            piece = other[i * spf:(i + 1) * spf]
            piece = np.concatenate([piece, np.zeros(spf - len(piece), np.float32)]) if len(piece) < spf else piece
            theirs = push("other", prepare(piece))
        found += listener.hear(mine, theirs)
    if shared:  # the adapter flushes its resampler at the end of the audio
        mine = down["own"].flush()
        theirs = np.zeros(len(mine), np.float32) if other is None else down["other"].flush()
        found += listener.hear(mine, theirs)
    out = {kind: sorted(e.at for e in found if e.kind == ref) for kind, ref in KINDS.items()}
    return out, answers


def ours(record: dict[str, Any]) -> dict[str, list[float]]:
    out = {kind: sorted(e["commit_time_s"] for e in record["events"] if e["kind"] == kind) for kind in KINDS}
    rules = (record.get("diagnostics") or {}).get("rules", {})
    if rules.get("eot:end_of_audio") and out["eot"] and abs(out["eot"][-1] - record["audio_time_s"]) < 1e-9:
        out["eot"] = out["eot"][:-1]
    return out


def match(a: list[float], b: list[float], tolerance: float) -> list[float]:
    """One-to-one pairs, nearest first, within ``tolerance``: their signed differences a - b."""
    pairs = sorted((abs(x - y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if abs(x - y) <= tolerance)
    used_a, used_b, diffs = set(), set(), []
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i), used_b.add(j)
        diffs.append(a[i] - b[j])
    return diffs


def summary(diffs: list[float], n_ours: int, n_ref: int) -> dict[str, Any]:
    absolute = [abs(d) for d in diffs]
    return {
        "ours": n_ours, "reference": n_ref, "matched": len(diffs),
        "identical": sum(d < 1e-6 for d in absolute),
        "within_40ms": sum(d <= 0.040 + 1e-9 for d in absolute),
        "unmatched_ours": n_ours - len(diffs), "unmatched_reference": n_ref - len(diffs),
        "max_abs_s": max(absolute, default=None),
        "median_abs_s": statistics.median(absolute) if absolute else None,
        "mean_signed_s": statistics.fmean(diffs) if diffs else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path, help="run directory (run.json, events.jsonl)")
    ap.add_argument("--dataset", type=Path, required=True, help="the local dataset directory the run used")
    ap.add_argument("--ids", default=None, help="comma-separated conversation ids (default: every one in the run)")
    ap.add_argument("--input", choices=("decimator", "shared"), default="decimator")
    ap.add_argument("--tolerance", type=float, default=0.5, help="seconds within which two events can pair")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    config = resolved_config(args.run)
    directory = assets.assets_dir(kuroko.MODEL_NAME, config.get("assets_dir"))
    settings = kuroko.load_settings(directory)
    records = [json.loads(line) for line in (args.run / "events.jsonl").read_text().splitlines() if line.strip()]
    wanted = set(args.ids.split(",")) if args.ids else None
    records = [r for r in records if wanted is None or r["conversation_id"] in wanted]
    split = local_split(args.dataset)
    locations = locate_rows(split)
    live = load_reference(directory)
    kinds = ["interruption"] if config["end_rule"] == "policy" else list(KINDS)

    diffs: dict[str, list[float]] = {kind: [] for kind in kinds}
    counts = {kind: [0, 0] for kind in kinds}
    answer_diff = {"claim": 0.0, "hold": 0.0}
    per_channel = []
    conversations: dict[str, Any] = {}
    for record in records:
        cid, speaker = record["conversation_id"], int(record["speaker"])
        if cid not in conversations:
            conversations.clear()
            conversations[cid] = load_audio_conversation(cid, locations[cid], float(record["audio_time_s"]))
        conv = conversations[cid]
        own, rate = conv.audio(speaker)
        other = conv.audio(2 if speaker == 1 else 1)[0] if config["partner"] == "channel" else None
        reference, answers = reference_events(live, config, settings, directory, own, other, rate,
                                              args.input == "shared")
        mine = ours(record)
        diag = record.get("diagnostics") or {}
        n = min(len(answers), len(diag.get("claim", [])))
        if n:
            stacked = np.stack(answers[:n])
            for name, index in (("claim", kuroko.CLAIM), ("hold", kuroko.HOLD)):
                ref = np.round(stacked[:, index].astype(np.float64), 4)
                answer_diff[name] = max(answer_diff[name], float(np.max(np.abs(ref - np.array(diag[name][:n])))))
        row = {"conversation_id": cid, "speaker": speaker, "answers": [len(answers), len(diag.get("claim", []))]}
        for kind in kinds:
            d = match(mine[kind], reference[kind], args.tolerance)
            diffs[kind] += d
            counts[kind][0] += len(mine[kind])
            counts[kind][1] += len(reference[kind])
            row[kind] = summary(d, len(mine[kind]), len(reference[kind]))
        per_channel.append(row)
        brief = ("ours", "reference", "matched", "identical", "max_abs_s")
        print(json.dumps({k: row[k] for k in ("conversation_id", "speaker")}
                         | {kind: {key: row[kind][key] for key in brief} for kind in kinds}), flush=True)

    result = {
        "run": str(args.run),
        "config": {k: config[k] for k in ("checkpoint", "partner", "end_rule", "seat", "tone", "tone_seed", "int16",
                                          "context")},
        "input": args.input,
        "tolerance_s": args.tolerance,
        "reference": {"file": kuroko.KUROKO_LIVE.filename, "revision": kuroko.KUROKO_LIVE.revision,
                      "sha256": kuroko.KUROKO_LIVE.sha256},
        "channels": len(per_channel),
        "answers_max_abs_diff (4-decimal diagnostics)": answer_diff,
        "kinds": {kind: summary(diffs[kind], *counts[kind]) for kind in kinds},
        "per_channel": per_channel,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    shown = ("config", "input", "channels", "answers_max_abs_diff (4-decimal diagnostics)", "kinds")
    print(json.dumps({k: result[k] for k in shown}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
