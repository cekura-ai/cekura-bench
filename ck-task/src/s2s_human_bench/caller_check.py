"""After-run check: the calls where the test itself went wrong, listed for a person to decide re-runs.

It reads the platform's run records (``run.json``, one per call, as the run-set export saves them) and flags a call
when the test caller or the call itself broke. It never reads the model's verdicts: the only metric it looks at is
the simulation health check, which is about the call, not the model. It changes nothing and re-runs nothing.

The test caller went wrong:

* **Hung up early:** the caller ended the call in its first ``earlyEndSeconds`` without a scripted ending. Its last
  line is none of the script's ending lines (the lines of the cues that end the call, with clip texts from the clips
  file), and neither side said goodbye nor did the agent announce a transfer.
* **Stuck:** ``stuckPrompts`` or more times, the caller asked whether the agent was still there instead of answering
  the agent's question. A prompt after the caller's own answer does not count: there the agent went quiet.

The call broke:

* **Agent stopped responding:** the platform ended the call on the agent's silence, with the caller's last line
  unanswered.
* **Simulation health failed.**
* **Harness record:** a harness run (``harnessRunTypes``) without its harness record, running a definition other than
  the one its test profile names, or with an agent commit missing or different from the rest of its run set.

All settings are in the config's ``callerCheck`` block.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from s2s_human_bench.calls import _seconds
from s2s_human_bench.config import Config, ConfigError

_AUDIO = re.compile(r'<audio\s+id="([^"]+)"\s*/>')
_TAG = re.compile(r"<[^>]+>")
_MARKER = re.compile(r"\[[^\]]*\]")  # transcript markers such as [silence] or [noise:cough]
_PROFILE_CODE = re.compile(r"s2shb-([A-Z]+[0-9]+)")
_NAME_CODE = re.compile(r"([A-Z]+[0-9]+):")
UNCHECKED = "unchecked"

Turns = list[tuple[str, float, str]]
Found = tuple[str, list[str]]  # what went wrong, and the turns that show it


@dataclass
class Flag:
    call_id: Any
    code: str
    duration: str
    reasons: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)  # the turns that show a caller or silence problem


@dataclass
class RunSet:
    result_id: Any
    name: str
    calls: int = 0
    flags: list[Flag] = field(default_factory=list)


def load_clips(path: Path | None) -> dict[str, dict[str, str]]:
    """Clip texts by scenario and clip id, from ``{scenario: [{clip_id, text}, ...]}``; empty when no file is given."""
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {code: {c["clip_id"]: c.get("text") or "" for c in clips} for code, clips in raw.items()}


def read_records(folder: Path) -> list[dict[str, Any]]:
    """Every run record under ``folder``, once per call, following symlinked run folders."""
    records: dict[Any, dict[str, Any]] = {}
    for dirpath, _dirs, files in os.walk(folder, followlinks=True):
        if "run.json" in files:
            record = json.loads(Path(dirpath, "run.json").read_text(encoding="utf-8"))
            records.setdefault(record.get("id"), record)
    return list(records.values())


def _settings(cfg: Config) -> dict[str, Any]:
    if "callerCheck" not in cfg.raw:
        raise ConfigError("config has no 'callerCheck' block")
    return cfg.raw["callerCheck"]


def _profile_dir(record: dict[str, Any]) -> str | None:
    info = (record.get("test_profile_data") or {}).get("information") or {}
    return info.get("agent_dir") or (info.get("main_agent_variables") or {}).get("agent_dir")


def _code(record: dict[str, Any]) -> str:
    match = _PROFILE_CODE.match(str(_profile_dir(record) or "")) or _NAME_CODE.match(str(record.get("scenario_name") or ""))
    return match.group(1) if match else "?"


def _ended(record: dict[str, Any]) -> str | None:
    return (record.get("metadata") or {}).get("ended_reason")


def _turns(record: dict[str, Any], agent: str, caller: str) -> Turns | None:
    """Spoken turns as (who, start seconds, text), from Cekura's own transcript; None when the record has none."""
    raw = record.get("cekura_transcript_json")
    if isinstance(raw, str):
        raw = json.loads(raw, strict=False)
    if not isinstance(raw, list):
        return None
    turns = []
    for t in raw:
        role, text = t.get("role") or "", (t.get("content") or "").strip()
        if text and (role.startswith(agent) or role.startswith(caller)):
            turns.append(("agent" if role.startswith(agent) else "caller", float(t.get("start_time") or 0), text))
    return turns


def _words(text: str) -> str:
    return " " + " ".join(re.sub(r"[^\w ]+", " ", _MARKER.sub(" ", text).lower()).split()) + " "


def _endings(record: dict[str, Any], clips: dict[str, str]) -> list[str] | None:
    """What the caller says in each script cue that ends the call; None when the script or a clip text is missing."""
    try:
        script = json.loads(record.get("scenario_instructions") or "")
    except (json.JSONDecodeError, TypeError):
        return None
    cues = (script.get("conditions") or []) if isinstance(script, dict) else []
    lines = []
    for cue in cues:
        parts = [cue.get("say") or ""] + [p for p in cue.get("then") or [] if isinstance(p, str)]
        if not any("<endcall" in p for p in parts):
            continue
        if any(clip not in clips for p in parts for clip in _AUDIO.findall(p)):
            return None
        said = " ".join(_TAG.sub(" ", _AUDIO.sub(lambda m: " " + clips[m.group(1)] + " ", p)) for p in parts)
        if said.strip():
            lines.append(said)
    return lines


def _quote(turns: Turns, start: int, end: int | None = None) -> list[str]:
    return [f"{who.capitalize()} {int(t) // 60:02d}:{int(t) % 60:02d}  {text[:160]}" for who, t, text in turns[start:end]]


def _hung_up_early(record: dict[str, Any], turns: Turns, s: dict[str, Any], clips: dict[str, str]) -> Found | str | None:
    duration = record.get("duration")
    if _ended(record) not in s["callerEndReasons"] or _seconds(duration) > s["earlyEndSeconds"]:
        return None
    endings = _endings(record, clips)
    if endings is None:
        return UNCHECKED
    caller = next((text for who, _, text in reversed(turns) if who == "caller"), "")
    agent = next((text for who, _, text in reversed(turns) if who == "agent"), "")
    if caller and any(_words(caller) in _words(e) or _words(e) in _words(caller) for e in endings):
        return None
    goodbye, hand_off = re.compile(s["goodbye"], re.I), re.compile(s["handOff"], re.I)
    if goodbye.search(_MARKER.sub(" ", caller)) or goodbye.search(agent) or hand_off.search(agent):
        return None
    reason = f"Caller hung up at {duration} without a scripted ending: its last line is none of the script's ending lines, and nobody said goodbye."
    return reason, _quote(turns, -3)


def _stuck(turns: Turns, s: dict[str, Any]) -> Found | None:
    """The caller answered an agent question by asking whether the agent was still there. A prompt after the caller's
    own answer is not counted: there the agent went quiet, which is the model's doing."""
    prompt = re.compile(s["stillTherePrompt"], re.I)
    hits = [i for i in range(1, len(turns)) if turns[i][0] == "caller" and prompt.search(turns[i][2]) and turns[i - 1][0] == "agent" and "?" in turns[i - 1][2]]
    if len(hits) < s["stuckPrompts"]:
        return None
    reason = f"Caller stuck: {len(hits)} times it asked whether the agent was still there instead of answering the agent's question."
    return reason, _quote(turns, hits[0] - 1, hits[0] + 1)


def _went_silent(record: dict[str, Any], turns: Turns, s: dict[str, Any]) -> Found | None:
    if _ended(record) not in s["agentSilenceEndReasons"] or not turns or turns[-1][0] != "caller":
        return None
    return "Agent stopped responding: the platform ended the call on silence, with the caller's last line unanswered.", _quote(turns, -3)


def _health_failed(record: dict[str, Any], name: str) -> str | None:
    for metric in (record.get("evaluation") or {}).get("metrics") or []:
        if name in (metric.get("name") or "") and (metric.get("passed") is False or metric.get("score") is False):
            return "Simulation health failed: " + (metric.get("explanation") or "no explanation")
    return None


def _harness(record: dict[str, Any], usual_commit: str | None, s: dict[str, Any]) -> list[str]:
    if record.get("run_type") not in s["harnessRunTypes"]:
        return []
    meta = record.get("metadata") or {}
    if "integrity" not in meta:
        return ["Harness run without its harness record."]
    reasons = []
    ran, named = meta.get("agent_definition"), _profile_dir(record)
    if ran and named and ran != named:
        reasons.append(f"Harness ran definition {ran}, but the test profile names {named}.")
    commit = meta.get("agent_commit")
    if not commit:
        reasons.append("No agent commit in the harness record.")
    elif usual_commit and commit != usual_commit:
        reasons.append(f"Agent commit {commit[:40]} differs from the rest of the run set ({usual_commit[:40]}).")
    return reasons


def check(cfg: Config, records: list[dict[str, Any]], clips: dict[str, dict[str, str]]) -> tuple[list[RunSet], Counter[str]]:
    """Run sets (one per result) with their flagged calls, and counts of calls a check could not read."""
    s, inputs = _settings(cfg), cfg["inputs"]
    sets: dict[Any, RunSet] = {}
    commits: dict[Any, Counter[str]] = defaultdict(Counter)
    for r in records:
        if r.get("run_type") in s["harnessRunTypes"] and (r.get("metadata") or {}).get("agent_commit"):
            commits[r.get("result_id")][r["metadata"]["agent_commit"]] += 1
    usual = {result: seen.most_common(1)[0][0] for result, seen in commits.items() if len(seen) > 1}  # only where commits differ
    unread: Counter[str] = Counter()
    for r in sorted(records, key=lambda x: (str(x.get("result_id")), _code(x), str(x.get("id")))):
        run_set = sets.setdefault(r.get("result_id"), RunSet(r.get("result_id"), r.get("result_name") or ""))
        run_set.calls += 1
        code = _code(r)
        reasons = [x for x in (_health_failed(r, inputs["healthCheckName"]),) if x] + _harness(r, usual.get(r.get("result_id")), s)
        turns = _turns(r, inputs["agentRolePrefix"], inputs["callerRolePrefix"])
        found: list[Found] = []
        if turns is None:
            unread["no transcript"] += 1
        else:
            early = _hung_up_early(r, turns, s, clips.get(code, {}))
            if early == UNCHECKED:
                unread["early hang-up not checked (no script or clip text)"] += 1
            elif early:
                found.append(early)
            found += [x for x in (_stuck(turns, s), _went_silent(r, turns, s)) if x]
        if reasons or found:
            quotes = list(dict.fromkeys(line for _, lines in found for line in lines))
            run_set.flags.append(Flag(r.get("id"), code, r.get("duration") or "", [why for why, _ in found] + reasons, quotes))
    return list(sets.values()), unread


def render(run_sets: list[RunSet], unread: Counter[str]) -> str:
    """The report as Markdown: each run set's flagged calls with their reasons and last turns."""
    calls, flagged = sum(r.calls for r in run_sets), sum(len(r.flags) for r in run_sets)
    out = [
        "# After-run check",
        "",
        f"{calls} calls read, {flagged} flagged. Each flag is for a person to read; nothing was re-run or changed.",
    ]
    if unread:
        out.append("Not checked: " + "; ".join(f"{n} calls, {why}" for why, n in sorted(unread.items())) + ".")
    for run_set in run_sets:
        out += ["", f"## Result {run_set.result_id} {run_set.name}".rstrip() + f": {run_set.calls} calls, {len(run_set.flags)} flagged"]
        for f in run_set.flags:
            out += ["", f"- **{f.call_id}** {f.code} ({f.duration})"]
            out += [f"  - {reason}" for reason in f.reasons]
            out += [f"    > {line}" for line in f.quotes]
    return "\n".join(out) + "\n"
