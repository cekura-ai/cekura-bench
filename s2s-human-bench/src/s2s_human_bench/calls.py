"""Exported runs: which run folders count, and each call's score.

A run folder holds ``calls/<code>/<call id>/`` with ``call.json``, ``metrics.json``,
``transcript.json`` and ``expected_outcome.json`` per call.

The call score (0-100) is the weighted mean of the skill families the call reached. A
family's value is the share of its reached skills that passed; Task Handling blends that
with the call's task outcome: 100 or 0, whether the agent completed the scenario's main task,
decided from its tool calls (``tasks.py``). The verdict comes from the task file when one is
given, else from the platform's task metric (``metrics.task`` in the config, ``task_metric.py``)
when the run carries it. Runs with neither use the share of the scenario's expected-outcome
lines met (✅ against ❌; 🟡, not reached, is left out).

A platform-only row (``platformOnly`` in the config) is scored only from the verdicts the platform saved: ``bench.py``
loads it without the task file, entity file and agent logs, and with ``platform_only`` a call with a verdict from the
override script, a configured metric without a result or no task verdict stops the export instead of being filled in
locally.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from s2s_human_bench.config import Config, Model, Skill
from s2s_human_bench.entities import EntityFileError, agent_text, agent_text_from_log, entity_verdict, read_log
from s2s_human_bench.tasks import TaskFileError, task_verdict

MET, MISSED = "✅", "❌"
OVERRIDE_MARK = "rescored"  # set on a metric result by the private override script when it replaces the platform's verdict


class PlatformOnlyError(SystemExit):
    """A platform-only row has a call that the platform's saved verdicts cannot score; nothing was written."""


@dataclass
class Call:
    code: str
    call_id: str | int | None  # as exported
    url: str
    seconds: int
    verdicts: dict[str, bool | None]  # skill id -> verdict, skills in family order
    explanations: dict[str, str]
    families: dict[str, float | None]
    outcome: float | None  # task outcome, 0-100: main task done (100/0) by the task file or metric, else share of expected-outcome lines met
    outcome_lines: list[str]
    score: float | None
    latency_ms: float | None
    turn_words: float | None
    task_done: bool = False
    outcome_from: str = "lines"  # what decided the outcome: "tasks" (task file), "metric" (platform task metric) or "lines"
    stalled: bool = False
    agent_ended: bool = False
    spoke: bool = False
    replies: int = 0
    words: int = 0
    unhealthy: bool = False
    tested: list[str] = field(default_factory=list)  # site order
    misses: list[str] = field(default_factory=list)  # site order


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _passed(result: dict[str, Any]) -> bool | None:
    """A binary metric's verdict, or None without one. Exports store it as true/false or, from newer exports, 5/0."""
    score = result.get("score")
    return None if score is None else bool(score)


def verdict(skill: Skill, result: dict[str, Any]) -> bool | None:
    """True / False, or None when the skill was not reached or does not apply."""
    score = result.get("score")
    if skill.verdict == "explanation":  # enum metric: its value is not exported, the explanation carries it
        text = result.get("explanation") or ""
        if text.startswith("All "):
            return True
        if text.startswith(("N/A", "Not reached", "Excluded")) or not text:
            return None
        return False
    if skill.verdict == "count":
        return None if score is None else score == 0
    return _passed(result)


def outcome_share(lines: list[str]) -> float | None:
    met = sum(1 for x in lines if x.startswith(MET))
    missed = sum(1 for x in lines if x.startswith(MISSED))
    return 100 * met / (met + missed) if met + missed else None


def family_scores(cfg: Config, verdicts: dict[str, bool | None], outcome: float | None) -> dict[str, float | None]:
    fam: dict[str, float | None] = {}
    for key in cfg.families:
        vals = [v for s in cfg.skills if s.family == key and (v := verdicts.get(s.id)) is not None]
        fam[key] = 100 * sum(vals) / len(vals) if vals else None
    task = cfg["scoring"].get("taskFamily", "task")
    if outcome is not None:
        w = cfg.scoring["outcomeInTask"]
        fam[task] = outcome if fam[task] is None else (1 - w) * fam[task] + w * outcome
    return fam


def call_score(weights: dict[str, float], families: dict[str, float | None]) -> float | None:
    """Weighted mean of the families the call reached; None when it reached none."""
    parts = [(weights[k], v) for k, v in families.items() if v is not None]
    return sum(w * v for w, v in parts) / sum(w for w, _ in parts) if parts else None


def _seconds(duration: str | None) -> int:
    mm, ss = ((duration or "0:00").split(":") + ["0"])[:2]
    return int(mm) * 60 + int(ss)


def _speaker(turn: dict[str, Any], prefix: str) -> bool:
    return (turn.get("role") or "").startswith(prefix) and bool((turn.get("content") or "").strip())


def _went_quiet(agent: list[dict[str, Any]], caller: list[dict[str, Any]], limit: float) -> bool:
    """The agent stayed silent longer than ``limit`` after a caller turn, and spoke before the caller did."""
    for ct in caller:
        end = ct.get("end_time") or 0
        nxt = [a.get("start_time") for a in agent if (a.get("start_time") or 0) > end]
        nxt_caller = [x.get("start_time") for x in caller if (x.get("start_time") or 0) > end]
        if nxt and min(nxt) - end > limit and (not nxt_caller or min(nxt_caller) > min(nxt)):
            return True
    return False


def _platform_only_problem(cfg: Config, results: dict[int, dict[str, Any]]) -> str | None:
    """Why the platform's saved verdicts alone cannot score this call, or None when they can."""
    overridden = sorted(i for i, r in results.items() if OVERRIDE_MARK in r)
    if overridden:
        return f"the override script replaced the verdicts of metrics {overridden}"
    missing = sorted(({s.metric for s in cfg.skills} | set(cfg["metrics"].values())) - set(results))
    if missing:
        return f"metrics {missing} have no result; rescore the run with the locked metrics"
    if "task" in cfg["metrics"] and _passed(results[cfg["metrics"]["task"]]) is None:
        return "the task metric gave no verdict; rescore the call"
    return None


def load_call(cfg: Config, call_json: Path, *, platform_only: bool = False) -> Call:
    meta = _read(call_json)
    results = {r["id"]: r for r in _read(call_json.with_name("metrics.json"))["results"]}
    if platform_only and (problem := _platform_only_problem(cfg, results)):
        raise PlatformOnlyError(f"{call_json.parent}: platform-only row, but {problem}")
    transcript = _read(call_json.with_name("transcript.json"))
    lines = _read(call_json.with_name("expected_outcome.json")).get("explanation") or []
    inputs, metric_ids = cfg["inputs"], cfg["metrics"]

    verdicts = {s.id: verdict(s, results[s.metric]) if s.metric in results else None for s in cfg.skills}
    explanations = {s.id: results[s.metric].get("explanation") or "" for s in cfg.skills if s.metric in results}
    if cfg.entities is not None:  # the entity file decides its skill in every call
        skill, spec = cfg.entities.skill, cfg.entities.details.get(meta["code"])
        if spec:
            extra = call_json.with_name("call_additional_metadata.json")
            own = agent_text(_read(extra)) if extra.exists() else None
            log = cfg.agent_logs / f"{call_json.parent.name}.json" if cfg.agent_logs else None
            if own is None and log is not None and log.exists():  # a run recorded before agent_text
                own = agent_text_from_log(read_log(log))
            verdicts[skill], explanations[skill] = entity_verdict(spec, transcript, own, inputs["agentRolePrefix"], inputs["callerRolePrefix"])
        elif verdicts[skill] is not None:
            raise EntityFileError(f"entity file has no detail for {meta['code']}, which the platform scored for skill {skill}")
        else:
            explanations.pop(skill, None)
    platform_task = _passed(results.get(metric_ids["task"], {})) if "task" in metric_ids else None
    if cfg.tasks is not None:
        if meta["code"] not in cfg.tasks:
            raise TaskFileError(f"task file has no task for {meta['code']}")
        task_done, _ = task_verdict(cfg.tasks[meta["code"]], transcript)
        outcome: float | None = 100.0 if task_done else 0.0
        outcome_from = "tasks"
    elif platform_task is not None:  # the same checker, run on the platform as a metric (task_metric.py)
        task_done = platform_task
        outcome = 100.0 if task_done else 0.0
        outcome_from = "metric"
    else:
        outcome = outcome_share(lines)
        task_done = sum(x.startswith(MISSED) for x in lines) == 0 and sum(x.startswith(MET) for x in lines) > 0
        outcome_from = "lines"
    families = family_scores(cfg, verdicts, outcome)
    agent = [t for t in transcript if _speaker(t, inputs["agentRolePrefix"])]
    caller = [t for t in transcript if _speaker(t, inputs["callerRolePrefix"])]
    tools = [(t.get("data") or {}).get("name") for t in transcript if (t.get("data") or {}).get("name")]
    health = inputs["healthCheckName"]
    site = cfg.skills_by_site
    return Call(
        code=meta["code"],
        call_id=meta.get("call_id"),
        url=meta["dashboard_url"],
        seconds=_seconds(meta.get("duration")),
        verdicts=verdicts,
        explanations=explanations,
        families=families,
        outcome=outcome,
        outcome_lines=lines,
        score=call_score(cfg.weights, families),
        latency_ms=results.get(metric_ids["latency"], {}).get("score"),
        turn_words=results.get(metric_ids["turnLength"], {}).get("score"),
        task_done=task_done,
        outcome_from=outcome_from,
        stalled=_went_quiet(agent, caller, cfg.scoring["stallSeconds"]),
        agent_ended=inputs["endCallTool"] in tools,
        spoke=bool(agent),
        replies=len(agent),
        words=sum(len((a.get("content") or "").split()) for a in agent),
        unhealthy=any(health in (r.get("name") or "") and _passed(r) is False for r in results.values()),
        tested=[s.id for s in site if verdicts[s.id] is not None],
        misses=[s.id for s in site if verdicts[s.id] is False],
    )


def call_files(run: Path) -> list[Path]:
    return sorted(run.glob("calls/*/*/call.json"))


def load_run(cfg: Config, run: Path, exclude_unhealthy: bool = False, *, platform_only: bool = False, codes: tuple[str, ...] | None = None) -> dict[str, Call]:
    """A run's calls by scenario code, in code order; with ``codes``, only those scenarios. With ``exclude_unhealthy``,
    calls whose simulation-health check failed (our setup broke, not the model) are left out."""
    calls = {}
    for path in call_files(run):
        if codes is not None and path.parent.parent.name not in codes:  # calls/<code>/<call id>/call.json
            continue
        call = load_call(cfg, path, platform_only=platform_only)
        if exclude_unhealthy and call.unhealthy:
            continue
        calls[call.code] = call
    return calls


def silent_calls(run: Path, agent_prefix: str) -> int:
    return sum(1 for t in run.glob("calls/*/*/transcript.json") if not any(_speaker(x, agent_prefix) for x in _read(t)))


def usable_run(cfg: Config, run: Path) -> bool:
    """A complete export where the agent spoke on all but a few calls. A run where it never spoke
    on more calls is a throttled or broken run, not model behaviour (the void-run guard)."""
    inputs = cfg["inputs"]
    if len(list(run.glob("calls/*/*/metrics.json"))) < inputs["callsPerRun"]:
        return False
    return silent_calls(run, inputs["agentRolePrefix"]) <= inputs["maxSilentCalls"]


def swap_runs(cfg: Config, agent_id: int, codes: tuple[str, ...], root: Path) -> list[Path]:
    """The run folders a scenario swap reads from another agent, in name order. Each must hold every
    swapped scenario (it need not hold the rest of the board) and pass the same void-run guard."""
    inputs = cfg["inputs"]
    folders = sorted(root.glob(inputs["agentRunPattern"].format(agent_id=agent_id)))
    return [
        f for f in folders
        if all(any(f.glob(f"calls/{code}/*/metrics.json")) for code in codes)
        and silent_calls(f, inputs["agentRolePrefix"]) <= inputs["maxSilentCalls"]
    ]


def model_runs(cfg: Config, model: Model, root: Path) -> list[Path]:
    """The model's usable run folders, in name order."""
    if model.runs is not None:
        folders = [root / r for r in model.runs]
    else:
        folders = sorted(root.glob(cfg["inputs"]["agentRunPattern"].format(agent_id=model.agent_id)))
    return [f for f in folders if usable_run(cfg, f)]
