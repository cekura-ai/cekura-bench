"""The Cekura custom-code metric that scores entity capture (skill 1.2) on the platform, built from ``entities.py``.

With an entity file, the scorer decides the skill the file names from the call's own evidence (``--entities``):
the agent's first use of the detail the caller gave must be right. ``metric_source`` copies that checker, and
the parts of ``tasks.py`` it uses, into one self-contained file for a platform metric's code field, with the
entity file's details embedded. The details are private, so the built code never goes into this repository:
build it with ``s2s-human-bench entity-metric --entities <file> --out <file>``, paste it into the platform
metric, and record its hash. Change ``entities.py`` or the entity file and rebuild; never edit the built code.

On the platform the metric reads the scenario code from the test profile's ``agent_dir`` (``s2shb-<code>``),
the agent's own text from the run's ``agent_text`` metadata or else its execution log (``data["logs"]``, which
only harness runs carry), and the transcript from ``cekura_transcript_json``: the inputs the scorer reads from
an exported call, its ``call_additional_metadata.json`` and the ``--agent-logs`` folder.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from s2s_human_bench.entities import load_entities
from s2s_human_bench.task_metric import _StripAnnotations

HEADER = """\
# Human Bench: entity capture (Cekura custom-code metric, binary, no LLM).
#
# Built from s2s-human-bench/src/s2s_human_bench/entities.py and tasks.py by `s2s-human-bench entity-metric`,
# with a private entity file embedded (ENTITIES). Change those and rebuild; never edit this copy.
# TRUE: the agent's first use of the detail the caller gave was right. FALSE: it was wrong.
# None: the scenario has no detail, the detail was never used, or no verdict.
"""

WRAPPER = """

def _scenario_code(data):
    profile = data.get("test_profile") or {}
    nested = (profile.get("information") or {}).get("main_agent_variables") or profile.get("main_agent_variables") or {}
    match = re.match(r"s2shb-([A-Z]+[0-9]+)", str(profile.get("agent_dir") or nested.get("agent_dir") or ""))
    return match.group(1) if match else None


def _transcript(data):
    raw = data.get("cekura_transcript_json")
    if raw is None:
        raw = data.get("transcript_json")
    if isinstance(raw, str):
        raw = json.loads(raw, strict=False)
    if not isinstance(raw, list):
        raise ValueError("transcript unavailable")
    return raw


def _own_text(data):
    own = agent_text({"provider_call_details": data.get("provider_call_data"), "metadata": data.get("metadata")})
    logs = data.get("logs")
    if own is None and logs:
        if isinstance(logs, str):
            logs = json.loads(logs, strict=False)
        own = agent_text_from_log(logs if isinstance(logs, dict) else {"entries": logs})
    return own


try:
    _code = _scenario_code(data)
    _spec = ENTITIES.get(_code) if _code else None
    if _spec is None:
        _result, _explanation = None, "No entity-capture detail for this scenario (not reached)."
    else:
        _result, _explanation = entity_verdict(_spec, _transcript(data), _own_text(data), AGENT_PREFIX, CALLER_PREFIX)
except Exception as error:
    _result = None
    _explanation = "Evaluation error (no verdict): " + type(error).__name__ + ": " + str(error)
"""

_HERE = Path(__file__).parent
_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "human-bench.json"
_DROP_IMPORTS = {"__future__", "dataclasses", "pathlib", "typing", "s2s_human_bench.tasks"}
_DROP = {"tasks.py": {"load_tasks", "TaskFileError"}, "entities.py": {"load_entities", "read_log", "EntityFile", "EntityFileError"}}


class _Rename(ast.NodeTransformer):
    """Gives a tasks.py name that entities.py also defines its own name, so neither copy shadows the other."""

    def __init__(self, names: set[str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.names:
            node.id = "_tasks" + node.id
        return node


def _body(name: str) -> list[ast.stmt]:
    """A module's statements without its docstring, the imports the metric does not need and the file loaders."""
    tree = ast.parse((_HERE / name).read_text(encoding="utf-8"))
    kept = []
    for i, node in enumerate(tree.body):
        if i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.ImportFrom) and node.module in _DROP_IMPORTS:
            continue
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in _DROP[name]:
            continue
        kept.append(node)
    return kept


def _top_names(body: list[ast.stmt]) -> set[str]:
    names = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _skill_ids(config: dict[str, Any]) -> set[str]:
    ids: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("id"), str) and "metric" in value:
                ids.add(value["id"])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(config)
    return ids


def metric_source(entities_path: Path, config_path: Path | None = None) -> str:
    """The metric's code: the entity checker and the task helpers it uses, the entity file's details and the wrapper."""
    config = json.loads((config_path or _DEFAULT_CONFIG).read_text(encoding="utf-8"))
    details = load_entities(entities_path, _skill_ids(config)).details
    tasks, entities = _body("tasks.py"), _body("entities.py")
    renamer = _Rename(_top_names(tasks) & _top_names(entities))
    tree = ast.Module(body=[renamer.visit(node) for node in tasks] + entities, type_ignores=[])
    tree = ast.fix_missing_locations(_StripAnnotations().visit(tree))
    inputs = config["inputs"]
    constants = f"\n\nENTITIES = {details!r}\nAGENT_PREFIX = {inputs['agentRolePrefix']!r}\nCALLER_PREFIX = {inputs['callerRolePrefix']!r}\n"
    return HEADER + "\n" + ast.unparse(tree) + constants + WRAPPER
