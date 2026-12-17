"""The platform entity metric is the scorer's checker: built from entities.py with an entity file embedded, it
gives the scorer's verdict and explanation from the inputs the platform passes. Synthetic details and calls only."""

import ast
import json

import pytest

from s2s_human_bench import entities, tasks
from s2s_human_bench.entities import agent_text_from_log, entity_verdict
from s2s_human_bench.entity_metric import metric_source

DETAILS = {
    "F01": {"kind": "digits", "true": "3005", "keys": "(from_)?account_last4", "cue": "checking|account ending"},
    "H02": {"kind": "name", "true": "okafor", "first": "chidi", "keys": "name"},
}


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("entities") / "entities.json"
    path.write_text(json.dumps({"skill": "1.2", "entities": DETAILS}), encoding="utf-8")
    return metric_source(path)


def run_metric(source: str, data: dict) -> tuple:
    """Run the metric code the way the platform does: a ``data`` dict in, ``_result`` and ``_explanation`` out."""
    env = {"data": data}
    exec(compile(source, "entity_metric", "exec"), env)  # noqa: S102 - the platform runs it the same way
    return env["_result"], env["_explanation"]


def caller(t: float, text: str) -> dict:
    return {"role": "Testing Agent", "start_time": t, "content": text}


def agent(t: float, text: str) -> dict:
    return {"role": "Main Agent", "start_time": t, "content": text}


def fc(tool: str, t: float, **args) -> dict:
    return {"role": "Function Call", "start_time": t, "data": {"name": tool, "arguments": json.dumps(args)}}


def said(t: int, text: str) -> dict:
    return {"level": "INFO", "logger": "bot", "message": f'[00:{t:02d}] agent said: "{text}"'}


GIVEN = caller(5, "My checking account ends three zero zero five.")
CASES = [
    ("F01", [GIVEN, fc("get_account", 9, account_last4="3005")], None),
    ("F01", [GIVEN, fc("get_account", 9, account_last4="3050")], None),
    ("F01", [GIVEN, agent(8, "I have your checking account ending three zero zero five.")], None),
    ("F01", [GIVEN, agent(8, "Your checking account ending three zero zero six, got it.")], [said(8, "Your checking account ending 3005, got it.")]),
    ("F01", [GIVEN, agent(8, "Thanks, one moment.")], None),
    ("F01", [GIVEN, agent(8, "Your checking account ending 3005, one moment."), fc("get_account", 9, account_last4="3050")], None),
    ("H02", [caller(4, "It's Chidi Okafor."), fc("verify_customer", 7, name="Chidi Okafor")], None),
]


@pytest.mark.parametrize("code, transcript, logs", CASES)
def test_metric_gives_the_scorer_verdict(source, code, transcript, logs):
    own = agent_text_from_log({"entries": logs}) if logs else None
    want = entity_verdict(DETAILS[code], transcript, own, "Main", "Testing")
    data = {"test_profile": {"agent_dir": f"s2shb-{code}"}, "cekura_transcript_json": transcript}
    if logs:
        data["logs"] = logs  # the platform passes a harness run's log entries as a list
    assert run_metric(source, data) == want


def test_agent_text_in_the_run_record_comes_before_the_log(source):
    transcript = [GIVEN, agent(8, "Your checking account ending three zero zero six, got it.")]
    record = {"agent_text": {"from": "model", "turns": ["Your checking account ending 3006, got it."]}}
    data = {
        "test_profile": {"agent_dir": "s2shb-F01"},
        "cekura_transcript_json": transcript,
        "provider_call_data": {"custom_metadata": record},
        "logs": [said(8, "Your checking account ending 3005, got it.")],
    }
    assert run_metric(source, data) == entity_verdict(DETAILS["F01"], transcript, record["agent_text"], "Main", "Testing")


def test_scenario_code_comes_from_the_agent_dir(source):
    transcript = [GIVEN, fc("get_account", 9, account_last4="3005")]
    nested = {"information": {"main_agent_variables": {"agent_dir": "s2shb-F01-d2"}}}
    assert run_metric(source, {"test_profile": nested, "cekura_transcript_json": json.dumps(transcript)})[0] is True


def test_a_scenario_without_a_detail_is_not_reached(source):
    got = run_metric(source, {"test_profile": {"agent_dir": "s2shb-F99"}, "cekura_transcript_json": [GIVEN]})
    assert got == (None, "No entity-capture detail for this scenario (not reached).")


def test_build_keeps_each_modules_own_names(source):
    env: dict = {"data": {"test_profile": {}, "cekura_transcript_json": []}}
    exec(compile(source, "entity_metric", "exec"), env)  # noqa: S102
    assert env["_STOP"] == entities._STOP
    assert env["_tasks_STOP"] == tasks._STOP


def test_build_carries_no_annotations_or_loaders(source):
    tree = ast.parse(source)
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert {"entity_verdict", "agent_text", "agent_text_from_log", "tool_calls"} <= names
    assert not names & {"load_entities", "read_log", "load_tasks", "EntityFile", "EntityFileError", "TaskFileError"}
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert not any(f.returns or any(a.annotation for a in f.args.args) for f in functions)
    assert not any(isinstance(n, ast.AnnAssign) for n in ast.walk(tree))
