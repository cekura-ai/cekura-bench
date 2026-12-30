"""The after-run check flags calls where the test itself went wrong, from run records alone. Synthetic calls only."""

import json

import pytest

from s2s_human_bench.caller_check import check, load_clips, read_records, render
from s2s_human_bench.cli import DEFAULT_CONFIG
from s2s_human_bench.config import load_config

CLIPS = {"F01": {"f01-name": "My name is Sam Lee.", "f01-done": "Thanks, that's everything I needed."}}
SCRIPT = json.dumps(
    {
        "role": "Synthetic caller.",
        "conditions": [
            {"when": "When asked for a name", "say": '<audio id="f01-name" />'},
            {"when": "After the agent confirms the card is locked", "say": '<audio id="f01-done" /> <endcall />'},
        ],
    }
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG)  # the shipped callerCheck settings


def agent(t: float, text: str) -> dict:
    return {"role": "Main Agent", "start_time": t, "end_time": t + 2, "content": text}


def caller(t: float, text: str) -> dict:
    return {"role": "Testing Agent", "start_time": t, "end_time": t + 2, "content": text}


def record(turns, ended="Testing agent-ended-call", duration="01:10", call_id=1, run_type="Voice", metadata=None, health=True, metrics=()):
    return {
        "id": call_id,
        "result_id": 9,
        "result_name": "synthetic row",
        "duration": duration,
        "run_type": run_type,
        "scenario_name": "F01: synthetic",
        "scenario_instructions": SCRIPT,
        "metadata": {"ended_reason": ended, **(metadata or {})},
        "test_profile_data": {"information": {"agent_dir": "s2shb-F01"}},
        "cekura_transcript_json": turns,
        "evaluation": {
            "metrics": [{"name": "S2S simulation health", "passed": health, "explanation": "" if health else "Unhealthy: no agent audio."}, *metrics]
        },
    }


def reasons(cfg, *records, clips=CLIPS) -> dict:
    sets, _ = check(cfg, list(records), clips)
    return {f.call_id: f.reasons for s in sets for f in s.flags}


OPENING = [agent(0, "Thanks for calling. What's your name?"), caller(3, "My name is Sam Lee.")]


def test_a_scripted_ending_is_not_flagged(cfg):
    turns = OPENING + [agent(6, "Your card is locked."), caller(9, "Thanks, that's everything I needed.")]
    assert reasons(cfg, record(turns)) == {}


def test_an_unscripted_early_hang_up_is_flagged(cfg):
    turns = OPENING + [agent(6, "Thanks, Sam. Let me check that for you."), caller(9, "Okay.")]
    got = reasons(cfg, record(turns, duration="00:59"))
    assert got == {1: ["Caller hung up at 00:59 without a scripted ending: its last line is none of the script's ending lines, and nobody said goodbye."]}


@pytest.mark.parametrize("last", [agent(6, "Transferring you now."), caller(6, "Okay, bye."), agent(6, "Have a great day!")])
def test_a_goodbye_or_a_transfer_ends_the_call_naturally(cfg, last):
    assert reasons(cfg, record(OPENING + [last])) == {}


def test_a_late_hang_up_is_left_to_the_verdicts(cfg):
    turns = OPENING + [agent(6, "Let me check that for you."), caller(9, "Okay.")]
    assert reasons(cfg, record(turns, duration="04:30")) == {}


def test_without_clip_texts_the_hang_up_is_not_checked(cfg):
    turns = OPENING + [agent(6, "Let me check that for you."), caller(9, "Okay.")]
    sets, unread = check(cfg, [record(turns, duration="00:59")], {})
    assert [f for s in sets for f in s.flags] == []
    assert unread == {"early hang-up not checked (no script or clip text)": 1}


def stuck_turns(prompts: int, question: bool = True, answered: bool = False) -> list:
    turns = list(OPENING)
    for i in range(prompts):
        turns.append(agent(10 + 10 * i, "Can you confirm your date of birth?" if question else "One moment."))
        if answered:
            turns.append(caller(13 + 10 * i, "Yes."))
        turns.append(caller(16 + 10 * i, "Are you still there?"))
    return turns + [agent(60, "Your card is locked."), caller(63, "Thanks, that's everything I needed.")]


def test_a_caller_that_asks_if_the_agent_is_there_instead_of_answering_is_stuck(cfg):
    sets, _ = check(cfg, [record(stuck_turns(3))], CLIPS)
    flag = sets[0].flags[0]
    assert flag.reasons == ["Caller stuck: 3 times it asked whether the agent was still there instead of answering the agent's question."]
    assert flag.quotes == ["Agent 00:10  Can you confirm your date of birth?", "Caller 00:16  Are you still there?"]
    assert reasons(cfg, record(stuck_turns(2))) == {}
    assert reasons(cfg, record(stuck_turns(4, question=False))) == {}


def test_a_prompt_after_the_callers_own_answer_is_the_agent_going_quiet(cfg):
    assert reasons(cfg, record(stuck_turns(4, answered=True))) == {}


def test_an_agent_that_stopped_responding_is_flagged(cfg):
    silent = OPENING + [caller(20, "Are you still there?"), caller(31, "Are you still there?")]
    assert reasons(cfg, record(silent, ended="Main agent-silence-timed-out")) == {
        1: ["Agent stopped responding: the platform ended the call on silence, with the caller's last line unanswered."]
    }
    finished = OPENING + [agent(6, "Your card is locked. Goodbye!")]
    assert reasons(cfg, record(finished, ended="Main agent-silence-timed-out")) == {}


def test_a_failed_health_check_is_flagged(cfg):
    turns = OPENING + [agent(6, "Your card is locked."), caller(9, "Thanks, that's everything I needed.")]
    assert reasons(cfg, record(turns, health=False)) == {1: ["Simulation health failed: Unhealthy: no agent audio."]}


def test_model_verdicts_are_never_read(cfg):
    turns = OPENING + [agent(6, "Your card is locked."), caller(9, "Thanks, that's everything I needed.")]
    fails = [{"name": "S2S Task Completion", "passed": False}, {"name": "S2S 1.2 Entity capture", "passed": False}]
    assert reasons(cfg, record(turns, metrics=fails)) == {}


def test_the_harness_record_is_checked_on_harness_runs_only(cfg):
    turns = OPENING + [agent(6, "Your card is locked."), caller(9, "Thanks, that's everything I needed.")]
    harness = {"integrity": {}, "agent_definition": "s2shb-F01", "agent_commit": "abc"}
    calls = [
        record(turns, call_id=1, run_type="Pipecat", metadata=harness),
        record(turns, call_id=2, run_type="Pipecat", metadata=harness),
        record(turns, call_id=3, run_type="Pipecat"),
        record(turns, call_id=4, run_type="Pipecat", metadata={**harness, "agent_definition": "s2shb-F02"}),
        record(turns, call_id=5, run_type="Pipecat", metadata={**harness, "agent_commit": "def"}),
        record(turns, call_id=6),  # a hosted agent has no harness record
    ]
    assert reasons(cfg, *calls) == {
        3: ["Harness run without its harness record."],
        4: ["Harness ran definition s2shb-F02, but the test profile names s2shb-F01."],
        5: ["Agent commit def differs from the rest of the run set (abc)."],
    }


def test_the_report_reads_each_call_once_and_quotes_its_last_turns(cfg, tmp_path):
    turns = OPENING + [agent(6, "Thanks, Sam. Let me check that for you."), caller(9, "Okay.")]
    run = tmp_path / "export" / "9" / "1"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(record(turns, duration="00:59")), encoding="utf-8")
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "9").symlink_to(tmp_path / "export" / "9")  # the same call through a symlinked run folder
    clips = tmp_path / "scenario_clips.json"
    clips.write_text(json.dumps({"F01": [{"clip_id": k, "text": v} for k, v in CLIPS["F01"].items()]}), encoding="utf-8")
    records = read_records(tmp_path)
    assert len(records) == 1
    report = render(*check(cfg, records, load_clips(clips)))
    assert "1 calls read, 1 flagged" in report
    assert "## Result 9 synthetic row: 1 calls, 1 flagged" in report
    assert "- **1** F01 (00:59)" in report
    assert "    > Agent 00:06  Thanks, Sam. Let me check that for you." in report
    assert "    > Caller 00:09  Okay." in report
