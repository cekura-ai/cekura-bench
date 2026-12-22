import json

import pytest

from ck_turn_real import run
from ck_turn_real.score import over_customer, reply_credit, talked


def test_reply_credit_curve():
    assert reply_credit(1.5) == pytest.approx(0.5)
    assert round(reply_credit(1.0), 2) == 0.92
    assert round(reply_credit(2.0), 2) == 0.08
    assert reply_credit(None) == 0.0


def test_talk_in_a_pause_and_over_the_customer():
    pause = (1.0, 2.0)
    assert talked([(0.2, 1.3)], *pause)  # a reply that started before the pause and runs into it
    assert not talked([(0.2, 1.05)], *pause)  # its last frame only
    assert not talked(None, *pause)
    assert over_customer(1.0, [(0.0, 2.0)]) and not over_customer(1.9, [(0.0, 2.0)])  # the last 0.25 s is a turn end's


def test_shards_balance_by_weight():
    weights = {"a": 10, "b": 9, "c": 1, "d": 1}
    parts = run.shards(weights, 2)
    assert sorted(sum(weights[c] for c in p) for p in parts) == [10, 11]
    assert sorted(c for p in parts for c in p) == sorted(weights)
    assert run.shards({"a": 1}, 6) == [["a"]]


def test_resolve_model():
    assert run.resolve_model("gpt-live-1.1")[:2] == ("gpt-live", "gpt-live-1.1")
    assert run.resolve_model("openai-realtime:gpt-realtime-2.1") == ("openai-realtime", "gpt-realtime-2.1", None)
    with pytest.raises(SystemExit):
        run.resolve_model("nope")


def test_merge_t1_retry_replaces_failed(tmp_path):
    def part(name, conversations):
        d = tmp_path / name
        (d / "artifacts").mkdir(parents=True)
        d.joinpath("run.json").write_text(json.dumps({"conversations": [{"conversation_id": c, "status": s} for c, s in conversations],
                                                      "failures": [], "wall_s": 1.0}))
        d.joinpath("predictions-eot.json").write_text(json.dumps({"schema_version": 1, "predictions": [
            {"conversation_id": c, "status": s} for c, s in conversations]}))
        for c, _ in conversations:
            (d / "artifacts" / c).mkdir()
        return d

    sources = [part("s0", [("1", "ok"), ("2", "error")]), part("retry0", [("2", "ok")])]
    run.merge_t1(tmp_path / "t1", sources, ["1", "2"])
    merged = json.loads((tmp_path / "t1" / "run.json").read_text())
    assert {c["conversation_id"]: c["status"] for c in merged["conversations"]} == {"1": "ok", "2": "ok"}
    preds = json.loads((tmp_path / "t1" / "predictions-eot.json").read_text())["predictions"]
    assert {p["conversation_id"]: p["status"] for p in preds} == {"1": "ok", "2": "ok"}
    assert (tmp_path / "t1" / "artifacts" / "2").resolve() == (tmp_path / "retry0" / "artifacts" / "2")
