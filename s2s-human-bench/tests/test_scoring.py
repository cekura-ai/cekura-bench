"""Call score, ratings, tie margin, void-run guard, pass³ and the suite / language splits."""

import json
from dataclasses import replace

import pytest

from conftest import BAD, GOOD, config_dict, write_call, write_run
from s2s_human_bench import rating
from s2s_human_bench.bench import family_means, load_bench, pass_all, scenario_scores
from s2s_human_bench.calls import Call, PlatformOnlyError, call_score, family_scores, load_call, model_runs, swap_runs, usable_run, verdict
from s2s_human_bench.config import ConfigError, load_config, site_order
from s2s_human_bench.entities import EntityFile
from s2s_human_bench.languages import group_scenarios
from s2s_human_bench.s2s import suite_runs
from s2s_human_bench.tasks import TaskFileError

# ---- call score ------------------------------------------------------------------


def test_verdict_kinds(cfg):
    boolean, count = cfg.skill("1.1"), cfg.skill("2.2")
    assert verdict(boolean, {"score": True}) is True
    assert verdict(boolean, {"score": None}) is None
    assert verdict(count, {"score": 0}) is True  # no problems
    assert verdict(count, {"score": 2}) is False


def test_call_score_blends_outcome_into_task(cfg):
    verdicts = {"1.1": True, "1.2": False, "2.1": None, "2.2": True}
    fam = family_scores(cfg, verdicts, outcome=50.0)
    assert fam == {"hearing": 50.0, "task": 0.5 * 100 + 0.5 * 50}
    assert call_score(cfg.weights, fam) == pytest.approx((50 + 75) / 2)


def test_unreached_family_drops_out_of_the_score(cfg):
    fam = family_scores(cfg, {"1.1": True, "1.2": True, "2.1": None, "2.2": None}, outcome=None)
    assert fam["task"] is None
    assert call_score(cfg.weights, fam) == 100.0
    assert call_score(cfg.weights, {"hearing": None, "task": None}) is None


def test_model_family_is_the_mean_of_its_skill_rates(cfg):
    def call(tested, misses, outcome):
        return Call(
            code="B01",
            call_id=None,
            url="",
            seconds=60,
            verdicts={},
            explanations={},
            families={},
            outcome=outcome,
            outcome_lines=[],
            score=None,
            latency_ms=None,
            turn_words=None,
            tested=tested,
            misses=misses,
        )

    # Skill 1.1 passes on three calls, skill 1.2 fails on its one call: each skill counts once, not each call.
    calls = [call(["1.1"], [], 100.0)] * 3 + [call(["1.2", "2.1"], ["1.2"], 0.0)]
    fam = family_means(cfg, calls)
    assert fam["Hearing"] == 50.0
    assert fam["Task"] == 0.5 * 100 + 0.5 * 75


def test_load_call(cfg, tmp_path):
    write_call(tmp_path / "r", "B01", {101: True, 102: None, 201: None, 202: 1}, ["✅ a", "❌ b", "🟡 c"])
    call = load_call(cfg, next((tmp_path / "r").glob("calls/*/*/call.json")))
    assert call.verdicts == {"1.1": True, "1.2": None, "2.1": None, "2.2": False}
    assert call.outcome == 50.0 and not call.task_done
    assert call.score == pytest.approx((100 + 25) / 2)
    assert call.tested == ["1.1", "2.2"] and call.misses == ["2.2"]
    assert call.seconds == 90 and call.latency_ms == 1200 and call.spoke


@pytest.mark.parametrize(("score", "done"), [(5, True), (0, False), (True, True), (False, False)])  # newer exports store 5/0
def test_task_and_health_verdicts_read_both_export_shapes(cfg, tmp_path, score, done):
    cfg.raw["metrics"]["task"] = 950
    cfg.raw["inputs"]["healthCheckName"] = "m960"  # write_call names each result m<id>
    write_call(tmp_path / "r", "B01", {**GOOD, 950: score, 960: score}, ["❌ missed"])
    call = load_call(cfg, tmp_path / "r" / "calls" / "B01" / "1" / "call.json")
    assert call.outcome_from == "metric" and call.task_done is done and call.outcome == (100.0 if done else 0.0)
    assert call.unhealthy is not done


# ---- ratings ---------------------------------------------------------------------


def test_tie_margin():
    assert rating.outcome(80.0, 85.0, 5.0) == 0.5
    assert rating.outcome(80.0, 85.1, 5.0) == 0.0
    assert rating.outcome(90.0, 80.0, 5.0) == 1.0
    scores = {"S1": {"a": 80.0, "b": 84.0}, "S2": {"a": 90.0}}  # S2: b has no call, no game
    assert rating.matches_for(scores, ["a", "b"], 5.0) == [("a", "b", 0.5)]


def test_bradley_terry_orders_and_centres():
    scores = {f"S{i}": {"a": 90.0, "b": 70.0 if i % 3 else 95.0, "c": 50.0} for i in range(12)}
    r = rating.bradley_terry(rating.matches_for(scores, ["a", "b", "c"], 5.0), ["a", "b", "c"])
    assert r["a"] > r["b"] > r["c"]
    assert sum(r.values()) / 3 == pytest.approx(1000.0)
    even = rating.bradley_terry([("a", "b", 0.5)] * 5, ["a", "b"])
    assert even["a"] == pytest.approx(even["b"]) == pytest.approx(1000.0)


def test_reference_is_anchored_and_moves_no_one():
    scores = {f"S{i}": {"a": 90.0, "b": 70.0 if i % 3 else 95.0, "ref": 99.0} for i in range(9)}
    alone = rating.bradley_terry(rating.matches_for(scores, ["a", "b"], 5.0), ["a", "b"])
    both = rating.ratings(scores, ["a", "b"], ["ref"], 5.0)
    assert both["a"] == alone["a"] and both["b"] == alone["b"]
    assert both["ref"] > both["a"]  # it beat everyone
    assert rating.anchored_rating("ref", {"S1": {"a": 1.0}}, alone, 5.0) is None  # never played


def test_bootstrap_is_seeded():
    scores = {f"S{i}": {"a": 90.0 - i, "b": 70.0 + 3 * i} for i in range(8)}
    one = rating.bootstrap_ci(scores, ["a", "b"], 5.0, draws=30, seed=3, iters=20)
    assert one == rating.bootstrap_ci(scores, ["a", "b"], 5.0, draws=30, seed=3, iters=20)
    assert one["a"][0] <= one["a"][1]


# ---- runs ------------------------------------------------------------------------


def test_void_run_guard(cfg, tmp_path):
    write_run(tmp_path / "run_a1_r1", {}, silent=1)  # agent silent on 1 of 4: kept
    write_run(tmp_path / "run_a1_r2", {}, silent=2)  # 2 of 4: a broken run, dropped
    write_run(tmp_path / "run_a1_r3", {})
    (tmp_path / "run_a1_r4" / "calls").mkdir(parents=True)  # incomplete export: dropped
    assert usable_run(cfg, tmp_path / "run_a1_r1") and not usable_run(cfg, tmp_path / "run_a1_r2")
    model = cfg.models[0]
    assert [p.name for p in model_runs(cfg, model, tmp_path)] == ["run_a1_r1", "run_a1_r3"]


def test_models_without_enough_runs_are_left_out(cfg, tmp_path):
    for name in ("run_a1_r1", "run_a1_r2", "run_a2_r1"):
        write_run(tmp_path / name, {})
    assert [e.model.key for e in load_bench(cfg, tmp_path)] == ["alpha"]


def test_pass_all_needs_every_run(cfg, tmp_path):
    write_run(tmp_path / "run_a1_r1", {})
    write_run(tmp_path / "run_a1_r2", {"B02": BAD})
    (entry,) = load_bench(cfg, tmp_path)
    assert pass_all(cfg, entry.runs, "B01")
    assert not pass_all(cfg, entry.runs, "B02")
    assert not pass_all(cfg, [entry.runs[0], {}], "B01")  # missing from a run


def test_scenario_swap_takes_those_scenarios_from_the_other_agent(cfg, tmp_path):
    for name in ("run_a3_r1", "run_a3_r2"):
        write_run(tmp_path / name, {"C02": BAD})
    for name in ("run_a2_r1", "run_a2_r2"):
        write_run(tmp_path / name, {"B01": BAD})
    cfg.models[3] = replace(cfg.models[3], swaps=((2, ("C02",)),))
    ref = next(e for e in load_bench(cfg, tmp_path) if e.model.key == "ref")
    assert all(pass_all(cfg, ref.runs, code) for code in ("B01", "C02"))  # B01 stays its own, C02 comes from agent 2
    assert sorted(ref.runs[0]) == ["B01", "B02", "C01", "C02"]


def test_scenario_swap_from_two_agents_whose_runs_hold_only_those_scenarios(cfg, tmp_path):
    for name in ("run_a3_r1", "run_a3_r2"):
        write_run(tmp_path / name, {"B02": BAD, "C02": BAD})
    for r in ("r1", "r2"):  # partial runs: one scenario each, fewer calls than a full run
        write_call(tmp_path / f"run_a5_{r}", "B02", {101: True, 102: True, 201: None, 202: 0}, ["✅ done", "✅ also"])
        write_call(tmp_path / f"run_a6_{r}", "C02", {101: True, 102: True, 201: True, 202: 0}, ["✅ done", "✅ also"])
    cfg.models[3] = replace(cfg.models[3], swaps=((5, ("B02",)), (6, ("C02",))))
    ref = next(e for e in load_bench(cfg, tmp_path) if e.model.key == "ref")
    assert len(ref.runs) == 2 and all(sorted(run) == ["B01", "B02", "C01", "C02"] for run in ref.runs)
    assert all(pass_all(cfg, ref.runs, code) for code in ("B02", "C02"))  # both came from the partners
    write_call(tmp_path / "run_a6_r3", "B01", {101: True, 102: True, 201: None, 202: 0}, ["✅ done", "✅ also"])
    assert [p.name for p in swap_runs(cfg, 6, ("C02",), tmp_path)] == ["run_a6_r1", "run_a6_r2"]  # r3 lacks C02


def test_scenario_swap_config_takes_one_or_several_agents(tmp_path):
    raw = config_dict()
    raw["models"][3]["scenarioSwap"] = {"agentId": 2, "scenarios": ["C02"]}
    raw["models"][2]["scenarioSwap"] = [{"agentId": 5, "scenarios": ["B02"]}, {"agentId": 6, "scenarios": ["C02"]}]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw))
    cfg = load_config(path)
    assert cfg.models[3].swaps == ((2, ("C02",)),)
    assert cfg.models[2].swaps == ((5, ("B02",)), (6, ("C02",)))
    assert cfg.models[0].swaps == ()
    raw["models"][2]["scenarioSwap"] = [{"agentId": 5, "scenarios": ["C02"]}, {"agentId": 6, "scenarios": ["C02"]}]
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError):
        load_config(path)


# ---- platform-only rows ----------------------------------------------------------


def mark_rescored(call_dir, metric):
    """Mark a verdict the way the private override script does when it replaces it."""
    path = call_dir / "metrics.json"
    doc = json.loads(path.read_text())
    next(r for r in doc["results"] if r["id"] == metric)["rescored"] = "2026-11-25"
    path.write_text(json.dumps(doc))


def test_platform_only_row_ignores_the_local_scoring_files(tmp_path):
    raw = config_dict()
    raw["models"][0]["platformOnly"] = True
    (tmp_path / "c.json").write_text(json.dumps(raw))
    cfg = load_config(tmp_path / "c.json")
    assert cfg.models[0].platform_only and not cfg.models[1].platform_only
    for name in ("run_a1_r1", "run_a1_r2"):
        write_run(tmp_path / name, {})
    cfg.tasks = {}  # a task file without these scenarios: a row that reads it stops the export
    cfg.entities = EntityFile("1.1", dict.fromkeys(("B01", "B02", "C01", "C02"), {"kind": "digits", "true": "1234", "keys": "account", "cue": "account"}))
    (alpha,) = load_bench(cfg, tmp_path)
    assert all(c.verdicts["1.1"] is True for c in alpha.calls)  # the platform's saved verdicts
    cfg.models[0] = replace(cfg.models[0], platform_only=False)
    with pytest.raises(TaskFileError):
        load_bench(cfg, tmp_path)
    cfg.tasks = None
    assert all(c.verdicts["1.1"] is None for c in load_bench(cfg, tmp_path)[0].calls)  # the entity file decides: the detail never came up


def test_platform_only_row_refuses_verdicts_the_platform_did_not_save(cfg, tmp_path):
    cfg.raw["metrics"]["task"] = 903
    run, scores = tmp_path / "r", {**GOOD, 903: 5}
    path = run / "calls" / "B01" / "1" / "call.json"
    write_call(run, "B01", scores, ["✅ done"])
    call = load_call(cfg, path, platform_only=True)
    assert call.task_done and call.outcome_from == "metric"
    mark_rescored(path.parent, 102)
    with pytest.raises(PlatformOnlyError, match=r"override script replaced the verdicts of metrics \[102\]"):
        load_call(cfg, path, platform_only=True)
    assert load_call(cfg, path).verdicts["1.2"] is True  # the frozen board's rows keep their overrides
    write_call(run, "B01", {k: v for k, v in scores.items() if k != 202}, ["✅ done"])  # a metric left out of the rescore
    with pytest.raises(PlatformOnlyError, match=r"metrics \[202\] have no result"):
        load_call(cfg, path, platform_only=True)
    write_call(run, "B01", {**scores, 903: None}, ["✅ done"])
    with pytest.raises(PlatformOnlyError, match="task metric gave no verdict"):
        load_call(cfg, path, platform_only=True)


def test_platform_only_row_checks_only_the_calls_it_uses(cfg, tmp_path):
    for name in ("run_a1_r1", "run_a1_r2", "run_a2_r1", "run_a2_r2"):
        write_run(tmp_path / name, {})
    cfg.models[0] = replace(cfg.models[0], platform_only=True, swaps=((2, ("C02",)),))
    mark_rescored(tmp_path / "run_a2_r1" / "calls" / "B01" / "1", 101)  # a scenario alpha does not take from agent 2
    assert [e.model.key for e in load_bench(cfg, tmp_path)] == ["alpha", "beta"]
    mark_rescored(tmp_path / "run_a2_r1" / "calls" / "C02" / "1", 101)  # the scenario it takes
    with pytest.raises(PlatformOnlyError, match="run_a2_r1/calls/C02"):
        load_bench(cfg, tmp_path)


# ---- splits ----------------------------------------------------------------------


def test_suite_split(cfg, tmp_path):
    write_run(tmp_path / "run_a1_r1", {})
    write_run(tmp_path / "run_a1_r2", {})
    (entry,) = load_bench(cfg, tmp_path)
    assert [sorted(r) for r in suite_runs(entry.runs, "C")] == [["C01", "C02"]] * 2
    assert sorted(scenario_scores([entry], lambda c: c.startswith("B"))) == ["B01", "B02"]


def test_language_groups_follow_the_switch_skill(cfg, tmp_path):
    write_run(tmp_path / "run_a1_r1", {})
    write_run(tmp_path / "run_a1_r2", {})
    entries = load_bench(cfg, tmp_path)
    groups = {g["id"]: codes for g, codes in group_scenarios(cfg, entries)}
    assert groups == {"all": {"B01", "B02", "C01", "C02"}, "en": {"B01", "B02", "C01"}, "xx": {"C02"}}
    cfg.raw["languages"]["groups"][2]["scenarios"] = ["C01"]  # config disagrees with where the skill applies
    with pytest.raises(ConfigError):
        group_scenarios(cfg, entries)


def test_site_order():
    assert sorted(["1.10", "3.5b", "1.8", "3.5a", "3.6"], key=site_order) == ["1.8", "1.10", "3.5a", "3.5b", "3.6"]
