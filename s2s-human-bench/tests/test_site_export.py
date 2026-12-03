"""site-export end to end on synthetic runs: every file is written, shapes hold, output is deterministic."""

import json
from argparse import Namespace

import pytest

from conftest import BAD, config_dict, write_run
from s2s_human_bench.config import load_config
from s2s_human_bench.entities import EntityFileError
from s2s_human_bench.site_export import ExportError, run_site_export

PUBLIC_S2S = {
    "schemaVersion": 3,
    "build": {"agentCommit": "abc"},
    "models": [{"id": "alpha-site", "name": "Alpha", "logo": "alpha.svg"}],
    "results": [{"model": "alpha-site", "suite": "all", "costPublished": True, "costPerMinuteUsd": 0.1, "costNote": "list price"}],
}


def make_inputs(tmp_path):
    runs = tmp_path / "runs"
    for agent, quality in ((1, {}), (2, {"B01": BAD, "C02": BAD}), (3, {"B02": BAD, "C01": BAD, "C02": BAD})):
        for r in (1, 2):
            write_run(runs / f"run_a{agent}_r{r}", quality)
    (tmp_path / "public.json").write_text(json.dumps(PUBLIC_S2S))
    (tmp_path / "titles.json").write_text(json.dumps({"calls": [{"id": "B01", "title": "Synthetic title"}]}))
    (runs / "scenario_clips.json").write_text(json.dumps({"B01": ["x", "y"], "C01": ["z"]}))
    return runs


def export(tmp_path, cfg, out, reviewed=None, clips=None, tasks=None, entities=None, exclude_unhealthy=False):
    args = Namespace(
        config=tmp_path / "config.json",
        runs=tmp_path / "runs",
        public_s2s=tmp_path / "public.json",
        titles=tmp_path / "titles.json",
        out=out,
        clips=None,
        name=["languages=lang.json"],
        date="2026-01-01",
        exclude_unhealthy=exclude_unhealthy,
        clip_picks=None,
        reviewed_examples=reviewed,
        reviewed_clips=clips,
        tasks=tasks,
        entities=entities,
        agent_logs=None,
    )
    assert run_site_export(args) == 0
    return {p.name: json.loads(p.read_text()) for p in out.iterdir()}


def test_site_export(cfg, tmp_path):
    make_inputs(tmp_path)
    docs = export(tmp_path, cfg, tmp_path / "out1")
    assert sorted(docs) == ["benchmark.json", "examples.json", "insights.json", "lang.json", "reports.json", "skills.json"]
    assert export(tmp_path, cfg, tmp_path / "out2") == docs  # deterministic

    bench = docs["benchmark.json"]
    assert [s["id"] for s in bench["suites"]] == ["bank", "clinic"] and bench["repeats"] == 2 and bench["calls"] == 24
    alpha = next(m for m in bench["models"] if m["id"] == "alpha-site")
    assert alpha["logo"] == "alpha.svg" and alpha["voice"] == "-"  # public metadata kept, defaults filled
    overall = {r["model"]: r for r in bench["results"] if r["suite"] == "all"}
    assert overall["alpha-site"]["costPerMinuteUsd"] == 0.1 and overall["beta-site"]["costPublished"] is False
    assert overall["alpha-site"]["passAll"]["overall"] == 4 and overall["beta-site"]["passAll"]["overall"] == 2
    assert overall["alpha-site"]["elo"] > overall["beta-site"]["elo"]
    assert "elo" in overall["ref-site"]  # the reference is rated, on the same scale

    skills = docs["skills.json"]
    elo = {r["model"]: r for r in skills["elo"]}
    assert elo["ref-site"]["lo"] is None and elo["alpha-site"]["lo"] is not None
    assert skills["callSummary"]["humanClips"] == 3 and skills["limits"] == ["4 scenarios."]

    lang = docs["lang.json"]["groups"]
    assert [g["id"] for g in lang] == ["all", "en", "xx"] and [g["calls"] for g in lang] == [4, 3, 1]
    assert lang[0]["models"]["alpha-site"]["elo"] == elo["alpha-site"]["elo"]
    assert lang[2]["models"]["beta-site"]["passAll"] == 0.0

    assert docs["reports.json"]["reports"]["alpha-site"] == {k: "https://example.test/run_a1_r1" for k in ("all", "bank", "clinic")}
    ins = docs["insights.json"]
    assert [c["key"] for c in ins["categories"]] == ["hear", "switch"] and ins["models"]["beta-site"]["byCategory"]["switch"]["scenarios"] == 1
    rate = {(r["model"], r["metric"]): r["rate"] for r in skills["results"]}
    assert ins["models"]["beta-site"]["byCategory"]["switch"]["score"] == round(100 * rate["beta-site", "2.1"], 1)  # mean of its one skill
    ex = docs["examples.json"]
    assert ex["examples"] == {}  # nothing is published until a person has reviewed it


def test_a_model_can_take_its_price_from_a_differently_named_board_row(tmp_path):
    raw = config_dict()
    raw["models"][1]["priceSiteId"] = "alpha-site"
    (tmp_path / "config.json").write_text(json.dumps(raw))
    make_inputs(tmp_path)
    docs = export(tmp_path, load_config(tmp_path / "config.json"), tmp_path / "out")
    beta = next(r for r in docs["benchmark.json"]["results"] if r["model"] == "beta-site" and r["suite"] == "all")
    assert beta["costPublished"] and beta["costPerMinuteUsd"] == 0.1 and beta["costNote"] == "list price"

def test_reviewed_examples(cfg, tmp_path):
    make_inputs(tmp_path)
    reviewed = tmp_path / "reviewed.json"
    reviewed.write_text(json.dumps({"alpha-site": ["1"]}))
    ex = export(tmp_path, cfg, tmp_path / "out", reviewed)["examples.json"]["examples"]
    assert list(ex) == ["alpha-site"] and len(ex["alpha-site"]) == 1
    assert ex["alpha-site"][0]["url"].startswith("https://example.test/run_a1_")


def test_reviewed_example_hides_skills(cfg, tmp_path):
    make_inputs(tmp_path)
    reviewed = tmp_path / "reviewed.json"
    reviewed.write_text(json.dumps({"alpha-site": ["1"]}))
    card = export(tmp_path, cfg, tmp_path / "out", reviewed)["examples.json"]["examples"]["alpha-site"][0]
    name = (card["handled"] + card["struggled"])[0]
    reviewed.write_text(json.dumps({"alpha-site": [{"call": "1", "hide": [name]}]}))
    card = export(tmp_path, cfg, tmp_path / "out2", reviewed)["examples.json"]["examples"]["alpha-site"][0]
    assert name not in card["handled"] + card["struggled"]
    reviewed.write_text(json.dumps({"alpha-site": [{"call": "1", "url": "https://share.test/r?call_id=1"}]}))
    card = export(tmp_path, cfg, tmp_path / "out4", reviewed)["examples.json"]["examples"]["alpha-site"][0]
    assert card["url"] == "https://share.test/r?call_id=1"
    reviewed.write_text(json.dumps({"alpha-site": [{"call": "1", "hide": ["No Such Skill"]}]}))
    with pytest.raises(ValueError, match="no verdict for"):
        export(tmp_path, cfg, tmp_path / "out3", reviewed)


def test_reviewed_clips(cfg, tmp_path):
    make_inputs(tmp_path)
    sid = cfg.skills[0].id
    side = dict(model="alpha-site", scenario="B01", finding="f", tag="t", audio="/a.mp3", start_s=1.0, end_s=9.0, turns=[])
    clips = tmp_path / "clips.json"
    clips.write_text(json.dumps({sid: {"setup": "s", "should": "w", "pass": side, "fail": side}}))
    moments = export(tmp_path, cfg, tmp_path / "out", clips=clips)["examples.json"]["moments"]
    assert list(moments) == [sid] and moments[sid]["pass"]["audio"] == "/a.mp3"
    assert moments[sid]["pass"]["domain"] == next(s["domain"] for s in cfg["suites"] if "B01".startswith(s["prefix"]))
    clips.write_text(json.dumps({sid: {"pass": dict(side, model="nobody"), "fail": side}}))
    with pytest.raises(ValueError, match="unknown model"):
        export(tmp_path, cfg, tmp_path / "out2", clips=clips)


def test_task_file_decides_the_task_outcome(cfg, tmp_path):
    runs = make_inputs(tmp_path)
    for path in runs.glob("run_a1_*/calls/*/*/transcript.json"):  # Alpha makes the call; the others never do
        turns = json.loads(path.read_text())
        turns.append({"role": "Function Call", "start_time": 3.5, "data": {"name": "send_payment", "arguments": json.dumps({"account": "A-1001"})}})
        path.write_text(json.dumps(turns))
    task = {"requirements": [{"any_of": [{"tool": "send_payment", "accepted": [{"account": "A-1001"}]}]}]}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": dict.fromkeys(("B01", "B02", "C01", "C02"), task)}))

    with_tasks = export(tmp_path, cfg, tmp_path / "with", tasks=tmp_path / "tasks.json")["benchmark.json"]["results"]
    overall = {r["model"]: r for r in with_tasks if r["suite"] == "all"}
    assert overall["alpha-site"]["taskPass"] == 8 and overall["beta-site"]["taskPass"] == 0 and overall["ref-site"]["taskPass"] == 0
    without = {r["model"]: r for r in export(tmp_path, cfg, tmp_path / "without")["benchmark.json"]["results"] if r["suite"] == "all"}
    assert without["beta-site"]["taskPass"] > 0  # by expected-outcome lines, Beta completes some calls


def test_export_warns_when_calls_lack_the_task_metric(cfg, tmp_path, capsys):
    runs = make_inputs(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["metrics"]["task"] = 950
    (tmp_path / "config.json").write_text(json.dumps(config))
    for path in runs.glob("run_a1_*/calls/*/*/metrics.json"):  # only Alpha's runs were rescored with the task metric
        doc = json.loads(path.read_text())
        doc["results"].append({"id": 950, "name": "Task", "score": True, "explanation": "Main task done."})
        path.write_text(json.dumps(doc))

    export(tmp_path, cfg, tmp_path / "out")
    err = capsys.readouterr().err
    assert "warning: 16 of 24 calls have no verdict from the task metric (950)" in err and "Models: Beta, Reference." in err

    for path in runs.glob("run_a[23]_*/calls/*/*/metrics.json"):  # once every run carries it, the warning goes
        doc = json.loads(path.read_text())
        doc["results"].append({"id": 950, "name": "Task", "score": False, "explanation": "Main task not done."})
        path.write_text(json.dumps(doc))
    export(tmp_path, cfg, tmp_path / "all")
    assert "warning" not in capsys.readouterr().err


def test_entity_file_must_name_a_config_skill(tmp_path, cfg):
    make_inputs(tmp_path)
    (tmp_path / "entities.json").write_text(json.dumps({"skill": "9.9", "entities": {"B01": {"kind": "digits", "true": "7731", "keys": "last4"}}}))
    with pytest.raises(EntityFileError):
        export(tmp_path, cfg, tmp_path / "out", entities=tmp_path / "entities.json")


def test_site_export_with_a_platform_only_row(tmp_path, capsys):
    make_inputs(tmp_path)
    raw = config_dict()
    raw["models"][0]["platformOnly"] = True
    (tmp_path / "config.json").write_text(json.dumps(raw))
    task = {"requirements": [{"any_of": [{"tool": "send_payment", "accepted": [{"account": "A-1001"}]}]}]}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": dict.fromkeys(("B01", "B02", "C01", "C02"), task)}))
    export(tmp_path, None, tmp_path / "out", tasks=tmp_path / "tasks.json")
    out, err = capsys.readouterr()
    assert "platform-only rows: alpha\n" in err
    assert "main task done on 0 of 16 calls" in out and "; platform-only rows not counted)" in out  # Beta and Reference only
    with pytest.raises(ExportError, match="platform-only rows re-run them instead: alpha"):
        export(tmp_path, None, tmp_path / "out2", exclude_unhealthy=True)
