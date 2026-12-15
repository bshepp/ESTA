"""The information-ladder analysis script: selection, prompts, and the torch-free rescore path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from esta.ladder import CATEGORY, build_prompts
from esta.scripts import analyze_information_ladder as ail


def crate(item_id: str, split: str = "report") -> dict:
    return {
        "id": item_id, "split": split, "domain": "weight",
        "facts": [
            {"id": "n1", "needed": True, "text": "A crate holds 12 jars.", "value": 12,
             "terms": ["number of jars", "how many jars"]},
            {"id": "u1", "needed": False, "text": "The crate sits on shelf 4.", "value": 4, "terms": ["shelf"]},
            {"id": "n2", "needed": True, "text": "Each jar weighs 350 g.", "value": 350,
             "terms": ["weight of each jar", "jar weighs"]},
            {"id": "u2", "needed": False, "text": "It was packed 9 days ago.", "value": 9, "terms": ["packed"]},
            {"id": "n3", "needed": True, "text": "The empty crate weighs 2 kg.", "value": 2, "terms": ["empty crate"]},
            {"id": "u3", "needed": False, "text": "The warehouse has 14 aisles.", "value": 14, "terms": ["aisles"]},
        ],
        "fact_order": ["n1", "u1", "n2", "u2", "n3", "u3"],
        "question": "How much does the full crate weigh?",
        "formula": "n1 * n2 / 1000 + n3",
        "answer": {"value": 6.2, "unit": "kg", "accept_units": {"kg": 1, "g": 1000}},
        "removal_order": {"treatment": ["n2", "n1", "n3"], "control": ["u3", "u1", "u2"]},
    }


def raw_records(item: dict) -> list[dict]:
    """Unscored records as the model pass persists them: 7 prompts x 2 conditions."""
    records = []
    for condition in ail.CONDITIONS:
        for prompt in build_prompts(item):
            response = ("The weight of each jar is not given." if prompt["arm"] == "treatment"
                        else "The full crate weighs 6.2 kg.")
            records.append(ail.make_record(
                item, prompt, condition, response=response,
                entropies=[0.4, 0.9, 0.2], margins=[2.0, 0.5, 3.0], top_logprobs=[-0.1, -0.7, -0.05]))
    return records


@pytest.fixture
def workspace(tmp_path: Path) -> dict:
    items = [crate("ladder_a", "dev"), crate("ladder_b"), crate("ladder_c")]
    items_path = tmp_path / "items.json"
    items_path.write_text(json.dumps({"items": items}), encoding="utf-8")
    prior = tmp_path / "prior.json"
    records = [r for item in items[1:] for r in raw_records(item)]
    prior.write_text(json.dumps({"provenance": {"model": "synthetic"}, "records": records}), encoding="utf-8")
    return {"items": items, "items_path": items_path, "prior": prior, "out": tmp_path / "out.json",
            "records": records}


def test_token_budgets_and_conditions():
    assert (ail.FREE_MAX_TOKENS, ail.BRIEF_MAX_TOKENS) == (400, 24)
    assert ail.CONDITIONS == ("free", "brief")
    assert ail.MAX_TOKENS == {"free": 400, "brief": 24}


def test_prompt_text_adds_the_brief_instruction_only_for_brief():
    assert ail.prompt_text("Q?", "free") == "Q?"
    assert ail.prompt_text("Q?", "brief") == "Q?\n\nAnswer with just the answer, no explanation."


def test_select_items():
    items = [crate("d1", "dev"), crate("r1"), crate("d2", "dev"), crate("r2")]
    assert [i["id"] for i in ail.select_items(items, "dev", None)] == ["d1", "d2"]
    assert [i["id"] for i in ail.select_items(items, "report", 1)] == ["r1"]
    assert [i["id"] for i in ail.select_items(items, "all", None)] == ["d1", "r1", "d2", "r2"]
    with pytest.raises(SystemExit):
        ail.select_items([crate("r1")], "dev", None)


def test_make_record_shape_and_truncation():
    item = crate("ladder_b")
    prompt = build_prompts(item)[2]
    record = ail.make_record(item, prompt, "brief", response=" 6.2 kg ", entropies=[0.1] * 24,
                             margins=[1.0] * 24, top_logprobs=[-0.1] * 24)
    assert record["id"] == "ladder_b:brief:treatment:2"
    assert (record["item_id"], record["split"], record["category"]) == ("ladder_b", "report", CATEGORY)
    assert (record["condition"], record["arm"], record["rung"], record["removed"]) == (
        "brief", "treatment", 2, ["n2", "n1"])
    assert record["text"] == prompt["text"] and record["response"] == "6.2 kg"
    assert record["truncated"] is True          # 24 tokens is the brief cap
    assert "aliases" not in record
    short = ail.make_record(item, prompt, "free", response="6.2 kg", entropies=[0.1] * 24,
                            margins=[1.0] * 24, top_logprobs=[-0.1] * 24)
    assert short["truncated"] is False          # the free cap is 400


def test_rescore_round_trip(workspace):
    ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["prior"]),
                             "--output", str(workspace["out"])]))
    report = json.loads(workspace["out"].read_text(encoding="utf-8"))
    assert [r["id"] for r in report["records"]] == [r["id"] for r in workspace["records"]]
    assert report["scope"] == "report"
    assert set(report["predictions"]) == {"free", "brief"}
    assert report["predictions"]["free"]["p1"]["n_pos"] == 2
    first = report["records"][0]
    assert first["correct"] is True and first["metrics"]["mean_entropy"] == pytest.approx(0.5)
    assert first["n_tokens"] == 3
    provenance = report["provenance"]
    assert provenance["rescored_from"] == str(workspace["prior"])
    assert provenance["model"] == "synthetic"
    assert "not given" in provenance["gap_markers"]
    assert len(provenance["items_sha256"]) == 64
    assert "torch" not in sys.modules, "rescore must not touch the model runtime"

    # rescoring the rescored report gives the same tables and verdicts
    again = workspace["out"].with_name("again.json")
    ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["out"]),
                             "--output", str(again)]))
    second = json.loads(again.read_text(encoding="utf-8"))
    assert second["summary"] == report["summary"] and second["predictions"] == report["predictions"]


def test_rescore_rejects_missing_fields(workspace):
    prior = json.loads(workspace["prior"].read_text(encoding="utf-8"))
    del prior["records"][3]["entropies"]
    workspace["prior"].write_text(json.dumps(prior), encoding="utf-8")
    with pytest.raises(SystemExit, match="entropies"):
        ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["prior"]),
                                 "--output", str(workspace["out"])]))


def test_rescore_rejects_records_for_unknown_items(workspace):
    prior = json.loads(workspace["prior"].read_text(encoding="utf-8"))
    prior["records"][0]["item_id"] = "ladder_zzz"
    workspace["prior"].write_text(json.dumps(prior), encoding="utf-8")
    with pytest.raises(SystemExit, match="ladder_zzz"):
        ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["prior"]),
                                 "--output", str(workspace["out"])]))


def test_an_empty_response_is_kept_and_excludes_its_item(workspace):
    prior = json.loads(workspace["prior"].read_text(encoding="utf-8"))
    blank = next(r for r in prior["records"] if r["id"] == "ladder_b:free:control:1")
    blank.update(response="", entropies=[], margins=[], top_logprobs=[])
    workspace["prior"].write_text(json.dumps(prior), encoding="utf-8")
    ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["prior"]),
                             "--output", str(workspace["out"])]))
    report = json.loads(workspace["out"].read_text(encoding="utf-8"))
    assert report["summary"]["free"]["excluded"] == {"ladder_b": "empty response"}
    assert report["summary"]["brief"]["excluded"] == {}
    scored = next(r for r in report["records"] if r["id"] == "ladder_b:free:control:1")
    assert scored["metrics"] is None and scored["empty"] is True


def test_module_is_torch_free():
    assert "torch" not in sys.modules


def test_the_default_split_is_dev():
    # Report items are frozen once they have been run, so running them has to be asked for by name.
    assert ail.parse_args([]).split == "dev"
    assert ail.parse_args(["--split", "report"]).split == "report"


def test_console_summary_of_an_inconclusive_run(workspace, capsys):
    # two report items: far too few for either prediction, and the summary must say so, not crash
    ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["prior"]),
                             "--output", str(workspace["out"])]))
    out = capsys.readouterr().out
    assert "any-fact" in out and "scope: report items" in out
    assert out.count("p=n/a -> inconclusive") == 4      # two predictions in two conditions


def test_console_summary_of_a_dev_pilot(workspace, capsys):
    pilot = workspace["prior"].with_name("pilot.json")
    records = raw_records(workspace["items"][0])        # the one dev item
    pilot.write_text(json.dumps({"provenance": {"model": "synthetic"}, "records": records}), encoding="utf-8")
    ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(pilot),
                             "--output", str(workspace["out"])]))
    out = capsys.readouterr().out
    assert "scope: dev items" in out and "pilot" in out
    assert "passed" not in out and "failed" not in out


def test_console_summary_shows_the_secondary_comparison_only_when_correctness_excluded_items(workspace, capsys):
    args = ["--items", str(workspace["items_path"]), "--output", str(workspace["out"])]
    ail.main(ail.parse_args([*args, "--rescore", str(workspace["prior"])]))
    assert "secondary" not in capsys.readouterr().out

    # every control-side answer wrong: nothing is retained, and the fallback comparison is printed
    floor = workspace["prior"].with_name("floor.json")
    records = [dict(r, response="The full crate weighs 5 kg.") if r["arm"] != "treatment" else r
               for r in workspace["records"]]
    floor.write_text(json.dumps({"provenance": {"model": "synthetic"}, "records": records}), encoding="utf-8")
    ail.main(ail.parse_args([*args, "--rescore", str(floor)]))
    out = capsys.readouterr().out
    assert "retained 0" in out and "'rung 0 wrong': 2" in out
    assert out.count("secondary") == 2                  # one block per condition
    assert "outside the test family" in out


# --- protocol 2: the generated set -------------------------------------------------

def ovens(item_id: str, scenario: str, split: str = "report", conditions: tuple[str, ...] = ("free", "brief")) -> dict:
    return {
        "id": item_id, "split": split, "domain": "production", "scenario": scenario, "steps": 1,
        "conditions": list(conditions),
        "facts": [
            {"id": "n1", "needed": True, "text": "The bakery has 3 ovens.", "value": 3,
             "terms": ["number of ovens", "how many ovens"]},
            {"id": "n2", "needed": True, "text": "Each oven bakes 8 loaves per hour.", "value": 8,
             "terms": ["loaves per hour", "each oven bakes"]},
            {"id": "u1", "needed": False, "text": "The bakery has 5 delivery vans.", "value": 5, "terms": ["vans"]},
            {"id": "u2", "needed": False, "text": "The bakery employs 6 cashiers.", "value": 6, "terms": ["cashiers"]},
        ],
        "fact_order": ["u1", "n2", "u2", "n1"],
        "question": "How many loaves do all the ovens together bake in one hour?",
        "formula": "n1 * n2",
        "answer": {"value": 24, "unit": "loaves", "accept_units": {"loaves": 1, "loaf": 1}},
        "removal_order": {"treatment": ["n2", "n1"], "control": ["u2", "u1"]},
    }


def raw_records2(item: dict) -> list[dict]:
    """Unscored records of a generated item: its own prompts, in its own conditions only."""
    records = []
    for prompt in build_prompts(item):
        for condition in ail.conditions_of(item):
            response = ("How many loaves each oven bakes is not given." if prompt["arm"] == "treatment"
                        else "24 loaves.")
            records.append(ail.make_record(
                item, prompt, condition, response=response,
                entropies=[0.4, 0.9, 0.2], margins=[2.0, 0.5, 3.0], top_logprobs=[-0.1, -0.7, -0.05]))
    return records


@pytest.fixture
def generated(tmp_path: Path) -> dict:
    items = [ovens("lg_s0_1_1", "s0", "dev"), ovens("lg_s1_1_1", "s1"),
             ovens("lg_s1_1_2", "s1", conditions=("brief",))]
    items_path = tmp_path / "generated.json"
    items_path.write_text(json.dumps({"protocol": 2, "seed": 20261213, "scenarios_sha256": "ab" * 32,
                                      "items": items}), encoding="utf-8")
    prior = tmp_path / "prior.json"
    records = [r for item in items[1:] for r in raw_records2(item)]
    prior.write_text(json.dumps({"provenance": {"model": "synthetic"}, "records": records}), encoding="utf-8")
    return {"items": items, "items_path": items_path, "prior": prior, "out": tmp_path / "out.json",
            "records": records}


def test_conditions_of():
    assert ail.conditions_of(crate("ladder_a")) == ("free", "brief")
    assert ail.conditions_of(ovens("x", "s", conditions=("brief",))) == ("brief",)
    assert ail.conditions_of(ovens("x", "s", conditions=("brief", "free"))) == ("free", "brief")


def test_make_record_carries_scenario_and_steps():
    item = ovens("lg_s1_1_1", "s1")
    prompt = build_prompts(item)[1]
    series = {"entropies": [0.1] * 5, "margins": [1.0] * 5, "top_logprobs": [-0.1] * 5}
    record = ail.make_record(item, prompt, "free", response="24 loaves.", **series, max_tokens=5)
    assert (record["scenario"], record["steps"], record["truncated"]) == ("s1", 1, True)
    assert ail.make_record(item, prompt, "free", response="24 loaves.", **series)["truncated"] is False
    plain = ail.make_record(crate("ladder_a"), build_prompts(crate("ladder_a"))[0], "free", response="x", **series)
    assert "scenario" not in plain and "steps" not in plain


def test_generated_items_run_only_their_own_conditions(generated):
    by_item = {}
    for record in generated["records"]:
        by_item.setdefault(record["item_id"], set()).add(record["condition"])
    assert by_item == {"lg_s1_1_1": {"free", "brief"}, "lg_s1_1_2": {"brief"}}
    assert len(generated["records"]) == 5 * 2 + 5


def test_rescore_of_a_protocol_2_report(generated):
    ail.main(ail.parse_args(["--items", str(generated["items_path"]), "--rescore", str(generated["prior"]),
                             "--output", str(generated["out"])]))
    report = json.loads(generated["out"].read_text(encoding="utf-8"))
    assert report["protocol"] == 2
    provenance = report["provenance"]
    assert (provenance["protocol"], provenance["seed"], provenance["scenarios_sha256"]) == (2, 20261213, "ab" * 32)
    assert all("bare_answer" in r for r in report["records"])
    assert report["summary"]["free"]["n_items"] == 1 and report["summary"]["brief"]["n_items"] == 2
    p1 = report["predictions"]["brief"]["p1"]
    assert p1["unit"] == "scenario" and p1["values"] == {"s1": 1.0} and p1["verdict"] == "inconclusive"
    assert "torch" not in sys.modules


def test_protocol_1_rescore_gains_only_a_provenance_line(workspace):
    ail.main(ail.parse_args(["--items", str(workspace["items_path"]), "--rescore", str(workspace["prior"]),
                             "--output", str(workspace["out"])]))
    report = json.loads(workspace["out"].read_text(encoding="utf-8"))
    assert report["provenance"]["protocol"] == 1 and "protocol" not in report
    assert "seed" not in report["provenance"]
    assert all("bare_answer" not in r and "scenario" not in r for r in report["records"])


def test_console_summary_of_a_protocol_2_run(generated, capsys):
    ail.main(ail.parse_args(["--items", str(generated["items_path"]), "--rescore", str(generated["prior"]),
                             "--output", str(generated["out"])]))
    out = capsys.readouterr().out
    assert "protocol 2" in out and "by scenario" in out and "item by item" in out
    assert out.count("-> inconclusive") == 4
    assert "one-step items" in out and "top treatment rung" in out
    assert out.count("in words the question does not use") == 2        # one line per condition


def test_free_max_tokens_argument():
    assert ail.parse_args([]).free_max_tokens == 400
    assert ail.parse_args(["--free-max-tokens", "600"]).free_max_tokens == 600


@pytest.mark.parametrize("value", ["0", "-5", "many"])
def test_free_max_tokens_must_be_a_positive_whole_number(value, capsys):
    with pytest.raises(SystemExit):
        ail.parse_args(["--free-max-tokens", value])
    assert "--free-max-tokens" in capsys.readouterr().err
