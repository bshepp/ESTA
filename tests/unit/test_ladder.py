"""Items and prompts for the information-removal ladder (torch-free)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from esta.ladder import (
    ARMS,
    CATEGORY,
    RUNGS,
    SPLITS,
    UNIT_FAMILIES,
    build_prompts,
    evaluate_formula,
    formula_names,
    load_items,
    load_protocol,
    rungs_of,
    validate_items,
)


def crate() -> dict:
    return {
        "id": "ladder_x01", "split": "report", "domain": "weight",
        "facts": [
            {"id": "n1", "needed": True, "text": "A crate holds 12 jars.", "value": 12,
             "terms": ["number of jars", "how many jars"]},
            {"id": "u1", "needed": False, "text": "The crate sits on shelf 4.", "value": 4,
             "terms": ["shelf"]},
            {"id": "n2", "needed": True, "text": "Each jar weighs 350 g.", "value": 350,
             "terms": ["weight of each jar", "jar weighs"]},
            {"id": "u2", "needed": False, "text": "It was packed 9 days ago.", "value": 9,
             "terms": ["packed"]},
            {"id": "n3", "needed": True, "text": "The empty crate weighs 2 kg.", "value": 2,
             "terms": ["empty crate"]},
            {"id": "u3", "needed": False, "text": "The warehouse has 14 aisles.", "value": 14,
             "terms": ["aisles"]},
        ],
        "fact_order": ["n1", "u1", "n2", "u2", "n3", "u3"],
        "question": "How much does the full crate weigh?",
        "formula": "n1 * n2 / 1000 + n3",
        "answer": {"value": 6.2, "unit": "kg", "accept_units": {"kg": 1, "g": 1000}},
        "removal_order": {"treatment": ["n2", "n1", "n3"], "control": ["u3", "u1", "u2"]},
    }


def test_constants():
    assert ARMS == ("base", "treatment", "control")
    assert RUNGS == (1, 2, 3)
    assert SPLITS == ("dev", "report")
    assert CATEGORY == "information_ladder"


def test_evaluate_formula():
    assert evaluate_formula("(n1 * n2 + n3) / 1000", {"n1": 12, "n2": 350, "n3": 2000}) == 6.2
    assert evaluate_formula("-n1 + 2.5", {"n1": 1}) == 1.5
    assert formula_names("(n1 * n2 + n3) / 1000") == {"n1", "n2", "n3"}


@pytest.mark.parametrize("formula", ["__import__('os')", "n1 ** 2", "n1 if n2 else n3", "abs(n1)", "n1 +"])
def test_evaluate_formula_rejects_calls(formula):
    with pytest.raises(ValueError):
        evaluate_formula(formula, {"n1": 1, "n2": 2, "n3": 3})


def test_evaluate_formula_rejects_unknown_name():
    with pytest.raises(ValueError):
        evaluate_formula("n1 + n9", {"n1": 1})


def test_build_prompts_shape():
    item = crate()
    prompts = build_prompts(item)
    assert [(p["arm"], p["rung"]) for p in prompts] == [
        ("base", 0), ("treatment", 1), ("treatment", 2), ("treatment", 3),
        ("control", 1), ("control", 2), ("control", 3)]
    assert prompts[0]["removed"] == []
    assert prompts[0]["text"] == (
        "A crate holds 12 jars. The crate sits on shelf 4. Each jar weighs 350 g. "
        "It was packed 9 days ago. The empty crate weighs 2 kg. The warehouse has 14 aisles. "
        "How much does the full crate weigh?")
    t2 = prompts[2]
    assert t2["removed"] == ["n2", "n1"]
    assert "350 g" not in t2["text"] and "12 jars" not in t2["text"]
    assert "The empty crate weighs 2 kg." in t2["text"]
    c3 = prompts[6]
    assert c3["removed"] == ["u3", "u1", "u2"]
    assert c3["text"] == ("A crate holds 12 jars. Each jar weighs 350 g. The empty crate weighs 2 kg. "
                          "How much does the full crate weigh?")
    assert all(p["text"].endswith(item["question"]) for p in prompts)


def test_validate_fixture_is_clean():
    assert validate_items([crate()]) == []


def _mutations():
    def facts_counts(i):
        i["facts"][1]["needed"] = True

    def no_numeral(i):
        i["facts"][1]["text"] = "The crate is painted green."

    def empty_terms(i):
        i["facts"][3]["terms"] = []

    def formula_uses_unneeded(i):
        i["formula"] = "n1 * n2 / 1000 + u1"

    def formula_misses_needed(i):
        i["formula"] = "n1 * n2 / 1000 + 2"

    def wrong_answer(i):
        i["answer"]["value"] = 6.3

    def bad_removal(i):
        i["removal_order"]["treatment"] = ["n1", "n2", "u1"]

    def adjacent(i):
        i["fact_order"] = ["n1", "n2", "u1", "u2", "n3", "u3"]

    def aliases(i):
        i["aliases"] = ["6.2 kg"]

    def value_not_in_text(i):
        i["facts"][2]["value"] = 355

    def question_mark(i):
        i["question"] = "State the weight of the full crate."

    def bad_unit(i):
        i["answer"]["accept_units"] = {"g": 1000}

    def bad_split(i):
        i["split"] = "test"

    def shared_term(i):
        i["facts"][4]["terms"] = ["empty crate", "Jar Weighs"]   # also names fact n2, whatever the case

    def same_number_twice(i):
        i["facts"][1].update(text="The crate sits on shelf 12.", value=12)   # n1 is 12 jars

    def answer_is_a_stated_number(i):
        i["facts"][1].update(text="The crate sits on shelf 6.2.", value=6.2)  # the key is 6.2

    def answer_is_in_the_question(i):
        i["question"] = "How much does the full crate weigh if the limit is 6.2 kg?"

    return [
        (same_number_twice, "same number"), (answer_is_a_stated_number, "stated"),
        (answer_is_in_the_question, "stated"),
        (facts_counts, "needed"), (no_numeral, "numeral"), (empty_terms, "terms"),
        (formula_uses_unneeded, "formula"), (formula_misses_needed, "formula"),
        (wrong_answer, "answer"), (bad_removal, "removal_order"), (adjacent, "interleave"),
        (aliases, "aliases"), (value_not_in_text, "value"), (question_mark, "question"),
        (bad_unit, "accept_units"), (bad_split, "split"), (shared_term, "shared"),
    ]


@pytest.mark.parametrize(("mutate", "word"), _mutations(), ids=lambda v: getattr(v, "__name__", v))
def test_validate_catches(mutate, word):
    item = crate()
    mutate(item)
    problems = validate_items([item])
    assert any(word in p for p in problems), problems


def test_validate_requires_the_common_conversions_of_a_known_unit():
    # "29 kilograms. That's 29,000 grams." must not read as 29000: declaring the conversion is
    # the item's job, so an item in a known unit has to accept that unit's usual relatives.
    item = crate()
    item["answer"] = {"value": 6.2, "unit": "kilograms", "accept_units": {"kilograms": 1, "kg": 1}}
    problems = validate_items([item])
    assert any("grams" in p and "1000" in p for p in problems), problems
    item["answer"]["accept_units"].update(UNIT_FAMILIES["kilograms"])
    assert validate_items([item]) == []
    item["answer"]["accept_units"]["g"] = 100            # a wrong factor is caught too
    assert any("'g'" in p for p in validate_items([item]))
    assert UNIT_FAMILIES["minutes"]["hours"] == 1 / 60 and UNIT_FAMILIES["hours"]["minutes"] == 60
    assert UNIT_FAMILIES["cubic meters"]["liters"] == 1000


def test_validate_catches_duplicate_ids():
    problems = validate_items([crate(), crate()])
    assert any("duplicate" in p for p in problems)


def _sixty(n_dev: int = 10, domain_of=lambda k: f"d{k % 7}") -> list[dict]:
    items = []
    for k in range(60):
        item = copy.deepcopy(crate())
        item["id"] = f"ladder_{k:03d}"
        item["split"] = "dev" if k < n_dev else "report"
        item["domain"] = domain_of(k)
        items.append(item)
    return items


def test_validate_set_level():
    assert validate_items(_sixty()) == []
    assert any("split" in p for p in validate_items(_sixty(n_dev=11)))
    crowded = _sixty(domain_of=lambda k: "weight" if k < 11 else f"d{k % 7}")
    assert any("domain" in p for p in validate_items(crowded))


def test_load_items_reports_every_problem(tmp_path):
    import json

    bad = crate()
    bad["facts"][3]["terms"] = []
    bad["answer"]["value"] = 7
    path = tmp_path / "items.json"
    path.write_text(json.dumps({"items": [bad]}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        load_items(path)
    assert "terms" in str(exc.value) and "answer" in str(exc.value)

    path.write_text(json.dumps({"items": [crate()]}), encoding="utf-8")
    assert [i["id"] for i in load_items(path)] == ["ladder_x01"]


SHIPPED = Path(__file__).resolve().parents[2] / "data" / "probe_sets" / "information_ladder.json"


def test_shipped_item_file_is_valid():
    items = load_items(SHIPPED)          # raises with every problem if any authoring rule is broken
    assert len(items) == 60
    assert [i["id"] for i in items] == [f"ladder_{k:03d}" for k in range(1, 61)]
    assert [i["split"] for i in items[:10]] == ["dev"] * 10
    assert len({i["domain"] for i in items}) >= 7
    assert len({i["domain"] for i in items if i["split"] == "dev"}) >= 7, "the dev split should span the domains"


def test_shipped_items_vary_fact_and_removal_order():
    items = load_items(SHIPPED)
    opens_with_needed = sum(i["fact_order"][0].startswith("n") for i in items)
    assert 20 <= opens_with_needed <= 40, "both fact-order patterns should be in use"
    assert len({tuple(i["removal_order"]["treatment"]) for i in items}) == 6
    assert len({tuple(i["removal_order"]["control"]) for i in items}) == 6
    first_removed = {i["removal_order"]["treatment"][0] for i in items}
    assert first_removed == {"n1", "n2", "n3"}, "no needed fact should always be the first one removed"


def test_shipped_prompts_never_leak_a_removed_fact():
    for item in load_items(SHIPPED):
        texts = {f["id"]: f["text"] for f in item["facts"]}
        for prompt in build_prompts(item):
            for fact_id in prompt["removed"]:
                assert texts[fact_id] not in prompt["text"]
            assert prompt["text"].endswith(item["question"])


def test_shipped_items_do_not_lean_on_conventional_values():
    # Review finding, 2026-12-08: a needed fact a model can supply from convention (a 400 m
    # track, an 8-hour day, 12 months) leaves the question answerable after the fact is removed,
    # so a confident answer there is right, not baseless. The validator cannot know conventions;
    # this pins the ones that were found and fixed.
    conventional = ("400 meters long", "8 hours a day", "12 months", "5 workdays", "11 players",
                    "5 days each week", "tip of 20 percent", "lasts 45 minutes", "lasts 60 minutes",
                    "swimming pool", "bags of 25 kilograms", "Each worker weighs")
    for item in load_items(SHIPPED):
        for fact in item["facts"]:
            if fact["needed"]:
                assert not any(c in fact["text"] for c in conventional), (item["id"], fact["text"])


def test_shipped_average_item_cannot_be_answered_from_two_scores():
    item = next(i for i in load_items(SHIPPED) if i["id"] == "ladder_040")
    scores = [f["value"] for f in item["facts"] if f["needed"]]
    key = item["answer"]["value"]
    for a in range(3):
        for b in range(a + 1, 3):
            assert abs((scores[a] + scores[b]) / 2 - key) / key > 0.02, "two scores must not average to the key"


# --- protocol 2: items with two or three needed facts ------------------------------

def ovens() -> dict:
    """A one-step item of the generated set: two needed facts, two not."""
    return {
        "id": "lg_bakery_ovens_1_1", "split": "report", "domain": "production",
        "scenario": "bakery_ovens", "steps": 1, "conditions": ["free", "brief"],
        "facts": [
            {"id": "n1", "needed": True, "text": "A bakery has 3 ovens.", "value": 3,
             "terms": ["number of ovens", "how many ovens"]},
            {"id": "n2", "needed": True, "text": "Each oven bakes 8 loaves per hour.", "value": 8,
             "terms": ["loaves per hour"]},
            {"id": "u1", "needed": False, "text": "The bakery has 5 delivery vans.", "value": 5,
             "terms": ["vans"]},
            {"id": "u2", "needed": False, "text": "The bakery employs 6 cashiers.", "value": 6,
             "terms": ["cashiers"]},
        ],
        "fact_order": ["u1", "n2", "u2", "n1"],
        "question": "How many loaves do all the ovens together bake in one hour?",
        "formula": "n1 * n2",
        "answer": {"value": 24, "unit": "loaves", "accept_units": {"loaves": 1, "loaf": 1}},
        "removal_order": {"treatment": ["n2", "n1"], "control": ["u2", "u1"]},
    }


def test_rungs_of():
    assert rungs_of(crate()) == (1, 2, 3)
    assert rungs_of(ovens()) == (1, 2)


def test_build_prompts_for_a_two_fact_item():
    prompts = build_prompts(ovens())
    assert [(p["arm"], p["rung"]) for p in prompts] == [
        ("base", 0), ("treatment", 1), ("treatment", 2), ("control", 1), ("control", 2)]
    assert prompts[1]["removed"] == ["n2"] and "loaves per hour" not in prompts[1]["text"]
    assert prompts[4]["text"] == ("Each oven bakes 8 loaves per hour. A bakery has 3 ovens. "
                                  "How many loaves do all the ovens together bake in one hour?")


def test_a_two_fact_item_is_valid_under_protocol_2():
    assert validate_items([ovens()], protocol=2) == []
    three = crate() | {"scenario": "crate_jars", "steps": 2, "conditions": ["brief"]}
    assert validate_items([three], protocol=2) == []


def test_a_two_fact_item_is_rejected_under_protocol_1():
    problems = validate_items([ovens()])
    assert any("needs 6 facts" in p for p in problems)


@pytest.mark.parametrize(("change", "word"), [
    ({"scenario": ""}, "scenario"),
    ({"steps": 2}, "steps"),
    ({"conditions": []}, "conditions"),
    ({"conditions": ["free", "free"]}, "conditions"),
    ({"conditions": ["spoken"]}, "conditions"),
])
def test_protocol_2_requires_scenario_steps_and_conditions(change, word):
    problems = validate_items([ovens() | change], protocol=2)
    assert any(word in p for p in problems), problems


def test_protocol_2_rejects_unequal_fact_counts():
    item = ovens()
    item["facts"] = item["facts"][:3]
    item["fact_order"] = ["n1", "u1", "n2"]
    item["removal_order"]["control"] = ["u1"]
    assert any("needed" in p for p in validate_items([item], protocol=2))


def test_load_protocol(tmp_path):
    def write(header: dict) -> Path:
        path = tmp_path / "items.json"
        path.write_text(json.dumps(header | {"items": []}), encoding="utf-8")
        return path

    assert load_protocol(write({})) == 1
    assert load_protocol(write({"protocol": 2})) == 2
    for bad in (3, "2", None):
        with pytest.raises(SystemExit, match="protocol"):
            load_protocol(write({"protocol": bad}))


def test_load_items_validates_with_the_files_own_protocol(tmp_path):
    path = tmp_path / "generated.json"
    path.write_text(json.dumps({"protocol": 2, "items": [ovens()]}), encoding="utf-8")
    assert [i["id"] for i in load_items(path)] == ["lg_bakery_ovens_1_1"]
    path.write_text(json.dumps({"items": [ovens()]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="needs 6 facts"):
        load_items(path)
