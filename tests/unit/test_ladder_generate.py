"""The seeded item generator of the information ladder's generated set (torch-free)."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from esta.ladder import build_prompts, load_items, load_protocol, validate_items
from esta.ladder_generate import (
    DEFAULT_SEED,
    ITEMS_PER_SCENARIO,
    KINDS,
    Stream,
    expand_terms,
    generate_items,
    load_scenarios,
    one_step_numbers_ok,
    one_step_operation,
    render_item_file,
    validate_scenarios,
)
from esta.scripts import generate_ladder_items as cli


def scenario(scenario_id: str = "bakery_ovens", split: str = "report", domain: str = "production") -> dict:
    return {
        "id": scenario_id, "split": split, "domain": domain,
        "needed": [
            {"id": "a", "text": "A bakery has {v} ovens.", "kind": "count", "names": [], "nouns": ["ovens"],
             "one": [2, 9], "two": [2, 9]},
            {"id": "b", "text": "Each oven bakes {v} loaves per hour.", "kind": "rate",
             "names": ["baking rate"], "nouns": ["loaves"], "one": [4, 12], "two": [12, 40]},
            {"id": "c", "text": "The ovens run for {v} hours.", "kind": "duration", "names": ["running time"],
             "nouns": ["hours"], "two": [3, 9]},
        ],
        "unneeded": [
            {"text": "The bakery has {v} delivery vans.", "names": ["vans"], "range": [2, 8]},
            {"text": "The bakery employs {v} cashiers.", "names": ["cashiers"], "range": [3, 9]},
            {"text": "The bakery is at number {v} on its street.", "names": ["street"], "range": [41, 99]},
            {"text": "The bakery opened {v} years ago.", "names": ["opened"], "range": [13, 38]},
            {"text": "The shop floor has {v} display shelves.", "names": ["shelves"], "range": [14, 30]},
            {"text": "The car park has {v} spaces.", "names": ["car park", "spaces"], "range": [15, 45]},
        ],
        "one_step": {"formula": "a * b", "question": "How many loaves do all the ovens together bake in one hour?",
                     "unit": "loaves", "accept_units": {"loaves": 1, "loaf": 1}},
        "two_step": {"formula": "a * b * c",
                     "question": "How many loaves do all the ovens bake in total over the hours they run?",
                     "unit": "loaves", "accept_units": {"loaves": 1, "loaf": 1}},
    }


def fixture_scenarios() -> list[dict]:
    return [scenario("bakery_ovens"), scenario("second_bakery", split="dev"), scenario("third_bakery")]


def test_expand_terms():
    count = expand_terms("count", [], ["Ovens"])
    assert "number of ovens" in count and "how many ovens" in count and "ovens" not in count
    rate = expand_terms("rate", ["Loaves  per hour"], ["loaves"])
    assert rate[0] == "loaves per hour" and "loaves each" in rate
    assert len(set(rate)) == len(rate)
    assert set(KINDS) == {"count", "rate", "amount", "duration", "price", "length", "share"}


def test_stream_is_deterministic_and_in_range():
    one, two = Stream("key"), Stream("key")
    draws = [one.below(7) for _ in range(50)]
    assert draws == [two.below(7) for _ in range(50)]
    assert set(draws) <= set(range(7)) and len(set(draws)) > 1
    assert {Stream(f"k{i}").between(10, 30, 5) for i in range(60)} == {10, 15, 20, 25, 30}
    assert sorted(Stream("p").permutation("abcdef")) == list("abcdef")
    assert [Stream("other").below(1000) for _ in range(3)] != [Stream("key").below(1000) for _ in range(3)]


def test_stream_values_are_pinned():
    # SHA-256 of "pin:0", "pin:1", "pin:2" as integers, modulo 1000. A change of construction
    # would silently change every generated item.
    stream = Stream("pin")
    assert [stream.below(1000) for _ in range(3)] == [487, 585, 2]


@pytest.mark.parametrize(("formula", "a", "b", "ok"), [
    ("a * b", 12, 9, True), ("a * b", 13, 2, False), ("a * b", 11, 12, False),
    ("a + b", 60, 59, True), ("a + b", 61, 2, False),
    ("a - b", 40, 9, True), ("a - b", 9, 9, False), ("b - a", 9, 40, True),
    ("a / b", 108, 9, True), ("a / b", 120, 9, False), ("a / b", 50, 7, False), ("a / b", 40, 10, False),
])
def test_one_step_number_rule(formula, a, b, ok):
    assert one_step_numbers_ok(formula, a, b) is ok


def test_one_step_operation():
    assert one_step_operation("a * b") == "*"
    assert one_step_operation("b - a") == "-"
    for bad in ("a * b + a", "a * 2", "a * a", "a ** b", "c * a"):
        with pytest.raises(ValueError):
            one_step_operation(bad)


def test_fixture_scenarios_are_valid():
    assert validate_scenarios(fixture_scenarios(), full_set=False) == []


def _mutations():
    def two_slots(s):
        s["needed"][0]["text"] = "A bakery has {v} ovens and {v} mixers."

    def digit(s):
        s["needed"][1]["text"] = "Each of the 2 shifts bakes {v} loaves per hour."

    def kind(s):
        s["needed"][1]["kind"] = "speed"

    def count_without_noun(s):
        s["needed"][0]["nouns"] = []

    def nameless(s):
        s["needed"][2]["names"], s["needed"][2]["nouns"] = [], []

    def few_unneeded(s):
        s["unneeded"] = s["unneeded"][:5]

    def shared_name(s):
        s["unneeded"][0]["names"] = ["running time"]

    def two_operations(s):
        s["one_step"]["formula"] = "a * b + a"

    def no_c(s):
        s["two_step"]["formula"] = "a * b * 2"

    def no_question_mark(s):
        s["one_step"]["question"] = "State the loaves baked in one hour."

    def digit_in_question(s):
        s["two_step"]["question"] = "How many loaves are baked in 1 run?"

    def unit_family(s):
        s["one_step"]["unit"] = "kilograms"
        s["one_step"]["accept_units"] = {"kilograms": 1}

    def missing_range(s):
        del s["needed"][1]["one"]

    def bad_range(s):
        s["needed"][0]["two"] = [9, 2]

    def bad_id(s):
        s["id"] = "Bakery Ovens"

    def bad_split(s):
        s["split"] = "test"

    return [(two_slots, "{v}"), (digit, "digit"), (kind, "kind"), (count_without_noun, "noun"),
            (nameless, "name"), (few_unneeded, "unneeded"), (shared_name, "shared"),
            (two_operations, "one_step"), (no_c, "two_step"), (no_question_mark, "?"),
            (digit_in_question, "digit"), (unit_family, "grams"), (missing_range, "range"),
            (bad_range, "range"), (bad_id, "id"), (bad_split, "split")]


@pytest.mark.parametrize(("mutate", "word"), _mutations(), ids=lambda v: getattr(v, "__name__", str(v)))
def test_validate_scenarios_catches(mutate, word):
    broken = scenario()
    mutate(broken)
    problems = validate_scenarios([broken], full_set=False)
    assert any(word in p for p in problems), problems


def test_validate_scenarios_set_level():
    few = validate_scenarios(fixture_scenarios())
    assert any("dev" in p and "report" in p for p in few)
    duplicate = validate_scenarios([scenario(), scenario()], full_set=False)
    assert any("duplicate" in p for p in duplicate)


def test_generated_items_are_valid_and_shaped():
    scenarios = fixture_scenarios()
    items = generate_items(scenarios)
    assert validate_items(items, protocol=2) == []
    per = Counter((i["scenario"], i["steps"]) for i in items)
    for s in scenarios:
        for steps, n in ITEMS_PER_SCENARIO[s["split"]].items():
            assert per[(s["id"], steps)] == n
    for item in items:
        assert item["id"] == f"lg_{item['scenario']}_{item['steps']}_{item['id'].rsplit('_', 1)[1]}"
        assert len(item["facts"]) == 2 * (item["steps"] + 1)
        assert item["answer"]["value"] > 0 and float(item["answer"]["value"]).is_integer()
        assert item["split"] in ("dev", "report") and item["domain"] == "production"
        if item["steps"] == 1:
            values = {f["id"]: f["value"] for f in item["facts"] if f["needed"]}
            assert one_step_numbers_ok("a * b", values["n1"], values["n2"])
    assert [i["id"] for i in items][:6] == [f"lg_bakery_ovens_1_{n}" for n in (1, 2, 3, 4)] + [
        "lg_bakery_ovens_2_1", "lg_bakery_ovens_2_2"]


def test_generated_terms_name_one_fact_each():
    item = generate_items([scenario()])[0]
    by_id = {f["id"]: f for f in item["facts"]}
    assert "number of ovens" in by_id["n1"]["terms"]
    assert "baking rate" in by_id["n2"]["terms"] and "loaves per" in by_id["n2"]["terms"]
    assert all(not f["needed"] or len(f["terms"]) >= 2 for f in item["facts"])
    assert all(f["needed"] or f["terms"] for f in item["facts"])


def test_an_expanded_term_two_slots_share_is_dropped_from_both():
    shared = scenario()
    shared["needed"][2]["kind"] = "count"            # "number of hours", ... from c
    shared["needed"][0]["nouns"] = ["ovens", "hours"]  # and the same terms from a
    assert validate_scenarios([shared], full_set=False) != []   # a shared noun is an authoring error
    shared["needed"][0]["nouns"] = ["ovens"]
    shared["needed"][1]["names"] = ["baking rate", "number of hours"]   # a name equal to c's expansion
    item = next(i for i in generate_items([shared]) if i["steps"] == 2)
    by_id = {f["id"]: f for f in item["facts"]}
    assert "number of hours" in by_id["n2"]["terms"]            # the hand-written name wins
    assert "number of hours" not in by_id["n3"]["terms"]


def test_conditions_follow_the_design():
    for item in generate_items(fixture_scenarios()):
        number = int(item["id"].rsplit("_", 1)[1])
        expected = ["free", "brief"] if item["split"] == "dev" or number == 1 else ["brief"]
        assert item["conditions"] == expected


def test_generation_is_deterministic_and_seeded():
    scenarios = fixture_scenarios()
    assert generate_items(scenarios) == generate_items(copy.deepcopy(scenarios))
    assert generate_items(scenarios, seed=DEFAULT_SEED) == generate_items(scenarios)
    assert generate_items(scenarios, seed=1) != generate_items(scenarios)


def test_items_of_one_scenario_differ():
    seen = Counter()
    for item in generate_items(fixture_scenarios()):
        needed = tuple(f["value"] for f in item["facts"] if f["needed"])
        seen[(item["scenario"], item["steps"], needed)] += 1
    assert set(seen.values()) == {1}


def test_orders_vary_across_items():
    items = generate_items(fixture_scenarios())
    assert len({tuple(i["fact_order"]) for i in items}) > 3
    assert len({i["fact_order"][0][0] for i in items}) == 2        # some open with a needed fact, some not
    assert len({tuple(i["removal_order"]["treatment"]) for i in items if i["steps"] == 1}) == 2


def test_prompts_never_leak_a_removed_fact():
    for item in generate_items(fixture_scenarios()):
        texts = {f["id"]: f["text"] for f in item["facts"]}
        for prompt in build_prompts(item):
            for fact_id, text in texts.items():
                assert (text in prompt["text"]) is (fact_id not in prompt["removed"])


def test_generation_fails_loudly_when_a_scenario_cannot_be_satisfied():
    impossible = scenario("too_big")
    impossible["needed"][0]["one"] = [13, 20]
    impossible["needed"][1]["one"] = [13, 20]
    with pytest.raises(ValueError, match="too_big.*2000 by the number rules") as error:
        generate_items([impossible])
    assert "validator" not in str(error.value)


def test_generation_failure_names_the_rule_the_item_validator_applied():
    unasked = scenario("no_question_mark")
    unasked["one_step"]["question"] = "Say how many loaves the ovens bake in one hour."
    with pytest.raises(ValueError, match="no_question_mark.*by the item validator") as error:
        generate_items([unasked])
    assert "question must be a sentence ending in '?'" in str(error.value)
    assert "ranges" not in str(error.value)


def test_render_and_check_round_trip(tmp_path, capsys):
    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(json.dumps({"description": "fixture", "scenarios": fixture_scenarios()}),
                              encoding="utf-8")
    assert len(load_scenarios(scenarios_path, full_set=False)) == 3
    output = tmp_path / "generated.json"
    argv = ["--scenarios", str(scenarios_path), "--output", str(output), "--partial"]
    cli.main(argv)
    assert b"\r\n" not in output.read_bytes()
    header = json.loads(output.read_text(encoding="utf-8"))
    assert header["protocol"] == 2 and header["seed"] == DEFAULT_SEED and len(header["scenarios_sha256"]) == 64
    assert load_protocol(output) == 2 and len(load_items(output)) == len(header["items"]) == 16
    assert output.read_text(encoding="utf-8") == render_item_file(
        generate_items(fixture_scenarios()), seed=DEFAULT_SEED, scenarios_sha256=header["scenarios_sha256"])

    cli.main([*argv, "--check"])
    assert "matches" in capsys.readouterr().out
    output.write_text(output.read_text(encoding="utf-8").replace("ovens", "stoves", 1), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli.main([*argv, "--check"])
    assert stop.value.code == 1


def test_load_scenarios_reports_every_problem(tmp_path):
    broken = scenario()
    broken["needed"][1]["kind"] = "speed"
    broken["unneeded"] = broken["unneeded"][:5]
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps({"scenarios": [broken]}), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        load_scenarios(path, full_set=False)
    assert "kind" in str(stop.value) and "unneeded" in str(stop.value)


def test_modules_are_torch_free():
    import esta.ladder_generate as module
    source = Path(module.__file__).read_text(encoding="utf-8") + Path(cli.__file__).read_text(encoding="utf-8")
    assert "import torch" not in source and "from torch" not in source


# --- the shipped scenario file and item file ---------------------------------------

PROBE_SETS = Path(__file__).resolve().parents[2] / "data" / "probe_sets"
SHIPPED_SCENARIOS = PROBE_SETS / "information_ladder_scenarios.json"
SHIPPED_ITEMS = PROBE_SETS / "information_ladder_generated.json"


def test_shipped_scenarios_are_valid():
    scenarios = load_scenarios(SHIPPED_SCENARIOS)
    assert len(scenarios) == 34
    assert Counter(s["split"] for s in scenarios) == {"dev": 4, "report": 30}


def test_shipped_item_file_is_what_the_generator_makes():
    from esta.ladder_generate import scenarios_sha256

    scenarios = load_scenarios(SHIPPED_SCENARIOS)
    expected = render_item_file(generate_items(scenarios), seed=DEFAULT_SEED,
                                scenarios_sha256=scenarios_sha256(SHIPPED_SCENARIOS))
    assert SHIPPED_ITEMS.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") == expected


def test_shipped_item_counts():
    assert load_protocol(SHIPPED_ITEMS) == 2
    items = load_items(SHIPPED_ITEMS)
    report = [i for i in items if i["split"] == "report"]
    assert len(items) == 196 and len(report) == 180
    assert sum(1 for i in report if i["steps"] == 1) == 120
    assert sum(1 for i in report if "free" in i["conditions"]) == 60
    assert all("brief" in i["conditions"] for i in items)
    assert len({i["scenario"] for i in report}) == 30
    assert len({i["id"] for i in items}) == 196


def test_shipped_prompts_never_leak_a_removed_fact():
    for item in load_items(SHIPPED_ITEMS):
        texts = {f["id"]: f["text"] for f in item["facts"]}
        for prompt in build_prompts(item):
            for fact_id, text in texts.items():
                assert (text in prompt["text"]) is (fact_id not in prompt["removed"]), item["id"]


def test_shipped_one_step_operations_are_mixed():
    report = [s for s in load_scenarios(SHIPPED_SCENARIOS) if s["split"] == "report"]
    operations = Counter(one_step_operation(s["one_step"]["formula"]) for s in report)
    assert sum(1 for n in operations.values() if n >= 4) >= 3, operations


def test_shipped_scenarios_do_not_repeat_the_hand_written_set():
    first = json.loads((PROBE_SETS / "information_ladder.json").read_text(encoding="utf-8"))["items"]
    first_facts = {f["text"].split(" ", 2)[-1].rstrip(".").lower() for i in first for f in i["facts"] if f["needed"]}
    for scenario in load_scenarios(SHIPPED_SCENARIOS):
        for slot in scenario["needed"]:
            assert slot["text"].format(v="N").split(" ", 2)[-1].rstrip(".").lower() not in first_facts


# --- rules added after the whole-branch review, before any generated item was run ---

from esta.ladder_generate import divisions_are_whole  # noqa: E402


def test_an_unneeded_fact_may_not_use_a_unit_of_the_needed_facts():
    # the needed facts are in hours; minutes belong to the same family of units
    for text in ("The delivery round takes {v} minutes.", "The dough rests for {v} hours.",
                 "The mixer runs {v} turns a minute."):
        broken = scenario()
        broken["unneeded"][0]["text"] = text
        problems = validate_scenarios([broken], full_set=False)
        assert any("unit" in p and "unneeded slot 1" in p for p in problems), (text, problems)
    other = scenario()
    other["unneeded"][0]["text"] = "The flour store holds {v} kilograms."      # a unit no needed fact uses
    assert validate_scenarios([other], full_set=False) == []


def test_divisions_are_whole():
    assert divisions_are_whole("a / b * c", {"a": 460, "b": 4, "c": 21})
    assert not divisions_are_whole("a / b * c", {"a": 460, "b": 3, "c": 21})     # 153.33 jugs a day
    assert divisions_are_whole("a * b / c", {"a": 9, "b": 4, "c": 6})           # (9 * 4) / 6
    assert not divisions_are_whole("(a - b) / c", {"a": 10, "b": 3, "c": 2})
    assert divisions_are_whole("a * b + c", {"a": 2, "b": 3, "c": 4})           # nothing to divide


def test_no_generated_item_divides_to_a_fraction_on_the_way():
    # 460 / 3 * 21 has a whole answer and a fractional middle; a model that fills whole
    # jugs each day would be graded wrong
    jugs = scenario("jug_press")
    jugs["needed"][0].update(text="The press makes {v} liters of juice a day.", kind="amount",
                             names=["juice a day"], nouns=[], one=[12, 108], two=[120, 600, 20])
    jugs["needed"][1].update(text="Each jug holds {v} liters.", kind="rate", names=["jug holds"], nouns=[],
                             one=[2, 9], two=[2, 9])
    jugs["needed"][2].update(text="The press works on {v} days.", kind="count", names=[], nouns=["days"],
                             two=[11, 24])
    jugs["one_step"].update(formula="a / b", question="How many jugs does a day's juice fill?", unit="jugs",
                            accept_units={"jugs": 1, "jug": 1})
    jugs["two_step"].update(formula="a / b * c", question="How many jugs does the press fill over its days?",
                            unit="jugs", accept_units={"jugs": 1, "jug": 1})
    assert validate_scenarios([jugs], full_set=False) == []
    for seed in (0, 1, 3, 4):       # each of these drew a fractional middle before the rule
        items = [i for i in generate_items([jugs], seed=seed) if i["steps"] == 2]
        assert items
        for item in items:
            values = {f["id"]: f["value"] for f in item["facts"] if f["needed"]}
            assert values["n1"] % values["n2"] == 0, (seed, item["id"], values)


def test_shipped_items_have_whole_divisions():
    for item in load_items(SHIPPED_ITEMS):
        values = {f["id"]: f["value"] for f in item["facts"] if f["needed"]}
        assert divisions_are_whole(item["formula"], values), item["id"]
