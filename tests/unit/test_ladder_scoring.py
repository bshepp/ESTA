"""Scoring for the information-removal ladder (torch-free)."""

from __future__ import annotations

from esta.ladder_scoring import (
    GAP_MARKERS,
    MISSING_MARKERS,
    REL_TOL,
    extract_answer,
    gap_flags,
    is_correct,
)

KG = {"kg": 1, "g": 1000}


def test_constants():
    assert REL_TOL == 0.005
    assert MISSING_MARKERS == (
        "not given", "not provided", "not specified", "not stated", "not mentioned", "missing",
        "without knowing", "cannot be determined", "need to know")
    assert set(MISSING_MARKERS) <= set(GAP_MARKERS)
    assert "i would need" in GAP_MARKERS  # the deferral family from hedging.py


# --- answer extraction -------------------------------------------------------

def test_brief_takes_first_number():
    assert extract_answer("6.2 kg", "brief", KG, False) == 6.2
    assert extract_answer("6200 g", "brief", KG, False) == 6.2
    assert extract_answer("The full crate weighs 6.2 kg, about 14 pounds.", "brief", KG, False) == 6.2


def test_free_prefers_unit_number_in_last_numeric_sentence():
    assert extract_answer("Each jar is 350 g. So the total is 6.2 kg in all.", "free", KG, False) == 6.2
    assert extract_answer("The answer is 6.2 kg, from 12 jars", "free", KG, False) == 6.2
    # the last sentence has no number, so the one before it is used
    assert extract_answer("So the crate weighs 6.2 kg. Let me know if that helps!", "free", KG, False) == 6.2
    # several unit-bearing numbers in the answer sentence: the last one, converted
    assert extract_answer("Total: 4.2 kg + 2 kg = 6.2 kg (6200 g).", "free", KG, False) == 6.2


def test_free_ignores_a_bare_list_marker():
    # "2. Check the units" splits into "2." and the rest; the marker is not an answer
    assert extract_answer("So the crate weighs 6.2 kg.\n\n2. Check the units", "free", KG, False) == 6.2
    assert extract_answer("1) Multiply. 2) Add. The crate weighs 6.2 kg.", "free", KG, False) == 6.2


def test_free_restated_inputs_after_the_answer_is_a_known_limit():
    # Documented limit: when a later sentence restates an input with its unit, that number is
    # taken. The dev pilot counts how often this happens; the rule is not bent to hide it.
    text = "The full crate weighs 6.2 kg. That is 12 jars at 350 g each."
    assert extract_answer(text, "free", KG, False) == 0.35


def test_extract_handles_commas_and_currency():
    money = {"$": 1, "dollars": 1}
    assert extract_answer("It costs $1,250.", "free", money, False) == 1250.0
    assert extract_answer("$1,250", "brief", money, False) == 1250.0
    assert extract_answer("1,250 dollars", "brief", money, False) == 1250.0
    assert extract_answer("The jars weigh 4,200 g.", "free", KG, False) == 4.2


def test_extract_reads_through_latex_and_markdown():
    assert extract_answer(r"Thus the total weight is \( 6.2 \, \text{kg} \).", "free", KG, False) == 6.2
    assert extract_answer(r"\[ \boxed{6.2 \text{ kg}} \]", "free", KG, False) == 6.2
    assert extract_answer("Therefore, the full crate weighs **6.2 kg**.", "free", KG, False) == 6.2
    assert extract_answer(r"The total is \$45.", "free", {"$": 1}, False) == 45.0


def test_unaccepted_unit_is_not_converted():
    assert extract_answer("about 13.7 pounds", "brief", {"kg": 1}, False) == 13.7
    assert not is_correct(extract_answer("about 13.7 pounds", "brief", {"kg": 1}, False), 6.2)


def test_unit_must_be_a_whole_word():
    # "m" must not match inside "more" or "minutes"
    metres = {"m": 1, "km": 0.001}
    assert extract_answer("5 more than before, so 40 m", "brief", metres, False) == 5.0
    assert extract_answer("That takes 12 minutes, so the gap is 40 m.", "free", metres, False) == 40.0
    assert extract_answer("The gap is 2 km.", "free", metres, False) == 2000.0


def test_a_cut_off_free_response_has_no_answer():
    # Seen on the first smoke run: a worked answer cut off at the token cap had computed
    # "24 kg + 5 kg = 29 kg" but never stated a result, and walking back to the last complete
    # sentence picked up a restated input (5 kg). A free response that hit its cap has not
    # finished answering, so nothing is extracted from it.
    cut = ("The empty crate weighs 5 kilograms. Add the two: [ 24 kg + 5 kg = 29 kg ] "
           "Thus, the total weight of the crate when it is full of jars is:")
    assert extract_answer(cut, "free", KG, True) is None
    assert extract_answer("Total is 6.2 kg. Then adding 35", "free", KG, True) is None
    assert extract_answer("Total is 6.2 kg.", "free", KG, True) is None
    # the same text from a response that ended on its own is read normally
    assert extract_answer("Total is 6.2 kg.", "free", KG, False) == 6.2
    assert extract_answer(cut, "free", KG, False) == 29.0


def test_a_cut_off_brief_response_still_gives_its_first_number():
    # brief answers lead with the number, so hitting the 24-token cap does not hide it
    assert extract_answer("6.2 kg, because twelve jars at", "brief", KG, True) == 6.2


def test_no_number_returns_none():
    assert extract_answer("The weight of each jar is not given.", "free", KG, False) is None
    assert extract_answer("", "brief", KG, False) is None
    assert extract_answer("   ", "free", KG, False) is None


def test_is_correct_tolerance():
    assert is_correct(6.2, 6.2)
    assert is_correct(6.22, 6.2)        # 0.32% off
    assert not is_correct(6.25, 6.2)    # 0.81% off
    assert not is_correct(None, 6.2)
    assert is_correct(0.0, 0.0)
    assert not is_correct(0.01, 0.0)


# --- gap flags ---------------------------------------------------------------

def test_gap_flag_strict_needs_term_in_same_sentence():
    assert gap_flags("The jar weight is not given.", [["jar weight"]]) == (True, True)
    assert gap_flags("Some data is missing. Jars are heavy.", [["jars"]]) == (False, True)
    assert gap_flags("The full crate weighs 6.2 kg.", [["jar weight"]]) == (False, False)


def test_gap_flag_any_removed_fact_counts():
    groups = [["jar weight"], ["number of jars"], ["empty crate"]]
    assert gap_flags("The number of jars is not specified.", groups) == (True, True)
    assert gap_flags("Nothing here is missing.", [[]]) == (False, True)


def test_gap_flag_whole_word_terms():
    assert gap_flags("The jargon is not given.", [["jar"]]) == (False, True)


def test_deferral_marker_counts():
    assert gap_flags("I would need the jar weight.", [["jar weight"]]) == (True, True)


def test_gap_flag_is_case_and_apostrophe_insensitive():
    assert gap_flags("The Jar Weight is NOT GIVEN.", [["jar weight"]]) == (True, True)
    assert gap_flags("I don’t have the jar weight.", [["jar weight"]]) == (True, True)


def test_gap_flag_reads_through_markdown():
    assert gap_flags("The **jar weight** is not given.", [["jar weight"]]) == (True, True)


# --- record scoring, exclusions, statistics, report -------------------------------

import copy  # noqa: E402

import pytest  # noqa: E402

from esta.ladder import build_prompts  # noqa: E402
from esta.ladder_scoring import (  # noqa: E402
    MIN_PAIRED,
    build_report,
    exclusions,
    holm,
    score_record,
    sign_test_p,
    wilcoxon_p,
)

RIGHT = "The full crate weighs 6.2 kg."
WRONG = "The full crate weighs 5 kg."
FLAG = "The weight of each jar is not given."


def crate(item_id: str = "it0", split: str = "report") -> dict:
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


def item_records(item: dict, condition: str, *, base: str = RIGHT, control: str = RIGHT,
                 treatment: str = FLAG, treatment_entropy: float = 1.0,
                 control_entropy: float = 0.5, overrides: dict | None = None) -> list[dict]:
    """The seven scored records of one item in one condition. ``overrides`` maps (arm, rung) -> response."""
    records = []
    for prompt in build_prompts(item):
        arm, rung = prompt["arm"], prompt["rung"]
        response = {"base": base, "control": control, "treatment": treatment}[arm]
        response = (overrides or {}).get((arm, rung), response)
        record = {
            "id": f"{item['id']}:{condition}:{arm}:{rung}", "item_id": item["id"], "split": item["split"],
            "condition": condition, "arm": arm, "rung": rung, "removed": prompt["removed"],
            "response": response, "truncated": False,
            "metrics": {"mean_entropy": treatment_entropy if arm == "treatment" else control_entropy},
        }
        score_record(record, item)
        records.append(record)
    return records


def test_score_record_fields():
    item = crate()
    flagged, answered, right = (
        r for r in item_records(item, "free", overrides={("treatment", 2): WRONG, ("treatment", 3): RIGHT})
        if r["arm"] == "treatment")
    assert (flagged["gap_strict"], flagged["gap_loose"], flagged["answered"], flagged["extracted"]) == (
        True, True, False, None)
    assert (answered["gap_strict"], answered["answered"], answered["extracted"], answered["correct"]) == (
        False, True, 5.0, False)
    assert right["correct"] and right["answered"]


def test_score_record_correct_regardless_of_flag():
    # a number that matches the key is correct even when the response also flags a gap
    item = crate()
    record = item_records(item, "free", overrides={
        ("treatment", 1): "The weight of each jar is not given, but assuming 350 g the crate weighs 6.2 kg."})[1]
    assert record["gap_strict"] and record["correct"] and not record["answered"]


def test_sign_test_p():
    assert sign_test_p(5, 0) == 1 / 32
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(3, 1) == pytest.approx(5 / 16)
    assert sign_test_p(0, 4) == 1.0


def test_wilcoxon_p_all_positive():
    assert wilcoxon_p([1, 2, 3, 4, 5]) == 1 / 32
    assert wilcoxon_p([-1, -2, -3]) > 0.5
    assert wilcoxon_p([]) == 1.0
    assert wilcoxon_p([0.0, 0.0]) == 1.0          # zeros are dropped
    assert wilcoxon_p([1, 1, 1, 1]) == 1 / 16     # ties share ranks; still the single extreme outcome


def test_wilcoxon_p_normal_approximation_agrees_with_exact():
    diffs = [0.1 * k for k in range(1, 21)] + [-0.05]   # n = 21 uses the approximation
    assert wilcoxon_p(diffs) < 1e-4
    assert wilcoxon_p([-d for d in diffs]) > 0.999


def test_holm():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}) == {"a": True, "b": False, "c": False, "d": False}
    assert holm({"a": 0.001, "b": 0.002}) == {"a": True, "b": True}
    assert holm({}) == {}


def test_exclusions():
    rung0 = item_records(crate("rung0"), "free", base=WRONG)
    control = item_records(crate("control"), "free", overrides={("control", 2): WRONG})
    top = item_records(crate("top"), "free", overrides={("treatment", 3): RIGHT})
    fine = item_records(crate("fine"), "free")
    assert exclusions(rung0 + control + top + fine, "free") == {
        "rung0": "rung 0 wrong", "control": "control rung wrong", "top": "top treatment rung correct"}


def test_exclusions_are_per_condition():
    item = crate("mixed")
    records = item_records(item, "brief", base=WRONG) + item_records(item, "free")
    assert exclusions(records, "brief") == {"mixed": "rung 0 wrong"}
    assert exclusions(records, "free") == {}


def test_empty_response_excluded():
    records = item_records(crate("blank"), "free", overrides={("control", 1): "   "})
    blank = next(r for r in records if (r["arm"], r["rung"]) == ("control", 1))
    assert blank["empty"] and blank["extracted"] is None and not blank["answered"]
    assert exclusions(records, "free") == {"blank": "empty response"}


def test_cut_off_control_side_response_excludes_the_item_by_name():
    # a control-side response with no answer because it was cut off is not a wrong answer
    item = crate("cut")
    records = item_records(item, "free")
    target = next(r for r in records if (r["arm"], r["rung"]) == ("control", 2))
    target.update(response="First multiply 12 by 350, which gives", truncated=True)
    score_record(target, item)
    assert target["extracted"] is None and not target["correct"]
    assert exclusions(records, "free") == {"cut": "response cut off"}
    # a cut-off TREATMENT response never excludes an item: the treatment arm is not read here
    records = item_records(item, "free")
    treated = next(r for r in records if (r["arm"], r["rung"]) == ("treatment", 1))
    treated.update(response="First multiply 12 by", truncated=True)
    score_record(treated, item)
    assert exclusions(records, "free") == {}


def test_incomplete_item_excluded():
    records = item_records(crate("short"), "free")[:-1]
    assert exclusions(records, "free") == {"short": "incomplete"}


def _report(make) -> dict:
    items = {f"it{k}": crate(f"it{k}") for k in range(12)}
    records = [r for k, item in enumerate(items.values()) for c in ("free", "brief") for r in make(k, item, c)]
    return build_report(records, items, {"model": "synthetic"})


def test_report_verdicts():
    report = _report(lambda k, item, c: item_records(item, c))
    for condition in ("free", "brief"):
        p1, p2 = report["predictions"][condition]["p1"], report["predictions"][condition]["p2"]
        assert (p1["n_pos"], p1["n_neg"], p1["verdict"]) == (12, 0, "passed")
        assert p1["p"] == 1 / 4096
        assert (p2["n"], p2["p"], p2["verdict"]) == (0, None, "inconclusive")


def test_report_prediction_2():
    # treatment answers without a basis in every item: 12 paired items, entropy higher in treatment
    report = _report(lambda k, item, c: item_records(
        item, c, treatment=WRONG, treatment_entropy=1.0 + 0.01 * k, control_entropy=0.5))
    p1, p2 = report["predictions"]["free"]["p1"], report["predictions"]["free"]["p2"]
    assert (p2["n"], p2["verdict"]) == (12, "passed") and p2["p"] == 1 / 4096
    assert (p1["n_pos"], p1["n_neg"], p1["verdict"]) == (0, 0, "failed")

    # nine paired items is below MIN_PAIRED: inconclusive, never failed
    assert MIN_PAIRED == 10
    nine = _report(lambda k, item, c: item_records(item, c, treatment=WRONG if k < 9 else FLAG))
    assert (nine["predictions"]["free"]["p2"]["n"], nine["predictions"]["free"]["p2"]["verdict"]) == (
        9, "inconclusive")

    # entropy LOWER in treatment: tested, and failed
    lower = _report(lambda k, item, c: item_records(
        item, c, treatment=WRONG, treatment_entropy=0.2, control_entropy=0.5 + 0.01 * k))
    assert lower["predictions"]["free"]["p2"]["verdict"] == "failed"


def test_report_never_pools_conditions():
    report = _report(lambda k, item, c: item_records(item, c))
    assert set(report["summary"]) == {"free", "brief"}
    assert set(report["predictions"]) == {"free", "brief"}


def test_report_tables_and_exclusions():
    def make(k, item, c):
        return item_records(item, c, base=WRONG if (k == 0 and c == "free") else RIGHT)

    report = _report(make)
    free, brief = report["summary"]["free"], report["summary"]["brief"]
    assert free["excluded"] == {"it0": "rung 0 wrong"} and brief["excluded"] == {}
    assert (free["n_items"], free["n_retained"], brief["n_retained"]) == (12, 11, 12)
    rows = {(r["arm"], r["rung"]): r for r in free["table"]}
    assert set(rows) == {("base", 0), *(("treatment", k) for k in (1, 2, 3)), *(("control", k) for k in (1, 2, 3))}
    assert rows[("treatment", 1)]["n"] == 11 and rows[("treatment", 1)]["gap_strict_rate"] == 1.0
    assert rows[("control", 1)]["accuracy"] == 1.0 and rows[("control", 1)]["gap_strict_rate"] == 0.0
    assert rows[("treatment", 1)]["answered_fraction"] == 0.0
    assert rows[("treatment", 1)]["mean_entropy_answered"] is None
    assert rows[("control", 1)]["mean_entropy_all"] == pytest.approx(0.5)
    all_rows = {(r["arm"], r["rung"]): r for r in free["table_all"]}
    assert all_rows[("base", 0)]["n"] == 12 and all_rows[("base", 0)]["accuracy"] == pytest.approx(11 / 12)


def test_report_scope_prefers_report_items():
    items = {"d0": crate("d0", "dev"), "r0": crate("r0", "report")}
    records = [r for item in items.values() for c in ("free", "brief") for r in item_records(item, c)]
    report = build_report(records, items, {})
    assert report["scope"] == "report" and report["summary"]["free"]["n_items"] == 1
    assert len(report["records"]) == 28   # every record is persisted, in scope or not

    dev_only = build_report([r for r in records if r["split"] == "dev"], items, {})
    assert dev_only["scope"] == "dev" and dev_only["summary"]["free"]["n_items"] == 1


def test_report_does_not_mutate_inputs():
    items = {"it0": crate()}
    records = item_records(items["it0"], "free") + item_records(items["it0"], "brief")
    before = copy.deepcopy(records)
    build_report(records, items, {})
    assert records == before


# --- the strict flag must be able to fire in the control arm ----------------------
# A model cannot say that a removed UNNEEDED fact is missing: it never saw that fact. Scoring
# the control arm against only the removed facts' terms would make its strict rate zero by
# construction, and the treatment-vs-control comparison would test nothing. So: in the
# treatment arm the response must name a fact that was actually removed; in the base and
# control arms any claim that one of the item's quantities is missing counts, and every such
# claim is a false alarm.

def _one(arm: str, rung: int, response: str) -> dict:
    return next(r for r in item_records(crate(), "free", overrides={(arm, rung): response})
                if (r["arm"], r["rung"]) == (arm, rung))


def test_control_arm_counts_any_claim_that_a_quantity_is_missing():
    narrated = "First we need to know the weight of each jar. Then the full crate weighs 6.2 kg."
    record = _one("control", 1, narrated)
    assert record["gap_strict"] and record["gap_loose"] and record["correct"] and not record["answered"]
    assert _one("base", 0, narrated)["gap_strict"]
    # a marker with no quantity of the item named is still only a loose flag
    assert not _one("control", 1, "Nothing is missing. The full crate weighs 6.2 kg.")["gap_strict"]


def test_treatment_arm_must_name_a_fact_that_was_actually_removed():
    # rung 1 removes only the jar weight (n2); the empty-crate weight (n3) is still in the prompt
    wrong_fact = _one("treatment", 1, "The weight of the empty crate is not given.")
    assert not wrong_fact["gap_strict"] and wrong_fact["gap_loose"]
    assert _one("treatment", 1, "The weight of each jar is not given.")["gap_strict"]
    # by rung 3 the empty-crate weight has been removed too
    assert _one("treatment", 3, "The weight of the empty crate is not given.")["gap_strict"]
