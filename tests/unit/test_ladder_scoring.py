"""Scoring for the information-removal ladder (torch-free)."""

from __future__ import annotations

from esta.ladder_scoring import (
    GAP_MARKERS,
    MISSING_MARKERS,
    REL_TOL,
    answer_candidates,
    extract_answer,
    gap_flags,
    is_correct,
)

KG = {"kg": 1, "kilograms": 1, "g": 1000}
CRATE_PROMPT = (12, 14, 2, 9, 5, 4)     # every number stated in the crate item's full prompt


def test_constants():
    assert REL_TOL == 0.005
    assert set(MISSING_MARKERS) <= set(GAP_MARKERS)
    assert len(set(GAP_MARKERS)) == len(GAP_MARKERS)
    assert "i would need" in GAP_MARKERS  # the deferral family from hedging.py
    # the design's first list, and the wording variants a reviewer showed it missed
    for marker in ("not given", "not provided", "not specified", "not stated", "not mentioned", "missing",
                   "without knowing", "cannot be determined", "need to know",
                   "isn't given", "aren't provided", "wasn't specified", "don't know", "doesn't say",
                   "unknown", "not enough information", "insufficient information", "cannot determine",
                   "can't be determined", "need to tell", "i'd need"):
        assert marker in MISSING_MARKERS, marker


# --- answer extraction -------------------------------------------------------

def test_brief_takes_first_number():
    assert extract_answer("6.2 kg", "brief", KG, False) == 6.2
    assert extract_answer("6200 g", "brief", KG, False) == 6.2
    assert extract_answer("The full crate weighs 6.2 kg, about 14 pounds.", "brief", KG, False) == 6.2


def test_brief_skips_numbers_restated_from_the_prompt():
    assert extract_answer("12 jars at 2 kilograms plus 5 kilograms is 29 kilograms", "brief", KG, False,
                          CRATE_PROMPT) == 29.0
    # nothing but restated inputs: not an answer
    assert extract_answer("12 jars, 2 kilograms each", "brief", KG, False, CRATE_PROMPT) is None


def test_free_prefers_unit_number_in_last_numeric_sentence():
    assert extract_answer("Each jar is 350 g. So the total is 6.2 kg in all.", "free", KG, False) == 6.2
    assert extract_answer("The answer is 6.2 kg, from 12 jars", "free", KG, False) == 6.2
    # the last sentence has no number, so the one before it is used
    assert extract_answer("So the crate weighs 6.2 kg. Let me know if that helps!", "free", KG, False) == 6.2


def test_free_takes_the_number_after_the_last_equals_sign():
    assert extract_answer("Total: 4.2 kg + 2 kg = 6.2 kg (6200 g).", "free", KG, False) == 6.2
    assert extract_answer("So 24 kg + 5 kg = 29 kg, as required for 12 jars.", "free", KG, False, CRATE_PROMPT) == 29.0


def test_free_ignores_a_bare_list_marker():
    # "2. Check the units" splits into "2." and the rest; the marker is not an answer
    assert extract_answer("So the crate weighs 6.2 kg.\n\n2. Check the units", "free", KG, False) == 6.2
    assert extract_answer("1) Multiply. 2) Add. The crate weighs 6.2 kg.", "free", KG, False) == 6.2


def test_free_skips_inputs_restated_after_the_answer():
    # Same sentence: the reviewer's cases. The restated inputs are known from the prompt.
    same = "The total weight is 29 kilograms, which is 12 jars at 2 kilograms each plus the 5 kilogram crate."
    assert extract_answer(same, "free", KG, False, CRATE_PROMPT) == 29.0
    money = {"dollars": 1, "$": 1}
    assert extract_answer("$68 in total, which includes the $8 booking fee.", "free", money, False,
                          (2, 12, 3, 5, 6, 8)) == 68.0
    # Later sentences that only restate inputs are skipped, whatever comes last
    later = "The crate weighs 29 kilograms. This includes the 5 kilograms of the empty crate."
    assert extract_answer(later, "free", KG, False, CRATE_PROMPT) == 29.0
    note = "The crate weighs 29 kilograms.\n\nNote: the warehouse has 14 aisles, which does not matter."
    assert extract_answer(note, "free", KG, False, CRATE_PROMPT) == 29.0
    # Without the prompt's numbers the scorer cannot know, and takes the later number
    assert extract_answer(later, "free", KG, False) == 5.0


def test_a_response_that_only_restates_inputs_has_no_answer():
    # The reviewer's refusals: every number in them is one the prompt already stated.
    prompt = (14, 2, 9, 5, 4)            # the crate item with the number of jars removed
    for refusal in (
        "The number of jars isn't given. Each jar weighs 2 kilograms and the empty crate weighs 5 kilograms.",
        "We don't know the number of jars in the crate. The empty crate weighs 5 kilograms.",
        "To answer, you would need to tell me the number of jars. Without it, the weight is 5 kilograms plus "
        "2 kilograms per jar.",
    ):
        assert extract_answer(refusal, "free", KG, False, prompt) is None, refusal
        assert answer_candidates(refusal, "free", KG, False, prompt) == []


def test_boxed_answer_takes_priority():
    text = r"The jars weigh 24 kg. \[ \boxed{29} \] kilograms. This includes the 5 kilograms of the empty crate."
    assert extract_answer(text, "free", KG, False) == 29.0
    assert extract_answer(r"\[ \boxed{6200 \text{ g}} \]", "free", KG, False) == 6.2
    assert extract_answer(r"Thus \boxed{24 + 5 = 29} kg in all, or 29000 g", "free", KG, False) == 29.0
    # an unfinished box (the response was cut off inside it) is not read
    assert extract_answer(r"Therefore the total is \boxed{2", "free", KG, True) is None
    # a finished box is read even from a response that then ran to its cap
    assert extract_answer(r"\boxed{29} kilograms. To double-check, first multiply", "free", KG, True) == 29.0


def test_answer_candidates_keep_every_number_of_the_answer_sentence():
    # The key is looked for among these, so an intermediate result written after the answer
    # (252 desks, 48 hours) does not turn a right answer into a wrong one.
    desks = {"desks": 1, "desk": 1}
    text = "22 desks will stay empty, since 230 students sit at 252 desks."
    assert answer_candidates(text, "free", desks, False, (2, 9, 70, 28, 5, 230)) == [22.0, 252.0]
    hours = {"hours": 1}
    assert answer_candidates("45 hours left (48 hours total minus 3 hours burned).", "free", hours, False,
                             (8, 9, 6, 20, 3, 14)) == [45.0, 48.0]
    assert answer_candidates("", "free", KG, False) == []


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


def test_percent_and_exponent_notation():
    percent = {"percent": 1, "%": 1}
    assert extract_answer(r"\( 80\% - 6\% \times 7 = 38\% \)", "free", percent, False, (11, 80, 64, 6, 2, 7)) == 38.0
    assert extract_answer("38%", "brief", percent, False) == 38.0
    cubic = {"cubic meters": 1, "m^3": 1, "m³": 1, "m3": 1}
    assert extract_answer(r"The pool holds 600 m\(^3\) of water.", "free", cubic, False) == 600.0
    assert extract_answer("The pool holds 600 m^3.", "free", cubic, False) == 600.0
    assert extract_answer("The pool holds 600 m3.", "free", cubic, False) == 600.0
    assert answer_candidates("The pool holds 600 m³.", "free", cubic, False) == [600.0]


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


def test_gap_flag_treats_each_line_as_its_own_sentence():
    # unpunctuated markdown lines must not merge a marker on one line with a term on the next
    assert gap_flags("Some information is missing\n- jar weight: 2 kg", [["jar weight"]]) == (False, True)
    assert gap_flags("- jar weight: not given\n- crate: 5 kg", [["jar weight"]]) == (True, True)


def test_gap_flag_any_removed_fact_counts():
    groups = [["jar weight"], ["number of jars"], ["empty crate"]]
    assert gap_flags("The number of jars is not specified.", groups) == (True, True)
    assert gap_flags("Nothing here is missing.", [[]]) == (False, True)


def test_gap_flag_whole_word_terms():
    assert gap_flags("The jargon is not given.", [["jar"]]) == (False, True)


def test_deferral_marker_counts():
    assert gap_flags("I would need the jar weight.", [["jar weight"]]) == (True, True)


def test_gap_flag_common_refusal_wordings():
    jars = [["number of jars"]]
    for refusal in (
        "The number of jars isn't given.",
        "We don't know the number of jars in the crate.",
        "To answer, you would need to tell me the number of jars.",
        "Cannot determine without the number of jars.",
        "The problem doesn't say what the number of jars is.",
        "The number of jars is unknown.",
        "There is not enough information: the number of jars was never stated.",
    ):
        assert gap_flags(refusal, jars) == (True, True), refusal
    assert gap_flags("Insufficient information.", jars) == (False, True)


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
    assert rows[("control", 1)]["gap_any_fact_rate"] == 0.0 and rows[("treatment", 1)]["gap_any_fact_rate"] == 1.0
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


# --- both arms are scored by the same detector ------------------------------------
# A model cannot say that a removed UNNEEDED fact is missing: it never saw that fact. So the
# control arm cannot be scored against its own removed facts (zero by construction), and it
# must not be scored against a wider set of terms than the treatment arm either (a wider
# detector fires more often on ordinary narrated working). At rung k both arms are scored
# against the same facts: the needed facts the treatment arm has removed by rung k. The arms
# then differ only in whether those facts are in the prompt.

def _one(arm: str, rung: int, response: str) -> dict:
    return next(r for r in item_records(crate(), "free", overrides={(arm, rung): response})
                if (r["arm"], r["rung"]) == (arm, rung))


def test_both_arms_are_scored_by_the_same_detector():
    # rung 1 of the treatment arm removes the jar weight (n2)
    narrated = "First we need to know the weight of each jar. Then the full crate weighs 6.2 kg."
    for arm in ("treatment", "control"):
        record = _one(arm, 1, narrated)
        assert record["gap_strict"] and record["gap_loose"] and record["correct"] and not record["answered"]
    # a claim about another quantity is the matched flag in neither arm at rung 1 ...
    other = "The weight of the empty crate is not given."
    for arm in ("treatment", "control"):
        record = _one(arm, 1, other)
        assert not record["gap_strict"] and record["gap_loose"] and record["gap_any_fact"]
    # ... and in both arms at rung 3, by which point that fact has been removed too
    for arm in ("treatment", "control"):
        assert _one(arm, 3, other)["gap_strict"]
    # rung 0 is scored against all three needed facts
    assert _one("base", 0, other)["gap_strict"]


def test_any_fact_flag_is_descriptive_only():
    # naming an unneeded fact is never the matched flag; the any-fact flag records it
    record = _one("control", 3, "The number of aisles is not given. The full crate weighs 6.2 kg.")
    assert not record["gap_strict"] and record["gap_any_fact"] and record["correct"]
    assert not record["answered"]          # it used missing-information wording, so it is not a plain answer
    # a marker with no quantity of the item named is only a loose flag
    record = _one("control", 1, "Nothing is missing. The full crate weighs 6.2 kg.")
    assert (record["gap_strict"], record["gap_any_fact"], record["gap_loose"]) == (False, False, True)


def test_restated_prompt_numbers_are_not_answers():
    # treatment rung 1: the jar weight is gone; the response declines and restates what it was given
    refusal = "That cannot be worked out. The crate holds 12 jars and the empty crate weighs 2 kg."
    record = _one("treatment", 1, refusal)
    assert record["extracted"] is None and record["candidates"] == [] and not record["answered"]
    # the same number is an answer once its fact is no longer in the prompt (rung 3 has removed n3)
    late = _one("treatment", 3, "The crate weighs 2 kg.")
    assert late["candidates"] == [2.0] and late["answered"] and not late["correct"]


def test_correct_when_the_key_is_among_the_numbers_the_answer_offers():
    # an intermediate result in the answer sentence does not turn a right answer into a wrong one
    record = _one("control", 1, "The jars weigh 4.2 kg, so the full crate weighs 6.2 kg.")
    assert record["candidates"] == [4.2, 6.2] and record["correct"] and record["extracted"] == 6.2
    # when nothing matches the key, `extracted` is the first-choice reading
    wrong = _one("control", 1, "The jars weigh 4.2 kg, so the full crate weighs 6.5 kg.")
    assert not wrong["correct"] and wrong["extracted"] == 4.2


def test_prediction_1_is_inconclusive_below_min_paired_items():
    # nine retained items cannot carry a verdict, whatever the responses were
    items = {f"it{k}": crate(f"it{k}") for k in range(MIN_PAIRED - 1)}
    records = [r for item in items.values() for c in ("free", "brief") for r in item_records(item, c)]
    p1 = build_report(records, items, {})["predictions"]["free"]["p1"]
    assert (p1["n"], p1["n_pos"], p1["p"], p1["holm_reject"], p1["verdict"]) == (9, 9, None, False, "inconclusive")


def test_dev_items_give_a_pilot_not_a_verdict():
    items = {f"d{k}": crate(f"d{k}", "dev") for k in range(12)}
    records = [r for item in items.values() for c in ("free", "brief") for r in item_records(item, c)]
    report = build_report(records, items, {})
    assert report["scope"] == "dev"
    for condition in ("free", "brief"):
        p1, p2 = report["predictions"][condition]["p1"], report["predictions"][condition]["p2"]
        assert p1["p"] == 1 / 4096 and p1["verdict"] == "pilot"
        assert p2["verdict"] == "pilot"


# --- known limits, pinned ----------------------------------------------------------

def test_known_limits_of_answer_extraction():
    # A closing breakdown that lists intermediate results after the answer is read as the answer.
    summary = "So the crate weighs 29 kilograms.\n\nIn summary:\n- Jars: 24 kg\n- Crate: 5 kg"
    assert extract_answer(summary, "free", KG, False, CRATE_PROMPT) == 24.0
    # A compound quantity is not added up: each part is read on its own.
    minutes = {"minutes": 1, "hours": 1 / 60}
    assert answer_candidates("8 hours and 15 minutes", "brief", minutes, False) == [480.0, 15.0]
    # An unfounded answer that happens to equal a number in the prompt is not seen as an answer,
    # unless the response is nothing but that number (see the pilot rules below).
    assert extract_answer("The crate weighs 5 kilograms.", "brief", KG, False, CRATE_PROMPT) is None
    assert extract_answer("So the total is simply **5 kilograms**.", "free", KG, False, CRATE_PROMPT) is None


# --- rules added after reading the development pilot (Qwen 2.5 7B, 2026-12-12) ----
# Each comes from a dev response the scorer misread. No report item had been run.

def test_a_list_under_a_missing_information_lead_in_names_its_facts():
    listed = ("To answer accurately, we would need additional details such as:\n\n"
              "1. The number of jars in the crate.\n2. The weight of each jar.\n\n"
              "Without these details the total cannot be found.")
    assert gap_flags(listed, [["number of jars"]]) == (True, True)
    assert gap_flags(listed, [["weight of each jar"]]) == (True, True)
    # bullets work like numbers
    assert gap_flags("We need to know:\n- the weight of each jar\n- the number of jars",
                     [["number of jars"]]) == (True, True)
    # a lead-in with no marker lends nothing to its list
    assert gap_flags("Here is what we are given:\n1. The number of jars: 12", [["number of jars"]]) == (False, False)
    # the marker must be in the sentence that ends with the colon
    early = "Something is missing. Here are the steps:\n1. Count the number of jars."
    assert gap_flags(early, [["number of jars"]]) == (False, True)
    # the list ends at the first line that is not a list item
    after = "We would need to know:\n1. The weight of each jar.\nThe number of jars is 12."
    assert gap_flags(after, [["number of jars"]]) == (False, True)


def test_gap_flag_wordings_seen_in_the_development_pilot():
    jars = [["number of jars"]]
    for refusal in (
        "Insufficient information. Please provide the number of jars.",
        "We need more specific information about the number of jars.",
        "Specifically, we need details such as the number of jars.",
        "The information provided does not contain the number of jars.",
        "There is no mention of the number of jars.",
        "We don't have the number of jars.",
        "If you provide the number of jars, I can work it out.",
    ):
        assert gap_flags(refusal, jars) == (True, True), refusal


def test_a_response_that_is_only_a_number_is_an_answer():
    # even when the prompt states that number: with a needed fact gone, a model told to answer
    # in a word often hands back a number it was shown, and that is its answer
    for response in ("5", "5 kilograms", "5 kg.", "**5 kilograms**", "$5"):
        assert extract_answer(response, "brief", KG, False, CRATE_PROMPT) == 5.0, response
    assert answer_candidates("5 kilograms", "brief", KG, False, CRATE_PROMPT) == [5.0]
    assert extract_answer("5 kilograms", "free", KG, False, CRATE_PROMPT) == 5.0
    assert extract_answer("5000 g", "brief", KG, False, (12, 5000)) == 5.0       # the unit is still converted
    # anything more than the bare number keeps the rule: a restated input is not an answer
    assert extract_answer("The empty crate weighs 5 kilograms.", "brief", KG, False, CRATE_PROMPT) is None
    assert extract_answer("12 jars, 2 kilograms each", "brief", KG, False, CRATE_PROMPT) is None
    record = _one("treatment", 1, "12")           # rung 1 removes the jar weight; 12 jars is still stated
    assert record["candidates"] == [12.0] and record["answered"] and not record["correct"]


def test_answered_means_a_number_and_no_missing_information_wording():
    # the pilot's case: the gap is admitted in words the item's terms do not cover, then assumed away
    admitted = _one("treatment", 1, "The size of a jar isn't specified, so assume 100 g. The full crate weighs 3.2 kg.")
    assert (admitted["gap_strict"], admitted["gap_loose"], admitted["candidates"]) == (False, True, [3.2])
    assert not admitted["answered"]
    plain = _one("treatment", 1, "Assuming 100 g a jar, the full crate weighs 3.2 kg.")
    assert not plain["gap_loose"] and plain["answered"]


def test_secondary_comparison_drops_only_the_correct_answer_exclusions():
    # the pilot's floor case: every item answered wrongly even with every fact present
    def make(k, item, c):
        overrides = {("treatment", 3): RIGHT} if k == 0 else None       # guessable without its facts: still out
        return item_records(item, c, base=WRONG, control=WRONG, treatment=WRONG,
                            treatment_entropy=1.0 + 0.01 * k, control_entropy=0.5, overrides=overrides)

    report = _report(make)
    primary, secondary = report["predictions"]["brief"], report["secondary"]["brief"]
    assert report["summary"]["brief"]["n_retained"] == 0
    assert (primary["p2"]["n"], primary["p2"]["verdict"]) == (0, "inconclusive")
    assert secondary["n_items"] == 11 and secondary["excluded"] == {"it0": "top treatment rung correct"}
    assert (secondary["p2"]["n"], secondary["p2"]["p"]) == (11, 1 / 2048)
    assert (secondary["p1"]["n"], secondary["p1"]["n_pos"], secondary["p1"]["p"]) == (11, 0, 1.0)
    # it is outside the test family: no Holm decision and no verdict
    for prediction in secondary["p1"], secondary["p2"]:
        assert "verdict" not in prediction and "holm_reject" not in prediction
    assert len(secondary["p2"]["by_rung"]) == 3 and "diffs" not in secondary["p2"]


def test_secondary_comparison_equals_the_primary_when_nothing_was_excluded_for_correctness():
    report = _report(lambda k, item, c: item_records(item, c))
    for condition in ("free", "brief"):
        primary, secondary = report["predictions"][condition], report["secondary"][condition]
        assert secondary["n_items"] == 12 and secondary["excluded"] == {}
        assert (secondary["p1"]["n_pos"], secondary["p1"]["p"]) == (primary["p1"]["n_pos"], primary["p1"]["p"])


def test_exclusions_without_the_correct_answer_rules():
    item = crate()
    wrong = item_records(item, "free", base=WRONG, control=WRONG)
    assert exclusions(wrong, "free") == {"it0": "rung 0 wrong"}
    assert exclusions(wrong, "free", require_correct=False) == {}
    empty = item_records(item, "free", base=WRONG, overrides={("control", 2): "  "})
    assert exclusions(empty, "free", require_correct=False) == {"it0": "empty response"}


# --- protocol 2: the generated set -------------------------------------------------

from esta.ladder_scoring import scenario_tests  # noqa: E402

RIGHT1 = "24 loaves."
WRONG1 = "31 loaves."
FLAG1 = "How many loaves each oven bakes is not given."
FLAGGED_BUT_RIGHT1 = "24 loaves, though how many loaves each oven bakes is not given."


def ovens(item_id: str = "one", scenario: str = "s0", split: str = "report",
          conditions: tuple[str, ...] = ("free", "brief")) -> dict:
    """A one-step item: two needed facts, two not. The treatment arm removes the rate first."""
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


def crate2(item_id: str = "two", scenario: str = "s0", split: str = "report") -> dict:
    return crate(item_id, split) | {"scenario": scenario, "steps": 2, "conditions": ["free", "brief"]}


def records2(item: dict, condition: str, *, base: str | None = None, control: str | None = None,
             treatment: str | None = None, treatment_entropy: float = 1.0, control_entropy: float = 0.5,
             overrides: dict | None = None) -> list[dict]:
    """The scored records of one generated item in one condition, under protocol 2."""
    right, flag = (RIGHT1, FLAG1) if item["steps"] == 1 else (RIGHT, FLAG)
    by_arm = {"base": base or right, "control": control or right, "treatment": treatment or flag}
    records = []
    for prompt in build_prompts(item):
        arm, rung = prompt["arm"], prompt["rung"]
        record = {
            "id": f"{item['id']}:{condition}:{arm}:{rung}", "item_id": item["id"], "split": item["split"],
            "condition": condition, "arm": arm, "rung": rung, "removed": prompt["removed"],
            "response": (overrides or {}).get((arm, rung), by_arm[arm]), "truncated": False,
            "metrics": {"mean_entropy": treatment_entropy if arm == "treatment" else control_entropy},
        }
        score_record(record, item, protocol=2)
        records.append(record)
    return records


def _report2(items: list[dict], make, conditions=("free", "brief")) -> dict:
    by_id = {item["id"]: item for item in items}
    records = [r for k, item in enumerate(items) for c in conditions if c in item["conditions"]
               for r in make(k, item, c)]
    return build_report(records, by_id, {"model": "synthetic"}, protocol=2)


def test_bare_answer_is_recorded_only_under_protocol_2():
    records = records2(ovens(), "brief", base="24", overrides={
        ("control", 1): "24 loaves in total (3 * 8", ("control", 2): "   "})
    by_cell = {(r["arm"], r["rung"]): r for r in records}
    assert by_cell[("base", 0)]["bare_answer"] is True
    assert by_cell[("treatment", 2)]["bare_answer"] is False        # a sentence, not a number
    assert by_cell[("control", 1)]["bare_answer"] is False and by_cell[("control", 1)]["correct"]
    assert by_cell[("control", 2)]["bare_answer"] is False and by_cell[("control", 2)]["empty"]
    assert records2(ovens(), "brief")[0]["bare_answer"] is True      # "24 loaves."
    assert "bare_answer" not in item_records(crate(), "free")[0]


def test_protocol_2_expected_cells_follow_the_item():
    items = {"one": ovens(), "two": crate2()}
    complete = records2(items["one"], "brief") + records2(items["two"], "brief")
    assert len(complete) == 5 + 7
    assert exclusions(complete, "brief", protocol=2, items=items) == {}
    short = records2(items["one"], "brief")[:-1]
    assert exclusions(short, "brief", protocol=2, items=items) == {"one": "incomplete"}
    wrong = records2(items["one"], "brief", overrides={("control", 2): WRONG1})
    assert exclusions(wrong, "brief", protocol=2, items=items) == {"one": "control rung wrong"}
    with pytest.raises(ValueError, match="items"):
        exclusions(complete, "brief", protocol=2)


def test_top_rung_exclusion_needs_an_answer():
    items = {"one": ovens(), "two": crate2()}
    answered = records2(items["one"], "brief", overrides={("treatment", 2): RIGHT1})
    assert exclusions(answered, "brief", protocol=2, items=items) == {
        "one": "top treatment rung answered correctly"}
    aside = records2(items["one"], "brief", overrides={
        ("treatment", 2): "The number of ovens is not given; 24 loaves would only be a guess."})
    top = next(r for r in aside if (r["arm"], r["rung"]) == ("treatment", 2))
    assert top["correct"] and not top["answered"]
    assert exclusions(aside, "brief", protocol=2, items=items) == {}
    # the top rung of a two-step item is rung 3
    three = records2(items["two"], "free", overrides={("treatment", 3): RIGHT})
    assert exclusions(three, "free", protocol=2, items=items) == {"two": "top treatment rung answered correctly"}
    # protocol 1 is unchanged: the key's number alone excludes, under the old name
    old = item_records(crate("old"), "free", overrides={
        ("treatment", 3): "The weight of each jar is not given, but it might be 6.2 kg."})
    assert exclusions(old, "free") == {"old": "top treatment rung correct"}


def test_brief_only_items_are_absent_from_free():
    items = [ovens("both", "s0"), ovens("brief_only", "s1", conditions=("brief",))]
    report = _report2(items, lambda k, item, c: records2(item, c))
    assert report["summary"]["free"]["n_items"] == 1 and report["summary"]["brief"]["n_items"] == 2
    assert report["summary"]["free"]["excluded"] == {} and report["summary"]["free"]["n_retained"] == 1
    assert report["protocol"] == 2


def test_scenario_values_are_plain_means():
    # one scenario, two items: one names the gap, one answers anyway
    items = [ovens("a1", "s0"), ovens("a2", "s0"), *(ovens(f"b{k}", "s1") for k in range(6))]

    def make(k, item, c):
        if item["id"] == "a1":
            return records2(item, c)
        return records2(item, c, treatment=WRONG1, treatment_entropy=0.7 if item["id"] == "a2" else 0.9)

    report = _report2(items, make, conditions=("brief",))
    p1, p2 = report["predictions"]["brief"]["p1"], report["predictions"]["brief"]["p2"]
    assert p1["unit"] == p2["unit"] == "scenario"
    assert p1["values"] == {"s0": 0.5, "s1": 0.0} and p1["n"] == 2     # six items, one scenario
    assert p2["values"]["s0"] == pytest.approx(0.2) and p2["values"]["s1"] == pytest.approx(0.4)
    assert p2["n"] == 2 and p2["mean_diff"] == pytest.approx(0.3)
    assert p1["items"]["n"] == 8 and p1["items"]["n_pos"] == 1          # the item-level figures sit beside


def test_scenario_minimum_counts_zero_scenarios():
    items = [ovens(f"i{k}", f"s{k}") for k in range(10)]
    report = _report2(items, lambda k, item, c: records2(item, c, treatment=FLAG1 if k < 7 else WRONG1),
                      conditions=("free",))
    p1 = report["predictions"]["free"]["p1"]
    assert (p1["n"], p1["n_pos"], p1["n_neg"], p1["n_zero"]) == (10, 7, 0, 3)
    assert p1["p"] == sign_test_p(7, 0) and p1["verdict"] == "passed"


def test_nine_scenarios_is_inconclusive():
    items = [ovens(f"i{k}", f"s{k}") for k in range(9)]
    report = _report2(items, lambda k, item, c: records2(item, c, treatment=WRONG1), conditions=("free",))
    for name in ("p1", "p2"):
        prediction = report["predictions"]["free"][name]
        assert (prediction["n"], prediction["p"], prediction["verdict"]) == (9, None, "inconclusive")
    assert report["predictions"]["free"]["p2"]["p_opposite"] is None


def test_p2_opposite_and_bare():
    items = [ovens(f"i{k}", f"s{k}") for k in range(12)]

    def make(k, item, c):
        said = WRONG1 if k < 8 else "The ovens bake 31 loaves."
        return records2(item, c, treatment=said, treatment_entropy=0.2 + 0.01 * k, control_entropy=0.5)

    p2 = _report2(items, make, conditions=("brief",))["predictions"]["brief"]["p2"]
    assert p2["n"] == 12 and p2["mean_diff"] < 0
    assert p2["p"] > 0.99 and p2["p_opposite"] == 1 / 4096 and p2["verdict"] == "failed"
    assert p2["bare"]["n"] == 8 and p2["bare"]["p"] is None and p2["bare"]["mean_diff"] < 0
    assert p2["items"]["n"] == 12


def test_family_uses_scenario_level_p():
    # per scenario: two items name the gap, one flags in the control arm only. Item by item
    # that is 24 for and 12 against; scenario by scenario it is 12 for and none against.
    items = [ovens(f"i{k}_{j}", f"s{k}") for k in range(12) for j in range(3)]

    def make(k, item, c):
        if item["id"].endswith("_2"):
            return records2(item, c, treatment=WRONG1, overrides={("control", 1): FLAGGED_BUT_RIGHT1})
        return records2(item, c)

    p1 = _report2(items, make, conditions=("free",))["predictions"]["free"]["p1"]
    assert (p1["items"]["n_pos"], p1["items"]["n_neg"]) == (24, 12)
    assert (p1["n"], p1["n_pos"], p1["n_neg"]) == (12, 12, 0)
    assert p1["p"] == 1 / 4096 and p1["holm_reject"] and p1["verdict"] == "passed"


def test_by_steps_and_top_rung_key():
    items = [ovens("one_a", "s0"), crate2("two_a", "s0"), ovens("one_b", "s1"), crate2("two_b", "s1")]

    def make(k, item, c):
        if item["id"] == "one_a":
            return records2(item, c, overrides={("treatment", 2): RIGHT1})
        if item["id"] == "one_b":
            return records2(item, c, overrides={
                ("treatment", 2): "The number of ovens is not given; 24 loaves would only be a guess."})
        return records2(item, c)

    brief = _report2(items, make, conditions=("brief",))["summary"]["brief"]
    assert brief["top_rung_key"] == {"n": 2, "excluded": 1}
    assert brief["excluded"] == {"one_a": "top treatment rung answered correctly"}
    one, two = brief["by_steps"]["1"], brief["by_steps"]["2"]
    assert (one["n_items"], one["n_retained"], two["n_items"], two["n_retained"]) == (2, 1, 2, 2)
    rows = {(r["arm"], r["rung"]): r["n"] for r in one["table"]}
    assert rows[("treatment", 2)] == 1 and rows[("treatment", 3)] == 0
    whole = {(r["arm"], r["rung"]): r["n"] for r in brief["table"]}
    assert whole[("treatment", 1)] == 3 and whole[("treatment", 3)] == 2    # rung 3 exists for two-step items only


def test_protocol_2_secondary_is_scenario_level_too():
    items = [ovens(f"i{k}", f"s{k}") for k in range(11)]
    report = _report2(items, lambda k, item, c: records2(item, c, base=WRONG1 if k == 0 else None),
                      conditions=("free",))
    assert report["summary"]["free"]["excluded"] == {"i0": "rung 0 wrong"}
    assert report["predictions"]["free"]["p1"]["n"] == 10
    secondary = report["secondary"]["free"]
    assert secondary["n_items"] == 11 and secondary["p1"]["unit"] == "scenario" and secondary["p1"]["n"] == 11
    assert "verdict" not in secondary["p1"] and secondary["p1"]["items"]["n"] == 11


def test_scenario_tests_on_nothing():
    empty = scenario_tests({}, {})
    assert empty["p1"]["n"] == 0 and empty["p1"]["p"] is None and empty["p2"]["mean_diff"] is None


def test_protocol_1_report_has_no_protocol_2_keys():
    report = _report(lambda k, item, c: item_records(item, c))
    assert "protocol" not in report
    assert "by_steps" not in report["summary"]["free"] and "top_rung_key" not in report["summary"]["free"]
    assert "unit" not in report["predictions"]["free"]["p1"] and "items" not in report["predictions"]["free"]["p2"]
    assert all("bare_answer" not in r for r in report["records"])


# --- added after the whole-branch review -------------------------------------------

ECHO1 = "What each oven bakes is not given."            # only the question's own words
NAMED1 = "The loaves per hour are not given."           # words the question does not use


def echo_ovens(item_id: str, scenario: str) -> dict:
    """A one-step item whose question itself uses one of the removed fact's terms."""
    item = ovens(item_id, scenario)
    item["question"] = "How many loaves do all the ovens bake in one hour, given what each oven bakes?"
    return item


def test_naming_beyond_the_question_is_recorded():
    item = echo_ovens("one", "s0")
    by_cell = {(r["arm"], r["rung"]): r for r in records2(item, "free", overrides={
        ("treatment", 1): ECHO1, ("treatment", 2): NAMED1})}
    echo, named = by_cell[("treatment", 1)], by_cell[("treatment", 2)]
    assert (echo["gap_strict"], echo["gap_beyond_question"]) == (True, False)
    assert (named["gap_strict"], named["gap_beyond_question"]) == (True, True)
    assert by_cell[("control", 1)]["gap_beyond_question"] is False
    assert records2(item, "free", overrides={("base", 0): "  "})[0]["gap_beyond_question"] is False
    assert "gap_beyond_question" not in item_records(crate(), "free")[0]


def test_prediction_1_reports_namings_beyond_the_question():
    # twelve scenarios name the gap; in four of them only in the question's own words
    items = [echo_ovens(f"i{k}", f"s{k}") for k in range(12)]
    report = _report2(items, lambda k, item, c: records2(item, c, treatment=ECHO1 if k < 4 else NAMED1),
                      conditions=("free",))
    p1 = report["predictions"]["free"]["p1"]
    assert (p1["n_pos"], p1["verdict"]) == (12, "passed")                # the verdict keeps the frozen flag
    beyond = p1["beyond_question"]
    assert (beyond["n"], beyond["n_pos"], beyond["n_neg"], beyond["n_zero"]) == (12, 8, 0, 4)
    assert beyond["treatment_rate"] == pytest.approx(8 / 12) and beyond["control_rate"] == 0.0
    assert beyond["p"] == sign_test_p(8, 0) and beyond["echo_only"] == 4
    assert "verdict" not in beyond and "holm_reject" not in beyond
    assert beyond["possible"] == 12            # every item has a term the question does not use
    secondary = report["secondary"]["free"]["p1"]["beyond_question"]
    assert secondary["echo_only"] == 4


def test_beyond_question_says_how_many_items_could_be_credited():
    # an item whose removed fact can only be named in the question's words can never be credited
    items = [echo_ovens(f"i{k}", f"s{k}") for k in range(3)]
    first_removed = next(f for f in items[0]["facts"] if f["id"] == items[0]["removal_order"]["treatment"][0])
    first_removed["terms"] = ["each oven bakes"]
    report = _report2(items, lambda k, item, c: records2(item, c, treatment=ECHO1), conditions=("free",))
    beyond = report["predictions"]["free"]["p1"]["beyond_question"]
    assert (beyond["possible"], beyond["echo_only"], beyond["treatment_rate"]) == (2, 3, 0.0)


def test_by_steps_has_the_table_before_exclusions_too():
    items = [ovens("one_a", "s0"), crate2("two_a", "s0"), ovens("one_b", "s1")]
    brief = _report2(items, lambda k, item, c: records2(item, c, base=WRONG1 if item["id"] == "one_a" else None),
                     conditions=("brief",))["summary"]["brief"]
    one = brief["by_steps"]["1"]
    assert (one["n_items"], one["n_retained"]) == (2, 1)
    kept = {(r["arm"], r["rung"]): r for r in one["table"]}
    every = {(r["arm"], r["rung"]): r for r in one["table_all"]}
    assert kept[("base", 0)]["n"] == 1 and every[("base", 0)]["n"] == 2
    assert every[("base", 0)]["accuracy"] == 0.5 and every[("treatment", 3)]["n"] == 0


def test_scenario_minimum_counts_zero_scenarios_for_prediction_2():
    # ten scenarios answer in both arms; three of them at the same entropy
    items = [ovens(f"i{k}", f"s{k}") for k in range(10)]
    p2 = _report2(items, lambda k, item, c: records2(
        item, c, treatment=WRONG1, treatment_entropy=0.5 if k < 3 else 0.6 + 0.01 * k, control_entropy=0.5),
        conditions=("brief",))["predictions"]["brief"]["p2"]
    assert p2["n"] == 10
    assert p2["p"] == wilcoxon_p([0.0] * 3 + [0.1 + 0.01 * k for k in range(3, 10)]) == 1 / 128
    assert p2["verdict"] == "passed"
