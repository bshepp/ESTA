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


def test_truncated_free_drops_incomplete_last_sentence():
    text = "Total is 6.2 kg. Then adding 35"
    assert extract_answer(text, "free", KG, True) == 6.2
    assert extract_answer(text, "free", KG, False) == 35.0
    # truncated but the text happens to end on a complete sentence: nothing is dropped
    assert extract_answer("Total is 6.2 kg.", "free", KG, True) == 6.2
    # truncated mid-working with no complete numeric sentence left
    assert extract_answer("First multiply 12 by", "free", KG, True) is None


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
