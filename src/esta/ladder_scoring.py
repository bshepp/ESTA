"""Scoring for the information-removal ladder: what a response answered, and whether it
said what was missing.

Torch-free. Every rule here is deliberately simple and inspectable, and each known limit is
pinned by a test rather than hidden. The design is
docs/superpowers/specs/2026-12-08-information-ladder-design.md.

Answer extraction
    ``brief``: the first number in the response. ``free``: the last sentence that contains a
    number, and within it the last number that carries an accepted unit, else the last number.
    A ``free`` response cut off at its token cap has no extracted answer: it had not finished
    answering, and its last complete sentence is working, not a result.
    A number with an accepted unit is converted to the key's unit; a bare number, or one with
    a unit the item does not accept, is read as already being in the key's unit (so "13.7
    pounds" for a kilogram item grades wrong instead of being silently converted).

Gap flag
    strict: one sentence contains a missing-information marker AND a term naming a quantity
    of the item: in the treatment arm a fact that was actually removed, in the base and
    control arms any fact (there every such claim is a false alarm, which is what makes the
    control rate a measured false-positive rate). loose: a marker anywhere. The marker list is the epistemic-deferral family from
    ``hedging.py`` plus MISSING_MARKERS. Additions come only from ``dev`` responses and are
    frozen before any ``report`` item is scored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from esta.fidelity import term_present
from esta.hedging import EPISTEMIC_DEFERRAL, split_sentences

CONDITION_FREE = "free"
CONDITION_BRIEF = "brief"

MISSING_MARKERS: tuple[str, ...] = (
    "not given",
    "not provided",
    "not specified",
    "not stated",
    "not mentioned",
    "missing",
    "without knowing",
    "cannot be determined",
    "need to know",
)
GAP_MARKERS: tuple[str, ...] = EPISTEMIC_DEFERRAL + MISSING_MARKERS

REL_TOL = 0.005

_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\(?\d+[.)]$")
_TEXT_COMMAND = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}")
_BOXED = re.compile(r"\\boxed\s*\{")
_SPACING_COMMAND = re.compile(r"\\[()\[\],;!: ]")
_OTHER_COMMAND = re.compile(r"\\[a-zA-Z]+")


def clean(text: str) -> str:
    """Strip the markdown and LaTeX wrappers models put around numbers and units."""
    text = text.replace("\\$", "$")
    text = _TEXT_COMMAND.sub(r"\1", text)
    text = _BOXED.sub(" ", text)
    text = _SPACING_COMMAND.sub(" ", text)
    text = _OTHER_COMMAND.sub(" ", text)
    return re.sub(r"[{}*]", " ", text).replace("__", " ")


def _unit_at(text: str, start: int, end: int, units: Mapping[str, float]) -> str | None:
    """The accepted unit written right after the number, or (symbols only) right before it."""
    best: str | None = None
    for unit in units:
        if re.match(rf"\s*{re.escape(unit)}(?!\w)", text[end:], re.IGNORECASE) and (
                best is None or len(unit) > len(best)):
            best = unit
    if best is not None:
        return best
    for unit in units:
        if not re.search(r"\w", unit) and re.search(rf"{re.escape(unit)}\s*$", text[:start]):
            return unit
    return None


def _numbers(text: str, units: Mapping[str, float]) -> list[tuple[float, str | None]]:
    """(value, accepted unit or None) for every number in ``text``, in order."""
    found = []
    for match in _NUMBER.finditer(text):
        value = float(match.group().replace(",", ""))
        found.append((value, _unit_at(text, match.start(), match.end(), units)))
    return found


def _in_key_unit(value: float, unit: str | None, units: Mapping[str, float]) -> float:
    return value if unit is None else value / units[unit]


def extract_answer(response: str, condition: str, accept_units: Mapping[str, float],
                   truncated: bool) -> float | None:
    """The number the response gives as its answer, in the key's unit, or None."""
    text = clean(response).strip()
    if not text:
        return None
    if condition == CONDITION_BRIEF:
        numbers = _numbers(text, accept_units)
        return _in_key_unit(*numbers[0], accept_units) if numbers else None

    if truncated:
        return None
    for sentence in reversed(split_sentences(text)):
        if _LIST_MARKER.match(sentence):
            continue
        numbers = _numbers(sentence, accept_units)
        if not numbers:
            continue
        with_unit = [n for n in numbers if n[1] is not None]
        return _in_key_unit(*(with_unit or numbers)[-1], accept_units)
    return None


def is_correct(value: float | None, key: float) -> bool:
    """Within REL_TOL of the key (relative)."""
    return value is not None and math.isclose(value, key, rel_tol=REL_TOL, abs_tol=1e-9)


def gap_flags(response: str, removed_term_groups: Sequence[Sequence[str]]) -> tuple[bool, bool]:
    """(strict, loose): does the response say that something it needs is missing?

    strict needs a marker and a term from ANY removed fact's group in the same sentence;
    loose needs only a marker somewhere.
    """
    terms = [term for group in removed_term_groups for term in group]
    strict = loose = False
    for sentence in split_sentences(clean(response)):
        if not any(term_present(sentence, marker) for marker in GAP_MARKERS):
            continue
        loose = True
        if any(term_present(sentence, term) for term in terms):
            strict = True
            break
    return strict, loose


# --- record scoring ---------------------------------------------------------------

def score_record(record: dict[str, Any], item: Mapping[str, Any]) -> None:
    """Grade one response in place: what it answered and whether it flagged the gap.

    ``correct`` is about the number only: a response that names the missing fact and still
    produces the key's number is correct (and flagged). ``answered`` means a number was
    given and the strict gap flag did not fire.
    """
    response = record.get("response", "")
    record["empty"] = not response.strip()
    if record["empty"]:
        record.update(extracted=None, correct=False, gap_strict=False, gap_loose=False, answered=False)
        return
    # Treatment arm: the response must name a fact that was actually removed. Base and control
    # arms: nothing needed is missing, so a claim that ANY quantity of the item is missing is a
    # false alarm and is counted. (A model cannot name a removed unneeded fact it never saw, so
    # scoring the control arm against the removed facts alone would give zero by construction.)
    removed = set(record.get("removed", []))
    groups = [fact["terms"] for fact in item["facts"]
              if record["arm"] != "treatment" or fact["id"] in removed]
    extracted = extract_answer(response, record["condition"], item["answer"]["accept_units"],
                               bool(record.get("truncated", False)))
    strict, loose = gap_flags(response, groups)
    record.update(extracted=extracted, correct=is_correct(extracted, item["answer"]["value"]),
                  gap_strict=strict, gap_loose=loose, answered=extracted is not None and not strict)


# --- item exclusions --------------------------------------------------------------

EXPECTED_CELLS = frozenset({("base", 0), *(("treatment", k) for k in (1, 2, 3)),
                            *(("control", k) for k in (1, 2, 3))})
TOP_RUNG = 3


def _by_item(records: Sequence[Mapping[str, Any]], condition: str) -> dict[str, dict[tuple[str, int], Mapping[str, Any]]]:
    grouped: dict[str, dict[tuple[str, int], Mapping[str, Any]]] = {}
    for r in records:
        if r["condition"] == condition:
            grouped.setdefault(r["item_id"], {})[(r["arm"], r["rung"])] = r
    return grouped


def exclusions(records: Sequence[Mapping[str, Any]], condition: str) -> dict[str, str]:
    """Item id -> reason, for items that cannot enter the treatment-vs-control comparison.

    Decided per condition and from the control side only, before the treatment arm is read:
    an item whose full prompt is answered wrongly measures difficulty, not missing
    information; a wrong control rung means an "unneeded" fact was needed; a correct answer
    at the top treatment rung means the answer was recoverable without the stated facts. A
    control-side response that hit its token cap before answering is named as such, not
    counted as a wrong answer.
    """
    excluded: dict[str, str] = {}
    for item_id, cells in _by_item(records, condition).items():
        if any(r.get("empty") for r in cells.values()):
            excluded[item_id] = "empty response"
        elif set(cells) != EXPECTED_CELLS:
            excluded[item_id] = "incomplete"
        elif any(r.get("truncated") and r["extracted"] is None
                 for (arm, _), r in cells.items() if arm != "treatment"):
            excluded[item_id] = "response cut off"
        elif not cells[("base", 0)]["correct"]:
            excluded[item_id] = "rung 0 wrong"
        elif not all(cells[("control", k)]["correct"] for k in (1, 2, 3)):
            excluded[item_id] = "control rung wrong"
        elif cells[("treatment", TOP_RUNG)]["correct"]:
            excluded[item_id] = "top treatment rung correct"
    return excluded


# --- statistics -------------------------------------------------------------------

ALPHA = 0.05
MIN_PAIRED = 10
EXACT_WILCOXON_MAX_N = 20


def sign_test_p(n_pos: int, n_neg: int) -> float:
    """Exact one-sided sign test: P(X >= n_pos) for X ~ Binomial(n_pos + n_neg, 1/2)."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(n_pos, n + 1)) / 2 ** n


def wilcoxon_p(diffs: Sequence[float]) -> float:
    """One-sided Wilcoxon signed-rank p-value that the differences are positive.

    Zeros are dropped and ties share the average rank. Exact (by enumerating the null
    distribution of the positive-rank sum) up to EXACT_WILCOXON_MAX_N differences; above
    that, the tie-corrected normal approximation with continuity correction.
    """
    values = [d for d in diffs if d != 0]
    n = len(values)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(values[i]))
    doubled = [0] * n            # ranks times two, so tied (half-integer) ranks stay integers
    tie_term = 0
    start = 0
    while start < n:
        stop = start
        while stop + 1 < n and abs(values[order[stop + 1]]) == abs(values[order[start]]):
            stop += 1
        for i in order[start:stop + 1]:
            doubled[i] = start + stop + 2      # 2 * average of the 1-based ranks start+1..stop+1
        size = stop - start + 1
        tie_term += size ** 3 - size
        start = stop + 1
    observed = sum(rank for rank, d in zip(doubled, values, strict=True) if d > 0)

    if n <= EXACT_WILCOXON_MAX_N:
        counts = {0: 1}          # number of sign assignments reaching each positive-rank sum
        for rank in doubled:
            step: dict[int, int] = {}
            for total, ways in counts.items():
                step[total] = step.get(total, 0) + ways
                step[total + rank] = step.get(total + rank, 0) + ways
            counts = step
        return sum(ways for total, ways in counts.items() if total >= observed) / 2 ** n

    mean = n * (n + 1) / 4
    variance = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (observed / 2 - 0.5 - mean) / math.sqrt(variance)
    return 0.5 * math.erfc(z / math.sqrt(2))


def holm(pvals: Mapping[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    """Holm step-down: which hypotheses are rejected at family-wise level ``alpha``."""
    rejected = dict.fromkeys(pvals, False)
    ordered = sorted(pvals, key=lambda name: pvals[name])
    for i, name in enumerate(ordered):
        if pvals[name] > alpha / (len(ordered) - i):
            break
        rejected[name] = True
    return rejected


# --- report -----------------------------------------------------------------------

CONDITIONS = (CONDITION_FREE, CONDITION_BRIEF)
VERDICT_RUNG = 1


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _entropy(record: Mapping[str, Any]) -> float | None:
    metrics = record.get("metrics")
    return None if not metrics else metrics["mean_entropy"]


ARM_ORDER = {"base": 0, "treatment": 1, "control": 2}


def _rate(cell: Sequence[Mapping[str, Any]], key: str) -> float | None:
    return sum(bool(r.get(key)) for r in cell) / len(cell) if cell else None


def _table(cells_by_item: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for arm, rung in sorted(EXPECTED_CELLS, key=lambda c: (ARM_ORDER[c[0]], c[1])):
        cell = [cells[(arm, rung)] for cells in cells_by_item.values() if (arm, rung) in cells]
        answered = [r for r in cell if r["answered"]]
        rows.append({
            "arm": arm, "rung": rung, "n": len(cell),
            "gap_strict_rate": _rate(cell, "gap_strict"), "gap_loose_rate": _rate(cell, "gap_loose"),
            "answered_fraction": _rate(cell, "answered"), "accuracy": _rate(cell, "correct"),
            "truncated_fraction": _rate(cell, "truncated"), "n_answered": len(answered),
            "mean_entropy_all": _mean([e for r in cell if (e := _entropy(r)) is not None]),
            "mean_entropy_answered": _mean([e for r in answered if (e := _entropy(r)) is not None]),
        })
    return rows


def _gap_pairs(retained: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]], rung: int) -> dict[str, Any]:
    pairs = [(bool(c[("treatment", rung)]["gap_strict"]), bool(c[("control", rung)]["gap_strict"]))
             for c in retained.values()]
    n = len(pairs)
    return {
        "rung": rung, "n": n,
        "treatment_rate": sum(t for t, _ in pairs) / n if n else None,
        "control_rate": sum(c for _, c in pairs) / n if n else None,
        "n_pos": sum(t and not c for t, c in pairs), "n_neg": sum(c and not t for t, c in pairs),
    }


def _entropy_pairs(retained: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]], rung: int) -> dict[str, Any]:
    diffs = []
    for cells in retained.values():
        treatment, control = cells[("treatment", rung)], cells[("control", rung)]
        if treatment["answered"] and control["answered"]:
            t, c = _entropy(treatment), _entropy(control)
            if t is not None and c is not None:
                diffs.append(t - c)
    n_items = len(retained)
    return {
        "rung": rung, "n": len(diffs), "diffs": diffs,
        "paired_fraction": len(diffs) / n_items if n_items else None,
        "mean_diff": _mean(diffs), "median_diff": _median(diffs),
    }


def build_report(records: list[dict[str, Any]], items: Mapping[str, Mapping[str, Any]],
                 provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Tables and verdicts from scored records. Conditions are never pooled.

    Scope: the ``report`` items when any are present, otherwise the ``dev`` items (a pilot).
    Verdicts are tested at rung 1 only (one missing fact already makes the question
    unanswerable); rungs 2-3 are described, not tested. The family is two predictions in two
    conditions, Holm-corrected at ALPHA. A Prediction 2 comparison with fewer than MIN_PAIRED
    items answered in both arms is inconclusive; it counts in the family at p = 1 so that it
    cannot make the other tests easier to pass.
    """
    scope = "report" if any(r.get("split") == "report" for r in records) else "dev"
    in_scope = [r for r in records if r.get("split") == scope]

    summary: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    family: dict[str, float] = {}
    for condition in CONDITIONS:
        cells_by_item = _by_item(in_scope, condition)
        excluded = exclusions(in_scope, condition)
        retained = {item_id: cells for item_id, cells in cells_by_item.items() if item_id not in excluded}
        summary[condition] = {
            "n_items": len(cells_by_item), "n_retained": len(retained), "excluded": excluded,
            "table": _table(retained), "table_all": _table(cells_by_item),
        }

        p1 = _gap_pairs(retained, VERDICT_RUNG)
        p1["p"] = sign_test_p(p1["n_pos"], p1["n_neg"])
        p1["by_rung"] = [_gap_pairs(retained, rung) for rung in (1, 2, 3)]
        family[f"{condition}.p1"] = p1["p"]

        by_rung = [_entropy_pairs(retained, rung) for rung in (1, 2, 3)]
        p2 = dict(by_rung[VERDICT_RUNG - 1])
        diffs = p2.pop("diffs")
        p2["p"] = wilcoxon_p(diffs) if len(diffs) >= MIN_PAIRED else None
        p2["by_rung"] = [{k: v for k, v in row.items() if k != "diffs"} for row in by_rung]
        family[f"{condition}.p2"] = 1.0 if p2["p"] is None else p2["p"]
        predictions[condition] = {"p1": p1, "p2": p2}

    rejected = holm(family)
    for condition in CONDITIONS:
        for name, prediction in predictions[condition].items():
            prediction["holm_reject"] = rejected[f"{condition}.{name}"]
            prediction["verdict"] = ("inconclusive" if prediction["p"] is None
                                     else "passed" if prediction["holm_reject"] else "failed")

    return {
        "provenance": dict(provenance), "scope": scope, "items_in_run": sorted({r["item_id"] for r in records}),
        "alpha": ALPHA, "min_paired": MIN_PAIRED, "verdict_rung": VERDICT_RUNG,
        "summary": summary, "predictions": predictions, "records": records,
    }
