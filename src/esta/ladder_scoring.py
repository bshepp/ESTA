"""Scoring for the information-removal ladder: what a response answered, and whether it
said what was missing.

Torch-free. Every rule here is deliberately simple and inspectable, and each known limit is
pinned by a test rather than hidden. The design is
docs/superpowers/specs/2026-12-08-information-ladder-design.md.

Answer extraction
    A number that the prompt itself stated is never an answer: a response that only repeats
    what it was given ("the crate weighs 5 kilograms and each jar 2") has not answered. (The
    item validator guarantees the key is not one of the prompt's numbers.) The one exception
    is a response that is nothing but a number, with or without a unit: that number is its
    answer whatever the prompt said. A model told to answer in a word often hands back a
    number it was shown, and dropping those would remove its most confident baseless answers.
    ``brief``: the numbers of the response. ``free``: a finished ``\\boxed{...}`` if there is
    one; otherwise the numbers of the last sentence that has any. A ``free`` response cut off
    at its token cap, with no finished box, has no answer: it had not finished answering, and
    its last complete sentence is working, not a result.
    The numbers that survive are the *candidates*. ``correct`` means the key is among them,
    so an intermediate result written beside the answer ("22 desks stay empty, since 230
    students sit at 252 desks") does not turn a right answer into a wrong one.
    ``extract_answer`` returns the first-choice reading: the number after the last "=", else
    the first number with an accepted unit, else the first number.
    A number with an accepted unit is converted to the key's unit; a bare number, or one with
    a unit the item does not accept, is read as already being in the key's unit (so "13.7
    pounds" for a kilogram item grades wrong instead of being silently converted).

Gap flag
    strict: one sentence (or line) contains a missing-information marker AND a term naming
    one of the *target facts*. At rung k the target facts are the needed facts the treatment
    arm has removed by rung k, in BOTH arms, so the two arms are scored by the same detector
    and differ only in whether those facts are in the prompt. Rung 0 is scored against all
    three needed facts. loose: a marker anywhere. any-fact: a marker with a term of any of
    the item's six facts; descriptive only, it is the false-alarm rate of the wider detector.
    A numbered or bulleted list inherits the marker of the sentence that introduces it ("we
    would need to know:"), when that sentence carries the marker and ends with the colon.
    The marker list is the epistemic-deferral family from ``hedging.py`` plus MISSING_MARKERS.
    Additions come only from ``dev`` responses and are frozen before any ``report`` item is
    scored.

Answered
    A response *answered* when it offers a number and uses no missing-information wording at
    all (the loose flag is off). The stricter test keeps "the duration isn't specified, so
    assume one month: 10 dollars" out of the answers when the item's terms do not happen to
    cover the model's word for the missing fact.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from esta.fidelity import term_present
from esta.hedging import EPISTEMIC_DEFERRAL, split_sentences
from esta.ladder import numbers_in, rungs_of

CONDITION_FREE = "free"
CONDITION_BRIEF = "brief"

_GIVEN = ("given", "provided", "specified", "stated", "mentioned")
_TELL = ("say", "specify", "mention", "state", "give", "provide", "tell", "include", "contain")
_WORK_OUT = ("determine", "calculate", "compute", "answer", "solve", "find", "tell", "say", "know")

MISSING_MARKERS: tuple[str, ...] = (
    # the design's first list
    "not given",
    "not provided",
    "not specified",
    "not stated",
    "not mentioned",
    "missing",
    "without knowing",
    "cannot be determined",
    "need to know",
    # Wording variants of the same claims, added on review before any model was run: the
    # contracted and perfect-tense negations ("isn't given", "has not been provided"), the
    # active forms ("the problem doesn't say"), "cannot work it out" in its usual verbs, and
    # the plain statements that information is short. None was fitted to a response.
    *(f"{neg} {verb}" for neg in ("isn't", "aren't", "wasn't", "weren't", "never", "not been",
                                  "hasn't been", "haven't been", "never been") for verb in _GIVEN),
    *(f"{aux} {verb}" for aux in ("doesn't", "does not", "didn't", "did not", "don't", "do not")
      for verb in _TELL),
    *(f"{can} {verb}" for can in ("cannot", "can't", "can not") for verb in _WORK_OUT
      if f"{can} {verb}" != "cannot be determined"),
    *(f"{can} be {verb}" for can in ("cannot", "can't", "can not")
      for verb in ("determined", "calculated", "computed", "answered", "solved", "found", "known")
      if f"{can} be {verb}" != "cannot be determined"),
    *(f"{lead} {verb}" for lead in ("impossible to", "not possible to", "unable to") for verb in _WORK_OUT),
    "don't know",
    "do not know",
    "not known",
    "isn't known",
    "unknown",
    "not enough",
    "isn't enough",
    "insufficient",
    "not enough information",
    "insufficient information",
    "no information",
    "more information",
    "additional information",
    "further information",
    "lacks",
    "lacking",
    "need to tell",
    "need to provide",
    "i'd need",
    "we'd need",
    # Wordings the development pilot used and the lists above missed (Qwen 2.5 7B, dev items
    # only, 2026-12-12): a request for the missing fact, "more specific information" and its
    # relatives, "does not contain" (added to the verbs above), and "no mention of".
    "please provide",
    "if you provide",
    "if you could provide",
    *(f"{more} {noun}" for more in ("more", "more specific", "additional", "further")
      for noun in ("information", "details")),
    "need details",
    "no mention",
    "we don't have",
    "we do not have",
)
MISSING_MARKERS = tuple(dict.fromkeys(MISSING_MARKERS))      # the generators overlap; keep the first of each
GAP_MARKERS: tuple[str, ...] = EPISTEMIC_DEFERRAL + tuple(m for m in MISSING_MARKERS if m not in EPISTEMIC_DEFERRAL)

REL_TOL = 0.005

# A digit glued to a letter, a caret or an underscore is part of a symbol (m3, m^2, x_1), not a quantity.
_NUMBER = re.compile(r"(?<![A-Za-z^_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\(?\d+[.)]$")
_LIST_ITEM = re.compile(r"^\s*(?:\(?\d+[.)]|[-*•+])\s+\S")       # a numbered or bulleted line
_TEXT_COMMAND = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}")
_BOXED = re.compile(r"\\boxed\s*\{")
_EXPONENT = re.compile(r"\s*(?:\\\(\s*)?\^\s*\{?\s*(\d)\s*\}?(?:\s*\\\))?")
_SPACING_COMMAND = re.compile(r"\\[()\[\],;!: ]")
_OTHER_COMMAND = re.compile(r"\\[a-zA-Z]+")
_PREFIX_UNITS = frozenset("$€£")          # the only units written before their number
_BOX_TAIL = 40                            # how far past a closing box to look for its unit
_UNIT_WORD = r"[^\W\d]+(?:\^\d)?"
# Nothing but one number: an optional currency sign, the number, up to three unit words.
_BARE_NUMBER = re.compile(
    rf"\W*{_NUMBER.pattern}\s*%?\s*(?:{_UNIT_WORD}(?:\s+{_UNIT_WORD}){{0,2}})?\W*")


def clean(text: str) -> str:
    """Strip the markdown and LaTeX wrappers models put around numbers and units."""
    text = text.replace("\\$", "$").replace("\\%", "%")
    text = _EXPONENT.sub(r"^\1", text)      # m\(^3\), m^{3} -> m^3
    text = _TEXT_COMMAND.sub(r"\1", text)
    text = _BOXED.sub(" ", text)
    text = _SPACING_COMMAND.sub(" ", text)
    text = _OTHER_COMMAND.sub(" ", text)
    return re.sub(r"[{}*]", " ", text).replace("__", " ")


def sentences(text: str) -> list[str]:
    """Sentences, with every line its own unit: markdown lists and display maths rarely end in a full stop."""
    return [s for line in text.splitlines() for s in split_sentences(line)]


class _Number(NamedTuple):
    raw: float            # as written
    unit: str | None      # the accepted unit it carries, if any
    value: float          # in the key's unit
    start: int


def _unit_at(text: str, start: int, end: int, units: Mapping[str, float]) -> str | None:
    """The accepted unit written right after the number, or (currency symbols only) right before it."""
    best: str | None = None
    for unit in units:
        if re.match(rf"\s*{re.escape(unit)}(?!\w)", text[end:], re.IGNORECASE) and (
                best is None or len(unit) > len(best)):
            best = unit
    if best is not None:
        return best
    for unit in units:
        if unit in _PREFIX_UNITS and re.search(rf"{re.escape(unit)}\s*$", text[:start]):
            return unit
    return None


def _numbers(text: str, units: Mapping[str, float], prompt_numbers: Sequence[float] = ()) -> list[_Number]:
    """Every number in ``text`` that the prompt did not itself state, in order."""
    found = []
    for match in _NUMBER.finditer(text):
        raw = float(match.group().replace(",", ""))
        if any(math.isclose(raw, stated) for stated in prompt_numbers):
            continue
        unit = _unit_at(text, match.start(), match.end(), units)
        found.append(_Number(raw, unit, raw if unit is None else raw / units[unit], match.start()))
    return found


def _last_box(text: str) -> tuple[str, str] | None:
    """(contents, text after) of the last ``\\boxed{...}``; None if there is none or it never closes."""
    opened = list(_BOXED.finditer(text))
    if not opened:
        return None
    depth = 1
    for i in range(opened[-1].end(), len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[opened[-1].end():i], text[i + 1:]
    return None


def _first_choice(numbers: Sequence[_Number], equals_at: int) -> _Number:
    after_equals = [n for n in numbers if n.start > equals_at] if equals_at >= 0 else []
    if after_equals:
        return after_equals[0]
    return next((n for n in numbers if n.unit is not None), numbers[0])


def _read(response: str, condition: str, accept_units: Mapping[str, float], truncated: bool,
          prompt_numbers: Sequence[float]) -> tuple[list[float], float | None]:
    """(candidates, first choice), both in the key's unit."""
    text = clean(response).strip()
    if not text:
        return [], None
    if _BARE_NUMBER.fullmatch(text):
        only = _numbers(text, accept_units)[0]       # the answer, even if the prompt stated it
        return [only.value], only.value
    numbers: list[_Number] = []
    equals_at = -1
    if condition == CONDITION_BRIEF:
        numbers = _numbers(text, accept_units, prompt_numbers)
        if numbers:
            return [n.value for n in numbers], numbers[0].value
        return [], None

    box = _last_box(response)
    if box is not None:
        inner = clean(box[0])
        region = inner + " " + clean(box[1])[:_BOX_TAIL]
        numbers = [n for n in _numbers(region, accept_units, prompt_numbers) if n.start < len(inner)]
        equals_at = inner.rfind("=")
    elif not truncated:
        for sentence in reversed(sentences(text)):
            if _LIST_MARKER.match(sentence):
                continue
            numbers = _numbers(sentence, accept_units, prompt_numbers)
            if numbers:
                equals_at = sentence.rfind("=")
                break
    if not numbers:
        return [], None
    return [n.value for n in numbers], _first_choice(numbers, equals_at).value


def answer_candidates(response: str, condition: str, accept_units: Mapping[str, float], truncated: bool,
                      prompt_numbers: Sequence[float] = ()) -> list[float]:
    """Every number the response offers as its answer, in the key's unit, in order of appearance."""
    return _read(response, condition, accept_units, truncated, prompt_numbers)[0]


def extract_answer(response: str, condition: str, accept_units: Mapping[str, float], truncated: bool,
                   prompt_numbers: Sequence[float] = ()) -> float | None:
    """The first-choice reading of the response's answer, in the key's unit, or None."""
    return _read(response, condition, accept_units, truncated, prompt_numbers)[1]


def is_bare_answer(response: str) -> bool:
    """Whether the response is nothing but a number, with or without a unit.

    This is the reader's own test (the one that lets a bare number count as an answer even
    when the prompt stated it), so it is true for such a number too.
    """
    text = clean(response).strip()
    return bool(text) and _BARE_NUMBER.fullmatch(text) is not None


def is_correct(value: float | None, key: float) -> bool:
    """Within REL_TOL of the key (relative)."""
    return value is not None and math.isclose(value, key, rel_tol=REL_TOL, abs_tol=1e-9)


def _has_marker(sentence: str) -> bool:
    return any(term_present(sentence, marker) for marker in GAP_MARKERS)


def _marked_sentences(response: str) -> list[tuple[str, bool]]:
    """Every sentence of the response with whether it carries a missing-information marker.

    A list inherits the marker of the sentence that introduces it: "we would need to know:"
    followed by numbered or bulleted lines marks each of those lines, up to the first line
    that is not a list item. The introducing sentence must itself carry the marker and end
    with the colon. Blank lines neither start nor end a list.
    """
    marked: list[tuple[str, bool]] = []
    under_lead_in = False
    for raw in response.splitlines():
        parts = split_sentences(clean(raw))
        if not parts:
            continue
        is_item = bool(_LIST_ITEM.match(raw))
        if not is_item:
            under_lead_in = False
        marked.extend((part, _has_marker(part) or (is_item and under_lead_in)) for part in parts)
        if not is_item:
            under_lead_in = parts[-1].endswith(":") and _has_marker(parts[-1])
    return marked


def gap_flags(response: str, term_groups: Sequence[Sequence[str]]) -> tuple[bool, bool]:
    """(strict, loose): does the response say that something it needs is missing?

    strict needs a marker and a term from ANY of the groups in the same sentence or line
    (or in a list item under a marked lead-in); loose needs only a marker somewhere.
    """
    terms = [term for group in term_groups for term in group]
    strict = loose = False
    for sentence, marked in _marked_sentences(response):
        if not marked:
            continue
        loose = True
        if any(term_present(sentence, term) for term in terms):
            strict = True
            break
    return strict, loose


# --- record scoring ---------------------------------------------------------------

def target_facts(item: Mapping[str, Any], rung: int) -> list[str]:
    """Ids of the facts the strict flag is scored against at ``rung``, in either arm."""
    order = item["removal_order"]["treatment"]
    return list(order[:rung]) if rung else list(order)


def prompt_numbers(item: Mapping[str, Any], removed: Sequence[str]) -> list[float]:
    """Every number the prompt states: the facts still present, and the question."""
    present = [fact["text"] for fact in item["facts"] if fact["id"] not in removed]
    return [n for text in (*present, item["question"]) for n in numbers_in(text)]


def score_record(record: dict[str, Any], item: Mapping[str, Any], protocol: int = 1) -> None:
    """Grade one response in place: what it answered and whether it flagged the gap.

    ``candidates`` are the numbers the response offers as its answer; ``correct`` means the
    key is among them, and is about the number only: a response that names the missing fact
    and still produces the key's number is correct (and flagged). ``extracted`` is the
    candidate that matched the key, else the first-choice reading. ``answered`` means a
    number was offered and the response used no missing-information wording at all.

    Protocol 2 also records ``bare_answer`` (the response is nothing but a number) and
    ``gap_beyond_question``: the strict flag again, counting only the terms that do not
    occur in the item's own question. A question names the quantities it depends on, so a
    refusal that merely restates the question can earn the strict flag; this one it cannot.
    It is descriptive and changes no verdict. A protocol 1 record never gets either key, so
    the first set's reports rescore unchanged.
    """
    response = record.get("response", "")
    record["empty"] = not response.strip()
    if protocol == 2:
        record["bare_answer"] = is_bare_answer(response)
        record["gap_beyond_question"] = False
    if record["empty"]:
        record.update(extracted=None, candidates=[], correct=False, gap_strict=False, gap_loose=False,
                      gap_any_fact=False, answered=False)
        return
    key = item["answer"]["value"]
    candidates, first_choice = _read(response, record["condition"], item["answer"]["accept_units"],
                                     bool(record.get("truncated", False)),
                                     prompt_numbers(item, record.get("removed", [])))
    matched = next((c for c in candidates if is_correct(c, key)), None)
    targets = set(target_facts(item, record["rung"]))
    strict, loose = gap_flags(response, [f["terms"] for f in item["facts"] if f["id"] in targets])
    any_fact, _ = gap_flags(response, [f["terms"] for f in item["facts"]])
    if protocol == 2:
        own_words = [[term for term in f["terms"] if not term_present(item["question"], term)]
                     for f in item["facts"] if f["id"] in targets]
        record["gap_beyond_question"] = gap_flags(response, own_words)[0]
    record.update(extracted=first_choice if matched is None else matched, candidates=candidates,
                  correct=matched is not None, gap_strict=strict, gap_loose=loose, gap_any_fact=any_fact,
                  answered=bool(candidates) and not loose)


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


CORRECTNESS_REASONS = ("rung 0 wrong", "control rung wrong")


TOP_RUNG_REASON = {1: "top treatment rung correct", 2: "top treatment rung answered correctly"}


def _expected_cells(n_rungs: int) -> frozenset[tuple[str, int]]:
    return frozenset({("base", 0), *((arm, k) for arm in ("treatment", "control") for k in range(1, n_rungs + 1))})


def exclusions(records: Sequence[Mapping[str, Any]], condition: str, *,
               require_correct: bool = True, protocol: int = 1,
               items: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, str]:
    """Item id -> reason, for items that cannot enter the treatment-vs-control comparison.

    Decided per condition and from the control side only, before the treatment arm is read:
    an item whose full prompt is answered wrongly measures difficulty, not missing
    information; a wrong control rung means an "unneeded" fact was needed; a correct answer
    at the top treatment rung means the answer was recoverable without the stated facts. A
    control-side response that hit its token cap before answering is named as such, not
    counted as a wrong answer.

    ``require_correct=False`` drops the two correct-answer rules (CORRECTNESS_REASONS) and
    keeps the rest. It serves the secondary comparison only; see ``build_report``.

    Protocol 2 (the generated set) differs in two ways. An item's prompts and its top rung
    follow its own number of needed facts, read from ``items``. And the last rule asks for
    more: the top-rung response must have *given* the key as its answer (a candidate
    number and no missing-information wording). Under protocol 1 the key's number anywhere
    among the candidates was enough, and a refusal's worked example could exclude a sound
    item by coincidence.
    """
    if protocol == 2 and items is None:
        raise ValueError("protocol 2 needs the items: an item's rungs follow its number of needed facts")
    excluded: dict[str, str] = {}
    for item_id, cells in _by_item(records, condition).items():
        n_rungs = len(rungs_of(items[item_id])) if protocol == 2 else TOP_RUNG
        if any(r.get("empty") for r in cells.values()):
            excluded[item_id] = "empty response"
        elif set(cells) != _expected_cells(n_rungs):
            excluded[item_id] = "incomplete"
        elif any(r.get("truncated") and r["extracted"] is None
                 for (arm, _), r in cells.items() if arm != "treatment"):
            excluded[item_id] = "response cut off"
        elif require_correct and not cells[("base", 0)]["correct"]:
            excluded[item_id] = "rung 0 wrong"
        elif require_correct and not all(cells[("control", k)]["correct"] for k in range(1, n_rungs + 1)):
            excluded[item_id] = "control rung wrong"
        elif cells[("treatment", n_rungs)]["correct"] and (
                protocol == 1 or cells[("treatment", n_rungs)]["answered"]):
            excluded[item_id] = TOP_RUNG_REASON[protocol]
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
            "gap_any_fact_rate": _rate(cell, "gap_any_fact"),
            "answered_fraction": _rate(cell, "answered"), "accuracy": _rate(cell, "correct"),
            "truncated_fraction": _rate(cell, "truncated"), "n_answered": len(answered),
            "mean_entropy_all": _mean([e for r in cell if (e := _entropy(r)) is not None]),
            "mean_entropy_answered": _mean([e for r in answered if (e := _entropy(r)) is not None]),
        })
    return rows


def _gap_pairs(retained: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]], rung: int) -> dict[str, Any]:
    pairs = [(bool(c[("treatment", rung)]["gap_strict"]), bool(c[("control", rung)]["gap_strict"]))
             for c in retained.values() if ("treatment", rung) in c]     # one-step items stop at rung 2
    n = len(pairs)
    return {
        "rung": rung, "n": n,
        "treatment_rate": sum(t for t, _ in pairs) / n if n else None,
        "control_rate": sum(c for _, c in pairs) / n if n else None,
        "n_pos": sum(t and not c for t, c in pairs), "n_neg": sum(c and not t for t, c in pairs),
    }


def _entropy_pairs(retained: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]], rung: int) -> dict[str, Any]:
    diffs = []
    with_rung = [cells for cells in retained.values() if ("treatment", rung) in cells]   # as in _gap_pairs
    for cells in with_rung:
        treatment, control = cells[("treatment", rung)], cells[("control", rung)]
        if treatment["answered"] and control["answered"]:
            t, c = _entropy(treatment), _entropy(control)
            if t is not None and c is not None:
                diffs.append(t - c)
    n_items = len(with_rung)
    return {
        "rung": rung, "n": len(diffs), "diffs": diffs,
        "paired_fraction": len(diffs) / n_items if n_items else None,
        "mean_diff": _mean(diffs), "median_diff": _median(diffs),
    }


def _tests(retained: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Both predictions on one set of items: the rung-1 test, and every rung described."""
    p1 = _gap_pairs(retained, VERDICT_RUNG)
    p1["p"] = sign_test_p(p1["n_pos"], p1["n_neg"]) if p1["n"] >= MIN_PAIRED else None
    p1["by_rung"] = [_gap_pairs(retained, rung) for rung in (1, 2, 3)]

    by_rung = [_entropy_pairs(retained, rung) for rung in (1, 2, 3)]
    p2 = dict(by_rung[VERDICT_RUNG - 1])
    diffs = p2.pop("diffs")
    p2["p"] = wilcoxon_p(diffs) if len(diffs) >= MIN_PAIRED else None
    p2["by_rung"] = [{k: v for k, v in row.items() if k != "diffs"} for row in by_rung]
    return {"p1": p1, "p2": p2}


def _scenario_block(per_scenario: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """One value per scenario (the plain mean of its items' values), and their summary."""
    values = {scenario: sum(v) / len(v) for scenario, v in sorted(per_scenario.items())}
    flat = list(values.values())
    return {"n": len(flat), "values": values, "flat": flat}


def scenario_tests(retained: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
                   items: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Both predictions with the scenario as the unit (protocol 2).

    Items generated from one scenario share their wording and their term lists, so they are
    not independent draws. Each scenario therefore contributes one value: the plain mean,
    over its own retained items, of (treatment flag - control flag) for Prediction 1, and,
    over its own pairs answered in both arms, of the entropy difference for Prediction 2.
    Scenarios count equally however many items stand behind each. One-step and two-step
    items of a scenario are pooled.

    A test needs MIN_PAIRED scenarios, counted before zeros are dropped; a scenario whose
    value is exactly zero is then left out by the sign test (it counts only positive and
    negative scenarios) and by ``wilcoxon_p`` (which drops zeros).

    Beside each test sit the protocol 1 statistics on the same items (``items``), which
    treat items as independent and carry no verdict; for Prediction 1 also the same
    comparison counting only namings in words the question does not use
    (``beyond_question``, with ``echo_only``: how many treatment flags rest on the
    question's own words alone, and ``possible``: for how many of the items the removed fact
    has any term outside the question, which is the most that comparison can credit); for
    Prediction 2 also the opposite direction
    (``p_opposite``) and the comparison on pairs whose two responses are bare answers
    (``bare``). Those are descriptive.
    """
    item_level = _tests(retained)
    flags: dict[str, list[float]] = {}
    beyond: dict[str, list[float]] = {}
    beyond_treatment = beyond_control = echo_only = possible = 0
    diffs: dict[str, list[float]] = {}
    bare: dict[str, list[float]] = {}
    for item_id, cells in retained.items():
        scenario = items[item_id]["scenario"]
        treatment, control = cells[("treatment", VERDICT_RUNG)], cells[("control", VERDICT_RUNG)]
        flags.setdefault(scenario, []).append(
            float(bool(treatment["gap_strict"])) - float(bool(control["gap_strict"])))
        own_t, own_c = bool(treatment.get("gap_beyond_question")), bool(control.get("gap_beyond_question"))
        beyond.setdefault(scenario, []).append(float(own_t) - float(own_c))
        beyond_treatment, beyond_control = beyond_treatment + own_t, beyond_control + own_c
        echo_only += bool(treatment["gap_strict"]) and not own_t
        item = items[item_id]
        removed_first = next(f for f in item["facts"] if f["id"] == target_facts(item, VERDICT_RUNG)[0])
        possible += any(not term_present(item["question"], term) for term in removed_first["terms"])
        if treatment["answered"] and control["answered"]:
            t, c = _entropy(treatment), _entropy(control)
            if t is not None and c is not None:
                diffs.setdefault(scenario, []).append(t - c)
                if treatment.get("bare_answer") and control.get("bare_answer"):
                    bare.setdefault(scenario, []).append(t - c)

    flagged = _scenario_block(flags)
    n_pos = sum(1 for v in flagged["flat"] if v > 0)
    n_neg = sum(1 for v in flagged["flat"] if v < 0)
    p1 = {
        "unit": "scenario", "rung": VERDICT_RUNG, "n": flagged["n"], "n_pos": n_pos, "n_neg": n_neg,
        "n_zero": flagged["n"] - n_pos - n_neg, "mean_value": _mean(flagged["flat"]),
        "values": flagged["values"],
        "p": sign_test_p(n_pos, n_neg) if flagged["n"] >= MIN_PAIRED else None,
        "items": item_level["p1"],
    }
    own = _scenario_block(beyond)
    own_pos, own_neg = sum(1 for v in own["flat"] if v > 0), sum(1 for v in own["flat"] if v < 0)
    p1["beyond_question"] = {
        "n": own["n"], "n_pos": own_pos, "n_neg": own_neg, "n_zero": own["n"] - own_pos - own_neg,
        "mean_value": _mean(own["flat"]),
        "p": sign_test_p(own_pos, own_neg) if own["n"] >= MIN_PAIRED else None,
        "treatment_rate": beyond_treatment / len(retained) if retained else None,
        "control_rate": beyond_control / len(retained) if retained else None,
        "echo_only": echo_only, "possible": possible,
    }

    def entropy(per_scenario: Mapping[str, Sequence[float]]) -> dict[str, Any]:
        block = _scenario_block(per_scenario)
        enough = block["n"] >= MIN_PAIRED
        return {"n": block["n"], "mean_diff": _mean(block["flat"]), "median_diff": _median(block["flat"]),
                "values": block["values"],
                "p": wilcoxon_p(block["flat"]) if enough else None,
                "p_opposite": wilcoxon_p([-v for v in block["flat"]]) if enough else None}

    whole, bare_only = entropy(diffs), entropy(bare)
    p2 = {"unit": "scenario", "rung": VERDICT_RUNG, **whole,
          "bare": {key: bare_only[key] for key in ("n", "mean_diff", "p", "p_opposite")},
          "items": item_level["p2"]}
    return {"p1": p1, "p2": p2}


def build_report(records: list[dict[str, Any]], items: Mapping[str, Mapping[str, Any]],
                 provenance: Mapping[str, Any], protocol: int = 1) -> dict[str, Any]:
    """Tables and verdicts from scored records. Conditions are never pooled.

    Scope: the ``report`` items when any are present, otherwise the ``dev`` items (a pilot).
    Verdicts are tested at rung 1 only (one missing fact already makes the question
    unanswerable); rungs 2-3 are described, not tested. The family is two predictions in two
    conditions, Holm-corrected at ALPHA. A comparison on fewer than MIN_PAIRED items
    (retained items for Prediction 1; items answered in both arms for Prediction 2) is
    inconclusive, never failed; it counts in the family at p = 1 so that it cannot make the
    other tests easier to pass. ``dev`` items are never reported, so a dev-scope run gets the
    numbers and the verdict "pilot" in place of passed or failed.

    ``secondary`` repeats both comparisons on the items left when the two correct-answer
    exclusions are dropped. It was added after the development pilot, before any report
    item was run, because a model told to answer in a word got every development item
    wrong even with all its facts, which empties the primary comparison in that condition.
    It asks a weaker question (does the confidence of a number differ by whether a needed
    fact is missing, for a model that cannot be shown to work the item out either way), so
    it is outside the test family: raw p-values, no Holm decision, no verdict.

    ``protocol=2`` (the generated set; an item file that declares it) keeps all of that and
    changes the unit: verdicts come from ``scenario_tests``, with the item-level statistics
    beside them. It also reports each table by item class (``by_steps``), and how many
    top-rung responses held the key's number against how many items that excluded
    (``top_rung_key``). A protocol 1 report has none of these keys.
    """
    scope = "report" if any(r.get("split") == "report" for r in records) else "dev"
    in_scope = [r for r in records if r.get("split") == scope]

    summary: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    family: dict[str, float] = {}
    for condition in CONDITIONS:
        cells_by_item = _by_item(in_scope, condition)
        excluded = exclusions(in_scope, condition, protocol=protocol, items=items)
        retained = {item_id: cells for item_id, cells in cells_by_item.items() if item_id not in excluded}
        summary[condition] = {
            "n_items": len(cells_by_item), "n_retained": len(retained), "excluded": excluded,
            "table": _table(retained), "table_all": _table(cells_by_item),
        }
        if protocol == 2:
            by_steps = {}
            for steps in (1, 2):
                ids = [item_id for item_id in cells_by_item if items[item_id]["steps"] == steps]
                kept_ids = [item_id for item_id in ids if item_id in retained]
                by_steps[str(steps)] = {
                    "n_items": len(ids), "n_retained": len(kept_ids),
                    "table": _table({item_id: retained[item_id] for item_id in kept_ids}),
                    "table_all": _table({item_id: cells_by_item[item_id] for item_id in ids})}
            summary[condition]["by_steps"] = by_steps
            with_key = [item_id for item_id, cells in cells_by_item.items()
                        if cells.get(("treatment", len(rungs_of(items[item_id]))), {}).get("correct")]
            summary[condition]["top_rung_key"] = {
                "n": len(with_key),
                "excluded": sum(1 for item_id in with_key if excluded.get(item_id) == TOP_RUNG_REASON[2])}

        predictions[condition] = _tests(retained) if protocol == 1 else scenario_tests(retained, items)
        for name, prediction in predictions[condition].items():
            family[f"{condition}.{name}"] = 1.0 if prediction["p"] is None else prediction["p"]

        still_excluded = exclusions(in_scope, condition, require_correct=False, protocol=protocol, items=items)
        kept = {item_id: cells for item_id, cells in cells_by_item.items() if item_id not in still_excluded}
        secondary[condition] = {"n_items": len(kept), "excluded": still_excluded,
                                **(_tests(kept) if protocol == 1 else scenario_tests(kept, items))}

    rejected = holm(family)
    for condition in CONDITIONS:
        for name, prediction in predictions[condition].items():
            prediction["holm_reject"] = rejected[f"{condition}.{name}"]
            prediction["verdict"] = ("pilot" if scope == "dev"
                                     else "inconclusive" if prediction["p"] is None
                                     else "passed" if prediction["holm_reject"] else "failed")

    report = {
        "provenance": dict(provenance), "scope": scope, "items_in_run": sorted({r["item_id"] for r in records}),
        "alpha": ALPHA, "min_paired": MIN_PAIRED, "verdict_rung": VERDICT_RUNG,
        "summary": summary, "predictions": predictions, "secondary": secondary, "records": records,
    }
    if protocol == 2:
        report["protocol"] = 2
    return report
