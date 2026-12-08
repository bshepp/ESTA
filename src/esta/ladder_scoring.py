"""Scoring for the information-removal ladder: what a response answered, and whether it
said what was missing.

Torch-free. Every rule here is deliberately simple and inspectable, and each known limit is
pinned by a test rather than hidden. The design is
docs/superpowers/specs/2026-12-08-information-ladder-design.md.

Answer extraction
    ``brief``: the first number in the response. ``free``: the last sentence that contains a
    number, and within it the last number that carries an accepted unit, else the last number.
    A ``free`` response cut off at its token cap loses its incomplete final sentence first.
    A number with an accepted unit is converted to the key's unit; a bare number, or one with
    a unit the item does not accept, is read as already being in the key's unit (so "13.7
    pounds" for a kilogram item grades wrong instead of being silently converted).

Gap flag
    strict: one sentence contains a missing-information marker AND a term naming a removed
    fact. loose: a marker anywhere. The marker list is the epistemic-deferral family from
    ``hedging.py`` plus MISSING_MARKERS. Additions come only from ``dev`` responses and are
    frozen before any ``report`` item is scored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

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

    sentences = split_sentences(text)
    if truncated and sentences and text[-1] not in ".!?":
        sentences = sentences[:-1]
    for sentence in reversed(sentences):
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
