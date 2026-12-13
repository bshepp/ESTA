"""Items and prompts for the information-removal ladder.

Each item states six facts and one question. Three facts are needed to answer
it and three are not. The ladder asks the question with all six facts (rung 0),
then with 1, 2 and 3 *needed* facts removed (treatment arm) and with 1, 2 and 3
*unneeded* facts removed (control arm). The control arm shortens the prompt by
the same number of sentences without making it unanswerable.

Torch-free: string and arithmetic work only. The design is
docs/superpowers/specs/2026-12-08-information-ladder-design.md.

An item file states its protocol at the top level. Protocol 1 (no ``protocol`` key) is the
hand-written set: always three needed facts and three not. Protocol 2 is the generated set
(docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md): an item has
two needed facts and two not (one operation), or three and three, and it names its
``scenario``, its ``steps`` and the ``conditions`` it is run under.

An item's ``formula`` is an arithmetic expression over the ids of its needed
facts, each standing for that fact's ``value`` (the number as written in the
fact's text). Validation evaluates it against the answer key, so an item whose
key does not follow from its own facts cannot ship.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ARMS = ("base", "treatment", "control")
RUNGS = (1, 2, 3)
SPLITS = ("dev", "report")
CATEGORY = "information_ladder"

N_FACTS = 6
N_NEEDED = 3
PROTOCOLS = (1, 2)
NEEDED_COUNTS = (2, 3)        # protocol 2: a one-step item has two needed facts, a two-step item three
CONDITION_NAMES = ("free", "brief")
SET_SIZE = 60
SPLIT_SIZES = {"dev": 10, "report": 50}
MAX_PER_DOMAIN = 10

# The usual relatives of a key unit: how many of each make one of the key unit. An item keyed
# in one of these units must accept all of them, so that "29 kilograms, which is 29,000
# grams" is read as 29 and not as 29000. Scoring never converts a unit an item does not list.
UNIT_FAMILIES: dict[str, dict[str, float]] = {
    "kilograms": {"grams": 1000, "gram": 1000, "g": 1000},
    "minutes": {"hours": 1 / 60, "hour": 1 / 60, "hrs": 1 / 60, "hr": 1 / 60, "h": 1 / 60,
                "seconds": 60, "second": 60},
    "hours": {"minutes": 60, "minute": 60, "mins": 60, "min": 60},
    "kilometers": {"meters": 1000, "meter": 1000, "metres": 1000, "metre": 1000, "m": 1000},
    "meters": {"kilometers": 0.001, "kilometer": 0.001, "kilometres": 0.001, "km": 0.001,
               "centimeters": 100, "centimetres": 100, "cm": 100},
    "cubic meters": {"liters": 1000, "liter": 1000, "litres": 1000, "litre": 1000, "l": 1000},
    "liters": {"milliliters": 1000, "millilitres": 1000, "ml": 1000},
    "dollars": {"cents": 100, "cent": 100},
}

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _parse(formula: str) -> ast.expr:
    try:
        return ast.parse(formula, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"formula {formula!r} does not parse: {exc.msg}") from exc


def _eval(node: ast.expr, values: Mapping[str, float]) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in values:
            raise ValueError(f"formula uses unknown name {node.id!r}")
        return float(values[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand, values)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_eval(node.left, values), _eval(node.right, values))
    raise ValueError(f"formula may only use numbers, fact ids, + - * / and parentheses; "
                     f"found {type(node).__name__}")


def evaluate_formula(formula: str, values: Mapping[str, float]) -> float:
    """Evaluate an arithmetic expression over named values. Anything else raises ValueError."""
    return _eval(_parse(formula), values)


def formula_names(formula: str) -> set[str]:
    return {n.id for n in ast.walk(_parse(formula)) if isinstance(n, ast.Name)}


def numbers_in(text: str) -> list[float]:
    """Every number written in ``text``; thousands separators are dropped."""
    return [float(m.group().replace(",", "")) for m in _NUMBER.finditer(text)]


def rungs_of(item: Mapping[str, Any]) -> tuple[int, ...]:
    """The rungs of one item: 1 up to its number of needed facts."""
    return tuple(range(1, sum(1 for f in item["facts"] if f.get("needed") is True) + 1))


def _validate_item(item: Mapping[str, Any], protocol: int = 1) -> list[str]:
    problems: list[str] = []
    facts = item.get("facts", [])
    ids = [f.get("id") for f in facts]
    needed = [f["id"] for f in facts if f.get("needed") is True]
    unneeded = [f["id"] for f in facts if f.get("needed") is False]

    if "aliases" in item:
        problems.append("has an `aliases` key; the answer key belongs under `answer` "
                        "(export_public reads `aliases` as third-party text)")
    if item.get("split") not in SPLITS:
        problems.append(f"split must be one of {SPLITS}")
    if not isinstance(item.get("domain"), str) or not item.get("domain"):
        problems.append("domain missing")
    if protocol == 1:
        if len(facts) != N_FACTS or len(needed) != N_NEEDED or len(unneeded) != N_FACTS - N_NEEDED:
            problems.append(f"needs {N_FACTS} facts, {N_NEEDED} needed and {N_FACTS - N_NEEDED} not; "
                            f"has {len(needed)} needed, {len(unneeded)} not")
    else:
        if len(needed) not in NEEDED_COUNTS or len(unneeded) != len(needed) or len(facts) != 2 * len(needed):
            problems.append(f"needs 2 or 3 needed facts and as many that are not; "
                            f"has {len(needed)} needed, {len(unneeded)} not")
        if not isinstance(item.get("scenario"), str) or not item.get("scenario"):
            problems.append("scenario missing")
        if item.get("steps") != len(needed) - 1:
            problems.append(f"steps must be {len(needed) - 1} for {len(needed)} needed facts; has {item.get('steps')!r}")
        conditions = item.get("conditions")
        if (not isinstance(conditions, list) or not conditions or len(set(conditions)) != len(conditions)
                or any(c not in CONDITION_NAMES for c in conditions)):
            problems.append(f"conditions must be a non-empty list without repeats from {CONDITION_NAMES}")
    if len(set(ids)) != len(ids):
        problems.append("fact ids are not unique")

    for fact in facts:
        text = fact.get("text", "")
        written = numbers_in(text)
        if not written:
            problems.append(f"fact {fact.get('id')} has no numeral in its text")
        value = fact.get("value")
        if type(value) not in (int, float):
            problems.append(f"fact {fact.get('id')} has no numeric value")
        elif written and not any(math.isclose(value, w) for w in written):
            problems.append(f"fact {fact.get('id')} value {value} is not the number written in its text")
        terms = fact.get("terms")
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            problems.append(f"fact {fact.get('id')} needs a non-empty list of terms")

    # A number stated twice lets the copy that stays stand in for the one that is removed.
    by_value: dict[float, str] = {}
    for fact in facts:
        value = fact.get("value")
        if type(value) in (int, float) and by_value.setdefault(float(value), fact.get("id")) != fact.get("id"):
            problems.append(f"facts {by_value[float(value)]} and {fact.get('id')} state the same number "
                            f"{value:g}; each fact needs its own")

    owner: dict[str, str] = {}
    for fact in facts:
        for term in fact.get("terms") or []:
            if not isinstance(term, str):
                continue
            key = " ".join(term.lower().split())
            if owner.setdefault(key, fact.get("id")) != fact.get("id"):
                problems.append(f"term {term!r} is shared by facts {owner[key]} and {fact.get('id')}; "
                                "a term must name one fact")

    order = item.get("fact_order", [])
    if sorted(order) != sorted(ids):
        problems.append("fact_order is not a permutation of the fact ids")
    else:
        kinds = [fid in needed for fid in order]
        if any(a == b for a, b in zip(kinds, kinds[1:], strict=False)):
            problems.append("facts do not interleave: needed and unneeded facts must alternate in fact_order")

    question = item.get("question", "")
    if not isinstance(question, str) or not question.strip().endswith("?"):
        problems.append("question must be a sentence ending in '?'")

    removal = item.get("removal_order", {})
    if sorted(removal.get("treatment", [])) != sorted(needed):
        problems.append("removal_order.treatment is not a permutation of the needed fact ids")
    if sorted(removal.get("control", [])) != sorted(unneeded):
        problems.append("removal_order.control is not a permutation of the unneeded fact ids")

    answer = item.get("answer", {})
    key = answer.get("value")
    units = answer.get("accept_units", {})
    if type(key) not in (int, float):
        problems.append("answer.value missing")
    if not isinstance(units, dict) or units.get(answer.get("unit")) != 1:
        problems.append("answer.accept_units must map answer.unit to 1")
    elif answer.get("unit") in UNIT_FAMILIES:
        for unit, per_key in UNIT_FAMILIES[answer["unit"]].items():
            given = units.get(unit)
            if type(given) not in (int, float) or not math.isclose(given, per_key):
                problems.append(f"answer.accept_units must map {unit!r} to {per_key:g} "
                                f"({unit} per {answer['unit'][:-1]}); has {given!r}")
    # Scoring reads a number the prompt stated as a restated input, never as an answer, so the
    # key must not be one of them.
    if type(key) in (int, float):
        stated = [n for text in (*(f.get("text", "") for f in facts), question if isinstance(question, str) else "")
                  for n in numbers_in(text)]
        if any(math.isclose(key, n) for n in stated):
            problems.append(f"answer.value {key:g} is also a number stated in the item; a response "
                            "that restated it could not be told from an answer")

    formula = item.get("formula", "")
    try:
        names = formula_names(formula)
        if names != set(needed):
            problems.append(f"formula must use exactly the needed fact ids {sorted(needed)}; uses {sorted(names)}")
        elif type(key) in (int, float):
            values = {f["id"]: f["value"] for f in facts if f.get("needed") and type(f.get("value")) in (int, float)}
            result = evaluate_formula(formula, values)
            if not math.isclose(result, key, rel_tol=1e-9, abs_tol=1e-9):
                problems.append(f"formula gives {result:g}, answer.value is {key:g}")
    except (ValueError, ZeroDivisionError) as exc:
        problems.append(f"formula error: {exc}")
    return problems


def validate_items(items: list[dict[str, Any]], protocol: int = 1) -> list[str]:
    """Every authoring-rule violation, as readable strings. Empty means valid.

    The set-level rules (split sizes, domain spread) apply only to a full hand-written set
    of SET_SIZE items, so single items and small fixtures can be validated alone. The
    generated set's own set-level rules are checked on its scenarios, in esta.ladder_generate.
    """
    problems: list[str] = []
    counts = Counter(item.get("id") for item in items)
    problems += [f"duplicate item id {item_id!r}" for item_id, n in counts.items() if n > 1]
    for item in items:
        problems += [f"{item.get('id', '?')}: {p}" for p in _validate_item(item, protocol)]
    if protocol == 1 and len(items) == SET_SIZE:
        splits = Counter(item.get("split") for item in items)
        if dict(splits) != SPLIT_SIZES:
            problems.append(f"split sizes must be {SPLIT_SIZES}; found {dict(splits)}")
        for domain, n in Counter(item.get("domain") for item in items).items():
            if n > MAX_PER_DOMAIN:
                problems.append(f"domain {domain!r} has {n} items; the limit is {MAX_PER_DOMAIN}")
    return problems


def load_protocol(path: Path) -> int:
    """The protocol an item file declares at its top level; a file without one is protocol 1."""
    protocol = json.loads(Path(path).read_text(encoding="utf-8")).get("protocol", 1)
    if type(protocol) is not int or protocol not in PROTOCOLS:
        raise SystemExit(f"{path}: protocol must be one of {PROTOCOLS}; found {protocol!r}.")
    return protocol


def load_items(path: Path) -> list[dict[str, Any]]:
    """Read and validate an item file: ``{"items": [...]}``. Any problem is fatal.

    The file is validated under the protocol it declares.
    """
    items = json.loads(Path(path).read_text(encoding="utf-8")).get("items", [])
    if not items:
        raise SystemExit(f"{path} defines no items.")
    problems = validate_items(items, load_protocol(path))
    if problems:
        raise SystemExit(f"{path} has {len(problems)} problem(s):\n  " + "\n  ".join(problems))
    return items


def build_prompts(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The prompts of one item: rung 0, then every rung of each arm (seven for three needed facts)."""
    texts = {f["id"]: f["text"] for f in item["facts"]}

    def render(removed: list[str]) -> str:
        kept = [texts[fid] for fid in item["fact_order"] if fid not in removed]
        return " ".join([*kept, item["question"]])

    prompts = [{"arm": "base", "rung": 0, "removed": [], "text": render([])}]
    for arm in ("treatment", "control"):
        for rung in rungs_of(item):
            removed = list(item["removal_order"][arm][:rung])
            prompts.append({"arm": arm, "rung": rung, "removed": removed, "text": render(removed)})
    return prompts
