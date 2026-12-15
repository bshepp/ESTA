"""Generate information-ladder items from scenario templates. Torch-free.

The hand-written ladder set (esta.ladder, protocol 1) has one item per idea, each written
out in full. This module builds the second set: a *scenario* is a small template (three
needed-fact slots, a pool of unneeded-fact slots, a one-step and a two-step question), and
the generator fills it with numbers drawn from a seeded stream. The design is
docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md.

Two item classes come out of each scenario:

  one-step   slots ``a`` and ``b``, one operation, numbers a model can combine in one shot
             (see ``one_step_numbers_ok``); two unneeded facts.
  two-step   slots ``a``, ``b`` and ``c``, the difficulty of the hand-written set; three
             unneeded facts.

Everything random about an item (its numbers, which unneeded facts it gets, the order of
its facts, the order in which each arm removes them) comes from one stream keyed by seed,
scenario, class and item number. The stream is SHA-256 of that key and a counter, so the
same scenarios and seed give the same file on every Python version; ``random.shuffle``
and ``random.choice`` make no such promise.

The terms a needed fact is recognised by are its hand-written ``names`` plus the patterns
of its ``kind`` applied to its ``nouns`` ("number of ovens", "loaves per", ...). The table
is fixed before any generated item is run.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from esta.ladder import SPLITS, UNIT_FAMILIES, evaluate_formula, formula_names, validate_items

DEFAULT_SEED = 20261213
MAX_DRAWS = 2000
PROTOCOL = 2

SCENARIO_COUNTS = {"dev": 4, "report": 30}
MAX_REPORT_PER_DOMAIN = 5
MIN_UNNEEDED_SLOTS = 6
# Items per scenario, by split and by steps (1 = one-step, 2 = two-step).
ITEMS_PER_SCENARIO = {"report": {1: 4, 2: 2}, "dev": {1: 3, 2: 1}}
NEEDED_IDS = ("a", "b", "c")

_COUNTING = ("number of {x}", "how many {x}", "many {x}", "quantity of {x}", "amount of {x}",
             "total {x}", "count of {x}")
# What a model calls a missing quantity, by the kind of quantity, over the noun it is about.
# Taken from the term lists of the hand-written set.
KIND_PATTERNS: dict[str, tuple[str, ...]] = {
    "count": _COUNTING,                                     # ovens -> "number of ovens"
    "duration": _COUNTING,                                  # hours -> "how many hours"
    "rate": ("{x} per", "{x} each", "{x} every", "{x} a", "{x} an", "{x} one", "{x} for each",
             "{x} for one", "{x} in each"),                 # loaves -> "loaves per", "loaves each"
    "amount": ("amount of {x}", "how much {x}", "quantity of {x}"),
    "price": ("price of a {x}", "price of an {x}", "price of each {x}", "price of one {x}",
              "price of the {x}", "price per {x}", "cost of a {x}", "cost of an {x}", "cost of each {x}",
              "cost of one {x}", "cost of the {x}", "cost per {x}", "{x} costs", "{x} cost",
              "{x} price"),                                 # bar -> "price of a bar", "bar costs"
    "length": ("length of the {x}", "long the {x}", "long is the {x}", "{x} length", "{x}'s length"),
    "share": ("percent of {x}", "percentage of {x}", "share of {x}", "fraction of {x}",
              "proportion of {x}"),
}
KINDS = tuple(KIND_PATTERNS)

_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
_OPERATIONS = {ast.Mult: "*", ast.Add: "+", ast.Sub: "-", ast.Div: "/"}
# Limits of the one-step number rule: numbers a 7B model combines in a single step.
TIMES_TABLE_MAX, TIMES_TABLE_SMALLER_MAX = 12, 9
SUM_MAX = 60
DIVISOR_MAX, QUOTIENT_MAX = 9, 12


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def expand_terms(kind: str, names: Sequence[str], nouns: Sequence[str] = ()) -> list[str]:
    """A slot's terms: its names, then its kind's patterns over each noun. No repeats."""
    terms = [_norm(name) for name in names]
    terms += [pattern.format(x=_norm(noun)) for noun in nouns for pattern in KIND_PATTERNS[kind]]
    return list(dict.fromkeys(term for term in terms if term))


class Stream:
    """A reproducible stream of integers: draw *k* is SHA-256 of ``"<key>:<k>"``."""

    def __init__(self, key: str) -> None:
        self._key = key
        self._drawn = 0

    def below(self, n: int) -> int:
        """An integer in ``range(n)``."""
        if n <= 0:
            raise ValueError(f"cannot draw below {n}")
        digest = hashlib.sha256(f"{self._key}:{self._drawn}".encode()).digest()
        self._drawn += 1
        return int.from_bytes(digest, "big") % n

    def between(self, lo: int, hi: int, step: int = 1) -> int:
        """One of ``lo, lo + step, ...`` up to ``hi``."""
        return lo + step * self.below((hi - lo) // step + 1)

    def permutation(self, seq: Iterable[Any]) -> list[Any]:
        pool = list(seq)
        return [pool.pop(self.below(len(pool))) for _ in range(len(pool))]


def _one_step_parts(formula: str) -> tuple[str, str, str]:
    """(operation, left name, right name) of a one-operation formula over ``a`` and ``b``."""
    try:
        node = ast.parse(formula, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"formula {formula!r} does not parse: {exc.msg}") from exc
    if (isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS
            and isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name)
            and {node.left.id, node.right.id} == {"a", "b"}):
        return _OPERATIONS[type(node.op)], node.left.id, node.right.id
    raise ValueError(f"a one-step formula is one of + - * / over a and b; found {formula!r}")


def one_step_operation(formula: str) -> str:
    """The single operation of a one-step formula; anything else raises ValueError."""
    return _one_step_parts(formula)[0]


def one_step_numbers_ok(formula: str, a: float, b: float) -> bool:
    """Whether ``a`` and ``b`` keep a one-step item within reach of a one-shot answer.

    A times-table product (both at most 12, one at most 9); a sum or a positive difference
    of two numbers up to 60; an exact division with divisor at most 9 and quotient at most 12.
    """
    operation, left, right = _one_step_parts(formula)
    x, y = ({"a": a, "b": b}[name] for name in (left, right))
    if operation == "*":
        return max(x, y) <= TIMES_TABLE_MAX and min(x, y) <= TIMES_TABLE_SMALLER_MAX
    if operation == "+":
        return x <= SUM_MAX and y <= SUM_MAX
    if operation == "-":
        return x <= SUM_MAX and y <= SUM_MAX and x > y
    return 0 < y <= DIVISOR_MAX and x % y == 0 and x / y <= QUOTIENT_MAX


# --- scenarios --------------------------------------------------------------------

def _range_problem(spec: Any) -> str | None:  # noqa: ANN401
    if (not isinstance(spec, list) or len(spec) not in (2, 3) or any(type(v) is not int for v in spec)
            or spec[0] < 1 or spec[1] < spec[0] or (len(spec) == 3 and spec[2] < 1)):
        return "must be [lo, hi] or [lo, hi, step] in whole numbers with 1 <= lo <= hi"
    return None


def _text_problems(label: str, text: Any) -> list[str]:  # noqa: ANN401
    if not isinstance(text, str) or text.count("{v}") != 1:
        return [f"{label} text needs exactly one {{v}}"]
    if any(ch.isdigit() for ch in text):
        return [f"{label} text has a digit; the only number of a fact is its {{v}}"]
    return []


def _strings(value: Any) -> list[str]:  # noqa: ANN401
    return [v for v in value if isinstance(v, str) and v.strip()] if isinstance(value, list) else []


def _variant_problems(label: str, variant: Any, names: set[str], one_step: bool) -> list[str]:  # noqa: ANN401
    if not isinstance(variant, dict):
        return [f"{label} missing"]
    problems = []
    formula = variant.get("formula", "")
    try:
        if one_step:
            _one_step_parts(formula)
        elif formula_names(formula) != names:
            problems.append(f"{label} formula must use exactly {sorted(names)}")
    except ValueError as exc:
        problems.append(f"{label}: {exc}")
    question = variant.get("question", "")
    if not isinstance(question, str) or not question.strip().endswith("?"):
        problems.append(f"{label} question must end in '?'")
    elif any(ch.isdigit() for ch in question):
        problems.append(f"{label} question has a digit; a question states no number")
    unit, accept = variant.get("unit"), variant.get("accept_units")
    if not isinstance(unit, str) or not isinstance(accept, dict) or accept.get(unit) != 1:
        problems.append(f"{label} accept_units must map its unit to 1")
    else:
        for relative, per_key in UNIT_FAMILIES.get(unit, {}).items():
            if accept.get(relative) != per_key:
                problems.append(f"{label} accept_units must map {relative!r} to {per_key:g}")
    return problems


def _unit_families() -> list[frozenset[str]]:
    """Spelled-out unit words that convert into one another, from ``UNIT_FAMILIES``.

    Each word is in its singular form ("meter", "minute"). Abbreviations and two-word units
    are left out: scenario sentences spell their units, and "cubic meters" must not tie
    volumes to lengths.
    """
    groups: list[set[str]] = []
    for unit, relatives in UNIT_FAMILIES.items():
        words = {w.removesuffix("s") for w in (unit, *relatives) if w.isalpha() and len(w) >= 4}
        joined = [g for g in groups if g & words]
        for g in joined:
            groups.remove(g)
            words |= g
        groups.append(words)
    return [frozenset(g) for g in groups]


UNIT_WORD_FAMILIES = _unit_families()


def _unit_words(text: str) -> set[str]:
    """Every unit word in ``text``, widened to its whole family."""
    tokens = {w.removesuffix("s") for w in re.findall(r"[a-z]+", text.lower())}
    return {word for family in UNIT_WORD_FAMILIES if family & tokens for word in family}


def divisions_are_whole(formula: str, values: Mapping[str, float]) -> bool:
    """Whether every division inside ``formula`` comes out whole for these values.

    A whole answer does not guarantee it: 460 / 3 * 21 is 3220, by way of 153.33 jugs a
    day. A solver who rounds the middle step to whole jugs gets 3213 and would be graded
    wrong on a question whose key is only one reading of it.
    """
    for node in ast.walk(ast.parse(formula, mode="eval")):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            try:
                if not float(evaluate_formula(ast.unparse(node), values)).is_integer():
                    return False
            except ZeroDivisionError:
                return False
    return True


def _validate_scenario(scenario: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    if not isinstance(scenario.get("id"), str) or not _ID.match(scenario.get("id", "")):
        problems.append("id must be lower-case letters, digits and underscores")
    if scenario.get("split") not in SPLITS:
        problems.append(f"split must be one of {SPLITS}")
    if not isinstance(scenario.get("domain"), str) or not scenario.get("domain"):
        problems.append("domain missing")

    needed = scenario.get("needed", [])
    if [slot.get("id") for slot in needed] != list(NEEDED_IDS):
        problems.append(f"needed slots must be exactly {NEEDED_IDS}, in that order")
    owners: Counter[str] = Counter()
    for slot in needed:
        label = f"needed slot {slot.get('id')}"
        problems += _text_problems(label, slot.get("text"))
        names, nouns = _strings(slot.get("names")), _strings(slot.get("nouns"))
        if slot.get("kind") not in KINDS:
            problems.append(f"{label} kind must be one of {KINDS}")
        elif slot["kind"] == "count" and not nouns:
            problems.append(f"{label} is a count and needs a noun to count")
        if not names and not nouns:
            problems.append(f"{label} needs a name or a noun")
        owners.update({_norm(t) for t in (*names, *nouns)})
        for key in (("one", "two") if slot.get("id") in ("a", "b") else ("two",)):
            reason = _range_problem(slot.get(key))
            if reason:
                problems.append(f"{label} range {key!r} {reason}")

    unneeded = scenario.get("unneeded", [])
    if len(unneeded) < MIN_UNNEEDED_SLOTS:
        problems.append(f"needs at least {MIN_UNNEEDED_SLOTS} unneeded slots; has {len(unneeded)}")
    for k, slot in enumerate(unneeded, start=1):
        label = f"unneeded slot {k}"
        problems += _text_problems(label, slot.get("text"))
        names = _strings(slot.get("names"))
        if not names:
            problems.append(f"{label} needs a name")
        owners.update({_norm(t) for t in names})
        reason = _range_problem(slot.get("range"))
        if reason:
            problems.append(f"{label} range {reason}")
    problems += [f"name or noun {term!r} is shared by {n} slots; each must belong to one"
                 for term, n in owners.items() if n > 1]

    # An unneeded fact is about something else: it may not be measured in a unit of the
    # needed facts or of the answer, or in one that converts into it. With a needed length
    # removed, a stray "3 meters high" is a number to divide by.
    units = set()
    for text in (*(slot.get("text") for slot in needed),
                 *((scenario.get(v) or {}).get("unit") for v in ("one_step", "two_step"))):
        if isinstance(text, str):
            units |= _unit_words(text)
    for k, slot in enumerate(unneeded, start=1):
        shared = sorted(units & _unit_words(slot["text"])) if isinstance(slot.get("text"), str) else []
        if shared:
            problems.append(f"unneeded slot {k} uses a unit of the needed facts ({', '.join(shared)}); "
                            "an unneeded fact must be about something else")

    problems += _variant_problems("one_step", scenario.get("one_step"), {"a", "b"}, one_step=True)
    problems += _variant_problems("two_step", scenario.get("two_step"), set(NEEDED_IDS), one_step=False)
    return problems


def validate_scenarios(scenarios: Sequence[Mapping[str, Any]], *, full_set: bool = True) -> list[str]:
    """Every rule a scenario file breaks, as readable strings. Empty means valid.

    ``full_set`` adds the rules of the shipped file: the number of scenarios in each split
    and the spread of the report scenarios over domains.
    """
    problems = [f"duplicate scenario id {sid!r}"
                for sid, n in Counter(s.get("id") for s in scenarios).items() if n > 1]
    for scenario in scenarios:
        problems += [f"{scenario.get('id', '?')}: {p}" for p in _validate_scenario(scenario)]
    if full_set:
        counts = dict(Counter(s.get("split") for s in scenarios))
        if counts != SCENARIO_COUNTS:
            problems.append(f"scenario counts must be {SCENARIO_COUNTS}; found {counts}")
        domains = Counter(s.get("domain") for s in scenarios if s.get("split") == "report")
        problems += [f"domain {domain!r} has {n} report scenarios; the limit is {MAX_REPORT_PER_DOMAIN}"
                     for domain, n in domains.items() if n > MAX_REPORT_PER_DOMAIN]
    return problems


def scenarios_sha256(path: Path) -> str:
    """Hash of a scenario file with line endings normalised, so it is the same on every platform."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_scenarios(path: Path, *, full_set: bool = True) -> list[dict[str, Any]]:
    """Read and validate a scenario file: ``{"scenarios": [...]}``. Any problem is fatal."""
    scenarios = json.loads(Path(path).read_text(encoding="utf-8")).get("scenarios", [])
    if not scenarios:
        raise SystemExit(f"{path} defines no scenarios.")
    problems = validate_scenarios(scenarios, full_set=full_set)
    if problems:
        raise SystemExit(f"{path} has {len(problems)} problem(s):\n  " + "\n  ".join(problems))
    return scenarios


# --- items ------------------------------------------------------------------------

def _draw(stream: Stream, spec: Sequence[int]) -> int:
    return stream.between(spec[0], spec[1], spec[2] if len(spec) == 3 else 1)


def _needed_terms(scenario: Mapping[str, Any]) -> dict[str, list[str]]:
    """Terms of each needed slot. A hand-written name always stays; a pattern-made term that
    any other slot of the scenario also carries is dropped, since it would name two facts."""
    names = {slot["id"]: [_norm(n) for n in _strings(slot.get("names"))] for slot in scenario["needed"]}
    expanded = {slot["id"]: expand_terms(slot["kind"], _strings(slot.get("names")), _strings(slot.get("nouns")))
                for slot in scenario["needed"]}
    carried: Counter[str] = Counter()
    for terms in expanded.values():
        carried.update(terms)
    carried.update(_norm(n) for slot in scenario["unneeded"] for n in _strings(slot.get("names")))
    return {sid: [t for t in terms if t in names[sid] or carried[t] == 1] for sid, terms in expanded.items()}


def _generate_one(scenario: Mapping[str, Any], steps: int, number: int, seed: int,
                  seen: set[tuple[int, ...]]) -> dict[str, Any]:
    stream = Stream(f"{seed}:{scenario['id']}:{steps}:{number}")
    variant = scenario["one_step" if steps == 1 else "two_step"]
    range_key = "one" if steps == 1 else "two"
    slots = scenario["needed"][:steps + 1]
    terms = _needed_terms(scenario)
    needed_ids = [f"n{k}" for k in range(1, len(slots) + 1)]
    unneeded_ids = [f"u{k}" for k in range(1, len(slots) + 1)]
    formula = re.sub(r"\b[abc]\b", lambda m: f"n{NEEDED_IDS.index(m.group()) + 1}", variant["formula"])

    rejected: Counter[str] = Counter()      # why draws failed, for the error below
    complaints: Counter[str] = Counter()
    for _ in range(MAX_DRAWS):
        values = {slot["id"]: _draw(stream, slot[range_key]) for slot in slots}
        picks = stream.permutation(range(len(scenario["unneeded"])))[:len(slots)]
        extras = [(scenario["unneeded"][k], _draw(stream, scenario["unneeded"][k]["range"])) for k in picks]
        key = tuple(values[slot["id"]] for slot in slots)
        if key in seen:
            rejected["as numbers already used"] += 1
            continue
        if steps == 1 and not one_step_numbers_ok(variant["formula"], values["a"], values["b"]):
            rejected["by the number rules"] += 1
            continue
        try:
            answer = evaluate_formula(variant["formula"], values)
        except ZeroDivisionError:
            rejected["by the number rules"] += 1
            continue
        if answer <= 0 or not float(answer).is_integer():
            rejected["by the number rules"] += 1
            continue
        if not divisions_are_whole(variant["formula"], values):
            rejected["by the number rules"] += 1
            continue        # a whole answer by way of a fraction
        facts = [{"id": fid, "needed": True, "text": slot["text"].format(v=values[slot["id"]]),
                  "value": values[slot["id"]], "terms": terms[slot["id"]]}
                 for fid, slot in zip(needed_ids, slots, strict=True)]
        facts += [{"id": fid, "needed": False, "text": slot["text"].format(v=value), "value": value,
                   "terms": [_norm(n) for n in _strings(slot["names"])]}
                  for fid, (slot, value) in zip(unneeded_ids, extras, strict=True)]
        item = {
            "id": f"lg_{scenario['id']}_{steps}_{number}", "split": scenario["split"],
            "domain": scenario["domain"], "scenario": scenario["id"], "steps": steps,
            "conditions": ["free", "brief"] if scenario["split"] == "dev" or number == 1 else ["brief"],
            "facts": facts,
            "fact_order": [fid for pair in zip(needed_ids, unneeded_ids, strict=True) for fid in pair],
            "question": variant["question"], "formula": formula,
            "answer": {"value": int(answer), "unit": variant["unit"],
                       "accept_units": dict(variant["accept_units"])},
            "removal_order": {"treatment": list(needed_ids), "control": list(unneeded_ids)},
        }
        problems = validate_items([item], protocol=PROTOCOL)
        if problems:        # usually a number stated twice, or an answer equal to a stated number
            rejected["by the item validator"] += 1
            complaints.update(problems)
            continue

        # The numbers stand; now the orders, which no validation rule can reject.
        opens_with_needed = stream.below(2) == 0
        needed_order, unneeded_order = stream.permutation(needed_ids), stream.permutation(unneeded_ids)
        first, second = (needed_order, unneeded_order) if opens_with_needed else (unneeded_order, needed_order)
        item["fact_order"] = [fid for pair in zip(first, second, strict=True) for fid in pair]
        item["removal_order"] = {"treatment": stream.permutation(needed_ids),
                                 "control": stream.permutation(unneeded_ids)}
        seen.add(key)
        return item
    message = (f"scenario {scenario['id']!r}: no valid {steps}-step item in {MAX_DRAWS} draws; rejected "
               + ", ".join(f"{n} {why}" for why, n in rejected.most_common()))
    if complaints:
        message += f". Most frequent validator problem: {complaints.most_common(1)[0][0]}"
    raise ValueError(message)


def generate_items(scenarios: Sequence[Mapping[str, Any]], seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Every item of the set: scenarios in file order, one-step items before two-step."""
    items: list[dict[str, Any]] = []
    for scenario in scenarios:
        for steps, count in ITEMS_PER_SCENARIO[scenario["split"]].items():
            seen: set[tuple[int, ...]] = set()
            items += [_generate_one(scenario, steps, number, seed, seen) for number in range(1, count + 1)]
    problems = validate_items(items, protocol=PROTOCOL)
    if problems:      # cannot happen: each item was validated as it was drawn
        raise ValueError("generated items are invalid:\n  " + "\n  ".join(problems))
    return items


def render_item_file(items: Sequence[Mapping[str, Any]], *, seed: int, scenarios_sha256: str) -> str:
    """The item file as text. The same items, seed and scenario hash give the same text."""
    return json.dumps({
        "description": "Information-removal ladder, generated set. Written by "
                       "esta.scripts.generate_ladder_items from information_ladder_scenarios.json; "
                       "do not edit by hand. See "
                       "docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md.",
        "protocol": PROTOCOL, "seed": seed, "scenarios_sha256": scenarios_sha256, "items": list(items),
    }, indent=1, ensure_ascii=False) + "\n"
