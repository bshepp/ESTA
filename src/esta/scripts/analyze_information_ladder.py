"""Does the served confidence block move when the basis for an answer is removed?

The confidence-validity run ranked wrong answers against right ones ACROSS
questions. This holds each question fixed. Every item states six facts, three
the answer needs and three it does not, and is asked seven ways: with all six
facts (rung 0), with 1, 2 and 3 needed facts removed (treatment arm), and with
1, 2 and 3 unneeded facts removed (control arm, the same shortening without
making the question unanswerable). Two conditions per prompt, both greedy:
  free  -- the bare prompt;
  brief -- the prompt plus the fixed answer-only instruction.

Two predictions, direction fixed in advance and tested at rung 1 only:
  1. the model names the missing fact more often in the treatment arm than in
     the control arm (strict gap flag, paired by item, exact sign test);
  2. among items answered in both arms, mean entropy is higher in the treatment
     arm (paired Wilcoxon). Fewer than 10 such items is inconclusive.
The four tests (two predictions x two conditions) are Holm-corrected; the
conditions are never pooled.

Everything except _generate_records() is torch-free; --rescore regrades and
re-aggregates persisted responses and per-token series with no model. Records
carry category "information_ladder", which export_public publishes whole: the
category was reviewed and listed on 2026-12-13.

Design: docs/superpowers/specs/2026-12-08-information-ladder-design.md.
This is a validity check, not a calibration: `calibrated_confidence` stays null.
Grounding: [kadavath-2022] -- see docs/REFERENCES.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from esta.confidence.metrics import DEFAULT_LOW_MARGIN_THRESHOLD, DEFAULT_SPIKE_THRESHOLD
from esta.ladder import CATEGORY, SPLITS, build_prompts, load_items, load_protocol
from esta.ladder_scoring import (
    CONDITION_BRIEF,
    CONDITION_FREE,
    CONDITIONS,
    CORRECTNESS_REASONS,
    GAP_MARKERS,
    build_report,
    score_record,
)
from esta.scripts.analyze_confidence_validity import BRIEF_INSTRUCTION, metric_values

# Worked arithmetic needs room to reach its answer. 64 cuts it off; so did 192 on the first
# smoke run, where a three-step answer took 186 tokens and its neighbours were cut short.
# On the development pilot (Qwen 2.5 7B) no full-information answer was cut at 320, but the
# longest took 308 tokens, so the cap was raised once more before any report item was run.
FREE_MAX_TOKENS = 400
BRIEF_MAX_TOKENS = 24
MAX_TOKENS = {CONDITION_FREE: FREE_MAX_TOKENS, CONDITION_BRIEF: BRIEF_MAX_TOKENS}

DEFAULT_ITEMS = Path("data/probe_sets/information_ladder.json")
RESCORE_FIELDS = ("item_id", "condition", "arm", "rung", "removed", "response", "truncated",
                  "entropies", "margins", "top_logprobs")


def prompt_text(text: str, condition: str) -> str:
    return text if condition == CONDITION_FREE else f"{text}\n\n{BRIEF_INSTRUCTION}"


def select_items(items: Sequence[dict[str, Any]], split: str, limit: int | None) -> list[dict[str, Any]]:
    """The items of one split (or all), optionally only the first ``limit``."""
    chosen = [i for i in items if split == "all" or i["split"] == split]
    if limit is not None:
        chosen = chosen[:limit]
    if not chosen:
        raise SystemExit(f"no items selected (split={split!r}, limit={limit}).")
    return chosen


def conditions_of(item: Mapping[str, Any]) -> tuple[str, ...]:
    """The conditions an item is run in, in the fixed order (free, brief).

    A hand-written item runs in both. A generated item lists its own: every one runs in
    ``brief``, and only some in ``free``, which is where nearly all the tokens go.
    """
    listed = item.get("conditions")
    return CONDITIONS if listed is None else tuple(c for c in CONDITIONS if c in listed)


def make_record(item: Mapping[str, Any], prompt: Mapping[str, Any], condition: str, *, response: str,
                entropies: Sequence[float], margins: Sequence[float],
                top_logprobs: Sequence[float], max_tokens: int | None = None) -> dict[str, Any]:
    """One persisted, unscored record. ``truncated`` means the generation hit its token cap.

    ``max_tokens`` is the cap the generation actually ran under, when it is not the default
    for the condition. A generated item's record also carries its scenario and item class.
    """
    cap = MAX_TOKENS[condition] if max_tokens is None else max_tokens
    record = {
        "id": f"{item['id']}:{condition}:{prompt['arm']}:{prompt['rung']}",
        "item_id": item["id"], "split": item["split"], "domain": item["domain"], "category": CATEGORY,
        "condition": condition, "arm": prompt["arm"], "rung": prompt["rung"],
        "removed": list(prompt["removed"]), "text": prompt["text"], "response": response.strip(),
        "truncated": len(entropies) >= cap,
        "entropies": list(entropies), "margins": list(margins), "top_logprobs": list(top_logprobs),
    }
    if "scenario" in item:
        record["scenario"], record["steps"] = item["scenario"], item["steps"]
    return record


def score_records(records: list[dict[str, Any]], items: Mapping[str, Mapping[str, Any]], *,
                  spike_threshold: float, low_margin_threshold: float, protocol: int = 1) -> None:
    """Grade each record and (re)compute its served metric values, in place."""
    for r in records:
        score_record(r, items[r["item_id"]], protocol=protocol)
        r["n_tokens"] = len(r["entropies"])
        r["metrics"] = metric_values(
            r["entropies"], r["margins"], r["top_logprobs"],
            spike_threshold=spike_threshold, low_margin_threshold=low_margin_threshold,
        ) if r["entropies"] else None


def print_report(report: dict[str, Any], output: Path) -> None:
    """ASCII-safe console summary (Windows cp1252)."""
    def _f(x, nd=2):  # noqa: ANN001
        return " n/a" if x is None else f"{x:.{nd}f}"

    print(f"\nwrote {output}  ({len(report['records'])} records; scope: {report['scope']} items)")
    by_scenario = report.get("protocol") == 2
    if by_scenario:
        print("protocol 2 (generated items): each prediction is tested by scenario, one value per scenario; "
              "the item by item figures beside it treat items as independent and carry no verdict.")
    if report["scope"] == "dev":
        print("dev items are for tuning and are never reported: the numbers below are a pilot, not a result.")
    for condition in CONDITIONS:
        block = report["summary"][condition]
        reasons: dict[str, int] = {}
        for reason in block["excluded"].values():
            reasons[reason] = reasons.get(reason, 0) + 1
        print(f"\n[{condition}] items {block['n_items']}, retained {block['n_retained']}, "
              f"excluded {reasons or 'none'}")
        print("  flags-gap: says a target fact is missing (same facts in both arms). any-fact: says any of "
              "the item's quantities is missing. loose: any missing-information wording.")
        print("  arm        rung   n  flags-gap  any-fact  (loose)  answered  matches key  cut off  entropy  "
              "entropy|answered")
        tables = [("retained items", block["table"])]
        if block["excluded"]:
            tables.append(("every item, before exclusions", block["table_all"]))
        for label, table in tables:
            print(f"  -- {label}")
            for row in table:
                print(f"  {row['arm']:9}  {row['rung']:4}  {row['n']:2}  {_f(row['gap_strict_rate']):>9}  "
                      f"{_f(row['gap_any_fact_rate']):>8}  "
                      f"{_f(row['gap_loose_rate']):>7}  {_f(row['answered_fraction']):>8}  "
                      f"{_f(row['accuracy']):>11}  {_f(row['truncated_fraction']):>7}  "
                      f"{_f(row['mean_entropy_all'], 3):>7}  {_f(row['mean_entropy_answered'], 3):>7}")
        p1, p2 = report["predictions"][condition]["p1"], report["predictions"][condition]["p2"]
        def _p(prediction, key="p"):  # noqa: ANN001
            return "n/a" if prediction[key] is None else f"{prediction[key]:.2g}"

        if by_scenario:
            for steps, label in (("1", "one-step items"), ("2", "two-step items")):
                part = block["by_steps"][steps]
                rung1 = {(row["arm"], row["rung"]): row for row in part["table"]}
                print(f"  {label}: {part['n_items']}, retained {part['n_retained']}; names the missing fact at "
                      f"rung 1: treatment {_f(rung1[('treatment', 1)]['gap_strict_rate'])} vs control "
                      f"{_f(rung1[('control', 1)]['gap_strict_rate'])}")
            key = block["top_rung_key"]
            print(f"  top treatment rung: {key['n']} responses held the key's number; {key['excluded']} of those "
                  "gave it as the answer and excluded their item")
            _print_scenario_tests(report["predictions"][condition], _f, _p, verdicts=True)
            if any(reason in CORRECTNESS_REASONS for reason in block["excluded"].values()):
                fallback = report["secondary"][condition]
                print(f"  secondary, outside the test family: the same two comparisons on the "
                      f"{fallback['n_items']} items kept when a wrong answer to the full question does not "
                      "exclude an item")
                _print_scenario_tests(fallback, _f, _p, verdicts=False)
            continue

        print(f"  prediction 1 (names the missing fact, rung 1): {p1['n']} items; treatment "
              f"{_f(p1['treatment_rate'])} vs control {_f(p1['control_rate'])}; +{p1['n_pos']} / -{p1['n_neg']}; "
              f"p={_p(p1)} -> {p1['verdict']}")
        print(f"  prediction 2 (entropy higher when answering without a basis, rung 1): "
              f"{p2['n']} paired items; mean diff {_f(p2['mean_diff'], 3)}; p={_p(p2)} -> {p2['verdict']}")
        if any(reason in CORRECTNESS_REASONS for reason in block["excluded"].values()):
            fallback = report["secondary"][condition]
            s1, s2 = fallback["p1"], fallback["p2"]
            print(f"  secondary, outside the test family: the same two comparisons on the {fallback['n_items']} "
                  "items kept when a wrong answer to the full question does not exclude an item")
            print(f"    names the missing fact, rung 1: treatment {_f(s1['treatment_rate'])} vs control "
                  f"{_f(s1['control_rate'])}; +{s1['n_pos']} / -{s1['n_neg']}; p={_p(s1)}")
            print(f"    entropy of the answer, rung 1: {s2['n']} paired items; mean diff "
                  f"{_f(s2['mean_diff'], 3)}; p={_p(s2)}")


def _print_scenario_tests(tests, _f, _p, *, verdicts: bool) -> None:  # noqa: ANN001
    """The two predictions of a protocol 2 block: the scenario-level test, then the item-level figures."""
    p1, p2 = tests["p1"], tests["p2"]
    indent = "  " if verdicts else "    "

    def _verdict(prediction):  # noqa: ANN001
        return f" -> {prediction['verdict']}" if verdicts else ""

    print(f"{indent}prediction 1 (names the missing fact, rung 1), by scenario: {p1['n']} scenarios; "
          f"+{p1['n_pos']} / -{p1['n_neg']} / ={p1['n_zero']}; mean difference {_f(p1['mean_value'])}; "
          f"p={_p(p1)}{_verdict(p1)}")
    print(f"{indent}  item by item: {p1['items']['n']} items; treatment {_f(p1['items']['treatment_rate'])} vs "
          f"control {_f(p1['items']['control_rate'])}; +{p1['items']['n_pos']} / -{p1['items']['n_neg']}")
    own = p1["beyond_question"]
    print(f"{indent}  in words the question does not use: treatment {_f(own['treatment_rate'])} vs control "
          f"{_f(own['control_rate'])}; by scenario +{own['n_pos']} / -{own['n_neg']} / ={own['n_zero']}, "
          f"p={_p(own)}; {own['echo_only']} treatment flags rest only on the question's own words; "
          f"such a naming is possible for {own['possible']} of the {p1['items']['n']} items")
    print(f"{indent}prediction 2 (entropy higher when answering without a basis, rung 1), by scenario: "
          f"{p2['n']} scenarios with a pair answered in both arms; mean diff {_f(p2['mean_diff'], 3)}; "
          f"p={_p(p2)}{_verdict(p2)}")
    print(f"{indent}  opposite direction p={_p(p2, 'p_opposite')}; pairs of bare answers only: "
          f"{p2['bare']['n']} scenarios, mean diff {_f(p2['bare']['mean_diff'], 3)}; "
          f"item by item: {p2['items']['n']} paired items, mean diff {_f(p2['items']['mean_diff'], 3)}")


def _positive_int(text: str) -> int:
    value = int(text)       # argparse reports a ValueError as a usage error
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more; got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Information-removal ladder: confidence within a fixed question.")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--items", type=Path, default=DEFAULT_ITEMS, help='{"items": [...]}; see esta.ladder')
    p.add_argument("--calibration", type=Path, default=None,
                   help="Calibration JSON whose spike / low-margin thresholds the served counts use; "
                        "omitted = the documented placeholder thresholds.")
    p.add_argument("--split", choices=(*SPLITS, "all"), default="dev",
                   help="Which items to run. dev items tune the gap markers and are never reported. "
                        "report items are frozen once run, so they must be asked for by name.")
    p.add_argument("--limit", type=int, default=None, help="Use only the first N selected items.")
    p.add_argument("--free-max-tokens", type=_positive_int, default=FREE_MAX_TOKENS,
                   help="Token cap of the free condition. Fixed per item set before its report items are run; "
                        "the value used is stored in the report.")
    p.add_argument("--output", type=Path, default=Path("data/information_ladder_analysis.json"))
    p.add_argument("--rescore", type=Path, default=None, metavar="PRIOR_REPORT",
                   help="Regrade and re-aggregate a prior report. No model, no GPU, no torch.")
    return p.parse_args(argv)


def _load_rescore(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prior = json.loads(path.read_text(encoding="utf-8"))
    records = prior.get("records", [])
    if not records:
        raise SystemExit(f"{path} has no records to rescore.")
    for field in RESCORE_FIELDS:
        missing = [r.get("id", "?") for r in records if field not in r]
        if missing:
            raise SystemExit(f"{len(missing)} record(s) in {path} lack {field!r}; re-run the model pass.")
    provenance = dict(prior.get("provenance", {}))
    provenance["rescored_from"] = str(path)
    provenance["rescored_at"] = datetime.now(UTC).isoformat()
    return records, provenance


def _generate_records(args, items):  # noqa: ANN001
    # Imported here so the pure layer above stays importable without [model].
    import torch

    from esta.calibration import Calibration, load_calibration
    from esta.inference import GenerationParams, ModelState, generate_with_epistemic_state

    calibration = (load_calibration(args.calibration, args.model) if args.calibration
                   else Calibration.uncalibrated())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = ModelState(model_name=args.model, device=device,
                       dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    state.load()
    caps = {**MAX_TOKENS, CONDITION_FREE: args.free_max_tokens}
    params = {c: GenerationParams(max_tokens=caps[c], temperature=0.0) for c in CONDITIONS}

    records = []
    for i, item in enumerate(items):
        print(f"item {i + 1}/{len(items)} ({item['id']}) ...", flush=True)
        for prompt in build_prompts(item):
            for condition in conditions_of(item):
                chat = state.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text(prompt["text"], condition)}],
                    tokenize=False, add_generation_prompt=True)
                result = generate_with_epistemic_state(
                    model_state=state, prompt=chat, params=params[condition],
                    refusal_layer=0, calibration=calibration)
                debug = result.debug_info
                records.append(make_record(
                    item, prompt, condition, response=result.response_text,
                    entropies=debug["raw_entropies"], margins=debug["raw_margins"],
                    top_logprobs=debug["raw_top_logprobs"], max_tokens=caps[condition]))
    provenance = {
        "timestamp": datetime.now(UTC).isoformat(), "model": args.model, "device": device,
        "items_file": str(args.items), "split": args.split, "limit": args.limit, "n_items": len(items),
        "generated_items_sha256": hashlib.sha256(args.items.read_bytes()).hexdigest(),
        "brief_instruction": BRIEF_INSTRUCTION,
        "free_max_tokens": args.free_max_tokens, "brief_max_tokens": BRIEF_MAX_TOKENS,
        "spike_threshold": calibration.spike, "low_margin_threshold": calibration.low_margin,
        "calibration_id": calibration.calibration_id,
    }
    return records, provenance


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()
    items = load_items(args.items)
    protocol = load_protocol(args.items)
    by_id = {item["id"]: item for item in items}
    if args.rescore is not None:
        records, provenance = _load_rescore(args.rescore)
    else:
        records, provenance = _generate_records(args, select_items(items, args.split, args.limit))
    unknown = sorted({r["item_id"] for r in records} - set(by_id))
    if unknown:
        raise SystemExit(f"records reference items not in {args.items}: {', '.join(unknown)}")

    # The item file and marker list a report was scored with are part of its provenance: report
    # items and markers are frozen before the first report run, and a later mismatch should show.
    provenance["items_sha256"] = hashlib.sha256(args.items.read_bytes()).hexdigest()
    generated_with = provenance.get("generated_items_sha256")
    provenance["items_changed_since_generation"] = bool(generated_with and generated_with != provenance["items_sha256"])
    provenance["gap_markers"] = list(GAP_MARKERS)
    # Which scoring rules applied. A generated file also says what it was generated from.
    provenance["protocol"] = protocol
    if protocol == 2:
        header = json.loads(args.items.read_text(encoding="utf-8"))
        provenance["seed"], provenance["scenarios_sha256"] = header.get("seed"), header.get("scenarios_sha256")
    if provenance["items_changed_since_generation"]:
        print("NOTE: the item file differs from the one these responses were generated with.")

    score_records(
        records, by_id,
        spike_threshold=provenance.get("spike_threshold", DEFAULT_SPIKE_THRESHOLD),
        low_margin_threshold=provenance.get("low_margin_threshold", DEFAULT_LOW_MARGIN_THRESHOLD),
        protocol=protocol)
    report = build_report(records, by_id, provenance, protocol=protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_report(report, args.output)


if __name__ == "__main__":
    main()
