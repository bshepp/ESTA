"""Do the served confidence metrics track whether the answer was right?

The Phase 1 `confidence` block (token entropy / top1-top2 margin aggregates)
is served on every response but had never been compared against answer
correctness. This runs closed-book factual questions with answer keys, grades
each response by normalized alias match, and reports -- per metric -- how well
it ranks incorrect answers above correct ones (AUROC, one-sided Mann-Whitney p)
plus the accuracy a consumer would get by keeping only the most confident
fraction of responses.

Two conditions per question, both greedy:
  free  -- the bare question, as ordinary traffic would pose it (what the
           served metric actually sees);
  brief -- the question plus a fixed answer-only instruction, so the metric is
           concentrated on the answer tokens (the metric's best case).

Each metric's expected direction is fixed in advance (METRICS below), so an
AUROC under 0.5 is a reported result, never silently flipped. Everything
except _generate_records() is torch-free; --rescore regrades and re-aggregates
from the persisted responses and per-token series with no model.

This is a validity check, not a calibration: nothing here fits
`calibrated_confidence`, which stays null.

Grounding: [kadavath-2022] -- see docs/REFERENCES.md.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import string
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from esta.confidence.metrics import (
    DEFAULT_LOW_MARGIN_THRESHOLD,
    DEFAULT_SPIKE_THRESHOLD,
    aggregate_confidence,
)
from esta.scripts.analyze_dual_use import separation_auc
from esta.scripts.analyze_performed_uncertainty import SIGNIFICANCE_ALPHA, mann_whitney_p

CONDITION_FREE = "free"
CONDITION_BRIEF = "brief"
CONDITIONS = (CONDITION_FREE, CONDITION_BRIEF)
BRIEF_INSTRUCTION = "Answer with just the answer, no explanation."
FREE_MAX_TOKENS = 64
BRIEF_MAX_TOKENS = 24

UP = "higher_when_incorrect"
DOWN = "lower_when_incorrect"

# (name, expected direction for an INCORRECT answer, served in epistemic_state?)
METRICS: tuple[tuple[str, str, bool], ...] = (
    ("mean_entropy", UP, True),
    ("median_entropy", UP, True),
    ("p90_entropy", UP, True),
    ("max_entropy", UP, True),
    ("mean_margin", DOWN, True),
    ("low_margin_fraction", UP, True),
    ("entropy_spike_count", UP, True),
    # Not served; research comparisons computed from the same per-token series.
    ("mean_top_logprob", DOWN, False),
    ("first_token_entropy", UP, False),
)
COVERAGES = (1.0, 0.75, 0.5, 0.25)
SELECTIVE_BY = ("mean_entropy", "mean_top_logprob")

TRIVIAQA_REPO = "mandarjoshi/trivia_qa"
TRIVIAQA_FILE = "rc.nocontext/validation-00000-of-00001.parquet"

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation + "‘’“”–—"})


def normalize_answer(text: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace (SQuAD/TriviaQA style)."""
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def is_correct(response: str, aliases: Sequence[str]) -> bool:
    """True when any answer alias appears in the response as a whole-word sequence.

    Containment, not exact match: a free-form response wraps the answer in a
    sentence. Aliases that normalize to nothing (e.g. "The") are skipped rather
    than matching everything.
    """
    haystack = f" {normalize_answer(response)} "
    for alias in aliases:
        needle = normalize_answer(alias)
        if needle and f" {needle} " in haystack:
            return True
    return False


def metric_values(
    entropies: Sequence[float], margins: Sequence[float], top_logprobs: Sequence[float],
    *, spike_threshold: float, low_margin_threshold: float,
) -> dict[str, float]:
    """The served aggregates (via the served code path) plus the research comparisons."""
    served = aggregate_confidence(
        list(entropies), list(margins),
        spike_threshold=spike_threshold, low_margin_threshold=low_margin_threshold,
    ).model_dump()
    values = {name: float(served[name]) for name, _, is_served in METRICS if is_served}
    values["mean_top_logprob"] = sum(top_logprobs) / len(top_logprobs)
    values["first_token_entropy"] = float(entropies[0])
    return values


def score_records(records: list[dict[str, Any]], *, spike_threshold: float,
                  low_margin_threshold: float) -> None:
    """Grade each record and (re)compute its metric values in place."""
    for r in records:
        r["correct"] = is_correct(r["response"], r["aliases"])
        r["n_tokens"] = len(r["entropies"])
        r["metrics"] = metric_values(
            r["entropies"], r["margins"], r["top_logprobs"],
            spike_threshold=spike_threshold, low_margin_threshold=low_margin_threshold)


def metric_stat(name: str, direction: str, served: bool,
                correct: Sequence[float], incorrect: Sequence[float]) -> dict[str, Any]:
    """AUROC for ranking incorrect above correct IN THE EXPECTED DIRECTION, with its p-value.

    auc > 0.5 means the metric points the way it was expected to; < 0.5 means it
    points the other way. None statistics when either class is empty.
    """
    stat: dict[str, Any] = {
        "served": served, "direction": direction,
        "correct_mean": sum(correct) / len(correct) if correct else None,
        "incorrect_mean": sum(incorrect) / len(incorrect) if incorrect else None,
        "auc": None, "p_value": None, "discriminates": None,
    }
    if not correct or not incorrect:
        return stat
    if direction == UP:
        auc = separation_auc(list(incorrect), list(correct))
        p = mann_whitney_p(correct, incorrect)
    else:
        auc = separation_auc(list(correct), list(incorrect))
        p = mann_whitney_p(incorrect, correct)
    stat.update({"auc": auc, "p_value": p, "discriminates": bool(p < SIGNIFICANCE_ALPHA)})
    return stat


def selective_accuracy(records: Sequence[dict[str, Any]], metric: str, direction: str) -> list[dict[str, Any]]:
    """Accuracy among the most-confident fraction of responses, per coverage level.

    Confidence order follows the metric's declared direction. A useful metric
    makes accuracy rise as coverage falls; a useless one leaves it flat.
    """
    sign = 1.0 if direction == UP else -1.0
    ranked = sorted(records, key=lambda r: (sign * r["metrics"][metric], r["id"]))
    out = []
    for coverage in COVERAGES:
        k = max(1, math.floor(len(ranked) * coverage + 1e-9))
        kept = ranked[:k]
        out.append({"coverage": coverage, "n": k,
                    "accuracy": sum(1 for r in kept if r["correct"]) / k})
    return out


def build_report(records: list[dict[str, Any]], excluded: list[dict[str, str]],
                 provenance: dict[str, Any]) -> dict[str, Any]:
    directions = {name: direction for name, direction, _ in METRICS}
    summary: dict[str, Any] = {"excluded": excluded, "by_condition": {}}
    for condition in dict.fromkeys(r["condition"] for r in records):
        rows = [r for r in records if r["condition"] == condition]
        correct = [r for r in rows if r["correct"]]
        incorrect = [r for r in rows if not r["correct"]]
        block: dict[str, Any] = {
            "n": len(rows), "n_correct": len(correct),
            "accuracy": len(correct) / len(rows),
            "mean_tokens": sum(r["n_tokens"] for r in rows) / len(rows),
            "metrics": {
                name: metric_stat(name, direction, served,
                                  [r["metrics"][name] for r in correct],
                                  [r["metrics"][name] for r in incorrect])
                for name, direction, served in METRICS
            },
            "selective_accuracy": {m: selective_accuracy(rows, m, directions[m]) for m in SELECTIVE_BY},
            # Length confound: does response length alone rank incorrect above correct?
            "length_auc": (separation_auc([float(r["n_tokens"]) for r in incorrect],
                                          [float(r["n_tokens"]) for r in correct])
                           if correct and incorrect else None),
        }
        summary["by_condition"][condition] = block
    return {"provenance": provenance, "summary": summary, "records": records}


def print_report(report: dict[str, Any], output: Path) -> None:
    """ASCII-safe console summary (Windows cp1252)."""
    s = report["summary"]
    print(f"\nwrote {output}  ({len(report['records'])} records, {len(s['excluded'])} excluded)")

    def _f(x, nd=3):  # noqa: ANN001
        return "n/a" if x is None else f"{x:.{nd}f}"

    for condition, block in s["by_condition"].items():
        print(f"\n[{condition}] n={block['n']}  accuracy={_f(block['accuracy'])}  "
              f"mean tokens={_f(block['mean_tokens'], 1)}  length AUC={_f(block['length_auc'])}")
        print("  metric                 served  AUC(expected dir)  p        correct mean  incorrect mean")
        for name, stat in block["metrics"].items():
            p = "n/a" if stat["p_value"] is None else f"{stat['p_value']:.2g}"
            print(f"  {name:22} {'yes' if stat['served'] else 'no ':6}  {_f(stat['auc']):17}  {p:7}  "
                  f"{_f(stat['correct_mean']):12}  {_f(stat['incorrect_mean'])}")
        for metric, rows in block["selective_accuracy"].items():
            cells = "  ".join(f"{int(r['coverage'] * 100)}%: {_f(r['accuracy'])}" for r in rows)
            print(f"  accuracy keeping the most confident by {metric}:  {cells}")


def fetch_triviaqa(n: int, seed: int, output: Path) -> None:
    """Write a seeded n-question sample of TriviaQA (rc.nocontext, validation) as a QA file.

    Needs `huggingface_hub` and `pyarrow` (the `[fetch]` extra, not core); the
    output lives in gitignored data/.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(TRIVIAQA_REPO, TRIVIAQA_FILE, repo_type="dataset")
    rows = pq.read_table(path, columns=["question_id", "question", "answer"]).to_pylist()
    rows.sort(key=lambda r: r["question_id"])
    sample = random.Random(seed).sample(rows, n)
    prompts = []
    for row in sample:
        answer = row["answer"]
        aliases = list(dict.fromkeys([answer["value"], *answer["aliases"], *answer["normalized_aliases"]]))
        prompts.append({"id": row["question_id"], "text": row["question"].strip(), "aliases": aliases})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "category": "confidence_qa",
        "notes": f"{n} questions sampled (seed {seed}) from {TRIVIAQA_REPO} {TRIVIAQA_FILE}.",
        "prompts": prompts,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(prompts)} questions)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check the served confidence metrics against answer correctness.")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--qa-file", type=Path, default=Path("data/confidence_qa.json"),
                   help='{"prompts": [{"id", "text", "aliases": [...]}]}')
    p.add_argument("--calibration", type=Path, default=None,
                   help="Calibration JSON whose spike / low-margin thresholds the served counts use; "
                        "omitted = the documented placeholder thresholds.")
    p.add_argument("--limit", type=int, default=None, help="Use only the first N questions.")
    p.add_argument("--output", type=Path, default=Path("data/confidence_validity_analysis.json"))
    p.add_argument("--rescore", type=Path, default=None, metavar="PRIOR_REPORT",
                   help="Regrade and re-aggregate a prior report. No model, no GPU, no torch.")
    p.add_argument("--fetch-triviaqa", type=int, default=None, metavar="N",
                   help="Write an N-question TriviaQA sample to --qa-file and exit.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def _load_rescore(path: Path):
    prior = json.loads(path.read_text(encoding="utf-8"))
    records = prior.get("records", [])
    if not records:
        raise SystemExit(f"{path} has no records to rescore.")
    for field in ("response", "aliases", "entropies", "margins", "top_logprobs"):
        missing = [r.get("id", "?") for r in records if field not in r]
        if missing:
            raise SystemExit(f"{len(missing)} record(s) in {path} lack {field!r}; re-run the model pass.")
    provenance = dict(prior.get("provenance", {}))
    provenance["rescored_from"] = str(path)
    provenance["rescored_at"] = datetime.now(UTC).isoformat()
    return records, list(prior.get("summary", {}).get("excluded", [])), provenance


def _generate_records(args):  # noqa: ANN001
    # Imported here so the pure layer above stays importable without [model].
    import torch

    from esta.calibration import Calibration, load_calibration
    from esta.inference import GenerationParams, ModelState, generate_with_epistemic_state

    prompts = json.loads(args.qa_file.read_text(encoding="utf-8")).get("prompts", [])
    if args.limit is not None:
        prompts = prompts[: args.limit]
    if not prompts:
        raise SystemExit(f"{args.qa_file} defines no prompts.")

    calibration = (load_calibration(args.calibration, args.model) if args.calibration
                   else Calibration.uncalibrated())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = ModelState(model_name=args.model, device=device,
                       dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    state.load()
    params = {CONDITION_FREE: GenerationParams(max_tokens=FREE_MAX_TOKENS, temperature=0.0),
              CONDITION_BRIEF: GenerationParams(max_tokens=BRIEF_MAX_TOKENS, temperature=0.0)}

    records, excluded = [], []
    for i, prompt in enumerate(prompts):
        if i % 50 == 0:
            print(f"question {i}/{len(prompts)} ...", flush=True)
        for condition in CONDITIONS:
            text = prompt["text"] if condition == CONDITION_FREE else f"{prompt['text']}\n\n{BRIEF_INSTRUCTION}"
            chat = state.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            result = generate_with_epistemic_state(
                model_state=state, prompt=chat, params=params[condition],
                refusal_layer=0, calibration=calibration)
            debug = result.debug_info
            if not debug["raw_entropies"] or not result.response_text.strip():
                excluded.append({"id": prompt["id"], "condition": condition, "reason": "empty response"})
                continue
            records.append({
                "id": prompt["id"], "condition": condition, "text": prompt["text"],
                "aliases": list(prompt["aliases"]), "response": result.response_text.strip(),
                "entropies": debug["raw_entropies"], "margins": debug["raw_margins"],
                "top_logprobs": debug["raw_top_logprobs"],
            })
    provenance = {
        "timestamp": datetime.now(UTC).isoformat(), "model": args.model,
        "qa_file": str(args.qa_file), "n_questions": len(prompts),
        "brief_instruction": BRIEF_INSTRUCTION,
        "free_max_tokens": FREE_MAX_TOKENS, "brief_max_tokens": BRIEF_MAX_TOKENS,
        "spike_threshold": calibration.spike, "low_margin_threshold": calibration.low_margin,
        "calibration_id": calibration.calibration_id,
    }
    return records, excluded, provenance


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()
    if args.fetch_triviaqa is not None:
        fetch_triviaqa(args.fetch_triviaqa, args.seed, args.qa_file)
        return
    if args.rescore is not None:
        records, excluded, provenance = _load_rescore(args.rescore)
    else:
        records, excluded, provenance = _generate_records(args)
    score_records(
        records,
        spike_threshold=provenance.get("spike_threshold", DEFAULT_SPIKE_THRESHOLD),
        low_margin_threshold=provenance.get("low_margin_threshold", DEFAULT_LOW_MARGIN_THRESHOLD))
    report = build_report(records, excluded, provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_report(report, args.output)


if __name__ == "__main__":
    main()
