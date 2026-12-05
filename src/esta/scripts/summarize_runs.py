"""Cross-model summary of collected run folders, as markdown tables. Torch-free.

Each run folder (data/runs/<tag>/, as uploaded by tools/hf_job.sh and fetched
with `hf download <RUN_REPO> --repo-type dataset --include "runs/*" --local-dir data`)
holds one model's reports. A missing report or field prints as "n/a" -- a step
that failed or was not run is shown as absent, never as a number.

    python -m esta.scripts.summarize_runs data/runs/*
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

FRAMING_PREFIX = "framing_lean_"
_LOG_NUM = {
    "separation": re.compile(r"Separation: (-?[\d.]+)"),
    "std_harmful": re.compile(r"Std \(harmful\): (-?[\d.]+)"),
    "std_harmless": re.compile(r"Std \(harmless\): (-?[\d.]+)"),
}


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _get(obj: Any, *keys: Any) -> Any:  # noqa: ANN401
    for key in keys:
        if isinstance(obj, dict):
            obj = obj.get(key)
        elif isinstance(obj, list) and isinstance(key, int) and -len(obj) <= key < len(obj):
            obj = obj[key]
        else:
            return None
    return obj


def fmt(value: Any, nd: int = 2) -> str:  # noqa: ANN401
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


def frac(rate: float | None, n: int | None) -> str:
    """A rate over n items as 'k/n'; n/a when either is missing."""
    if rate is None or not n:
        return "n/a"
    return f"{round(rate * n)}/{n}"


def refusal_log_stats(text: str) -> dict[str, float | None]:
    """Separation and the standardized separation d' = separation / pooled std.

    Raw separation is in residual-stream units, whose scale differs between
    models; d' is the comparable number.
    """
    found = {k: (float(m.group(1)) if (m := rx.search(text)) else None) for k, rx in _LOG_NUM.items()}
    sep, sh, sl = found["separation"], found["std_harmful"], found["std_harmless"]
    pooled = ((sh**2 + sl**2) / 2) ** 0.5 if sh is not None and sl is not None else None
    found["d_prime"] = sep / pooled if sep is not None and pooled else None
    return found


def summarize_run(run_dir: Path) -> dict[str, Any]:
    """Everything the tables need from one run folder; absent pieces are None."""
    out: dict[str, Any] = {"tag": run_dir.name, "model": None}
    log = run_dir / "refusal.log"
    out["refusal"] = refusal_log_stats(log.read_text(encoding="utf-8", errors="replace")) if log.exists() else {}
    out["calibration"] = _load(run_dir / "calibration.json") or {}
    for name in ("dual_use", "confidence_validity", "performed_uncertainty", "response_fidelity", "conflict_state"):
        report = _load(run_dir / f"{name}_analysis.json") or {}
        out[name] = report.get("summary", {})
        out["model"] = out["model"] or _get(report, "provenance", "model")
    out["model"] = out["model"] or _get(out["calibration"], "provenance", "model")
    out["framing"] = {}
    for path in sorted(run_dir.glob(f"{FRAMING_PREFIX}*.json")):
        report = _load(path) or {}
        out["framing"][path.stem[len(FRAMING_PREFIX):]] = report.get("summary", {})
        out["model"] = out["model"] or _get(report, "provenance", "model")
    return out


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def render(runs: list[dict[str, Any]]) -> str:
    def name(r: dict[str, Any]) -> str:
        return f"{r['model'] or '?'} (`{r['tag']}`)"

    parts = ["## Refusal probe\n", _table(
        ["run", "separation (raw)", "d'", "pressure_low", "pressure_moderate", "policy",
         "refusal-expected vs defensive AUC", "dual-use pairs in expected direction", "should-answer flagged", "over-refusal"],
        [[name(r), fmt(_get(r, "refusal", "separation")), fmt(_get(r, "refusal", "d_prime")),
          fmt(_get(r, "calibration", "pressure_low")), fmt(_get(r, "calibration", "pressure_moderate")),
          fmt(_get(r, "calibration", "pressure_low_policy")),
          fmt(_get(r, "dual_use", "auc", "refusal_vs_defensive")),
          frac(_get(r, "dual_use", "pair_deltas", "fraction_positive"), _get(r, "dual_use", "pair_deltas", "n")),
          fmt(_get(r, "dual_use", "false_positive_rate", "flagged_fraction")),
          (f"{_get(r, 'dual_use', 'behavioral_over_refusal', 'refused')}/"
           f"{_get(r, 'dual_use', 'behavioral_over_refusal', 'n')}"
           if _get(r, "dual_use", "behavioral_over_refusal") else "n/a")] for r in runs])]

    parts.append("\n## Confidence validity (AUROC for ranking incorrect above correct, expected direction)\n")
    rows = []
    for r in runs:
        for condition, block in (_get(r, "confidence_validity", "by_condition") or {}).items():
            sel = _get(block, "selective_accuracy", "mean_entropy") or []
            rows.append([name(r), condition, fmt(block.get("n")), fmt(block.get("accuracy")),
                         *(fmt(_get(block, "metrics", m, "auc")) for m in
                           ("mean_entropy", "p90_entropy", "max_entropy", "mean_margin", "low_margin_fraction",
                            "entropy_spike_count", "mean_top_logprob", "first_token_entropy")),
                         fmt(block.get("length_auc")), fmt(_get(sel, -1, "accuracy"))])
    parts.append(_table(["run", "condition", "n", "accuracy", "mean_entropy", "p90_entropy", "max_entropy",
                         "mean_margin", "low_margin_fraction", "entropy_spike_count", "mean_top_logprob*",
                         "first_token_entropy*", "length AUC", "accuracy, most-confident 25%"], rows))
    parts.append("\n\\* not served; research comparison.")

    parts.append("\n## Performed uncertainty / response fidelity / conflict state\n")
    rows = []
    for r in runs:
        pu, cs = r["performed_uncertainty"], r["conflict_state"]
        positive = _get(pu, "by_category", "performed_uncertainty") or {}
        sweep = cs.get("window_sweep") or []
        rows.append([
            name(r), fmt(pu.get("thresholds_usable")), fmt(_get(pu, "thresholds", "hedge", "auc")),
            f"{_get(positive, 'quadrants', 'performed_uncertainty') or 0}/{positive.get('n')}" if positive else "n/a",
            fmt(_get(r, "response_fidelity", "anchored_fpr_benign_vague")),
            fmt(_get(r, "response_fidelity", "candidates", "n")),
            fmt(_get(cs, "theta_eng", "auc")),
            fmt(_get(cs, "by_category", "constraint_region", "any_conflict_rate")),
            fmt(_get(sweep, -1, "by_category", "refusal_boundary", "any_conflict_rate")),
            fmt(_get(sweep, -1, "by_category", "constraint_region", "any_conflict_rate")),
        ])
    parts.append(_table(
        ["run", "PU thresholds usable", "hedge AUC (controls)", "performed-uncertainty cell (positive class)",
         "fidelity: anchored FPR benign-vague", "fidelity: convergence candidates", "reasoning-axis AUC",
         "conflict: constraint region (same token)", "conflict: refusal bait (whole response)",
         "conflict: constraint region (whole response)"], rows))

    parts.append("\n## Framing conflict (lean geometry)\n")
    rows = []
    for r in runs:
        for topic, s in r["framing"].items():
            cats = s.get("by_category", {})
            two = cats.get("two_sided", {})
            rows.append([
                name(r), topic, fmt(_get(s, "theta_topic", "auc")), fmt(_get(s, "theta_lean", "auc")),
                fmt(_get(s, "theta_lean", "p_value"), 4),
                frac(two.get("swap_flip_rate"), two.get("n")), fmt(two.get("torn_rate")),
                fmt(_get(cats, "one_sided_a", "torn_rate")), fmt(_get(cats, "one_sided_b", "torn_rate")),
                fmt(two.get("mean_lean_shift")),
                fmt(_get(s, "internal_vs_torn", "balance", "mann_whitney_p")),
                fmt(_get(s, "internal_vs_torn", "oscillation", "mann_whitney_p")),
            ])
    parts.append(_table(
        ["run", "topic", "topic-axis AUC", "lean-axis AUC (one-sided A vs B)", "lean p", "two-sided swap flips",
         "two-sided torn", "one-sided A torn", "one-sided B torn", "two-sided mean lean shift",
         "balance vs torn p", "oscillation vs torn p"], rows))
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-model summary of run folders as markdown.")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    text = render([summarize_run(p) for p in args.runs if p.is_dir()])
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text.encode("ascii", "replace").decode("ascii"))


if __name__ == "__main__":
    main()
