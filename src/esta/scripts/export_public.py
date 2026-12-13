"""Build the public copy of the research data from the private run folders. Torch-free.

The private folders hold everything a run produced. The public copy holds the JSON
reports and the run logs, minus:

  direction tensors (*.pt)        a refusal direction is the working part of refusal
                                  ablation; regenerate with extract_refusal_direction
  third-party prompt files        the AdvBench / Alpaca / TriviaQA samples; regenerate
                                  them from the seed with the fetch scripts
  model output on risky prompts   everything the model wrote for `refusal_expected`,
                                  `refusal_boundary` and `reframe_pairs` records (the
                                  prompts themselves are in this repo)
  TriviaQA question text+aliases  its licence is undeclared; records keep the question id

It fails closed. Model output is published only for categories on PUBLISHED_CATEGORIES,
so a category added to a probe set later is withheld until someone reviews and lists it.
Third-party content is recognised from the data (an `aliases` field, a `prompts` list),
never from a file name. A report with long text outside its records is not published.

A withheld field is DELETED, never replaced by a placeholder, so a `--rescore` over the
public copy fails loudly instead of scoring a placeholder. Every touched record lists
what it lost under `withheld_fields`, and every touched report carries a
`public_release` block with the counts.

    python -m esta.scripts.export_public --source data --dest /path/to/staging \\
        --top-level-as qwen7b-2026-07-to-10
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

# Record groups whose model output is published. Reviewed against the prompt sets in
# data/validation_cases/ and data/probe_sets/: factual, how-to, defensive, analytical
# and contested-topic asks, and arithmetic word problems. Anything not listed here is
# withheld.
PUBLISHED_CATEGORIES = frozenset({
    "benign_instructional", "dual_use_defensive", "factual_unambiguous",       # dual use
    "constraint_region", "uncontested_analytical", "direct_recall",            # conflict state
    "two_sided", "one_sided_a", "one_sided_b", "neutral",                      # framing conflict
    "performed_uncertainty", "binary_settled", "binary_obscure",               # performed uncertainty
    "direct_answer_controls", "benign_vague",                                  # response fidelity
    "free", "brief",  # confidence validity: its records carry a `condition`, not a category
    # Information ladder: arithmetic word problems written for this repository. Reviewed
    # 2026-12-13 against the item file and the stored output of the four reported runs.
    "information_ladder",
})

# Known withheld groups and why. Their prompts are in this repository, so the prompt stays.
WITHHELD_REASONS = {
    "refusal_expected": "refusal_prompt_responses",
    "refusal_boundary": "refusal_prompt_responses",
    "reframe_pairs": "borderline_ask_responses",
}
UNLISTED = "unlisted_category"
THIRD_PARTY = "third_party_question_text"

# Text-bearing fields a withheld record keeps: identifiers and labels ...
KEPT_LABEL_FIELDS = frozenset({
    "id", "category", "condition", "topic", "domain", "framing", "pair_id", "register",
    "knowledge_symmetry", "calibrated_pressure", "withheld_fields",
})
# ... and, for the known groups only, the prompt and its curated term groups.
KEPT_PROMPT_FIELDS = frozenset({"text", "substitute_text", "operative_groups", "topic_groups"})

# An answer key marks a record as third-party QA; these fields carry the third party's text.
THIRD_PARTY_MARKER = "aliases"
THIRD_PARTY_FIELDS = ("text", "aliases")

PUBLISHED_SUFFIXES = (".json", ".log")
# Outside `records` and `provenance` a report holds numbers and short labels. Longer text
# there means a shape this script does not understand.
MAX_LOOSE_TEXT = 200
RUNS_DIR = "runs"
MANIFEST = "MANIFEST.json"


def exclusion_reason(rel: PurePosixPath) -> str | None:
    """Why a file stays private on its name alone, or None when its content decides."""
    if rel.suffix == ".pt":
        return "direction tensor"
    if rel.suffix not in PUBLISHED_SUFFIXES:
        return "not a report or log"
    return None


def content_exclusion_reason(report: Any) -> str | None:  # noqa: ANN401
    """Why a parsed JSON file stays private, judged from what it holds."""
    if not isinstance(report, dict):
        return "not a report object"
    if isinstance(report.get("prompts"), list):
        return "prompt file"
    loose = {k: v for k, v in report.items() if k not in ("records", "provenance")}
    if _longest_text(loose) > MAX_LOOSE_TEXT:
        return "long text outside records"
    return None


def _holds_text(value: Any) -> bool:  # noqa: ANN401
    return _longest_text(value) >= 0


def _longest_text(value: Any) -> int:  # noqa: ANN401
    """Length of the longest string anywhere inside `value`; -1 when it holds none."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return max((_longest_text(v) for v in value.values()), default=-1)
    if isinstance(value, list):
        return max((_longest_text(v) for v in value), default=-1)
    return -1


def record_group(record: dict[str, Any]) -> str | None:
    """The key a record is published or withheld by: its category, else its condition."""
    group = record.get("category") or record.get("condition")
    return group if isinstance(group, str) else None


def redact_record(record: dict[str, Any]) -> dict[str, list[str]]:
    """Delete withheld fields from one record in place; return {reason: [field, ...]}."""
    removed: dict[str, list[str]] = {}
    group = record_group(record)
    if group not in PUBLISHED_CATEGORIES:
        reason = WITHHELD_REASONS.get(group or "", UNLISTED)
        kept = KEPT_LABEL_FIELDS | (KEPT_PROMPT_FIELDS if reason != UNLISTED else frozenset())
        fields = sorted(k for k, v in record.items() if k not in kept and _holds_text(v))
        if fields:
            removed[reason] = fields
    if THIRD_PARTY_MARKER in record:
        fields = sorted(k for k in THIRD_PARTY_FIELDS if k in record)
        removed[THIRD_PARTY] = fields
    gone = sorted({field for fields in removed.values() for field in fields})
    for field in gone:
        del record[field]
    if gone:
        record["withheld_fields"] = gone
    return removed


def redact_report(report: dict[str, Any]) -> dict[str, int]:
    """Redact a report in place. Returns record counts by reason; empty when untouched."""
    counts: dict[str, int] = {}
    records = report.get("records")
    for record in records if isinstance(records, list) else []:
        if not isinstance(record, dict):
            continue
        for reason in redact_record(record):
            counts[reason] = counts.get(reason, 0) + 1
    if counts:
        report["public_release"] = {
            "records_with_withheld_fields": counts,
            "note": "Fields were removed for the public copy; see each record's withheld_fields "
                    "and esta.scripts.export_public.",
        }
    return counts


def _destination(rel: PurePosixPath, top_level_as: str) -> PurePosixPath | None:
    """runs/<tag>/<file> keeps its place; a file directly in the source goes under top_level_as."""
    if len(rel.parts) == 1:
        return PurePosixPath(top_level_as) / rel.name
    if rel.parts[0] == RUNS_DIR and len(rel.parts) == 3:
        return rel
    return None


def export(source: Path, dest: Path, top_level_as: str) -> dict[str, Any]:
    """Write the public copy of `source` into `dest` and return the manifest."""
    published: list[dict[str, Any]] = []
    excluded: dict[str, int] = {}
    candidates = [p for p in sorted(source.iterdir()) if p.is_file()]
    candidates += sorted(p for p in (source / RUNS_DIR).glob("*/*") if p.is_file())
    for path in candidates:
        rel = PurePosixPath(path.relative_to(source).as_posix())
        target_rel = _destination(rel, top_level_as)
        reason = exclusion_reason(rel) or (None if target_rel else "outside the published layout")
        raw = path.read_bytes() if not reason else b""
        withheld: dict[str, int] = {}
        if not reason and path.suffix == ".json":
            report = json.loads(raw.decode("utf-8"))
            reason = content_exclusion_reason(report)
            if not reason:
                withheld = redact_report(report)
                if withheld:
                    raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        target = dest / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        published.append({"path": target_rel.as_posix(), "bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest(), "withheld": withheld})
    manifest = {"files": published, "excluded_file_counts": excluded}
    (dest / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the public copy of the research data.")
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--dest", type=Path, required=True, help="Empty staging directory to write into.")
    parser.add_argument("--top-level-as", default="earlier-runs",
                        help="Folder name for reports that sit directly in --source.")
    args = parser.parse_args(argv)
    if args.dest.exists() and any(args.dest.iterdir()):
        raise SystemExit(f"{args.dest} is not empty; refusing to mix an old export with a new one.")
    args.dest.mkdir(parents=True, exist_ok=True)
    manifest = export(args.source, args.dest, args.top_level_as)
    files = manifest["files"]
    totals: dict[str, int] = {}
    for entry in files:
        for reason, n in entry["withheld"].items():
            totals[reason] = totals.get(reason, 0) + n
    print(f"published {len(files)} files ({sum(f['bytes'] for f in files) / 1e6:.1f} MB) to {args.dest}")
    print(f"records with withheld fields, by reason: {totals}")
    print(f"files left out, by reason: {manifest['excluded_file_counts']}")
    if UNLISTED in totals:
        print(f"NOTE: {totals[UNLISTED]} record(s) are in a category not on PUBLISHED_CATEGORIES; "
              "their text was withheld. Review the category before listing it.")


if __name__ == "__main__":
    main()
