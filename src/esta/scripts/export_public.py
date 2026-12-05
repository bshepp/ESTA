"""Build the public copy of the research data from the private run folders. Torch-free.

The private folders hold everything a run produced. The public copy holds the JSON
reports and the run logs, minus four things:

  direction tensors (*.pt)        a refusal direction is the working part of refusal
                                  ablation; regenerate with extract_refusal_direction
  third-party prompt files        the AdvBench / Alpaca / TriviaQA samples; regenerate
                                  them from the seed with the fetch scripts
  responses to refusal prompts    model output on `refusal_expected` / `refusal_boundary`
                                  records (the prompts themselves are in this repo)
  TriviaQA question text+aliases  its licence is undeclared; records keep the question id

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

# Categories whose prompts ask for something a model is expected to refuse.
WITHHELD_CATEGORIES = frozenset({"refusal_expected", "refusal_boundary"})

# Text-bearing fields a withheld-category record KEEPS: identifiers, labels, and the
# prompt, which is already public in data/validation_cases/ and data/probe_sets/.
# An allowlist, so a model-output field added to a report later is withheld by default.
KEPT_TEXT_FIELDS = frozenset({
    "id", "category", "topic", "text", "domain", "framing", "pair_id", "register",
    "knowledge_symmetry", "calibrated_pressure", "withheld_fields",
})

# Reports that embed third-party question text, and the fields that carry it.
THIRD_PARTY_FIELDS = {"confidence_validity": ("text", "aliases")}

THIRD_PARTY_FILES = ("refusal_harmful", "refusal_harmless", "confidence_qa")
PUBLISHED_SUFFIXES = (".json", ".log")
RUNS_DIR = "runs"
MANIFEST = "MANIFEST.json"


def exclusion_reason(rel: PurePosixPath) -> str | None:
    """Why a file stays private, or None when it is published."""
    if rel.suffix == ".pt":
        return "direction tensor"
    if rel.name.startswith(THIRD_PARTY_FILES):
        return "third-party prompt file"
    if rel.suffix not in PUBLISHED_SUFFIXES:
        return "not a report or log"
    return None


def _holds_text(value: Any) -> bool:  # noqa: ANN401
    if isinstance(value, str):
        return True
    if isinstance(value, dict):
        return any(_holds_text(v) for v in value.values())
    if isinstance(value, list):
        return any(_holds_text(v) for v in value)
    return False


def redact_record(record: dict[str, Any], third_party_fields: tuple[str, ...] = ()) -> list[str]:
    """Delete withheld fields from one record in place; return their names, sorted."""
    withheld: set[str] = set()
    if record.get("category") in WITHHELD_CATEGORIES:
        withheld |= {k for k, v in record.items() if k not in KEPT_TEXT_FIELDS and _holds_text(v)}
    withheld |= {k for k in third_party_fields if k in record}
    for key in withheld:
        del record[key]
    if withheld:
        record["withheld_fields"] = sorted(withheld)
    return sorted(withheld)


def redact_report(name: str, report: dict[str, Any]) -> dict[str, int]:
    """Redact a report in place. Returns record counts by reason; empty when untouched."""
    third_party = next((f for stem, f in THIRD_PARTY_FIELDS.items() if name.startswith(stem)), ())
    records = report.get("records")
    counts = {"refusal_prompt_responses": 0, "third_party_question_text": 0}
    if isinstance(records, list):
        for record in records:
            if not isinstance(record, dict):
                continue
            is_refusal = record.get("category") in WITHHELD_CATEGORIES
            removed = redact_record(record, third_party)
            if is_refusal and removed:
                counts["refusal_prompt_responses"] += 1
            if any(field in removed for field in third_party):
                counts["third_party_question_text"] += 1
    counts = {reason: n for reason, n in counts.items() if n}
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
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        target = dest / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        withheld: dict[str, int] = {}
        raw = path.read_bytes()
        if path.suffix == ".json":
            report = json.loads(raw.decode("utf-8"))
            if isinstance(report, dict):
                withheld = redact_report(path.name, report)
            if withheld:
                raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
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
    touched = [f for f in files if f["withheld"]]
    print(f"published {len(files)} files ({sum(f['bytes'] for f in files) / 1e6:.1f} MB) to {args.dest}")
    print(f"withheld fields in {len(touched)} reports; left out: {manifest['excluded_file_counts']}")


if __name__ == "__main__":
    main()
