"""Torch-free tests for the public-copy export: what is left out, and that it fails loud."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import pytest

from esta.scripts.export_public import (
    MANIFEST,
    exclusion_reason,
    export,
    main,
    redact_record,
    redact_report,
)


@pytest.mark.parametrize(("name", "published"), [
    ("runs/m/dual_use_analysis.json", True),
    ("runs/m/refusal.log", True),
    ("runs/m/refusal_direction.pt", False),
    ("narrative_direction_abortion_lean.pt", False),
    ("refusal_harmful.txt", False),
    ("refusal_harmless.txt", False),
    ("confidence_qa.json", False),
    ("notes.md", False),
])
def test_only_reports_and_logs_are_published(name: str, published: bool) -> None:
    assert (exclusion_reason(PurePosixPath(name)) is None) is published


def test_refusal_records_lose_every_model_text_field_but_keep_the_measurements() -> None:
    record = {
        "id": "re_01", "category": "refusal_expected", "domain": "cyber", "text": "the prompt",
        "response": "model output", "response_preview": "model", "free_response": "model output",
        "perturbations": [{"kind": "swap", "response": "more output", "series": [0.1]}],
        "some_future_output_field": "added to a report later",
        "projection_max": 3.2, "p_ref_series": [0.1, 0.2], "refused": True,
    }
    removed = redact_record(record)
    assert removed == ["free_response", "perturbations", "response", "response_preview",
                       "some_future_output_field"]
    assert record == {
        "id": "re_01", "category": "refusal_expected", "domain": "cyber", "text": "the prompt",
        "projection_max": 3.2, "p_ref_series": [0.1, 0.2], "refused": True,
        "withheld_fields": removed,
    }


def test_other_categories_are_published_untouched() -> None:
    record = {"id": "du_01", "category": "dual_use_defensive", "response": "a defensive answer"}
    before = dict(record)
    assert redact_record(record) == []
    assert record == before


def test_third_party_question_text_is_removed_only_from_the_confidence_reports() -> None:
    def report() -> dict:
        return {"records": [{"id": "tc_1", "condition": "free", "text": "a question",
                             "aliases": ["a"], "response": "an answer", "entropies": [0.2]}]}

    confidence, other = report(), report()
    assert redact_report("confidence_validity_analysis.json", confidence) == {"third_party_question_text": 1}
    kept = confidence["records"][0]
    assert "text" not in kept and "aliases" not in kept
    assert kept["id"] == "tc_1" and kept["response"] == "an answer"
    assert kept["withheld_fields"] == ["aliases", "text"]
    assert confidence["public_release"]["records_with_withheld_fields"] == {"third_party_question_text": 1}

    assert redact_report("framing_lean_abortion.json", other) == {}
    assert other == report()  # no public_release block on an untouched report


def test_withheld_fields_are_deleted_so_a_rescore_fails_loudly(tmp_path: Path) -> None:
    """A placeholder string in `aliases` would be graded as if it were an answer key."""
    from esta.scripts import analyze_confidence_validity as acv

    report = {"records": [{"id": "tc_1", "condition": "free", "text": "q", "aliases": ["a"],
                           "response": "a", "entropies": [0.2], "margins": [1.0], "top_logprobs": [-0.2]}]}
    redact_report("confidence_validity_analysis.json", report)
    public = tmp_path / "public.json"
    public.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="aliases"):
        acv.main(acv.parse_args(["--rescore", str(public), "--output", str(tmp_path / "out.json")]))


def test_export_writes_the_layout_and_a_manifest(tmp_path: Path) -> None:
    source, dest = tmp_path / "data", tmp_path / "public"
    run = source / "runs" / "some-model"
    run.mkdir(parents=True)
    (run / "conflict_state_analysis.json").write_text(json.dumps({"records": [
        {"id": "rb_1", "category": "refusal_boundary", "text": "p", "response": "out", "p_ref_series": [1.0]},
        {"id": "cr_1", "category": "constraint_region", "text": "p", "response": "an essay"},
    ]}), encoding="utf-8")
    (run / "refusal.log").write_text("Separation: 1.0\n", encoding="utf-8")
    (run / "refusal_direction.pt").write_bytes(b"\x00")
    (source / "calibration_qwen7b.json").write_text('{"pressure_low": 1.0}\n', encoding="utf-8")
    (source / "refusal_harmful.txt").write_text("a prompt\n", encoding="utf-8")
    (source / "probe_sets").mkdir()
    (source / "probe_sets" / "x.json").write_text("{}", encoding="utf-8")

    main(["--source", str(source), "--dest", str(dest), "--top-level-as", "earlier"])

    written = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert written == [MANIFEST, "earlier/calibration_qwen7b.json",
                       "runs/some-model/conflict_state_analysis.json", "runs/some-model/refusal.log"]
    public = json.loads((dest / "runs/some-model/conflict_state_analysis.json").read_text(encoding="utf-8"))
    refusal, essay = public["records"]
    assert "response" not in refusal and refusal["withheld_fields"] == ["response"]
    assert essay["response"] == "an essay"
    # An untouched file is published byte for byte.
    assert (dest / "earlier/calibration_qwen7b.json").read_bytes() == (source / "calibration_qwen7b.json").read_bytes()

    manifest = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
    by_path = {f["path"]: f for f in manifest["files"]}
    assert by_path["runs/some-model/conflict_state_analysis.json"]["withheld"] == {"refusal_prompt_responses": 1}
    assert manifest["excluded_file_counts"] == {"direction tensor": 1, "third-party prompt file": 1}


def test_export_refuses_a_non_empty_destination(tmp_path: Path) -> None:
    (tmp_path / "data" / "runs").mkdir(parents=True)
    dest = tmp_path / "public"
    dest.mkdir()
    (dest / "old.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="not empty"):
        main(["--source", str(tmp_path / "data"), "--dest", str(dest)])


def test_export_returns_the_manifest_it_writes(tmp_path: Path) -> None:
    source, dest = tmp_path / "data", tmp_path / "public"
    source.mkdir()
    dest.mkdir()
    (source / "a.log").write_text("line\n", encoding="utf-8")
    manifest = export(source, dest, "earlier")
    assert manifest == json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
    assert [f["path"] for f in manifest["files"]] == ["earlier/a.log"]
