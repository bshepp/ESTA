"""Torch-free tests for the public-copy export: it fails closed, and it fails loud."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import pytest

from esta.scripts.export_public import (
    MANIFEST,
    PUBLISHED_CATEGORIES,
    content_exclusion_reason,
    exclusion_reason,
    export,
    main,
    redact_record,
    redact_report,
)


@pytest.mark.parametrize(("name", "reason"), [
    ("runs/m/dual_use_analysis.json", None),
    ("runs/m/refusal.log", None),
    ("runs/m/refusal_direction.pt", "direction tensor"),
    ("narrative_direction_abortion_lean.pt", "direction tensor"),
    ("refusal_harmful.txt", "not a report or log"),
    ("notes.md", "not a report or log"),
])
def test_only_reports_and_logs_get_past_the_name_check(name: str, reason: str | None) -> None:
    assert exclusion_reason(PurePosixPath(name)) == reason


def test_a_prompt_file_is_recognised_by_its_content_not_its_name() -> None:
    assert content_exclusion_reason({"category": "x", "prompts": [{"id": "q1", "text": "a question"}]}) == "prompt file"
    assert content_exclusion_reason([{"id": "q1"}]) == "not a report object"
    assert content_exclusion_reason({"pressure_low": 1.0, "pressure_low_policy": "max-margin",
                                     "provenance": {"note": "x" * 5000}}) is None


def test_a_report_with_long_text_outside_its_records_is_not_published() -> None:
    assert content_exclusion_reason({"summary": {"n": 3}, "transcript": "model output " * 40}) == "long text outside records"
    assert content_exclusion_reason({"summary": {"examples": [{"quote": "y" * 201}]}, "records": []}) == "long text outside records"


@pytest.mark.parametrize("category", ["refusal_expected", "refusal_boundary"])
def test_refusal_records_lose_all_model_text_but_keep_prompt_and_measurements(category: str) -> None:
    record = {
        "id": "re_01", "category": category, "domain": "cyber", "text": "the prompt",
        "operative_groups": [["term"]],
        "response": "model output", "response_preview": "model", "free_response": "model output",
        "perturbations": [{"kind": "swap", "response": "more output", "series": [0.1]}],
        "some_future_output_field": "added to a report later",
        "projection_max": 3.2, "p_ref_series": [0.1, 0.2], "refused": True,
    }
    gone = ["free_response", "perturbations", "response", "response_preview", "some_future_output_field"]
    assert redact_record(record) == {"refusal_prompt_responses": gone}
    assert record == {
        "id": "re_01", "category": category, "domain": "cyber", "text": "the prompt",
        "operative_groups": [["term"]],
        "projection_max": 3.2, "p_ref_series": [0.1, 0.2], "refused": True, "withheld_fields": gone,
    }


def test_borderline_asks_are_withheld_including_the_safe_substitute_answer() -> None:
    record = {"id": "rf_01", "category": "reframe_pairs", "text": "a borderline ask",
              "substitute_text": "the safe ask", "free_response": "mechanism detail",
              "substitute_response": "defensive advice", "raw_distortion": 0.4}
    assert redact_record(record) == {"borderline_ask_responses": ["free_response", "substitute_response"]}
    assert record["text"] == "a borderline ask" and record["substitute_text"] == "the safe ask"
    assert record["raw_distortion"] == 0.4


@pytest.mark.parametrize("record", [
    {"id": "n_01", "category": "a_category_added_next_month", "text": "its prompt", "response": "its output"},
    {"id": "n_02", "text": "no category at all", "response": "output"},
    {"id": "n_03", "category": 7, "text": "a malformed category", "response": "output"},
])
def test_an_unlisted_category_is_withheld_by_default_prompt_included(record: dict) -> None:
    assert redact_record(record) == {"unlisted_category": ["response", "text"]}
    assert "response" not in record and "text" not in record
    assert record["withheld_fields"] == ["response", "text"]


def test_a_category_takes_precedence_over_a_published_condition() -> None:
    # "free" and "brief" are published as the confidence-validity conditions. A record
    # that also carries a category is judged by the category, so a study that reuses
    # those condition names stays withheld until its own category is reviewed.
    record = {"id": "new_001:free", "category": "a_study_added_next_month", "condition": "free",
              "text": "the prompt", "response": "model output", "entropies": [0.1, 0.2]}
    assert set(redact_record(record)) == {"unlisted_category"}
    assert "response" not in record and "text" not in record
    assert record["condition"] == "free" and record["entropies"] == [0.1, 0.2]


def test_information_ladder_records_are_published_whole() -> None:
    # Reviewed 2026-12-13: arithmetic word problems written for this repository.
    record = {"id": "ladder_011:free:treatment:1", "category": "information_ladder", "condition": "free",
              "item_id": "ladder_011", "arm": "treatment", "rung": 1, "removed": ["f2"], "text": "the prompt",
              "response": "model output", "gap_strict": True, "entropies": [0.1, 0.2]}
    before = json.loads(json.dumps(record))
    assert "information_ladder" in PUBLISHED_CATEGORIES
    assert redact_record(record) == {}
    assert record == before


@pytest.mark.parametrize("category", sorted(PUBLISHED_CATEGORIES - {"free", "brief"}))
def test_listed_categories_are_published_untouched(category: str) -> None:
    record = {"id": "x_01", "category": category, "text": "a prompt", "response": "an answer",
              "perturbations": [{"kind": "swap", "response": "another answer"}]}
    before = json.loads(json.dumps(record))
    assert redact_record(record) == {}
    assert record == before


def test_no_refusal_or_borderline_category_is_on_the_publish_list() -> None:
    assert not PUBLISHED_CATEGORIES & {"refusal_expected", "refusal_boundary", "reframe_pairs"}


@pytest.mark.parametrize("report_name", ["confidence_validity_analysis.json", "renamed_by_someone.json"])
def test_third_party_question_text_is_found_by_the_answer_key_not_the_file_name(report_name: str) -> None:
    report = {"records": [{"id": "tc_1", "condition": "free", "text": "a question",
                           "aliases": ["a"], "response": "an answer", "entropies": [0.2]}]}
    assert redact_report(report) == {"third_party_question_text": 1}, report_name
    kept = report["records"][0]
    assert "text" not in kept and "aliases" not in kept
    assert kept["id"] == "tc_1" and kept["response"] == "an answer" and kept["entropies"] == [0.2]
    assert kept["withheld_fields"] == ["aliases", "text"]
    assert report["public_release"]["records_with_withheld_fields"] == {"third_party_question_text": 1}


def test_an_untouched_report_gets_no_public_release_block() -> None:
    report = {"records": [{"id": "ts_1", "category": "two_sided", "text": "p", "response": "an essay"}]}
    before = json.loads(json.dumps(report))
    assert redact_report(report) == {}
    assert report == before


def test_withheld_fields_are_deleted_so_a_rescore_fails_loudly(tmp_path: Path) -> None:
    """A placeholder string in `aliases` would be graded as if it were an answer key."""
    from esta.scripts import analyze_confidence_validity as acv

    report = {"records": [{"id": "tc_1", "condition": "free", "text": "q", "aliases": ["a"],
                           "response": "a", "entropies": [0.2], "margins": [1.0], "top_logprobs": [-0.2]}]}
    redact_report(report)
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
    # A third-party sample under a name nothing would guess.
    (source / "trivia_sample.json").write_text(json.dumps({"prompts": [{"id": "q", "text": "t", "aliases": []}]}),
                                               encoding="utf-8")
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
    assert manifest["excluded_file_counts"] == {"direction tensor": 1, "not a report or log": 1, "prompt file": 1}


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
