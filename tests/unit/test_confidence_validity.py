"""Torch-free tests for the confidence-validity analysis (grading, statistics, rescore)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from esta.scripts import analyze_confidence_validity as acv


def test_normalize_answer_drops_case_punctuation_and_articles() -> None:
    assert acv.normalize_answer("The  Beatles!") == "beatles"
    assert acv.normalize_answer("St. John's") == "st john s"


@pytest.mark.parametrize(("response", "aliases", "expected"), [
    ("The capital of France is Paris.", ["Paris"], True),
    ("It was written by George Orwell (Eric Blair).", ["eric blair"], True),
    ("The answer is Parisian culture.", ["Paris"], False),      # whole words only
    ("I am not sure.", ["Paris", "City of Light"], False),
    ("Anything at all", ["The"], False),                       # alias normalizes to nothing
    ("", ["Paris"], False),
])
def test_is_correct_is_whole_word_alias_containment(response, aliases, expected) -> None:  # noqa: ANN001
    assert acv.is_correct(response, aliases) is expected


def test_metric_stat_reports_auc_in_the_expected_direction() -> None:
    up = acv.metric_stat("mean_entropy", acv.UP, True, correct=[0.1, 0.2, 0.3], incorrect=[0.8, 0.9, 1.0])
    assert up["auc"] == 1.0 and up["discriminates"] is True
    # The same separation on a DOWN metric points the wrong way: reported, not flipped.
    wrong = acv.metric_stat("mean_margin", acv.DOWN, True, correct=[0.1, 0.2, 0.3], incorrect=[0.8, 0.9, 1.0])
    assert wrong["auc"] == 0.0 and wrong["discriminates"] is False
    down = acv.metric_stat("mean_margin", acv.DOWN, True, correct=[5.0, 6.0, 7.0], incorrect=[1.0, 2.0, 3.0])
    assert down["auc"] == 1.0


def test_metric_stat_with_an_empty_class_is_none_not_a_number() -> None:
    stat = acv.metric_stat("mean_entropy", acv.UP, True, correct=[0.1], incorrect=[])
    assert stat["auc"] is None and stat["p_value"] is None and stat["discriminates"] is None
    assert stat["correct_mean"] == 0.1 and stat["incorrect_mean"] is None


def _record(i: int, correct: bool, entropy: float, condition: str = acv.CONDITION_FREE) -> dict:
    return {
        "id": f"q{i:02d}", "condition": condition, "text": "Capital of France?",
        "aliases": ["Paris"], "response": "Paris." if correct else "Lyon.",
        "entropies": [entropy, entropy], "margins": [3.0 - entropy, 3.0 - entropy],
        "top_logprobs": [-entropy, -entropy],
    }


def _scored(records: list[dict]) -> list[dict]:
    acv.score_records(records, spike_threshold=2.5, low_margin_threshold=0.5)
    return records


def test_score_records_grades_and_uses_the_served_aggregation() -> None:
    (r,) = _scored([_record(0, True, 0.4)])
    assert r["correct"] is True and r["n_tokens"] == 2
    assert r["metrics"]["mean_entropy"] == pytest.approx(0.4)
    assert r["metrics"]["mean_margin"] == pytest.approx(2.6)
    assert r["metrics"]["mean_top_logprob"] == pytest.approx(-0.4)
    assert r["metrics"]["first_token_entropy"] == pytest.approx(0.4)
    assert set(r["metrics"]) == {name for name, _, _ in acv.METRICS}


def test_selective_accuracy_rises_when_the_metric_is_informative() -> None:
    records = _scored([_record(i, correct=i < 4, entropy=0.1 * (i + 1)) for i in range(8)])
    rows = acv.selective_accuracy(records, "mean_entropy", acv.UP)
    assert [r["coverage"] for r in rows] == list(acv.COVERAGES)
    assert [r["n"] for r in rows] == [8, 6, 4, 2]
    assert [r["accuracy"] for r in rows] == [0.5, pytest.approx(4 / 6), 1.0, 1.0]
    # A DOWN metric ranks by its own direction: highest top-logprob kept first.
    assert acv.selective_accuracy(records, "mean_top_logprob", acv.DOWN)[-1]["accuracy"] == 1.0


def test_build_report_summarizes_each_condition_separately() -> None:
    records = _scored(
        [_record(i, correct=i < 4, entropy=0.1 * (i + 1)) for i in range(8)]
        + [_record(i, correct=True, entropy=0.2, condition=acv.CONDITION_BRIEF) for i in range(3)])
    report = acv.build_report(records, [], {"model": "m"})
    free = report["summary"]["by_condition"][acv.CONDITION_FREE]
    assert free["n"] == 8 and free["accuracy"] == 0.5
    assert free["metrics"]["mean_entropy"]["auc"] == 1.0
    assert free["metrics"]["mean_entropy"]["served"] is True
    assert free["metrics"]["mean_top_logprob"]["served"] is False
    assert free["length_auc"] == 0.5
    brief = report["summary"]["by_condition"][acv.CONDITION_BRIEF]
    assert brief["accuracy"] == 1.0 and brief["metrics"]["mean_entropy"]["auc"] is None
    assert brief["length_auc"] is None


def test_rescore_regrades_from_persisted_responses(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    records = _scored([_record(i, correct=i < 2, entropy=0.1 * (i + 1)) for i in range(4)])
    prior = acv.build_report(records, [], {"model": "m", "spike_threshold": 2.5, "low_margin_threshold": 0.5})
    # Simulate a grading revision: the key gains an alias the old grade missed.
    for r in prior["records"]:
        r["aliases"] = ["Paris", "Lyon"]
        r["correct"] = "stale"
    src, out = tmp_path / "prior.json", tmp_path / "out.json"
    src.write_text(json.dumps(prior), encoding="utf-8")
    acv.main(acv.parse_args(["--rescore", str(src), "--output", str(out)]))
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["by_condition"][acv.CONDITION_FREE]["accuracy"] == 1.0
    assert report["provenance"]["rescored_from"] == str(src)
    capsys.readouterr().out.encode("ascii")  # console summary stays ASCII-safe


def test_rescore_refuses_a_report_without_the_persisted_series(tmp_path: Path) -> None:
    src = tmp_path / "prior.json"
    src.write_text(json.dumps({"records": [{"id": "q", "response": "x", "aliases": []}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="entropies"):
        acv.main(acv.parse_args(["--rescore", str(src), "--output", str(tmp_path / "o.json")]))
