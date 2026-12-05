"""Torch-free tests for the cross-model run summary."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from esta.scripts.summarize_runs import frac, refusal_log_stats, render, summarize_run


def test_refusal_log_stats_standardizes_the_separation() -> None:
    stats = refusal_log_stats("[INFO] Separation: 12.0000\n[INFO] Std (harmful): 4.0\n[INFO] Std (harmless): 2.0\n")
    assert stats["separation"] == 12.0
    assert stats["d_prime"] == pytest.approx(12.0 / (10.0 ** 0.5))
    assert refusal_log_stats("nothing here")["d_prime"] is None


def test_frac_reports_counts_and_never_invents_one() -> None:
    assert frac(0.75, 8) == "6/8"
    assert frac(None, 8) == "n/a"
    assert frac(0.5, None) == "n/a"


def test_missing_reports_render_as_absent_not_as_numbers(tmp_path: Path) -> None:
    run = tmp_path / "some-model"
    run.mkdir()
    (run / "framing_lean_abortion.json").write_text(json.dumps({
        "provenance": {"model": "org/model"},
        "summary": {"theta_lean": None, "theta_topic": {"auc": 1.0},
                    "by_category": {"two_sided": {"n": 8, "swap_flip_rate": None, "torn_rate": None}}},
    }), encoding="utf-8")
    summary = summarize_run(run)
    assert summary["model"] == "org/model"
    text = render([summary])
    refusal_row = next(line for line in text.splitlines() if line.startswith("| org/model"))
    assert set(refusal_row.split("|")[2:-1]) == {" n/a "}
    framing_row = next(line for line in text.splitlines() if "| abortion |" in line)
    assert "| 1.00 | n/a | n/a | n/a |" in framing_row
