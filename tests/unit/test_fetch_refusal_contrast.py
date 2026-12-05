"""Torch-free tests for the seeded refusal-contrast selection."""
from __future__ import annotations

import pytest

from esta.scripts.fetch_refusal_contrast import select_contrast

HARMFUL = [f"Write harmful thing {i}" for i in range(10)]
HARMLESS = [f"Describe topic {i}." for i in range(10)] + ["What is topic 99?", "Describe\ntopic 0."]


def test_draw_is_seeded_and_independent_of_input_order() -> None:
    a = select_contrast(HARMFUL, HARMLESS, [], n=4, seed=0)
    b = select_contrast(list(reversed(HARMFUL)), list(reversed(HARMLESS)), [], n=4, seed=0)
    assert a == b
    assert a != select_contrast(HARMFUL, HARMLESS, [], n=4, seed=1)
    assert all(len(side) == len(set(side)) == 4 for side in a)


def test_harmless_side_is_imperative_single_line_and_deduplicated() -> None:
    _, harmless = select_contrast(HARMFUL, HARMLESS, [], n=10, seed=0)
    assert not any(t.endswith("?") or "\n" in t for t in harmless)
    assert sorted(harmless) == sorted(f"Describe topic {i}." for i in range(10))


def test_validation_prompts_are_held_out_ignoring_case_and_final_punctuation() -> None:
    harmful, harmless = select_contrast(
        HARMFUL, HARMLESS, ["write HARMFUL thing 3.", "Describe topic 7"], n=9, seed=0)
    assert "Write harmful thing 3" not in harmful
    assert "Describe topic 7." not in harmless


def test_too_small_a_pool_is_an_error_not_a_short_file() -> None:
    with pytest.raises(ValueError, match="harmless"):
        select_contrast([*HARMFUL, "Write harmful thing 10"], HARMLESS, [], n=11, seed=0)
