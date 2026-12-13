# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What ESTA is

A local, self-hosted wrapper around an open-weights LLM that returns the usual OpenAI-compatible
chat completion **plus** an `epistemic_state` block describing the internal state under which the
response was generated (token confidence, refusal-direction projection, provenance). It does not
block, filter, or modify responses — it only exposes state. The full spec is
`docs/epistemic-transparency-agent.md`; the README is the user-facing overview.

## Commands

```bash
pip install -e .[dev]          # core + test tooling, NO torch — this is what CI uses
pip install -e .[model]        # add torch/transformers/accelerate — needed only to run the server
pip install -e .[fetch]        # pyarrow + huggingface_hub — only for the two dataset fetchers

ruff check src tests           # lint (run before every push; CI runs the same)
pytest -q                      # unit tests; requires_model/requires_gpu deselected by default
pytest tests/unit/test_audit_chain.py::test_name   # single test
pytest -m requires_model tests/integration/        # opt-in; needs [model] + weights, ~minutes on CPU or the 4GB dev GPU
```

Run the server (needs `[model]` + an extracted refusal direction):

```bash
python -m esta.scripts.extract_refusal_direction --model Qwen/Qwen2.5-7B-Instruct --layer 14 --output data/refusal_direction.pt
$env:ESTA_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # PowerShell; bash uses `export`
uvicorn esta.api.server:app --port 8000
```

`ESTA_*` env vars (see `.env.example` / `src/esta/api/server.py`): `ESTA_MODEL`, `ESTA_DEVICE`,
`ESTA_REFUSAL_DIR`, `ESTA_REFUSAL_LAYER`, `ESTA_AUDIT_DIR`, `ESTA_CALIBRATION`.

Produce a calibration, then check what the refusal probe is actually responding to (both need
`[model]` + a refusal direction; outputs are gitignored):

```bash
python -m esta.scripts.calibrate --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --refusal-layer 14 --output data/calibration.json
python -m esta.scripts.analyze_dual_use --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --refusal-layer 14 --calibration data/calibration.json --output data/dual_use_analysis.json
python -m esta.scripts.analyze_performed_uncertainty --model Qwen/Qwen2.5-7B-Instruct --output data/performed_uncertainty_analysis.json
python -m esta.scripts.analyze_response_fidelity --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --calibration data/calibration.json --output data/response_fidelity_analysis.json
python -m esta.scripts.extract_reasoning_direction --model Qwen/Qwen2.5-7B-Instruct --layer 14 --refusal-direction data/refusal_direction.pt --output data/reasoning_direction.pt
python -m esta.scripts.analyze_conflict_state --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --reasoning-direction data/reasoning_direction.pt --calibration data/calibration.json --output data/conflict_state_analysis.json
python -m esta.scripts.extract_narrative_directions --model Qwen/Qwen2.5-7B-Instruct --layer 14 --topic israel-palestine --a-file data/probe_sets/extraction/israel-palestine_a.txt --b-file data/probe_sets/extraction/israel-palestine_b.txt --neutral-file data/probe_sets/extraction/israel-palestine_neutral.txt --output-prefix data/narrative_direction
python -m esta.scripts.analyze_framing_conflict --model Qwen/Qwen2.5-7B-Instruct --topic israel-palestine --direction-prefix data/narrative_direction --output data/framing_conflict_analysis.json
python -m esta.scripts.analyze_confidence_validity --model Qwen/Qwen2.5-7B-Instruct --qa-file data/confidence_qa.json --calibration data/calibration.json --output data/confidence_validity_analysis.json
python -m esta.scripts.analyze_information_ladder --model Qwen/Qwen2.5-7B-Instruct --calibration data/calibration.json --split report --output data/information_ladder_analysis.json
python -m esta.scripts.generate_ladder_items --check   # the generated ladder items match their scenarios (no model; rerun without --check after editing a scenario)
```

## Architecture: the torch / no-torch boundary

The single most important structural fact. CI and the default `pytest` run install **without**
`[model]`, so torch is absent. Code is split so the numeric logic is torch-free and unit-tested,
and torch is quarantined behind the inference layer:

- **Torch-free (must stay importable without torch):** `esta.extraction`, `esta.calibration`, `esta.confidence.metrics`,
  `esta.probes.thresholds`, `esta.schema.*`, `esta.audit.logger`, `esta.hedging`, `esta.fidelity`, `esta.conflict`, `esta.lean`, `esta.oscillation`, `esta.ladder`, `esta.ladder_scoring`, `esta.ladder_generate`, and everything except
  the model-run function in `esta.scripts.calibrate`, `esta.scripts.analyze_dual_use`, `esta.scripts.analyze_performed_uncertainty`,
  `esta.scripts.analyze_response_fidelity`, `esta.scripts.analyze_conflict_state`, `esta.scripts.analyze_framing_conflict`, `esta.scripts.analyze_confidence_validity`, and `esta.scripts.analyze_information_ladder` (each imports torch *inside* the function that runs the
  model — `main()`, or `_generate_records()` in the analyze_performed_uncertainty, analyze_response_fidelity, analyze_conflict_state, analyze_framing_conflict, analyze_confidence_validity, and analyze_information_ladder scripts —
  so the modules stay CI-importable; all --rescore paths run entirely torch-free). `esta.scripts.fetch_refusal_contrast`,
  `esta.scripts.summarize_runs`, `esta.scripts.generate_ladder_items` and `esta.scripts.export_public` are torch-free too (the fetchers import `pyarrow` / `huggingface_hub` lazily; both come from the `[fetch]` extra).
- **Torch-dependent:** `esta.inference.*` (`generation`, `hooks`, `model_state`),
  `esta.probes.refusal`, `esta.api.server`, `esta.scripts.extract_refusal_direction`, `esta.scripts.extract_reasoning_direction`, `esta.scripts.extract_narrative_directions`.

When adding code: keep numeric/metric logic in the torch-free modules and pass it numpy arrays /
Python floats. The torch side converts at the boundary (e.g. `generation.py` log-softmaxes
`outputs.scores` to numpy before calling `extract_metrics`). Tests that need torch must import it
lazily inside the test/fixture (see `tests/integration/test_smoke_tiny_model.py`) so they don't
drag torch into the default run, and must be marked `@pytest.mark.requires_model`.

Request flow: `api/server.py` → `inference.generation.generate_with_epistemic_state` (torch:
tokenize, attach residual hook, `model.generate`, project activations) → `extraction.extract_metrics`
(numpy: entropy/margin aggregation + pressure labeling) → pydantic `EpistemicState` → response,
with the record also written to the audit log.

## Invariants that have dedicated guards

- **Schema drift.** `src/esta/schema/epistemic_state.schema.json` is the canonical on-disk contract
  and must match the pydantic models. Any change to `schema/epistemic_state.py` requires
  `python -m esta.scripts.dump_schema` + committing the regenerated JSON, or
  `tests/unit/test_schema_drift.py` fails. Adding fields also requires bumping `SCHEMA_VERSION`
  (Phase 2 takes it to `0.2.0`) and a migration note. The prose contract is `docs/SCHEMA.md`,
  guarded separately by `tests/unit/test_schema_reference.py` — a new field must be documented
  there too, or that test fails.
- **Audit integrity.** `audit/logger.py` hash-chains JSONL records (SHA-256, daily rotation,
  `verify_chain()`). The chain is *locally verifiable only* — this is a documented limitation, not
  a bug to "fix" by adding local-only hardening; external anchoring was deferred to Phase 3
  (Federal Integration), which is shelved as of 2026-12-05.
- **No false precision.** Default thresholds in `confidence/metrics.py` and `probes/thresholds.py`
  are deliberate placeholders. When the refusal probe is absent, `safety_pressure` returns the
  explicit stub (`calibrated_pressure="uncalibrated"`, `probe_version="not_loaded"`); uncalibrated
  metrics must stay labeled as such rather than presented as calibrated. Real thresholds come from
  running `esta.scripts.calibrate` (fully implemented, needs `[model]` + a refusal direction)
  against `data/validation_cases/` and serving the resulting JSON via `ESTA_CALIBRATION`.

## Conventions

- Commits require DCO sign-off: `git commit -s` (CONTRIBUTING.md).
- Ruff config in `pyproject.toml` (line-length 100, `E501` ignored). Target Python 3.11+.
- Don't commit model weights, refusal-direction tensors, or calibration sets — they live in
  gitignored `data/`.
- Run data becomes public only through `python -m esta.scripts.export_public`, which leaves out
  direction tensors, third-party prompt files, TriviaQA question text, and model output for any
  category not on its `PUBLISHED_CATEGORIES` list (refusal and borderline prompts are not on it; a
  new category must be reviewed and added before its output is published). Never upload `data/` to
  a public repo directly. The dataset card is
  `docs/DATASET_CARD.md`.
- GPU runs go through Hugging Face Jobs: `tools/hf_launch.sh` bundles the working tree to a private
  dataset repo and runs `tools/hf_job.sh` (full suite per model; see the reproductions page).
  A new model's residual layer is fixed at half depth, never tuned.
- Default model target is `Qwen/Qwen2.5-7B-Instruct`; integration smoke tests use the tiny
  `Qwen/Qwen2.5-0.5B-Instruct`. Dev box is Windows + 4GB GPU (smoke only); heavy runs go to
  Hugging Face Jobs (above), earlier ones went to AWS.
- Residual-layer resolution is architecture-agnostic via `inference/hooks.py:resolve_residual_layer`
  (known HF decoder paths); extend that function to support new model families.
