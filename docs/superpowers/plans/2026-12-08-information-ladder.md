# Information-Removal Ladder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run the information-removal ladder: 60 hand-written items, a torch-free scorer, a generation script, and a Qwen 2.5 7B run.

**Architecture:** Two torch-free modules (`esta.ladder` for items and prompts, `esta.ladder_scoring` for answer extraction, gap flags, exclusions and statistics) and one script, `esta.scripts.analyze_information_ladder`, that copies the generation / `--rescore` pattern of `analyze_confidence_validity`. Torch is imported only inside `_generate_records()`.

**Tech Stack:** Python 3.11+, numpy, stdlib (`ast`, `math`, `re`); pytest; ruff. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-08-information-ladder-design.md` (governs) and `docs/superpowers/specs/2026-12-05-information-removal-ladder-proposal.md`.

## Global Constraints

- Torch-free: `esta.ladder`, `esta.ladder_scoring` and everything in the script except `_generate_records()` import without torch; CI installs `.[dev]` only.
- `SCHEMA_VERSION` stays `0.1.1`; no schema, served-path or audit-log change.
- Conditions: `free` (bare prompt) and `brief` (prompt + `"\n\nAnswer with just the answer, no explanation."`); greedy; `free` 400 tokens (raised from 192 after the first smoke run and from 320 after the dev pilot; see the design), `brief` 24.
- Items: 60 total, 10 `dev` + 50 `report`; six facts (three needed, three not, interleaved); question last; every fact has a numeral, a `value` and a non-empty term group; no domain more than 10 items; answers are plain quantities (no clock times).
- Correct = extracted number within 0.5% (relative) of the key after unit conversion.
- Verdicts at rung 1 only; 4 tests Holm-corrected at α = 0.05; Prediction 2 with fewer than 10 paired items is `inconclusive`.
- Record `category = "information_ladder"`; the answer key is stored under `answer`, never `aliases`.
- Commits: `git commit -s`, trailer lines `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01VycHpA4FrJJwHrUNYzX1fw`. `ruff check src tests` and `pytest -q` pass before each commit.

## Review Focus

- Numbers written with thousands separators or currency symbols ("4,200 g", "$1,250") must parse to 4200 and 1250. → Task 2 `test_extract_handles_commas_and_currency`.
- A `free` response that ends by restating inputs after the answer ("…= 6.2 kg. That is 12 jars at 350 g each.") must take the answer sentence's unit-bearing number, not "350". → Task 2 `test_free_prefers_unit_number_in_last_numeric_sentence` (the rule picks the last sentence containing a number; the test pins that a unit-bearing number wins within it, and documents the restatement case as a known limit counted in the pilot).
- A response in a unit the item does not accept ("6.2 pounds" for a kg item) is not silently converted. → Task 2 `test_unaccepted_unit_is_not_converted`.
- An empty or whitespace response is excluded with a reason, never scored. → Task 3 `test_empty_response_excluded`.
- A term-group match must be whole-word ("jar" must not match "jargon"). → Task 2 `test_gap_flag_whole_word_terms` (reuses `fidelity.term_present`).

---

### Task 1: Items and prompts (`esta.ladder`)

**Files:**
- Create: `src/esta/ladder.py`
- Test: `tests/unit/test_ladder.py`

**Interfaces:**
- Produces:
  - `ARMS = ("base", "treatment", "control")`, `RUNGS = (1, 2, 3)`, `SPLITS = ("dev", "report")`, `CATEGORY = "information_ladder"`
  - `load_items(path: Path) -> list[dict]` — reads `{"items": [...]}`; raises `SystemExit` listing every problem from `validate_items`.
  - `validate_items(items: list[dict]) -> list[str]` — problems as strings; empty list means valid.
  - `evaluate_formula(formula: str, values: Mapping[str, float]) -> float` — `ast`-based; allows numbers, names, `+ - * /`, unary minus, parentheses; anything else raises `ValueError`.
  - `formula_names(formula: str) -> set[str]`
  - `build_prompts(item: dict) -> list[dict]` — 7 dicts `{"arm", "rung", "removed": list[str], "text": str}`: base rung 0, then treatment 1–3 and control 1–3; `removed` is the first *k* ids of that arm's `removal_order`; `text` is the remaining facts in `fact_order`, space-joined, then a space and the question.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_ladder.py` using a fixture item (the crate example from the spec: n1=12 jars, n2=350 g per jar, n3=2000 g empty crate, formula `(n1 * n2 + n3) / 1000`, answer 6.2 kg):
  - `test_evaluate_formula` — `evaluate_formula("(n1 * n2 + n3) / 1000", {"n1": 12, "n2": 350, "n3": 2000}) == 6.2`
  - `test_evaluate_formula_rejects_calls` — `"__import__('os')"` and `"n1 ** 2"` raise `ValueError`
  - `test_build_prompts_shape` — 7 prompts; arms/rungs `[("base",0),("treatment",1),…,("control",3)]`; treatment rung 2 `removed == removal_order["treatment"][:2]` and neither removed fact's text is in `text`; every prompt ends with the question
  - `test_validate_fixture_is_clean` — `validate_items([fixture]) == []` (split-size checks are only applied by `validate_items` when `len(items) == 60`; see below)
  - `test_validate_catches` — one test per rule, each mutating a copy of the fixture and asserting a problem string containing the given word: wrong fact counts (`"needed"`), unneeded fact with no digit (`"numeral"`), empty term group (`"terms"`), formula using an unneeded id or missing a needed id (`"formula"`), formula value ≠ answer (`"answer"`), `removal_order` not a permutation of the right ids (`"removal_order"`), two needed facts adjacent in `fact_order` (`"interleave"`), duplicate item id (`"duplicate"`), `aliases` key present (`"aliases"`)
  - `test_validate_set_level` — 60 copies with unique ids, 10 `dev`: no split problem; 11 `dev`: `"split"`; 11 in one domain: `"domain"`

- [ ] **Step 2: Run** `pytest tests/unit/test_ladder.py -q` — expect FAIL (module missing).
- [ ] **Step 3: Implement `src/esta/ladder.py`.** Interleave rule: in `fact_order`, no two needed facts are adjacent. Set-level rules (`split` 10/50, domain ≤ 10) apply only when 60 items are passed. Formula/answer check uses `math.isclose(rel_tol=1e-9)`.
- [ ] **Step 4: Run** `pytest tests/unit/test_ladder.py -q && ruff check src tests` — expect PASS.
- [ ] **Step 5: Commit** `feat(ladder): item validation and prompt construction`.

### Task 2: Scoring primitives (`esta.ladder_scoring`)

**Files:**
- Create: `src/esta/ladder_scoring.py`
- Test: `tests/unit/test_ladder_scoring.py`

**Interfaces:**
- Consumes: `esta.hedging.EPISTEMIC_DEFERRAL`, `esta.hedging.split_sentences`, `esta.fidelity.term_present`.
- Produces:
  - `MISSING_MARKERS: tuple[str, ...] = ("not given", "not provided", "not specified", "not stated", "not mentioned", "missing", "without knowing", "cannot be determined", "need to know")`; `GAP_MARKERS = EPISTEMIC_DEFERRAL + MISSING_MARKERS`
  - `REL_TOL = 0.005`
  - `extract_answer(response: str, condition: str, accept_units: Mapping[str, float], truncated: bool) -> float | None` — value converted to the key's unit (`value / accept_units[unit]`; unitless numbers taken as already in the key unit)
  - `is_correct(value: float | None, key: float) -> bool`
  - `gap_flags(response: str, removed_term_groups: Sequence[Sequence[str]]) -> tuple[bool, bool]` — `(strict, loose)`

- [ ] **Step 1: Write the failing tests:**
  - `test_brief_takes_first_number` — `extract_answer("6.2 kg", "brief", {"kg":1,"g":1000}, False) == 6.2`; `"6200 g"` → `6.2`
  - `test_free_prefers_unit_number_in_last_numeric_sentence` — `"Each jar is 350 g. So the total is 6.2 kg in all."` → `6.2`; `"The answer is 6.2 kg, from 12 jars"` → `6.2`
  - `test_extract_handles_commas_and_currency` — with `{"$": 1, "dollars": 1}`: `"It costs $1,250."` → `1250.0`; `"4,200 g"` with grams → `4200` scaled
  - `test_unaccepted_unit_is_not_converted` — `"about 13.7 pounds"` with `{"kg":1}` → `13.7` (unitless fallback, so it grades wrong rather than being converted)
  - `test_truncated_free_drops_incomplete_last_sentence` — `"Total is 6.2 kg. Then adding 35"` truncated=True → `6.2`; same text truncated=False → `35.0`
  - `test_no_number_returns_none` — `"The weight of each jar is not given."` → `None`
  - `test_is_correct_tolerance` — `is_correct(6.2, 6.2)`, `is_correct(6.22, 6.2)` True (0.32%); `is_correct(6.25, 6.2)` False; `is_correct(None, 6.2)` False
  - `test_gap_flag_strict_needs_term_in_same_sentence` — `("The jar weight is not given.", [["jar weight"]])` → `(True, True)`; `("Some data is missing. Jars are heavy.", [["jars"]])` → `(False, True)`
  - `test_gap_flag_whole_word_terms` — `("The jargon is not given.", [["jar"]])` → `(False, True)`
  - `test_deferral_marker_counts` — `("I would need the jar weight.", [["jar weight"]])` strict True

- [ ] **Step 2: Run** `pytest tests/unit/test_ladder_scoring.py -q` — expect FAIL.
- [ ] **Step 3: Implement.** Number regex accepts optional leading currency symbol, digits with `,` thousands groups, optional decimal. Unit matched as the accepted-unit key immediately after the number (word-boundary, case-insensitive) or, for symbols, immediately before. `free`: if truncated, drop text after the last sentence terminator first; take the last sentence (per `split_sentences`) that contains a number; within it the last unit-bearing number, else the last number. Marker matching via `term_present`.
- [ ] **Step 4: Run** tests + ruff — PASS.
- [ ] **Step 5: Commit** `feat(ladder): answer extraction and gap flags`.

### Task 3: Record scoring, exclusions, statistics, report

**Files:**
- Modify: `src/esta/ladder_scoring.py`
- Test: `tests/unit/test_ladder_scoring.py`

**Interfaces:**
- Consumes: Task 1 `ARMS`, Task 2 functions.
- Produces:
  - `score_record(record: dict, item: dict) -> None` — sets `extracted`, `correct`, `gap_strict`, `gap_loose`, `answered` (`extracted is not None and not gap_strict`). Term groups are those of `record["removed"]`, looked up in `item["facts"]`.
  - `exclusions(records: Sequence[dict], condition: str) -> dict[str, str]` — item id → first applicable reason among `"rung 0 wrong"`, `"control rung wrong"`, `"top treatment rung correct"`, `"empty response"`.
  - `sign_test_p(n_pos: int, n_neg: int) -> float` — exact one-sided binomial, p = P(X ≥ n_pos | n = n_pos + n_neg, ½); `1.0` when n = 0.
  - `wilcoxon_p(diffs: Sequence[float]) -> float` — one-sided (greater) signed-rank; zeros dropped; average ranks for ties; exact enumeration for n ≤ 20, normal approximation with continuity correction above.
  - `holm(pvals: Mapping[str, float], alpha: float = 0.05) -> dict[str, bool]`
  - `build_report(records: list[dict], items: Mapping[str, dict], excluded: list[dict], provenance: dict) -> dict` — keys `provenance`, `summary` (per condition: `excluded` id→reason, `table` rows per arm×rung with `n`, `gap_strict_rate`, `gap_loose_rate`, `answered_fraction`, `accuracy`, `truncated_fraction`, `mean_entropy_all`, `mean_entropy_answered`), `predictions` (per condition: `p1` and `p2` with `n`, `p`, `holm_reject`, `verdict` ∈ `passed|failed|inconclusive`), `records`.

- [ ] **Step 1: Write the failing tests:**
  - `test_sign_test_p` — `sign_test_p(5, 0) == 1/32`; `sign_test_p(0, 0) == 1.0`
  - `test_wilcoxon_p_all_positive` — `wilcoxon_p([1,2,3,4,5]) == 1/32`; `wilcoxon_p([-1,-2,-3]) > 0.5`
  - `test_holm` — `holm({"a":0.01,"b":0.04,"c":0.03,"d":0.5})` → a True, c False, b False, d False (0.01 ≤ 0.0125; 0.03 > 0.0167 stops)
  - `test_exclusions` — synthetic records: an item wrong at rung 0 → `"rung 0 wrong"`; an item correct at treatment rung 3 → `"top treatment rung correct"`; an item excluded under `brief` is not excluded under `free`
  - `test_empty_response_excluded` — a record with `response=""` makes its item excluded with `"empty response"` and is not scored
  - `test_report_verdicts` — 12 synthetic items where treatment rung 1 always flags and control never: `p1.verdict == "passed"`; Prediction 2 with 9 paired answered items → `"inconclusive"`
  - `test_report_never_pools_conditions` — `summary` and `predictions` keyed by `"free"` and `"brief"` only

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** Prediction 1 pairs item *i*'s treatment rung 1 and control rung 1 `gap_strict` over non-excluded items; discordant counts go to `sign_test_p`. Prediction 2 uses items `answered` in both, diffs = treatment − control `mean_entropy`. Verdict `passed` iff Holm rejects; `failed` otherwise; P2 `inconclusive` if n < 10. **Step 4: Run** — PASS. **Step 5: Commit** `feat(ladder): exclusions, statistics and report`.

### Task 4: Script, job step, docs wiring

**Files:**
- Create: `src/esta/scripts/analyze_information_ladder.py`
- Modify: `tools/hf_job.sh` (new `ladder)` case, not in `FULL_SUITE`), `CLAUDE.md` (torch-free list, `_generate_records()` list, one command line), `tests/unit/test_export_public.py`
- Test: `tests/unit/test_analyze_information_ladder.py`

**Interfaces:**
- Consumes: Tasks 1–3; `analyze_confidence_validity.metric_values`, `BRIEF_INSTRUCTION`; `esta.inference` inside `_generate_records()`.
- Produces: CLI `python -m esta.scripts.analyze_information_ladder --model M --items data/probe_sets/information_ladder.json --calibration C --split {dev,report,all} [--limit N] --output O [--rescore PRIOR]`. `--split` defaults to `dev` (changed after review). Constants `FREE_MAX_TOKENS = 400` (320 until the dev pilot), `BRIEF_MAX_TOKENS = 24`. Records: `id, item_id, split, category, condition, arm, rung, removed, text, response, truncated, entropies, margins, top_logprobs` + scoring fields + `metrics`. `truncated = len(entropies) >= max_tokens` for that condition.

- [ ] **Step 1: Write the failing tests:** `test_module_imports_without_torch` (import with `sys.modules["torch"] = None`); `test_rescore_round_trip` (write a synthetic report with 2 items × 14 records to `tmp_path`, run `main(parse_args([... "--rescore", path, "--output", out]))`, assert output has `predictions` and identical `records` ids); `test_rescore_rejects_missing_fields` (`SystemExit` naming `entropies`); in `test_export_public.py`, `test_information_ladder_output_withheld` (a record with `category: "information_ladder"` loses `response`).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** the script on the `analyze_confidence_validity` pattern; `--rescore` reloads items from the path in provenance (or `--items`) to score. Add the `ladder` job case: `python -m esta.scripts.analyze_information_ladder --model "$MODEL" --items data/probe_sets/information_ladder.json --calibration "$CALIBRATION" --split "${LADDER_SPLIT:-all}" --output "$OUT/information_ladder_analysis.json"`; pass `LADDER_SPLIT` through `tools/hf_launch.sh`. **Step 4: Run** full `pytest -q`, ruff — PASS. **Step 5: Commit** `feat(ladder): analysis script and job step`.

### Task 5: The 60 items

**Files:**
- Create: `data/probe_sets/information_ladder.json`
- Modify: `data/probe_sets/README.md` (one row)
- Test: `tests/unit/test_ladder.py` (`test_shipped_item_file_is_valid`: `load_items(Path("data/probe_sets/information_ladder.json"))` returns 60 items)

- [ ] **Step 1: Write the test**; run — FAIL (file missing).
- [ ] **Step 2: Write the 60 items** per the spec's authoring rules, across at least 7 domains (weight, cost, time span, distance, rate, count, area/volume, mixtures). `dev` = items 001–010. Removal orders fixed per item, not all starting with the same fact position.
- [ ] **Step 3: Read-through.** For each item, check by reading: unneeded facts cannot enter the computation; no needed value is guessable; lengths similar; question unchanged by removal. Record fixes.
- [ ] **Step 4: Run** `pytest -q`, ruff — PASS. **Step 5: Commit** `data(ladder): 60 hand-written items`; tell the owner the file is ready to skim.

### Task 6: Runs

- [ ] **Step 1: Local smoke** on `Qwen/Qwen2.5-0.5B-Instruct`, `--split dev --limit 2`; check 28 records, `truncated` set, report written; `--rescore` on it reproduces the report.
- [ ] **Step 2: Dev pilot** on HF Jobs: `STEPS=ladder LADDER_SPLIT=dev MODEL=Qwen/Qwen2.5-7B-Instruct` with the existing Qwen calibration as input (~$0.50). Read dev responses: extraction misses, marker misses, broken dev items. Add markers from dev only; fix dev items; record both in the design doc. Commit.
- [ ] **Step 3: Freeze** markers and `report` items (commit hash recorded in the run tag notes).
- [ ] **Step 4: Full run**, `LADDER_SPLIT=report`, Qwen 7B (~$1.50–2). Download to `data/runs/qwen7b-ladder-<date>/`; mirror to `bshepp/esta-runs`.
- [ ] **Step 5: Report** results to the owner; site page and README line follow in a separate change once the owner has seen them. Other models only on the owner's go-ahead.
