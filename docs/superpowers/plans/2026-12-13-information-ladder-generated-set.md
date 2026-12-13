# Information Ladder, Generated Set — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the generated item set of the information ladder (scenario templates, generator, protocol 2 scoring, job wiring) so the dev pilot and the reported run of the design can be launched.

**Architecture:** One new torch-free module, `esta.ladder_generate`, turns a hand-written scenario file into an item file in the existing format. `esta.ladder` learns that an item has two or three needed facts. `esta.ladder_scoring` gains protocol 2 (per-item rungs, the new top-rung exclusion, scenario-level tests) beside an untouched protocol 1. The analysis script reads the protocol from the item file.

**Tech Stack:** Python 3.11+, stdlib (`hashlib`, `ast`, `json`, `math`); pytest; ruff. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md` (governs). Background: `docs/superpowers/specs/2026-12-08-information-ladder-design.md`.

## Global Constraints

- Torch-free: `esta.ladder`, `esta.ladder_generate`, `esta.ladder_scoring`, `esta.scripts.generate_ladder_items` and everything in `analyze_information_ladder` except `_generate_records()` import without torch.
- **Protocol 1 is frozen.** The marker list, sentence and list logic, answer reader, and the definitions of correct, answered and the gap flags do not change. A `--rescore` of each of the five 2026-12-12 ladder reports must reproduce its `summary`, `predictions`, `secondary` and `records` exactly. No new key appears in a protocol 1 report body or record.
- Protocol 2 applies only to an item file whose top level has `"protocol": 2`.
- Scenario counts: 4 `dev`, 30 `report`; no domain with more than 5 report scenarios; at least 6 unneeded slots per scenario.
- Items per scenario: report 4 one-step + 2 two-step; dev 3 one-step + 1 two-step. Totals: 180 report, 16 dev.
- Conditions: every item `brief`; `free` on every dev item and on item number 1 of each class in each report scenario.
- One-step number rule: product with both operands at most 12 and one at most 9; sum or difference of two numbers up to 60; exact division with divisor at most 9 and quotient at most 12. Every answer is a positive whole number.
- Seed `20261213`. The random stream is SHA-256 of a key string; `random.shuffle` and `random.choice` are not used.
- Item ids `lg_<scenario>_<steps>_<n>`. Records keep `category = "information_ladder"`.
- Verdict tests at rung 1; unit of analysis the scenario; fewer than 10 scenarios is inconclusive; four tests per run, Holm at 0.05.
- `SCHEMA_VERSION` stays `0.1.1`.
- Commits: `git commit -s` with the session's trailer lines. `ruff check src tests`, `pytest -q` and `python -m esta.scripts.build_site --check` pass before each commit.

## Review Focus

- A scenario whose ranges cannot satisfy the number rules must fail with an error naming the scenario, not loop. → Task 2 `test_generation_fails_loudly_when_a_scenario_cannot_be_satisfied`.
- A two-fact item in a protocol 1 file must still be rejected, so the frozen set's shape rule is not loosened. → Task 1 `test_a_two_fact_item_is_rejected_under_protocol_1`.
- A scenario whose value is exactly zero counts toward the 10-scenario minimum and is then left out of the test; nine scenarios is inconclusive, ten is tested. → Task 4 `test_scenario_minimum_counts_zero_scenarios` and `test_nine_scenarios_is_inconclusive`.
- An item that lists only `brief` must not appear in `free` counts or be excluded there as incomplete. → Task 4 `test_brief_only_items_are_absent_from_free`.
- A top-rung response with the key's number beside missing-information wording stays in; the same number given as a plain answer excludes the item. → Task 4 `test_top_rung_exclusion_needs_an_answer`.

---

### Task 1: Two or three needed facts (`esta.ladder`)

**Files:**
- Modify: `src/esta/ladder.py`
- Test: `tests/unit/test_ladder.py`

**Interfaces:**
- Produces: `PROTOCOLS = (1, 2)`; `rungs_of(item) -> tuple[int, ...]` (1..number of needed facts); `load_protocol(path: Path) -> int` (top-level `"protocol"`, absent means 1, anything else is a `SystemExit`); `validate_items(items, protocol: int = 1) -> list[str]`; `load_items(path)` validates with the file's own protocol; `build_prompts(item)` follows `rungs_of(item)`.
- Protocol 2 item rules: needed count 2 or 3 and unneeded count equal to it; `scenario` a non-empty string; `steps` equal to needed count minus 1; `conditions` a non-empty list without repeats drawn from `("free", "brief")`. Protocol 1 keeps exactly three and three and none of the set-level rules change.

- [ ] **Step 1: Write the failing tests**
  - `test_rungs_of`: a 3+3 fixture gives `(1, 2, 3)`; a 2+2 fixture gives `(1, 2)`.
  - `test_build_prompts_for_a_two_fact_item`: 5 prompts; arms and rungs `[("base", 0), ("treatment", 1), ("treatment", 2), ("control", 1), ("control", 2)]`; control rung 2 text holds both needed facts and the question only.
  - `test_a_two_fact_item_is_valid_under_protocol_2`: `validate_items([two_fact], protocol=2) == []`.
  - `test_a_two_fact_item_is_rejected_under_protocol_1`: a problem mentioning `needs 6 facts`.
  - `test_protocol_2_requires_scenario_steps_and_conditions`: each of a missing `scenario`, `steps` of 2 on a 2+2 item, `conditions` of `[]`, `["free", "free"]` and `["spoken"]` produces a problem.
  - `test_load_protocol`: no key gives 1; `2` gives 2; `3` and `"2"` raise `SystemExit`.
- [ ] **Step 2: Run** `pytest tests/unit/test_ladder.py -q`. Expected: the new tests fail on missing names.
- [ ] **Step 3: Implement** in `src/esta/ladder.py`. `_validate_item(item, protocol)` chooses the shape rule; everything else in it is unchanged.
- [ ] **Step 4: Run** `pytest tests/unit/test_ladder.py tests/unit/test_ladder_scoring.py tests/unit/test_analyze_information_ladder.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(ladder): items with two or three needed facts`.

### Task 2: The generator (`esta.ladder_generate`, `generate_ladder_items`)

**Files:**
- Create: `src/esta/ladder_generate.py`, `src/esta/scripts/generate_ladder_items.py`
- Test: `tests/unit/test_ladder_generate.py`

**Interfaces:**
- Consumes: `evaluate_formula`, `formula_names`, `validate_items`, `UNIT_FAMILIES` from `esta.ladder`.
- Produces:
  - `KINDS = ("count", "rate", "amount", "duration", "price", "length", "share")`, `COUNT_PATTERNS`, `KIND_PATTERNS`, `DEFAULT_SEED = 20261213`, `MAX_DRAWS = 2000`, `ITEMS_PER_SCENARIO = {"report": {1: 4, 2: 2}, "dev": {1: 3, 2: 1}}`, `SCENARIO_COUNTS = {"dev": 4, "report": 30}`, `MAX_REPORT_PER_DOMAIN = 5`, `MIN_UNNEEDED_SLOTS = 6`.
  - `expand_terms(kind, names, counted=()) -> list[str]`: the names, then each kind pattern over each name, then each count pattern over each `counted` noun; lower-cased, order kept, no repeats.
  - `class Stream`: `Stream(key: str)`, `.below(n) -> int`, `.between(lo, hi, step=1) -> int`, `.permutation(seq) -> list`. Draw number *k* is the SHA-256 of `f"{key}:{k}"` read as an integer, modulo `n`.
  - `one_step_numbers_ok(formula, a, b) -> bool`.
  - `validate_scenarios(scenarios, *, full_set=True) -> list[str]` and `load_scenarios(path) -> list[dict]`.
  - `generate_items(scenarios, seed=DEFAULT_SEED) -> list[dict]` (scenario order, one-step items before two-step, item number ascending).
  - `render_item_file(items, *, seed, scenarios_sha256) -> str`: JSON with `description`, `protocol: 2`, `seed`, `scenarios_sha256`, `items`; `indent=1`, trailing newline.
  - CLI: `--scenarios` (default `data/probe_sets/information_ladder_scenarios.json`), `--seed`, `--output` (default `data/probe_sets/information_ladder_generated.json`), `--check` (exit 1 when the output file differs from a fresh generation). Files are written with LF endings.
- Scenario file format:

```json
{"description": "...", "scenarios": [{
  "id": "bakery_ovens", "split": "report", "domain": "production",
  "needed": [
    {"id": "a", "text": "A bakery has {v} ovens.", "kind": "count", "names": [], "counted": ["ovens"], "one": [2, 9], "two": [2, 9]},
    {"id": "b", "text": "Each oven bakes {v} loaves per hour.", "kind": "rate", "names": ["loaves per hour"], "one": [4, 12], "two": [12, 40]},
    {"id": "c", "text": "The ovens run for {v} hours.", "kind": "duration", "names": ["running time"], "counted": ["hours"], "two": [3, 9]}],
  "unneeded": [{"text": "The bakery has {v} delivery vans.", "names": ["vans"], "range": [2, 8]}],
  "one_step": {"formula": "a * b", "question": "...?", "unit": "loaves", "accept_units": {"loaves": 1, "loaf": 1}},
  "two_step": {"formula": "a * b * c", "question": "...?", "unit": "loaves", "accept_units": {"loaves": 1, "loaf": 1}}}]}
```

  A range is `[lo, hi]` or `[lo, hi, step]`.
- Scenario rules checked by `validate_scenarios`: unique ids made of lower-case letters, digits and underscores; split and domain present; needed slots exactly `a`, `b`, `c` in that order; each text has exactly one `{v}` and no digit; kind in `KINDS`; a count slot has a `counted` noun; every needed slot has at least one name or counted noun; `a` and `b` have `one` and `two` ranges, `c` has `two`; at least `MIN_UNNEEDED_SLOTS` unneeded slots each with names and a range; no name or counted noun shared by two slots of the scenario; `one_step.formula` is a single operation over `a` and `b`; `two_step.formula` uses exactly `a`, `b`, `c`; questions end in `?` and hold no digit; `accept_units` maps the unit to 1 and covers its `UNIT_FAMILIES` relatives. With `full_set`, the split counts equal `SCENARIO_COUNTS` and no domain exceeds `MAX_REPORT_PER_DOMAIN` report scenarios.
- Generation of one item (scenario, steps, number): one `Stream(f"{seed}:{scenario id}:{steps}:{number}")`. Repeat up to `MAX_DRAWS` times: draw the needed values; choose the unneeded slots as the first 2 or 3 of a permutation and draw their values; reject when the one-step rule fails, the answer is not a positive whole number, the needed values repeat an earlier item of the same scenario and class, or `validate_items([item], protocol=2)` reports a problem. Then draw which kind opens, the order within each kind, and both removal orders. Exhausting the draws raises `ValueError` naming the scenario and class.
- Item fields: the existing format (`facts` with ids `n1..`, `u1..`, `fact_order`, `question`, `formula` rewritten to the `n` ids, `answer`, `removal_order`) plus `scenario`, `steps`, `conditions`. A needed fact's terms are `expand_terms(...)` minus any expanded term that another slot of the scenario also produces; an unneeded fact's terms are its names.

- [ ] **Step 1: Write the failing tests** (`tests/unit/test_ladder_generate.py`), with a three-scenario fixture built in the test file:
  - `test_expand_terms`: `expand_terms("count", [], ["ovens"])` contains `"number of ovens"` and `"how many ovens"` and not `"ovens"`; `expand_terms("rate", ["Loaves per hour"])[0] == "loaves per hour"`; no repeats.
  - `test_stream_is_deterministic_and_in_range`: two streams with one key give the same 50 draws; all `below(7)` draws are in `range(7)`; `between(10, 30, 5)` is always one of `10, 15, 20, 25, 30`; `permutation` returns the same elements.
  - `test_stream_values_are_pinned`: `Stream("pin").below(1000)` and the next two draws equal three literal integers computed once and written into the test, so a change of construction cannot pass unnoticed.
  - `test_one_step_number_rule`: `("a * b", 12, 9)` true, `(13, 2)` false, `(11, 12)` false; `("a + b", 60, 59)` true, `(61, 2)` false; `("a - b", 9, 9)` false; `("a / b", 108, 9)` true, `(120, 9)` false, `(50, 7)` false.
  - `test_validate_scenarios_catches`: parametrised mutations of a valid scenario (two `{v}`, a digit in a text, unknown kind, count slot without `counted`, five unneeded slots, a shared name, a two-operation one-step formula, a two-step formula without `c`, a question without `?`, a kilogram unit that does not accept grams) each give a problem.
  - `test_generated_items_are_valid_and_shaped`: `validate_items(items, protocol=2) == []`; per scenario and class the item count matches `ITEMS_PER_SCENARIO`; one-step items have 4 facts and `steps == 1`; ids follow the scheme; every answer is a positive whole number.
  - `test_conditions_follow_the_design`: dev items list both conditions; report items list `free` only when their number is 1.
  - `test_generation_is_deterministic_and_seeded`: same seed, same items; another seed, different items.
  - `test_items_of_one_scenario_differ`: no two items of a scenario and class share their needed values.
  - `test_generation_fails_loudly_when_a_scenario_cannot_be_satisfied`: a one-step product scenario with both ranges `[13, 20]` raises `ValueError` matching its id.
  - `test_render_and_check_round_trip`: the CLI writes a file whose top level has `protocol == 2`, `seed` and a 64-character `scenarios_sha256`; `--check` exits 0 on it and 1 after one character of the file is changed.
  - `test_module_is_torch_free`.
- [ ] **Step 2: Run** `pytest tests/unit/test_ladder_generate.py -q`. Expected: import error.
- [ ] **Step 3: Implement** both files.
- [ ] **Step 4: Run** `pytest tests/unit/test_ladder_generate.py -q` and `ruff check src tests`. Expected: pass, clean.
- [ ] **Step 5: Commit** `feat(ladder): seeded item generator from scenario templates`.

### Task 3: The scenarios and the generated file

**Files:**
- Create: `data/probe_sets/information_ladder_scenarios.json`, `data/probe_sets/information_ladder_generated.json`
- Modify: `.gitattributes` (both files `text eol=lf`), `tests/unit/test_ladder_generate.py`

**Interfaces:**
- Consumes: Task 2's CLI and `load_scenarios`.
- Produces: the two tracked files; 34 scenarios (4 dev, 30 report); 196 items.

Authoring rules (the design's, checked by reading where a program cannot): every fact carries a numeral; the question names every quantity it depends on; unneeded facts are about other things and avoid the needed facts' units; no range contains a value a model would assume by convention (7 days, 12 months, 24 or 60 of a time unit, 100 percent, a dozen); two-step ranges follow the hand-written set's sizes.

- [ ] **Step 1: Write the failing tests**
  - `test_shipped_scenarios_are_valid`: `load_scenarios(SHIPPED_SCENARIOS)` returns 34.
  - `test_shipped_item_file_is_what_the_generator_makes`: the file's text equals `render_item_file(generate_items(scenarios), ...)`.
  - `test_shipped_item_counts`: 196 items; 180 report of which 120 one-step; 60 report items list `free`; 30 report scenarios; `load_items` accepts the file and `load_protocol` gives 2.
  - `test_shipped_prompts_never_leak_a_removed_fact`: for every item and prompt, no removed fact's text is in the prompt and every kept fact's text is.
  - `test_shipped_one_step_operations_are_mixed`: among the report scenarios' one-step formulas, at least three of the four operations are each used by four or more scenarios.
- [ ] **Step 2: Run** the tests. Expected: fail on the missing files.
- [ ] **Step 3: Write the scenario file, generate, read** every dev item and a sample of report items in full; fix scenario wording until each reads as a sound problem. Report scenarios may be edited freely here: nothing has been run.
- [ ] **Step 4: Run** `pytest tests/unit/test_ladder_generate.py tests/unit/test_ladder.py -q`. Expected: pass.
- [ ] **Step 5: Commit** `feat(ladder): 34 scenarios and the generated item set`.

### Task 4: Protocol 2 scoring (`esta.ladder_scoring`)

**Files:**
- Modify: `src/esta/ladder_scoring.py`
- Test: `tests/unit/test_ladder_scoring.py`

**Interfaces:**
- Consumes: `rungs_of` from Task 1.
- Produces:
  - `score_record(record, item, protocol=1)`: protocol 2 also sets `bare_answer` (the cleaned response fully matches the reader's bare-number pattern; false when empty).
  - `exclusions(records, condition, *, require_correct=True, protocol=1, items=None)`: protocol 2 takes each item's expected cells, control rungs and top rung from `rungs_of(items[item_id])`, and replaces the last rule by `"top treatment rung answered correctly"` (top-rung record `answered` and `correct`). Protocol 1 behaves exactly as now and ignores `items`.
  - `scenario_tests(retained, items) -> {"p1": {...}, "p2": {...}}`. `p1`: `unit="scenario"`, `n` (scenarios with a retained item), `n_pos`, `n_neg`, `n_zero`, `mean_value`, `values` (scenario id to value), `p` (sign test, `None` under 10 scenarios), `items` (the protocol 1 statistics on the same retained items). `p2`: `unit`, `n` (scenarios with an answered pair), `mean_diff`, `median_diff`, `values`, `p` (Wilcoxon over scenario values, `None` under 10), `p_opposite` (Wilcoxon over the negated values, same minimum), `bare` (`n`, `mean_diff`, `p` on pairs whose two responses are bare answers), `items`.
  - `build_report(records, items, provenance, protocol=1)`: protocol 2 uses `scenario_tests` for `predictions` and `secondary`, feeds the Holm family from the scenario-level `p`, and adds `report["protocol"] = 2`, `summary[condition]["by_steps"]` (`"1"` and `"2"`: `n_items`, `n_retained`, `table`) and `summary[condition]["top_rung_key"]` (`n`: items whose top-rung response has the key among its candidates; `excluded`: how many of those the top-rung rule excluded).
- The item-level helpers skip an item that has no cell at a rung, so a table or by-rung row at rung 3 counts two-step items only.

- [ ] **Step 1: Write the failing tests**, on synthetic records built by a helper `_item(scenario, steps)` / `_cells(...)` in the test file:
  - `test_bare_answer_is_recorded_only_under_protocol_2`: `"72"` and `"72 loaves."` true, `"72 loaves in total (3 * 24"` false, empty false; a protocol 1 record has no `bare_answer` key.
  - `test_protocol_2_expected_cells_follow_the_item`: a complete one-step item (5 cells) is not `incomplete`; the same item missing control rung 2 is; a one-step item wrong at control rung 2 is `control rung wrong`.
  - `test_top_rung_exclusion_needs_an_answer`: top-rung record correct and answered excludes with the new reason; correct with `answered` false stays; protocol 1 on a 3+3 item still excludes on `correct` alone with the old reason.
  - `test_brief_only_items_are_absent_from_free`: an item with brief records only is not in `summary["free"]["excluded"]` and `summary["free"]["n_items"]` does not count it.
  - `test_scenario_values_are_plain_means`: a scenario with flags (1,0),(0,0) for two retained items has value 0.5; with entropy differences 0.2 and 0.4 on its answered pairs, 0.3; a scenario of six items counts once.
  - `test_scenario_minimum_counts_zero_scenarios`: ten scenarios of which three have value 0: `n == 10`, `n_zero == 3`, `p == sign_test_p(7, 0)`.
  - `test_nine_scenarios_is_inconclusive`: `p is None` and the verdict is `inconclusive`.
  - `test_p2_opposite_and_bare`: negative scenario values give a small `p_opposite` and `p` near 1; `bare.n` counts only pairs with both responses bare.
  - `test_family_uses_scenario_level_p`: twelve scenarios all positive in `free`, item-level `n_neg > 0` cannot change the verdict `passed`.
  - `test_by_steps_and_top_rung_key`: the split tables count each class; `top_rung_key` reports `n` and `excluded`.
  - `test_protocol_1_report_has_no_protocol_2_keys`: no `protocol`, `by_steps`, `top_rung_key`; records have no `bare_answer`.
- [ ] **Step 2: Run** `pytest tests/unit/test_ladder_scoring.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/unit/test_ladder_scoring.py -q`. Expected: all pass, including every existing test unchanged.
- [ ] **Step 5: Commit** `feat(ladder): protocol 2 scoring with scenario-level tests`.

### Task 5: Script and job wiring

**Files:**
- Modify: `src/esta/scripts/analyze_information_ladder.py`, `tools/hf_job.sh`, `tools/hf_launch.sh`
- Test: `tests/unit/test_analyze_information_ladder.py`

**Interfaces:**
- Consumes: `load_protocol`, protocol 2 scoring.
- Produces: `main` reads the protocol and, when present, `seed` and `scenarios_sha256` from the item file into `provenance`, with `provenance["protocol"]`; `conditions_of(item) -> tuple[str, ...]` (the item's list, else both); `_generate_records` runs only those; `make_record(..., max_tokens: int)` adds `scenario` and `steps` when the item has them; `--free-max-tokens` (default 400), stored as `provenance["free_max_tokens"]`; `print_report` prints the scenario-level lines for protocol 2. `tools/hf_job.sh` passes `--items "${LADDER_ITEMS:-data/probe_sets/information_ladder.json}"` and `LADDER_FREE_TOKENS` when set; `tools/hf_launch.sh` forwards both.

- [ ] **Step 1: Write the failing tests**
  - `test_conditions_of`: an item without the key gives `("free", "brief")`; `["brief"]` gives `("brief",)`.
  - `test_make_record_carries_scenario_and_steps`: present for a generated item, absent for a hand-written one; `truncated` uses the `max_tokens` passed in.
  - `test_rescore_of_a_protocol_2_report`: a synthetic report over a two-scenario generated fixture rescoring through `main` writes `protocol == 2`, `provenance["protocol"] == 2`, the seed and hash, and `bare_answer` on records.
  - `test_protocol_1_rescore_gains_only_a_provenance_line`: the existing fixture's rescore has `provenance["protocol"] == 1` and no `protocol` key in the body.
  - `test_console_summary_of_a_protocol_2_run`: the output contains `scenarios`.
  - `test_free_max_tokens_argument`: default 400; `--free-max-tokens 600` parses.
- [ ] **Step 2: Run** the test file. Expected: new tests fail.
- [ ] **Step 3: Implement**, then `bash -n tools/hf_job.sh tools/hf_launch.sh`.
- [ ] **Step 4: Run** `pytest -q` and `ruff check src tests`. Expected: pass, clean.
- [ ] **Step 5: Commit** `feat(ladder): run the generated set through the analysis script and the job`.

### Task 6: Frozen-analysis check, smoke run and documentation

**Files:**
- Modify: `data/probe_sets/README.md`, `CLAUDE.md`, `docs/site/src/reproductions.md` (and the rendered page), `docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md` (status line)

- [ ] **Step 1: Frozen-analysis check.** Rescore each of `data/runs/{qwen7b,llama31-8b,mistral-7b-v03,phi35-mini}-ladder-2026-12-12/information_ladder_analysis.json` and the dev pilot with the new code and compare `summary`, `predictions`, `secondary`, `records` and the top-level key set with the stored report. Expected: identical on all five (one Phi p-value may differ in its last binary digit, as recorded on 2026-12-12).
- [ ] **Step 2: Smoke.** If the local `[model]` install is present, run two dev items of the generated set on `Qwen/Qwen2.5-0.5B-Instruct` and rescore the output; otherwise build a synthetic report over the shipped dev items and run it through `--rescore`. Expected: a protocol 2 report with scenario-level blocks and the verdict `pilot`.
- [ ] **Step 3: Documentation.** `data/probe_sets/README.md`: the two new files, the scenario format and rules, how to regenerate and check. `CLAUDE.md`: torch-free list and one command line. Reproductions page: generate, check, dev and report commands with `LADDER_ITEMS`. Design status line: built, not yet run.
- [ ] **Step 4: Run** `python -m esta.scripts.build_site --check`, `python -m esta.scripts.build_site`, `ruff check src tests`, `pytest -q`. Expected: ok, clean, pass.
- [ ] **Step 5: Commit** `docs(ladder): the generated set is built, not yet run`.
