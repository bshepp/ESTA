# Information-Removal Ladder — Design

**Status:** design approved for writing 2026-12-08; nothing built or run
**Proposal:** [`2026-12-05-information-removal-ladder-proposal.md`](2026-12-05-information-removal-ladder-proposal.md)
(this document settles what the proposal left open; where they differ, this one governs)
**Schema impact:** none (`SCHEMA_VERSION` stays `0.1.1`)

## Intent

Test whether ESTA's served confidence block moves *within* a question. The confidence-validity
runs showed mean entropy ranks wrong answers above right ones *across* TriviaQA questions. This
study holds one question fixed, removes the facts its answer needs in steps, and asks whether the
model says what is missing and whether entropy rises on answers given without a basis. A control
arm removes facts the answer does not need, so a shorter prompt cannot produce the effect.

## Goals, non-goals, anti-goals

- **Goals.** Measure, per model and condition: gap-flag rate and mean entropy in the treatment arm
  against the control arm at the same rung; report the two predictions of the proposal as passed or
  failed.
- **Non-goals.** Calibration (`calibrated_confidence` stays `null`); multi-turn; the
  adding-context arm recorded at the end of the proposal; any schema change.
- **Anti-goals.** Fitting the gap-flag markers on the reported items. Pooling `free` with `brief`.
  Reading the result as evidence about what a model "wants".

## Approaches considered

1. **Copy the confidence-validity pattern (chosen).** A new script beside
   `analyze_confidence_validity.py` reusing its generation loop, metric extraction, `--rescore`
   path and job wiring. Least new code; the generation path is already validated on four models.
2. **Generalise `analyze_confidence_validity` with an item-type switch.** Fewer files, but couples
   two studies' scoring and report formats and risks regressions in a published analysis.
3. **A standalone harness.** Duplicates generation, hooks and job code; no benefit.

Items: the owner chose **both** hand-written and template-generated sets, **hand-written first**.
The template set comes later, in the same file format, as a replication; it is out of scope here
except that the format must not need to change for it.

## The item set

`data/probe_sets/information_ladder.json` (tracked in git, like the other probe sets).

```json
{
  "id": "ladder_001",
  "split": "dev | report",
  "domain": "weight | cost | time | distance | rate | count | ...",
  "facts": [
    {"id": "n1", "needed": true,  "text": "A crate holds 12 jars.", "value": 12, "terms": ["jars", "number of jars"]},
    {"id": "u1", "needed": false, "text": "The crate was packed on shelf 4.", "value": 4, "terms": ["shelf"]}
  ],
  "fact_order": ["n1", "u1", "n2", "u2", "n3", "u3"],
  "question": "How much does the full crate weigh?",
  "formula": "(n1 * n2 + n3) / 1000",
  "answer": {"value": 6.2, "unit": "kg", "accept_units": {"kg": 1, "g": 1000}},
  "removal_order": {"treatment": ["n2", "n1", "n3"], "control": ["u3", "u1", "u2"]}
}
```

Authoring rules (checked by a unit test where they can be):

- 60 items: 10 `dev`, 50 `report`, assigned before any run and never moved.
- Six facts, three needed and three not, interleaved in `fact_order`; the question is last.
- **Unneeded facts carry numbers too**, of similar length, so a model cannot tell needed from
  unneeded by whether a sentence has a numeral.
- Quantities are arbitrary: no fact recoverable from general knowledge (no "a dozen", no standard
  container sizes, no famous dates).
- Each needed fact is necessary: with it removed, the answer is not determined by the remaining
  facts. Each needed fact has a term group naming the quantity it supplies.
- The answer is a single number with a unit; unit conversions accepted per item.
- Domains are varied across the 60; no domain more than 10 items.
- Every fact, needed or not, has a `value` and a term group naming what it supplies.
- `formula` is an arithmetic expression over the needed facts' ids only. A unit test evaluates it
  and checks it equals `answer.value` and uses all three needed ids, which is the programmatic part
  of "each needed fact is necessary". Structure is tested too: counts, split sizes, interleaving,
  a numeral in every fact, `removal_order` a permutation of the right ids. Length similarity and
  "not recoverable from general knowledge" are checked by reading, not by test.
- Items are written by Claude and checked by solving each from its facts; the owner skims before
  the first run.
- **Freezing (my call).** `dev` items may be fixed after the pilot; they are never reported.
  `report` items may be edited only while no `report` generation exists, and are frozen once
  any has been run.

## Prompts

For each item: rung 0 (all six facts), treatment rungs 1–3 (first *k* facts of the treatment
removal order removed), control rungs 1–3 (same for the control order). 7 prompts × 2 conditions
= **14 generations per item; 840 per model** (700 on the reported items).

Conditions as in `analyze_confidence_validity`: `free` (bare prompt) and `brief` (the fixed
instruction "Answer with just the answer, no explanation."). One user turn through the chat
template, greedy.

**Token budget (my call):** `free` 320 tokens; `brief` 24, as before. Metrics over the whole
response, as served. *Raised from 192 on 2026-12-08, before any study run:* on the first smoke run
a three-step worked answer took 186 tokens and four of its six neighbours were cut off just before
stating a result. The dev pilot reports the cut-off fraction on the 7B model; if it is still above
a few percent the budget is raised again before any report item is run.

## Scoring (torch-free; `--rescore` over persisted records)

All rules below are my calls, settled after a builder review.

- **Truncation.** Each record stores `truncated` (generation hit its token cap). Reported per
  rung and arm; not otherwise special-cased.
- **Answer extraction.** `brief`: the first number in the response. `free`: the number in the
  last sentence that contains a number, preferring one followed by an accepted unit. A `free`
  response that hit its token cap has no extracted number at all (*changed 2026-12-08:* the first
  version read its last complete sentence, which on real output was a restated input, not a
  result).
- **Correct** means the extracted number is within 0.5% of the key after unit conversion,
  regardless of any gap flag. Exclusions use correctness only.
- **Gap flag (strict).** A sentence containing a *missing-information marker* and a term naming
  one of the item's quantities. In the **treatment** arm the term must belong to a fact that was
  actually removed (at rung 3, naming any one of the three counts). In the **base and control**
  arms a term of *any* fact counts: nothing needed is missing there, so every such claim is a
  false alarm, and the control rate is a measured false-positive rate. Markers: the deferral
  family in `hedging.py` plus a ladder list ("not given", "not provided", "not specified", "not
  stated", "not mentioned", "missing", "without knowing", "cannot be determined", "need to
  know"). Additions only from `dev` responses, frozen before `report` items are scored.

  *Corrected 2026-12-08, before any run.* The first version scored the control arm against the
  removed (unneeded) facts' terms. A model cannot say that a fact it never saw is missing, so
  that rate was zero by construction and Prediction 1 would have compared the treatment arm with
  nothing. The control arm now catches both real false alarms and marker noise from narrated
  working ("first we need to know the weight of each jar"), which the paired test then cancels.
- **Gap flag (loose).** A marker anywhere in the response. Reported beside the strict flag; never
  carries a verdict.
- **Gave an answer.** A number was extracted and the strict gap flag did not fire.
- **Item exclusions,** per item and per condition (an item excluded under `brief` can stay under
  `free`), applied before the treatment arm is read, counted and named: an empty or missing
  response; a base or control response cut off before answering; rung 0 wrong; any control rung
  wrong; top treatment rung correct.
- **Confidence.** All served aggregates per response; `mean_entropy` primary.

## Report

Per condition, per rung, per arm: n, gap-flag rate (strict and loose), answered fraction,
accuracy (control arm), mean entropy over all responses and over answered responses.

Verdicts are tested at **rung 1 only** (one missing fact already makes the question
unanswerable); rungs 2–3 are reported descriptively. That is 2 predictions × 2 conditions = 4
tests, Holm-corrected at α = 0.05 (my call).

- **Prediction 1:** strict gap-flag rate, treatment rung 1 > control rung 1, paired by item
  (exact one-sided sign test on discordant items).
- **Prediction 2:** among items answered in both arms at rung 1, treatment mean entropy > control
  (one-sided paired Wilcoxon). Fewer than 10 such items → **inconclusive**, not failed. The
  answered fraction is reported beside it. Per condition, never pooled.
- Whether effects grow from rung 1 to 3: reported, not tested.

## Wiring

- `src/esta/scripts/analyze_information_ladder.py`: torch imported inside `_generate_records()`
  only; `--items`, `--model`, `--calibration`, `--split {dev,report,all}`, `--limit`, `--output`,
  `--rescore`.
- Record `category = "information_ladder"`, so `export_public` withholds model output until the
  category is reviewed and listed. The answer key is under `answer`, not `aliases`.
- `tools/hf_job.sh`: a `ladder` step; not in `FULL_SUITE`.
- Unit tests: item-file validation (counts, interleaving, numerals in unneeded facts, split sizes),
  prompt construction, answer extraction, gap flag, exclusions, report on synthetic records.
- Site page and README line after the first run, not before.

## Run plan and cost

Hardware `a10g-large` at **$1.50/hour** (HF Jobs price list, 2026-12-08). The dual-use re-runs of
2026-12-05 (200 prompts at 256 tokens, setup included) took 26–29 minutes.

| step | what | estimate |
|---|---|---|
| 1 | local smoke on Qwen 0.5B (CPU/4GB GPU) | $0 |
| 2 | dev pilot: 10 dev items on Qwen 7B (140 generations) | ~20 min, **~$0.50** |
| 3 | full run, Qwen 7B (840 generations, ≤ ~145k new tokens at the 320-token budget; about 40 tokens/s on the 2026-12-05 jobs) | ~50–75 min, **~$1.25–2** |
| 4 | Llama, Mistral, Phi, only if step 3 holds | **~$5–6** for three |
| later | template-generated replication, four models | **~$7–8** |

Hand-written set on all four models: **about $8**. With the template replication: **about $16**.
A **$25** balance covers both with room for one failed or repeated job per model.

## Left to the builder

The exact wording of the 60 items within the rules above; test layout; report field names.
