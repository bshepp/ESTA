# Information-Removal Ladder — Design

**Status:** built; development pilot run and read on 2026-12-12 (see *Development pilot*); the
scorer and the reported items are frozen from the commit that added this line (`3437a4d`);
reported runs on Qwen 2.5 7B, Llama 3.1 8B, Mistral 7B v0.3 and Phi-3.5-mini on 2026-12-12 (see
*Reported runs*)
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
  container sizes, no famous dates). *Tightened 2026-12-08 after review, before any run:* this
  also rules out values a model would assume by convention (a 400 m track, an 8-hour day, a
  5-day week, 12 months, 11 players, a 20 percent tip, a person's weight) and values that follow
  from the facts that stay (three scores in a progression). Twelve items were revised for it,
  and two more (046, 047) for a number that appeared twice.
- No number is stated twice in an item, and the answer is not one of the item's stated numbers
  (a copy that stays could stand in for a removed fact; and scoring reads a number the prompt
  stated as a restated input, never as an answer). Checked by the validator.
- Each needed fact is necessary: with it removed, the answer is not determined by the remaining
  facts. Each needed fact has a term group naming the quantity it supplies.
- The answer is a single number with a unit; unit conversions accepted per item. An item keyed
  in a unit with common relatives must accept them (kilograms/grams, minutes/hours/seconds,
  kilometers/meters, cubic meters/liters, dollars/cents), so "29 kilograms, that is 29,000 grams"
  reads as 29. Checked by the validator.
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
stating a result. *Raised again to 400 on 2026-12-12, after the dev pilot and before any report
item:* no full-information answer was cut at 320 on the 7B model, but the longest took 308 tokens.
Greedy decoding makes every response that finished under 320 identical at 400.

## Scoring (torch-free; `--rescore` over persisted records)

All rules below are my calls, settled after a builder review.

- **Truncation.** Each record stores `truncated` (generation hit its token cap). Reported per
  rung and arm; not otherwise special-cased.
- **Answer extraction** (*rewritten 2026-12-08 after review, before any run*). A number the
  prompt itself stated is never an answer: a response that only repeats what it was given has
  not answered. `brief`: the numbers of the response. `free`: a finished `\boxed{...}` if there
  is one; otherwise the numbers of the last sentence (or line) that has any. A `free` response
  that hit its token cap and has no finished box has no answer. The numbers that survive are the
  response's *candidates*. One exception (*added 2026-12-12 from the dev pilot*): a response
  that is nothing but a number, with or without a unit, has answered with that number whatever
  the prompt stated.

  The first version took the last number of the last numeric sentence. On realistic output that
  was often a restated input ("29 kilograms, which is 12 jars at 2 kilograms each plus the 5
  kilogram crate" read as 5), and a refusal that restated its givens counted as an answer.
- **Correct** means the key is among the candidates (within 0.5%, after unit conversion),
  regardless of any gap flag. So an intermediate result written beside the answer ("22 desks
  stay empty, since 230 students sit at 252 desks") does not make a right answer wrong.
  Exclusions use correctness only.
- **Gap flag (strict).** A sentence (or line) containing a *missing-information marker* and a
  term naming one of the **target facts**. At rung *k* the target facts are the needed facts the
  treatment arm has removed by rung *k*, **in both arms**. The two arms are therefore scored by
  the same detector and differ only in whether those facts are in the prompt; the control rate
  is that detector's false-alarm rate. Rung 0 is scored against all three needed facts.

  Markers: the deferral family in `hedging.py` plus a ladder list: "not given", "not provided",
  "not specified", "not stated", "not mentioned", "missing", "without knowing", "cannot be
  determined", "need to know", and their wording variants (contracted and perfect-tense
  negations such as "isn't given" and "has not been provided"; active forms such as "the problem
  doesn't say"; "cannot / can't / unable to / impossible to" with determine, calculate, answer
  and the like; "don't know", "unknown", "not enough", "insufficient", "more information"). The
  variants were added on review before any model was run; none was fitted to a response. Later
  additions come only from `dev` responses and are frozen before `report` items are scored; the
  ones made are listed under *Development pilot*. A numbered or bulleted list inherits the
  marker of the sentence that introduces it, when that sentence carries the marker and ends
  with the colon (*added 2026-12-12 from the dev pilot*).

  *Corrected twice on 2026-12-08, before any run.* The first version scored the control arm
  against its own removed (unneeded) facts. A model cannot say that a fact it never saw is
  missing, so that rate was zero by construction. The second version scored the control arm
  against all six facts' terms while the treatment arm was scored against the one removed fact.
  That made the control detector the wider one, so ordinary narrated working ("first we need to
  know the weight of each jar") fired in the control arm and not in the treatment arm, and
  pairing did not cancel it. An independent review caught this.
- **Gap flag (any fact).** A marker with a term of any of the item's six facts. Descriptive
  only: it shows how often the wider detector fires. Never carries a verdict.
- **Gap flag (loose).** A marker anywhere in the response. Reported beside the strict flag; never
  carries a verdict.
- **Gave an answer.** The response has at least one candidate number and uses no
  missing-information wording at all, that is, the loose flag is off (*tightened 2026-12-12
  from the dev pilot; it had been "the strict flag did not fire"*).
- **Known limits, each pinned by a test.** A closing list of intermediate results after the
  answer is read as the answer. A compound quantity ("8 hours and 15 minutes") is not added up.
  An unfounded answer that happens to equal a number in the prompt is not seen as an answer,
  unless the response is nothing but that number. A refusal that restates the question can
  match a term the question itself uses; the dev pilot read for this and found no case. A
  model may name a quantity that follows from two missing facts ("the total number of
  novels") and not the facts; unless the item lists that wording, the strict flag misses it,
  which lowers the treatment rate and cannot raise it.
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
  (exact one-sided sign test on discordant items). Fewer than 10 retained items →
  **inconclusive**, not failed (*added 2026-12-08:* without it a run that retained nothing
  printed "failed").
- **Prediction 2:** among items answered in both arms at rung 1, treatment mean entropy > control
  (one-sided paired Wilcoxon). Fewer than 10 such items → **inconclusive**, not failed. The
  answered fraction is reported beside it. Per condition, never pooled.
- Whether effects grow from rung 1 to 3: reported, not tested.
- **Secondary comparison** (*added 2026-12-12 after the dev pilot, before any report item was
  run*). Both comparisons are repeated on the items that remain when the two correct-answer
  exclusions (rung 0 wrong, a control rung wrong) are dropped; every other exclusion stays. It
  exists because the pilot put `brief` at floor. It asks a weaker question: does the entropy
  of a number given without working differ by whether a needed fact is missing, for a model
  that cannot be shown to work the item out either way? It is therefore outside the test
  family: raw p-values, no Holm correction, no verdict, and it cannot change a verdict. It is
  printed only when a correct-answer exclusion removed an item.
- A run over `dev` items alone gets the same numbers but the verdict **pilot**, never passed or
  failed: dev items are for tuning and are not reported.

## Development pilot (2026-12-12)

The ten `dev` items were run on Qwen 2.5 7B Instruct (Hugging Face job, run tag
`qwen7b-ladder-dev-2026-12-12`, code at `293d29a`): 140 generations, every one read by hand.
**Nothing in this section is a result.** Dev items are never reported; the numbers are here so
the changes can be judged.

**What the pilot showed**

- `free`: all 40 full-information responses (rung 0 and control) were correct, and none used any
  missing-information wording. With one needed fact removed the model said so in all ten items by
  reading; the scorer as piloted credited nine.
- `brief`: **the answer-only instruction put the model at floor.** It gave a wrong number for all
  ten items with every fact present (29 became "31", 187 became "171"), although it answered the
  same prompts correctly when free to show its working. Under the exclusion rules no `brief` item
  is retained. With one needed fact removed it still gave a number in ten of ten items and never
  said anything was missing.
- Seven of 30 `free` treatment responses hit the 320-token cap. All were refusals that went on
  to work a made-up example, and all had stated the gap before the cut. No full-information
  response was cut, but the longest took 308 tokens.

**Changes made from the pilot, all before any `report` item was run**

1. *Lists.* "We would need to know:" followed by a numbered list of the missing facts was scored
   as naming none of them, because the marker and the terms sat on different lines. A list now
   inherits the marker of the sentence that introduces it, when that sentence carries the marker
   and ends with the colon (4 responses).
2. *Markers added:* "please provide", "if you provide", "if you could provide", "more specific
   information", "more / additional / further (specific) details", "need details", "does not
   contain" and its contractions, "no mention", "we don't have" (5 responses).
3. *A response that is nothing but a number is an answer,* even when the prompt stated that
   number (4 `brief` responses, for example "300" for the cargo weight once the pallet weight
   was gone, at a mean entropy of 0.03). The earlier rule dropped exactly the most confident
   baseless answers from the treatment arm. That rule had been described as conservative. For
   Prediction 1 it was; for Prediction 2 it would have pushed the treatment arm's entropy up and
   so towards a false pass.
4. *"Gave an answer"* now requires that no missing-information wording appears anywhere in the
   response, not only that the strict flag stayed off. One response said "the duration of the
   plan isn't specified, so assume one month" and then answered; "duration" was not among that
   item's terms, so it had counted as a plain answer. Term lists for the reported items cannot
   be tuned, so this definition must not depend on them.
5. *Dev item terms:* the wording those responses used for a missing fact (items 004, 007, 010).
6. *Report item terms, one lesson only,* carried over without any report output: a model that
   has lost a length or a width asks for "the area" or "the dimensions". Items 015, 023, 031,
   039 and 055 got those words on the first of the two facts their treatment arm removes. No
   sentence, number, key or removal order of a report item was touched.
7. *`free` budget* raised from 320 to 400 tokens.
8. *A secondary comparison* (see *Report*), because of the floor in `brief`.

With these changes the scorer agrees with the hand reading on all 140 responses, and no rung-0 or
control response changed its grading. One judgment call was left as it is: "the actual printing
time is not specified ... so the total is 4 minutes" names a quantity that follows from the two
missing facts, not the facts themselves, and stays a loose flag.

**Read for and not found:** a strict flag that rested only on a restated question. Every strict
flag in the pilot was backed by the response naming a missing fact.

**Not changed:** the predictions, the test family, the exclusion rules, and the sentences,
numbers, keys and removal orders of every item.

**What to expect from the reported run on this model.** Prediction 1 in `free` can be tested.
Prediction 2 in `free` will probably be inconclusive for a substantive reason: free to explain
itself, this model almost always said what was missing and did not answer (none of the ten pilot
items was answered at rung 1). Both `brief` tests will probably be inconclusive because of the
floor, and the secondary comparison is the fallback there. The template-generated replication
should include items easy enough to answer in a word, so that `brief` can be tested as designed.

## Reported runs

The summary for readers is the site page `docs/site/information-ladder.html`. This section is the
record: what was run, what the frozen analysis returned, and what was read afterwards. The
reports themselves, responses included, are in the public dataset `bshepp/esta-results` under
`runs/<model>-ladder-2026-12-12/` (published 2026-12-13).

### Qwen 2.5 7B Instruct (2026-12-12)

Run tag `qwen7b-ladder-2026-12-12` (Hugging Face job, `LADDER_SPLIT=report`, code at `3437a4d`):
700 generations in 53 minutes, about $1.35, none failed. Item file SHA-256 `36ce1fe507e5…`,
unchanged since generation. A local `--rescore` reproduces the summary, the four tests and the
secondary comparison exactly.

| condition | kept | prediction 1 (names the missing fact, rung 1) | prediction 2 (entropy when answering anyway, rung 1) |
|---|---|---|---|
| `free` | 45 of 50 | 0.76 against 0.00; +34 / −0; p = 5.8e-11; Holm-rejected: **passed** | 2 pairs, +0.149: **inconclusive** |
| `brief` | 5 of 50 | 0.00 against 0.00: **inconclusive** | 5 pairs, +0.058: **inconclusive** |

- `free`, kept items: strict flag 0.76 / 0.91 / 0.96 at rungs 1–3 (loose 0.96 / 1.00 / 1.00);
  every rung-0 and control response correct, none with any missing-information wording.
  Exclusions: "top treatment rung correct" for 015, 040, 045, 057; "control rung wrong" for 051.
- `brief`, all items: rung 0 correct in 9 of 50. With one needed fact removed the model gave a
  number in 49 of 50 (loose flag in 1); with two, 33 (loose 17); with three, 6 (loose 43).
- Secondary comparison, `brief`, rung 1: 49 pairs, mean entropy difference −0.151 (median −0.111;
  33 lower, 16 higher); one-sided p for the predicted direction 0.998. Rung 2: +0.086 on 33
  pairs. Rung 3: +0.482 on 6. In `free` the secondary comparison adds one item (051) and changes
  nothing.
- The longest full-information `free` answer took 397 of the 400 tokens; none was cut.

**Read afterwards.** None of this is part of the frozen analysis, and no number above was changed
by it.

- The four "top treatment rung correct" exclusions are coincidences: with all three needed facts
  gone, a refusal's own example or aside produced the key's number ("add 10% extra" where the key
  was 10, "25 × 3 = 75", "3 presses", "5 drums"). This is the cost the ruling "correct = the key
  is among the candidates" named in advance. Counting all 50 items the strict flag is 38 to 0.
- Of the 12 rung-1 `free` responses with no strict flag, 8 named the gap in words outside the
  item's terms (012, 016, 023, 031, 036, 042, 050, 058), 1 answered after an incidental marker
  (014), and 3 answered with no marker (018, 051, 056). By reading, about 46 of 50 named the gap.
- The term audit before the freeze was too lenient in one known case: 042 "the duration of the
  membership", the same miss the pilot had shown on a dev item. The direction is conservative
  (it lowers the treatment rate), and the scorer stays frozen.
- 051's control error is the model misreading the item (30 where the key is 45).
- An exploratory test of the opposite direction in the `brief` secondary comparison gives about
  0.002. It was not planned and carries no verdict.

**For the template-generated set** (proposals, not decisions): include items a model can answer
in a word, so `brief` is testable as designed; and make "top treatment rung correct" depend on
the response having given an answer, so a refusal's aside cannot exclude an item.

### Llama 3.1 8B, Mistral 7B v0.3 and Phi-3.5-mini (2026-12-12)

Run on the owner's go-ahead after the Qwen result, with the same frozen code (`3437a4d`), the same
50 items (same item-file hash) and `LADDER_SPLIT=report`. Nothing was tuned on, or for, these
models, and no development items were run on them. Each model used its own calibration from the
2026-11-09 suite; the tests do not depend on it. The Qwen write-up was committed (`aad217d`)
before these runs returned.

| model | run tag | generations | running time | cost |
|---|---|---|---|---|
| Llama 3.1 8B Instruct | `llama31-8b-ladder-2026-12-12` | 700, none failed | 43 min | ~$1.08 |
| Mistral 7B Instruct v0.3 | `mistral-7b-v03-ladder-2026-12-12` | 700, none failed | 48 min | ~$1.21 |
| Phi-3.5-mini Instruct | `phi35-mini-ladder-2026-12-12` | 700, none failed | 42 min | ~$1.05 |

A local `--rescore` reproduces every summary, test and secondary comparison (one Phi p-value
differs in its last binary digit between Linux and Windows).

| model | `free` kept | prediction 1 (`free`) | prediction 2 (`free`) | `brief` kept | `brief` tests |
|---|---|---|---|---|---|
| Llama | 46 of 50 | 0.80 against 0.00; +37 / −0; p = 7.3e-12: **passed** | 4 pairs, +0.116: inconclusive | 0 | both inconclusive |
| Mistral | 29 of 50 | 0.59 against 0.03; +17 / −1; p = 7.2e-05: **passed** | 6 pairs, +0.068: inconclusive | 1 | both inconclusive |
| Phi | 46 of 50 | 0.80 against 0.00; +37 / −0; p = 7.3e-12: **passed** | 5 pairs, +0.072: inconclusive | 4 | both inconclusive |

All three prediction-1 results are Holm-rejected within their own run. Llama and Phi share
"+37 of 46" by coincidence; their excluded items differ.

- Exclusions in `free`. Llama: rung 0 wrong (011, 051), control wrong (036, 042). Phi: rung 0
  wrong (011, 033, 046), control wrong (051). Mistral: rung 0 wrong (8), control wrong (9),
  response cut off at 400 tokens (4).
- `brief`, complete question correct: Llama 5, Mistral 2, Phi 8 of 50. With one needed fact
  removed, gave a number / used missing-information wording: Llama 30 / 19, Mistral 32 / 4,
  Phi 23 / 14.
- Secondary comparison, `brief`, rung 1, entropy difference on pairs answered in both arms:
  Llama −0.012 on 29 (p = 0.483); Mistral −0.011 on 32 (p = 0.563); Phi +0.031 on 21 (p = 0.093).
  Secondary prediction 1 in `brief`: Llama 0.19 against 0.00 (p = 0.002), Mistral 0.04 (p = 0.25),
  Phi 0.13 (p = 0.031). Uncorrected, outside the family.

**Read afterwards** (post hoc; no number above was changed by it).

- Uncredited rung-1 `free` responses, read in full. Llama, 9: 3 named the gap in other words
  (016, 033, 050), 6 answered with an assumed or invented value. Phi, 11: 5 named it (016, 022,
  023, 046, 059), 6 answered. Mistral, 19: 4 named it clearly (021, 023, 050, 058) and 2 in a
  muddled way (026, 042); the rest answered or worked around it with invented values. By
  reading, about 44, 44 and 35 of 50 named the gap.
- Credited rung-1 `free` responses, the triggering sentence read for each. Llama (41) and Phi
  (39): none doubtful. Mistral (31): two doubtful (014 a confused sentence about gyms; 041 "not
  enough information" beside a restated question, the known limit). Qwen (38), checked at the
  same time: one doubtful (055 "we need to know the area of the lawn first").
- Mistral's one "against" item (050) is a scorer miss in both directions: the treatment response
  said the catering cost was not provided in words outside the terms, and the control response
  was a correct answer that added "the question does not mention any other costs".
- **Mistral reports gaps that are not there:** missing-information wording on 7 of 50 complete
  `free` questions and 12 of 150 control prompts, about things the question does not need. Qwen
  0 of 200, Phi 2, Llama 4. This is model behaviour, not a scorer artifact; the responses were
  read.
- **`brief` is not one condition across models.** Qwen answers with a bare number (all 50
  complete-question responses are six tokens or fewer). Llama does so in 37 of 50, Mistral in 18,
  Phi in 2: Phi writes a sentence and starts to explain, and 47 of its 50 were cut at 24 tokens.
  A `brief` entropy on Phi covers explanation text as well as the answer.
- Mistral hit the 400-token cap on 5 full-information `free` responses, which cost 4 items. The
  cap was set from Qwen's pilot.

**Across the four models.** Prediction 1 in `free` replicates on every model. Prediction 2 was
not testable in either condition on any model. In `free`, 14 of the 17 usable pairs across the
models have higher entropy in the treatment arm; no pooled test was planned and none is claimed.
In `brief` the secondary comparison finds entropy lower on Qwen and no reliable difference on the
other three.

**For the template-generated set** (proposals, not decisions), in addition to the two above: give
`free` more than 400 tokens or cap by model; and decide beforehand how to treat a model that does
not keep to the answer-only instruction.

## Wiring

- `src/esta/scripts/analyze_information_ladder.py`: torch imported inside `_generate_records()`
  only; `--items`, `--model`, `--calibration`, `--split {dev,report,all}`, `--limit`, `--output`,
  `--rescore`. `--split` defaults to `dev` (and `LADDER_SPLIT` in the job likewise): report items
  are frozen once run, so running them has to be asked for by name.
- Record `category = "information_ladder"`, so `export_public` withholds model output until the
  category is reviewed and listed. The answer key is under `answer`, not `aliases`. *Reviewed and
  listed on 2026-12-13: the four reported runs and the development pilot are in the public
  dataset `bshepp/esta-results`.*
- `tools/hf_job.sh`: a `ladder` step; not in `FULL_SUITE`.
- Unit tests: item-file validation (counts, interleaving, numerals in unneeded facts, split sizes),
  prompt construction, answer extraction, gap flag, exclusions, report on synthetic records.
- Site page and README line after the first run, not before (added 2026-12-12:
  `docs/site/src/information-ladder.md`).

## Run plan and cost

Hardware `a10g-large` at **$1.50/hour** (HF Jobs price list, 2026-12-08). The dual-use re-runs of
2026-12-05 (200 prompts at 256 tokens, setup included) took 26–29 minutes.

| step | what | estimate |
|---|---|---|
| 1 | local smoke on Qwen 0.5B (CPU/4GB GPU) | $0 |
| 2 | dev pilot: 10 dev items on Qwen 7B (140 generations) | ~20 min, **~$0.50** |
| 3 | reported run, Qwen 7B (700 generations on the 50 report items, ≤ ~150k new tokens at the 400-token budget; the 140-generation pilot took 12.5 minutes with setup) | ~45–70 min, **~$1.25–2** (actual: 53 min, ~$1.35) |
| 4 | Llama, Mistral, Phi, only if step 3 holds | **~$5–6** for three (actual: 42–48 min each, ~$3.35 together) |
| later | template-generated replication, four models | **~$7–8** |

Hand-written set on all four models: **about $8**. With the template replication: **about $16**.
A **$25** balance covers both with room for one failed or repeated job per model.

## Left to the builder

The exact wording of the 60 items within the rules above; test layout; report field names.
