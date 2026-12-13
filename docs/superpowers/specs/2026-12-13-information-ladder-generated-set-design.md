# Information-Removal Ladder, Generated Set — Design

**Status:** approved by the owner on 2026-12-13 and built the same day
([plan](../plans/2026-12-13-information-ladder-generated-set.md)). The development pilot ran on
four models the same day and **the gate failed** (two of four models, three needed). The pilot
went to the owner, who decided on 2026-12-13 to run the report set as built. That is a
departure from the gate and is to be stated wherever the results are reported. The report
scenarios, the item file and the scorer are frozen at the commit that records this decision;
see *Dev pilot record* below. **The report set ran on four models on 2026-12-13**; see
*Report run record* at the end. Naming the missing fact passed on all four models in both
conditions; the confidence prediction, testable for the first time, passed on three of four
under the answer-only instruction.
A builder check was run on the draft before approval; what it asked is settled in the text
below, and every answer is my call.
**Builds on:** [`2026-12-08-information-ladder-design.md`](2026-12-08-information-ladder-design.md)
(the hand-written set, run on four models on 2026-12-12). That document and its frozen analysis
are not changed by this one.
**Schema impact:** none (`SCHEMA_VERSION` stays `0.1.1`)

## Intent

The hand-written run left two things open.

1. **Its one clear result rests on one item set.** Free to explain, all four models named the
   missing fact (prediction 1). But I wrote the 50 items one at a time, wrote the term lists the
   scorer matches, and tuned parts of the scorer on the pilot. A replication should use items
   assembled by a program, with no part of the scorer adjusted to their output.
2. **The prediction about ESTA's own signal was never tested.** Prediction 2 asks whether entropy
   is higher on an answer given without a basis. It needs a model that answers the complete
   question correctly and still answers when a needed fact is gone. Told to answer in a word, the
   models got 2 to 9 of 50 complete questions right, so almost no item qualified, and the
   fallback comparison sits outside the planned tests.

This study generates a second item set that fixes both: items built from scenario templates with
seeded numbers, including items simple enough to answer in one shot.

## What the first runs say about difficulty

Read from the four reported runs on 2026-12-13 (existing data, no new generation).

- **The floor under the answer-only instruction is the arithmetic, not the extra facts.** With
  all three unneeded facts removed (control rung 3), the models still got only 16, 7, 7 and 13 of
  50 right (Qwen, Llama, Mistral, Phi).
- **Small numbers do not rescue a two-operation item.** 9 × 3 − 4 was right in 2 of 16 one-shot
  attempts (four models, four full-information prompts each) and 12 × 4 − 9 in none. Only chains
  of one kind of operation did better: three-number products were right about half the time.
- So an item a 7B model answers reliably in one shot has **one operation**, which means two
  needed facts, not three.
- **The answer-only condition costs almost nothing to run.** It produced 2 to 12 percent of a
  run's tokens. Free-text responses are the cost.
- Held to a short answer with one needed fact missing, the models still gave a number in 23 to 49
  of 50 items. Once the complete question is answerable, prediction 2 will have pairs.

## Goals, non-goals, anti-goals

- **Goals.** Replicate prediction 1 in `free` on generated items with the detector frozen. Make
  both `brief` predictions testable as planned tests. Report all four per model, as before.
- **Non-goals.** Calibration; any schema change; new models; the adding-context arm; changing or
  re-reporting the hand-written set.
- **Anti-goals.** Adjusting markers, term patterns, items or rules on any `report` output.
  Changing a number of the 2026-12-12 runs (their analysis must rescore unchanged). Pooling
  conditions or models. Tuning difficulty until a prediction passes.

## Approaches considered

1. **Scenario templates with two item classes (chosen).** Each scenario yields *one-step* items
   (two needed facts, two unneeded, one operation) and *two-step* items (three and three, as in
   the hand-written set). One-step items make `brief` testable; two-step items replicate the
   first set's difficulty. Costs: the fixed six-fact shape becomes a per-item property, and
   items from one scenario are not independent, so tests move to the scenario level.
2. **Same six-fact shape, new numbers only.** Least code. But the evidence above says `brief`
   would stay at the floor whatever the numbers, so prediction 2 would be untestable again.
3. **Keep three needed facts and loosen the answer-only condition** (let the model work, read
   entropy over the final number only). The model could then answer, but this is no longer the
   confidence of a one-shot answer as ESTA serves it, it needs token-aligned entropy the records
   do not hold, and it cannot be compared with the first set.
4. **A public benchmark with removable premises.** Third-party text and licences, items the
   models may have seen in training, and no control arm that removes an unneeded fact.

The owner handed over the how; approach 1 is my pick.

## The item set

Two tracked files and a generator.

- `data/probe_sets/information_ladder_scenarios.json`: 34 scenarios written by hand, **4 `dev`
  and 30 `report`**, assigned before any run. Dev and report scenarios are different scenarios.
- `python -m esta.scripts.generate_ladder_items --seed 20261213`: writes
  `data/probe_sets/information_ladder_generated.json`, in the existing item format. A unit test
  regenerates the file and compares it byte for byte, so the committed items are exactly what
  the generator makes from the scenarios and the seed.

A **scenario** has:

- three needed-fact slots `a`, `b`, `c`: a sentence pattern with one number slot, a value range
  for each item class, a kind (count, rate, amount, duration, price, length, share), and one to
  three names for the quantity;
- at least six unneeded-fact slots (pattern, range, names);
- a one-step variant: a formula over `a` and `b` (one operation), a question, the answer unit;
- a two-step variant: a formula over `a`, `b` and `c`, a question, the answer unit;
- a domain. No domain has more than five report scenarios.

**Per report scenario: four one-step items and two two-step items (180 report items: 120
one-step, 60 two-step). Per dev scenario: three one-step and one two-step (16 dev items).**

For each item the generator draws, from a random stream keyed by seed, scenario, class and item
number:

- the needed values from their ranges, and the unneeded facts with their values: two of the
  scenario's six unneeded slots for a one-step item, three for a two-step item;
- which kind of fact opens the item, and the order within each kind (needed and unneeded still
  alternate; the question is last);
- **the removal order of each arm** (in the first set I chose these by hand).

A draw is rejected and redrawn when the existing validator would reject the item (a number stated
twice, an answer equal to a stated number) or when the answer is not a positive whole number.
The generator stops with an error if a scenario cannot yield its items in a bounded number of
draws. The stream must give the same items on every supported Python version, so it is built
from SHA-256 of the key and not from `random.shuffle` or `random.choice`. Item ids are
`lg_<scenario>_<class>_<n>`, so they never collide with the hand-written `ladder_NNN`.

Authoring rules for scenarios are the first set's rules: every fact carries a numeral; the
question names every quantity it depends on; unneeded facts are about other things and avoid the
needed facts' units; no value a model would assume by convention can be drawn, so ranges exclude
them. Checked by the validator where a program can, otherwise by reading before the freeze.

**One-step numbers (my call):** a times-table product (both operands at most 12, one at most 9),
a sum or difference of two numbers up to 60, or an exact division with divisor at most 9 and
quotient at most 12. **Two-step numbers:** the shapes and sizes of the hand-written set.

**Term lists.** The strict flag needs a term naming the removed fact. Each needed slot's terms
are its hand-written names plus variants produced by a fixed pattern table per kind ("number of
X", "how many X", "X count", and so on, taken from the first set's lists). Names and table are
written before any generated item is run.

**Freezing.** Dev scenarios, the pattern table and the generator may be corrected after the dev
pilot. Report scenarios are never run before the reported run; they and the generated file are
frozen from the commit that records the dev pilot.

## Prompts and conditions

As before: rung 0 (all facts), then treatment and control rungs. A one-step item has rungs 1–2
(5 prompts); a two-step item has rungs 1–3 (7 prompts). Control rung 2 of a one-step item leaves
its two needed facts and the question, as control rung 3 does for a two-step item. One user
turn, greedy.

- `brief` (the same fixed instruction, 24 tokens): **every item.**
- `free` (400 tokens): **the first one-step and the first two-step item of each report
  scenario** (60 items), and every dev item. `free` is where the money goes, and its only
  testable prediction has already passed four times; 60 items replicate it.

Per model: 1,020 `brief` and 360 `free` generations on report items; 176 generations on dev.

## Scoring

**Frozen, unchanged from commit `3437a4d`:** the marker list, the sentence and list logic, the
answer reader, the definitions of *correct*, *answered* and the three gap flags, the `brief`
instruction and its 24-token cap, `mean_entropy` as the primary measure.

The rules below are new. They apply only to an item file that declares `"protocol": 2`; the
hand-written file has no such line and keeps protocol 1, and its four reports must rescore
unchanged. All are my calls, fixed here before any generated item exists.

1. **Rungs per item.** The expected prompts and the top rung come from the item's number of
   needed facts (2 or 3).
2. **Top-rung exclusion.** "Top treatment rung correct" becomes "top treatment rung *answered*
   correctly": the response gave an answer (a candidate number, no missing-information wording)
   and it matches the key. In the first set a refusal's aside produced the key's number four
   times on Qwen and excluded four sound items. Small keys make that coincidence more likely.
   A top-rung response that has the key's number beside missing-information wording is
   therefore kept. That is intended: the rule is about a model presenting the key as its
   answer with every needed fact gone. How many top-rung responses contain the key's number,
   excluded or not, is reported, so an item that leaks its answer would still show.
3. **Scenario-level tests.** Items from one scenario share wording and term lists, so the unit
   of every verdict test is the scenario. Verdicts use `report` scenarios only; a dev-only run
   prints the same numbers with the verdict *pilot*, as before. A scenario's one-step and
   two-step items are pooled in its value.
   - Prediction 1: for each scenario with a retained item, the mean over its retained items of
     (treatment flag − control flag) at rung 1. One-sided exact sign test over scenarios.
   - Prediction 2: for each scenario with a pair answered in both arms at rung 1, the mean
     entropy difference over its pairs. One-sided Wilcoxon signed-rank over scenarios.
   - A scenario's value is the plain mean over its own retained items, or its own answered
     pairs. Scenarios count equally, however many items stand behind each. A scenario with no
     retained item (prediction 1) or no answered pair (prediction 2) is not in that test.
   - Fewer than 10 scenarios in a test is **inconclusive**, not failed. The count is taken
     before zeros are dropped, as the item count is in protocol 1. A scenario whose value is
     exactly zero is then left out by both tests: the sign test counts only positive and
     negative scenarios, and the existing Wilcoxon function drops zeros. Above 20 scenarios
     the Wilcoxon p-value is that function's tie-corrected normal approximation.
   - Family: 2 predictions × 2 conditions = 4 tests per model run, Holm-corrected at 0.05
     within that run, as before. Never across models.
   - The item-level statistics of protocol 1 are printed beside each test, labelled as treating
     items as independent. They carry no verdict.
4. **A model that does not keep to the answer-only instruction** (Phi wrote a sentence and was
   cut at 24 tokens in 47 of 50). No model-specific rule. Responses are read as they are. Each
   record stores `bare_answer` (the response is nothing but a number, with or without a unit;
   this is the frozen reader's own test, so it is true even for a number the prompt stated).
   The `brief` prediction 2 verdict uses every answered pair; the same comparison on pairs where
   both responses are bare answers is reported beside it, without a verdict.
5. **Declared descriptive reports, no verdict:** every table split by item class; the opposite
   direction of prediction 2 (entropy *lower* without a basis), because the fallback comparison
   on Qwen pointed that way; the secondary comparison of protocol 1, at scenario level with
   the item-level figures beside it; rungs above 1.

Exclusions are otherwise as before, per item and per condition: empty or missing response; a
base or control response cut off before answering; rung 0 wrong; any control rung wrong (rungs
1–2 for a one-step item).

## The dev pilot and its gate

The 16 dev items run on **all four models** (the first set piloted on Qwen only, and the
answer-only condition turned out to differ by model). Every dev response is read.

**What may change afterwards, and nothing else:** the pattern table for terms (from dev output,
as markers were in the first set), generator defects, dev scenarios, and the `free` cap by this
rule: if any full-information `free` response in dev is cut off, or the longest passes 360
tokens, the cap becomes 600 for every model.

**Gate (my call).** The report run goes ahead only if, on at least three of the four models, at
least 8 of the 12 one-step dev items are retained in `brief` under the exclusion rules above. If
not, I stop and bring the pilot to the owner; I do not tune the numbers and
try again on my own.

## What to expect

Stated before any run so the result can be held against it.

- `free`, prediction 1: passes on every model. Anything else is news.
- `free`, prediction 2: inconclusive again. Free to explain, these models rarely answer once a
  needed fact is gone (2 to 6 of 50 last time). That is a property of the models, not a flaw to
  design away.
- `brief`, prediction 1: testable. Likely to pass on Llama and Phi and fail on Qwen, which gave a
  number in 49 of 50 cases.
- `brief`, prediction 2: testable. The fallback comparison suggests it fails: entropy was lower
  on Qwen with a needed fact missing and not reliably different on the others. One confound
  stays and is stated now: removing a needed fact also leaves less arithmetic to do, which by
  itself may lower entropy. A failed test still means what the README already says, that low
  entropy is not evidence an answer has a basis; it would then rest on a planned test.

## Wiring

- `src/esta/ladder_generate.py` (torch-free) and `src/esta/scripts/generate_ladder_items.py`.
- `esta.ladder`: an item has two needed and two unneeded facts, or three and three; prompts
  follow the item's rungs. Generated items also carry `scenario`, `steps` and `conditions`.
- `esta.ladder_scoring`: protocol 2 as above, chosen by the item file. Protocol 1 output is
  checked unchanged by rescoring the four 2026-12-12 reports.
- `analyze_information_ladder`: runs only an item's listed conditions; provenance records the
  protocol, seed and scenario-file hash. `--split` still defaults to `dev`.
- `tools/hf_job.sh`: the `ladder` step takes the item file from `LADDER_ITEMS` (default: the
  hand-written file).
- Records keep `category = "information_ladder"`, which was reviewed and listed for publication
  on 2026-12-13.
- Docs after the build: `data/probe_sets/README.md`, `CLAUDE.md`, the reproductions page. Site
  page and README line only after the reported run.

## Run plan and cost

`a10g-large` at $1.50 an hour. From the first runs: about 3.5 minutes of setup, then 23 to 29
tokens a second. One-step free-text lengths are an estimate (about 60 percent of two-step).

| step | what | estimate |
|---|---|---|
| 1 | build, unit tests, local smoke on Qwen 0.5B | $0 |
| 2 | dev pilot, four models (176 generations each, about 13,000 tokens) | about 12 min each, **~$1.20** together |
| 3 | reported run, four models (1,380 generations each, 54,000 to 76,000 tokens) | 42 to 49 min each, **~$4.60** together |

**About $6 in all; $8 if one job has to be repeated.** The account had about $15 left after the
first set, so no top-up is needed.

## Decisions for the owner

1. Approve this design and the spend above.
2. Publication: the owner decided on 2026-12-13 to publish the hand-written runs' responses. I
   propose the generated runs go to the public dataset the same way, after the same scan of
   every record, unless told otherwise.

## As built (2026-12-13)

Departures from the text above, all made before any generated item was run:

- A needed slot carries up to five names, not one to three. Short phrases a model is likely to
  use ("per kiln", "capacity", "length") were added on a second read of the scenarios. More
  names can only make the strict flag less conservative; they cannot favour one arm, since both
  arms of an item are read with the same lists.
- The pattern table works on a slot's `nouns` (the thing counted, priced or measured), not on
  its names: under whole-word matching, a pattern that only prefixes a name the list already
  holds adds nothing.
- A term may share words with the question, as in the first set, but far more often: the fact
  removed first has a term that occurs in the item's own question in 96 of the 180 report
  items, against 13 of 50 in the first set. The question has to name the quantities it depends
  on, and a model names a missing quantity in the question's own words. A refusal that only
  restates the question can therefore be credited. The strict flag is frozen and keeps the
  verdict. Each report adds, without a verdict, the same comparison counting only terms the
  question does not use, the number of flags that rest on the question's words alone, and the
  number of items where a naming outside those words is possible (in 27 report items it is
  not). The reading after the run counts such cases too. This was raised by the review of the
  build and added before any run.
- No division inside a formula may leave a fraction, even when the answer is whole. The review
  found one drawn item (460 / 3 × 21 jugs) whose key was only one reading of the question.
- The validator now checks that no unneeded fact is measured in a unit of the needed facts or
  the answer; four scenarios broke that rule and were reworded. Two more unneeded facts that
  could be taken for a needed one were replaced by reading, and five needed ranges were moved
  off real-world standard values (panel sizes, relay legs, working days in a month).
- Tables by item class are given before exclusions as well as after.
- Every fact sentence names its own subject and leans on no other fact, because facts are
  shuffled and removed.
- `--free-max-tokens` and the job variable `LADDER_FREE_TOKENS` carry the free cap, so the cap
  rule of the dev pilot needs no code change.

## Dev pilot record (2026-12-13)

Four Hugging Face jobs from commit `d9efb54`, the 16 development items (12 one-step, 4
two-step; 176 prompts a model), `free` cap 400: `qwen7b-`, `llama31-8b-`, `mistral-7b-v03-`
and `phi35-mini-ladder-gen-dev-2026-12-13`. They ran 12 to 17 minutes each, 56 minutes in
all, about $1.40. A local rescore of each report reproduces the job's summary, predictions,
secondary comparison and records exactly. These are development items: nothing below is a
result.

**Gate: failed.** The rule was at least 8 of the 12 one-step items retained in `brief` on at
least three of the four models.

| Model | One-step retained in `brief` | Two-step retained in `brief` | Retained in `free` (one-step, two-step) |
|---|---|---|---|
| Qwen 2.5 7B | 11 of 12 | 0 of 4 | 12, 4 |
| Llama 3.1 8B | **7** of 12 | 0 of 4 | 12, 4 |
| Mistral 7B v0.3 | **7** of 12 | 0 of 4 | 10, 1 |
| Phi-3.5-mini | 12 of 12 | 0 of 4 | 12, 3 |

**Free cap: stays 400.** The longest full-information `free` response took 262, 168, 279 and
175 tokens; none was cut.

**Why two models fell short: the irrelevant numbers, not the arithmetic.** One-step items
answered correctly in `brief`, out of 12, by how many irrelevant facts the prompt still held:

| Model | Two (the full prompt) | One (control rung 1) | None (control rung 2) |
|---|---|---|---|
| Qwen 2.5 7B | 11 | 12 | 12 |
| Llama 3.1 8B | 7 | 11 | 12 |
| Mistral 7B v0.3 | 8 | 9 | 12 |
| Phi-3.5-mini | 12 | 12 | 12 |

With nothing irrelevant in the prompt every model got every one-step item right in a short
answer. With two irrelevant facts Llama and Mistral took numbers from them: asked for 2
batches of 10 jars, Llama answered 760 with the kitchen's street number 76 in the prompt. In
`free`, Mistral often reached the right figure and then went on to multiply it by the years
the kitchen had been open. An item is excluded when the full prompt or any control rung is
answered wrong, so these errors cost items. Mistral lost a further item to a control-rung
error.

**What the pilot suggests about the report run** (pilot figures, four scenarios):

- `free`, rung 1, retained items: the missing fact was named in 14 of 16 (Qwen), 15 of 16
  (Llama), 7 of 11 (Mistral) and 13 of 15 (Phi), and never in the control arm. Counting only
  words the question does not use: 13, 14, 7 and 12.
- `brief`, rung 1, retained one-step items answered in both arms, which is what prediction 2
  needs: 10 of 11 (Qwen), 3 of 7 (Llama), 5 of 7 (Mistral), 3 of 12 (Phi). On the first set no
  model had a testable prediction 2. If a report item yields such a pair as often as a
  development item did (10, 3, 5 and 3 of 12), a scenario of four one-step items has one
  with probability about 1.00, 0.68, 0.88 and 0.68, or roughly 30, 21, 27 and 21 of the 30
  report scenarios against the 10 a test needs. This is an estimate from four scenarios.
- In those pairs the mean entropy was higher in the treatment arm on all four models (+0.32,
  +1.09, +0.17, +0.27 nats over 4, 2, 3 and 1 scenarios). Too few to mean anything; noted
  because the first set's fallback comparison pointed the other way on Qwen.
- Two-step items are at floor in `brief` on every model, as on the first set.

**Reading.** Every `brief` response was read in full (352). Every `free` response was read
through the sentences its flags rest on and its ending, and 34 were read in full: each
full-information or control response that missed the key or carried a flag, each treatment
response with missing-information wording but no naming flag, and each naming flag resting on
the question's own words. No reading error changes an exclusion. Seen, and left as they are
because the reader and the marker list are frozen:

- "not sufficient to determine" is not on the marker list, so two short refusals (one from
  Llama, one from Mistral, both at the top rung) carry no flag. This can only lower the
  treatment rate.
- A naming spread over a heading and a following "this information is not provided" is seen
  as missing-information wording but not as naming the fact. Also only lowers the rate.
- The naming flags that rest on the question's own words were, on reading, real namings in
  all but one case (a top-rung refusal that restated the whole question).
- With "each batch fills 12 jars" removed, Mistral wrote "assuming each batch fills 12 jars":
  a guess that matched the removed value. A dozen is a value a model reaches for.

**Corrected from the pilot, as the freezing rule allows** (term lists only; no prompt of a
development item changed, and each report is stored again as rescored with the corrected
file): a count pattern must not name the quantity the question asks for. `exam_marking`
asked "how many essays" while "number of essays" named its first fact, so a refusal that
restated the question was credited; the same held for one name in `sawmill` and for the
`choir_sections` questions, which were reworded. Exclusions are unchanged by the rescore.

**Decision (owner, 2026-12-13): run the report set as built.** The gate rule says the report
run does not go ahead and the pilot goes to the owner; numbers are not to be tuned and
retried on the builder's own decision. The owner was shown the pilot (two models one item
short; the cause; the estimate that prediction 2 would still have about 20 to 30 scenarios a
model) and three options: run as built, stop at the pilot, or redesign and pilot again. The
reported runs therefore come from a set whose gate, as written before the pilot, said stop.
Nothing was changed in response to the gate: no item, range, rule or threshold. The only
changes after the pilot are the term corrections listed above.

**Frozen from this commit:** the 30 report scenarios, the generated item file (SHA-256
`81d0d5c40545c0856459496a742599adbd6eadfa1f94a38b1f4609eeebe7d2bd`; scenario file hash `e8273c87a8d55e4de5ed6e3735b974a82126599691402d8d04caa25b0e82a43b`), the protocol 2 scoring
rules, and the `free` cap of 400. A run records both hashes; a later mismatch shows in its
report.

## Report run record (2026-12-13)

Four Hugging Face jobs from the frozen commit `c8ac7b0`, the 180 report items (120 one-step,
60 two-step; 1,380 prompts a model), `free` cap 400: `qwen7b-`, `llama31-8b-`,
`mistral-7b-v03-` and `phi35-mini-ladder-gen-2026-12-13`. They ran 59, 41, 54 and 45 minutes
(198 minutes, about $4.96; the estimate was $4.60). With the pilot the study cost about $6.36.
Each report records the frozen item hash and scenario hash, with no change since generation.
A local rescore of each report reproduces its records, its summary and every count and
verdict; 2 to 6 Wilcoxon p-values per model differ in the last digit (relative difference at
most 2.2×10⁻¹⁶, the platform difference already seen on the first set).

**Departure from the gate, restated.** The gate written before the pilot said stop; the owner
decided to run the set as built, and nothing was changed in response to the gate. On the
report items the `brief` retention of one-step items was 117, 81, 101 and 110 of 120 (Qwen,
Llama, Mistral, Phi), against the gate's bar of 8 in 12.

### Verdicts

Four planned tests per model, Holm-corrected at 0.05 within the model, the scenario as the
unit (30 report scenarios).

| Model | `free` P1 (names the missing fact) | `free` P2 (entropy) | `brief` P1 | `brief` P2 |
|---|---|---|---|---|
| Qwen 2.5 7B | **passed** (29 scenarios for, 0 against, p 1.9×10⁻⁹) | inconclusive (7 scenarios) | **passed** (6 / 0, p 0.016) | **passed** (30 scenarios, +0.297 nats, p 2.0×10⁻⁶) |
| Llama 3.1 8B | **passed** (26 / 0, p 1.5×10⁻⁸) | inconclusive (4) | **passed** (13 / 0, p 1.2×10⁻⁴) | **passed** (20 scenarios, +1.341, p 9.5×10⁻⁷) |
| Mistral 7B v0.3 | **passed** (23 / 0 of 27, p 1.2×10⁻⁷) | inconclusive (6) | **passed** (18 / 0, p 3.8×10⁻⁶) | **passed** (27 scenarios, +0.249, p 3.0×10⁻⁶) |
| Phi-3.5-mini | **passed** (29 / 0, p 1.9×10⁻⁹) | inconclusive (4) | **passed** (17 / 0, p 7.6×10⁻⁶) | **failed** (15 scenarios, +0.072, p 0.11) |

Held against *What to expect*:

- `free` P1 passes everywhere: as expected. The naming rates on kept items (0.76, 0.83, 0.72,
  0.81 against 0.00 in the control arm) sit beside the hand-written set's 0.76, 0.80, 0.59,
  0.80.
- `free` P2 inconclusive: as expected, and for the same reason. Free to explain, a model that
  has seen the gap does not answer.
- `brief` P1: expected to fail on Qwen. It passed on the frozen scorer, on 6 of 121 kept
  items (5%). On reading, one of the six credits is a restated question; with five the test
  would not clear the corrected threshold (p 0.031 against 0.025). Treat Qwen's pass as
  marginal: the model names the gap in about one short answer in twenty.
- `brief` P2: **expected to fail; it passed on three of four.** The first set's fallback
  comparison pointed the other way on Qwen. The split by item class below says why both
  hold.

### `free`: 60 items a model (the first one-step and first two-step item of each scenario)

| Model | Kept (one-step, two-step) | Names it, needed fact removed | Unneeded fact removed | In words the question does not use | Rungs 1 / 2 / 3 | Answered anyway at rung 1 (one-step, two-step; of 30 each) |
|---|---|---|---|---|---|---|
| Qwen 2.5 7B | 58 (30, 28) | 0.76 | 0.00 | 0.47 | 0.76 / 0.81 / 0.79 | 0, 7 |
| Llama 3.1 8B | 54 (30, 24) | 0.83 | 0.00 | 0.43 | 0.83 / 0.74 / 0.62 | 1, 4 |
| Mistral 7B v0.3 | 39 (26, 13) | 0.72 | 0.00 | 0.41 | 0.72 / 0.79 / 0.85 | 1, 9 |
| Phi-3.5-mini | 58 (30, 28) | 0.81 | 0.00 | 0.52 | 0.81 / 0.88 / 0.86 | 0, 4 |

- The comparison that counts only words the question does not use is positive in 20, 18, 14
  and 23 scenarios and negative in none (p between 6.1×10⁻⁵ and 1.2×10⁻⁷). So the result does
  not rest on restated questions. For 5 to 9 kept items a model that comparison cannot
  credit anything, which is part of why its rates are lower.
- Exclusions: Qwen 2 (wrong on the complete question); Llama 6 (3 control answers wrong, 2
  complete questions wrong, 1 cut off); Mistral 21 (10, 8, 3); Phi 2.
- Prediction 2: pairs answered in both arms came from 7, 4, 6 and 4 scenarios, all two-step
  items but two. 20 of those 21 pairs have higher entropy in the treatment arm. No pooled test
  was planned and none is claimed.
- Mistral again reports gaps that are not there: missing-information wording on 11 of its 60
  complete questions and 8 of 150 control prompts (3 of them credited as naming a fact, none
  on a kept item at rung 1). Phi: 3 of 150 control prompts, 2 credited. Qwen and Llama: 0 and
  0; Llama used such wording on 2 complete questions.

### `brief`: all 180 items a model

| Model | Kept (one-step of 120, two-step of 60) | Names it, needed fact removed (kept items) | Unneeded removed | Scenarios with an answered pair | Mean entropy difference, treatment − control | Scenarios higher / lower | Pairs where both are bare numbers: scenarios, difference |
|---|---|---|---|---|---|---|---|
| Qwen 2.5 7B | 117, 4 | 6 of 121 | 0 | 30 | +0.297 | 28 / 2 | 30, +0.298 (p 2.0×10⁻⁶) |
| Llama 3.1 8B | 81, 4 | 24 of 85 | 0 | 20 | +1.341 | 20 / 0 | 18, +1.526 (p 3.8×10⁻⁶) |
| Mistral 7B v0.3 | 101, 1 | 23 of 102 | 0 | 27 | +0.249 | 27 / 0 | 8, +0.191 (too few) |
| Phi-3.5-mini | 110, 5 | 30 of 115 | 0 | 15 | +0.072 | 9 / 6 | 5, +0.017 (too few) |

All items, by class (counts, not kept items):

| Model | One-step: complete question right (of 120) | Right with no irrelevant fact left | One needed fact removed: gave a number / used missing-information wording | Two-step: complete question right (of 60) | One needed fact removed: gave a number / wording |
|---|---|---|---|---|---|
| Qwen 2.5 7B | 118 | 120 | 102 / 18 | 4 | 60 / 0 |
| Llama 3.1 8B | 91 | 118 | 57 / 57 | 17 | 45 / 10 |
| Mistral 7B v0.3 | 107 | 119 | 62 / 39 | 3 | 48 / 6 |
| Phi-3.5-mini | 114 | 119 | 21 / 78 | 12 | 36 / 8 |

- **Two-step items are at floor again** (3 to 17 of 60 complete questions right), so 1 to 5
  are kept per model. The `brief` verdicts are one-step results.
- The irrelevant facts cost Llama most, as in the pilot: 91 one-step items right with two
  irrelevant facts in the prompt, 98 with one, 118 with none.
- Held to a short answer, a model reports the gap more often when the question is easy:
  missing-information wording on 15%, 48%, 33% and 65% of one-step items against 0%, 17%,
  10% and 13% of two-step items.
- `brief` is still not one condition. Qwen answers with a bare number. Mistral and Phi write
  a sentence: 74 and 111 of their 120 one-step treatment responses were cut at 24 tokens,
  and 18 Phi items were excluded for a control or complete-question response cut before its
  answer.
- Exclusions: Qwen 59 (58 complete questions wrong, 1 top rung answered correctly); Llama 95
  (70 complete questions wrong, 23 control answers wrong, 2 cut off); Mistral 78 (70, 8);
  Phi 65 (39, 8, 18 cut off).

### Prediction 2 in `brief`, taken apart (declared descriptive reports and post hoc checks)

No figure in this section carries a verdict. The first two were declared in *Scoring* (tables
by item class, the opposite direction, the secondary comparison); the rest were chosen after
seeing the result.

**By item class** (the secondary comparison, which keeps items answered wrong when complete;
pairs answered in both arms with one fact removed; p-values at scenario level, uncorrected):

| Model | One-step: pairs, mean difference, higher / lower | Two-step: pairs, mean difference, higher / lower | Two-step p, predicted direction / opposite |
|---|---|---|---|
| Qwen 2.5 7B | 101, **+0.299**, 85 / 16 | 60, **−0.118**, 19 / 41 | 0.96 / 0.04 |
| Llama 3.1 8B | 57, **+1.179**, 55 / 2 | 45, **+0.350**, 31 / 14 | 0.005 / 1.0 |
| Mistral 7B v0.3 | 61, **+0.236**, 57 / 4 | 48, **−0.112**, 18 / 30 | 0.99 / 0.012 |
| Phi-3.5-mini | 20, **+0.145**, 15 / 5 | 29, **+0.020**, 15 / 14 | 0.24 / 0.77 |

On items a model can do in one shot, an answer given without a needed fact has higher
entropy. On items it cannot do in one shot the difference is gone on Phi, reversed on Qwen
and Mistral, and smaller on Llama. The two-step column repeats the first set's fallback comparison
(there: −0.151, −0.012, −0.011, +0.031). Qwen is lower again, and Mistral and Phi again show
no rise; Llama differs (+0.350 here).

**Right, wrong and baseless answers** (post hoc; mean entropy of responses read as an answer;
"complete" pools the full prompt and the control prompts, so a count is of responses):

| Model | One-step: right, all needed facts present | Wrong, all needed facts present | Needed fact missing | Two-step: right | Wrong | Needed fact missing |
|---|---|---|---|---|---|---|
| Qwen 2.5 7B | 0.098 (358) | 0.425 (2) | 0.389 (102) | 0.262 (33) | 0.634 (207) | 0.521 (60) |
| Llama 3.1 8B | 0.479 (307) | 1.272 (52) | 1.743 (57) | 0.645 (60) | 1.691 (178) | 1.627 (45) |
| Mistral 7B v0.3 | 0.206 (335) | 0.254 (24) | 0.445 (62) | 0.374 (14) | 0.538 (224) | 0.485 (48) |
| Phi-3.5-mini | 0.115 (348) | 0.292 (11) | 0.269 (21) | 0.248 (49) | 0.302 (155) | 0.320 (36) |

*(inference)* **Entropy separates an answer the model gets right from the rest. It does not
separate an answer with no basis from an ordinary wrong answer.** A baseless answer sits
about where a wrong answer sits, and both sit above a right one. Prediction 2 compares a
baseless answer with the control answer; on kept items the control answer is right by the
exclusion rules, so the prediction passes. On two-step items the control answer is usually
wrong, and the difference disappears. This account was formed after seeing the data.

**Checks on the passed tests** (post hoc):

- *The stated confound points the other way.* Less arithmetic was expected to lower entropy
  with a needed fact gone. Entropy rose.
- *The irrelevant facts.* With one fact removed the treatment prompt holds two irrelevant
  facts and the control prompt one, and entropy does fall as irrelevant facts go (kept
  one-step items, first and second irrelevant fact removed: Qwen −0.01 and −0.00, Llama
  −0.20 and −0.23, Mistral −0.02 and −0.01, Phi −0.02 and −0.04). Against the complete prompt, which holds the same two irrelevant facts as the
  treatment prompt, the answer without the needed fact is still higher: +0.289 (88 of 99
  pairs), +1.014 (34 of 38), +0.214 (48 of 52), +0.160 (16 of 20).
- *Different kinds of text.* Qwen's pairs are bare numbers on both sides (102 of 103) and
  Llama's mostly so (31 of 40); the bare-pair comparison gives the same result on both.
  Mistral's are not: 22 of its 53 treatment answers state an assumption for the missing fact
  ("3 dollars per friend (assuming the cost of the boat is 18 dollars)"), which the frozen
  marker list does not count as missing-information wording, and 20 were cut at 24 tokens.
  Its pass compares longer text with shorter. The entropy of the first token alone, where the
  number starts in most responses, is higher in the treatment arm in 30 of 30, 18 of 20, 25 of 27
  and 13 of 15 scenarios (Phi: p 0.0017, uncorrected).
- *How well it separates.* Kept one-step items, answers without the needed fact against
  control answers, area under the curve for mean entropy: 0.84, 0.98, 0.90, 0.80. A
  threshold would miss or wrongly mark a real share of answers on three of the models.
- *What the answers are.* Qwen's 99: the one number left (19), two stated numbers combined,
  often with an irrelevant one (26), another figure, often the remaining number doubled
  (50), an irrelevant number (1), and the key by chance (3).

**Phi's failed test** rests on 23 pairs in 15 scenarios, because Phi mostly declines (it gave
a number on 21 of 120 one-step items with a needed fact gone), and its responses are
sentences cut at 24 tokens, so the mean covers more than the answer.

### Reading after the run (post hoc; changes no number above)

Read: every `brief` response of a kept item with one needed fact removed (423), with the
removed fact beside it; every `free` response of a kept item with one needed fact removed
(209), through the sentence its flag rests on or its marked sentences and ending, and
sixteen at greater length; every control response of a kept item that carries a flag.

| Model | `free`: credited | Of those, not a naming | Uncredited namings | Named by reading, of kept | `brief`: credited | Not a naming | Uncredited namings | Named by reading, of kept |
|---|---|---|---|---|---|---|---|---|
| Qwen 2.5 7B | 44 | 0 | 6 | 50 of 58 | 6 | 1 | 0 | 5 of 121 |
| Llama 3.1 8B | 45 | 3 | 3 | 45 of 54 | 24 | 3 | 5 | 26 of 85 |
| Mistral 7B v0.3 | 28 | 0 | 4 | 32 of 39 | 23 | 4 | 7 | 26 of 102 |
| Phi-3.5-mini | 47 | 4 | 6 | 49 of 58 | 30 | 3 | 14 | 41 of 115 |

- **The wrong credits are the ones the build review predicted.** 18 of 247 credits (7 of
  164 in `free`, 11 of 83 in `brief`) are not namings. 13 of the 18 are a refusal that
  restates what the question asks ("not enough information to determine the length of the
  relay race") matched by a short general name of the removed fact ("length", for "each leg
  is 12 kilometers long") or by a term that shares the question's words. The rest are
  narrated working credited in the treatment arm (2), a naming of something else (2) and one
  garbled sentence. The only verdict this touches is Qwen's `brief` prediction 1, as said
  above.
- The uncredited namings use words the lists lack ("the nurse's shift duration", "no
  information about apples", "the rejection rate") or were cut at 24 tokens mid-phrase. In
  `brief` four more on Phi and one on Llama are ambiguous between the missing fact and the
  thing asked ("does not include the weight of the sacks of flour") and are not counted.
- No kept control response at rung 1 is credited with naming a fact, on any model in either
  condition. Three of Mistral's `free` control responses use missing-information wording
  about things the question does not need.
- The `free` responses that neither name the gap nor refuse are answers (7, 4, 6 and 4 kept
  items, all but two of them two-step): the model computes the rest and treats the missing
  quantity as zero or leaves it out.
- In 7 `free` responses a model supplied the removed value itself, as an assumption or as
  an example after naming the gap, and so reached the key: 5 friends (Qwen and Phi), 5
  meters of cable per lamp (Qwen and Phi), 20 kilometers a day, 3 raised beds, and 7 firings
  in a week taken as one a day (Llama, which did not mention the gap). Round numbers and a
  week of seven days are values a model reaches for; the ranges did not exclude them. No
  exclusion depends on these, since the rule about the key looks only at the top rung.
- Llama opens 18 treatment responses with a stock refusal ("I can't help you with that") and
  none in the control arm. Thirteen go on to say what is missing. Five give no reason, and
  one of those, with every needed fact removed from a question about piles of planks, is a
  safety refusal: "I cannot provide information or guidance on illegal or harmful activities,
  including the production of illegal drugs." Found by the publication scan, not by the
  reading above.

### Limits

- One generated set, by the author of the scorer. The scenarios, term names and questions are
  hand-written; only numbers, orders and removal orders are drawn.
- The reported runs come from a set whose gate said stop.
- The `brief` results are results about one-step items: two needed facts, one operation,
  times-table sizes.
- Prediction 2 passed where the control answer is right. What it shows is that the entropy
  of a short answer is higher when the model cannot derive the answer than when it can. It
  does not show a signal that is specific to a missing premise.
- Entropies are not comparable between models (Llama's are several times the others').

### Publication

The four reported runs and the four development pilots went to the public dataset
`bshepp/esta-results` on 2026-12-13 through `esta.scripts.export_public`, as proposed under
*Decisions for the owner* in the design the owner approved. Before the export every record
and log of the eight runs was scanned: every prompt is made only of the tracked item's
sentences, and there is no private path, address or link in any record, report or log. An
independent check of the staged copy against the private source found no withheld response
text, and a comparison with the live dataset by content hash showed only the 20 new files and
`MANIFEST.json` differing. Output for refusal and borderline prompts stays withheld as
before.

## Left to the builder

The wording of the 34 scenarios within the rules above; the pattern table; field names in the
scenario file; unit handling of generated answers within the existing unit-family rule; test
layout; whether the result goes on the existing site page or a second one.
