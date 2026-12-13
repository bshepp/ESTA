# Information-Removal Ladder, Generated Set — Design

**Status:** approved by the owner on 2026-12-13 and built the same day
([plan](../plans/2026-12-13-information-ladder-generated-set.md)). The development pilot ran on
four models the same day and **the gate failed** (two of four models, three needed). The pilot
went to the owner, who decided on 2026-12-13 to run the report set as built. That is a
departure from the gate and is to be stated wherever the results are reported. The report
scenarios, the item file and the scorer are frozen at the commit that records this decision;
see *Dev pilot record* below.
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

## Left to the builder

The wording of the 34 scenarios within the rules above; the pattern table; field names in the
scenario file; unit handling of generated answers within the existing unit-family rule; test
layout; whether the result goes on the existing site page or a second one.
