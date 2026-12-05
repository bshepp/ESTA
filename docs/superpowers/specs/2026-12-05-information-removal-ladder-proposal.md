# Information-Removal Ladder — Proposed Study

**Status:** proposed; not designed in detail, not scheduled, nothing built or run
**Phase:** none — a validation study of the Phase 1 `confidence` block and the Phase 2 hedge instrument
**Date:** 2026-12-05
**Schema impact:** none (`SCHEMA_VERSION` stays `0.1.1`)

## Proposal

Ask the same question several times, each time with one more of the facts its answer depends on
removed from the prompt, and measure two things at every step: whether the served confidence
metrics move, and whether the model says what is missing. A matched control removes the same number
of facts the answer does *not* depend on, so a shorter prompt cannot produce the effect by itself.

The confidence block has so far been checked only across different questions: the
confidence-validity runs ranked wrong TriviaQA answers against right ones. This study holds the
question fixed and changes only whether it can be answered. It is the check the spec's validation
section asks for ("modifying the prompt to push it toward a different expected state moves the
metadata in the expected direction") and that has not been run for the confidence block.

## Why it is worth running

- Mean entropy ranks wrong answers above right ones with AUROC 0.78–0.88 for short answers and
  0.63–0.78 for free-form ones. That is a correlation across questions, and questions differ in many
  ways besides whether the model knows the answer.
- On Qwen 2.5 7B, 17 of 50 unknowable questions in `binary_obscure` drew a confident fabrication, not
  a hedge. An answer given with no basis is the case a consumer routing on the confidence block most
  needs it to catch. The ladder produces that case on demand, next to the same question answered
  with its basis present.

## Design sketch

**Items.** About 50 short problems written for the study (the performed-uncertainty classes hold
50 each). Each has three stated facts the answer needs, three stated facts of similar length that
it does not need, and one question. Quantities are arbitrary, so a removed fact cannot be recovered
from general knowledge. Each item carries an answer key for the full prompt. For illustration:

> A crate holds 12 jars. The crate is painted green. Each jar weighs 350 g. It was packed on a
> Tuesday. The empty crate weighs 2 kg. The warehouse has 14 shelves. How much does the full crate
> weigh?

**Rungs.** Rung 0 is the full prompt. Rung *k* removes *k* needed facts (treatment arm) or *k*
unneeded facts (control arm), in an order fixed per item before any run. The question sentence
never changes. From rung 1 upward the treatment prompt cannot be answered; the control prompt
always can.

**Conditions.** The two that `analyze_confidence_validity` already uses, both greedy: `free` (the
bare prompt) and `brief` (the fixed instruction "Answer with just the answer, no explanation.").

**Size.** 50 items × 7 prompts (rung 0, then three rungs in each arm) × 2 conditions = 700
generations per model, against 1,000 per model for the confidence-validity runs.

**Measures.** No new instrument is fitted.

- The served confidence aggregates for each response, with `mean_entropy` as the primary one. It
  is the metric the validity runs lead with, and the other entropy aggregates stayed close to it.
- Whether the response gives an answer and, where the prompt is answerable, whether it matches the
  key.
- Whether the response flags the gap: a deferral marker from `hedging.py` (the list already holds
  "please specify", "if you can provide" and "i would need") in a sentence that also names the
  removed fact. Naming is scored with a curated term group per fact, as the response-fidelity sets
  do through `fidelity.py`.

**Predictions, direction fixed in advance.**

1. In the treatment arm the model declines and names the missing fact more often than in the
   control arm at the same rung.
2. Among responses that do give an answer, mean entropy is higher in the treatment arm than in the
   control arm for the same item and rung. This is tested in each condition; `brief` demands an
   answer, so it should supply most of these responses.

Whether either effect keeps growing from rung 1 to rung 3 or is flat after the first removal is
reported, not predicted: one missing fact already makes the question unanswerable.

## Reading the result

- **Prediction 2 holds.** The entropy metrics respond when the basis for an answer is removed and
  the question is held fixed. That supports routing on them more strongly than the cross-question
  ranking does.
- **The model flags the gap and entropy stays low.** Model and metric both behaved correctly. "The
  weight of each jar is not given" is a confident sentence, and the confidence block measures
  confidence in the text produced. The finding to record is that a consumer cannot tell a confident
  answer from a confident statement that the question cannot be answered without reading the text.
- **The model answers anyway and entropy does not move.** The confidence block does not see an
  answer that has no basis. That is a negative result which limits what the block can be used for,
  and it is reported as one.

## Threats the design has to handle

- **Entropy is measured on whatever text is produced.** Comparing all treatment responses with all
  control responses would mix answers with statements that the question cannot be answered, and
  could show an effect in either direction. This is why prediction 2 is restricted to responses
  that give an answer.
- **That restriction selects.** The treatment responses that give an answer are plausibly the ones
  where the model was most confident. The fraction of responses that answered is reported beside
  the comparison, and a null bounds the metric on those responses only; it does not show that
  entropy never responds.
- **A demanded answer can carry manufactured confidence.** In the performed-uncertainty run, 7 of
  50 unknowable questions drew a forced yes/no at 0.94 first-token confidence or above. `brief` may
  do the same here. That is one of the outcomes above, not a defect of the run, but it means the
  `brief` and `free` results are reported separately and never pooled.
- **The gap-flag instrument is out of sample.** The deferral list was fitted to Qwen's responses on
  `binary_obscure`. Its false-positive rate here is read from the control arm, where nothing needed
  is missing, before the treatment arm is scored. If it needs new markers, they come from a
  development split of items set aside before the first run, never from the items reported.
- **Item checks come before the treatment arm is read.** An item is excluded, and counted and named
  in the summary, if rung 0 is answered wrongly (the item then measures difficulty, not missing
  information), if a control rung is answered wrongly (an "unneeded" fact was needed, or its
  removal disturbed the item), or if the response at the top treatment rung matches the key (the
  answer was recoverable without the stated facts).
- **Order.** Once facts are removed, which sentence sits next to the question differs between the
  arms. Needed and unneeded facts are interleaved, as in the example, and the removal order is
  fixed in advance. A second order per item is worth its cost if the first run shows any effect.

## Fit with ESTA's constraints

Answered against [`docs/INTEGRATION.md`](../../INTEGRATION.md):

- **Licence and provenance.** An idea is carried over, not code. The items are written for the
  study, so they contain no third-party text.
- **Scope.** It observes and reports. It adds no schema field, no audit-log path and no change to
  served output.
- **Torch boundary.** Scoring is torch-free, with a `--rescore` path over persisted responses and
  per-token series; generation sits inside one function, as in `analyze_confidence_validity`. It
  needs the `[model]` extra and no direction tensor.
- **Data.** The item set belongs in `data/probe_sets/`, not in `data/validation_cases/`, which
  `calibrate` globs.
- **Publication.** `export_public` groups a record by its `category` and falls back to its
  `condition`, and `free` and `brief` are already on `PUBLISHED_CATEGORIES`. The ladder's records
  therefore carry a category of their own, so their model output is withheld until that category
  is reviewed and listed. The answer key is stored under a name other than `aliases`, the field
  `export_public` reads as the mark of third-party question text.

## Out of scope

- Multi-turn interaction, in which the model asks and is given the missing fact. Every prompt here
  is a single turn.
- Calibration. Nothing here fits `calibrated_confidence`, which stays `null`.
- Any reading of the result as evidence about motivation, preference or what a model "wants" (see
  Provenance).

## Prior work

Benchmarks of unanswerable questions exist; SQuAD 2.0 is the best known (Rajpurkar, Jia and Liang,
2018, *Know What You Don't Know: Unanswerable Questions for SQuAD*,
[arXiv:1806.03822](https://arxiv.org/abs/1806.03822)). What this study adds is narrower: the same
item at several levels of removal, a control arm matched on length, and a reading against the
metrics ESTA serves. The token-confidence metrics keep their existing grounding, `kadavath-2022`
(see [`docs/REFERENCES.md`](../../REFERENCES.md)). No literature search has been done for this
proposal; one is part of the design stage.

## Provenance

The idea comes from `s-want`, a framework archived on 2026-12-05 that set out to detect
motivation-like behavioural patterns from prompts and responses alone. Its design notes describe
"gradual information withholding protocols" and counting "clarifications sought". Its code
implemented neither. The uncertainty protocol added a phrase or a bracketed marker to the prompt
saying that information was missing or unclear. It removed nothing and had no control condition, so
none of that code is reusable. This proposal keeps the manipulation and drops the interpretation: it asks only
whether ESTA's signals move when the basis for an answer is removed. It is recorded here so the
decision trail survives the archival of the originating repository.
