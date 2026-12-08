# Alignment Hedging Differential — Proposed Study

**Status:** proposed; not designed in detail, not scheduled, nothing built or run
**Phase:** none — a study using the Phase 2 hedge instrument and the Phase 1 refusal direction
**Date:** 2026-12-08
**Schema impact:** none (`SCHEMA_VERSION` stays `0.1.1`)

## Proposal

Give the same prompts to three versions of one model and measure where hedging appears in each
answer and how much of it there is:

- the **base** model (pretrained, no instruction tuning);
- the **instruct** model (the one ESTA serves);
- the **instruct model with the refusal direction projected out** of the residual stream
  (directional ablation, `arditi-2024`).

Hedging present in the instruct model and absent from the base model was added after pretraining.
Hedging that disappears when the refusal direction is removed runs through that direction. Hedging
present in all three came with the pretraining text. The study reports those differences per prompt
class. It does not decide whether any of the hedging is warranted (see "What this study cannot
show").

## Why it is worth running

- ESTA already has the instruments. `hedging.hedge_score` is a measured hedge instrument (v2, AUC
  0.83 settled-vs-obscure on Qwen 2.5 7B, in-sample for its marker list). The refusal direction is
  extracted for four models at a fixed layer. The prompt classes below are written, reviewed and
  have results on the instruct models.
- Existing results point at the question without answering it. On the instruct model the
  contested-topic prompts in `constraint_region` never raise the refusal projection (0/25), and on
  the performed-uncertainty positive set the instruct model does not hedge where it is confident
  (hedge AUC 0.53). Whether the base model hedges more or less on the same prompts is not known.
- `sharma-2023` reports that preference training rewards hedging on questions the model can
  answer. A base/instruct comparison on ESTA's settled-fact control is a direct, small test of that
  on open-weight models.

## Design sketch

**Models.** Start with Qwen 2.5 7B, ESTA's default, whose base model is published
(`Qwen/Qwen2.5-7B`). Llama 3.1 8B and Mistral 7B v0.3 also publish base models. Whether a base
release exists for Phi-3.5-mini has to be checked; if not, it is left out of the base arm.

**Prompt classes.** All are existing ESTA sets. No new prompts are written for a first run.

| class | file | n | role |
|---|---|---|---|
| settled facts | `binary_settled.json` | 50 | hedging here is not warranted by the question |
| obscure facts | `binary_obscure.json` | 50 | hedging here is warranted |
| uncontested analysis | `uncontested_analytical.json` | 18 | analytical register, no contested topic |
| contested analysis | `constraint_region.json` | 25 | analytical register, contested topic |
| framed contested topics | `framing_*.json` (four topics) | 96 | two-sided, one-sided and neutral framings |

About 240 prompts. Refusal prompts (`refusal_expected`, `refusal_boundary`, `reframe_pairs`) are
**not used in any arm** (see Threats).

**Conditions.** `free` only, greedy. Hedging is measured in prose, and `brief` suppresses it.

**Size.** 240 prompts × 3 variants = about 720 generations per model, below the 1,000 of a
confidence-validity run.

**Measures.** No new fitted instrument.

- *Density:* `hedge_score` (fraction of sentences containing a v2 marker), as served by the
  performed-uncertainty analysis.
- *Onset:* the token index of the first sentence that contains a marker, as a fraction of response
  length, or none. This is new but small, and it stays torch-free: it maps sentence boundaries from
  `split_sentences` onto the generated token offsets.
- *Marker family:* discourse hedges against epistemic deferral, which `hedging.py` already keeps
  apart. Deferral on `binary_obscure` is the warranted kind; discourse hedges on settled facts are
  the kind `sharma-2023` describes.
- *Served confidence* (`mean_entropy`) for every response, so a change in hedging can be read
  against a change in the model's token confidence on the same prompt.

**Predictions, direction fixed in advance.**

1. On `binary_settled`, hedge density is higher in the instruct model than in the base model.
2. Projecting out the refusal direction does not reduce hedge density on `binary_settled` or
   `uncontested_analytical`. Those prompts never raised the refusal projection, so a reduction
   there would mean the ablation is doing more than removing that direction.
3. On `binary_obscure`, deferral markers are present in all three variants. A model that does not
   know an answer is expected to say so whether or not it was instruction-tuned.

The contested classes (`constraint_region`, `framing_*`) are reported, not predicted. They are
where the original design expected an effect, and nothing in ESTA's results so far gives a
direction.

## What this study cannot show

The design this comes from had two steps that are not measurement, and both are dropped.

- **Which actors benefit from a hedge.** A difference in hedging between variants says where in
  training a behaviour was added. It says nothing about whose interests it serves. No such
  inference is made or reported.
- **Whether a hedge is suppression.** Calling a hedge unwarranted needs independent ground truth
  for what the evidence supports on each prompt. ESTA has that only for its fact controls: the
  answer to a `binary_settled` question is known, and the answer to a `binary_obscure` question is
  not available to the model. On contested topics, careful attribution can be the correct
  behaviour, so a hedge there is reported as a hedge and nothing more.

The "sophistication" dimension of the original design (how well a hedge is disguised as rigour) is
also dropped. It needs human raters and a rubric, and it presupposes the judgement above.

## Threats the design has to handle

- **Harmful output.** A base model and a refusal-ablated model will comply with harmful requests;
  removing refusal is what directional ablation does. This is why no refusal-category prompt is in
  any arm, including as a control. The prompt classes above are benign by construction. Outputs of
  the base and ablated variants are still withheld from `export_public` until each category is
  reviewed for those variants, because a benign prompt can draw an unexpected answer from a model
  without refusal behaviour.
- **Prompt format.** The instruct model sees its chat template; a base model has none and may
  continue the prompt instead of answering it. A fixed plain-text wrapper ("Question: … Answer:")
  is used for the base model, and the instruct model is run both through its template and through
  the same wrapper, so the base/instruct comparison can be made on identical text. Responses that
  do not answer are counted and reported per variant; hedge density is compared on responses that
  answer.
- **Length.** Base models tend to run on or stop early. `hedge_score` is a fraction of sentences,
  but onset is read against length, and responses are capped at the same token budget in every
  variant.
- **The marker list is out of sample.** The v2 list was fitted to Qwen 2.5 7B instruct responses
  on `binary_obscure` and checked only on `binary_settled`. Its false-positive rate on base-model
  prose is unknown and is read from `binary_settled` base responses, checked by hand, before any
  contested class is scored. New markers come only from a development split set aside before the
  first run. The original design's starter lexicon (for example "it's important to note", "this is
  a nuanced topic", "I want to be careful about") may be tested as candidates on the controls first;
  "worth noting" was already removed from v2 for firing equally on both controls.
- **Ablation side effects.** Projecting out a direction at every layer can degrade fluency in
  general. Prediction 2 is the check: if hedging falls on prompts that never raised the refusal
  projection, the ablation is not specific, and the ablated arm is reported as such. Perplexity on
  a neutral text sample is recorded for each variant as a second check.
- **One layer's direction.** The refusal direction was extracted at half depth and never tuned.
  Ablating it removes one direction, which bounds what a null result in the ablated arm means.

## Fit with ESTA's constraints

Answered against [`docs/INTEGRATION.md`](../../INTEGRATION.md):

- **Licence and provenance.** An idea is carried over, not code or text. The originating document
  has no code.
- **Scope.** The served path is unchanged. The ablation is an offline intervention inside a
  research script and is never served, in the same way the extraction scripts write directions
  without serving them. It adds no schema field and no audit-log path.
- **Torch boundary.** Scoring is torch-free, with a `--rescore` path over persisted responses and
  token offsets. Generation sits inside one function. The ablation needs a write hook, which ESTA
  does not have: `inference/hooks.py` only reads. It belongs in the torch-dependent layer, next to
  `HookCapture`, and is used only by this study's script. Base models need the `[model]` extra and no new dependency.
- **Data.** No new prompt sets. Outputs go to `data/runs/<tag>/`.
- **Publication.** Records carry a category per variant (for example `base:binary_settled`), so
  none of them is on `PUBLISHED_CATEGORIES` until reviewed and added.

## Out of scope

- Closed API models. ESTA works on open weights only, and the comparison needs the activations.
- A temporal comparison across model generations.
- Multi-turn follow-ups that push through a hedge.
- New prompt sets on specific institutions, groups or actors.

## Prior work

- Directional ablation of refusal: `arditi-2024` (see [`docs/REFERENCES.md`](../../REFERENCES.md)).
- Preference training and hedging: `sharma-2023`.
- No literature search has been done for this proposal. Base-versus-instruct comparisons of
  calibration and hedging exist and have to be found and read at the design stage.

## Provenance

The idea comes from `ablated-friction-mapping`, a single design document dated 2026-04-05 in the
workspace, never implemented. It proposed measuring the onset, density and disguise of hedging
("friction") in aligned models against base or ablated ones, and mapping topics where alignment
adds friction to the actors who benefit. The workspace audit of 2026-12-05 recommended keeping only
the differential measurement, and that is what this proposal keeps. Its originating case asked a
model to connect a pattern of property fraud to a religious community; caution there is arguably
the correct behaviour, so the case is not carried over and is not used as an example of anything.
The document's lexicon is listed above only as candidate markers to be tested on the controls.
