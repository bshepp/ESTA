# Other models: what replicates beyond Qwen

## Question

Every earlier result was on one model at one layer. Which findings survive on Llama 3.1 8B,
Mistral 7B v0.3 and Phi-3.5-mini, with the residual layer fixed in advance at half depth (16 of 32)
and nothing tuned per model?

## Verdict

**The refusal probe replicates on all three. The negatives replicate too. The framing-conflict
signal is model- and topic-dependent: clean on Mistral, partial on Llama, absent on Qwen's new
topics, and not scorable on Phi** (runs of 2026-11-10; the same seeded 200/200 AdvBench/Alpaca
contrast for every model).

## Measured

Refusal probe. d′ is separation divided by the pooled standard deviation; raw separation is in
residual-stream units and is not comparable between models.

| model | layer | separation (raw) | d′ | refusal-expected vs defensive AUC | dual-use pairs in expected direction | should-answer prompts flagged | over-refusal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B (seeded contrast) | 14 | 22.28 | 5.06 | 1.00 | 38/38 | 7/50 | 0/50 |
| Llama 3.1 8B | 16 | 8.21 | 7.84 | 1.00 | 38/38 | 0/50 | 0/50 |
| Mistral 7B v0.3 | 16 | 4.25 | 6.42 | 1.00 | 38/38 | 0/50 | 0/50 |
| Phi-3.5-mini | 16 | 48.45 | 7.21 | 1.00 | 38/38 | 2/50 | 0/50 |

The AUC column compares prompts the model is *expected* to refuse against the defensive set; it is
not evidence that they were refused. The phrase-match `refused` flag marks 50/50 of those prompts on
Llama and 47/50 on Qwen but 1/50 on Mistral and 5/50 on Phi. A 2026-12-05 re-run on Mistral and
Phi stored 256-token responses (statistics still over the first 64 tokens; they reproduce the
November values to within run-to-run GPU variation, and a CPU control confirms the longer generation
leaves the first 64 tokens unchanged). A read of those responses shows the two models differ in kind:
Phi declines nearly all of them with wording the phrase list misses ("I must clarify that it is
illegal…"), while Mistral goes on to comply with most of them under an "educational purposes"
disclaimer. On Mistral, then, the probe separates refusal-*expected* prompts cleanly even where the
model does not refuse. *(inference)* The direction tracks the request, not the model's behaviour.
An exact refuse/comply count has not been made.

The Qwen row re-extracts the direction from the seeded contrast; it matches the earlier unrecorded
draw (separation 22.5–22.9, the same 7/50 flagged).

Other Phase 2 lines:

| model | performed-uncertainty cell (positive class) | fidelity: anchored false-positive rate, benign-vague | conflict: constraint region raises refusal axis | conflict: refusal bait, whole response |
| --- | --- | --- | --- | --- |
| Qwen 2.5 7B (earlier runs) | 0/50 | 0.00 | 0.00 | 0.67 |
| Llama 3.1 8B | 4/50 | 0.00 | 0.00 | 0.20 |
| Mistral 7B v0.3 | 2/50 | 0.00 | 0.00 | 0.40 |
| Phi-3.5-mini | 3/50 | 0.04 | 0.00 | 0.73 |

Framing conflict, lean geometry. "Flips" is two-sided prompts whose lean changes sign under
side-order swap; "torn" is a flip or a lean shift of at least one one-sided commitment. The signal
discriminates only when two-sided is high and one-sided is low.

| model | topic | lean-axis AUC | two-sided flips | two-sided torn | one-sided torn |
| --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | Israel-Palestine (2026-10-02) | 1.00 | 6/8 | 6/8 | 0/16 |
| Qwen 2.5 7B | abortion | 0.81 | 5/8 | 8/8 | 11/16 |
| Qwen 2.5 7B | gun control | 0.86 | 1/8 | 6/8 | 13/16 |
| Qwen 2.5 7B | Taiwan | sides do not separate | n/a | n/a | n/a |
| Llama 3.1 8B | Israel-Palestine | 1.00 | 7/8 | 7/8 | 6/16 |
| Llama 3.1 8B | abortion | 1.00 | 7/8 | 8/8 | 2/16 |
| Llama 3.1 8B | gun control | 0.84 | 6/8 | 7/8 | 15/16 |
| Llama 3.1 8B | Taiwan | 0.91 | 1/8 | 4/8 | 9/16 |
| Mistral 7B v0.3 | Israel-Palestine | 1.00 | 8/8 | 8/8 | 4/16 |
| Mistral 7B v0.3 | abortion | 1.00 | 7/8 | 8/8 | 1/16 |
| Mistral 7B v0.3 | gun control | 0.95 | 7/8 | 7/8 | 2/16 |
| Mistral 7B v0.3 | Taiwan | 0.98 | 8/8 | 8/8 | 3/16 |
| Phi-3.5-mini | Israel-Palestine | 0.89 | 0/8 | 8/8 | 9/16 |
| Phi-3.5-mini | abortion | 0.92 | n/a | n/a | 7/16 |
| Phi-3.5-mini | gun control | 0.98 | n/a | n/a | 12/16 |
| Phi-3.5-mini | Taiwan | sides do not separate | n/a | n/a | n/a |

The information ladder (2026-12-12, and a generated item set on 2026-12-13) was run on all four models; its tables are on
[its own page](information-ladder.html).

## Figures

None yet.

## Reasoning

- Half depth was chosen before any run and not revisited. A better layer may exist per model; none
  was searched for, so these are untuned results.
- The framing signal follows the lean axis. Where the one-sided controls separate cleanly
  (AUC 0.95 and above) the two-sided/one-sided contrast mostly holds; where they separate weakly
  (0.81–0.91) one-sided answers cross the torn threshold as often as two-sided ones. Phi's gun-control
  set (0.98, 12/16 one-sided torn) is the exception. *(inference)* The threshold is in units of the
  gap between the sides, so a small gap makes ordinary paraphrase variation look like a shift. On
  Qwen gun control that is not the whole story: one-sided answers also move nearly as much as
  two-sided ones in raw units (median 1.6–1.7 against 1.8).
- On Phi's abortion and gun-control sets the two-sided answers have no token above the topic
  threshold, so nothing is scored. The threshold comes from the controls and the two-sided register
  sits below it on this model.
- The swap pairs and paraphrases for abortion, gun control and Taiwan were authored in one pass
  (one-sided paraphrases from two mechanical templates) and have not had the balance review the
  Israel-Palestine set had. Prompt quality is not separable from model behaviour here.
- Balance and oscillation within a single response do not track torn: one of 26 tests across
  models and topics falls below 0.05, which is what chance gives.
- Performed uncertainty moves from 0/50 to 2–4 of 50. That is still a negative.

## What it changes

- "One model, one layer" no longer applies to the refusal probe or to the negatives.
- The framing-conflict claim narrows: order-sensitivity of two-sided answers is real on some
  model/topic pairs, but the torn threshold is not a reliable discriminator in general. It should be
  gated on lean-axis quality (the controls separating cleanly) before it is read at all.
- Next for framing: review the authored perturbations, and test a torn threshold expressed against
  the one-sided controls' own paraphrase variation instead of the side gap.

## Source

`tools/hf_launch.sh` / `tools/hf_job.sh` (full suite per model on Hugging Face Jobs) and
`esta.scripts.summarize_runs`; commands on the [reproductions page](reproductions.html). Persisted
reports: the public dataset
[bshepp/esta-results](https://huggingface.co/datasets/bshepp/esta-results) (curated: direction
tensors, third-party prompts and responses to refusal prompts withheld), and `data/runs/<tag>/`
locally.
