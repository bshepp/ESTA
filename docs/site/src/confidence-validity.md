# Confidence validity: do the served metrics track being right?

## Question

The served `confidence` block reports entropy and margin aggregates over the generated tokens. They
had never been checked against anything. Do they rank wrong answers above right ones on questions
with a known answer?

## Verdict

**Yes, on all four models, and more strongly for short answers than free-form ones** (runs of
2026-11-10, 500 seeded TriviaQA questions per condition). Mean entropy ranks an incorrect answer
above a correct one with AUROC 0.78–0.88 when the model is asked for just the answer, and 0.63–0.78
when it answers freely. `low_margin_fraction` is the weakest served metric on every model but Phi
(0.57–0.66 across all four). This
validates the metrics as a *ranking* signal only: `calibrated_confidence` stays `null`, because no
mapping from a metric value to a probability of being right has been fitted or tested.

## Measured

AUROC for ranking incorrect above correct, each metric in its expected direction (0.5 = chance).
`brief` adds "Answer with just the answer, no explanation." and caps at 24 tokens; `free` caps at 64.

| model | condition | accuracy | mean entropy | p90 entropy | max entropy | mean margin | low-margin fraction | spike count | length alone | accuracy, most-confident 25% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | brief | 0.54 | **0.88** | 0.88 | 0.87 | 0.80 | 0.64 | 0.74 | 0.60 | 0.94 |
| Qwen 2.5 7B | free | 0.65 | 0.73 | 0.72 | 0.76 | 0.66 | 0.66 | 0.73 | 0.61 | 0.86 |
| Llama 3.1 8B | brief | 0.71 | **0.85** | 0.85 | 0.84 | 0.77 | 0.66 | 0.76 | 0.55 | 0.96 |
| Llama 3.1 8B | free | 0.72 | 0.78 | 0.77 | 0.77 | 0.76 | 0.63 | 0.75 | 0.59 | 0.96 |
| Mistral 7B v0.3 | brief | 0.69 | **0.78** | 0.79 | 0.79 | 0.70 | 0.60 | 0.65 | 0.61 | 0.94 |
| Mistral 7B v0.3 | free | 0.75 | 0.63 | 0.62 | 0.61 | 0.59 | 0.57 | 0.60 | 0.54 | 0.82 |
| Phi-3.5-mini | brief | 0.52 | **0.78** | 0.76 | 0.75 | 0.71 | 0.65 | 0.64 | 0.56 | 0.83 |
| Phi-3.5-mini | free | 0.61 | 0.69 | 0.69 | 0.71 | 0.62 | 0.65 | 0.69 | 0.50 | 0.85 |

Two unserved comparisons: mean top-token log-probability tracks mean entropy within 0.03 everywhere;
first-token entropy is close to it for brief answers (0.76–0.82) and falls to 0.49–0.67 for free ones.

## Figures

None yet.

## Reasoning

- Response length alone scores 0.50–0.61, so the entropy result is not a length effect.
- *(inference)* Free-form answers dilute the signal: most tokens in a sentence-length answer are
  fluent connective text whose entropy says nothing about the fact. Mistral's free condition (0.63)
  is the weakest cell.
- Grading is whole-word containment of any TriviaQA alias in the normalized response. It can mark a
  correct answer wrong when the model uses a form not in the alias list; a hand check of wrong-marked
  Qwen answers found none, but the check was small. Free-form answers get more chances to contain an
  alias, which is why `free` accuracy is higher than `brief`.
- The questions are trivia. Nothing here says the metrics track correctness on reasoning, code, or
  long-form answers.

## What it changes

- The confidence block is no longer unvalidated: entropy aggregates are a usable ranking signal for
  short factual answers. `low_margin_fraction` and `entropy_spike_count` earn their place less.
- `calibrated_confidence` remains `null`. Fitting it needs a held-out split and a per-model mapping.
- The default confidence thresholds are still placeholders; these runs do not place them.

## Source

`esta.scripts.analyze_confidence_validity` (torch-free `--rescore`); commands on the
[reproductions page](reproductions.html). Persisted reports (local, gitignored):
`data/runs/<tag>/confidence_validity_analysis.json`.
