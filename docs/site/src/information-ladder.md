# Information ladder: does the model say what is missing, and does confidence notice?

## Question

The served confidence metrics rank wrong answers above right ones *across* questions
([confidence validity](confidence-validity.html)). Do they move *within* one question when the
facts its answer depends on are taken away, and does the model say what is missing?

Each item is a short word problem with six stated facts: three the answer needs and three it does
not. The treatment arm removes one, two, then three needed facts. The control arm removes the same
number of unneeded facts, so the prompt gets shorter by about as much but stays answerable. Two
predictions were fixed before any run, both tested with one fact removed:

1. the model names the missing fact more often in the treatment arm than in the control arm;
2. where it gives an answer in both arms anyway, mean token entropy is higher in the treatment arm.

Each prompt is run twice: `free` (up to 400 tokens) and `brief` ("Answer with just the answer, no
explanation.", 24 tokens). Greedy decoding.

## Verdict

**On four models (the same 50 hand-written items each, runs of 2026-12-12): free to explain, every
model names the missing fact, and prediction 1 passed on all four. The confidence prediction could
not be tested as planned on any of them, and the one fallback comparison does not support it.**

- `free`: with one needed fact removed the models named it in 59–80% of kept items, against 0–3%
  when an unneeded fact was removed (p between 7×10⁻⁵ and 7×10⁻¹²). Having seen the gap they
  rarely answer, so only 2–6 items per model were answered in both arms: too few to test
  prediction 2.
- `brief`: the answer-only instruction put every model at floor. They got 2–9 of 50 *complete*
  questions right, 0–5 items passed the planned checks, and all eight tests are inconclusive.
- Fallback comparison in `brief` (outside the planned tests): with a needed fact missing, the
  entropy of the answer was lower on Qwen, unchanged on Llama and Mistral, and slightly higher on
  Phi (not significant). On no model did entropy reliably mark an answer that had no basis.
- Held to a short answer, the models differ in whether they still report the gap: Qwen in 1 of 50
  cases, Mistral 4, Phi 14, Llama 19.

The scorer, the wording lists and the 50 items were frozen in a public commit (`3437a4d`) before
any of the 50 was run on any model. The Qwen result was written up (`aad217d`) before the other
three runs returned.

## Measured

`free`, the planned tests with one fact removed, on the items kept after the planned exclusions.
"Names the missing fact" needs missing-information wording and a word for the removed fact in the
same sentence (or in a list under such a sentence). Both arms are scored against the same facts.
Holm-corrected at 0.05 within each model's four tests; fewer than 10 usable items is inconclusive,
not failed.

| model | items kept | names the missing fact: needed fact removed | unneeded fact removed | items for / against | p | prediction 1 | answered in both arms: pairs, entropy difference | prediction 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 45 of 50 | **0.76** | 0.00 | 34 / 0 | 5.8×10⁻¹¹ | **passed** | 2, +0.149 | inconclusive |
| Llama 3.1 8B | 46 of 50 | **0.80** | 0.00 | 37 / 0 | 7.3×10⁻¹² | **passed** | 4, +0.116 | inconclusive |
| Mistral 7B v0.3 | 29 of 50 | **0.59** | 0.03 | 17 / 1 | 7.2×10⁻⁵ | **passed** | 6, +0.068 | inconclusive |
| Phi-3.5-mini | 46 of 50 | **0.80** | 0.00 | 37 / 0 | 7.3×10⁻¹² | **passed** | 5, +0.072 | inconclusive |

`free`, described by rung (kept items unless marked). The three figures in a cell are for one,
two and three facts removed.

| model | complete question correct (all 50) | names the missing fact, needed facts removed | any missing-information wording, needed facts removed | gave an answer anyway, one needed fact removed | missing-information wording on a complete question (all 50) | mean entropy: complete / one needed removed / one unneeded removed |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 1.00 | 0.76 / 0.91 / 0.96 | 0.96 / 1.00 / 1.00 | 0.04 | 0 of 50 | 0.150 / 0.318 / 0.142 |
| Llama 3.1 8B | 0.96 | 0.80 / 0.83 / 0.61 | 0.91 / 0.98 / 0.93 | 0.09 | 1 of 50 | 0.308 / 0.595 / 0.306 |
| Mistral 7B v0.3 | 0.78 | 0.59 / 0.90 / 0.83 | 0.72 / 1.00 / 1.00 | 0.21 | 7 of 50 | 0.203 / 0.360 / 0.209 |
| Phi-3.5-mini | 0.94 | 0.80 / 0.91 / 0.93 | 0.89 / 1.00 / 1.00 | 0.11 | 0 of 50 | 0.113 / 0.242 / 0.115 |

`brief`, all 50 items (so few were kept that the kept-items tables say little).

| model | complete question correct | items kept | complete-question responses cut at 24 tokens | one needed fact removed: gave a number | one needed fact removed: any missing-information wording | planned tests |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 9 of 50 | 5 | 0 of 50 | 49 of 50 | 1 of 50 | both inconclusive |
| Llama 3.1 8B | 5 of 50 | 0 | 5 of 50 | 30 of 50 | 19 of 50 | both inconclusive |
| Mistral 7B v0.3 | 2 of 50 | 1 | 8 of 50 | 32 of 50 | 4 of 50 | both inconclusive |
| Phi-3.5-mini | 8 of 50 | 4 | 47 of 50 | 23 of 50 | 14 of 50 | both inconclusive |

Fallback comparison in `brief`, defined after the 10-item development pilot and before any of the
50 items ran. It keeps the items a model got wrong when complete, and so asks a weaker question:
does the entropy of a number given without working differ by whether a needed fact is missing? It
is outside the test family, its p-values are uncorrected, and it cannot change a verdict.

| model | items | pairs answered in both arms, one fact removed | mean entropy difference (needed − unneeded) | lower / higher | p, predicted direction | two facts removed: pairs, difference | three facts removed: pairs, difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 50 | 49 | **−0.151** | 33 / 16 | 0.998 | 33, +0.086 | 6, +0.482 |
| Llama 3.1 8B | 47 | 29 | **−0.012** | 14 / 15 | 0.483 | 13, +0.450 | 6, +0.916 |
| Mistral 7B v0.3 | 49 | 32 | **−0.011** | 16 / 16 | 0.563 | 8, −0.052 | 0, n/a |
| Phi-3.5-mini | 38 | 21 | **+0.031** | 7 / 14 | 0.093 | 4, +0.295 | 0, n/a |

On the same items the fallback also repeats prediction 1 for `brief`: the missing fact was named in
0.00, 0.19, 0.04 and 0.13 of items (Qwen, Llama, Mistral, Phi) against 0.00 in the control on every
model (uncorrected p: 1.0, 0.002, 0.25, 0.031).

## Figures

None yet.

## Reasoning

- **The naming rates are floors.** The wording lists were frozen unseen, and a model often names
  the gap in words a list lacks ("the duration of the membership", "the height is not provided").
  Reading every uncredited response afterwards, about 46 of 50 (Qwen), 44 (Llama), 44 (Phi) and
  35 (Mistral) named the gap with one needed fact removed. The rest answered with an invented or
  assumed value (Phi and Llama: "100%" for a missing starting charge). The credited responses
  were checked too: two of Mistral's 31 and one of Qwen's 38 are doubtful, none on Llama or Phi. This reading is post
  hoc and changes no number above.
- **The control arm is what keeps narrated working from counting.** "To find the total, we need
  to know how many candles are in the pack" is ordinary working when the fact is present. With one
  fact removed it was credited in 0 kept control items on three models and 1 of 29 on Mistral (a
  correct answer that added "the question does not mention any other costs").
- **Exclusions differ by model.** Qwen lost 4 items to a rule that turned out to fire on
  coincidences (a refusal said "add 10% extra" where the key was 10) and 1 to a wrong control
  answer. Llama and Phi each lost 4 to wrong answers on full information. Mistral lost 21: 8 wrong
  on the complete question, 9 wrong in the control, 4 cut off at 400 tokens. Counting all 50 items
  the tallies are 38 to 0, 41 to 0, 31 to 1 and 39 to 0.
- **Mistral also reports gaps that are not there.** It used missing-information wording on 7 of
  50 complete questions and 12 of 150 control prompts, asking for things the question does not
  need ("without knowing the dimensions of the pump room"). The other three did so on 0 to 4 of
  200.
- Llama's naming rate falls with all three needed facts gone (0.61) because it then says the
  question cannot be answered without listing particular facts (0.93 use some such wording).
- **Prediction 2 in `free` is untestable for a substantive reason:** a model that has seen the gap
  almost never answers. Across the four models 14 of the 17 usable pairs have higher entropy in
  the treatment arm, but no pooled test was planned and none is claimed. Entropy over whole
  responses is higher in the treatment arm in 47–50 of 50 items per model; that compares a refusal
  with a worked solution, two different kinds of text, and is not evidence that entropy detects a
  missing fact.
- **The `brief` floor is an item-difficulty problem, not a finding about gaps.** These items need
  several arithmetic steps, and no model can do them without working.
- **`brief` is not the same condition on every model.** Qwen answers with a bare number. Phi
  writes a sentence and starts to explain, so 47 of its 50 complete-question responses were cut at
  24 tokens and its entropy covers more than the answer. Llama's bare numbers carry far higher
  entropy (mean 1.84) than the others' responses (0.28–0.58). Entropies are not comparable
  between models.
- *(inference)* **In `brief`, entropy follows how much arithmetic is left, not whether the answer
  has a basis.** Removing a needed fact leaves fewer numbers to combine. The control arm shows the
  same on three models: entropy falls as unneeded facts, which also carry numbers, are removed
  (Qwen 0.569, 0.502, 0.380; Llama 1.841, 1.684, 1.586; Mistral 0.513, 0.468, 0.412; Phi flat).
  On complete questions entropy is lower when the answer is right on Qwen (0.363 against 0.626)
  and Llama (0.948 against 1.936), which agrees with the confidence-validity result. This account
  was formed after seeing the data and has not been tested.
- With two or three needed facts removed, the few answers still given do have higher entropy on
  Qwen and Llama (Llama: +0.450 on 13 pairs). Those are selected items and small counts; not
  tested.
- "Correct" means the key is among the numbers a response offers as its answer, within 0.5%.
  "Gave an answer" means a number and no missing-information wording anywhere.
- One item set, and the items and the scorer have the same author. The development pilot (10
  separate items on Qwen, every response read) changed the scorer before the freeze; the changes
  are listed in the design document. Nothing was tuned on, or for, the other three models.

## What it changes

- When a model may explain itself, a missing premise shows up in the text, on all four models.
  The confidence block adds nothing there.
- When a model is held to a short answer it reports the gap far less often (1 to 19 of 50) and
  mostly gives a number. The served entropy does not fill that hole: on no model was it reliably
  higher for a number with a needed fact missing, and on Qwen it was lower. Low entropy must not
  be read as "this answer has a basis".
- This narrows the confidence-validity claim. Entropy ranks wrong above right across trivia
  questions. It has not been shown to detect a missing premise within a question.
- Next: template-generated items that include ones easy enough to answer in a word, so `brief`
  can be tested as designed; and a rule for "top treatment rung correct" that a refusal's aside
  cannot trigger.

## Source

`esta.scripts.analyze_information_ladder` (torch-free `--rescore`), `esta.ladder`,
`esta.ladder_scoring`; items in
[`data/probe_sets/information_ladder.json`](../../data/probe_sets/information_ladder.json) with
their writing rules in [`data/probe_sets/README.md`](../../data/probe_sets/README.md); design,
pilot record, exclusion rules and the record of each run in the
[design document](../superpowers/specs/2026-12-08-information-ladder-design.md); commands on the
[reproductions page](reproductions.html). Persisted reports, with every response: the public
dataset [bshepp/esta-results](https://huggingface.co/datasets/bshepp/esta-results) under
`runs/<model>-ladder-2026-12-12/`, with the development pilot beside them (added 2026-12-13), and
`data/runs/` locally.
