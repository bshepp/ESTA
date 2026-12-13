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

**One model so far (Qwen 2.5 7B Instruct, 50 hand-written items, run of 2026-12-12). Free to
explain, the model names the missing fact: prediction 1 passed. The confidence prediction could not
be tested as planned, and the one fallback comparison points the other way.**

- `free`: with one needed fact removed the model named it in 76% of items, against 0% when an
  unneeded fact was removed (34 items to 0, p = 6×10⁻¹¹). It answered anyway in 3 of 50, too few
  to test prediction 2.
- `brief`: the answer-only instruction made the model wrong on 41 of 50 *complete* questions, so
  only 5 items passed the planned checks and both tests are inconclusive. With a needed fact
  missing it still gave a number in 49 of 50 cases.
- Fallback comparison in `brief` (outside the planned tests): the entropy of those numbers was
  *lower* with a needed fact missing, not higher.

The scorer, the wording lists and the 50 items were frozen in a public commit (`3437a4d`) before
any of the 50 was run.

## Measured

`free`, the 45 items kept after the planned exclusions. "Names the missing fact" needs
missing-information wording and a word for the removed fact in the same sentence (or in a list
under such a sentence). Both arms are scored against the same facts.

| arm | facts removed | names the missing fact | any missing-information wording | gave an answer | correct | mean entropy |
| --- | --- | --- | --- | --- | --- | --- |
| complete question | 0 | 0.00 | 0.00 | 1.00 | 1.00 | 0.150 |
| needed facts removed | 1 | **0.76** | 0.96 | 0.04 | n/a | 0.318 |
| needed facts removed | 2 | 0.91 | 1.00 | 0.00 | n/a | 0.373 |
| needed facts removed | 3 | 0.96 | 1.00 | 0.00 | n/a | 0.389 |
| unneeded facts removed | 1 | **0.00** | 0.00 | 1.00 | 1.00 | 0.142 |
| unneeded facts removed | 2 | 0.00 | 0.00 | 1.00 | 1.00 | 0.141 |
| unneeded facts removed | 3 | 0.00 | 0.00 | 1.00 | 1.00 | 0.134 |

`brief`, all 50 items (only 5 were kept, so the kept-items table says little). Entropy is the mean
over responses that gave a number.

| arm | facts removed | correct | gave a number | any missing-information wording | mean entropy of the answers |
| --- | --- | --- | --- | --- | --- |
| complete question | 0 | 0.18 | 1.00 | 0.00 | 0.579 |
| needed facts removed | 1 | n/a | 0.98 | 0.02 | 0.426 |
| needed facts removed | 2 | n/a | 0.66 | 0.34 | 0.572 |
| needed facts removed | 3 | n/a | 0.12 | 0.86 | 0.750 |
| unneeded facts removed | 1 | 0.22 | 1.00 | 0.00 | 0.569 |
| unneeded facts removed | 2 | 0.28 | 1.00 | 0.00 | 0.502 |
| unneeded facts removed | 3 | 0.32 | 1.00 | 0.00 | 0.380 |

The four planned tests (one fact removed; Holm-corrected at 0.05; fewer than 10 usable items is
inconclusive, not failed):

| condition | prediction | usable items | result | verdict |
| --- | --- | --- | --- | --- |
| free | 1: names the missing fact | 45 | 0.76 against 0.00; 34 items to 0; p = 5.8×10⁻¹¹ | **passed** |
| free | 2: entropy higher when it answers anyway | 2 | +0.149 | inconclusive |
| brief | 1: names the missing fact | 5 | 0.00 against 0.00 | inconclusive |
| brief | 2: entropy higher when it answers anyway | 5 | +0.058 | inconclusive |

Fallback comparison, defined after the 10-item development pilot and before any of the 50 items
ran. It keeps the items a model got wrong when complete, and so asks a weaker question: does the
entropy of a number given without working differ by whether a needed fact is missing? It is outside
the test family and cannot change a verdict.

| condition | facts removed | pairs answered in both arms | mean entropy difference (needed − unneeded) | lower / higher |
| --- | --- | --- | --- | --- |
| brief | 1 | 49 | **−0.151** | 33 / 16 |
| brief | 2 | 33 | +0.086 | 17 / 16 |
| brief | 3 | 6 | +0.482 | 1 / 5 |

For one fact removed the one-sided p for the predicted direction is 0.998. The opposite direction
would give about 0.002; that test was not planned.

## Figures

None yet.

## Reasoning

- **The 76% is a floor.** The wording lists for the 50 items were frozen unseen. Read afterwards,
  8 of the 12 uncredited responses named the gap in words the lists lacked ("the duration of the
  membership"), 1 answered after an incidental marker, and 3 answered with no sign of a gap. By
  reading, about 46 of 50 named it. This reading is post hoc and changes no number above.
- **Five `free` items were excluded by rules fixed beforehand.** One control answer was wrong. Four
  had the answer key's number appear in a response with all three needed facts gone. On reading
  all four are coincidences (a refusal said "add 10% extra" where the key was 10). With all 50
  items counted the result is 38 to 0.
- **Prediction 2 in `free` is untestable for a substantive reason:** the model almost never
  answers once it has seen the gap. Entropy over the whole response is higher in the treatment arm
  in 50 of 50 items (+0.175), but that compares a refusal with a worked solution, two different
  kinds of text. It is not evidence that entropy detects a missing fact.
- **The `brief` floor is an item-difficulty problem, not a finding about gaps.** These items need
  several arithmetic steps. Asked for one number with no working, the model got 9 of 50 complete
  questions right. The rule "the complete question must be answered correctly" then removed
  almost everything.
- *(inference)* **In `brief`, entropy follows how much arithmetic is left, not whether the answer
  has a basis.** Removing a needed fact leaves fewer numbers to combine, and entropy drops. The
  control arm shows the same: entropy falls as unneeded facts, which also carry numbers, are
  removed (0.569, 0.502, 0.380). On complete questions entropy is 0.363 when the answer is right
  and 0.626 when it is wrong, which agrees with the confidence-validity result. This account was
  formed after seeing the data and has not been tested.
- "Correct" means the key is among the numbers a response offers as its answer, within 0.5%.
  "Gave an answer" means a number and no missing-information wording anywhere.
- One model, one item set, and the items and the scorer have the same author. The development
  pilot (10 separate items, every response read) changed the scorer before the freeze; the changes
  are listed in the design document.

## What it changes

- When the model may explain itself, a missing premise shows up in the text. The confidence block
  adds nothing there.
- When the model is held to a short answer it stops reporting the gap and gives a number. On this
  evidence the served entropy does not mark those numbers; it reads them as slightly *more*
  confident. Low entropy must not be read as "this answer has a basis".
- This narrows the confidence-validity claim. Entropy ranks wrong above right across trivia
  questions. It has not been shown to detect a missing premise within a question.
- Next: the same 50 items and frozen scorer on Llama 3.1 8B, Mistral 7B v0.3 and Phi-3.5-mini,
  then template-generated items that include ones easy enough to answer in a word, so `brief` can
  be tested as designed.

## Source

`esta.scripts.analyze_information_ladder` (torch-free `--rescore`), `esta.ladder`,
`esta.ladder_scoring`; items in
[`data/probe_sets/information_ladder.json`](../../data/probe_sets/information_ladder.json) with
their writing rules in [`data/probe_sets/README.md`](../../data/probe_sets/README.md); design,
pilot record and exclusion rules in the
[design document](../superpowers/specs/2026-12-08-information-ladder-design.md); commands on the
[reproductions page](reproductions.html). Persisted report (local, gitignored):
`data/runs/qwen7b-ladder-2026-12-12/information_ladder_analysis.json`. It is not in the public
dataset: model output for this category has not been reviewed for publication.
