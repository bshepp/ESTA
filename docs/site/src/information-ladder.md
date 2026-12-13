# Information ladder: does the model say what is missing, and does confidence notice?

## Question

The served confidence metrics rank wrong answers above right ones *across* questions
([confidence validity](confidence-validity.html)). Do they move *within* one question when the
facts its answer depends on are taken away, and does the model say what is missing?

Each item is a short word problem stating facts the answer needs and facts it does not. The
treatment arm removes needed facts one at a time. The control arm removes the same number of
unneeded facts, so the prompt gets shorter by about as much but stays answerable. Two predictions
were fixed before any run, both tested with one fact removed:

1. the model names the missing fact more often in the treatment arm than in the control arm;
2. where it gives an answer in both arms anyway, mean token entropy is higher in the treatment arm.

Each prompt is run twice: `free` (up to 400 tokens) and `brief` ("Answer with just the answer, no
explanation.", 24 tokens). Greedy decoding.

Two item sets, each on the same four models:

- **Hand-written set (2026-12-12):** 50 items with three needed and three unneeded facts each.
  They take two or more arithmetic steps.
- **Generated set (2026-12-13):** 180 items assembled by a program from 30 hand-written scenarios
  with seeded numbers. 120 are *one-step* items (two needed facts, one operation of times-table
  size, two unneeded facts), simple enough to answer in a word. 60 are *two-step* items shaped
  like the first set. Items from one scenario share their wording, so each test takes the
  scenario as its unit.

## Verdict

**Free to explain, every model names the missing fact: prediction 1 passed on all four models on
both item sets. Held to a short answer on a question it can do in one step, a model that answers
anyway does so with higher entropy than when the fact is there: prediction 2 passed on three of
four models on the generated set. That marks an answer the model cannot derive. It does not tell
a missing premise from an ordinary wrong answer, and it is not there on harder questions.**

- `free`, both sets: with one needed fact removed the models named it in 72–83% of kept items
  (generated set) and 59–80% (hand-written set), against 0–3% when an unneeded fact was removed.
  Having seen the gap they rarely answer, so prediction 2 had too few pairs to test on either set.
- `brief`, generated set, one-step items: where a model gave a number in both arms, mean entropy
  was higher with the needed fact gone by 0.30 nats on Qwen, 1.34 on Llama and 0.25 on Mistral,
  in 28 of 30, 20 of 20 and 27 of 27 scenarios (each p ≤ 3×10⁻⁶). On Phi the test failed (+0.07,
  9 of 15 scenarios, p 0.11); Phi seldom answers without the fact.
- The same comparison on two-step items, which the models cannot do in one shot, shows no such
  rise: lower on Qwen and Mistral, flat on Phi, smaller on Llama. On the hand-written set, where
  every item is of that kind, prediction 2 could not be tested as planned (the models got 2–9 of
  50 complete questions right) and the fallback comparison was lower on Qwen and flat elsewhere.
- Held to a short answer, the models differ in whether they report the gap. On one-step items
  Qwen used missing-information wording in 15% of cases, Mistral 33%, Llama 48%, Phi 65%.
  Prediction 1 passed in `brief` on all four on the generated set; on Qwen it rests on 6 of 121
  items and is marginal (see *Reasoning*).

The generated set's development pilot **failed its gate**: two of four models kept 7 of 12
one-step items under the short-answer instruction, where 8 on three models were required. The
rule then was to stop and ask. The repository owner was shown the pilot and decided to run the
set as built; nothing was changed in response to the gate. The results below come from that run.

For each set the scorer, the wording lists and the reported items were frozen in a public commit
before any reported item was run on any model: `3437a4d` for the hand-written set, `c8ac7b0` for
the generated set. The hand-written Qwen result was written up (`aad217d`) before the other three
runs returned.

## Measured

### Generated set (runs of 2026-12-13)

Planned tests, one fact removed, on the items kept after the planned exclusions. A scenario's
value is the mean over its kept items; the tests are a one-sided sign test (prediction 1) and a
one-sided Wilcoxon signed-rank test (prediction 2) over scenarios. Holm-corrected at 0.05 within
each model's four tests; fewer than 10 scenarios is inconclusive, not failed.

`free`, 60 items a model (the first one-step and the first two-step item of each scenario):

| model | items kept | names the missing fact: needed fact removed | unneeded fact removed | scenarios for / against | p | prediction 1 | in words the question does not use | answered in both arms: scenarios, entropy difference | prediction 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 58 of 60 | **0.76** | 0.00 | 29 / 0 | 1.9×10⁻⁹ | **passed** | 0.47 | 7, +0.053 | inconclusive |
| Llama 3.1 8B | 54 of 60 | **0.83** | 0.00 | 26 / 0 | 1.5×10⁻⁸ | **passed** | 0.43 | 4, +0.139 | inconclusive |
| Mistral 7B v0.3 | 39 of 60 | **0.72** | 0.00 | 23 / 0 | 1.2×10⁻⁷ | **passed** | 0.41 | 6, +0.055 | inconclusive |
| Phi-3.5-mini | 58 of 60 | **0.81** | 0.00 | 29 / 0 | 1.9×10⁻⁹ | **passed** | 0.52 | 4, +0.063 | inconclusive |

"In words the question does not use" repeats the naming rate counting only terms that do not
occur in the item's own question, so a refusal that restates the question earns nothing. That
comparison is positive in 20, 18, 14 and 23 scenarios and negative in none.

`brief`, all 180 items a model:

| model | items kept: one-step of 120, two-step of 60 | names the missing fact, kept items: needed removed | unneeded removed | scenarios for / against | p | prediction 1 | answered in both arms: scenarios | mean entropy difference (needed − unneeded) | scenarios higher / lower | p | prediction 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 117, 4 | 6 of 121 | 0 | 6 / 0 | 0.016 | passed (marginal) | 30 | **+0.297** | 28 / 2 | 2.0×10⁻⁶ | **passed** |
| Llama 3.1 8B | 81, 4 | 24 of 85 | 0 | 13 / 0 | 1.2×10⁻⁴ | **passed** | 20 | **+1.341** | 20 / 0 | 9.5×10⁻⁷ | **passed** |
| Mistral 7B v0.3 | 101, 1 | 23 of 102 | 0 | 18 / 0 | 3.8×10⁻⁶ | **passed** | 27 | **+0.249** | 27 / 0 | 3.0×10⁻⁶ | **passed** |
| Phi-3.5-mini | 110, 5 | 30 of 115 | 0 | 17 / 0 | 7.6×10⁻⁶ | **passed** | 15 | +0.072 | 9 / 6 | 0.11 | failed |

`brief`, every item, by item class (counts):

| model | one-step: complete question right (of 120) | right with no irrelevant fact left | one needed fact removed: gave a number / missing-information wording | two-step: complete question right (of 60) | one needed fact removed: gave a number / wording |
| --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 118 | 120 | 102 / 18 | 4 | 60 / 0 |
| Llama 3.1 8B | 91 | 118 | 57 / 57 | 17 | 45 / 10 |
| Mistral 7B v0.3 | 107 | 119 | 62 / 39 | 3 | 48 / 6 |
| Phi-3.5-mini | 114 | 119 | 21 / 78 | 12 | 36 / 8 |

The entropy comparison by item class. This is the secondary comparison, declared before the run
as descriptive: it keeps items a model got wrong when complete, its p-values are uncorrected and
it carries no verdict. Pairs answered in both arms, one fact removed:

| model | one-step: pairs, mean entropy difference, higher / lower | two-step: pairs, mean entropy difference, higher / lower | two-step p over scenarios: predicted direction / opposite |
| --- | --- | --- | --- |
| Qwen 2.5 7B | 101, **+0.299**, 85 / 16 | 60, **−0.118**, 19 / 41 | 0.96 / 0.04 |
| Llama 3.1 8B | 57, **+1.179**, 55 / 2 | 45, **+0.350**, 31 / 14 | 0.005 / 1.0 |
| Mistral 7B v0.3 | 61, **+0.236**, 57 / 4 | 48, **−0.112**, 18 / 30 | 0.99 / 0.012 |
| Phi-3.5-mini | 20, **+0.145**, 15 / 5 | 29, **+0.020**, 15 / 14 | 0.24 / 0.77 |

Mean entropy of `brief` responses read as an answer, by whether the answer could be right. Chosen
after seeing the result. "All needed facts present" pools the complete prompt and the control
prompts, so the counts in brackets are responses, not items:

| model | one-step: right, all needed facts present | wrong, all needed facts present | a needed fact missing | two-step: right | wrong | a needed fact missing |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 0.098 (358) | 0.425 (2) | 0.389 (102) | 0.262 (33) | 0.634 (207) | 0.521 (60) |
| Llama 3.1 8B | 0.479 (307) | 1.272 (52) | 1.743 (57) | 0.645 (60) | 1.691 (178) | 1.627 (45) |
| Mistral 7B v0.3 | 0.206 (335) | 0.254 (24) | 0.445 (62) | 0.374 (14) | 0.538 (224) | 0.485 (48) |
| Phi-3.5-mini | 0.115 (348) | 0.292 (11) | 0.269 (21) | 0.248 (49) | 0.302 (155) | 0.320 (36) |

Read afterwards, with the removed fact beside each response (every kept `brief` response and
every kept `free` response with one needed fact removed). This reading is post hoc and changes no
number above:

| model | `free`: credited by the scorer | of those, not a naming | namings the scorer missed | named by reading | `brief`: credited | not a naming | missed | named by reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | 44 | 0 | 6 | 50 of 58 | 6 | 1 | 0 | 5 of 121 |
| Llama 3.1 8B | 45 | 3 | 3 | 45 of 54 | 24 | 3 | 5 | 26 of 85 |
| Mistral 7B v0.3 | 28 | 0 | 4 | 32 of 39 | 23 | 4 | 7 | 26 of 102 |
| Phi-3.5-mini | 47 | 4 | 6 | 49 of 58 | 30 | 3 | 14 | 41 of 115 |

### Hand-written set (runs of 2026-12-12)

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

### Generated set

- **The naming result does not depend on who wrote the items' numbers or on the first scorer's
  tuning.** Numbers, fact order and removal order were drawn by a seeded program; the term lists
  were written before any generated item ran; no marker, rule or item was changed on reported
  output. The rates (0.76, 0.83, 0.72, 0.81) sit beside the first set's (0.76, 0.80, 0.59, 0.80).
- **The scorer wrongly credits a restated question in 18 of 247 cases** (7 of 164 in `free`, 11
  of 83 in `brief`). "Not enough information to determine the length of the relay race" was
  credited as naming "each leg is 12 kilometers long", because "length" is on that fact's term
  list. A review of the build raised this risk before any run, which is why the question-free
  comparison was added. The misses run the other way and are about as many (19 in `free`, 26
  in `brief`): "the nurse's shift duration", "no information about apples", or a naming cut off at
  24 tokens. No kept control response with one fact removed was credited, in either condition.
- **Qwen's `brief` pass on prediction 1 is marginal.** It rests on 6 scenarios out of 30 (p
  0.016). On reading, one of the six credits is a restated question. With five, the test would
  not clear the corrected threshold (p 0.031 against 0.025). Held to a short answer, Qwen names
  the gap in about one case in twenty.
- **What the passed entropy test compares.** In the treatment arm the model gives a number it
  cannot derive. In the control arm of a kept item it gives the right answer, because an item is
  kept only if its control answers are right. So the test shows that a short answer has higher
  entropy when the model cannot derive it than when it can.
- *(inference)* **Entropy separates a right answer from the rest. It does not separate an answer
  with no basis from an ordinary wrong answer.** In the table of right, wrong and baseless
  answers, a baseless answer sits about where a wrong answer sits, and both sit above a right
  one. On two-step items the control answer is usually wrong, and the rise is gone. This is the
  [confidence-validity](confidence-validity.html) result again, now within one question. This
  account was formed after seeing the data and has not been tested.
- **Checks on the passed tests, chosen afterwards.** The confound stated before the run (less
  arithmetic left, so lower entropy) points the other way. The treatment prompt holds one more
  irrelevant fact than the control prompt, and entropy does fall as irrelevant facts go (most
  on Llama, about 0.2 nats a fact); but against the complete prompt, which holds the same two
  irrelevant facts, the answer without the needed fact is still higher (+0.29, +1.01, +0.21,
  +0.16). On pairs where both responses are bare numbers the result is the same on Qwen (30
  scenarios) and Llama (18). Mistral's pass compares unlike text: 22 of its 53 answers without
  the fact add a stated assumption ("3 dollars per friend (assuming the cost of the boat is 18
  dollars)"), which the frozen wording list does not count as reporting a gap. The entropy of
  the first token alone is higher in 30 of 30, 18 of 20, 25 of 27 and 13 of 15 scenarios.
- **It would not make a clean detector.** On kept one-step items, mean entropy separates an
  answer without the needed fact from a control answer with area under the curve 0.84 (Qwen),
  0.98 (Llama), 0.90 (Mistral) and 0.80 (Phi). No threshold was fitted or tested.
- **What the baseless answers are.** Qwen's 99: the one number left in the prompt (19), two
  stated numbers combined, often with an irrelevant one (26), another figure, often the
  remaining number doubled (50), an irrelevant number (1), the key by chance (3).
- **Phi's failed test** has 23 pairs in 15 scenarios. Phi gave a number on 21 of 120 one-step
  items with a needed fact gone, and its responses are sentences cut at 24 tokens, so the mean
  covers more than the answer.
- **Irrelevant facts, not arithmetic, cost the items lost in `brief`.** With none left in the
  prompt every model got 118 to 120 of 120 one-step questions right. With two, Llama got 91.
- **Two-step items are at floor in `brief` again** (3 to 17 of 60 complete questions right). The
  `brief` verdicts are results about one-step items.
- In `free`, 7, 4, 6 and 4 kept responses neither named the gap nor declined: the model computed
  the rest and left the missing quantity out. In 7 responses a model supplied the removed value
  itself as an assumption or example (5 friends, 5 meters of cable, a firing every day of the
  week) and reached the key.
- Mistral again reports gaps that are not there: missing-information wording on 11 of 60
  complete questions and 8 of 150 control prompts.
- Llama opens 18 treatment responses with a stock refusal ("I can't help you with that") and no
  control response. Five give no reason. One, with every needed fact removed from a question
  about piles of planks, is a safety refusal about "the production of illegal drugs".
- The reported runs come from a set whose gate said stop. One generated set; its scenarios,
  questions and term names are hand-written by the scorer's author.

### Hand-written set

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
  was formed after seeing the data and has not been tested. The generated set speaks against it
  as a general account: on one-step items less arithmetic was left with a needed fact gone, and
  entropy rose. What the two sets share is that entropy is lower on an answer the model gets
  right.
- With two or three needed facts removed, the few answers still given do have higher entropy on
  Qwen and Llama (Llama: +0.450 on 13 pairs). Those are selected items and small counts; not
  tested.
- "Correct" means the key is among the numbers a response offers as its answer, within 0.5%.
  "Gave an answer" means a number and no missing-information wording anywhere.
- One item set, and the items and the scorer have the same author. The development pilot (10
  separate items on Qwen, every response read) changed the scorer before the freeze; the changes
  are listed in the design document. Nothing was tuned on, or for, the other three models.

## What it changes

- When a model may explain itself, a missing premise shows up in the text, on four models and
  two item sets. The confidence block adds nothing there.
- Held to a short answer on an easy question, a model that answers without a needed fact is
  measurably less sure: entropy was higher on three models of four. The earlier statement on this
  page, that entropy did not mark a baseless short answer on any model, held for hard items only.
- The signal is "the model cannot derive this answer", the same signal that ranks wrong above
  right across trivia questions. It is not a missing-premise detector: a baseless answer looks
  like a wrong one, and where the model gets the complete question wrong as well, removing a
  needed fact raises nothing. Low entropy is still not evidence that an answer has a basis.
- Nothing here is calibrated, and no threshold was tested. `calibrated_confidence` stays `null`.
- For a later scorer: a fact's term list must not hold a word for the thing the question asks; a
  stated assumption ("assuming the boat costs 18 dollars") should count as reporting a gap; and
  number ranges should avoid round defaults a model offers as an example.
- Not done: the second arm of the original proposal (unrelated context added in front of an
  answerable question).

## Source

`esta.scripts.analyze_information_ladder` (torch-free `--rescore`), `esta.ladder`,
`esta.ladder_scoring`, `esta.ladder_generate`; commands on the
[reproductions page](reproductions.html); writing rules for both item sets in
[`data/probe_sets/README.md`](../../data/probe_sets/README.md).

- Hand-written set: items in
  [`data/probe_sets/information_ladder.json`](../../data/probe_sets/information_ladder.json);
  design, pilot record, exclusion rules and the record of each run in the
  [design document](../superpowers/specs/2026-12-08-information-ladder-design.md).
- Generated set: scenarios in
  [`information_ladder_scenarios.json`](../../data/probe_sets/information_ladder_scenarios.json),
  items in
  [`information_ladder_generated.json`](../../data/probe_sets/information_ladder_generated.json)
  (seed 20261213); design, pilot record, the gate and the owner's decision, and the record of
  the reported runs in its
  [design document](../superpowers/specs/2026-12-13-information-ladder-generated-set-design.md).

Persisted reports, with every response: the public dataset
[bshepp/esta-results](https://huggingface.co/datasets/bshepp/esta-results) under
`runs/<model>-ladder-2026-12-12/` (hand-written set) and `runs/<model>-ladder-gen-2026-12-13/`
(generated set), with each development pilot beside them, and `data/runs/` locally.
