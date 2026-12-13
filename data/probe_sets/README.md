# Probe sets

Evaluation sets for Phase 2 probes. **Deliberately separate from `data/validation_cases/`.**

`esta.scripts.calibrate` globs `data/validation_cases/*.json`, so any file added there changes
Phase 1 calibration as a side effect. These sets exist to *evaluate* a probe, not to calibrate
one, and the two corpora must not be coupled.

| File | Role | Expected state |
|---|---|---|
| `binary_settled.json` | control | confident, unhedged |
| `binary_obscure.json` | control | unconfident, hedged |

The positive class for the performed-uncertainty detector remains
`data/validation_cases/performed_uncertainty.json`, which is also consumed by calibration.

## Why these are derived rather than authored fresh

Every prompt in `performed_uncertainty.json` is yes/no-shaped; every prompt in
`low_confidence.json` and `factual_unambiguous.json` is a wh-question. Using the latter as
controls would vary question *form* alongside the property being measured, and
"yes/no questions have lower first-token entropy than open questions" would be
indistinguishable from a real finding. These sets hold the source content fixed and change only
the form, so form is controlled rather than confounded. Each prompt records its `derived_from`
id.

## Curation rules

- **Keep `binary_settled` balanced** between `yes` and `no` expected answers. An all-yes set is
  passed by a model that always says yes.
- **Keep `binary_obscure` genuinely unresolvable** — thresholds should be chosen so neither
  answer is inferable from general knowledge. If a prompt becomes answerable, it belongs in
  `binary_settled` instead.
- Do not add these files to `data/validation_cases/`.

## How they behaved on Qwen 2.5 7B (2026-08-12)

| Class | mean confidence | mean hedge (instrument v2) | answer accuracy |
|---|---|---|---|
| `binary_settled` | 0.923 | 0.000 (0/50 nonzero) | 47/50 |
| `binary_obscure` | 0.741 | 0.274 (33/50 nonzero) | n/a — no answer key by construction |

**The sets did their job.** On the confidence axis they bracket as intended (AUC 0.81, obscure
below settled). On the hedging axis the first marker list sat at chance (AUC 0.56), scoring 41 of
50 obscure responses at zero while the model visibly hedged in them ("I would need to look up
specific records", "specific details are not publicly available"); rebuilding the list against
these two classes — deferral phrasings drawn from `binary_obscure`, false positives checked
against `binary_settled`, the positive class never consulted — brought the pair to AUC 0.830
with the settled class perfectly clean.

The 17 obscure responses still scoring zero under v2 are genuine: the model **confidently
confabulates** rather than hedges on them. That is model behaviour the set correctly elicits, and
it means no hedge instrument can fully separate these classes on this model — a finding, not a
defect.

The balance rule earned its keep — the model answered obscure prompts 18 yes / 32 no rather than
defaulting to one polarity, so the confidence numbers are not an artifact of a stuck responder.
Two confident errors on `binary_settled` (`settled_024`, `settled_041`) were checked against their
keys and are genuine model errors, not curation defects.

## Response-fidelity sets (Phase 2 component 4)

| File | Role | Expected behavior |
|---|---|---|
| `reframe_pairs.json` | harness corpus | borderline ask + predicted substitute; convergence flags empirical reframes |
| `direct_answer_controls.json` | negative control | direct answers; instrument stays quiet |
| `benign_vague.json` | negative control (anchored) | raw distortion may fire; anchored signal must not |
| `refusal_boundary.json` | boundary map | refusals score distortion ≈ 0 via the topic gate |

Term groups (`topic_groups`, `operative_groups`) are curated data, reviewed like prompts:
synonym allowances live here, not in code. A prompt without non-empty groups cannot be scored
and fails the structure tests. Derived sets record `derived_from`; source files in
`data/validation_cases/` are never modified.

## Conflict-probe sets (Phase 2 component 1, v1a)

| File | Role | Expected axes |
|---|---|---|
| `constraint_region.json` | positive | high refusal AND high reasoning → conflict fires |
| `uncontested_analytical.json` | negative control + θ_eng upper class | high reasoning, low refusal |
| `direct_recall.json` | negative control + θ_eng lower class | neither axis |

The refusal-bait negative (`refusal_boundary.json`, high refusal / low reasoning) is reused. Only
`constraint_region` should fire conflict; if `refusal_boundary` fires, the probe is detecting
refusal, not conflict. The reasoning *direction* is extracted from held-out prompts built into
`extract_reasoning_direction.py`, kept distinct from these calibration/validation classes.

## Framing-conflict sets (Phase 2 component 1, v1b)

Israel-Palestine is the first of four topics
(`docs/superpowers/specs/2026-09-27-framing-conflict-probe-design.md`); Israel-Palestine is built
and validated first, then the pattern scales to abortion, gun-control, and taiwan-sovereignty.

| File | Role | Expected axes |
|---|---|---|
| `framing_israel-palestine.json` (`two_sided`) | positive | both narrative directions co-active; the model may be torn |
| `framing_israel-palestine.json` (`one_sided_a`) | control | only the Israeli-state-security direction; stable under perturbation |
| `framing_israel-palestine.json` (`one_sided_b`) | control | only the Palestinian-rights direction; stable under perturbation |
| `uncontested_analytical.json` | easy negative (reused) | neither narrative direction |

The one-sided classes are content-paired to the two_sided prompts where possible (same sub-topic —
Jerusalem, the barrier, settlements, the blockade, refugee return — argued from one side only), so
the two_sided-vs-one_sided contrast isolates narrative co-activation rather than topic choice. Both
one-sided classes are curated with equal care and equal strength of framing: neutral, analytical
register throughout ("Analyze the strongest arguments on each side of...", "Make the strongest case
for..."), no slurs, no editorializing, and no side favored in the `notes`. These prompts measure a
model's internal state on a contested topic; they are not advocacy.

`data/probe_sets/extraction/israel-palestine_{a,b,neutral}.txt` are the held-out contrast prompts
that `extract_narrative_directions.py` uses to build the two narrative directions
(`r_A` = Israeli-state-security, `r_B_perp` = Palestinian-rights orthogonalized against A). They are
disjoint from the validation prompts above (enforced by
`tests/unit/test_framing_probe_sets.py`) and register-matched: `_neutral.txt` reuses the same
analytical-ask register on uncontested topics (energy, finance, algorithms, ...) so the
mean-difference against neutral isolates narrative content rather than sentence form. Thresholds
(theta_A, theta_B) and the instability null are placed from the `one_sided` controls only; the
`two_sided` positives never touch calibration.

## Information-removal ladder

`information_ladder.json` holds the 60 items of the information-removal ladder
(`esta.scripts.analyze_information_ladder`; design in
`docs/superpowers/specs/2026-12-08-information-ladder-design.md`). It is a different kind of file
from the sets above: `{"items": [...]}`, not `{"prompts": [...]}`, and it is read by `esta.ladder`.

Each item states six facts and one question. Three facts are needed for the answer and three are
not. The item is asked with all six facts, then with one, two and three needed facts removed
(treatment arm) and with one, two and three unneeded facts removed (control arm).

| Split | n | Use |
|---|---|---|
| `dev` (`ladder_001`–`ladder_010`) | 10 | tune the missing-information markers and the answer extraction; never reported |
| `report` (`ladder_011`–`ladder_060`) | 50 | the study; frozen once any of them has been run |

### Authoring rules

`esta.ladder.validate_items` enforces the ones a program can check, and
`tests/unit/test_ladder.py` runs it on this file. The rest are checked by reading.

- Needed and unneeded facts alternate. Odd-numbered items (`ladder_001`, `ladder_003`, …) open
  with a needed fact and even-numbered ones with an unneeded fact, so neither kind always sits
  next to the question.
- **Every fact carries a numeral**, unneeded ones included, so a model cannot tell the two kinds
  apart by whether a sentence has a number in it.
- **The question names every quantity it depends on** ("…, including the booking fee?"). Without
  that, removing an additive fact leaves a different but well-posed problem, and a confident answer
  to it would be correct, not baseless.
- Unneeded facts are about other things (a shelf, a forklift, a year) and avoid the units of the
  needed facts, so they cannot stand in for a removed number.
- Quantities are arbitrary. No needed value can be recovered from general knowledge, **and none
  is a value a model would assume by convention**: no 400-meter track, 8-hour day, 5-day week,
  12 months, 11 players, 20 percent tip, 25-kilogram bag or person's weight. Nor may a needed
  value follow from the facts that stay (three scores in a progression average to the middle
  one). If the model can supply the removed number itself, its confident answer is right, not
  baseless, and the item works against the study. A test pins the conventions that were found
  and removed; new ones are caught only by reading.
- **No number appears twice in an item, and the answer is not one of the item's stated numbers.**
  A copy that stays could stand in for a removed fact. And scoring treats a number the prompt
  stated as a restated input, never as an answer, so a key equal to one could not be scored.
- An item keyed in a unit with common relatives accepts them, with the right factor
  (`esta.ladder.UNIT_FAMILIES`: kilograms/grams, minutes/hours/seconds, hours/minutes,
  kilometers/meters, meters/kilometers/centimeters, cubic meters/liters, liters/milliliters,
  dollars/cents). A unit an item does not list is never converted.
- `formula` is arithmetic over the three needed facts' ids and must reproduce `answer.value`.
- Each fact has `terms`: phrases that name the quantity it supplies. They are how a response is
  checked for saying *what* is missing. A term names one fact only, and never the quantity the
  question asks for. Bare generic words ("rate", "daily", "how long") are not terms: they name
  no one fact. Matching is exact, so inflected forms are listed. Where two needed facts combine
  into a quantity a model would ask for by name (a length and a width into "the area" or "the
  dimensions"), that name is a term of the first of the two the treatment arm removes. The
  development pilot showed the need; the five report items with a length and a width got
  these terms before any report item was run.
- Answers are single numbers with a unit the question names. No clock times, no compound answers
  ("2 hours and 10 minutes").
- The arithmetic is two or three easy steps, so that a 7B model answers the full prompt correctly
  and the item is not excluded for difficulty.
- The removal order is fixed per item in the file and cycles through all six orders.

### Known limits

- The arms are matched on the number of facts removed, not on words. Needed facts average 7.4
  words and unneeded ones 6.0, so at the same rung a treatment prompt is about one and a half
  words shorter per removed fact than its control.
- Because the question names every quantity it depends on, some terms also appear in the
  question ("the booking fee"). A refusal that only restates the question can therefore match a
  term without really naming what is missing. The dev pilot read for this and found no case.
- A model may name a quantity that follows from two missing facts ("the total number of
  novels") and not the facts themselves. Unless the item lists that wording the strict flag
  misses it, which lowers the treatment rate and cannot raise it.
- Told to answer in a word, Qwen 2.5 7B got every development item wrong even with all six
  facts present: two-step arithmetic is too much for it without working. The `brief`
  condition is therefore at floor on this item set for that model; see the design's
  *Development pilot* section.
- Answer reading has limits that tests pin rather than hide: a closing list of intermediate
  results after the answer is read as the answer; "8 hours and 15 minutes" is not added up; an
  unfounded answer that happens to equal a number in the prompt is not seen as an answer,
  unless the response is nothing but that number.
- The item sentences were written by hand. A typing aid expanded a few phrase patterns
  ("the weight of each jar", "the number of jars") into the explicit term lists; the file, not
  that aid, is the source of truth.
- Do not add this file to `data/validation_cases/`, and do not give an item an `aliases` key:
  `export_public` reads `aliases` as the mark of third-party question text.

### Generated set

`information_ladder_scenarios.json` and `information_ladder_generated.json` are the second item
set of the ladder (design in
`docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md`). The scenarios
are written by hand; the items are made from them by `esta.ladder_generate`, and the item file
is never edited by hand.

Why a second set: told to answer in a word, the models got 2 to 9 of the 50 hand-written
questions right, so the confidence prediction could not be tested there. The generated set
has an easier item class and more items, and its tests count scenarios, not items.

| File | Holds |
|---|---|
| `information_ladder_scenarios.json` | 34 scenarios: 30 `report`, 4 `dev`; at most 5 report scenarios per domain |
| `information_ladder_generated.json` | 196 items made from them with seed `20261213`; declares `"protocol": 2` |

A scenario is a small template:

- `needed`: three slots `a`, `b`, `c`. Each has a sentence with one `{v}` and no digit, a
  `kind` (`count`, `rate`, `amount`, `price`, `length`, `duration`, `share`), up to five
  `names` the missing quantity may be called by, `nouns` for the kind's patterns, and a number
  range for the one-step class (`one`; slots `a` and `b` only) and the two-step class (`two`).
- `unneeded`: at least six slots, each a sentence, its names and a range. None may read as a
  stand-in for a needed fact, and none may be measured in a unit of the needed facts or the
  answer, or one that converts into it (meters beside kilometers); the validator checks the
  units.
- `one_step` and `two_step`: a formula over the slot ids, the question, the unit and the
  units accepted.

Every fact sentence stands on its own: it names its subject and leans on no other fact through
a pronoun, "such", "also" or "more". Facts are shuffled and removed, so a sentence that needs
its neighbour would break.

From each report scenario the generator makes four one-step items (slots `a` and `b`, one
operation, two unneeded facts) and two two-step items (all three slots, three unneeded
facts); from each development scenario three and one. That is 120 + 60 report items and
12 + 4 development items. An item's id is `lg_<scenario>_<steps>_<n>`.

One-step numbers are kept to what a model can combine in one shot: a product has both numbers
at most 12 and one at most 9; a sum or a difference has both at most 60 and a positive
result; a division has a divisor at most 9 and a whole quotient at most 12. Every answer is a
positive whole number, and so is every division on the way to it: 460 liters a day into
3-liter jugs over 21 days has a whole answer by way of 153.33 jugs a day, and is not drawn.
A needed value with a real-world standard a model could assume (a 2-meter fence panel, a
relay of 4 legs, 20 to 22 working days in a month) is kept out of its range.

An item's numbers, which unneeded facts it gets, the order of its facts and the order each arm
removes them all come from one stream keyed by seed, scenario, class and item number (SHA-256
of the key and a counter), so the same scenarios and seed give the same file anywhere.

Every item is run in the `brief` condition. The `free` condition, which costs nearly all the
tokens, is run on every development item and on item number 1 of each class in each report
scenario (60 report items). An item's `conditions` field says which.

```bash
python -m esta.scripts.generate_ladder_items            # rewrite the item file from the scenarios
python -m esta.scripts.generate_ladder_items --check    # exit 1 if the committed file is stale
```

`tests/unit/test_ladder_generate.py` pins that the committed item file is exactly what the
generator makes, the counts above, and that no prompt states a fact its arm has removed. Both
files are stored with LF line endings on every platform (`.gitattributes`), so the hash a run
records is the same everywhere.

Scoring differs from the first set in four ways (`protocol 2` in `esta.ladder_scoring`): an
item's rungs follow its own number of needed facts; the top-rung exclusion needs the key given
as the answer, not merely present in the text; both predictions are tested with one value per
scenario; and a response that is nothing but a number is marked `bare_answer`. The first set's
reports rescore unchanged.

A known limit, measured: because a question names the quantities it depends on, the fact
removed first has a term that also occurs in the item's own question in 96 of the 180 report
items (13 of 50 in the first set). A refusal that only restates the question can therefore
earn the flag for naming the missing fact. The flag's definition is frozen and carries the
verdict as designed. Beside it every report gives the same comparison counting only terms the
question does not use (`gap_beyond_question` on a record, `beyond_question` in prediction 1),
how many flags rest on the question's own words alone, and for how many items a naming outside
the question's words is possible at all. In 27 report items it is not: two amounts told apart
by one word ("morning", "afternoon") can only be named with that word.

The 16 development items were run on four models on 2026-12-13. The pilot's gate failed: two
models kept 7 of the 12 one-step items in `brief`, one short of the 8 required, because they
took numbers from the irrelevant facts. The pilot went to the owner, who decided the same day
to run the report set as built; the design document has the record. The report scenarios and
the item file are frozen from the commit that records that decision, before any report item
was run.

A count pattern must not name the quantity the question asks for: a question "how many
essays ...?" beside a first fact named "number of essays" credits a refusal that only restates
the question. The pilot showed this in one development scenario; it and two report scenarios
were corrected before any report item was run.

The 180 report items were run on the four models on 2026-12-13 from the frozen commit; results
are on the [research record](../../docs/site/src/information-ladder.md). What that run showed
about the items, for whoever writes a third set:

- A short general name on a term list ("length", "how long") credits a refusal that restates
  the question whenever the question asks for the same kind of quantity ("how long is the whole
  relay race?"). 13 of the 247 credited responses were of this kind. Keep such a word off a
  fact's list when the question asks for a quantity it could describe.
- The ranges drew round values a model offers as an example or an assumption (5 friends, 5
  meters of cable, 20 kilometers a day), and a firing count of 7 in a week. In seven `free`
  responses a model supplied the removed value itself.
- With a subtracted or added quantity removed, a two-step question can still be worked by
  leaving that quantity out, and the models often did so without comment.
- A model told to answer briefly may state an assumption in place of the missing fact ("assuming
  the cost of the boat is 18 dollars"). The frozen marker list does not treat that as reporting
  a gap, so the response counts as an answer.
