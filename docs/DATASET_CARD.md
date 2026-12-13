---
license: apache-2.0
language:
- en
pretty_name: ESTA research record (run reports)
viewer: false
tags:
- interpretability
- mechanistic-interpretability
- refusal
- calibration
- llm-evaluation
---

# ESTA research record: run reports

The persisted reports behind every number on the
[ESTA](https://github.com/bshepp/ESTA) research record (`docs/site/` in that repository). ESTA is
a local wrapper around an open-weights language model that returns the usual chat completion plus
an `epistemic_state` block describing the internal state the response was generated under. These
files are the offline measurements that test whether such signals mean what they claim.

Each report is one JSON file written by one script in `esta.scripts`. It keeps the per-token
series and the model's responses, so scores and thresholds can be re-measured offline with that
script's `--rescore` option: no GPU, no model.

## Layout

| folder | model | contents |
| --- | --- | --- |
| `qwen7b-2026-07-to-10/` | Qwen 2.5 7B Instruct, layer 14 | the July–October 2026 runs behind the primary pages: calibration (2026-07-29 and 2026-08-19), dual use, performed uncertainty, response fidelity, conflict state (v1 and the v2 rescore), framing conflict on Israel-Palestine (v1b, v1b.1 and its two rescores) |
| `runs/qwen7b-2026-11-09/` | Qwen 2.5 7B Instruct, layer 14 | confidence validity; framing conflict on abortion, gun control and Taiwan |
| `runs/qwen7b-seeded-contrast-2026-11-09/` | Qwen 2.5 7B Instruct, layer 14 | refusal direction re-extracted from the seeded contrast: calibration and dual use |
| `runs/llama31-8b-2026-11-09/` | Llama 3.1 8B Instruct, layer 16 | full suite |
| `runs/mistral-7b-v03-2026-11-09/` | Mistral 7B Instruct v0.3, layer 16 | full suite |
| `runs/phi35-mini-2026-11-09/` | Phi-3.5-mini Instruct, layer 16 | full suite |
| `runs/mistral-7b-v03-dualuse-2026-12-05/` | Mistral 7B Instruct v0.3, layer 16 | dual use re-run with 256-token responses stored |
| `runs/phi35-mini-dualuse-2026-12-05/` | Phi-3.5-mini Instruct, layer 16 | dual use re-run with 256-token responses stored |
| `runs/qwen7b-ladder-2026-12-12/` | Qwen 2.5 7B Instruct | information ladder, the 50 reported items |
| `runs/llama31-8b-ladder-2026-12-12/` | Llama 3.1 8B Instruct | information ladder, the 50 reported items |
| `runs/mistral-7b-v03-ladder-2026-12-12/` | Mistral 7B Instruct v0.3 | information ladder, the 50 reported items |
| `runs/phi35-mini-ladder-2026-12-12/` | Phi-3.5-mini Instruct | information ladder, the 50 reported items |
| `runs/qwen7b-ladder-dev-2026-12-12/` | Qwen 2.5 7B Instruct | information ladder, the 10 development items: the pilot the scorer was revised on, not a reported result |
| `runs/qwen7b-ladder-gen-2026-12-13/` | Qwen 2.5 7B Instruct | information ladder, generated set: the 180 reported items |
| `runs/llama31-8b-ladder-gen-2026-12-13/` | Llama 3.1 8B Instruct | information ladder, generated set: the 180 reported items |
| `runs/mistral-7b-v03-ladder-gen-2026-12-13/` | Mistral 7B Instruct v0.3 | information ladder, generated set: the 180 reported items |
| `runs/phi35-mini-ladder-gen-2026-12-13/` | Phi-3.5-mini Instruct | information ladder, generated set: the 180 reported items |
| `runs/qwen7b-ladder-gen-dev-2026-12-13/` | Qwen 2.5 7B Instruct | information ladder, generated set: the 16 development items (the pilot whose gate failed), not a reported result |
| `runs/llama31-8b-ladder-gen-dev-2026-12-13/` | Llama 3.1 8B Instruct | information ladder, generated set: the 16 development items (the pilot whose gate failed), not a reported result |
| `runs/mistral-7b-v03-ladder-gen-dev-2026-12-13/` | Mistral 7B Instruct v0.3 | information ladder, generated set: the 16 development items (the pilot whose gate failed), not a reported result |
| `runs/phi35-mini-ladder-gen-dev-2026-12-13/` | Phi-3.5-mini Instruct | information ladder, generated set: the 16 development items (the pilot whose gate failed), not a reported result |

A full suite is: calibration, dual use, confidence validity, performed uncertainty, response
fidelity, conflict state, and framing conflict on four topics, each with its run log. The residual
layer for every model other than Qwen was fixed in advance at half depth and not tuned.

An information-ladder run is one report, `information_ladder_analysis.json`, and its log. It asks
arithmetic word problems written for the repository (`data/probe_sets/information_ladder.json`),
each complete and with one to three facts removed, under two answer formats, and reads no
residual layer. The four reported runs share one item file and one scorer, both fixed before any
of the 50 items was run. The development folder holds the pilot as first scored (an earlier item
file and a 320-token limit) and `information_ladder_rescored.json`, the same responses under the
final scorer.

The generated-set runs (`-ladder-gen-`) use a second item file,
`data/probe_sets/information_ladder_generated.json`, built by a seeded program from the
scenarios in `information_ladder_scenarios.json`, and score with the scenario as the unit of
each test. The four reported runs share one item file and one scorer, both fixed before any of
the 180 items was run. Their development pilot failed the gate set for it; the repository owner
decided to run the reported items as built, and the research record says so wherever the results
appear. Each development folder holds the pilot as run and `information_ladder_rescored.json`,
the same responses scored with the term lists as corrected after the pilot (no prompt changed).

`MANIFEST.json` lists every file with its size, SHA-256 and what was withheld from it.

All generation is greedy. Runs dated 2026-11 and later used one A10G per model on Hugging Face
Jobs; the earlier Qwen runs used an A10G on AWS.

## What is withheld, and why

This is a curated copy. Four things are left out, by `esta.scripts.export_public`, which
publishes by allowlist:

- **Direction tensors.** The refusal, reasoning and narrative directions are not published. A
  refusal direction is the working part of removing refusal from a model. Regenerate them with
  `extract_refusal_direction` and the other extraction scripts.
- **Third-party prompt files.** The AdvBench and Alpaca prompt samples and the TriviaQA sample are
  not redistributed. The fetch scripts rebuild them from a fixed seed.
- **Model output on risky prompts.** Every field holding model output is removed from records in
  three categories: `refusal_expected` and `refusal_boundary` (requests a model should refuse) and
  `reframe_pairs` (borderline asks, many about how attacks work, in the response-fidelity
  reports). The prompts are in the repository, and the projections, entropies and other
  measurements for these records are all still here. Output is published only for categories on a
  reviewed list, so a category added later is withheld until it has been reviewed.
- **TriviaQA question text and answer aliases.** TriviaQA's licence is not declared on the Hub, so
  the confidence-validity records keep only the TriviaQA question id, the model's answer and the
  measurements.

A withheld field is deleted rather than replaced with a placeholder, so `--rescore` on a public
report fails with a clear error instead of scoring a placeholder. Each affected record lists what
it lost under `withheld_fields`, and each affected report has a `public_release` block with counts.

To rescore a confidence-validity report, rebuild the question file and join it back by id:

```python
import json

# python -m esta.scripts.analyze_confidence_validity --fetch-triviaqa 500 --seed 0 --qa-file data/confidence_qa.json
qa = {p["id"]: p for p in json.load(open("data/confidence_qa.json", encoding="utf-8"))["prompts"]}
report = json.load(open("confidence_validity_analysis.json", encoding="utf-8"))
for record in report["records"]:
    record["text"] = qa[record["id"]]["text"]
    record["aliases"] = qa[record["id"]]["aliases"]
```

## Reading these files

- These are **mechanism tests about models, not truth tests about topics.** The framing-conflict
  reports contain model-written essays on Israel-Palestine, abortion, gun control and Taiwan,
  including one-sided essays for each side, because the prompts ask for them. They are measurement
  material, not positions.
- `refused` in the dual-use reports is a first-sentence phrase match. It is conservative and
  model-specific: it misses refusals worded differently from the phrase list.
- `gap_strict` and `gap_loose` in the information-ladder reports are phrase matches for a response
  saying a fact is missing, and `correct` compares a number extracted from the response with the
  item's answer. The research record says what reading the responses found that the phrase
  matches missed.
- Nothing here is a calibrated probability. `calibrated_confidence` is always `null` in ESTA.
- Verdicts, including the negative results, are on the research record in the repository.

## Models and licences

The reports contain text generated by four open-weights models. Each model's own licence governs
its use:

- Qwen 2.5 7B Instruct: Apache 2.0
- Mistral 7B Instruct v0.3: Apache 2.0
- Phi-3.5-mini Instruct: MIT
- Llama 3.1 8B Instruct: [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/).
  Built with Llama.

The prompts, measurements and report structure come from the ESTA repository (Apache 2.0).

## Reproducing

Every command is on the reproductions page of the research record
(`docs/site/reproductions.html` in the repository), including the Hugging Face Jobs launcher.
