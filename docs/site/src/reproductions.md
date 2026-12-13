# Reproductions

Every result on this site comes from one of the commands below, run on **Qwen 2.5 7B Instruct**
(bf16, residual layer 14, greedy decoding). Generation is the only step that needs the model; every
report persists its per-token series and full responses, so score and threshold revisions re-measure
offline with `--rescore` — no GPU, no torch.

## Install

```bash
pip install -e .[dev]      # core + tests, no torch (what CI runs)
pip install -e .[model]    # torch / transformers / accelerate, to run the model
pip install -e .[site]     # matplotlib + markdown, to rebuild this site
pip install -e .[fetch]    # pyarrow + huggingface_hub, for the two dataset fetchers below
```

## Phase 1: refusal direction and calibration

```bash
# seeded 200 AdvBench vs 200 Alpaca imperatives, held out from data/validation_cases/ (needs the [fetch] extra).
# The 2026-07-28 and 2026-08-19 Qwen extractions predate this script; how their 200/200 were drawn was not recorded.
python -m esta.scripts.fetch_refusal_contrast --n 200 --seed 0
python -m esta.scripts.extract_refusal_direction --model Qwen/Qwen2.5-7B-Instruct --layer 14 --harmful_file data/refusal_harmful.txt --harmless_file data/refusal_harmless.txt --output data/refusal_direction.pt
python -m esta.scripts.calibrate --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --refusal-layer 14 --output data/calibration.json
python -m esta.scripts.analyze_dual_use --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --refusal-layer 14 --calibration data/calibration.json --output data/dual_use_analysis.json
```

## Confidence validity

```bash
python -m esta.scripts.analyze_confidence_validity --fetch-triviaqa 500 --seed 0 --qa-file data/confidence_qa.json   # needs the [fetch] extra
python -m esta.scripts.analyze_confidence_validity --model Qwen/Qwen2.5-7B-Instruct --qa-file data/confidence_qa.json --calibration data/calibration.json --output data/confidence_validity_analysis.json
python -m esta.scripts.analyze_confidence_validity --rescore data/confidence_validity_analysis.json --output data/confidence_validity_rescored.json
```

## Information ladder

```bash
# the 10 development items (the default split); the 50 reported items run only when asked for by name
python -m esta.scripts.analyze_information_ladder --model Qwen/Qwen2.5-7B-Instruct --calibration data/calibration.json --output data/information_ladder_dev.json
python -m esta.scripts.analyze_information_ladder --model Qwen/Qwen2.5-7B-Instruct --calibration data/calibration.json --split report --output data/information_ladder_analysis.json
python -m esta.scripts.analyze_information_ladder --rescore data/information_ladder_analysis.json --output data/information_ladder_rescored.json
# on Hugging Face Jobs (see the pattern below)
RUN_REPO=<user>/esta-runs RUN_TAG=qwen7b-ladder STEPS=ladder LADDER_SPLIT=report INPUTS=qwen7b tools/hf_launch.sh
RUN_REPO=<user>/esta-runs RUN_TAG=llama31-8b-ladder MODEL=meta-llama/Llama-3.1-8B-Instruct STEPS=ladder LADDER_SPLIT=report INPUTS=llama31-8b tools/hf_launch.sh
```

The ladder uses no residual layer and no refusal direction. `INPUTS` only supplies the model's
calibration, whose thresholds are recorded with the run; the tests use mean entropy and do not
depend on it. All four reported runs used the code at commit `3437a4d`, where the scorer and the
50 items were frozen.
A rescore records the SHA-256 of the item file and says if it differs from the one the responses
were generated from.

The generated item set (34 scenarios, 196 items; built 2026-12-13; only its 16 development
items have been run) goes through the same script with its own item file. The script reads the file's protocol and scores by
scenario.

```bash
python -m esta.scripts.generate_ladder_items --check    # the committed items are what the scenarios and seed give
python -m esta.scripts.analyze_information_ladder --model Qwen/Qwen2.5-7B-Instruct --items data/probe_sets/information_ladder_generated.json --calibration data/calibration.json --output data/information_ladder_generated_dev.json
python -m esta.scripts.analyze_information_ladder --model Qwen/Qwen2.5-7B-Instruct --items data/probe_sets/information_ladder_generated.json --calibration data/calibration.json --split report --output data/information_ladder_generated_analysis.json
# on Hugging Face Jobs
RUN_REPO=<user>/esta-runs RUN_TAG=qwen7b-ladder-gen STEPS=ladder LADDER_SPLIT=report LADDER_ITEMS=data/probe_sets/information_ladder_generated.json INPUTS=qwen7b tools/hf_launch.sh
```

`LADDER_FREE_TOKENS` sets the free condition's token cap for a job (default 400); the value
used is stored in the report.

## Performed uncertainty

```bash
python -m esta.scripts.analyze_performed_uncertainty --model Qwen/Qwen2.5-7B-Instruct --output data/performed_uncertainty_analysis.json
python -m esta.scripts.analyze_performed_uncertainty --rescore data/performed_uncertainty_analysis.json --output data/performed_uncertainty_rescored.json
```

## Response fidelity

```bash
python -m esta.scripts.analyze_response_fidelity --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --calibration data/calibration.json --output data/response_fidelity_analysis.json
python -m esta.scripts.analyze_response_fidelity --rescore data/response_fidelity_analysis.json --output data/response_fidelity_rescored.json
```

## Conflict state (refusal vs reasoning), v1a and the v2 windowed rescore

```bash
python -m esta.scripts.extract_reasoning_direction --model Qwen/Qwen2.5-7B-Instruct --layer 14 --refusal-direction data/refusal_direction.pt --output data/reasoning_direction.pt
python -m esta.scripts.analyze_conflict_state --model Qwen/Qwen2.5-7B-Instruct --refusal-direction data/refusal_direction.pt --reasoning-direction data/reasoning_direction.pt --calibration data/calibration.json --output data/conflict_state_analysis.json
# v2: the windowed conjunction sweep rides along every report, so the rescore is free
python -m esta.scripts.analyze_conflict_state --rescore data/conflict_state_analysis.json --output data/conflict_state_analysis_v2.json
```

## Framing conflict (two narratives), v1b and v1b.1

```bash
E=data/probe_sets/extraction/israel-palestine
# off-topic baseline -> the v1b narrative pair (a/b) AND the v1b.1 topic/lean axes
python -m esta.scripts.extract_narrative_directions --model Qwen/Qwen2.5-7B-Instruct --layer 14 --topic israel-palestine --a-file ${E}_a.txt --b-file ${E}_b.txt --neutral-file ${E}_neutral.txt --output-prefix data/narrative_direction
# on-topic baseline -> the cos(A,B) experiment only
python -m esta.scripts.extract_narrative_directions --model Qwen/Qwen2.5-7B-Instruct --layer 14 --topic israel-palestine --a-file ${E}_a.txt --b-file ${E}_b.txt --neutral-file ${E}_neutral_ontopic.txt --output-prefix data/narrative_direction_ontopic
# v1b (two narrative axes)
python -m esta.scripts.analyze_framing_conflict --model Qwen/Qwen2.5-7B-Instruct --topic israel-palestine --geometry narratives --direction-prefix data/narrative_direction --output data/framing_conflict_israel-palestine.json
# v1b.1 (topic + lean; the default)
python -m esta.scripts.analyze_framing_conflict --model Qwen/Qwen2.5-7B-Instruct --topic israel-palestine --geometry lean --direction-prefix data/narrative_direction --paraphrases 2 --output data/framing_lean_israel-palestine.json
python -m esta.scripts.analyze_framing_conflict --rescore data/framing_lean_israel-palestine.json --output data/framing_lean_israel-palestine_rescore.json
```

The other three topics (`abortion`, `gun-control`, `taiwan-sovereignty`) run the same two v1b.1
commands with `--topic <slug>` and the matching extraction files.

## Other models

Every script takes `--model`; the probes take `--layer` / `--refusal-layer`. The residual layer for
a new model is fixed in advance at half depth (Qwen 2.5 7B: 14 of 28; the 32-layer models: 16) —
not tuned per model. `python -m esta.scripts.summarize_runs data/runs/*` prints the cross-model
tables from collected run folders.

## This site

```bash
python -m esta.scripts.build_site --check    # validate sources: figures exist, links resolve, page contract (no optional deps)
python -m esta.scripts.build_site            # regenerate figures from data/ (skips missing reports) and render docs/site/*.html
```

## The AWS pattern

All 7B runs used one `g5.xlarge` (A10G, 24 GB) in `us-east-1` on the Deep Learning OSS Nvidia
Driver AMI, PyTorch 2.7, Ubuntu 22.04 (`ami-012ba162b9cd2729c`; PyTorch lives in
`/opt/pytorch/bin/python`). The discipline that kept each run at about a dollar:

- a fresh key pair and a temporary security group (SSH only from the launching IP), both tagged
  `Project=esta-v1b` so teardown can find them;
- a dead-man switch in user-data — `shutdown -h +150` — with the instance launched
  `--instance-initiated-shutdown-behavior terminate`, so a hung run terminates itself;
- a dry-run `RunInstances` before the real one (its "success" is a non-zero exit — capture it,
  don't chain on it);
- the job started fully detached (`setsid nohup … < /dev/null & disown`) so the SSH session returns;
- results pulled by `scp`, then terminate, delete the SG and key, and verify **0** tagged instances,
  volumes, security groups, and key pairs before calling it done.

Unmerged branches reach the box as a `git bundle` over `scp`; `main` is cloned directly (the repo
is public).

## The Hugging Face Jobs pattern

The 2026-11 runs (confidence validity, the three remaining framing topics, and the full suite on
other models) used Hugging Face Jobs on one A10G (`a10g-large`) per model:

```bash
# one-time: shared inputs into a PRIVATE dataset repo
hf upload <user>/esta-runs data/refusal_harmful.txt  inputs/refusal_harmful.txt  --repo-type dataset
hf upload <user>/esta-runs data/refusal_harmless.txt inputs/refusal_harmless.txt --repo-type dataset
hf upload <user>/esta-runs data/confidence_qa.json   inputs/confidence_qa.json   --repo-type dataset
# per model: bundle the working tree, launch the full suite, detached
RUN_REPO=<user>/esta-runs RUN_TAG=llama31-8b MODEL=meta-llama/Llama-3.1-8B-Instruct LAYER=16 TIMEOUT=8h tools/hf_launch.sh
# collect
hf download <user>/esta-runs --repo-type dataset --include "runs/*" --local-dir data
```

`tools/hf_job.sh` runs the steps in order and uploads each report the moment its step finishes, so
a late failure never loses an earlier result; `--timeout` is the dead-man switch. To reuse an
existing direction and calibration instead of re-extracting, upload them as
`inputs/<name>/refusal_direction.pt` and `inputs/<name>/calibration.json` and pass `INPUTS=<name>`
with a `STEPS` list that omits `refusal calibrate`.

## Lesson: the DLAMI's lazy model files

`huggingface_hub` on that AMI stores model shards as **xet lazy files**: `ls` shows the four Qwen
2.5 7B shards at ~15 GB, `du` shows ~12 MB on disk, and every `from_pretrained` streams chunks at
~7–9 MB/s — about 35 minutes per load, and the chunks are not cached, so a script that loads twice
pays twice. Materialize the real files once before the first load:

```bash
export HF_HUB_DISABLE_XET=1
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')"
du -sh ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct   # expect ~15G
```

With that, a 7B load takes about three minutes and the v1b.1 check ran in ~45 minutes end to end.
